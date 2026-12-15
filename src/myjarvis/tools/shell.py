"""Guarded shell execution tool with blocklist and user confirmation."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from pathlib import Path

ConfirmFn = Callable[[str], bool]

# Basic safety guard against obviously catastrophic commands.
BLOCKED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+-[^\s]*r[^\s]*f[^\s]*\s+/(\s|$)"),
    re.compile(r"\brm\s+-[^\s]*f[^\s]*r[^\s]*\s+/(\s|$)"),
    re.compile(r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;\s*:"),  # fork bomb
    re.compile(r"\bmkfs(\.[a-z0-9]+)?\b"),
    re.compile(r"\bdd\s+if="),
    re.compile(r"\b(shutdown|reboot|poweroff|halt)\b"),
)


class ShellRunner:
    """Executes shell commands with safety checks, confirmation, and timeouts."""

    def __init__(
        self,
        working_dir: Path,
        *,
        confirm_required: bool = True,
        confirm_fn: ConfirmFn | None = None,
        timeout_seconds: int = 20,
        max_output_chars: int = 8_000,
    ) -> None:
        self.working_dir = working_dir.resolve()
        self.confirm_required = confirm_required
        self.confirm_fn = confirm_fn
        self.timeout_seconds = timeout_seconds
        self.max_output_chars = max_output_chars

    @staticmethod
    def is_blocked(command: str) -> bool:
        return any(pattern.search(command) for pattern in BLOCKED_PATTERNS)

    async def run(self, command: str) -> str:
        cleaned = command.strip()
        if not cleaned:
            return "Error: empty command."

        if self.is_blocked(cleaned):
            return f"Blocked: command matches a destructive safety rule: {cleaned}"

        if self.confirm_required:
            if self.confirm_fn is None:
                return (
                    "Denied: shell confirmation is enabled, but no interactive "
                    "confirmation handler is attached."
                )
            if not self.confirm_fn(cleaned):
                return f"Cancelled by user: {cleaned}"

        process = await asyncio.create_subprocess_shell(
            cleaned,
            cwd=str(self.working_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                process.communicate(),
                timeout=self.timeout_seconds,
            )
        except TimeoutError:
            process.kill()
            await process.communicate()
            return f"Timed out after {self.timeout_seconds}s: {cleaned}"

        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        stderr = stderr_b.decode("utf-8", errors="replace").strip()

        parts = [f"exit_code: {process.returncode}"]
        if stdout:
            parts.append(f"stdout:\n{stdout}")
        if stderr:
            parts.append(f"stderr:\n{stderr}")

        result = "\n\n".join(parts)
        if len(result) > self.max_output_chars:
            result = result[: self.max_output_chars] + "\n... [output truncated]"
        return result
