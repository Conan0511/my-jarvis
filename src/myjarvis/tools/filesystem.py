"""Scoped filesystem tools that restrict access to configured directories."""

from __future__ import annotations

from pathlib import Path


class PathAccessError(PermissionError):
    """Raised when a requested path falls outside configured allowed roots."""


class ScopedFilesystem:
    """Read/write/list helper restricted to explicit allowed directory roots."""

    def __init__(self, allowed_roots: list[Path], base_dir: Path | None = None) -> None:
        if not allowed_roots:
            raise ValueError("At least one allowed root path must be configured.")
        self.allowed_roots = [p.resolve() for p in allowed_roots]
        self.base_dir = (base_dir or self.allowed_roots[0]).resolve()

    def resolve_safe_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = self.base_dir / candidate
        resolved = candidate.resolve()

        for root in self.allowed_roots:
            if resolved == root or resolved.is_relative_to(root):
                return resolved

        roots_str = ", ".join(str(r) for r in self.allowed_roots)
        raise PathAccessError(
            f"Access denied for '{raw_path}' (resolved: '{resolved}'). "
            f"Allowed roots: {roots_str}"
        )

    def list_dir(self, path: str = ".", max_entries: int = 100) -> str:
        target = self.resolve_safe_path(path)
        if not target.exists():
            return f"Directory not found: {target}"
        if not target.is_dir():
            return f"Not a directory: {target}"

        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        lines: list[str] = []
        for entry in entries[:max_entries]:
            kind = "dir " if entry.is_dir() else "file"
            size = "" if entry.is_dir() else f" ({entry.stat().st_size} bytes)"
            lines.append(f"[{kind}] {entry.name}{size}")

        if len(entries) > max_entries:
            lines.append(f"... ({len(entries) - max_entries} more entries omitted)")
        return "\n".join(lines) if lines else "(empty directory)"

    def read_file(self, path: str, max_chars: int = 16_000) -> str:
        target = self.resolve_safe_path(path)
        if not target.exists():
            return f"File not found: {target}"
        if not target.is_file():
            return f"Not a regular file: {target}"

        content = target.read_text(encoding="utf-8", errors="replace")
        if len(content) > max_chars:
            return (
                content[:max_chars]
                + f"\n\n... [truncated: showing {max_chars} of {len(content)} characters]"
            )
        return content

    def write_file(self, path: str, content: str) -> str:
        target = self.resolve_safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {target}"
