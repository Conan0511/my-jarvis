"""End-to-end deterministic tests for the PydanticAI assistant using TestModel."""

from __future__ import annotations

from pathlib import Path

from pydantic_ai.models.test import TestModel

from myjarvis.agents.assistant import build_deps, create_assistant
from myjarvis.core.config import JarvisConfig


async def test_assistant_calls_filesystem_tools(tmp_path: Path) -> None:
    sample = tmp_path / "note.txt"
    sample.write_text("Buy coffee beans", encoding="utf-8")

    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.confirm_shell = False
    cfg.tools.allow_web_fetch = False

    deps = build_deps(cfg, working_dir=tmp_path)
    agent = create_assistant(cfg, model=TestModel(call_tools=["list_directory", "read_file"]))

    result = await agent.run("Check my files", deps=deps)
    assert result.output
    # Ensure tool calls were executed and recorded in message history
    all_text = str(result.all_messages())
    assert "list_directory" in all_text
    assert "note.txt" in all_text


async def test_assistant_basic_reply_without_tools(tmp_path: Path) -> None:
    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    deps = build_deps(cfg, working_dir=tmp_path)

    agent = create_assistant(
        cfg,
        model=TestModel(call_tools=[], custom_output_text="Hello from local Jarvis!"),
    )
    result = await agent.run("Say hi", deps=deps)
    assert result.output == "Hello from local Jarvis!"
