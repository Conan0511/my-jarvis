"""Tests for CPU latency optimizations: smart tool routing and history trimming."""

from __future__ import annotations

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from myjarvis.agents.assistant import ALL_TOOL_GROUPS, select_tool_groups, trim_message_history


def test_select_tool_groups_avoids_tools_on_casual_prompts() -> None:
    assert select_tool_groups("Hello, how are you today?", tool_mode="auto") == set()
    assert select_tool_groups("Explain recursion in one sentence", tool_mode="auto") == set()

    assert "filesystem" in select_tool_groups("Read pyproject.toml and list files", tool_mode="auto")
    assert "web" in select_tool_groups("Search the web for latest Python news", tool_mode="auto")
    assert "memory" in select_tool_groups("Remember that I prefer dark mode", tool_mode="auto")
    assert "shell" in select_tool_groups("Run pytest in the terminal", tool_mode="auto")
    assert "rag" in select_tool_groups("Search my indexed notes for SQLite", tool_mode="auto")
    assert select_tool_groups("Set volume to 60 percent", tool_mode="auto") == {"desktop_volume"}
    assert select_tool_groups("Open Firefox and check battery", tool_mode="auto") == {
        "desktop_apps",
        "desktop_status",
    }

    assert select_tool_groups("Set an alarm for 2:00 AM", tool_mode="auto") == {"desktop_clock"}
    assert select_tool_groups("Read README.md", tool_mode="none") == set()
    assert len(select_tool_groups("Hi", tool_mode="all")) == len(ALL_TOOL_GROUPS)
    assert len(select_tool_groups("Hi", tool_mode="auto", pinned_skill="code-reviewer")) == len(
        ALL_TOOL_GROUPS
    )
    # Cloud route skips tool schemas for pure factual Q&A (faster TTFT) but attaches FULL
    # toolset on any action cue or follow-up turn ("Please set one.").
    assert (
        select_tool_groups(
            "Explain quantum entanglement in two clear sentences.",
            tool_mode="auto",
            route_target="cloud",
        )
        == set()
    )
    assert select_tool_groups("Please set one.", tool_mode="auto", route_target="cloud") == set(
        ALL_TOOL_GROUPS
    )
    # Local follow-up inherits prior turn's tool group
    prev_hist = [ModelRequest(parts=[UserPromptPart(content="I didn't see any 2:00 AM alarm")])]
    assert "desktop_clock" in select_tool_groups(
        "Please set one.", tool_mode="auto", route_target="local", recent_history=prev_hist
    )
    assert (
        select_tool_groups(
            "Yes, do that for me",
            tool_mode="auto",
            route_target="cloud",
            recent_history=prev_hist,
        )
        == set(ALL_TOOL_GROUPS)
    )


def test_trim_message_history_keeps_clean_turn_boundary() -> None:
    history = [
        ModelRequest(parts=[UserPromptPart(content="turn 1")]),
        ModelResponse(parts=[TextPart(content="reply 1")]),
        ModelRequest(parts=[UserPromptPart(content="turn 2")]),
        ModelResponse(parts=[ToolCallPart(tool_name="read_file", args={"path": "a.txt"})]),
        ModelRequest(parts=[ToolReturnPart(tool_name="read_file", content="hi", tool_call_id="1")]),
        ModelResponse(parts=[TextPart(content="reply 2")]),
        ModelRequest(parts=[UserPromptPart(content="turn 3")]),
        ModelResponse(parts=[TextPart(content="reply 3")]),
    ]

    # Last 4 messages start with ToolReturnPart -> should drop orphaned ToolReturn + Response cleanly
    trimmed = trim_message_history(history, max_messages=4)
    assert len(trimmed) == 2
    assert isinstance(trimmed[0], ModelRequest)
    assert isinstance(trimmed[0].parts[0], UserPromptPart)
    assert trimmed[0].parts[0].content == "turn 3"

    assert trim_message_history(history, max_messages=0) == []
