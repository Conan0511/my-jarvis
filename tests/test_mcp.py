"""Tests for MCP config parsing, toolset construction, and live stdio MCP tool calls."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic_ai.models.test import TestModel

from myjarvis.agents.assistant import build_deps, create_assistant
from myjarvis.core.config import JarvisConfig, MCPConfig, MCPServerConfig
from myjarvis.mcp.manager import MCPManager, build_mcp_toolset


def test_mcp_toolset_validation_and_transports() -> None:
    http_cfg = MCPServerConfig(
        name="remote",
        transport="streamable-http",
        url="http://localhost:9000/mcp",
        tool_prefix="rem",
    )
    toolset = build_mcp_toolset(http_cfg)
    assert toolset is not None

    sse_cfg = MCPServerConfig(name="events", transport="sse", url="http://localhost:9001/sse")
    assert build_mcp_toolset(sse_cfg) is not None

    with pytest.raises(ValueError, match="requires 'command'"):
        build_mcp_toolset(MCPServerConfig(name="bad_stdio", transport="stdio"))

    with pytest.raises(ValueError, match="requires 'url'"):
        build_mcp_toolset(MCPServerConfig(name="bad_http", transport="streamable-http"))

    with pytest.raises(ValueError, match="Unsupported MCP transport"):
        build_mcp_toolset(MCPServerConfig(name="bad", transport="ftp"))


def test_mcp_manager_filters_enabled_servers() -> None:
    cfg = JarvisConfig(
        mcp=MCPConfig(
            servers=[
                MCPServerConfig(name="a", transport="stdio", command="echo", enabled=True),
                MCPServerConfig(name="b", transport="stdio", command="echo", enabled=False),
            ]
        )
    )
    manager = MCPManager(cfg)
    assert [s.name for s in manager.all_servers()] == ["a", "b"]
    assert [s.name for s in manager.enabled_servers()] == ["a"]
    assert len(manager.build_toolsets()) == 1


async def test_live_stdio_mcp_server_probe_and_agent_execution(tmp_path: Path) -> None:
    """Spawn a tiny local FastMCP stdio server and invoke its tool via PydanticAI."""
    server_script = tmp_path / "echo_mcp.py"
    server_script.write_text(
        """
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("demo-echo")

@mcp.tool()
def reverse_text(text: str) -> str:
    '''Reverse a string.'''
    return text[::-1]

if __name__ == "__main__":
    mcp.run(transport="stdio")
""",
        encoding="utf-8",
    )

    server_cfg = MCPServerConfig(
        name="demo",
        transport="stdio",
        command=sys.executable,
        args=[str(server_script)],
        tool_prefix="demo",
        enabled=True,
        timeout=15.0,
    )
    cfg = JarvisConfig(mcp=MCPConfig(servers=[server_cfg]))
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_web_fetch = False

    manager = MCPManager(cfg)
    probe = await manager.probe_server(server_cfg)
    assert probe.ok is True, f"Probe failed: {probe.error}"
    assert "demo_reverse_text" in probe.tools

    deps = build_deps(cfg, working_dir=tmp_path)
    agent = create_assistant(cfg, model=TestModel(call_tools=["demo_reverse_text"]))
    toolsets = manager.build_toolsets()

    result = await agent.run("Reverse text using MCP", deps=deps, toolsets=toolsets)
    assert "demo_reverse_text" in str(result.all_messages())
