"""Build and inspect PydanticAI V2 MCPToolset connectors from config.toml."""

from __future__ import annotations

import os
from dataclasses import dataclass

from fastmcp.client.transports import (
    SSETransport,
    StdioTransport,
    StreamableHttpTransport,
)
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.toolsets import AbstractToolset

from myjarvis.core.config import JarvisConfig, MCPServerConfig


@dataclass(slots=True)
class MCPProbeResult:
    name: str
    transport: str
    ok: bool
    tools: list[str]
    error: str | None = None


def _expand_env_values(values: dict[str, str]) -> dict[str, str]:
    """Expand `$VAR` / `${VAR}` references in configured env or header values."""
    return {k: os.path.expandvars(v) for k, v in values.items()}


def build_mcp_toolset(server: MCPServerConfig) -> AbstractToolset:
    """Create a PydanticAI MCPToolset for a single configured MCP server."""
    transport_kind = server.transport.strip().lower()

    if transport_kind == "stdio":
        if not server.command:
            raise ValueError(f"MCP server '{server.name}' (stdio) requires 'command'.")
        merged_env: dict[str, str] | None = None
        if server.env:
            merged_env = dict(os.environ)
            merged_env.update(_expand_env_values(server.env))
        transport = StdioTransport(
            command=server.command,
            args=list(server.args),
            env=merged_env,
            cwd=server.cwd,
        )
    elif transport_kind in {"streamable-http", "http"}:
        if not server.url:
            raise ValueError(f"MCP server '{server.name}' ({transport_kind}) requires 'url'.")
        headers = _expand_env_values(server.headers) if server.headers else None
        transport = StreamableHttpTransport(url=server.url, headers=headers)
    elif transport_kind == "sse":
        if not server.url:
            raise ValueError(f"MCP server '{server.name}' (sse) requires 'url'.")
        headers = _expand_env_values(server.headers) if server.headers else None
        transport = SSETransport(url=server.url, headers=headers)
    else:
        raise ValueError(
            f"Unsupported MCP transport '{server.transport}' for server '{server.name}'. "
            "Use 'stdio', 'streamable-http', or 'sse'."
        )

    toolset: AbstractToolset = MCPToolset(
        transport,
        id=server.name,
        init_timeout=server.timeout,
        read_timeout=server.timeout,
    )
    if server.tool_prefix:
        toolset = toolset.prefixed(server.tool_prefix)
    return toolset


class MCPManager:
    """Manages configured MCP servers and builds active PydanticAI toolsets."""

    def __init__(self, config: JarvisConfig) -> None:
        self.config = config

    def all_servers(self) -> list[MCPServerConfig]:
        return list(self.config.mcp.servers)

    def enabled_servers(self) -> list[MCPServerConfig]:
        return [s for s in self.config.mcp.servers if s.enabled]

    def build_toolsets(self) -> list[AbstractToolset]:
        return [build_mcp_toolset(server) for server in self.enabled_servers()]

    async def probe_server(self, server: MCPServerConfig) -> MCPProbeResult:
        """Connect to a configured MCP server and list its advertised tool names."""
        try:
            toolset = build_mcp_toolset(server)
            # Unwrap prefixed toolset if needed for list_tools
            inner = toolset.wrapped if hasattr(toolset, "wrapped") else toolset
            async with inner:
                tools = await inner.list_tools()
            tool_names = [
                f"{server.tool_prefix}_{t.name}" if server.tool_prefix else t.name
                for t in tools
            ]
            return MCPProbeResult(
                name=server.name,
                transport=server.transport,
                ok=True,
                tools=tool_names,
            )
        except Exception as exc:
            return MCPProbeResult(
                name=server.name,
                transport=server.transport,
                ok=False,
                tools=[],
                error=str(exc),
            )
