"""Integration tests with an in-process FastMCP server."""

from __future__ import annotations

import asyncio

import pytest
from anyio import create_memory_object_stream
from mcp import ClientSession
from mcp.server.fastmcp import FastMCP

from src.executor import execute_probe
from src.models import Probe


# ── In-process test server ────────────────────────────────────────────────────


def create_test_server() -> FastMCP:
    """Create a FastMCP server with test tools."""
    server = FastMCP("test-server")

    @server.tool()
    def echo(message: str) -> str:
        """Echo the input message back."""
        return f"echo: {message}"

    @server.tool()
    def add(a: int, b: int) -> str:
        """Add two numbers."""
        return str(a + b)

    @server.tool()
    def error_tool() -> str:
        """A tool that always raises an error."""
        raise ValueError("intentional error")

    return server


# ── Tests ─────────────────────────────────────────────────────────────────────


@pytest.fixture
async def mcp_session():
    """Create a ClientSession connected to the in-process FastMCP server via memory streams."""
    server = create_test_server()

    # Paired memory streams: server writes → client reads, client writes → server reads
    server_to_client_send, server_to_client_recv = create_memory_object_stream(0)
    client_to_server_send, client_to_server_recv = create_memory_object_stream(0)

    init_options = server._mcp_server.create_initialization_options()

    # Run server in a background task; close streams to stop it cleanly
    server_task = asyncio.create_task(
        server._mcp_server.run(client_to_server_recv, server_to_client_send, init_options)
    )

    session = ClientSession(server_to_client_recv, client_to_server_send)
    await session.__aenter__()
    await session.initialize()

    yield session

    # Close streams first so server exits its loop, then clean up session
    await client_to_server_send.aclose()
    await server_to_client_recv.aclose()
    server_task.cancel()
    try:
        await server_task
    except (asyncio.CancelledError, Exception):
        pass
    # Session cleanup — suppress anyio cancel scope errors from teardown
    try:
        await session.__aexit__(None, None, None)
    except RuntimeError:
        pass


class TestRealMCPExecution:
    async def test_echo_tool(self, mcp_session):
        probe = Probe(
            probe_id="p-echo",
            targets_subtask="s1",
            tool="echo",
            arguments={"message": "hello world"},
            estimated_difficulty=0.3,
            timeout_seconds=10,
        )
        result = await execute_probe(mcp_session, probe, "test-agent")

        assert result.success
        assert "hello world" in result.output
        assert len(result.trajectory) == 2
        assert result.trajectory[0].action == "list_tools"
        assert result.trajectory[1].action == "call_tool"
        assert result.trajectory[1].tool_name == "echo"

    async def test_add_tool(self, mcp_session):
        probe = Probe(
            probe_id="p-add",
            targets_subtask="s1",
            tool="add",
            arguments={"a": 3, "b": 7},
            estimated_difficulty=0.2,
            timeout_seconds=10,
        )
        result = await execute_probe(mcp_session, probe, "test-agent")

        assert result.success
        assert "10" in str(result.output)

    async def test_tool_not_found(self, mcp_session):
        probe = Probe(
            probe_id="p-missing",
            targets_subtask="s1",
            tool="nonexistent_tool",
            arguments={},
            estimated_difficulty=0.5,
            timeout_seconds=10,
        )
        result = await execute_probe(mcp_session, probe, "test-agent")

        assert not result.success
        assert "not found" in result.error_info

    async def test_tool_discovery(self, mcp_session):
        """list_tools should find all registered tools."""
        probe = Probe(
            probe_id="p-echo",
            targets_subtask="s1",
            tool="echo",
            arguments={"message": "test"},
            estimated_difficulty=0.3,
            timeout_seconds=10,
        )
        result = await execute_probe(mcp_session, probe, "test-agent")

        tools_step = result.trajectory[0]
        assert "echo" in tools_step.result
        assert "add" in tools_step.result
        assert "error_tool" in tools_step.result

    async def test_trajectory_has_latency(self, mcp_session):
        probe = Probe(
            probe_id="p-echo",
            targets_subtask="s1",
            tool="echo",
            arguments={"message": "test"},
            estimated_difficulty=0.3,
            timeout_seconds=10,
        )
        result = await execute_probe(mcp_session, probe, "test-agent")

        assert result.latency_ms >= 0
        for step in result.trajectory:
            assert step.latency_ms >= 0

    async def test_error_tool(self, mcp_session):
        """Tool that raises an error should be captured gracefully."""
        probe = Probe(
            probe_id="p-error",
            targets_subtask="s1",
            tool="error_tool",
            arguments={},
            estimated_difficulty=0.5,
            timeout_seconds=10,
        )
        result = await execute_probe(mcp_session, probe, "test-agent")

        # The tool may return isError=True or raise — either way we get a result
        assert result.probe_id == "p-error"
        assert len(result.trajectory) >= 1  # At least list_tools
