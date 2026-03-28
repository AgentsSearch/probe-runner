"""Tests for single-probe executor with mocked ClientSession."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from mcp.types import CallToolResult, TextContent, Tool

from src.executor import execute_probe
from src.models import Probe


def _make_probe(**overrides) -> Probe:
    defaults = dict(
        probe_id="p1",
        targets_subtask="s1",
        tool="echo",
        arguments={"message": "hello"},
        estimated_difficulty=0.3,
        timeout_seconds=10,
    )
    defaults.update(overrides)
    return Probe(**defaults)


def _mock_session(tools: list[str], call_result=None, call_error=False):
    """Create a mock MCP ClientSession."""
    session = AsyncMock()
    # list_tools returns Tool objects
    session.list_tools.return_value = MagicMock(
        tools=[MagicMock(name=t) for t in tools]
    )
    # Fix: MagicMock(name=...) sets the mock's name, not .name attribute
    for i, tool_mock in enumerate(session.list_tools.return_value.tools):
        tool_mock.name = tools[i]

    if call_result is None:
        call_result = CallToolResult(
            content=[TextContent(type="text", text="hello")],
            isError=call_error,
        )
    session.call_tool.return_value = call_result
    return session


class TestExecuteProbe:
    async def test_success(self):
        session = _mock_session(["echo", "other"])
        probe = _make_probe()

        result = await execute_probe(session, probe, "agent-1")

        assert result.success
        assert result.agent_id == "agent-1"
        assert result.probe_id == "p1"
        assert result.output == "hello"
        assert len(result.trajectory) == 2  # list_tools + call_tool
        assert result.trajectory[0].action == "list_tools"
        assert result.trajectory[1].action == "call_tool"
        assert result.trajectory[1].tool_name == "echo"

    async def test_tool_not_found(self):
        session = _mock_session(["other_tool"])
        probe = _make_probe(tool="missing_tool")

        result = await execute_probe(session, probe, "agent-1")

        assert not result.success
        assert "missing_tool" in result.error_info
        assert "not found" in result.error_info

    async def test_tool_returns_error(self):
        error_result = CallToolResult(
            content=[TextContent(type="text", text="something went wrong")],
            isError=True,
        )
        session = _mock_session(["echo"], call_result=error_result)
        probe = _make_probe()

        result = await execute_probe(session, probe, "agent-1")

        assert not result.success
        assert "error" in result.error_info.lower()

    async def test_timeout(self):
        session = _mock_session(["echo"])
        # Make call_tool hang
        async def slow_call(*args, **kwargs):
            await asyncio.sleep(100)

        session.call_tool.side_effect = slow_call
        probe = _make_probe(timeout_seconds=1)

        result = await execute_probe(session, probe, "agent-1")

        assert not result.success
        assert "timeout" in result.error_info.lower()

    async def test_unexpected_exception(self):
        session = _mock_session(["echo"])
        session.call_tool.side_effect = RuntimeError("connection lost")
        probe = _make_probe()

        result = await execute_probe(session, probe, "agent-1")

        assert not result.success
        assert "connection lost" in result.error_info

    async def test_list_tools_failure(self):
        session = _mock_session(["echo"])
        session.list_tools.side_effect = RuntimeError("session closed")
        probe = _make_probe()

        result = await execute_probe(session, probe, "agent-1")

        assert not result.success
        assert "session closed" in result.error_info

    async def test_empty_tool_list(self):
        session = _mock_session([])
        probe = _make_probe(tool="echo")

        result = await execute_probe(session, probe, "agent-1")

        assert not result.success
        assert "not found" in result.error_info

    async def test_trajectory_records_latency(self):
        session = _mock_session(["echo"])
        probe = _make_probe()

        result = await execute_probe(session, probe, "agent-1")

        assert result.latency_ms >= 0
        for step in result.trajectory:
            assert step.latency_ms >= 0
