"""Tests for the orchestrator (runner) with mocked MCP connections."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mcp.types import CallToolResult, TextContent

from src.models import Probe, ProbeExecutionRequest, RemoteEndpoint
from src.runner import run_probes


def _make_request(n_probes: int = 2, **overrides) -> ProbeExecutionRequest:
    probes = [
        Probe(
            probe_id=f"p{i}",
            targets_subtask=f"s{i}",
            tool="echo",
            arguments={"msg": f"test{i}"},
            estimated_difficulty=0.3,
            timeout_seconds=10,
        )
        for i in range(n_probes)
    ]
    defaults = dict(
        agent_id="agent-1",
        probes=probes,
        total_timeout=60,
        remotes=[RemoteEndpoint(type="streamable-http", url="http://localhost:9000/mcp")],
    )
    defaults.update(overrides)
    return ProbeExecutionRequest(**defaults)


def _mock_session():
    session = AsyncMock()
    session.list_tools.return_value = MagicMock(
        tools=[MagicMock()]
    )
    session.list_tools.return_value.tools[0].name = "echo"
    session.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text="ok")],
        isError=False,
    )
    return session


class TestRunProbes:
    async def test_empty_probes(self):
        req = _make_request(n_probes=0)
        results = await run_probes(req)
        assert results == []

    async def test_no_endpoints(self):
        req = ProbeExecutionRequest(
            agent_id="agent-1",
            probes=[
                Probe(
                    probe_id="p0",
                    targets_subtask="s0",
                    tool="echo",
                    estimated_difficulty=0.3,
                )
            ],
            total_timeout=30,
            remotes=[],
        )
        results = await run_probes(req)
        assert len(results) == 1
        assert not results[0].success
        assert "No remote endpoints" in results[0].error_info

    @patch("src.runner.connect_mcp")
    async def test_successful_execution(self, mock_connect):
        session = _mock_session()
        mock_connect.return_value.__aenter__ = AsyncMock(return_value=session)
        mock_connect.return_value.__aexit__ = AsyncMock(return_value=False)

        req = _make_request(n_probes=2)
        results = await run_probes(req)

        assert len(results) == 2
        assert all(r.success for r in results)
        assert all(r.agent_id == "agent-1" for r in results)

    @patch("src.runner.connect_mcp")
    async def test_connection_failure(self, mock_connect):
        from src.mcp_client import MCPConnectionError

        mock_connect.side_effect = MCPConnectionError("refused")

        req = _make_request(n_probes=1)
        results = await run_probes(req)

        assert len(results) == 1
        assert not results[0].success
        assert "refused" in results[0].error_info

    async def test_total_timeout(self):
        """Total timeout returns error results for all probes."""
        req = _make_request(n_probes=2, total_timeout=1)

        # Patch connect_mcp to hang
        async def hang(*args, **kwargs):
            await asyncio.sleep(100)

        ctx = AsyncMock()
        ctx.__aenter__ = hang

        with patch("src.runner.connect_mcp", return_value=ctx):
            results = await run_probes(req)

        assert len(results) == 2
        assert all(not r.success for r in results)
        assert all("timeout" in r.error_info.lower() for r in results)

    @patch("src.runner.connect_mcp")
    async def test_legacy_url_fallback(self, mock_connect):
        session = _mock_session()
        mock_connect.return_value.__aenter__ = AsyncMock(return_value=session)
        mock_connect.return_value.__aexit__ = AsyncMock(return_value=False)

        req = ProbeExecutionRequest(
            agent_id="agent-1",
            probes=[
                Probe(
                    probe_id="p0",
                    targets_subtask="s0",
                    tool="echo",
                    estimated_difficulty=0.3,
                )
            ],
            total_timeout=30,
            mcp_server_url="http://old-server/mcp",
        )
        results = await run_probes(req)
        assert len(results) == 1
        # Should have used the legacy URL via select_endpoint
