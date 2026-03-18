"""Orchestrator: concurrent probe execution per agent."""

from __future__ import annotations

import asyncio
import logging

from src.models import ProbeExecutionRequest, ProbeExecutionResult
from src.mcp_client import connect_mcp, select_endpoint, MCPConnectionError
from src.executor import execute_probe

logger = logging.getLogger(__name__)

# Default limits (can be overridden via config)
DEFAULT_MAX_CONCURRENCY = 5
MAX_TOTAL_TIMEOUT = 120


async def run_probes(request: ProbeExecutionRequest) -> list[ProbeExecutionResult]:
    """Execute all probes in a request against a single MCP agent.

    Opens one MCP session, runs probes concurrently (capped by semaphore),
    and enforces a total timeout across all probes.
    """
    if not request.probes:
        return []

    total_timeout = min(request.total_timeout, MAX_TOTAL_TIMEOUT)

    try:
        return await asyncio.wait_for(
            _execute_all(request),
            timeout=total_timeout,
        )
    except asyncio.TimeoutError:
        logger.warning("Total timeout (%ds) exceeded for agent %s", total_timeout, request.agent_id)
        return [
            ProbeExecutionResult(
                agent_id=request.agent_id,
                probe_id=probe.probe_id,
                success=False,
                error_info=f"Total timeout exceeded ({total_timeout}s)",
            )
            for probe in request.probes
        ]


async def _execute_all(request: ProbeExecutionRequest) -> list[ProbeExecutionResult]:
    """Connect to the agent and run all probes concurrently."""
    try:
        endpoint = select_endpoint(request.remotes, request.mcp_server_url)
    except MCPConnectionError as exc:
        return [
            ProbeExecutionResult(
                agent_id=request.agent_id,
                probe_id=probe.probe_id,
                success=False,
                error_info=str(exc),
            )
            for probe in request.probes
        ]

    try:
        async with connect_mcp(endpoint) as session:
            sem = asyncio.Semaphore(DEFAULT_MAX_CONCURRENCY)

            async def _guarded(probe):
                async with sem:
                    return await execute_probe(session, probe, request.agent_id)

            results = await asyncio.gather(
                *[_guarded(p) for p in request.probes],
                return_exceptions=True,
            )

            # Convert any unhandled exceptions to error results
            final: list[ProbeExecutionResult] = []
            for i, r in enumerate(results):
                if isinstance(r, BaseException):
                    final.append(
                        ProbeExecutionResult(
                            agent_id=request.agent_id,
                            probe_id=request.probes[i].probe_id,
                            success=False,
                            error_info=f"Unexpected error: {r}",
                        )
                    )
                else:
                    final.append(r)
            return final

    except MCPConnectionError as exc:
        return [
            ProbeExecutionResult(
                agent_id=request.agent_id,
                probe_id=probe.probe_id,
                success=False,
                error_info=str(exc),
            )
            for probe in request.probes
        ]
