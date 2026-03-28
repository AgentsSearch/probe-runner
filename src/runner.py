"""Orchestrator: concurrent probe execution per agent."""

from __future__ import annotations

import asyncio
import logging

from src.models import ProbeExecutionRequest, ProbeExecutionResult, RemoteEndpoint
from src.mcp_client import connect_mcp, rank_endpoints, MCPConnectionError, _unwrap_exception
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
        logger.info("No probes to execute for agent %s", request.agent_id)
        return []

    total_timeout = min(request.total_timeout, MAX_TOTAL_TIMEOUT)
    logger.info("Running %d probes with total_timeout=%ds, concurrency=%d",
                len(request.probes), total_timeout, DEFAULT_MAX_CONCURRENCY)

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
    """Connect to the agent and run all probes, falling back across endpoints."""
    endpoints = rank_endpoints(request.remotes, request.mcp_server_url)
    if not endpoints:
        logger.error("No remote endpoints provided for agent %s", request.agent_id)
        return _error_results(request, "No remote endpoints provided")

    last_error: str | None = None
    for i, endpoint in enumerate(endpoints):
        logger.info("Trying endpoint %d/%d: %s (%s)",
                     i + 1, len(endpoints), endpoint.url, endpoint.type)
        try:
            return await _run_with_endpoint(request, endpoint)
        except (MCPConnectionError, _SessionCrashedError) as exc:
            last_error = str(exc)
            if isinstance(exc, _SessionCrashedError):
                logger.warning("Session crashed mid-execution on %s (%s): %s",
                               endpoint.url, endpoint.type, exc)
            else:
                logger.warning("Connection failed to %s (%s): %s",
                               endpoint.url, endpoint.type, exc)
            if i < len(endpoints) - 1:
                logger.info("Falling back to next endpoint...")

    logger.error("All %d endpoints failed for agent %s", len(endpoints), request.agent_id)
    return _error_results(request, f"All endpoints failed. Last error: {last_error}")


class _SessionCrashedError(Exception):
    """Raised when a session dies mid-execution (e.g. HTTP 400 on call_tool).

    Signals to _execute_all that the endpoint failed during probe execution,
    not during connection — so fallback to the next endpoint should be attempted.
    """

    def __init__(self, message: str):
        super().__init__(message)


async def _run_with_endpoint(
    request: ProbeExecutionRequest,
    endpoint: RemoteEndpoint,
) -> list[ProbeExecutionResult]:
    """Open a session to one endpoint and execute all probes.

    Raises MCPConnectionError if the session cannot be established.
    Raises _SessionCrashedError if the session dies mid-execution (fallback-eligible).
    """
    logger.info("Opening MCP session to %s ...", endpoint.url)
    try:
        async with connect_mcp(endpoint) as session:
            logger.info("MCP session established via %s", endpoint.type)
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
                            error_info=f"Unexpected error: {_unwrap_exception(r)}",
                        )
                    )
                else:
                    final.append(r)
            return final
    except MCPConnectionError as exc:
        # Distinguish: did we ever get a session?
        # If "Failed to connect" appears, the session opened but crashed mid-use
        # (the error comes from connect_mcp's __aexit__ wrapping the TaskGroup crash)
        msg = str(exc)
        if "Session" in msg or "400" in msg or "HTTPStatusError" in msg:
            raise _SessionCrashedError(msg) from exc
        raise


def _error_results(
    request: ProbeExecutionRequest,
    error: str,
) -> list[ProbeExecutionResult]:
    return [
        ProbeExecutionResult(
            agent_id=request.agent_id,
            probe_id=probe.probe_id,
            success=False,
            error_info=error,
        )
        for probe in request.probes
    ]
