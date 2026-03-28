"""Single-probe executor: connect → discover → call → record."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from mcp import ClientSession

from src.mcp_client import _unwrap_exception
from src.models import ActionStep, Probe, ProbeExecutionResult
from src.trajectory import extract_output, make_step, StepTimer

logger = logging.getLogger(__name__)


async def execute_probe(
    session: ClientSession,
    probe: Probe,
    agent_id: str,
) -> ProbeExecutionResult:
    """Execute a single probe against an already-connected MCP session.

    Steps:
      1. list_tools() — verify target tool exists
      2. call_tool(probe.tool, probe.arguments) — with per-probe timeout
      3. Parse CallToolResult into plain output

    Returns ProbeExecutionResult with full trajectory on success or failure.
    """
    logger.info("[%s] Starting probe: tool=%s args=%s", probe.probe_id, probe.tool, probe.arguments)
    trajectory: list[ActionStep] = []
    total_timer = StepTimer()

    try:
        with total_timer:
            # Step 1: Discover tools
            tool_names = await _discover_tools(session, trajectory)
            logger.debug("[%s] Discovered %d tools: %s", probe.probe_id, len(tool_names), sorted(tool_names))

            # Verify target tool exists
            if probe.tool not in tool_names:
                logger.warning("[%s] Tool '%s' not found in %s", probe.probe_id, probe.tool, sorted(tool_names)[:10])
                return ProbeExecutionResult(
                    agent_id=agent_id,
                    probe_id=probe.probe_id,
                    output=None,
                    trajectory=trajectory,
                    latency_ms=total_timer.elapsed_ms,
                    success=False,
                    error_info=f"Tool '{probe.tool}' not found. Available: {sorted(tool_names)[:10]}",
                )

            # Step 2: Call tool with timeout
            logger.info("[%s] Calling tool '%s' (timeout=%ds)", probe.probe_id, probe.tool, probe.timeout_seconds)
            output = await _call_tool(session, probe, trajectory)
            logger.info("[%s] Tool returned successfully", probe.probe_id)

        return ProbeExecutionResult(
            agent_id=agent_id,
            probe_id=probe.probe_id,
            output=output,
            trajectory=trajectory,
            latency_ms=total_timer.elapsed_ms,
            success=True,
        )

    except asyncio.TimeoutError:
        logger.warning("[%s] Timed out after %ds", probe.probe_id, probe.timeout_seconds)
        trajectory.append(make_step("timeout", error=f"Probe timed out after {probe.timeout_seconds}s"))
        return ProbeExecutionResult(
            agent_id=agent_id,
            probe_id=probe.probe_id,
            output=None,
            trajectory=trajectory,
            latency_ms=total_timer.elapsed_ms,
            success=False,
            error_info=f"Timeout after {probe.timeout_seconds}s",
        )
    except Exception as exc:
        detail = _unwrap_exception(exc)
        logger.error("[%s] Unexpected error: %s", probe.probe_id, detail, exc_info=True)
        trajectory.append(make_step("error", error=detail))
        return ProbeExecutionResult(
            agent_id=agent_id,
            probe_id=probe.probe_id,
            output=None,
            trajectory=trajectory,
            latency_ms=total_timer.elapsed_ms,
            success=False,
            error_info=detail,
        )


async def _discover_tools(
    session: ClientSession,
    trajectory: list[ActionStep],
) -> set[str]:
    """Call list_tools() and record the step."""
    with StepTimer() as timer:
        tools_result = await session.list_tools()

    tool_names = {t.name for t in tools_result.tools}
    trajectory.append(
        make_step(
            "list_tools",
            result=sorted(tool_names),
            latency_ms=timer.elapsed_ms,
        )
    )
    return tool_names


async def _call_tool(
    session: ClientSession,
    probe: Probe,
    trajectory: list[ActionStep],
) -> Any:
    """Call the target tool and record the step. Applies per-probe timeout."""
    with StepTimer() as timer:
        call_result = await asyncio.wait_for(
            session.call_tool(probe.tool, probe.arguments),
            timeout=probe.timeout_seconds,
        )

    output = extract_output(call_result)

    # Check if the tool itself reported an error
    if call_result.isError:
        trajectory.append(
            make_step(
                "call_tool",
                tool_name=probe.tool,
                arguments=probe.arguments,
                error=str(output),
                latency_ms=timer.elapsed_ms,
            )
        )
        raise RuntimeError(f"Tool returned error: {output}")

    trajectory.append(
        make_step(
            "call_tool",
            tool_name=probe.tool,
            arguments=probe.arguments,
            result=output,
            latency_ms=timer.elapsed_ms,
        )
    )
    return output
