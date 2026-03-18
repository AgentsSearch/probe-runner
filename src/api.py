"""FastAPI application: POST /execute, GET /health."""

from __future__ import annotations

import logging

from fastapi import FastAPI

from src.models import ProbeExecutionRequest, ProbeExecutionResult
from src.runner import run_probes

logger = logging.getLogger(__name__)

app = FastAPI(title="Probe Runner", version="0.1.0")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/execute", response_model=list[ProbeExecutionResult])
async def execute(request: ProbeExecutionRequest) -> list[ProbeExecutionResult]:
    """Execute probes against an MCP agent and return results."""
    logger.info(
        "Executing %d probes for agent %s",
        len(request.probes),
        request.agent_id,
    )
    results = await run_probes(request)
    logger.info(
        "Completed %d/%d probes successfully for agent %s",
        sum(1 for r in results if r.success),
        len(results),
        request.agent_id,
    )
    return results
