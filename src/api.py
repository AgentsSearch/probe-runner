"""FastAPI application: POST /execute, GET /health."""

from __future__ import annotations

import logging
import time

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.failure_logger import log_failure
from src.models import ProbeExecutionRequest, ProbeExecutionResult
from src.runner import run_probes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Probe Runner", version="0.1.0")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.monotonic()
    logger.info("→ %s %s", request.method, request.url.path)
    try:
        response = await call_next(request)
        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.info("← %s %s %d (%dms)", request.method, request.url.path, response.status_code, elapsed_ms)
        return response
    except Exception as exc:
        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.exception("← %s %s FAILED (%dms): %s", request.method, request.url.path, elapsed_ms, exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/execute", response_model=list[ProbeExecutionResult])
async def execute(request: ProbeExecutionRequest) -> list[ProbeExecutionResult]:
    """Execute probes against an MCP agent and return results."""
    logger.info(
        "Executing %d probes for agent %s | remotes=%s | total_timeout=%ds",
        len(request.probes),
        request.agent_id,
        [r.url for r in request.remotes],
        request.total_timeout,
    )
    for p in request.probes:
        logger.info(
            "  probe %s: tool=%s timeout=%ds args=%s",
            p.probe_id,
            p.tool,
            p.timeout_seconds,
            p.arguments,
        )

    results = await run_probes(request)

    for r in results:
        if r.success:
            logger.info(
                "  ✓ probe %s succeeded (%dms) output=%s",
                r.probe_id,
                r.latency_ms,
                _truncate(r.output, 200),
            )
        else:
            logger.warning(
                "  ✗ probe %s failed (%dms): %s",
                r.probe_id,
                r.latency_ms,
                r.error_info,
            )

    server_url = request.remotes[0].url if request.remotes else request.mcp_server_url
    for r in results:
        if not r.success:
            log_failure(r, server_url=server_url)

    succeeded = sum(1 for r in results if r.success)
    logger.info(
        "Completed %d/%d probes for agent %s",
        succeeded,
        len(results),
        request.agent_id,
    )
    return results


def _truncate(value, max_len: int = 200) -> str:
    s = str(value)
    return s if len(s) <= max_len else s[:max_len] + "…"
