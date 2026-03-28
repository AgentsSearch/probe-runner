"""Append failed probe results to a JSONL log file."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from src.models import ProbeExecutionResult

logger = logging.getLogger(__name__)

FAILURE_LOG_PATH = Path("logs/failed_probes.jsonl")


def log_failure(result: ProbeExecutionResult, *, server_url: str | None = None) -> None:
    """Append a single failed probe result as one JSON line.

    IO errors are caught and logged — failure logging must never crash a probe run.
    """
    try:
        record = result.model_dump()
        record["timestamp"] = datetime.now(timezone.utc).isoformat()
        record["server_url"] = server_url

        FAILURE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with FAILURE_LOG_PATH.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception:
        logger.exception("Failed to write failure log for probe %s", result.probe_id)
