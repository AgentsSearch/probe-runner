"""Tests for src/failure_logger."""

import json
from pathlib import Path
from unittest.mock import patch

from src.failure_logger import log_failure
from src.models import ProbeExecutionResult


def _make_result(success: bool = False, error_info: str | None = "timeout") -> ProbeExecutionResult:
    return ProbeExecutionResult(
        agent_id="agent-1",
        probe_id="probe-1",
        output="some output",
        latency_ms=150,
        success=success,
        error_info=error_info,
    )


def test_writes_jsonl_line_for_failed_result(tmp_path: Path):
    log_path = tmp_path / "logs" / "failed_probes.jsonl"
    with patch("src.failure_logger.FAILURE_LOG_PATH", log_path):
        log_failure(_make_result(), server_url="https://example.com/mcp")

    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["agent_id"] == "agent-1"
    assert record["probe_id"] == "probe-1"
    assert record["success"] is False
    assert record["error_info"] == "timeout"
    assert record["server_url"] == "https://example.com/mcp"
    assert "timestamp" in record


def test_appends_multiple_lines(tmp_path: Path):
    log_path = tmp_path / "logs" / "failed_probes.jsonl"
    with patch("src.failure_logger.FAILURE_LOG_PATH", log_path):
        log_failure(_make_result())
        log_failure(_make_result())

    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 2


def test_creates_logs_dir_if_missing(tmp_path: Path):
    log_path = tmp_path / "nested" / "deep" / "failed_probes.jsonl"
    with patch("src.failure_logger.FAILURE_LOG_PATH", log_path):
        log_failure(_make_result())

    assert log_path.exists()


def test_io_error_does_not_propagate(tmp_path: Path):
    # Point to a path where parent is a file (not a dir) to trigger IO error
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    log_path = blocker / "sub" / "failed_probes.jsonl"
    with patch("src.failure_logger.FAILURE_LOG_PATH", log_path):
        log_failure(_make_result())  # should not raise


def test_server_url_none_when_omitted(tmp_path: Path):
    log_path = tmp_path / "logs" / "failed_probes.jsonl"
    with patch("src.failure_logger.FAILURE_LOG_PATH", log_path):
        log_failure(_make_result())

    record = json.loads(log_path.read_text().strip())
    assert record["server_url"] is None
