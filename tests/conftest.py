"""Shared test fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.models import ProbeExecutionRequest, Probe, RemoteEndpoint

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_request() -> ProbeExecutionRequest:
    """Load sample probe execution request from fixtures."""
    data = json.loads((FIXTURES_DIR / "sample_probes.json").read_text())
    return ProbeExecutionRequest(**data)


@pytest.fixture
def sample_probe() -> Probe:
    """A single sample probe."""
    return Probe(
        probe_id="test-probe-001",
        targets_subtask="subtask-1",
        tool="echo",
        arguments={"message": "hello"},
        estimated_difficulty=0.3,
        discrimination=1.0,
        rubric=[],
        timeout_seconds=10,
    )


@pytest.fixture
def sample_endpoint() -> RemoteEndpoint:
    return RemoteEndpoint(type="streamable-http", url="http://localhost:9000/mcp")
