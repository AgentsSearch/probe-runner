"""End-to-end tests against a real Smithery-hosted MCP server.

Requires SMITHERY_API_KEY env var. Skipped automatically if not set.
Uses @smithery-ai/server-sequential-thinking (no extra config needed).
"""

from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv
from httpx import AsyncClient, ASGITransport

from src.api import app

load_dotenv()

SMITHERY_API_KEY = os.environ.get("SMITHERY_API_KEY")
SMITHERY_SERVER_URL = (
    "https://server.smithery.ai/@smithery-ai/server-sequential-thinking/mcp"
)

pytestmark = pytest.mark.skipif(
    not SMITHERY_API_KEY,
    reason="SMITHERY_API_KEY not set — skipping e2e tests",
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _payload(probes: list[dict], total_timeout: int = 60) -> dict:
    return {
        "agent_id": "e2e-test-agent",
        "probes": probes,
        "total_timeout": total_timeout,
        "remotes": [{"type": "streamable-http", "url": SMITHERY_SERVER_URL}],
    }


async def _post_execute(payload: dict) -> dict:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/execute", json=payload, timeout=60)
    assert resp.status_code == 200
    return resp.json()


# ── Tests ────────────────────────────────────────────────────────────────────


class TestSmitheryE2E:
    async def test_single_probe_success(self):
        """Execute a single probe against the real sequential-thinking server."""
        payload = _payload([
            {
                "probe_id": "e2e-seq-1",
                "targets_subtask": "sequential-thinking",
                "tool": "sequentialthinking",
                "arguments": {
                    "thought": "What is 2+2?",
                    "nextThoughtNeeded": False,
                    "thoughtNumber": 1,
                    "totalThoughts": 1,
                },
                "estimated_difficulty": 0.1,
                "timeout_seconds": 30,
            }
        ])

        results = await _post_execute(payload)

        assert len(results) == 1
        r = results[0]
        assert r["success"] is True
        assert r["agent_id"] == "e2e-test-agent"
        assert r["probe_id"] == "e2e-seq-1"
        assert r["output"] is not None
        assert r["latency_ms"] > 0
        # Trajectory should have list_tools + call_tool
        assert len(r["trajectory"]) == 2
        assert r["trajectory"][0]["action"] == "list_tools"
        assert r["trajectory"][1]["action"] == "call_tool"
        assert r["trajectory"][1]["tool_name"] == "sequentialthinking"

    async def test_tool_not_found_on_real_server(self):
        """Probe targeting a non-existent tool returns a clear error."""
        payload = _payload([
            {
                "probe_id": "e2e-missing",
                "targets_subtask": "missing",
                "tool": "nonexistent_tool_xyz",
                "arguments": {},
                "estimated_difficulty": 0.5,
                "timeout_seconds": 15,
            }
        ])

        results = await _post_execute(payload)

        assert len(results) == 1
        r = results[0]
        assert r["success"] is False
        assert "not found" in r["error_info"]

    async def test_multiple_probes_concurrent(self):
        """Multiple probes run concurrently against the same real session."""
        probes = [
            {
                "probe_id": f"e2e-batch-{i}",
                "targets_subtask": "sequential-thinking",
                "tool": "sequentialthinking",
                "arguments": {
                    "thought": f"Step {i}: thinking about item {i}",
                    "nextThoughtNeeded": False,
                    "thoughtNumber": 1,
                    "totalThoughts": 1,
                },
                "estimated_difficulty": 0.2,
                "timeout_seconds": 30,
            }
            for i in range(3)
        ]
        payload = _payload(probes)

        results = await _post_execute(payload)

        assert len(results) == 3
        assert all(r["success"] for r in results)
        probe_ids = {r["probe_id"] for r in results}
        assert probe_ids == {"e2e-batch-0", "e2e-batch-1", "e2e-batch-2"}

    async def test_mixed_success_and_failure(self):
        """Batch with one valid and one invalid probe."""
        probes = [
            {
                "probe_id": "e2e-valid",
                "targets_subtask": "sequential-thinking",
                "tool": "sequentialthinking",
                "arguments": {
                    "thought": "Valid thought",
                    "nextThoughtNeeded": False,
                    "thoughtNumber": 1,
                    "totalThoughts": 1,
                },
                "estimated_difficulty": 0.1,
                "timeout_seconds": 30,
            },
            {
                "probe_id": "e2e-invalid",
                "targets_subtask": "missing",
                "tool": "this_tool_does_not_exist",
                "arguments": {},
                "estimated_difficulty": 0.5,
                "timeout_seconds": 15,
            },
        ]
        payload = _payload(probes)

        results = await _post_execute(payload)

        assert len(results) == 2
        by_id = {r["probe_id"]: r for r in results}
        assert by_id["e2e-valid"]["success"] is True
        assert by_id["e2e-invalid"]["success"] is False

    async def test_smithery_api_key_injected_automatically(self):
        """The URL has no api_key param — it should be injected from env."""
        # The SMITHERY_SERVER_URL does NOT contain api_key; our _prepare_smithery_url injects it
        payload = _payload([
            {
                "probe_id": "e2e-auto-key",
                "targets_subtask": "sequential-thinking",
                "tool": "sequentialthinking",
                "arguments": {
                    "thought": "Testing auto key injection",
                    "nextThoughtNeeded": False,
                    "thoughtNumber": 1,
                    "totalThoughts": 1,
                },
                "estimated_difficulty": 0.1,
                "timeout_seconds": 30,
            }
        ])

        results = await _post_execute(payload)

        assert len(results) == 1
        assert results[0]["success"] is True

    async def test_tool_discovery(self):
        """Verify list_tools trajectory step contains the expected tool."""
        payload = _payload([
            {
                "probe_id": "e2e-discover",
                "targets_subtask": "sequential-thinking",
                "tool": "sequentialthinking",
                "arguments": {
                    "thought": "Discovery test",
                    "nextThoughtNeeded": False,
                    "thoughtNumber": 1,
                    "totalThoughts": 1,
                },
                "estimated_difficulty": 0.1,
                "timeout_seconds": 30,
            }
        ])

        results = await _post_execute(payload)

        r = results[0]
        list_tools_step = r["trajectory"][0]
        assert "sequentialthinking" in list_tools_step["result"]
