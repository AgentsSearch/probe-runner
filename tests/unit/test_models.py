"""Tests for Pydantic models — serialization round-trips and validation."""

from __future__ import annotations

import json

import pytest

from src.models import (
    ActionStep,
    Probe,
    ProbeExecutionRequest,
    ProbeExecutionResult,
    RemoteEndpoint,
    RubricDimension,
)


class TestRemoteEndpoint:
    def test_streamable_http(self):
        ep = RemoteEndpoint(type="streamable-http", url="http://localhost:9000/mcp")
        assert ep.type == "streamable-http"

    def test_sse(self):
        ep = RemoteEndpoint(type="sse", url="http://localhost:9000/sse")
        assert ep.type == "sse"

    def test_invalid_type(self):
        with pytest.raises(Exception):
            RemoteEndpoint(type="websocket", url="ws://localhost")


class TestProbe:
    def test_round_trip(self):
        p = Probe(
            probe_id="p1",
            targets_subtask="s1",
            tool="get_weather",
            arguments={"city": "London"},
            estimated_difficulty=0.5,
            discrimination=1.2,
            rubric=[
                RubricDimension(
                    name="accuracy", weight=0.6, criteria="correct", pass_threshold="ok"
                )
            ],
            timeout_seconds=15,
            priority="PRIMARY",
        )
        data = p.model_dump()
        p2 = Probe(**data)
        assert p2.probe_id == "p1"
        assert p2.arguments == {"city": "London"}

    def test_defaults(self):
        p = Probe(
            probe_id="p1",
            targets_subtask="s1",
            tool="echo",
            estimated_difficulty=0.3,
        )
        assert p.arguments == {}
        assert p.timeout_seconds == 30
        assert p.priority == "PRIMARY"

    def test_difficulty_bounds(self):
        with pytest.raises(Exception):
            Probe(probe_id="p", targets_subtask="s", tool="t", estimated_difficulty=1.5)


class TestProbeExecutionRequest:
    def test_from_json(self, sample_request):
        assert sample_request.agent_id == "test-agent-001"
        assert len(sample_request.probes) == 2
        assert sample_request.remotes[0].type == "streamable-http"

    def test_legacy_url(self):
        req = ProbeExecutionRequest(
            agent_id="a1",
            probes=[],
            mcp_server_url="http://old-server/mcp",
        )
        assert req.mcp_server_url == "http://old-server/mcp"
        assert req.remotes == []

    def test_json_round_trip(self, sample_request):
        json_str = sample_request.model_dump_json()
        req2 = ProbeExecutionRequest.model_validate_json(json_str)
        assert req2.agent_id == sample_request.agent_id
        assert len(req2.probes) == len(sample_request.probes)


class TestActionStep:
    def test_minimal(self):
        step = ActionStep(action="list_tools")
        assert step.tool_name is None
        assert step.latency_ms == 0

    def test_with_result(self):
        step = ActionStep(
            action="call_tool",
            tool_name="echo",
            arguments={"msg": "hi"},
            result="hi",
            latency_ms=42,
        )
        assert step.result == "hi"


class TestProbeExecutionResult:
    def test_success(self):
        r = ProbeExecutionResult(
            agent_id="a1",
            probe_id="p1",
            output={"temp": 20},
            trajectory=[ActionStep(action="list_tools")],
            latency_ms=100,
            success=True,
        )
        assert r.success
        assert r.error_info is None

    def test_failure(self):
        r = ProbeExecutionResult(
            agent_id="a1",
            probe_id="p1",
            success=False,
            error_info="connection refused",
        )
        assert not r.success
        assert r.output is None

    def test_json_serialization(self):
        r = ProbeExecutionResult(
            agent_id="a1",
            probe_id="p1",
            output=["result1", "result2"],
            trajectory=[
                ActionStep(action="list_tools", result=["tool1"]),
                ActionStep(action="call_tool", tool_name="tool1", result="ok"),
            ],
            latency_ms=200,
            success=True,
        )
        data = json.loads(r.model_dump_json())
        assert data["success"] is True
        assert len(data["trajectory"]) == 2
