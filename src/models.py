"""Pydantic v2 models mirroring probing-pipeline data contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# ── Shared types ──────────────────────────────────────────────────────────────


class RemoteEndpoint(BaseModel):
    type: Literal["streamable-http", "sse"]
    url: str
    headers: dict[str, str] = {}


class RubricDimension(BaseModel):
    name: str
    weight: float = Field(ge=0, le=1)
    criteria: str
    pass_threshold: str


# ── Request models ────────────────────────────────────────────────────────────


class Probe(BaseModel):
    probe_id: str
    targets_subtask: str
    tool: str
    arguments: dict[str, Any] = {}
    estimated_difficulty: float = Field(ge=0, le=1)
    discrimination: float = 1.0
    rubric: list[RubricDimension] = []
    timeout_seconds: int = 30
    priority: Literal["PRIMARY", "SECONDARY"] = "PRIMARY"


class ProbeExecutionRequest(BaseModel):
    agent_id: str
    probes: list[Probe]
    total_timeout: int = 120
    remotes: list[RemoteEndpoint] = []
    mcp_server_url: str | None = None  # legacy fallback


# ── Response models ───────────────────────────────────────────────────────────


class ActionStep(BaseModel):
    action: str
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    result: Any = None
    error: str | None = None
    latency_ms: int = 0


class ProbeExecutionResult(BaseModel):
    agent_id: str
    probe_id: str
    output: Any = None
    trajectory: list[ActionStep] = []
    latency_ms: int = 0
    success: bool = False
    error_info: str | None = None
