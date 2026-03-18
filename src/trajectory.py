"""Trajectory recording helpers for probe execution."""

from __future__ import annotations

import time
from typing import Any

from mcp.types import CallToolResult, TextContent, ImageContent, EmbeddedResource

from src.models import ActionStep


def make_step(
    action: str,
    *,
    tool_name: str | None = None,
    arguments: dict[str, Any] | None = None,
    result: Any = None,
    error: str | None = None,
    latency_ms: int = 0,
) -> ActionStep:
    """Create an ActionStep with the given fields."""
    return ActionStep(
        action=action,
        tool_name=tool_name,
        arguments=arguments,
        result=result,
        error=error,
        latency_ms=latency_ms,
    )


def extract_output(result: CallToolResult) -> Any:
    """Extract plain Python data from an MCP CallToolResult.

    Converts MCP content blocks into simple dicts/strings suitable for
    JSON serialization in ProbeExecutionResult.output.
    """
    if not result.content:
        return None

    extracted: list[Any] = []
    for block in result.content:
        if isinstance(block, TextContent):
            extracted.append(block.text)
        elif isinstance(block, ImageContent):
            extracted.append({"type": "image", "mimeType": block.mimeType, "data": block.data})
        elif isinstance(block, EmbeddedResource):
            extracted.append({"type": "resource", "uri": str(block.resource.uri)})
        else:
            # Unknown content type — include as dict if possible
            extracted.append(str(block))

    if len(extracted) == 1:
        return extracted[0]
    return extracted


class StepTimer:
    """Context manager that measures elapsed time in milliseconds."""

    def __init__(self) -> None:
        self.start: float = 0
        self.elapsed_ms: int = 0

    def __enter__(self) -> StepTimer:
        self.start = time.monotonic()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed_ms = int((time.monotonic() - self.start) * 1000)
