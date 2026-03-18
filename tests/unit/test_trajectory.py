"""Tests for trajectory recording helpers."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

from mcp.types import CallToolResult, TextContent, ImageContent, EmbeddedResource

from src.trajectory import extract_output, make_step, StepTimer


class TestMakeStep:
    def test_minimal(self):
        step = make_step("list_tools")
        assert step.action == "list_tools"
        assert step.tool_name is None
        assert step.latency_ms == 0

    def test_full(self):
        step = make_step(
            "call_tool",
            tool_name="echo",
            arguments={"msg": "hi"},
            result="hi",
            latency_ms=50,
        )
        assert step.tool_name == "echo"
        assert step.result == "hi"

    def test_error(self):
        step = make_step("error", error="connection lost")
        assert step.error == "connection lost"


class TestExtractOutput:
    def test_single_text(self):
        result = CallToolResult(content=[TextContent(type="text", text="hello world")])
        assert extract_output(result) == "hello world"

    def test_multiple_text(self):
        result = CallToolResult(
            content=[
                TextContent(type="text", text="line1"),
                TextContent(type="text", text="line2"),
            ]
        )
        output = extract_output(result)
        assert output == ["line1", "line2"]

    def test_image_content(self):
        result = CallToolResult(
            content=[ImageContent(type="image", mimeType="image/png", data="base64data")]
        )
        output = extract_output(result)
        assert output["type"] == "image"
        assert output["mimeType"] == "image/png"

    def test_empty_content(self):
        result = CallToolResult(content=[])
        assert extract_output(result) is None

    def test_single_item_content(self):
        """Single text content returns the string directly, not a list."""
        result = CallToolResult(content=[TextContent(type="text", text="only")])
        assert extract_output(result) == "only"

    def test_mixed_content(self):
        result = CallToolResult(
            content=[
                TextContent(type="text", text="info"),
                ImageContent(type="image", mimeType="image/jpeg", data="data"),
            ]
        )
        output = extract_output(result)
        assert len(output) == 2
        assert output[0] == "info"
        assert output[1]["type"] == "image"


class TestStepTimer:
    def test_measures_time(self):
        with StepTimer() as t:
            time.sleep(0.05)
        assert t.elapsed_ms >= 40  # Allow some slack

    def test_zero_on_fast_op(self):
        with StepTimer() as t:
            pass
        assert t.elapsed_ms >= 0
        assert t.elapsed_ms < 50
