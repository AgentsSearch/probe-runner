"""MCP connection factory — selects transport by endpoint type."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.client.sse import sse_client

from src.models import RemoteEndpoint

logger = logging.getLogger(__name__)


class MCPConnectionError(Exception):
    """Raised when we cannot establish an MCP session."""


@asynccontextmanager
async def connect_mcp(endpoint: RemoteEndpoint) -> AsyncIterator[ClientSession]:
    """Open an MCP ClientSession using the appropriate transport.

    Supports:
      - "streamable-http" → streamablehttp_client
      - "sse"             → sse_client
    """
    logger.info("Connecting to %s via %s", endpoint.url, endpoint.type)

    try:
        if endpoint.type == "streamable-http":
            async with streamablehttp_client(endpoint.url) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session
        elif endpoint.type == "sse":
            async with sse_client(endpoint.url) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session
        else:
            raise MCPConnectionError(f"Unknown transport type: {endpoint.type}")
    except MCPConnectionError:
        raise
    except Exception as exc:
        raise MCPConnectionError(
            f"Failed to connect to {endpoint.url} via {endpoint.type}: {exc}"
        ) from exc


def select_endpoint(
    remotes: list[RemoteEndpoint],
    legacy_url: str | None = None,
) -> RemoteEndpoint:
    """Pick the best endpoint from a list of remotes.

    Preference: streamable-http > sse > legacy_url (as streamable-http).
    """
    if remotes:
        # Prefer streamable-http
        for ep in remotes:
            if ep.type == "streamable-http":
                return ep
        return remotes[0]

    if legacy_url:
        return RemoteEndpoint(type="streamable-http", url=legacy_url)

    raise MCPConnectionError("No remote endpoints provided")
