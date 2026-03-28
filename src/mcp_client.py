"""MCP connection factory — selects transport by endpoint type."""

from __future__ import annotations

import base64
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.client.sse import sse_client

from src.auth_registry import get_auth_headers, get_oauth_provider, get_smithery_config
from src.models import RemoteEndpoint

logger = logging.getLogger(__name__)

SMITHERY_HOSTS = {"server.smithery.ai"}
SMITHERY_SUFFIX = ".run.tools"


def _is_smithery(hostname: str | None) -> bool:
    """Check if hostname is a Smithery-hosted endpoint."""
    if not hostname:
        return False
    return hostname in SMITHERY_HOSTS or hostname.endswith(SMITHERY_SUFFIX)


def _prepare_smithery_url(url: str) -> str:
    """Inject SMITHERY_API_KEY into the URL query params if it's a Smithery endpoint."""
    parsed = urlparse(url)
    if not _is_smithery(parsed.hostname):
        return url

    api_key = os.environ.get("SMITHERY_API_KEY")
    if not api_key:
        raise MCPConnectionError(
            "SMITHERY_API_KEY env var is required for Smithery-hosted MCP servers"
        )

    qs = parse_qs(parsed.query)
    if "api_key" not in qs:
        qs["api_key"] = [api_key]
        logger.info("Injected Smithery API key for %s", parsed.hostname)

    # Inject per-service config if registered and not already present
    if "config" not in qs:
        config = get_smithery_config(url)
        if config is not None:
            config_b64 = base64.b64encode(json.dumps(config).encode()).decode()
            qs["config"] = [config_b64]
            logger.info("Injected Smithery config for %s", parsed.hostname)

    new_query = urlencode(qs, doseq=True)
    parsed = parsed._replace(query=new_query)
    return urlunparse(parsed)


class MCPConnectionError(Exception):
    """Raised when we cannot establish an MCP session."""


@asynccontextmanager
async def connect_mcp(endpoint: RemoteEndpoint) -> AsyncIterator[ClientSession]:
    """Open an MCP ClientSession using the appropriate transport.

    Supports:
      - "streamable-http" → streamablehttp_client
      - "sse"             → sse_client
    """
    url = _prepare_smithery_url(endpoint.url)
    auto_headers = get_auth_headers(url)
    headers = {**auto_headers, **(endpoint.headers or {})}
    if headers:
        logger.info("Connecting to %s via %s (with custom headers: %s)",
                     _mask_url(url), endpoint.type, list(headers.keys()))
    else:
        logger.info("Connecting to %s via %s", _mask_url(url), endpoint.type)

    oauth_provider = get_oauth_provider(url)

    try:
        if endpoint.type == "streamable-http":
            kwargs = {}
            if headers:
                kwargs["headers"] = headers
            if oauth_provider:
                kwargs["auth"] = oauth_provider
            async with streamablehttp_client(url, **kwargs) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session
        elif endpoint.type == "sse":
            kwargs = {}
            if headers:
                kwargs["headers"] = headers
            if oauth_provider:
                kwargs["auth"] = oauth_provider
            async with sse_client(url, **kwargs) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session
        else:
            raise MCPConnectionError(f"Unknown transport type: {endpoint.type}")
    except MCPConnectionError:
        raise
    except BaseException as exc:
        detail = _unwrap_exception(exc)
        raise MCPConnectionError(
            f"Failed to connect to {endpoint.url} via {endpoint.type}: {detail}"
        ) from exc


def select_endpoint(
    remotes: list[RemoteEndpoint],
    legacy_url: str | None = None,
) -> RemoteEndpoint:
    """Pick the best endpoint from a list of remotes.

    Preference: streamable-http > sse > legacy_url (as streamable-http).
    """
    endpoints = rank_endpoints(remotes, legacy_url)
    if not endpoints:
        raise MCPConnectionError("No remote endpoints provided")
    return endpoints[0]


def rank_endpoints(
    remotes: list[RemoteEndpoint],
    legacy_url: str | None = None,
) -> list[RemoteEndpoint]:
    """Return all endpoints ordered by preference (streamable-http first).

    Used by the runner for fallback: try each in order until one works.
    """
    if not remotes and not legacy_url:
        return []

    ranked: list[RemoteEndpoint] = []
    # Prefer streamable-http, then others
    for ep in remotes:
        if ep.type == "streamable-http":
            ranked.insert(0, ep)
        else:
            ranked.append(ep)

    if legacy_url:
        ranked.append(RemoteEndpoint(type="streamable-http", url=legacy_url))

    return ranked


def _unwrap_exception(exc: BaseException) -> str:
    """Recursively unwrap ExceptionGroups to extract the root cause message."""
    if isinstance(exc, BaseExceptionGroup):
        parts = []
        for sub in exc.exceptions:
            parts.append(_unwrap_exception(sub))
        return "; ".join(parts)

    # Extract HTTP response body from httpx.HTTPStatusError
    try:
        from httpx import HTTPStatusError
        if isinstance(exc, HTTPStatusError) and exc.response is not None:
            try:
                body = exc.response.text[:500]
            except Exception:
                body = ""
            status = exc.response.status_code
            if body:
                return f"HTTPStatusError: {status} — {body}"
            return f"HTTPStatusError: {status} for {exc.request.url}"
    except ImportError:
        pass

    return f"{type(exc).__name__}: {exc}"


def _mask_url(url: str) -> str:
    """Redact api_key and config query params from URL for safe logging."""
    parsed = urlparse(url)
    if "api_key" not in parsed.query and "config" not in parsed.query:
        return url
    qs = parse_qs(parsed.query)
    if "api_key" in qs:
        qs["api_key"] = [v[:4] + "****" for v in qs["api_key"]]
    if "config" in qs:
        qs["config"] = ["****"]
    masked = parsed._replace(query=urlencode(qs, doseq=True))
    return urlunparse(masked)
