"""Tests for MCP client helpers (Smithery URL handling, endpoint selection, connect_mcp)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlparse

import pytest

from src.mcp_client import MCPConnectionError, _mask_url, _prepare_smithery_url, connect_mcp, rank_endpoints, select_endpoint
from src.models import RemoteEndpoint


# ── _prepare_smithery_url ────────────────────────────────────────────────────


class TestPrepareSmitheryUrl:
    def test_non_smithery_url_unchanged(self):
        url = "https://example.com/mcp"
        assert _prepare_smithery_url(url) == url

    def test_smithery_url_without_env_raises(self):
        url = "https://server.smithery.ai/@author/server/mcp"
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(MCPConnectionError, match="SMITHERY_API_KEY"):
                _prepare_smithery_url(url)

    def test_smithery_url_injects_api_key(self):
        url = "https://server.smithery.ai/@author/server/mcp"
        with patch.dict(os.environ, {"SMITHERY_API_KEY": "test-key-123"}):
            result = _prepare_smithery_url(url)

        parsed = urlparse(result)
        qs = parse_qs(parsed.query)
        assert qs["api_key"] == ["test-key-123"]
        assert parsed.hostname == "server.smithery.ai"
        assert parsed.path == "/@author/server/mcp"

    def test_smithery_url_preserves_existing_api_key(self):
        url = "https://server.smithery.ai/@a/s/mcp?api_key=already-set"
        with patch.dict(os.environ, {"SMITHERY_API_KEY": "should-not-override"}):
            result = _prepare_smithery_url(url)

        qs = parse_qs(urlparse(result).query)
        assert qs["api_key"] == ["already-set"]

    def test_smithery_url_preserves_existing_query_params(self):
        url = "https://server.smithery.ai/@a/s/mcp?config=abc123"
        with patch.dict(os.environ, {"SMITHERY_API_KEY": "key"}):
            result = _prepare_smithery_url(url)

        qs = parse_qs(urlparse(result).query)
        assert qs["config"] == ["abc123"]
        assert qs["api_key"] == ["key"]

    def test_run_tools_url_injects_api_key(self):
        url = "https://npm-sentinel-mcp--nekzus.run.tools"
        with patch.dict(os.environ, {"SMITHERY_API_KEY": "smithery-key-456"}):
            result = _prepare_smithery_url(url)

        parsed = urlparse(result)
        qs = parse_qs(parsed.query)
        assert qs["api_key"] == ["smithery-key-456"]
        assert parsed.hostname == "npm-sentinel-mcp--nekzus.run.tools"

    def test_run_tools_url_without_env_raises(self):
        url = "https://some-server--author.run.tools"
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(MCPConnectionError, match="SMITHERY_API_KEY"):
                _prepare_smithery_url(url)

    def test_run_tools_url_preserves_existing_api_key(self):
        url = "https://server--ns.run.tools?api_key=already-set"
        with patch.dict(os.environ, {"SMITHERY_API_KEY": "should-not-override"}):
            result = _prepare_smithery_url(url)

        qs = parse_qs(urlparse(result).query)
        assert qs["api_key"] == ["already-set"]

    def test_injects_config_from_registry(self):
        url = "https://brave.run.tools"
        with (
            patch.dict(os.environ, {"SMITHERY_API_KEY": "sk-123"}),
            patch(
                "src.mcp_client.get_smithery_config",
                return_value={"braveApiKey": "bk-abc"},
            ),
        ):
            result = _prepare_smithery_url(url)

        import base64
        qs = parse_qs(urlparse(result).query)
        assert qs["api_key"] == ["sk-123"]
        decoded = json.loads(base64.b64decode(qs["config"][0]))
        assert decoded == {"braveApiKey": "bk-abc"}

    def test_no_config_when_registry_returns_none(self):
        url = "https://npm-sentinel-mcp--nekzus.run.tools"
        with (
            patch.dict(os.environ, {"SMITHERY_API_KEY": "sk-123"}),
            patch("src.mcp_client.get_smithery_config", return_value=None),
        ):
            result = _prepare_smithery_url(url)

        qs = parse_qs(urlparse(result).query)
        assert "config" not in qs

    def test_preserves_existing_config_param(self):
        url = "https://brave.run.tools?config=existing"
        with (
            patch.dict(os.environ, {"SMITHERY_API_KEY": "sk-123"}),
            patch(
                "src.mcp_client.get_smithery_config",
                return_value={"braveApiKey": "bk-abc"},
            ),
        ):
            result = _prepare_smithery_url(url)

        qs = parse_qs(urlparse(result).query)
        assert qs["config"] == ["existing"]


# ── _mask_url ───────────────────────────────────────────────────────────────


class TestMaskUrl:
    def test_redacts_config_param(self):
        url = "https://brave.run.tools?api_key=sk-12345&config=eyJicmF2ZUFwaUtleSI6ImJrLTEyMyJ9"
        result = _mask_url(url)
        qs = parse_qs(urlparse(result).query)
        assert qs["api_key"] == ["sk-1****"]
        assert qs["config"] == ["****"]

    def test_no_sensitive_params_unchanged(self):
        url = "https://example.com/mcp?foo=bar"
        assert _mask_url(url) == url


# ── select_endpoint ──────────────────────────────────────────────────────────


class TestSelectEndpoint:
    def test_prefers_streamable_http(self):
        remotes = [
            RemoteEndpoint(type="sse", url="https://a.com/sse"),
            RemoteEndpoint(type="streamable-http", url="https://a.com/mcp"),
        ]
        ep = select_endpoint(remotes)
        assert ep.type == "streamable-http"

    def test_falls_back_to_first_remote(self):
        remotes = [RemoteEndpoint(type="sse", url="https://a.com/sse")]
        ep = select_endpoint(remotes)
        assert ep.type == "sse"

    def test_legacy_url_fallback(self):
        ep = select_endpoint([], legacy_url="https://a.com/mcp")
        assert ep.type == "streamable-http"
        assert ep.url == "https://a.com/mcp"

    def test_no_endpoints_raises(self):
        with pytest.raises(MCPConnectionError, match="No remote endpoints"):
            select_endpoint([])


# ── rank_endpoints ───────────────────────────────────────────────────────────


class TestRankEndpoints:
    def test_streamable_http_first(self):
        remotes = [
            RemoteEndpoint(type="sse", url="https://a.com/sse"),
            RemoteEndpoint(type="streamable-http", url="https://a.com/mcp"),
        ]
        ranked = rank_endpoints(remotes)
        assert ranked[0].type == "streamable-http"
        assert ranked[1].type == "sse"

    def test_preserves_all_endpoints(self):
        remotes = [
            RemoteEndpoint(type="sse", url="https://a.com/sse"),
            RemoteEndpoint(type="streamable-http", url="https://a.com/mcp"),
        ]
        ranked = rank_endpoints(remotes)
        assert len(ranked) == 2

    def test_legacy_url_appended(self):
        ranked = rank_endpoints([], legacy_url="https://a.com/mcp")
        assert len(ranked) == 1
        assert ranked[0].type == "streamable-http"
        assert ranked[0].url == "https://a.com/mcp"

    def test_legacy_url_after_remotes(self):
        remotes = [RemoteEndpoint(type="sse", url="https://a.com/sse")]
        ranked = rank_endpoints(remotes, legacy_url="https://a.com/mcp")
        assert len(ranked) == 2
        assert ranked[0].type == "sse"
        assert ranked[1].url == "https://a.com/mcp"

    def test_empty(self):
        assert rank_endpoints([]) == []


# ── connect_mcp ──────────────────────────────────────────────────────────────


class TestConnectMcp:
    @patch("src.mcp_client.streamablehttp_client")
    async def test_streamable_http_initializes_session(self, mock_transport):
        mock_session = AsyncMock()
        mock_read = MagicMock()
        mock_write = MagicMock()

        mock_transport.return_value.__aenter__ = AsyncMock(
            return_value=(mock_read, mock_write, None)
        )
        mock_transport.return_value.__aexit__ = AsyncMock(return_value=False)

        with patch("src.mcp_client.ClientSession") as mock_cs:
            mock_cs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value.__aexit__ = AsyncMock(return_value=False)

            endpoint = RemoteEndpoint(type="streamable-http", url="https://example.com/mcp")
            async with connect_mcp(endpoint) as session:
                assert session == mock_session

            mock_session.initialize.assert_awaited_once()

    @patch("src.mcp_client.sse_client")
    async def test_sse_initializes_session(self, mock_transport):
        mock_session = AsyncMock()
        mock_read = MagicMock()
        mock_write = MagicMock()

        mock_transport.return_value.__aenter__ = AsyncMock(
            return_value=(mock_read, mock_write)
        )
        mock_transport.return_value.__aexit__ = AsyncMock(return_value=False)

        with patch("src.mcp_client.ClientSession") as mock_cs:
            mock_cs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value.__aexit__ = AsyncMock(return_value=False)

            endpoint = RemoteEndpoint(type="sse", url="https://example.com/sse")
            async with connect_mcp(endpoint) as session:
                assert session == mock_session

            mock_session.initialize.assert_awaited_once()

    @patch("src.mcp_client.streamablehttp_client")
    async def test_transport_error_wrapped(self, mock_transport):
        mock_transport.return_value.__aenter__ = AsyncMock(
            side_effect=ConnectionRefusedError("refused")
        )
        mock_transport.return_value.__aexit__ = AsyncMock(return_value=False)

        endpoint = RemoteEndpoint(type="streamable-http", url="https://example.com/mcp")
        with pytest.raises(MCPConnectionError, match="Failed to connect"):
            async with connect_mcp(endpoint):
                pass

    async def test_smithery_url_without_key_raises(self):
        endpoint = RemoteEndpoint(
            type="streamable-http",
            url="https://server.smithery.ai/@org/server/mcp",
        )
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(MCPConnectionError, match="SMITHERY_API_KEY"):
                async with connect_mcp(endpoint):
                    pass


# ── Auth registry integration ────────────────────────────────────────────────


class TestAuthHeaderInjection:
    @pytest.fixture()
    def registry_file(self, tmp_path: Path) -> Path:
        path = tmp_path / "server_auth.json"
        path.write_text(json.dumps({
            "mcp.example.com": {
                "header": "X-API-Key",
                "env_var": "EXAMPLE_API_KEY",
            },
        }))
        return path

    @patch("src.mcp_client.streamablehttp_client")
    async def test_auto_inject_reaches_transport(self, mock_transport, registry_file):
        mock_session = AsyncMock()
        mock_transport.return_value.__aenter__ = AsyncMock(
            return_value=(MagicMock(), MagicMock(), None)
        )
        mock_transport.return_value.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("src.mcp_client.ClientSession") as mock_cs,
            patch("src.mcp_client.get_auth_headers", return_value={"X-API-Key": "auto-val"}),
            patch("src.mcp_client.get_oauth_provider", return_value=None),
        ):
            mock_cs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value.__aexit__ = AsyncMock(return_value=False)

            endpoint = RemoteEndpoint(
                type="streamable-http", url="https://mcp.example.com/mcp"
            )
            async with connect_mcp(endpoint):
                pass

        # Headers kwarg should have been passed directly
        call_kwargs = mock_transport.call_args
        assert call_kwargs.kwargs.get("headers") == {"X-API-Key": "auto-val"}

    @patch("src.mcp_client.streamablehttp_client")
    async def test_explicit_headers_override_auto(self, mock_transport, registry_file):
        mock_session = AsyncMock()
        mock_transport.return_value.__aenter__ = AsyncMock(
            return_value=(MagicMock(), MagicMock(), None)
        )
        mock_transport.return_value.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("src.mcp_client.ClientSession") as mock_cs,
            patch(
                "src.mcp_client.get_auth_headers",
                return_value={"X-API-Key": "auto-val"},
            ),
            patch("src.mcp_client.get_oauth_provider", return_value=None),
        ):
            mock_cs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value.__aexit__ = AsyncMock(return_value=False)

            endpoint = RemoteEndpoint(
                type="streamable-http",
                url="https://mcp.example.com/mcp",
                headers={"X-API-Key": "explicit-val"},
            )
            async with connect_mcp(endpoint):
                pass

        call_kwargs = mock_transport.call_args
        assert call_kwargs.kwargs.get("headers") == {"X-API-Key": "explicit-val"}

    @patch("src.mcp_client.streamablehttp_client")
    async def test_unknown_server_no_injection(self, mock_transport):
        mock_session = AsyncMock()
        mock_transport.return_value.__aenter__ = AsyncMock(
            return_value=(MagicMock(), MagicMock(), None)
        )
        mock_transport.return_value.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("src.mcp_client.ClientSession") as mock_cs,
            patch("src.mcp_client.get_auth_headers", return_value={}),
            patch("src.mcp_client.get_oauth_provider", return_value=None),
        ):
            mock_cs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value.__aexit__ = AsyncMock(return_value=False)

            endpoint = RemoteEndpoint(
                type="streamable-http", url="https://unknown.host.com/mcp"
            )
            async with connect_mcp(endpoint):
                pass

        call_kwargs = mock_transport.call_args
        # No headers kwarg when no headers
        assert call_kwargs.kwargs.get("headers") is None


# ── OAuth auth kwarg injection ───────────────────────────────────────────────


class TestOAuthAuthInjection:
    @patch("src.mcp_client.streamablehttp_client")
    async def test_oauth_auth_kwarg_passed_to_streamable_http(self, mock_transport):
        mock_session = AsyncMock()
        fake_provider = MagicMock()

        mock_transport.return_value.__aenter__ = AsyncMock(
            return_value=(MagicMock(), MagicMock(), None)
        )
        mock_transport.return_value.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("src.mcp_client.ClientSession") as mock_cs,
            patch("src.mcp_client.get_auth_headers", return_value={}),
            patch("src.mcp_client.get_oauth_provider", return_value=fake_provider),
        ):
            mock_cs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value.__aexit__ = AsyncMock(return_value=False)

            endpoint = RemoteEndpoint(
                type="streamable-http", url="https://mcp.stripe.com/mcp"
            )
            async with connect_mcp(endpoint):
                pass

        call_kwargs = mock_transport.call_args
        assert call_kwargs.kwargs.get("auth") is fake_provider

    @patch("src.mcp_client.sse_client")
    async def test_oauth_auth_kwarg_passed_to_sse(self, mock_transport):
        mock_session = AsyncMock()
        fake_provider = MagicMock()

        mock_transport.return_value.__aenter__ = AsyncMock(
            return_value=(MagicMock(), MagicMock())
        )
        mock_transport.return_value.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("src.mcp_client.ClientSession") as mock_cs,
            patch("src.mcp_client.get_auth_headers", return_value={}),
            patch("src.mcp_client.get_oauth_provider", return_value=fake_provider),
        ):
            mock_cs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value.__aexit__ = AsyncMock(return_value=False)

            endpoint = RemoteEndpoint(type="sse", url="https://mcp.stripe.com/sse")
            async with connect_mcp(endpoint):
                pass

        call_kwargs = mock_transport.call_args
        assert call_kwargs.kwargs.get("auth") is fake_provider

    @patch("src.mcp_client.streamablehttp_client")
    async def test_no_auth_kwarg_when_provider_is_none(self, mock_transport):
        mock_session = AsyncMock()

        mock_transport.return_value.__aenter__ = AsyncMock(
            return_value=(MagicMock(), MagicMock(), None)
        )
        mock_transport.return_value.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("src.mcp_client.ClientSession") as mock_cs,
            patch("src.mcp_client.get_auth_headers", return_value={}),
            patch("src.mcp_client.get_oauth_provider", return_value=None),
        ):
            mock_cs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value.__aexit__ = AsyncMock(return_value=False)

            endpoint = RemoteEndpoint(
                type="streamable-http", url="https://example.com/mcp"
            )
            async with connect_mcp(endpoint):
                pass

        call_kwargs = mock_transport.call_args
        assert "auth" not in call_kwargs.kwargs
