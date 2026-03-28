"""Tests for the auth registry."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.auth_registry import get_auth_headers, get_oauth_provider, get_smithery_config, reset_registry


@pytest.fixture(autouse=True)
def _clear_registry():
    """Reset the singleton between tests."""
    reset_registry()
    yield
    reset_registry()


@pytest.fixture()
def registry_file(tmp_path: Path) -> Path:
    path = tmp_path / "server_auth.json"
    path.write_text(json.dumps({
        "mcp.example.com": {
            "auth_type": "api_key",
            "header": "X-API-Key",
            "env_var": "EXAMPLE_API_KEY",
        },
        "api.bearer.io": {
            "auth_type": "api_key",
            "header": "Authorization",
            "env_var": "BEARER_KEY",
            "prefix": "Bearer",
        },
        "apify.actor": {
            "auth_type": "api_key",
            "match": "suffix",
            "header": "Authorization",
            "prefix": "Bearer",
            "env_var": "APIFY_API_TOKEN",
        },
    }))
    return path


@pytest.fixture()
def oauth_registry_file(tmp_path: Path) -> Path:
    path = tmp_path / "server_auth.json"
    path.write_text(json.dumps({
        "mcp.stripe.com": {
            "auth_type": "oauth_client_credentials",
            "client_id_env": "STRIPE_MCP_CLIENT_ID",
            "client_secret_env": "STRIPE_MCP_CLIENT_SECRET",
        },
        "llmopt.metavert.io": {
            "auth_type": "oauth_client_credentials",
            "client_id_env": "METAVERT_MCP_CLIENT_ID",
            "client_secret_env": "METAVERT_MCP_CLIENT_SECRET",
            "scopes": "mcp:read mcp:write",
        },
        "mcp.example.com": {
            "auth_type": "api_key",
            "header": "X-API-Key",
            "env_var": "EXAMPLE_API_KEY",
        },
    }))
    return path


class TestGetAuthHeaders:
    def test_matching_hostname_returns_header(self, registry_file: Path):
        with patch.dict(os.environ, {"EXAMPLE_API_KEY": "secret123"}):
            headers = get_auth_headers("https://mcp.example.com/mcp", _path=registry_file)
        assert headers == {"X-API-Key": "secret123"}

    def test_prefix_prepended(self, registry_file: Path):
        with patch.dict(os.environ, {"BEARER_KEY": "tok_abc"}):
            headers = get_auth_headers("https://api.bearer.io/v1", _path=registry_file)
        assert headers == {"Authorization": "Bearer tok_abc"}

    def test_env_var_missing_returns_empty_and_warns(self, registry_file: Path, caplog):
        with patch.dict(os.environ, {}, clear=True):
            headers = get_auth_headers("https://mcp.example.com/mcp", _path=registry_file)
        assert headers == {}
        assert "EXAMPLE_API_KEY" in caplog.text

    def test_unknown_host_returns_empty(self, registry_file: Path):
        headers = get_auth_headers("https://unknown.host.com/mcp", _path=registry_file)
        assert headers == {}

    def test_file_missing_returns_empty(self, tmp_path: Path):
        missing = tmp_path / "does_not_exist.json"
        headers = get_auth_headers("https://mcp.example.com/mcp", _path=missing)
        assert headers == {}

    def test_caching_works(self, registry_file: Path):
        with patch.dict(os.environ, {"EXAMPLE_API_KEY": "v1"}):
            h1 = get_auth_headers("https://mcp.example.com/mcp", _path=registry_file)
        # Overwrite the file — should still use cached version
        registry_file.write_text("{}")
        with patch.dict(os.environ, {"EXAMPLE_API_KEY": "v2"}):
            h2 = get_auth_headers("https://mcp.example.com/mcp", _path=registry_file)
        assert h1 == {"X-API-Key": "v1"}
        assert h2 == {"X-API-Key": "v2"}  # env var re-read, but registry cached

    def test_suffix_match_apify(self, registry_file: Path):
        """Suffix-match entries match any subdomain ending with the key."""
        with patch.dict(os.environ, {"APIFY_API_TOKEN": "apify_api_XXXXX"}):
            headers = get_auth_headers(
                "https://mrbridge--lol-mcp-server.apify.actor/mcp", _path=registry_file
            )
        assert headers == {"Authorization": "Bearer apify_api_XXXXX"}

    def test_suffix_match_different_subdomain(self, registry_file: Path):
        with patch.dict(os.environ, {"APIFY_API_TOKEN": "tok"}):
            headers = get_auth_headers(
                "https://another-server.apify.actor/mcp", _path=registry_file
            )
        assert headers == {"Authorization": "Bearer tok"}

    def test_suffix_match_no_env_var(self, registry_file: Path, caplog):
        with patch.dict(os.environ, {}, clear=True):
            headers = get_auth_headers(
                "https://foo.apify.actor/mcp", _path=registry_file
            )
        assert headers == {}
        assert "APIFY_API_TOKEN" in caplog.text

    def test_skips_oauth_entries(self, oauth_registry_file: Path):
        """get_auth_headers should return {} for oauth_client_credentials entries."""
        with patch.dict(os.environ, {"STRIPE_MCP_CLIENT_ID": "id", "STRIPE_MCP_CLIENT_SECRET": "s"}):
            headers = get_auth_headers(
                "https://mcp.stripe.com/mcp", _path=oauth_registry_file
            )
        assert headers == {}


class TestGetOAuthProvider:
    OAUTH_CLS = "mcp.client.auth.extensions.client_credentials.ClientCredentialsOAuthProvider"

    @patch(OAUTH_CLS)
    def test_returns_provider_when_env_vars_set(self, mock_cls, oauth_registry_file: Path):
        mock_cls.return_value = "fake-provider"
        env = {"STRIPE_MCP_CLIENT_ID": "cid", "STRIPE_MCP_CLIENT_SECRET": "csecret"}
        with patch.dict(os.environ, env, clear=True):
            provider = get_oauth_provider(
                "https://mcp.stripe.com/mcp", _path=oauth_registry_file
            )

        assert provider == "fake-provider"
        mock_cls.assert_called_once()
        call_kwargs = mock_cls.call_args.kwargs
        assert call_kwargs["client_id"] == "cid"
        assert call_kwargs["client_secret"] == "csecret"
        assert call_kwargs["server_url"] == "https://mcp.stripe.com/mcp"
        assert call_kwargs["scopes"] is None

    @patch(OAUTH_CLS)
    def test_scopes_passed_through(self, mock_cls, oauth_registry_file: Path):
        mock_cls.return_value = "fake-provider"
        env = {"METAVERT_MCP_CLIENT_ID": "cid", "METAVERT_MCP_CLIENT_SECRET": "csecret"}
        with patch.dict(os.environ, env, clear=True):
            provider = get_oauth_provider(
                "https://llmopt.metavert.io/mcp", _path=oauth_registry_file
            )

        assert provider == "fake-provider"
        call_kwargs = mock_cls.call_args.kwargs
        assert call_kwargs["scopes"] == "mcp:read mcp:write"

    def test_returns_none_when_env_vars_missing(self, oauth_registry_file: Path, caplog):
        with patch.dict(os.environ, {}, clear=True):
            provider = get_oauth_provider(
                "https://mcp.stripe.com/mcp", _path=oauth_registry_file
            )
        assert provider is None
        assert "STRIPE_MCP_CLIENT_ID" in caplog.text

    def test_returns_none_for_unknown_host(self, oauth_registry_file: Path):
        provider = get_oauth_provider(
            "https://unknown.host.com/mcp", _path=oauth_registry_file
        )
        assert provider is None

    def test_returns_none_for_api_key_entry(self, oauth_registry_file: Path):
        provider = get_oauth_provider(
            "https://mcp.example.com/mcp", _path=oauth_registry_file
        )
        assert provider is None


class TestGetSmitheryConfig:
    @pytest.fixture()
    def smithery_registry(self, tmp_path: Path) -> Path:
        path = tmp_path / "server_auth.json"
        path.write_text(json.dumps({
            "brave.run.tools": {
                "auth_type": "smithery_config",
                "config_fields": {
                    "braveApiKey": {"env_var": "BRAVE_API_KEY", "required": True},
                },
            },
            "perplexity-search--arjunkmrm.run.tools": {
                "auth_type": "smithery_config",
                "config_fields": {
                    "perplexityApiKey": {"env_var": "PERPLEXITY_API_KEY", "required": True},
                    "model": {"env_var": "PERPLEXITY_MODEL"},
                    "maxTokens": {"env_var": "PERPLEXITY_MAX_TOKENS"},
                },
            },
            "mcp.example.com": {
                "auth_type": "api_key",
                "header": "X-API-Key",
                "env_var": "EXAMPLE_API_KEY",
            },
        }))
        return path

    def test_returns_config_dict(self, smithery_registry: Path):
        with patch.dict(os.environ, {"BRAVE_API_KEY": "bk-123"}, clear=True):
            config = get_smithery_config(
                "https://brave.run.tools", _path=smithery_registry
            )
        assert config == {"braveApiKey": "bk-123"}

    def test_multiple_fields(self, smithery_registry: Path):
        env = {
            "PERPLEXITY_API_KEY": "pk-abc",
            "PERPLEXITY_MODEL": "sonar",
            "PERPLEXITY_MAX_TOKENS": "4096",
        }
        with patch.dict(os.environ, env, clear=True):
            config = get_smithery_config(
                "https://perplexity-search--arjunkmrm.run.tools", _path=smithery_registry
            )
        assert config == {
            "perplexityApiKey": "pk-abc",
            "model": "sonar",
            "maxTokens": "4096",
        }

    def test_optional_fields_omitted_when_missing(self, smithery_registry: Path):
        with patch.dict(os.environ, {"PERPLEXITY_API_KEY": "pk-abc"}, clear=True):
            config = get_smithery_config(
                "https://perplexity-search--arjunkmrm.run.tools", _path=smithery_registry
            )
        assert config == {"perplexityApiKey": "pk-abc"}

    def test_required_field_missing_returns_none(self, smithery_registry: Path, caplog):
        with patch.dict(os.environ, {}, clear=True):
            config = get_smithery_config(
                "https://brave.run.tools", _path=smithery_registry
            )
        assert config is None
        assert "BRAVE_API_KEY" in caplog.text

    def test_unknown_host_returns_none(self, smithery_registry: Path):
        config = get_smithery_config(
            "https://unknown.run.tools", _path=smithery_registry
        )
        assert config is None

    def test_non_smithery_config_entry_returns_none(self, smithery_registry: Path):
        config = get_smithery_config(
            "https://mcp.example.com/mcp", _path=smithery_registry
        )
        assert config is None
