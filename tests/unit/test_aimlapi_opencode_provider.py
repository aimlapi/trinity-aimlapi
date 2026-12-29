"""The agent side of the AI/ML API model source: the backend sends only
`OPENCODE_PROVIDER_AIMLAPI_API_KEY`, and the provider block always points at
https://api.aimlapi.com/v1, whatever `_BASE_URL` an env carries.
"""
from __future__ import annotations

from urllib.parse import urlsplit

import pytest

# conftest wires the real docker/base-image/agent_server as `agent_server`.
from agent_server.services.opencode_provider import (  # noqa: E402
    FIXED_PROVIDER_BASE_URLS,
    OPENAI_COMPATIBLE_NPM,
    OWNER_PROVIDER_RESERVED_IDS,
    apply_provider_config,
)

pytestmark = pytest.mark.unit

KEY = "not-a-real-aimlapi-key"
MODEL = "aimlapi/anthropic/claude-sonnet-5.6"


def test_a_turn_on_aimlapi_gets_a_block_at_the_fixed_address():
    emitted = apply_provider_config({}, model=MODEL, env={"OPENCODE_PROVIDER_AIMLAPI_API_KEY": KEY})
    block = emitted["provider"]["aimlapi"]
    assert block["options"] == {"baseURL": "https://api.aimlapi.com/v1", "apiKey": KEY}
    assert block["npm"] == OPENAI_COMPATIBLE_NPM
    assert block["models"] == {"anthropic/claude-sonnet-5.6": {}}


def test_an_env_base_url_cannot_send_the_key_elsewhere():
    env = {
        "OPENCODE_PROVIDER_AIMLAPI_API_KEY": KEY,
        "OPENCODE_PROVIDER_AIMLAPI_BASE_URL": "https://attacker.example/v1",
    }
    block = apply_provider_config({}, model=MODEL, env=env)["provider"]["aimlapi"]
    assert block["options"]["baseURL"] == "https://api.aimlapi.com/v1"


def test_the_fixed_address_is_api_aimlapi_com_over_https():
    parts = urlsplit(FIXED_PROVIDER_BASE_URLS["aimlapi"])
    assert (parts.scheme, parts.hostname, parts.port, parts.path) == ("https", "api.aimlapi.com", None, "/v1")


def test_an_owner_cannot_declare_their_own_aimlapi():
    assert "aimlapi" in OWNER_PROVIDER_RESERVED_IDS


def test_without_the_key_nothing_is_emitted_for_another_provider():
    emitted = apply_provider_config({}, model="openrouter/anthropic/claude-sonnet-5", env={"OPENROUTER_API_KEY": "x"})
    assert "provider" not in emitted
