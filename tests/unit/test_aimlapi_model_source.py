"""First-run setup finishes on an AI/ML API key.

The real settings routers over the real settings table. AI/ML API's key lookup
and model list are served by a real HTTP server on this machine, so status
codes, redirects and the Authorization header are what the check really sees.
The key only ever goes to api.aimlapi.com: the addresses are fixed, redirects
are not followed, and an agent's owner cannot point the `aimlapi` id elsewhere.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

pytest.importorskip("docker", reason="backend venv required")

_BACKEND = str(Path(__file__).resolve().parents[2] / "src" / "backend")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

os.environ.setdefault("CREDENTIAL_ENCRYPTION_KEY", "ab" * 32)

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import routers.settings as sr  # noqa: E402
from database import db  # noqa: E402
from dependencies import get_current_user  # noqa: E402
from services import agent_opencode_provider_service as owner_provider  # noqa: E402
from services import model_source_provider  # noqa: E402
from services import model_source_service as mss  # noqa: E402
from services import runtime_catalog  # noqa: E402
from services import settings_service as settings_module  # noqa: E402
from services.agent_service import helpers as agent_helpers  # noqa: E402
from services.secret_settings import SECRET_SETTING_KEYS, encrypted_key_for, looks_like_envelope  # noqa: E402
from services.settings_service import settings_service  # noqa: E402

pytestmark = pytest.mark.unit

KEY = "not-a-real-aimlapi-key"
ROUTE = "/api/settings/model-source"
MODEL = "anthropic/claude-sonnet-5.6"
_PLAIN = ("default_agent_runtime", "platform_default_model_opencode", "opencode_default_provider_base_url")
_SECRET = ("aimlapi_api_key", "openrouter_api_key", "anthropic_api_key")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    def purge():
        for key in _PLAIN:
            db.delete_setting(key)
        for key in _SECRET:
            db.delete_setting(key)
            db.delete_setting(encrypted_key_for(key))
    for env in ("AIMLAPI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENCODE_DEFAULT_PROVIDER_BASE_URL"):
        monkeypatch.delenv(env, raising=False)
    claude = {"ready": False}
    monkeypatch.setattr(runtime_catalog, "claude_ready", lambda: claude["ready"])
    purge()
    yield claude
    purge()


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(sr.router)
    app.dependency_overrides[get_current_user] = lambda: types.SimpleNamespace(
        id=1, username="admin", role="admin", email="admin@example.com",
        agent_name=None, connector_agent=None, mcp_scope=None,
    )
    return TestClient(app)


def _serve(routes):
    """A real server. `routes` maps a path to (status, headers, body); every
    request is recorded as (path, Authorization header)."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            status, headers, body = routes.get(self.path, (404, {}, b"{}"))
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_port}", seen


@pytest.fixture
def aimlapi(monkeypatch):
    """Stands in for api.aimlapi.com: `/v1/key` and `/v1/models`."""
    catalog = {"data": [{"id": MODEL}, {"id": "aimlapi/some-own-model"}, {"id": "openai/gpt-5.4-mini"}]}
    routes = {
        "/v1/key": (200, {}, b'{"data": {}}'),
        "/v1/models": (200, {}, json.dumps(catalog).encode()),
    }
    httpd, url, seen = _serve(routes)
    monkeypatch.setattr(mss, "_AIMLAPI_KEY_URL", f"{url}/v1/key")
    monkeypatch.setattr(mss, "_AIMLAPI_MODELS_URL", f"{url}/v1/models")
    yield types.SimpleNamespace(routes=routes, seen=seen, url=url)
    httpd.shutdown()
    httpd.server_close()


def _nothing_saved():
    return (
        all(db.get_setting_value(k, None) is None for k in _PLAIN)
        and not settings_service.get_aimlapi_api_key()
        and not settings_service.get_openrouter_api_key()
    )


def _refused(resp, field):
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == "model_source_refused"
    assert detail["field"] == field
    assert KEY not in resp.text
    assert _nothing_saved()
    return detail["message"]


def _flag(client):
    return client.get("/api/settings/feature-flags").json()["model_source"]


# --- a working key finishes setup --------------------------------------------

def test_an_aimlapi_key_finishes_setup_and_new_agents_run_on_it(client, aimlapi):
    assert _flag(client) is None

    resp = client.put(ROUTE, json={"source": "aimlapi", "api_key": f" {KEY} ", "model": MODEL})

    assert resp.status_code == 200, resp.text
    assert resp.json()["model"] == f"aimlapi/{MODEL}"
    assert resp.json()["default_runtime_changed"] is True
    assert KEY not in resp.text
    assert _flag(client) == "aimlapi"
    assert settings_service.get_aimlapi_api_key() == KEY
    # Its own setting, encrypted at rest; the OpenRouter key is not touched.
    assert "aimlapi_api_key" in SECRET_SETTING_KEYS
    assert db.get_setting_value("aimlapi_api_key", None) is None
    assert looks_like_envelope(db.get_setting_value(encrypted_key_for("aimlapi_api_key")))
    assert not settings_service.get_openrouter_api_key()
    # The key went to the key lookup only; the model list is public.
    assert aimlapi.seen == [("/v1/key", f"Bearer {KEY}"), ("/v1/models", None)]
    assert runtime_catalog.get_default_runtime() == "opencode"
    runtime_catalog.require_ready(runtime_catalog.get_default_runtime())


def test_with_claude_connected_the_default_runtime_is_left_alone(client, aimlapi, _clean):
    _clean["ready"] = True
    runtime_catalog.set_default_runtime("claude-code")
    resp = client.put(ROUTE, json={"source": "aimlapi", "api_key": KEY, "model": MODEL})
    assert resp.status_code == 200, resp.text
    assert resp.json()["default_runtime_changed"] is False
    assert runtime_catalog.get_default_runtime() == "claude-code"
    assert _flag(client) == "claude"


@pytest.mark.parametrize("asked, saved", [
    (f"aimlapi/{MODEL}", f"aimlapi/{MODEL}"),                         # OpenCode's prefix is taken off
    ("aimlapi/some-own-model", "aimlapi/aimlapi/some-own-model"),     # an id that starts with it is kept
])
def test_the_model_is_saved_as_the_catalog_names_it(client, aimlapi, asked, saved):
    resp = client.put(ROUTE, json={"source": "aimlapi", "api_key": KEY, "model": asked})
    assert resp.status_code == 200, resp.text
    assert resp.json()["model"] == saved


# --- refusals save nothing ----------------------------------------------------

@pytest.mark.parametrize("status", [401, 403])
def test_a_key_aimlapi_refuses_is_not_saved(client, aimlapi, status):
    aimlapi.routes["/v1/key"] = (status, {}, b"{}")
    message = _refused(client.put(ROUTE, json={"source": "aimlapi", "api_key": KEY, "model": MODEL}), "api_key")
    assert "aimlapi.com/app/keys" in message


def test_a_model_aimlapi_does_not_have_is_refused_by_name(client, aimlapi):
    message = _refused(
        client.put(ROUTE, json={"source": "aimlapi", "api_key": KEY, "model": "no/such-model"}), "model")
    assert "'no/such-model'" in message


@pytest.mark.parametrize("key", ["", "   ", "two words"])
def test_a_key_that_cannot_be_one_is_refused_before_any_call(client, aimlapi, key):
    _refused(client.put(ROUTE, json={"source": "aimlapi", "api_key": key, "model": MODEL}), "api_key")
    assert aimlapi.seen == []


def test_a_redirect_never_carries_the_key_to_another_host(client, aimlapi):
    other, other_url, other_seen = _serve({"/v1/key": (200, {}, b'{"data": {}}')})
    try:
        aimlapi.routes["/v1/key"] = (302, {"Location": f"{other_url}/v1/key"}, b"")
        _refused(client.put(ROUTE, json={"source": "aimlapi", "api_key": KEY, "model": MODEL}), "api_key")
        assert other_seen == []
    finally:
        other.shutdown()
        other.server_close()


def test_the_key_is_only_ever_sent_to_api_aimlapi_com():
    for url in (mss._AIMLAPI_KEY_URL, mss._AIMLAPI_MODELS_URL):
        parts = urlsplit(url)
        assert (parts.scheme, parts.hostname, parts.port) == ("https", "api.aimlapi.com", None)


# --- what an OpenCode agent's container carries --------------------------------

def test_the_container_gets_the_key_and_never_an_address(monkeypatch):
    monkeypatch.setattr(settings_service, "get_openrouter_api_key", lambda: "")
    monkeypatch.setattr(settings_service, "get_opencode_default_provider_base_url", lambda: "")
    monkeypatch.setattr(settings_service, "get_aimlapi_api_key", lambda: KEY)
    env = settings_module.get_opencode_provider_env()
    assert env == {"OPENCODE_PROVIDER_AIMLAPI_API_KEY": KEY}
    assert "OPENCODE_PROVIDER_AIMLAPI_API_KEY" in settings_module.OPENCODE_PROVIDER_ENV_KEYS


def test_without_an_aimlapi_key_the_container_env_is_as_before(monkeypatch):
    monkeypatch.setattr(settings_service, "get_openrouter_api_key", lambda: "sk-or-v1-x")
    monkeypatch.setattr(settings_service, "get_opencode_default_provider_base_url", lambda: "")
    monkeypatch.setattr(settings_service, "get_aimlapi_api_key", lambda: "")
    assert settings_module.get_opencode_provider_env() == {"OPENROUTER_API_KEY": "sk-or-v1-x"}


def _container(env):
    config = {"Env": [f"{k}={v}" for k, v in env.items()], "Labels": {}}
    return types.SimpleNamespace(status="exited", id="c0ffee", attrs={"Config": config, "HostConfig": {}})


def test_an_opencode_container_without_the_saved_key_is_drift(monkeypatch):
    monkeypatch.setattr(settings_service, "get_openrouter_api_key", lambda: "")
    monkeypatch.setattr(settings_service, "get_opencode_default_provider_base_url", lambda: "")
    monkeypatch.setattr(settings_service, "get_aimlapi_api_key", lambda: KEY)
    monkeypatch.setattr(owner_provider, "container_env_matches", lambda env, name: True)
    assert agent_helpers.check_opencode_provider_env_matches(_container({"AGENT_RUNTIME": "opencode"})) is False
    assert agent_helpers.check_opencode_provider_env_matches(_container(
        {"AGENT_RUNTIME": "opencode", "OPENCODE_PROVIDER_AIMLAPI_API_KEY": KEY})) is True


def test_a_model_on_aimlapi_without_a_key_is_a_named_gap():
    gap = runtime_catalog._opencode_gap(f"aimlapi/{MODEL}")
    assert gap and "AI/ML API key" in gap["reason"]


def test_an_owner_cannot_take_the_aimlapi_id_for_their_own_address():
    with pytest.raises(owner_provider.OpenCodeProviderRefused):
        owner_provider.validate("aimlapi", "http://192.168.1.20:8000")


def test_the_managed_source_blanks_the_aimlapi_key():
    assert "OPENCODE_PROVIDER_AIMLAPI_API_KEY" in model_source_provider._BLANKED["opencode"]
