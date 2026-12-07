"""OpenCode identity headers are opt-in, env-sourced, and never hardcoded.

The relay accepts ``x-opencode-org-id`` / ``-request`` / ``-project`` / ``-client`` the way the
official client sends them. Hermes forwards them only when the operator configured the matching
environment variable, so no identity is baked into the binary.
"""

import agent.opencode_affinity as oa

_ENV_NAMES = (
    "OPENCODE_ORG_ID",
    "OPENCODE_REQUEST_ID",
    "OPENCODE_USER_ID",
    "OPENCODE_PROJECT_ID",
    "OPENCODE_CLIENT",
)


def _clear(monkeypatch):
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_identity_headers_empty_when_unset(monkeypatch):
    _clear(monkeypatch)
    assert oa.opencode_identity_headers() == {}


def test_identity_headers_from_env(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("OPENCODE_ORG_ID", "org")
    monkeypatch.setenv("OPENCODE_USER_ID", "user")
    monkeypatch.setenv("OPENCODE_PROJECT_ID", "proj")
    monkeypatch.setenv("OPENCODE_CLIENT", "client")
    assert oa.opencode_identity_headers() == {
        "x-opencode-org-id": "org",
        "x-opencode-request": "user",
        "x-opencode-project": "proj",
        "x-opencode-client": "client",
    }


def test_request_id_wins_over_user_id(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("OPENCODE_REQUEST_ID", "req")
    monkeypatch.setenv("OPENCODE_USER_ID", "user")
    assert oa.opencode_identity_headers()["x-opencode-request"] == "req"


def test_session_headers_carry_identity_for_opencode_targets(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(oa, "is_opencode_target", lambda *a, **k: True)
    monkeypatch.setattr(oa, "resolve_affinity_key", lambda *a, **k: "conv-1")
    monkeypatch.setenv("OPENCODE_CLIENT", "client")
    headers = oa.opencode_session_headers("opencode-zen", "https://opencode.ai/zen/v1")
    assert headers["x-opencode-session"] == "conv-1"
    assert headers["x-opencode-client"] == "client"


def test_session_headers_untouched_for_non_opencode(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(oa, "is_opencode_target", lambda *a, **k: False)
    monkeypatch.setenv("OPENCODE_CLIENT", "client")
    assert oa.opencode_session_headers("openrouter", "https://openrouter.ai/api/v1") == {}
