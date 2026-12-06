"""The inbound unknown-slash guard must match case-insensitively.

``GatewayRunner._hm_unknown_slash_reply`` normalises ``_``→``-`` before consulting
``GATEWAY_KNOWN_COMMANDS``. A case-preserving adapter can hand it ``/MODEL-ROUTING``, which is a
known command; without the case fold it would be answered with the unknown-command notice
instead of reaching its handler. Real unknown commands must keep the notice, echoing the token
exactly as typed.
"""

from __future__ import annotations

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.session import SessionSource


def _source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM, user_id="1", chat_id="2", user_name="tester",
    )


def _runner():
    return object.__new__(gateway_run.GatewayRunner)


def test_uppercase_known_command_is_not_answered_as_unknown():
    runner = _runner()
    for typed in ("MODEL-ROUTING", "MODEL_ROUTING", "Model-Routing"):
        assert runner._hm_unknown_slash_reply(typed, _source()) is None, typed


def test_genuinely_unknown_command_keeps_the_notice(monkeypatch):
    # Skip the on-disk skill scan: the notice path is what is under test.
    monkeypatch.setattr(gateway_run, "_check_unavailable_skill", lambda name: None)

    reply = _runner()._hm_unknown_slash_reply("NOT-A-REAL-COMMAND", _source())

    assert reply is not None
    assert "NOT-A-REAL-COMMAND" in reply  # echoed as typed, not lowercased
