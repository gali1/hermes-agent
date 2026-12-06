"""One-shot exit delivers the context engine's session-end boundary.

A one-shot run builds its agent without ``init_agent``, so the context engine attached in
``_run_agent`` only commits its final state when teardown fires ``on_session_end``. Without that
commit a run that ended on an offer ("say the word and I'll fix both") persists nothing, and a
later ``--resume`` of the same session has no state to resolve "do it" against.
"""

from types import SimpleNamespace

from hermes_cli import oneshot


def _agent(calls):
    engine = SimpleNamespace(on_session_end=lambda sid, msgs: calls.append((sid, msgs)))
    return SimpleNamespace(
        session_id="local-test",
        context_compressor=engine,
        _session_messages=[{"role": "user", "content": "hi"}],
        shutdown_memory_provider=lambda *a: calls.append(("memory", a)),
        close=lambda: calls.append(("close", ())),
    )


def test_close_agent_ends_the_context_engine_before_closing(monkeypatch):
    calls = []
    monkeypatch.setattr(oneshot, "_linger_for_background_completions", lambda: None)

    oneshot._close_agent(_agent(calls), None)

    assert calls[0] == ("local-test", [{"role": "user", "content": "hi"}])
    assert calls[-1] == ("close", ())


def test_close_agent_survives_an_engine_without_the_hook(monkeypatch):
    calls = []
    monkeypatch.setattr(oneshot, "_linger_for_background_completions", lambda: None)
    agent = _agent(calls)
    agent.context_compressor = SimpleNamespace()

    oneshot._close_agent(agent, None)

    assert calls[-1] == ("close", ())
