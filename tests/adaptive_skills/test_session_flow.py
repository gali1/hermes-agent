"""Session flow: shadow window, pre-warm, attribution and explanations."""

from __future__ import annotations

from pathlib import Path

from agent.adaptive_skills import controller, learning
from agent.adaptive_skills.store import AdaptiveStore

from .conftest import write_config, write_skill
from .test_controller import _cfg


def _store(home) -> AdaptiveStore:
    return AdaptiveStore(Path(home) / "skills" / ".adaptive.db")


def test_shadow_window_counts_tasks_then_injects(adaptive_home):
    write_skill("plex-ops", description="plex esxi datastore vm operations")
    cfg = _cfg(mode="auto", shadow_tasks=2)
    store = _store(adaptive_home)
    try:
        store.set_override("plex-ops", "pin")
        for session_id in ("s1", "s2"):
            session = controller.AdaptiveSession(session_id, cfg=cfg, store=store)
            result = session.begin_turn("plex esxi datastore vm operations")
            assert result.plan.shadow is True
            assert result.injected_names == []

        third = controller.AdaptiveSession("s3", cfg=cfg, store=store)
        result = third.begin_turn("plex esxi datastore vm operations")
        assert result.plan.shadow is False
        assert result.injected_names == ["plex-ops"]
    finally:
        store.close()


def test_semi_prewarms_promoted_skills_from_the_next_session(adaptive_home):
    write_skill("plex-ops", description="plex esxi datastore vm operations")
    cfg = _cfg(mode="semi", shadow_tasks=0)
    store = _store(adaptive_home)
    try:
        store.record_promotion({"skill": "plex-ops", "kind": "skill", "action": "promote",
                                "confidence": 0.9, "reason": "test"})
        session = controller.AdaptiveSession("semi-1", cfg=cfg, store=store)
        assert session.controller.state("plex-ops").level == "Active"
        assert cfg.learning is True  # semi records outcomes

        # A demotion recorded later wins over the old promotion.
        store.record_promotion({"skill": "plex-ops", "kind": "skill", "action": "demote",
                                "confidence": 0.0, "reason": "test"})
        fresh = controller.AdaptiveSession("semi-2", cfg=cfg, store=store)
        assert fresh.controller.state("plex-ops").level == "Dormant"
    finally:
        store.close()


def test_end_turn_attributes_outcomes_to_injected_and_baseline(adaptive_home):
    write_skill("plex-ops", description="plex esxi datastore vm operations")
    write_skill("other-ops", description="plex esxi datastore vm operations")
    cfg = _cfg(mode="semi", shadow_tasks=0, max_active=1)
    store = _store(adaptive_home)
    try:
        store.set_override("plex-ops", "pin")
        store.set_override("other-ops", "pin")
        session = controller.AdaptiveSession("learn-1", cfg=cfg, store=store)
        result = session.begin_turn("plex esxi datastore vm operations")
        assert len(result.injected_names) == 1  # max_active=1: one of the two pins
        winner = result.injected_names[0]
        loser = "other-ops" if winner == "plex-ops" else "plex-ops"

        recorded = session.end_turn(success=True, verified=True, turns=3, retries=0)
        assert recorded["recorded"] is True and recorded["rows"] >= 1
        store.drain()

        with_rows = [r for r in store.outcome_rows(winner)]
        baseline_rows = [r for r in store.outcome_rows(loser)]
        assert any(r.baseline == 0 and r.success is True for r in with_rows)
        assert any(r.baseline == 1 for r in baseline_rows)
        stats = learning.stats_for(store, winner)
        assert stats.with_trials >= 1 and stats.with_success >= 1
    finally:
        store.close()


def test_learning_can_be_disabled_in_auto_mode(adaptive_home):
    write_skill("plex-ops", description="plex esxi datastore vm operations")
    cfg = _cfg(mode="auto", shadow_tasks=0, learning=False)
    store = _store(adaptive_home)
    try:
        store.set_override("plex-ops", "pin")
        session = controller.AdaptiveSession("auto-1", cfg=cfg, store=store)
        session.begin_turn("plex esxi datastore vm operations")
        assert session.end_turn(success=True)["recorded"] is False
        store.drain()
        assert store.count("outcomes") == 0
    finally:
        store.close()


def test_system_prompt_and_toolsets_never_change_mid_session(adaptive_home):
    from pathlib import Path as _Path

    from agent.adaptive_skills import injection
    from hermes_constants import get_hermes_home

    write_skill("plex-ops", description="plex esxi datastore vm operations")
    skills_dir = _Path(get_hermes_home()) / "skills"
    try:
        from agent.prompt_builder import build_skills_system_prompt

        system_before = build_skills_system_prompt(skills_dir_override=skills_dir)
    except Exception:  # pragma: no cover
        system_before = "## Skills\n- plex-ops: plex and esxi"
    tools = [{"type": "function", "function": {"name": "terminal"}}]

    cfg = _cfg(mode="auto", shadow_tasks=0)
    store = _store(adaptive_home)
    try:
        store.set_override("plex-ops", "pin")
        session = controller.AdaptiveSession("cache-safe", cfg=cfg, store=store)
        first = session.begin_turn("plex esxi datastore vm operations")
        second = session.begin_turn("plex esxi datastore vm operations, again")
        assert first.injected_names == ["plex-ops"]

        if "system_before" in locals() and system_before:
            assert build_skills_system_prompt(skills_dir_override=skills_dir) == system_before
        messages = injection.inject_into_messages(
            [{"role": "system", "content": system_before}, {"role": "user", "content": "x"}],
            second.injection_text or first.injection_text,
        )
        assert messages[0]["content"] == system_before
        assert injection.cache_safe_check(system_before, messages[0]["content"], tools, tools)
    finally:
        store.close()


def test_explain_and_why_not_are_actionable(adaptive_home):
    write_skill("plex-ops", description="plex esxi datastore vm operations")
    cfg = _cfg(mode="auto", shadow_tasks=0)
    store = _store(adaptive_home)
    try:
        store.set_override("plex-ops", "pin")
        session = controller.AdaptiveSession("why-1", cfg=cfg, store=store)
        session.begin_turn("plex esxi datastore vm operations")
        explained = session.explain("plex-ops")
        assert "Active" in explained and "injected" in explained
        assert "not installed" in session.why_not("does-not-exist")
    finally:
        store.close()
