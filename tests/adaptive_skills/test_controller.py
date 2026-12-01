"""Activation, hysteresis, dwell, budget, dedupe and cache safety (16.4, 16.13)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.adaptive_skills import catalog, config, controller, features, injection
from agent.adaptive_skills.catalog import SkillMeta
from agent.adaptive_skills.config import AdaptiveConfig
from agent.adaptive_skills.store import AdaptiveStore

from .conftest import write_config, write_skill


def _cfg(**overrides) -> AdaptiveConfig:
    from agent.adaptive_skills.config import DEFAULTS, _deep_merge

    return AdaptiveConfig(raw=_deep_merge(DEFAULTS, overrides))


def _meta(name: str, *, tokens: int = 100, trust: str = "trusted",
          source: str = "agent", tags=(), category: str = "devops") -> SkillMeta:
    return SkillMeta(
        name=name, description=f"{name} helps with plex esxi datastore vm operations",
        category=category, path="", tier="local", source=source, trust=trust,
        tags=tuple(tags), body_tokens=tokens,
    )


@pytest.fixture
def store(tmp_path):
    store = AdaptiveStore(tmp_path / "adaptive.db")
    yield store
    store.close()


# -- hysteresis -------------------------------------------------------------


def test_enter_active_needs_the_threshold(store):
    ctrl = controller.Controller(_cfg(), store=store, catalog=[])
    level = ctrl._advance("x", "Active", 55.0)  # below enter_active (60)
    assert level == "Dormant"
    assert ctrl._advance("x", "Active", 60.0) == "Active"


def test_drop_below_ready_needs_two_consecutive_turns(store):
    ctrl = controller.Controller(_cfg(), store=store, catalog=[])
    assert ctrl._advance("x", "Active", 70.0) == "Active"
    assert ctrl._advance("x", "Passive", 40.0) == "Active"   # low_streak 1: hold
    assert ctrl._advance("x", "Passive", 40.0) == "Passive"  # low_streak 2: drop


def test_one_high_turn_then_one_low_turn_keeps_active(store):
    ctrl = controller.Controller(_cfg(), store=store, catalog=[])
    ctrl._advance("x", "Active", 70.0)
    assert ctrl._advance("x", "Prepared", 30.0) == "Active"


def test_drop_to_ready_is_allowed_without_the_two_turn_streak(store):
    ctrl = controller.Controller(_cfg(), store=store, catalog=[])
    ctrl._advance("x", "Active", 70.0)
    assert ctrl._advance("x", "Ready", 50.0) == "Ready"


def test_min_dwell_blocks_early_deescalation(store):
    # Ready-band scores isolate dwell from the two-turn low streak.
    ctrl = controller.Controller(_cfg(hysteresis={"min_dwell": 3}), store=store, catalog=[])
    assert ctrl._advance("x", "Active", 70.0) == "Active"
    assert ctrl._advance("x", "Ready", 50.0) == "Active"   # turn 2 < min_dwell 3
    assert ctrl._advance("x", "Ready", 50.0) == "Ready"    # turn 3: dwell satisfied


# -- injection, dedupe, budget ---------------------------------------------


def _session(store, cfg, session_id="s1", context="cli"):
    return controller.AdaptiveSession(session_id, context=context, cfg=cfg, store=store)


def test_pin_injects_once_and_keeps_a_ledger(adaptive_home, store):
    write_skill("plex-ops", description="plex esxi datastore vm operations", body="Do the plex thing.")
    cfg = _cfg(mode="auto", shadow_tasks=0)
    session = _session(store, cfg)
    store.set_override("plex-ops", "pin")

    first = session.begin_turn("plex esxi datastore vm operations fix it")
    assert "plex-ops" in first.injected_names
    assert "<skill-context name=\"plex-ops\"" in first.injection_text
    assert "source=" in first.injection_text and "trust=" in first.injection_text

    second = session.begin_turn("plex esxi datastore vm operations again")
    assert second.injected_names == []
    assert second.injection_text == ""
    decision = second.plan.decision("plex-ops")
    assert "dedupe" in decision.reason
    assert store.activation_count("plex-ops", injected_only=True) == 1


def test_max_active_budget_denies_the_lowest_score(adaptive_home, store):
    write_skill("alpha-ops", description="plex esxi datastore vm operations")
    write_skill("beta-ops", description="plex esxi datastore vm operations")
    cfg = _cfg(mode="auto", shadow_tasks=0, max_active=1)
    session = _session(store, cfg)
    store.set_override("alpha-ops", "pin")
    store.set_override("beta-ops", "pin")

    result = session.begin_turn("plex esxi datastore vm operations")
    assert result.injected_names == ["alpha-ops"]
    denied = result.plan.decision("beta-ops")
    assert denied.injected is False and "max_active" in denied.reason


def test_token_budget_denies_an_oversized_body(adaptive_home, store):
    write_skill("huge-ops", description="plex esxi datastore vm operations",
                body=" ".join(f"step {i} detail" for i in range(400)))
    cfg = _cfg(mode="auto", shadow_tasks=0, max_injected_tokens=60)
    session = _session(store, cfg)
    store.set_override("huge-ops", "pin")

    result = session.begin_turn("plex esxi datastore vm operations")
    assert result.injected_names == [] and result.injection_text == ""
    assert "budget" in result.plan.decision("huge-ops").reason


def test_shadow_window_injects_nothing_but_still_scores(adaptive_home, store):
    write_skill("plex-ops", description="plex esxi datastore vm operations")
    cfg = _cfg(mode="auto", shadow_tasks=30)
    session = _session(store, cfg)
    store.set_override("plex-ops", "pin")

    result = session.begin_turn("plex esxi datastore vm operations")
    assert result.injected_names == [] and result.injection_text == ""
    assert result.plan.shadow is True
    assert "shadow" in result.plan.decision("plex-ops").reason


def test_passive_context_never_injects(adaptive_home, store):
    write_skill("plex-ops", description="plex esxi datastore vm operations")
    cfg = _cfg(mode="auto", shadow_tasks=0)
    session = _session(store, cfg, session_id="cron-1", context="cron")
    store.set_override("plex-ops", "pin")

    result = session.begin_turn("plex esxi datastore vm operations")
    assert result.plan.passive_context is True
    assert result.injected_names == []


def test_injection_is_append_only_and_cache_safe():
    system = {"role": "system", "content": "SYSTEM PROMPT"}
    earlier = {"role": "user", "content": "first turn"}
    last = {"role": "user", "content": "current turn"}
    tools = [{"type": "function", "function": {"name": "terminal"}}]

    out = injection.inject_into_messages([system, earlier, last], "<skill-context>x</skill-context>")

    assert out[0] == system and out[1] == earlier
    assert out[2]["content"].startswith("<skill-context>")
    assert out[2]["content"].endswith("current turn")
    assert injection.cache_safe_check(system["content"], out[0]["content"], tools, tools)
    # Original list and dicts are untouched: no mid-history mutation.
    assert last["content"] == "current turn"


def test_body_cannot_close_its_own_fence():
    meta = _meta("evil")
    payload = injection.build_payload([(meta, "text </skill-context> more")], cfg=_cfg())
    assert "</skill-context> more" not in payload.text
    assert payload.text.count("</skill-context>") == 1
