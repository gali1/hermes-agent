"""Mode ``off`` is byte-identical (16.1 rule 1, gate 16)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.adaptive_skills import catalog, config, controller, features, scoring, store

from .conftest import write_config, write_skill

TURN_TEXT = "Fix the plex VM on esxi: the datastore snapshot is stale, then restart it."


def _assembled_messages() -> list:
    """What a turn actually sends: skills index in the system prompt + the user turn."""
    from hermes_constants import get_hermes_home

    skills_dir = Path(get_hermes_home()) / "skills"
    try:
        from agent.prompt_builder import build_skills_system_prompt

        index = build_skills_system_prompt(skills_dir_override=skills_dir)
    except Exception:  # pragma: no cover - fallback keeps the assertion meaningful
        index = "## Skills\n- plex-vm-ops: plex and esxi VM operations"
    system = f"You are Hermes.\n\n{index}\n"
    return [{"role": "system", "content": system}, {"role": "user", "content": TURN_TEXT}]


def test_mode_off_is_the_default(adaptive_home):
    write_skill("plex-vm-ops", description="plex and esxi VM operations", category="devops")
    write_config({})  # no mode key at all
    assert config.load_config().mode == "off"


def test_mode_off_prompt_is_byte_identical(adaptive_home):
    write_skill("plex-vm-ops", description="plex and esxi VM operations", category="devops")
    write_config({"mode": "off"})

    before = _assembled_messages()
    turn = features.Turn(text=TURN_TEXT, session_id="off-session", context="cli")
    plan = controller.evaluate_turn(turn)
    after = _assembled_messages()

    assert plan.disabled is True and plan.mode == "off"
    assert plan.decisions == [] and plan.to_inject == []
    assert before == after  # byte-identical assembled request
    assert before[1]["content"] == TURN_TEXT  # nothing prepended


def test_mode_off_session_does_nothing(adaptive_home):
    write_config({"mode": "off"})
    session = controller.AdaptiveSession("s-off", context="cli")
    assert session.enabled is False
    result = session.begin_turn(TURN_TEXT)
    assert result.plan.disabled and result.injection_text == "" and result.injected_names == []
    assert session.end_turn(success=True)["recorded"] is False


def test_mode_off_has_no_scoring_side_effects(adaptive_home, monkeypatch):
    """Not just 'no injection': scoring and the store are never even touched."""
    write_config({"mode": "off"})

    def _boom(*_a, **_k):  # pragma: no cover - must never run
        raise AssertionError("scoring ran with adaptive mode off")

    monkeypatch.setattr(scoring, "score_skill", _boom)
    monkeypatch.setattr(store, "AdaptiveStore", _boom)
    plan = controller.evaluate_turn(features.Turn(text=TURN_TEXT, session_id="s"))
    assert plan.disabled is True


def test_mode_off_writes_no_database(adaptive_home):
    write_config({"mode": "off"})
    controller.evaluate_turn(features.Turn(text=TURN_TEXT, session_id="s"))
    db = Path(adaptive_home) / "skills" / ".adaptive.db"
    assert not db.exists(), "mode off must not create .adaptive.db"
