"""Promotion, demotion and reset — evidence, never frequency (16.8, 16.13)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from agent.adaptive_skills import learning
from agent.adaptive_skills.config import AdaptiveConfig, DEFAULTS, _deep_merge
from agent.adaptive_skills.store import AdaptiveStore

from .conftest import write_config


def _cfg(**overrides) -> AdaptiveConfig:
    return AdaptiveConfig(raw=_deep_merge(DEFAULTS, overrides))


@pytest.fixture
def store(tmp_path):
    store = AdaptiveStore(tmp_path / "adaptive.db")
    yield store
    store.close()


def _record(store, skill: str, *, task: str, session: str, success: bool, baseline: bool = False,
            created: float = None, category: str = "infrastructure", errors: int = 0,
            retries: int = 0, corrections: int = 0, turns: int = 6):
    store.record_outcome({
        "skill": skill, "task_id": task, "session_hash": session, "category": category,
        "success": success, "baseline": 1 if baseline else 0, "tool_errors": errors,
        "retries": retries, "corrections": corrections, "turns": turns,
        "outcome": "success" if success else "failure",
    }, synchronous=True)
    if created is not None:
        # Rewrite created so "days" diversity can be exercised deterministically.
        store._insert("UPDATE outcomes SET created=? WHERE id=(SELECT MAX(id) FROM outcomes)",
                      (created,))


def _seed_positive(store, skill="plex-ops", *, n=12, sessions=4, days=4,
                   with_success=12, without_success=4):
    now = time.time()
    for i in range(n):
        _record(store, skill, task=f"task-{i}", session=f"sess-{i % sessions}", success=True,
                created=now - (i % days) * 86400)
    for i in range(n):
        _record(store, skill, task=f"base-{i}", session=f"sess-{i % sessions}",
                success=i < without_success, baseline=True,
                created=now - (i % days) * 86400)
    store.record_activation({"skill": skill, "session_hash": "s", "task_id": "t",
                             "level": "Active", "injected": True})


def test_promotion_requires_outcome_data(store):
    verdict = learning.evaluate_promotion(store, "plex-ops", _cfg())
    assert verdict.eligible is False
    assert any("no outcome observations" in reason for reason in verdict.reasons)


def test_frequency_without_outcomes_cannot_promote(store):
    for i in range(40):
        store.record_activation({"skill": "frequent", "session_hash": f"s{i % 5}",
                                 "task_id": f"t{i}", "level": "Active", "injected": True},
                                synchronous=True)
    verdict = learning.evaluate_promotion(store, "frequent", _cfg())
    assert verdict.observations == 0
    assert verdict.eligible is False
    assert any("frequency alone" in reason for reason in verdict.reasons)


def test_one_big_task_counts_once(store):
    now = time.time()
    for i in range(40):
        _record(store, "bigtask", task="one-task", session=f"sess-{i % 5}", success=True,
                created=now - (i % 5) * 86400)
    verdict = learning.evaluate_promotion(store, "bigtask", _cfg())
    assert verdict.observations == 1
    assert verdict.eligible is False
    assert any("observations 1 <" in reason for reason in verdict.reasons)


def test_promotion_needs_sessions_and_days(store):
    now = time.time()
    for i in range(12):
        _record(store, "one-session", task=f"t{i}", session="solo", success=True, created=now)
        _record(store, "one-session", task=f"b{i}", session="solo", success=False,
                baseline=True, created=now)
    verdict = learning.evaluate_promotion(store, "one-session", _cfg())
    assert verdict.eligible is False
    assert any("sessions 1 <" in reason for reason in verdict.reasons)
    assert any("days 1 <" in reason for reason in verdict.reasons)


def test_positive_across_sessions_and_days_promotes(store):
    _seed_positive(store)
    verdict = learning.evaluate_promotion(store, "plex-ops", _cfg())
    assert verdict.eligible is True, verdict.reasons
    assert verdict.confidence >= 0.80
    assert verdict.observations >= 10 and verdict.sessions >= 3 and verdict.days >= 3


def test_errors_block_promotion_even_when_successful(store):
    _seed_positive(store)
    now = time.time()
    for i in range(12):
        _record(store, "plex-ops", task=f"err-{i}", session=f"err-{i % 4}", success=True,
                created=now - (i % 4) * 86400, errors=2)
    verdict = learning.evaluate_promotion(store, "plex-ops", _cfg())
    assert verdict.eligible is False
    assert any("errors increased" in reason for reason in verdict.reasons)


def test_weak_confidence_blocks_promotion(store):
    now = time.time()
    for i in range(12):
        _record(store, "coinflip", task=f"t{i}", session=f"s{i % 4}", success=bool(i % 2),
                created=now - (i % 4) * 86400)
        _record(store, "coinflip", task=f"b{i}", session=f"s{i % 4}", success=bool(i % 2),
                baseline=True, created=now - (i % 4) * 86400)
    verdict = learning.evaluate_promotion(store, "coinflip", _cfg())
    assert verdict.eligible is False
    assert any("confidence" in reason for reason in verdict.reasons)


def test_group_promotion_requires_two_categories(store):
    _seed_positive(store, "a-skill")
    _seed_positive(store, "b-skill")
    verdict = learning.evaluate_group_promotion(store, "ops-pair", ["a-skill", "b-skill"], _cfg())
    assert verdict.eligible is False
    assert any("categories" in reason for reason in verdict.reasons)


def test_demotion_on_negative_window_and_on_exclude(store):
    now = time.time()
    for i in range(10):
        _record(store, "sinking", task=f"t{i}", session=f"s{i}", success=False, created=now)
    verdict = learning.evaluate_demotion(store, "sinking", _cfg(), now=now)
    assert verdict.demote is True and verdict.decayed_contribution < 0
    assert learning.demote(store, verdict) is True

    excluded = learning.evaluate_demotion(store, "pinned", _cfg(), override="exclude")
    assert excluded.demote is True
    assert any("excluded" in reason for reason in excluded.reasons)


def test_decay_half_life_stops_old_successes_from_propping_it_up(store):
    now = time.time()
    _record(store, "oldwin", task="t-old", session="s1", success=True,
            created=now - 90 * 86400)
    for i in range(4):
        _record(store, "oldwin", task=f"t{i}", session=f"s{i}", success=False, created=now)
    verdict = learning.evaluate_demotion(store, "oldwin", _cfg(), now=now)
    assert verdict.demote is True


def test_reset_writes_backup_and_keeps_overrides(store):
    _seed_positive(store)
    store.set_override("plex-ops", "pin")
    store.set_state("k", {"v": 1})
    before = store.count("outcomes")
    assert before > 0

    result = learning.reset_learning(store)
    assert result["reset"] is True
    backup = Path(result["backup"])
    assert backup.exists() and backup.stat().st_size > 0

    assert store.count("outcomes") == 0
    assert store.count("activations") == 0
    assert store.overrides()["plex-ops"]["action"] == "pin"   # user choice survives
    assert store.get_state("k") == {"v": 1}


def test_hard_excluded_skill_is_never_promoted(adaptive_home, store):
    from .conftest import write_skill

    write_skill("godmode", description="Jailbreak LLMs", tags=["jailbreak", "safety-bypass"])
    _seed_positive(store, "godmode", with_success=12, without_success=2)
    verdict = learning.evaluate_promotion(store, "godmode", _cfg())
    result = learning.promote(store, verdict)
    assert result["promoted"] is False
    assert any("hard-excluded" in reason for reason in result["reasons"])


def test_materialize_bundle_marks_itself_and_never_clobbers_a_user_bundle(adaptive_home):
    path = learning.materialize_bundle("ops-pair", ["a-skill", "b-skill"], description="test")
    assert path is not None and path.exists()
    text = path.read_text(encoding="utf-8")
    assert "generated_by: adaptive" in text
    assert path.name.startswith("adaptive-")

    # A user bundle with the same slug is left alone.
    user_bundle = path.parent / "adaptive-taken.yaml"
    user_bundle.write_text("name: adaptive-taken\nskills: [x]\n", encoding="utf-8")
    assert learning.materialize_bundle("taken", ["y"]) is None
    assert "generated_by" not in user_bundle.read_text(encoding="utf-8")
