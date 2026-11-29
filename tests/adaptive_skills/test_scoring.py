"""Scoring terms, band boundaries and penalties (16.6)."""

from __future__ import annotations

import pytest

from agent.adaptive_skills import features, scoring
from agent.adaptive_skills.catalog import SkillMeta
from agent.adaptive_skills.config import DEFAULTS, AdaptiveConfig, _deep_merge, level_for_score

from .test_controller import _cfg, _meta


@pytest.mark.parametrize("score,level", [
    (0, "Dormant"), (9.9, "Dormant"), (10, "Passive"), (24.9, "Passive"),
    (25, "Prepared"), (39, "Prepared"), (40, "Ready"), (59.9, "Ready"),
    (60, "Active"), (74.9, "Active"), (75, "Intensive"), (89.9, "Intensive"),
    (90, "Critical"), (100, "Critical"),
])
def test_level_bands_cover_floats(score, level):
    assert level_for_score(score) == level


def test_predicted_improvement_needs_evidence_and_improvement():
    assert scoring.predicted_improvement(scoring.SkillStats()) == 0.0
    equal = scoring.SkillStats(with_trials=20, with_success=10,
                               without_trials=20, without_success=10)
    assert scoring.predicted_improvement(equal) == pytest.approx(0.0)
    worse = scoring.SkillStats(with_trials=20, with_success=4,
                               without_trials=20, without_success=10)
    assert scoring.predicted_improvement(worse) == 0.0
    better = scoring.SkillStats(with_trials=20, with_success=18,
                                without_trials=20, without_success=6)
    assert scoring.predicted_improvement(better) > 0.3


def test_effort_savings_uses_means():
    stats = scoring.SkillStats(with_trials=10, without_trials=10,
                               turns_with=4.0, turns_without=7.0,
                               retries_with=0.2, retries_without=1.0)
    assert 0.3 < scoring.effort_savings(stats) < 0.6
    assert scoring.effort_savings(scoring.SkillStats()) == 0.0


def test_relevance_rewards_domain_overlap():
    meta = _meta("plex-ops")
    on_topic = features.extract(features.Turn(text="plex esxi datastore vm operations"))
    off_topic = features.extract(features.Turn(text="write a haiku about spring"))
    idf = scoring.build_idf([meta])
    assert scoring.relevance(meta, on_topic, idf) > scoring.relevance(meta, off_topic, idf)


def test_token_cost_penalty_scales_with_budget():
    cfg = _cfg(max_injected_tokens=1000)
    small = _meta("small", tokens=100)
    big = _meta("big", tokens=900)
    assert scoring.token_cost_penalty(small, cfg) < scoring.token_cost_penalty(big, cfg)
    assert scoring.token_cost_penalty(big, cfg) <= 1.0


def test_overlap_penalty_for_existing_mechanisms():
    continuation = SkillMeta(name="continuation-until-completion", description="keep going",
                             category="productivity", path="", tier="local", source="agent",
                             trust="trusted", body_tokens=50)
    feat_goal = features.extract(features.Turn(text="continue the goal", active_goal=True))
    feat_todo = features.extract(features.Turn(text="continue the goal", open_todos=2))
    assert scoring.overlap_penalty(continuation, [], feat_goal) > 0
    assert scoring.overlap_penalty(continuation, [], feat_todo) > 0
    assert scoring.overlap_penalty(continuation, [], features.extract(features.Turn(text="hi"))) == 0


def test_instruction_conflict_lint():
    a = "You MUST always run the backup before changing the config."
    b = "You must NEVER run the backup before changing the config."
    assert scoring.instruction_conflict(a, b) is True
    assert scoring.instruction_conflict(a, "Always run the backup first.") is False


def test_penalties_reduce_the_total_but_never_below_zero():
    meta = _meta("ops", tokens=5000)
    feat = features.extract(features.Turn(text="plex esxi"))
    cfg = _cfg(max_injected_tokens=100, weights={k: 0 for k in DEFAULTS["weights"]})
    scored = scoring.score_skill(meta, feat, None, cfg, idf={})
    assert scored.total == 0.0


def test_untrusted_score_is_capped():
    meta = _meta("hub", source="hub", trust="untrusted", tokens=10)
    feat = features.extract(features.Turn(text="plex esxi"))
    cfg = AdaptiveConfig(raw=_deep_merge(DEFAULTS, {"weights": {k: 100 for k in DEFAULTS["weights"]}}))
    scored = scoring.score_skill(meta, feat, None, cfg, idf={})
    assert scored.total <= 59.0
    assert scored.level == "Ready"
    assert "untrusted" in scored.reason
