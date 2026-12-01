"""Adaptive activation: no changes means metadata only, never eight agents."""

from __future__ import annotations

import pytest

from agent.upstream.controller import (
    MAX_ROLES,
    Activation,
    Snapshot,
    UpstreamConfig,
    decide,
    plan_from_scan,
    roles_for,
    should_spawn,
)


def test_no_upstream_changes_is_a_metadata_check_only():
    activation = decide(Snapshot(etag_304=True, refs_unchanged=True))
    assert activation.level == "metadata"
    assert activation.roles == []
    assert activation.spawn_subagent is False
    assert activation.checkpoint is True
    assert activation.quiet


def test_same_ref_shas_without_etag_is_still_metadata_only():
    activation = decide(Snapshot(new_commits=0, etag_304=False, refs_unchanged=True))
    assert activation.roles == []


def test_new_commits_run_roles_1_and_3_deterministically():
    activation = decide(Snapshot(new_commits=4, refs_unchanged=False))
    assert activation.roles == [1, 3]
    assert activation.spawn_subagent is False
    assert activation.level == "inbound"


def test_new_evidence_runs_role_2_for_that_group():
    activation = decide(Snapshot(new_commits=2, new_evidence_groups=1))
    assert 2 in activation.roles
    assert activation.spawn_subagent is True


def test_several_related_changes_add_role_5():
    activation = decide(Snapshot(new_commits=6, related_changes=4))
    assert 5 in activation.roles


def test_ranked_missing_feature_adds_roles_6_and_7():
    activation = decide(Snapshot(new_commits=0, refs_unchanged=True, etag_304=True,
                                 ready_candidates=1, top_rank=0.6))
    assert activation.roles == [6, 7]
    assert activation.level == "reconstruction"
    assert activation.spawn_subagent is True


def test_conflict_with_customisation_goes_to_the_coordinator():
    activation = decide(Snapshot(new_commits=1, conflicts=2))
    assert 4 in activation.roles
    assert any("Needs review" in action for action in activation.actions)


def test_integrated_batch_runs_only_the_fresh_verifier():
    activation = decide(Snapshot(batch_integrated=1))
    assert activation.roles == [8]
    assert activation.spawn_subagent is True
    assert activation.level == "verification"
    assert should_spawn(activation, 8)
    assert not should_spawn(activation, 7)


def test_no_qualifying_improvements_records_a_checkpoint_and_stops():
    activation = decide(Snapshot(new_commits=0, refs_unchanged=False, etag_304=False,
                                 top_rank=0.01))
    assert activation.level == "idle"
    assert activation.roles == []
    assert "checkpoint" in " ".join(activation.actions)


def test_budget_caps_the_role_list():
    activation = decide(Snapshot(new_commits=5, new_evidence_groups=1,
                                 related_changes=5, ready_candidates=1, top_rank=0.9,
                                 conflicts=1, budget=2))
    assert len(activation.roles) <= 2


def test_role_names_are_stable():
    activation = decide(Snapshot(new_commits=1))
    assert roles_for(activation) == ["upstream-discovery", "commit-classification"]
    assert MAX_ROLES == 8


def test_snapshot_from_ledger_computes_rank_and_counts(ledger):
    ledger.upsert_candidate({"id": "c1", "repo": "NousResearch/hermes-agent",
                             "origin_type": "feature", "origin_ref": "a" * 40,
                             "title": "x", "rank": 0.55, "eligibility": "eligible"},
                            state="Ready")
    ledger.upsert_candidate({"id": "c2", "repo": "NousResearch/hermes-agent",
                             "origin_type": "feature", "origin_ref": "b" * 40,
                             "title": "y", "rank": 0.9, "eligibility": "conditional"},
                            state="Classified")
    snapshot = Snapshot.from_ledger(ledger, new_commits=3)
    assert snapshot.ready_candidates == 1
    assert snapshot.qualifying_improvements == 2
    assert snapshot.top_rank == 0.9


def test_plan_from_scan_uses_the_report(ledger):
    class Report:
        commits = 3
        api_304 = 0
        rewrites = 1
        deletions = 0
        features = 2

    activation = plan_from_scan(ledger, Report())
    assert activation.roles[0] == 1
    assert activation.spawn_subagent is True


def test_config_defaults_keep_behaviour_unchanged():
    config = UpstreamConfig.from_mapping({})
    assert config.mode == "off"
    assert config.enabled is False
    assert config.integrates_automatically is False
    assert config.max_agents == 8
    assert config.interval_hours == 6


def test_config_reads_upstream_block_and_clamps_limits():
    config = UpstreamConfig.from_mapping({"upstream": {
        "mode": "AUTO", "auto_integrate": True, "max_agents": 99,
        "batch_max_features": 99, "batch_max_lines": 99999,
        "repositories": "NousResearch/hermes-agent"}})
    assert config.mode == "auto"
    assert config.enabled and config.integrates_automatically
    assert config.max_agents == 8
    assert config.batch_max_features == 5
    assert config.batch_max_lines == 1500
    assert config.repositories == ("NousResearch/hermes-agent",)


def test_config_mode_off_disables_the_engine():
    config = UpstreamConfig.from_mapping({"upstream": {"mode": "off",
                                                       "auto_integrate": True}})
    assert config.enabled is False
    assert config.integrates_automatically is False
