"""Classification: the 17.5 table, security handling, rank arithmetic."""

from __future__ import annotations

import pytest

from agent.upstream.classify import (
    POLICY,
    RANK_THRESHOLD,
    Classification,
    apply_classification,
    classify,
    infer_category,
    public_summary,
    rank_candidates,
)


def test_policy_covers_every_category_in_17_5():
    for name in ("bug", "feature", "performance", "reliability", "security",
                 "compatibility", "memory", "agent", "cli", "architecture",
                 "documentation", "formatting", "cosmetic-refactor", "duplicate",
                 "breaking"):
        assert name in POLICY


@pytest.mark.parametrize("category,eligible,conditional", [
    ("bug", True, False),
    ("feature", True, False),
    ("performance", True, False),
    ("reliability", True, False),
    ("security", True, False),
    ("compatibility", True, False),
    ("memory", True, False),
    ("agent", True, False),
    ("cli", True, False),
    ("architecture", True, True),
    ("documentation", True, True),
    ("formatting", False, False),
    ("cosmetic-refactor", False, False),
    ("duplicate", False, False),
    ("breaking", True, True),
])
def test_eligibility_table(category, eligible, conditional):
    result = classify(subjects=["feat: x"], files=["agent/x.py"], category=category,
                      evidence_strength=0.5)
    assert result.eligible is eligible
    assert result.conditional is conditional


def test_rank_is_benefit_minus_risk():
    result = classify(subjects=["fix: guard against None"], files=["agent/x.py"],
                      lines=100, evidence_strength=0.8)
    assert result.rank == pytest.approx(result.benefit - result.risk)
    assert result.benefit > 0


def test_size_and_core_files_raise_risk():
    small = classify(subjects=["fix: x"], files=["agent/widgets/loader.py"], lines=10)
    big = classify(subjects=["fix: x"], files=["agent/widgets/loader.py"], lines=1500)
    core = classify(subjects=["fix: x"], files=["model_tools.py"], lines=10)
    assert big.risk > small.risk
    assert core.risk > small.risk
    assert "core files" in " ".join(core.risk_factors)


def test_migration_and_breaking_add_risk():
    plain = classify(subjects=["feat: x"], files=["agent/x.py"])
    migration = classify(subjects=["feat: x"], files=["hermes_state_schema.py"],
                         migrations=True)
    breaking = classify(subjects=["feat: x"], files=["agent/x.py"], breaking=True)
    assert migration.risk > plain.risk
    assert breaking.risk > plain.risk


def test_security_fix_is_private_and_ranks_first():
    security = classify(subjects=["fix: path traversal in file reader"],
                        files=["agent/file_safety.py"], lines=400,
                        evidence_strength=0.6)
    assert security.category == "security"
    assert security.security and security.details_private
    summary = public_summary(security, "deadbeefcafe")
    assert summary == "security fix from upstream deadbeefcafe"
    assert "traversal" not in summary


def test_rank_candidates_puts_security_first():
    candidates = [
        {"id": "a", "rank": 0.9, "security": False},
        {"id": "b", "rank": 0.2, "security": True},
        {"id": "c", "rank": 0.5, "security": False},
    ]
    assert [c["id"] for c in rank_candidates(candidates)] == ["b", "a", "c"]


def test_duplicate_is_never_eligible():
    result = classify(subjects=["feat: x"], files=["agent/x.py"], duplicate=True)
    assert result.eligible is False
    assert result.eligibility == "duplicate"


def test_unresolved_issue_blocks_eligibility():
    result = classify(subjects=["fix: x"], files=["agent/x.py"], resolved=False)
    assert result.eligible is False
    assert "not resolved" in result.reason


def test_reverted_feature_is_not_eligible():
    result = classify(subjects=["fix: x"], files=["agent/x.py"], reverted=True)
    assert result.eligible is False
    assert "reverted" in result.reason


def test_evidence_is_required_but_not_sufficient():
    low = classify(subjects=["fix: x"], files=["model_tools.py"], lines=1500,
                   evidence_strength=0.0)
    high = classify(subjects=["fix: x"], files=["agent/x.py"], evidence_strength=1.0,
                    local_relevance=1.0)
    assert high.benefit > low.benefit
    assert high.above_threshold and not low.above_threshold


def test_threshold_is_exposed():
    assert 0 < RANK_THRESHOLD < 1


@pytest.mark.parametrize("subject,files,expected", [
    ("fix: crash on empty file", ["agent/x.py"], "bug"),
    ("feat: add loader", ["agent/x.py"], "feature"),
    ("perf: cache patch ids", ["agent/x.py"], "performance"),
    ("docs: rewrite readme", ["README.md"], "documentation"),
    ("style: reformat loader", ["agent/x.py"], "formatting"),
    ("refactor: split loader", ["agent/x.py"], "cosmetic-refactor"),
    ("fix: CVE-2026-1234 in reader", ["agent/x.py"], "security"),
    ("test: cover loader", ["tests/test_loader.py"], "tests"),
])
def test_infer_category(subject, files, expected):
    assert infer_category([subject], files) == expected


def test_apply_classification_persists_and_moves_to_classified(ledger):
    ledger.upsert_candidate({"id": "cand-9", "repo": "NousResearch/hermes-agent",
                             "origin_type": "feature", "origin_ref": "a" * 40,
                             "title": "widget loader"})
    result = classify(subjects=["feat: widget (#101)"], files=["agent/widget.py"],
                      evidence_strength=0.9)
    apply_classification(ledger, "cand-9", result)
    cand = ledger.get_candidate("cand-9")
    assert cand.state == "Classified"
    assert cand.category == "feature"
    assert cand.rank == pytest.approx(round(result.rank, 4))
    assert [d["gate"] for d in ledger.decisions("cand-9")] == ["improvement"]
