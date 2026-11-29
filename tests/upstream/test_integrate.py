"""Batch integration: worktrees, authorship, conflicts, superset rule, guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.upstream import integrate as integ
from agent.upstream.features import group_commits, persist_groups
from agent.upstream.ledger import Ledger
from agent.upstream.sources import Git, Result, batch_worktree

REPO = "NousResearch/hermes-agent"


def collect(bundle, *shas):
    git = Git(bundle.local)
    commits = []
    for sha in shas:
        raw = git.out("log", "-1", "--format=%H%x00%an%x00%aI%x00%s%x00%b", sha)
        parts = raw.split("\x00")
        files = git.out("diff-tree", "--no-commit-id", "--name-only", "-r", sha).splitlines()
        deleted = []
        for line in git.out("diff-tree", "--no-commit-id", "--name-status", "-r", sha).splitlines():
            bits = line.split("\t")
            if len(bits) >= 2 and bits[0].startswith("D"):
                deleted.append(bits[1])
        commits.append({"sha": parts[0], "author": parts[1], "date": parts[2],
                        "subject": parts[3], "body": parts[4] if len(parts) > 4 else "",
                        "files": files, "deleted_files": deleted})
    return group_commits(commits, repo=REPO)[0]


def prepare(bundle, ledger, *shas, files=None):
    group = collect(bundle, *shas)
    fid = persist_groups(ledger, [group])[0]
    cid = f"cand:{fid}"
    ledger.set_state(cid, "Ready", reason="test fixture", actor="test")
    if files:
        cand = ledger.get_candidate(cid)
        ledger.upsert_candidate({"id": cid, "repo": cand.repo,
                                 "origin_type": cand.origin_type,
                                 "origin_ref": cand.origin_ref, "title": cand.title,
                                 "files": list(files),
                                 "lines_changed": cand.lines_changed})
        ledger.set_state(cid, "Ready", reason="test fixture", actor="test")
    return cid, group


def make_integrator(ledger, bundle, *, max_features=5, max_lines=1500):
    return integ.Integrator(
        ledger, bundle.local, max_features=max_features, max_lines=max_lines,
        command_runner=lambda *a, **k: Result(0, "ok", ""))


def test_clean_feature_is_applied_with_authorship_and_trailers(bundle, ledger):
    sha = bundle.commit("agent/widgets/loader.py", "def load():\n    return []\n",
                        "feat: add widget loader (#101)",
                        extra_files={"tests/test_widgets.py":
                                     "def test_load():\n    assert True\n"})
    bundle.fetch()
    cid, group = prepare(bundle, ledger, sha)

    report = make_integrator(ledger, bundle).integrate_batch(
        candidate_ids=[cid], run_tests=False)

    assert report.integrated == [cid]
    assert report.state == "integrated"
    worktree = batch_worktree(bundle.local, report.number)
    assert (worktree / "agent/widgets/loader.py").exists()
    assert not (bundle.local / "agent/widgets/loader.py").exists(), \
        "the running checkout must not be touched"

    wt = Git(worktree)
    message = wt.out("log", "-1", "--format=%B")
    assert f"Upstream-Commit: {sha}" in message
    assert f"RUSIE-Candidate: {cid}" in message
    assert f"RUSIE-Batch: {report.number:03d}" in message
    assert "(cherry picked from commit" in message
    assert wt.out("log", "-1", "--format=%an") == "Upstream Dev"

    assert ledger.get_candidate(cid).state == "Integrated"
    rows = ledger.provenance_for(cid)
    assert rows and rows[0]["upstream_sha"] == sha
    assert rows[0]["trailers"]["RUSIE-Batch"] == f"{report.number:03d}"
    batch = ledger.get_batch(report.number)
    assert batch["state"] == "integrated"


def test_conflict_with_custom_code_becomes_needs_review_and_batch_continues(bundle, ledger):
    # The instance owns this path; upstream independently adds the same path.
    bundle.commit_local("agent/custom.py", "LOCAL_BEHAVIOUR = 'keep me'\n",
                        "custom: my own module")
    conflicting = bundle.commit("agent/custom.py", "UPSTREAM_BEHAVIOUR = 'theirs'\n",
                                "feat: upstream module (#201)")
    clean = bundle.commit("agent/other.py", "OTHER = 1\n", "feat: other module (#202)")
    bundle.fetch()

    bad, _ = prepare(bundle, ledger, conflicting)
    good, _ = prepare(bundle, ledger, clean)
    report = make_integrator(ledger, bundle).integrate_batch(
        candidate_ids=[bad, good], run_tests=False)

    assert report.needs_review == [bad]
    assert report.integrated == [good]
    assert report.state == "partial"
    assert ledger.get_candidate(bad).state == "Needs review"
    assert "user-owned" in ledger.get_candidate(bad).state_reason

    # Custom code untouched in the checkout and in the batch worktree.
    assert (bundle.local / "agent/custom.py").read_text(encoding="utf-8") == \
        "LOCAL_BEHAVIOUR = 'keep me'\n"
    worktree = batch_worktree(bundle.local, report.number)
    assert (worktree / "agent/custom.py").read_text(encoding="utf-8") == \
        "LOCAL_BEHAVIOUR = 'keep me'\n"
    assert (worktree / "agent/other.py").exists()


def test_upstream_deletion_is_never_applied_to_local_code(bundle, ledger):
    bundle.commit_local("agent/core.py", "def core():\n    return 'local special'\n",
                        "custom: our own core behaviour")
    deletion = bundle.delete("agent/core.py", "refactor: drop core module (#301)")
    bundle.fetch()
    cid, group = prepare(bundle, ledger, deletion)
    assert group.members[0].subject.startswith("refactor")
    assert group.members[0].deleted_files == ("agent/core.py",)

    report = make_integrator(ledger, bundle).integrate_batch(
        candidate_ids=[cid], run_tests=False)

    assert report.needs_review == [cid]
    assert "superset" in report.detail[0]["reason"]
    assert (bundle.local / "agent/core.py").exists()
    worktree = batch_worktree(bundle.local, report.number)
    assert (worktree / "agent/core.py").read_text(encoding="utf-8") == \
        "def core():\n    return 'local special'\n"
    assert Git(worktree).out("rev-parse", "HEAD") == Git(bundle.local).out("rev-parse", "main")


def test_guard_refuses_discard_when_worktree_has_foreign_changes(bundle, ledger):
    integrator = make_integrator(ledger, bundle)
    worktree = integrator.create_worktree(9)
    (worktree / "user-notes.txt").write_text("not mine\n", encoding="utf-8")

    allowed, reason = integ.guard_allows_discard(Git(worktree), batch_paths=[])
    assert allowed is False
    assert "did not create" in reason

    discarded, why = integ.discard_batch_changes(Git(worktree), batch_paths=[])
    assert discarded is False
    assert (worktree / "user-notes.txt").exists(), "foreign file must survive"


def test_guard_allows_discard_of_batch_created_changes(bundle, ledger):
    integrator = make_integrator(ledger, bundle)
    worktree = integrator.create_worktree(10)
    (worktree / "agent/generated.py").write_text("X = 1\n", encoding="utf-8")

    allowed, reason = integ.guard_allows_discard(Git(worktree),
                                                 batch_paths=["agent/generated.py"])
    assert allowed is True, reason
    assert integ.discard_batch_changes(Git(worktree),
                                       ["agent/generated.py"])[0] is True
    assert not (worktree / "agent/generated.py").exists()


def test_batch_size_limits_are_enforced(bundle, ledger):
    for n in range(6):
        ledger.upsert_candidate({"id": f"c{n}", "repo": REPO, "origin_type": "feature",
                                 "origin_ref": f"{n:040d}", "title": f"f{n}",
                                 "lines_changed": 400, "rank": 1.0},
                                state="Ready")
    integrator = make_integrator(ledger, bundle, max_features=5, max_lines=1500)
    chosen, lines = integrator.select(ledger.list_candidates(state="Ready"))
    assert len(chosen) == 3
    assert lines == 1200

    small = integ.Integrator(ledger, bundle.local, max_features=2, max_lines=1500)
    chosen, _ = small.select([c for c in ledger.list_candidates(state="Ready")
                              if c.id in ("c0", "c1", "c2")])
    assert len(chosen) == 2
    assert integ.MAX_FEATURES == 5 and integ.MAX_LINES == 1500


def test_batch_numbering_and_branch_name(bundle, ledger):
    integrator = make_integrator(ledger, bundle)
    assert integrator.branch_name(1) == "rusie/batch-001"
    integrator.create_worktree(1)
    assert integrator.ledger.max_batch_number() == 1
    assert integrator.next_batch_number() == 2


def test_candidate_held_by_another_worker_is_skipped(bundle, ledger):
    sha = bundle.commit("agent/widgets/loader.py", "X = 1\n", "feat: widget (#401)")
    bundle.fetch()
    cid, _ = prepare(bundle, ledger, sha)
    assert ledger.claim(cid, "other-worker")

    report = make_integrator(ledger, bundle).integrate_batch(
        candidate_ids=[cid], run_tests=False)
    assert report.skipped == [cid]
    assert report.integrated == []
    assert ledger.get_candidate(cid).owner == "other-worker"


def test_reconstruction_drops_out_of_scope_files(bundle, ledger):
    sha = bundle.commit(
        "agent/widgets/loader.py", "def load():\n    return []\n",
        "feat: widget loader (#501)",
        extra_files={"docs/unrelated.md": "# unrelated\n",
                     "agent/other/unrelated.py": "Y = 2\n"})
    bundle.fetch()
    cid, group = prepare(bundle, ledger, sha)
    from agent.upstream.reconstruct import build_series

    series = build_series(Git(bundle.local), group, candidate_id=cid, batch_number=1,
                          scope_paths=["agent/widgets/loader.py"],
                          scope_prefixes=("tests/",))
    assert "docs/unrelated.md" in series.dropped
    assert "docs/unrelated.md" not in series.files
    assert "diff --git a/docs/unrelated.md" not in series.items[0].patch


def test_capability_snapshot_detects_removals(bundle):
    git = Git(bundle.local)
    before = integ.capability_snapshot(bundle.local, ref="HEAD", git=git)
    assert "agent/core.py" in before
    after = [name for name in before if name != "agent/core.py"]
    assert set(before) - set(after) == {"agent/core.py"}


def test_candidate_with_missing_prerequisite_is_blocked_before_applying(bundle, ledger):
    sha = bundle.commit("agent/widgets/loader.py", "X = 1\n", "feat: widget (#701)")
    bundle.fetch()
    cid, _ = prepare(bundle, ledger, sha)
    cand = ledger.get_candidate(cid)
    ledger.upsert_candidate({"id": cid, "repo": cand.repo,
                             "origin_type": cand.origin_type,
                             "origin_ref": cand.origin_ref, "title": cand.title,
                             "requires": ["cand-missing"]})
    ledger.set_state(cid, "Ready", reason="ready but dependent", actor="test")

    report = make_integrator(ledger, bundle).integrate_batch(
        candidate_ids=[cid], run_tests=False)

    assert report.blocked == [cid]
    assert report.integrated == []
    cand = ledger.get_candidate(cid)
    assert cand.state == "Blocked (dependency)"
    assert "cand-missing" in cand.state_reason
    worktree = batch_worktree(bundle.local, report.number)
    assert not (worktree / "agent/widgets/loader.py").exists()
