"""Force-push / rewrite and deleted-ref detection on real refs."""

from __future__ import annotations

from agent.upstream.history import (
    REF_KIND_CREATED,
    REF_KIND_DELETED,
    REF_KIND_REWRITE,
    REF_KIND_UPDATED,
    detect_history,
    diff_refs,
    load_snapshot,
    snapshot_refs,
)
from agent.upstream.ledger import STATE_INTEGRATED
from agent.upstream.sources import Git

REPO = "NousResearch/hermes-agent"


def test_snapshot_reads_remote_refs(bundle):
    git = Git(bundle.local)
    refs = snapshot_refs(git, "upstream")
    assert "refs/remotes/upstream/main" in refs
    assert len(refs["refs/remotes/upstream/main"]) == 40


def test_first_scan_records_created_refs(bundle, ledger):
    git = Git(bundle.local)
    report = detect_history(ledger, git, repo=REPO, remote="upstream")
    kinds = {change.kind for change in report.changes}
    assert REF_KIND_CREATED in kinds
    assert report.rewrites == [] and report.deletions == []
    assert load_snapshot(ledger, REPO, "upstream")


def test_fast_forward_is_an_update_not_a_rewrite(bundle, ledger):
    git = Git(bundle.local)
    detect_history(ledger, git, repo=REPO, remote="upstream")
    bundle.commit("agent/core.py", "def core():\n    return 2\n", "feat: core returns 2")
    git.run("fetch", "--prune", "upstream")
    report = detect_history(ledger, git, repo=REPO, remote="upstream")
    assert [c.kind for c in report.changes] == [REF_KIND_UPDATED]
    assert report.rewrites == []


def test_force_push_is_detected_as_a_rewrite(bundle, ledger):
    git = Git(bundle.local)
    detect_history(ledger, git, repo=REPO, remote="upstream")
    _old = git.rev("upstream/main")
    bundle.commit("agent/core.py", "def core():\n    return 3\n", "feat: core returns 3")
    git.run("fetch", "--prune", "upstream")
    detect_history(ledger, git, repo=REPO, remote="upstream")
    old_tip = git.rev("upstream/main")
    bundle.amend_upstream("feat: core returns 3, amended")
    git.run("fetch", "--prune", "upstream")
    report = detect_history(ledger, git, repo=REPO, remote="upstream")
    assert len(report.rewrites) == 1
    change = report.rewrites[0]
    assert change.old_sha == old_tip
    assert change.new_sha == git.rev("upstream/main")
    assert "force-push" in change.detail
    events = ledger.ref_events(REF_KIND_REWRITE)
    assert events and events[0]["old_sha"] == old_tip


def test_rewrite_reopens_the_candidate_whose_origin_was_removed(bundle, ledger):
    git = Git(bundle.local)
    detect_history(ledger, git, repo=REPO, remote="upstream")
    sha = bundle.commit("agent/core.py", "def core():\n    return 4\n", "feat: core 4")
    git.run("fetch", "--prune", "upstream")
    detect_history(ledger, git, repo=REPO, remote="upstream")
    ledger.upsert_candidate({"id": "cand-4", "repo": REPO, "origin_type": "commit",
                             "origin_ref": sha, "title": "core 4"},
                            state=STATE_INTEGRATED)
    bundle.amend_upstream("feat: core 4 (rewritten)")
    git.run("fetch", "--prune", "upstream")
    detect_history(ledger, git, repo=REPO, remote="upstream")
    cand = ledger.get_candidate("cand-4")
    assert cand.state == "Needs review"
    assert "force-pushed" in cand.state_reason


def test_deleted_ref_is_recorded_not_forgotten(bundle, ledger):
    git = Git(bundle.local)
    bundle.git(bundle.author, "checkout", "-b", "feature-temp")
    bundle.commit("agent/temp.py", "TEMP = True\n", "feat: temp branch")
    bundle.git(bundle.author, "checkout", "main")
    bundle.git(bundle.author, "push", "origin", "feature-temp")
    git.run("fetch", "--prune", "upstream")
    detect_history(ledger, git, repo=REPO, remote="upstream")

    bundle.delete_upstream_branch("feature-temp")
    git.run("fetch", "--prune", "upstream")
    report = detect_history(ledger, git, repo=REPO, remote="upstream")
    deleted = [c.ref for c in report.deletions]
    assert "refs/remotes/upstream/feature-temp" in deleted
    assert "refs/remotes/upstream/main" not in deleted
    assert ledger.ref_events(REF_KIND_DELETED)
    assert "refs/remotes/upstream/feature-temp" not in snapshot_refs(git, "upstream")


def test_diff_refs_classifies_every_transition(bundle):
    git = Git(bundle.local)
    head = git.rev("upstream/main")
    old = {"refs/remotes/upstream/main": head,
           "refs/remotes/upstream/gone": head}
    new = {"refs/remotes/upstream/main": head,
           "refs/remotes/upstream/fresh": head}
    changes = {c.ref: c.kind for c in diff_refs(git, old, new)}
    assert changes["refs/remotes/upstream/gone"] == REF_KIND_DELETED
    assert changes["refs/remotes/upstream/fresh"] == REF_KIND_CREATED
