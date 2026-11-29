"""Independent verification: Verified only when tests ran and passed."""

from __future__ import annotations

from pathlib import Path

from agent.upstream import integrate as integ
from agent.upstream.sources import Git, Result
from agent.upstream.verify import CheckResult, Verifier, WorkItem, diff_stat, verify_batch

REPO = "NousResearch/hermes-agent"


def ok_runner(*args, **kwargs):
    return Result(0, "1 passed", "")


def failing_runner(*args, **kwargs):
    return Result(1, "1 failed", "AssertionError")


def test_unverified_when_there_is_no_worktree(ledger):
    ledger.upsert_candidate({"id": "cand-1", "repo": REPO, "origin_type": "feature",
                             "origin_ref": "a" * 40, "title": "x"}, state="Integrated")
    result = Verifier(ledger, command_runner=ok_runner).verify(
        WorkItem(batch=1, diff="diff --git a/x b/x\n+1\n",
                 candidates=[{"id": "cand-1"}], test_commands=[["pytest"]]))
    assert result.state == "Unverified"
    assert result.checks[0].name == "tests" and result.checks[0].status == "not-run"
    assert ledger.get_candidate("cand-1").state == "Unverified"


def test_unverified_when_the_suite_is_missing(ledger, tmp_path):
    ledger.upsert_candidate({"id": "cand-1", "repo": REPO, "origin_type": "feature",
                             "origin_ref": "a" * 40, "title": "x"}, state="Integrated")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    result = Verifier(ledger, command_runner=ok_runner).verify(
        WorkItem(batch=1, diff="", candidates=[{"id": "cand-1"}], worktree=worktree,
                 test_commands=[["pytest"]]))
    assert result.state == "Unverified"
    assert "cannot verify" in result.checks[0].detail


def test_unverified_when_the_runner_cannot_start(ledger, tmp_path):
    ledger.upsert_candidate({"id": "cand-1", "repo": REPO, "origin_type": "feature",
                             "origin_ref": "a" * 40, "title": "x"}, state="Integrated")
    worktree = tmp_path / "wt"
    (worktree / "tests").mkdir(parents=True)

    def broken(*args, **kwargs):
        raise OSError("no interpreter")

    result = Verifier(ledger, command_runner=broken).verify(
        WorkItem(batch=1, diff="", candidates=[{"id": "cand-1"}], worktree=worktree,
                 test_commands=[["pytest"]]))
    assert result.state == "Unverified"
    assert "could not run" in result.checks[0].detail


def test_verified_when_tests_pass_and_provenance_is_complete(bundle, ledger):
    ledger.upsert_candidate({"id": "cand-1", "repo": REPO, "origin_type": "feature",
                             "origin_ref": "a" * 40, "title": "x"}, state="Integrated")
    ledger.record_provenance({"candidate_id": "cand-1", "batch_id": 1,
                              "upstream_sha": "a" * 40,
                              "trailers": {"Upstream-Commit": "a" * 40,
                                           "RUSIE-Candidate": "cand-1",
                                           "RUSIE-Batch": "001"}})
    worktree = bundle.local
    result = Verifier(ledger, command_runner=ok_runner).verify(
        WorkItem(batch=1, diff="diff --git a/tests/test_x.py b/tests/test_x.py\n+1\n",
                 candidates=[{"id": "cand-1"}], worktree=worktree,
                 files=["tests/test_x.py"], test_commands=[["pytest", "-q"]]))
    assert result.state == "Verified", result.as_dict()
    assert ledger.get_candidate("cand-1").state == "Verified"
    gates = [c.name for c in result.checks]
    assert gates == ["tests", "tests_added", "capability_inventory", "provenance", "config"]


def test_failing_tests_are_never_success(bundle, ledger):
    ledger.upsert_candidate({"id": "cand-1", "repo": REPO, "origin_type": "feature",
                             "origin_ref": "a" * 40, "title": "x"}, state="Integrated")
    ledger.record_provenance({"candidate_id": "cand-1", "batch_id": 1,
                              "trailers": {"Upstream-Commit": "a" * 40,
                                           "RUSIE-Candidate": "cand-1",
                                           "RUSIE-Batch": "001"}})
    result = Verifier(ledger, command_runner=failing_runner).verify(
        WorkItem(batch=1, diff="", candidates=[{"id": "cand-1"}],
                 worktree=bundle.local, files=["tests/test_x.py"],
                 test_commands=[["pytest", "-q"]]))
    assert result.state == "Failed"
    assert ledger.get_candidate("cand-1").state == "Needs review"


def test_missing_provenance_fails_verification(bundle, ledger):
    ledger.upsert_candidate({"id": "cand-1", "repo": REPO, "origin_type": "feature",
                             "origin_ref": "a" * 40, "title": "x"}, state="Integrated")
    result = Verifier(ledger, command_runner=ok_runner).verify(
        WorkItem(batch=1, diff="", candidates=[{"id": "cand-1"}],
                 worktree=bundle.local, files=["tests/test_x.py"],
                 test_commands=[["pytest", "-q"]]))
    assert result.state == "Failed"
    provenance = [c for c in result.checks if c.name == "provenance"][0]
    assert provenance.status == "fail"


def test_capability_removal_fails_verification(bundle, ledger):
    integrator = integ.Integrator(ledger, bundle.local,
                                  command_runner=lambda *a, **k: Result(0, "", ""))
    worktree = integrator.create_worktree(3)
    wt = Git(worktree)
    wt.run("rm", "agent/core.py", allow_write=True)
    wt.run("commit", "-m", "remove core", allow_write=True)

    ledger.upsert_candidate({"id": "cand-1", "repo": REPO, "origin_type": "feature",
                             "origin_ref": "a" * 40, "title": "x"}, state="Integrated")
    ledger.record_provenance({"candidate_id": "cand-1", "batch_id": 1,
                              "trailers": {"Upstream-Commit": "a" * 40,
                                           "RUSIE-Candidate": "cand-1",
                                           "RUSIE-Batch": "001"}})
    result = Verifier(ledger, command_runner=ok_runner).verify(
        WorkItem(batch=1, diff="", candidates=[{"id": "cand-1"}], worktree=worktree,
                 base_ref="main", files=["tests/test_x.py"],
                 test_commands=[["pytest", "-q"]]))
    assert result.state == "Failed"
    inventory = [c for c in result.checks if c.name == "capability_inventory"][0]
    assert "agent/core.py" in inventory.detail


def test_diff_stat_counts_files_and_lines():
    diff = ("diff --git a/x b/x\n--- a/x\n+++ b/x\n+one\n+two\n-three\n")
    assert diff_stat(diff) == "1 files changed, 2 insertions(+), 1 deletions(-)"


def test_verifier_sees_only_the_work_item():
    item = WorkItem(batch=7, diff="", candidates=[{"id": "c"}],
                    test_commands=[["pytest"]])
    verifier = Verifier.__new__(Verifier)
    assert set(WorkItem.__dataclass_fields__) == {
        "batch", "diff", "candidates", "test_commands", "worktree", "base_ref", "files"}
    assert item.batch == 7


def test_verify_batch_wrapper_reads_the_ledger(bundle, ledger):
    ledger.upsert_candidate({"id": "cand-1", "repo": REPO, "origin_type": "feature",
                             "origin_ref": "a" * 40, "title": "x"}, state="Integrated")
    ledger.record_provenance({"candidate_id": "cand-1", "batch_id": 5,
                              "trailers": {"Upstream-Commit": "a" * 40,
                                           "RUSIE-Candidate": "cand-1",
                                           "RUSIE-Batch": "005"}})
    ledger.create_batch(5, "rusie/batch-005", features=["cand-1"])
    result = verify_batch(ledger, 5, worktree=bundle.local, base_ref="HEAD",
                          test_commands=[["pytest", "-q"]],
                          command_runner=ok_runner)
    assert result.batch == 5
    assert result.state in ("Verified", "Failed")
