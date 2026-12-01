"""Batch integration in isolated worktrees (spec 17.8).

Rules this module enforces:

* every write happens under ``.worktrees/rusie/batch-NNN`` on ``rusie/batch-NNN``;
* a feature is applied as a real patch series (``cherry-pick -x``, else ``git am -3``),
  so upstream authorship survives;
* a conflict that would overwrite local or custom code drops **that feature** into
  *Needs review* and the rest of the batch continues;
* an upstream change that deletes something this instance has is never applied as a
  deletion (superset rule) — it is deferred/reviewed instead;
* at most ``batch_max_features`` features or ``batch_max_lines`` changed lines;
* a batch worktree is only cleaned with ``reset --hard``/``clean`` when every dirty
  path was created by the batch. Otherwise the guard refuses and we stop.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from . import compare as cmp
from . import deps as deps_mod
from . import reconstruct
from .ledger import (Candidate, Ledger, STATE_BLOCKED, STATE_INTEGRATED, STATE_IN_PROGRESS,
                     STATE_NEEDS_REVIEW, STATE_READY, STATE_SUPERSEDED, STATE_UNVERIFIED)
from .sources import (CommandError, Git, Result, WriteOperationRefused, _default_runner,
                      _git_env, batch_worktree)

MAX_FEATURES = 5
MAX_LINES = 1500

DEFAULT_TEST_COMMAND = ("python", "-m", "pytest", "-q", "-x")


@dataclass
class TestOutcome:
    ran: bool
    passed: bool
    command: List[str] = field(default_factory=list)
    output: str = ""
    reason: str = ""

    @property
    def unverified(self) -> bool:
        return not self.ran

    def as_dict(self) -> Dict[str, Any]:
        return {"ran": self.ran, "passed": self.passed, "command": list(self.command),
                "output_tail": self.output[-2000:], "reason": self.reason,
                "unverified": self.unverified}


@dataclass
class BatchReport:
    number: int
    branch: str
    worktree: str = ""
    base_ref: str = ""
    state: str = "open"
    integrated: List[str] = field(default_factory=list)
    needs_review: List[str] = field(default_factory=list)
    blocked: List[str] = field(default_factory=list)
    superseded: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    files: List[str] = field(default_factory=list)
    lines_changed: int = 0
    tests: Dict[str, Any] = field(default_factory=dict)
    checks: Dict[str, Any] = field(default_factory=dict)
    removals: List[str] = field(default_factory=list)
    detail: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.state in ("integrated", "verified") and not self.removals

    def as_dict(self) -> Dict[str, Any]:
        return {
            "number": self.number, "branch": self.branch, "worktree": self.worktree,
            "base_ref": self.base_ref, "state": self.state,
            "integrated": list(self.integrated), "needs_review": list(self.needs_review),
            "blocked": list(self.blocked), "superseded": list(self.superseded),
            "skipped": list(self.skipped), "files": list(self.files),
            "lines_changed": self.lines_changed, "tests": dict(self.tests),
            "checks": dict(self.checks), "removals": list(self.removals),
            "detail": list(self.detail),
        }


def guard_allows_discard(git: Git, batch_paths: Iterable[str]) -> tuple[bool, str]:
    """``reset --hard``/``clean`` are only legal when every dirty path is ours."""
    owned = {p.replace("\\", "/") for p in batch_paths}
    status = git.run("status", "--porcelain", check=False).stdout
    foreign: List[str] = []
    for line in status.splitlines():
        if len(line) < 4:
            continue
        path = line[3:].strip().replace("\\", "/").strip('"')
        if path not in owned:
            foreign.append(path)
    if foreign:
        return False, ("refusing destructive git: worktree has changes the batch did "
                       f"not create: {', '.join(foreign[:5])}")
    return True, "ok"


def discard_batch_changes(git: Git, batch_paths: Iterable[str]) -> tuple[bool, str]:
    allowed, reason = guard_allows_discard(git, batch_paths)
    if not allowed:
        return False, reason
    git.run("reset", "--hard", "HEAD", check=False, allow_write=True)
    git.run("clean", "-fd", check=False, allow_write=True)
    return True, "discarded"


def capability_snapshot(root: Path, *, ref: Optional[str] = None,
                        git: Optional[Git] = None) -> List[str]:
    """Names of capability-bearing modules/tools/skills. Used for zero-removal checks."""
    prefixes = ("agent/", "tools/", "hermes_cli/", "plugins/", "skills/", "optional-skills/",
                "cron/", "gateway/", "hermes_platform/")
    names: List[str] = []
    if ref and git is not None:
        out = git.run("ls-tree", "-r", "--name-only", ref, check=False).stdout
        names = [n for n in out.splitlines() if n.startswith(prefixes)]
    else:
        base = Path(root)
        for prefix in prefixes:
            directory = base / prefix.rstrip("/")
            if not directory.is_dir():
                continue
            for path in directory.rglob("*"):
                if path.is_file() and path.suffix in (".py", ".md") or path.is_dir():
                    names.append(path.relative_to(base).as_posix())
    return sorted(set(names))


class Integrator:
    def __init__(self, ledger: Ledger, repo_root: Path, *,
                 git: Optional[Git] = None,
                 base_ref: Optional[str] = None,
                 max_features: int = MAX_FEATURES,
                 max_lines: int = MAX_LINES,
                 command_runner: Optional[Callable[..., Result]] = None,
                 test_command: Sequence[str] = DEFAULT_TEST_COMMAND,
                 python: Optional[str] = None) -> None:
        self.ledger = ledger
        self.repo_root = Path(repo_root)
        self.git = git or Git(self.repo_root)
        self.base_ref = base_ref or self._current_branch()
        self.max_features = max_features
        self.max_lines = max_lines
        self.command_runner = command_runner or _default_runner
        self.test_command = list(test_command)
        self.python = python or sys.executable
        self.write_calls: List[List[str]] = []

    def _current_branch(self) -> str:
        out = self.git.run("rev-parse", "--abbrev-ref", "HEAD", check=False)
        return out.stdout.strip() or "HEAD"

    # -- worktrees ---------------------------------------------------------
    def next_batch_number(self) -> int:
        return self.ledger.max_batch_number() + 1

    def branch_name(self, number: int) -> str:
        return f"rusie/batch-{number:03d}"

    def _exclude_worktrees(self) -> None:
        """Keep ``.worktrees/`` out of ``git status`` (local exclude, not a commit)."""
        try:
            common = self.git.run("rev-parse", "--git-common-dir", check=False).stdout.strip()
            if not common:
                return
            common_path = Path(common)
            if not common_path.is_absolute():
                common_path = (self.repo_root / common_path).resolve()
            exclude = common_path / "info" / "exclude"
            exclude.parent.mkdir(parents=True, exist_ok=True)
            existing = exclude.read_text(encoding="utf-8-sig") if exclude.exists() else ""
            if ".worktrees/" not in existing:
                with exclude.open("a", encoding="utf-8-sig") as handle:
                    handle.write("\n.worktrees/\n")
        except OSError:  # pragma: no cover - defensive
            pass

    def create_worktree(self, number: int, *, base_ref: Optional[str] = None) -> Path:
        path = batch_worktree(self.repo_root, number)
        branch = self.branch_name(number)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._exclude_worktrees()
        if not path.exists():
            result = self.git.run("worktree", "add", "-b", branch, str(path),
                                  base_ref or self.base_ref, check=False, allow_write=True)
            if result.returncode != 0 and "already exists" not in (result.stderr or ""):
                raise CommandError(["git", "worktree", "add", branch], result.returncode,
                                   result.stdout, result.stderr)
            self.write_calls.append(["worktree", "add", branch])
        self.ledger.create_batch(number, branch, worktree=str(path),
                                 base_ref=base_ref or self.base_ref)
        return path

    # -- batch selection ---------------------------------------------------
    def select(self, candidates: Sequence[Candidate]) -> tuple[List[Candidate], int]:
        chosen: List[Candidate] = []
        lines = 0
        for cand in candidates:
            if len(chosen) >= self.max_features:
                break
            if cand.lines_changed and lines + cand.lines_changed > self.max_lines:
                continue
            chosen.append(cand)
            lines += cand.lines_changed or 0
        return chosen, lines

    # -- integration -------------------------------------------------------
    def integrate_batch(self, number: Optional[int] = None, *,
                        candidate_ids: Optional[Sequence[str]] = None,
                        run_tests: bool = True) -> BatchReport:
        number = number or self.ledger.max_batch_number() + 1
        report = BatchReport(number=number, branch=self.branch_name(number),
                             base_ref=self.base_ref)
        pending = self._pending(candidate_ids)
        chosen, lines = self.select(pending)
        report.lines_changed = lines
        if not chosen:
            report.state = "empty"
            self._persist(report)
            return report

        worktree = self.create_worktree(number)
        report.worktree = str(worktree)
        wt_git = Git(worktree)
        before = capability_snapshot(worktree, ref="HEAD", git=wt_git)
        batch_paths: Set[str] = set()

        for cand in chosen:
            if not self.ledger.claim(cand.id, "integrator"):
                report.skipped.append(cand.id)
                self.ledger.release(cand.id, "integrator")
                continue
            outcome = self._integrate_one(cand, wt_git, worktree, number, batch_paths)
            report.detail.append(outcome)
            status = outcome["status"]
            if status == "integrated":  # health: allow HX011 -- upstream data is untrusted; degrade one item, never crash the scan
                report.integrated.append(cand.id)
            elif status == "needs_review":
                report.needs_review.append(cand.id)
            elif status == "blocked":
                report.blocked.append(cand.id)
            elif status == "superseded":
                report.superseded.append(cand.id)
            else:
                report.skipped.append(cand.id)
            self.ledger.release(cand.id, "integrator")

        after = capability_snapshot(worktree, ref="HEAD", git=wt_git)
        report.removals = sorted(set(before) - set(after))
        report.files = sorted(batch_paths)
        report.checks = self.run_checks(worktree, feature_tests=self._feature_tests(report))
        if run_tests:
            report.tests = self.run_tests(worktree, report.files).as_dict()
        else:
            report.tests = TestOutcome(False, False, reason="tests disabled by caller").as_dict()

        report.state = self._final_state(report)
        self._set_batch_items(report, number)
        deps_mod.recheck_blocked(self.ledger, self.git)
        self._persist(report)
        return report

    def _max_batch_number(self) -> int:
        return self.ledger.max_batch_number()

    def _pending(self, candidate_ids: Optional[Sequence[str]]) -> List[Candidate]:
        if candidate_ids:
            out = []
            for cid in candidate_ids:
                cand = self.ledger.find_candidate(cid)
                if cand is not None:
                    out.append(cand)
            return out
        ready = self.ledger.list_candidates(state=STATE_READY)
        classified = [c for c in self.ledger.list_candidates(state="Classified")
                      if c.eligibility in ("eligible", "conditional")]
        return sorted(ready + classified, key=lambda c: (0 if c.security else 1,
                                                         -(c.rank or 0), c.id))

    def _integrate_one(self, cand: Candidate, wt_git: Git, worktree: Path, number: int,
                       batch_paths: Set[str]) -> Dict[str, Any]:
        # Dependency gate before touching the worktree.
        unmet = [ref for ref in (cand.requires or ())
                 if not deps_mod.prerequisite_present(self.ledger, self.git, ref)]
        if unmet:
            self.ledger.set_state(
                cand.id, STATE_BLOCKED,
                reason="missing prerequisite: " + ", ".join(unmet), actor="integrator")
            self.ledger.record_decision(cand.id, "dependency", "fail",
                                        reason="unmet: " + ", ".join(unmet))
            return {"candidate": cand.id, "status": "blocked", "reason": ", ".join(unmet)}

        group = self._group_for(cand)
        files = [f for f in (cand.files or (group.files if group else ()))]

        if group is not None and getattr(group, "fully_reverted", False):
            self.ledger.set_state(cand.id, STATE_SUPERSEDED,
                                  reason="upstream reverted this feature", actor="integrator")
            return {"candidate": cand.id, "status": "superseded",
                    "reason": "upstream revert"}

        # Superset rule: never apply an upstream deletion of something we have.
        if group is not None:
            deletions = [d for m in group.ordered for d in m.deleted_files]
            owned = [d for d in deletions if self._locally_owned(d)]
            if owned:
                self.ledger.set_state(
                    cand.id, STATE_NEEDS_REVIEW,
                    reason="upstream removes local capability: " + ", ".join(owned[:3]),
                    actor="integrator")
                return {"candidate": cand.id, "status": "needs_review",
                        "reason": "superset rule", "paths": owned}

        series = reconstruct.build_series(
            self.git, group, candidate_id=cand.id, batch_number=number,
            scope_paths=files or None,
            pr=(f"NousResearch/hermes-agent#{group.prs[0]}" if group and group.prs else None),
            issue=(f"#{group.issues[0]}" if group and group.issues else None))\
            if group is not None else reconstruct.PatchSeries(feature_id=cand.id)

        if series.empty:
            self.ledger.set_state(cand.id, STATE_NEEDS_REVIEW,
                                  reason="no in-scope patch could be reconstructed",
                                  actor="integrator")
            return {"candidate": cand.id, "status": "needs_review",
                    "reason": "empty series"}

        applied = reconstruct.apply_series(wt_git, series, worktree=worktree)
        touched = set(series.files)
        if not applied["applied"]:
            failed = [r for r in applied["results"] if not r["applied"]]
            conflict_paths = touched or set(files)
            user_conflict = any(
                self._ownership(f) in (cmp.CUSTOM, cmp.MODIFIED_UPSTREAM)
                for f in conflict_paths)
            dropped, reason = discard_batch_changes(wt_git, batch_paths | touched)
            if user_conflict or not dropped:
                self.ledger.set_state(
                    cand.id, STATE_NEEDS_REVIEW,
                    reason=("conflict with user-owned code" if user_conflict else reason),
                    actor="integrator")
                return {"candidate": cand.id, "status": "needs_review",
                        "reason": reason, "conflict": True,
                        "paths": sorted(user_conflict_paths(self, conflict_paths)),
                        "detail": failed[:1]}
            self.ledger.set_state(cand.id, STATE_NEEDS_REVIEW,
                                  reason="patch conflict", actor="integrator")
            return {"candidate": cand.id, "status": "needs_review",
                    "reason": "patch conflict", "detail": failed[:1]}

        batch_paths |= touched
        for item in series.items:
            if item.is_empty:
                continue
            self.ledger.record_provenance({
                "candidate_id": cand.id, "batch_id": number,
                "upstream_sha": item.sha,
                "upstream_pr": item.trailers.get("Upstream-PR"),
                "upstream_issue": item.trailers.get("Upstream-Issue"),
                "local_sha": wt_git.rev("HEAD"), "trailers": item.trailers})
        self.ledger.set_state(cand.id, STATE_INTEGRATED,
                              reason=f"applied in batch-{number:03d}", actor="integrator")
        self.ledger.record_decision(cand.id, "compatibility", "pass",
                                    batch_id=number, reason="applied cleanly",
                                    payload=applied)
        return {"candidate": cand.id, "status": "integrated",
                "commits": [i.sha for i in series.items if not i.is_empty],
                "result": applied}

    def _group_for(self, cand: Candidate):
        from . import features as feat_mod

        feature = self.ledger.get_feature(cand.feature_id) if cand.feature_id else None
        if not feature:
            return None
        group = feat_mod.FeatureGroup(repo=cand.repo)
        for member in feature.get("members", []):
            sha = member["commit_sha"]
            deleted = []
            status = self.git.run("diff-tree", "--no-commit-id", "--name-status", "-r",
                                  sha, check=False)
            for line in status.stdout.splitlines():
                parts = line.split("\t")
                if len(parts) >= 2 and parts[0].startswith("D"):
                    deleted.append(parts[1])
            group.members.append(feat_mod.Member(
                sha=sha, role=member.get("role", "member"),
                reason=member.get("reason", ""), author=member.get("author", ""),
                date=member.get("committed_at", ""),
                files=tuple(member.get("files") or ()),
                deleted_files=tuple(deleted)))
        group.join_reasons = []
        # Reverts are represented by role, so effective_members already excludes them.
        return group

    def _ownership(self, path: str) -> str:
        cls = cmp.ownership_for_config(path)
        if cls:
            return cls
        base = cmp.merge_base(self.git, "HEAD", f"upstream/{self._upstream_branch()}")
        return cmp.ownership(self.git, path, merge_base=base)

    def _upstream_branch(self) -> str:
        out = self.git.run("symbolic-ref", "--quiet", "--short",
                           "refs/remotes/upstream/HEAD", check=False)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip().split("/", 1)[1]
        return "main"

    def _locally_owned(self, path: str) -> bool:
        if not (self.repo_root / path).exists():
            return False
        return self._ownership(path) in (cmp.CUSTOM, cmp.MODIFIED_UPSTREAM)

    def _feature_tests(self, report: BatchReport) -> List[str]:
        tests: List[str] = []
        for cid in report.integrated:
            cand = self.ledger.find_candidate(cid)
            if not cand:
                continue
            feature = self.ledger.get_feature(cand.feature_id) if cand.feature_id else None
            for member in (feature or {}).get("members", []):
                for path in member.get("files") or []:
                    if path.startswith("tests/") and path.endswith(".py") and path not in tests:
                        tests.append(path)
        return tests

    # -- checks ------------------------------------------------------------
    def run_tests(self, worktree: Path, files: Sequence[str],
                  *, extra: Sequence[str] = ()) -> TestOutcome:
        home = Path(worktree) / ".rusie-home"
        home.mkdir(parents=True, exist_ok=True)
        env = _git_env()
        env["HERMES_HOME"] = str(home)
        env["PYTHONPATH"] = str(worktree)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        command = [self.python, "-m", "pytest", "-q", "-x", *extra]
        suite_dir = Path(worktree) / "tests"
        if not suite_dir.exists():
            return TestOutcome(False, False, command=command,
                               reason="test suite unavailable in worktree; Unverified")
        try:
            result = self.command_runner(command, worktree, None, env, 1800.0)
        except (OSError, ValueError) as exc:
            return TestOutcome(False, False, command=command,
                               reason=f"tests could not run: {exc}")
        except subprocess.TimeoutExpired:
            return TestOutcome(False, False, command=command,
                               reason="tests timed out; Unverified")
        return TestOutcome(result.returncode == 0, result.returncode == 0,
                           command=command, output=f"{result.stdout}\n{result.stderr}",
                           reason="" if result.returncode == 0 else "tests failed")

    def run_checks(self, worktree: Path, *, feature_tests: Sequence[str] = ()) -> Dict[str, Any]:
        checks: Dict[str, Any] = {"tests_added_present": True, "config_valid": None,
                                  "scripts_check": None, "deps_installable": None}
        for path in feature_tests:
            if not (Path(worktree) / path).exists():
                checks["tests_added_present"] = False
        script = Path(worktree) / "scripts" / "check"
        if script.exists():
            env = _git_env()
            env["HERMES_HOME"] = str(Path(worktree) / ".rusie-home")
            try:
                result = self.command_runner(["python", str(script)], worktree, None, env,
                                             600.0)
                checks["scripts_check"] = result.returncode == 0
            except Exception as exc:  # pragma: no cover - defensive  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
                checks["scripts_check"] = f"error: {exc}"
        return checks

    def _final_state(self, report: BatchReport) -> str:
        if report.removals:
            return "rejected: capability removals"
        if not report.integrated and report.needs_review:
            return "needs-review"
        if report.integrated and (report.needs_review or report.blocked):
            return "partial"
        if report.integrated:
            return "integrated"
        return "empty"

    def _set_batch_items(self, report: BatchReport, number: int) -> None:
        batch = self.ledger.get_batch(number)
        if not batch:
            return
        for cid in report.integrated:
            self.ledger.set_batch_item(batch["id"], cid, "integrated")
        for cid in report.needs_review:
            self.ledger.set_batch_item(batch["id"], cid, "needs_review")
        for cid in report.blocked:
            self.ledger.set_batch_item(batch["id"], cid, "blocked")

    def _persist(self, report: BatchReport) -> None:
        self.ledger.create_batch(report.number, report.branch,
                                 worktree=report.worktree, base_ref=report.base_ref,
                                 features=report.integrated, files=report.files,
                                 lines=report.lines_changed)
        self.ledger.update_batch(report.number, state=report.state,
                                 lines_changed=report.lines_changed,
                                 report_json=json.dumps(report.as_dict(), default=str))


def user_conflict_paths(integrator: Integrator, paths: Iterable[str]) -> List[str]:
    out = []
    for path in paths:
        try:
            if integrator._ownership(path) in (cmp.CUSTOM, cmp.MODIFIED_UPSTREAM):
                out.append(path)
        except Exception:  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
            continue
    return out
