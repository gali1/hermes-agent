"""Independent verification (spec 17.9).

The verifier sees **only** the batch diff, the candidate records and the test
commands. It never sees the reasoning of the reconstruction/integration roles, so it
cannot be talked into agreeing with them.

If the tests cannot run the result is **Unverified**, never success.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from . import compare as cmp
from .ledger import (Ledger, STATE_NEEDS_REVIEW, STATE_UNVERIFIED, STATE_VERIFIED)
from .sources import Result, _default_runner, _git_env

REQUIRED_TRAILERS = ("Upstream-Commit", "RUSIE-Candidate", "RUSIE-Batch")


@dataclass
class CheckResult:
    name: str
    status: str          # pass | fail | not-run
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "pass"

    def as_dict(self) -> Dict[str, str]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


@dataclass
class VerificationResult:
    batch: int
    state: str
    checks: List[CheckResult] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    diffstat: str = ""
    output_tail: str = ""

    @property
    def verified(self) -> bool:
        return self.state == "Verified"

    @property
    def unverified(self) -> bool:
        return self.state == "Unverified"

    def as_dict(self) -> Dict[str, Any]:
        return {"batch": self.batch, "state": self.state,
                "checks": [c.as_dict() for c in self.checks],
                "reasons": list(self.reasons), "diffstat": self.diffstat,
                "output_tail": self.output_tail[-2000:]}


@dataclass
class WorkItem:
    """Everything the verifier is allowed to know."""

    batch: int
    diff: str
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    test_commands: List[List[str]] = field(default_factory=list)
    worktree: Optional[Path] = None
    base_ref: str = "HEAD"
    files: List[str] = field(default_factory=list)


def diff_stat(diff: str) -> str:
    files = 0
    added = 0
    removed = 0
    for line in (diff or "").splitlines():
        if line.startswith("diff --git "):
            files += 1
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return f"{files} files changed, {added} insertions(+), {removed} deletions(-)"


class Verifier:
    def __init__(self, ledger: Ledger, *, command_runner: Optional[Callable[..., Result]] = None,
                 python: Optional[str] = None, home_root: Optional[Path] = None,
                 config_command: Optional[Sequence[str]] = None) -> None:
        self.ledger = ledger
        self.command_runner = command_runner or _default_runner
        self.python = python or sys.executable
        self.home_root = Path(home_root) if home_root else None
        self.config_command = list(config_command) if config_command else None

    # -- checks ------------------------------------------------------------
    def _env(self, worktree: Path) -> Dict[str, str]:
        env = _git_env()
        home = (self.home_root or (Path(worktree) / ".rusie-home"))
        home.mkdir(parents=True, exist_ok=True)
        env["HERMES_HOME"] = str(home)
        env["PYTHONPATH"] = str(worktree)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def _run(self, command: Sequence[str], worktree: Path,
             timeout: float = 1800.0) -> Result:
        return self.command_runner(list(command), worktree, None, self._env(worktree),
                                   timeout)

    def verify(self, item: WorkItem) -> VerificationResult:
        result = VerificationResult(batch=item.batch, state="Unverified",
                                    diffstat=diff_stat(item.diff))
        worktree = Path(item.worktree) if item.worktree else None
        suite = (worktree / "tests") if worktree else None

        # 1. tests can run at all
        if worktree is None or not worktree.exists() or suite is None or not suite.exists():
            result.checks.append(CheckResult(
                "tests", "not-run",
                "no worktree with a test suite available; cannot verify behaviour"))
            result.reasons.append("tests could not run")
            result.state = "Unverified"
            self._record(item, result)
            return result

        commands = item.test_commands or [[self.python, "-m", "pytest", "-q"]]
        outputs: List[str] = []
        tests_ok = True
        for command in commands:
            try:
                outcome = self._run(command, worktree)
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                result.checks.append(CheckResult("tests", "not-run",
                                                 f"{command} could not run: {exc}"))
                result.reasons.append("tests could not run")
                result.state = "Unverified"
                self._record(item, result)
                return result
            outputs.append(f"$ {' '.join(map(str, command))}\n{outcome.stdout}"
                           f"{outcome.stderr}")
            if outcome.returncode != 0:
                tests_ok = False
        result.output_tail = "\n".join(outputs)
        result.checks.append(CheckResult("tests", "pass" if tests_ok else "fail",
                                         f"{len(commands)} command(s)"))

        # 2. new behaviour has tests
        test_files = [f for f in item.files if f.startswith("tests/")]
        has_tests = bool(test_files) or any("tests/" in str(c.get("files", []))
                                            for c in item.candidates)
        result.checks.append(CheckResult("tests_added", "pass" if has_tests else "fail",
                                         ", ".join(test_files[:3]) or "no test files in diff"))

        # 3. capability inventory: zero removals
        removals: List[str] = []
        if worktree is not None:
            removals = self._removals(worktree, item.base_ref)
        result.checks.append(CheckResult(
            "capability_inventory", "pass" if not removals else "fail",
            "zero removals" if not removals else f"removed: {', '.join(removals[:5])}"))

        # 4. provenance complete
        missing: List[str] = []
        for cand in item.candidates:
            cid = cand.get("id") or cand.get("candidate_id")
            rows = self.ledger.provenance_for(cid) if cid else []
            trailers = {k: v for row in rows for k, v in (row.get("trailers") or {}).items()}
            absent = [t for t in REQUIRED_TRAILERS if not trailers.get(t)]
            if not rows or absent:
                missing.append(f"{cid}: {', '.join(absent) or 'no provenance row'}")
        result.checks.append(CheckResult(
            "provenance", "pass" if not missing else "fail",
            "complete" if not missing else "; ".join(missing[:3])))

        # 5. config validates (best effort; never the reason for Unverified)
        if self.config_command and worktree is not None:
            try:
                outcome = self._run(self.config_command, worktree, timeout=300.0)
                result.checks.append(CheckResult(
                    "config", "pass" if outcome.returncode == 0 else "fail",
                    (outcome.stderr or outcome.stdout)[-300:]))
            except Exception as exc:  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
                result.checks.append(CheckResult("config", "not-run", str(exc)))
        else:
            result.checks.append(CheckResult("config", "not-run",
                                             "no config-check command configured"))

        failed = [c.name for c in result.checks if c.status == "fail"]
        if tests_ok and not failed:
            result.state = "Verified"
        elif not tests_ok:
            result.state = "Failed"
            result.reasons.append("tests failed")
        else:
            result.state = "Failed"
            result.reasons.extend(failed)
        self._record(item, result)
        return result

    def _removals(self, worktree: Path, base_ref: str) -> List[str]:
        from .integrate import capability_snapshot
        from .sources import Git

        base = Git(worktree)
        before = set(capability_snapshot(worktree, ref=base_ref, git=base))
        after = set(capability_snapshot(worktree, ref="HEAD", git=base))
        return sorted(before - after)

    def _record(self, item: WorkItem, result: VerificationResult) -> None:
        for cand in item.candidates:
            cid = cand.get("id") or cand.get("candidate_id")
            if not cid:
                continue
            self.ledger.record_decision(cid, "verification",
                                        "pass" if result.verified else "fail",
                                        batch_id=item.batch,
                                        reason="; ".join(result.reasons) or result.state,
                                        payload={"checks": [c.as_dict() for c in result.checks]})
            if result.verified:
                self.ledger.set_state(cid, STATE_VERIFIED,
                                      reason=f"verified in batch-{item.batch:03d}",
                                      actor="verifier")
            elif result.unverified:
                self.ledger.set_state(cid, STATE_UNVERIFIED,
                                      reason="tests could not run", actor="verifier")
            else:
                self.ledger.set_state(cid, STATE_NEEDS_REVIEW,
                                      reason="verification failed: "
                                             + ", ".join(result.reasons),
                                      actor="verifier")


def verify_batch(ledger: Ledger, batch_number: int, *, worktree: Path,
                 base_ref: str = "HEAD", test_commands: Optional[Sequence[Sequence[str]]] = None,
                 command_runner: Optional[Callable[..., Result]] = None) -> VerificationResult:
    """Convenience wrapper: build the WorkItem from the ledger and verify it."""
    from .sources import Git

    batch = ledger.get_batch(batch_number)
    if not batch:
        raise KeyError(f"batch {batch_number}")
    git = Git(worktree)
    diff = git.run("diff", f"{base_ref}...HEAD", check=False).stdout
    files = [f for f in diff.splitlines() if f.startswith("+++ b/")]
    files = [f[6:] for f in files]
    candidates = [{"id": cid} for cid in (batch.get("features") or [])]
    item = WorkItem(batch=batch_number, diff=diff, candidates=candidates,
                    test_commands=[list(c) for c in (test_commands or [])],
                    worktree=Path(worktree), base_ref=base_ref, files=files)
    return Verifier(ledger, command_runner=command_runner).verify(item)
