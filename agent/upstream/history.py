"""Ref history: force-push, rewrite and deleted-ref detection (spec 17.2).

We keep the last seen SHA of every remote ref. A ref whose new SHA does not have the
old SHA as an ancestor was **rewritten** (force-push); a ref that disappears was
deleted. Both are recorded, never acted on: a rewrite means our stored commits may
no longer exist, so affected candidates are re-opened instead of being trusted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from .ledger import Ledger
from .sources import Git

REF_KIND_REWRITE = "rewrite"
REF_KIND_DELETED = "deleted"
REF_KIND_CREATED = "created"
REF_KIND_UPDATED = "updated"


@dataclass
class RefChange:
    ref: str
    kind: str
    old_sha: str = ""
    new_sha: str = ""
    detail: str = ""

    @property
    def branch(self) -> str:
        return self.ref.split("/")[-1]

    def as_dict(self) -> Dict[str, str]:
        return {"ref": self.ref, "kind": self.kind, "old_sha": self.old_sha,
                "new_sha": self.new_sha, "detail": self.detail}


@dataclass
class HistoryReport:
    repo: str = ""
    remote: str = ""
    changes: List[RefChange] = field(default_factory=list)

    @property
    def rewrites(self) -> List[RefChange]:
        return [c for c in self.changes if c.kind == REF_KIND_REWRITE]

    @property
    def deletions(self) -> List[RefChange]:
        return [c for c in self.changes if c.kind == REF_KIND_DELETED]

    def as_dict(self) -> Dict[str, Any]:
        return {"repo": self.repo, "remote": self.remote,
                "changes": [c.as_dict() for c in self.changes],
                "rewrites": [c.as_dict() for c in self.rewrites],
                "deletions": [c.as_dict() for c in self.deletions]}


def snapshot_refs(git: Git, remote: str) -> Dict[str, str]:
    """Map ``refs/remotes/<remote>/<branch>`` → commit SHA, without network."""
    out = git.run("for-each-ref", "--format=%(refname)%00%(objectname)",
                  f"refs/remotes/{remote}").stdout
    refs: Dict[str, str] = {}
    for line in out.splitlines():
        if "\x00" not in line:
            continue
        ref, sha = line.split("\x00", 1)
        ref, sha = ref.strip(), sha.strip()
        if ref.endswith("/HEAD"):
            continue
        refs[ref] = sha
    return refs


def is_ancestor(git: Git, old: str, new: str) -> bool:
    """``git merge-base --is-ancestor old new`` — the rewrite test."""
    if not old or not new:
        return False
    return git.run("merge-base", "--is-ancestor", old, new, check=False).returncode == 0


def diff_refs(git: Git, old: Mapping[str, str], new: Mapping[str, str]) -> List[RefChange]:
    changes: List[RefChange] = []
    for ref, old_sha in sorted(old.items()):
        new_sha = new.get(ref)
        if new_sha is None:
            changes.append(RefChange(ref=ref, kind=REF_KIND_DELETED, old_sha=old_sha,
                                     detail="ref no longer exists after fetch --prune"))
        elif new_sha != old_sha:
            if is_ancestor(git, old_sha, new_sha):
                changes.append(RefChange(ref=ref, kind=REF_KIND_UPDATED, old_sha=old_sha,
                                         new_sha=new_sha))
            else:
                changes.append(RefChange(
                    ref=ref, kind=REF_KIND_REWRITE, old_sha=old_sha, new_sha=new_sha,
                    detail="old SHA is not an ancestor of the new SHA (force-push)"))
    for ref, new_sha in sorted(new.items()):
        if ref not in old:
            changes.append(RefChange(ref=ref, kind=REF_KIND_CREATED, new_sha=new_sha))
    return changes


def _snapshot_key(repo: str, remote: str) -> str:
    return f"refs:{repo}@{remote}"


def load_snapshot(ledger: Ledger, repo: str, remote: str) -> Dict[str, str]:
    raw = ledger.get_meta(_snapshot_key(repo, remote))
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
            return {}
    return {str(k): str(v) for k, v in dict(raw).items()}


def store_snapshot(ledger: Ledger, repo: str, remote: str, refs: Mapping[str, str]) -> None:
    ledger.set_meta(_snapshot_key(repo, remote), dict(refs))


def detect_history(ledger: Ledger, git: Git, *, repo: str, remote: str,
                   previous: Optional[Mapping[str, str]] = None) -> HistoryReport:
    """Compare stored ref SHAs to the current ones and record every event."""
    baseline = dict(previous) if previous is not None else load_snapshot(ledger, repo, remote)
    current = snapshot_refs(git, remote)
    report = HistoryReport(repo=repo, remote=remote)
    for change in diff_refs(git, baseline, current):
        report.changes.append(change)
        ledger.record_ref_event(change.kind, ref=change.ref, old_sha=change.old_sha,
                                new_sha=change.new_sha, repo=repo, remote=remote,
                                detail=change.detail)
        if change.kind == REF_KIND_REWRITE:
            _mark_affected_candidates(ledger, git, change, repo)
    store_snapshot(ledger, repo, remote, current)
    return report


def _mark_affected_candidates(ledger: Ledger, git: Git, change: RefChange,
                              repo: str) -> None:
    """Re-open candidates whose origin commit the rewrite removed from the branch."""
    for cand in ledger.list_candidates():
        if cand.repo and cand.repo != repo:
            continue
        origin = (cand.origin_ref or "").strip()
        if len(origin) < 7 or any(ch not in "0123456789abcdef" for ch in origin.lower()):
            continue
        was_on_ref = is_ancestor(git, origin, change.old_sha)
        still_on_ref = is_ancestor(git, origin, change.new_sha)
        if was_on_ref and not still_on_ref:
            ledger.set_state(
                cand.id, "Needs review",
                reason=f"origin commit {origin[:12]} was force-pushed out of "
                       f"{change.branch}",
                actor="history")
            ledger.set_meta(f"rewrite:{repo}:{change.branch}:{cand.id}", True)
