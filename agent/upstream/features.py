"""Feature-first grouping (spec 17.4).

The integration unit is a **feature history**, not a commit. Commits are joined, in
order of strength, by:

1. the same merged PR;
2. the same linked issue (closing keywords);
3. follow-ups (``follow-up to #N``, ``fixup!``/``squash!``, ``Revert "…"``,
   ``This reverts commit <sha>``);
4. path + symbol overlap with an already-strong group inside 30 days — marked
   *unconfirmed* until Role 3 accepts it.

A revert does not start a new feature and does not delete history: the reverted
commit stays a member with role ``revert`` and is excluded from the effective
patch series.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import evidence as ev
from .ledger import Ledger, STATE_DISCOVERED, feature_id_for

followup_target = ev.followup_target
linked_issues = ev.linked_issues
pr_number_from_subject = ev.pr_number_from_subject
revert_target = ev.revert_target
is_fixup = ev.is_fixup

WINDOW_DAYS = 30


def _parse_dt(value: Any) -> Optional[datetime]:
    if not value:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@dataclass
class Member:
    sha: str
    subject: str = ""
    role: str = "member"          # origin | member | follow_up | revert | fixup
    reason: str = ""
    author: str = ""
    date: str = ""
    files: Tuple[str, ...] = ()
    symbols: Tuple[str, ...] = ()
    pr: Optional[int] = None
    issues: Tuple[int, ...] = ()
    deleted_files: Tuple[str, ...] = ()
    lines: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {"sha": self.sha, "subject": self.subject, "role": self.role,
                "reason": self.reason, "author": self.author, "date": self.date,
                "files": list(self.files), "symbols": list(self.symbols),
                "pr": self.pr, "issues": list(self.issues),
                "deleted_files": list(self.deleted_files)}


@dataclass
class FeatureGroup:
    repo: str
    members: List[Member] = field(default_factory=list)
    reverts: List[str] = field(default_factory=list)
    reverted_shas: List[str] = field(default_factory=list)
    follow_ups: List[str] = field(default_factory=list)
    issues: List[int] = field(default_factory=list)
    prs: List[int] = field(default_factory=list)
    confirmed: bool = True
    join_reasons: List[str] = field(default_factory=list)

    # -- identity ---------------------------------------------------------
    @property
    def ordered(self) -> List[Member]:
        return sorted(self.members, key=lambda m: (m.date or "", m.sha))

    @property
    def origin(self) -> Optional[Member]:
        non_reverts = [m for m in self.ordered if m.role != "revert"]
        return (non_reverts or self.ordered or [None])[0]

    @property
    def origin_ref(self) -> str:
        o = self.origin
        return o.sha if o else (self.members[0].sha if self.members else "")

    @property
    def id(self) -> str:
        return feature_id_for("feature", self.origin_ref, self.repo or "local")

    @property
    def title(self) -> str:
        o = self.origin
        return (o.subject if o else (self.members[0].subject if self.members else ""))[:200]

    @property
    def strong(self) -> bool:
        return bool(self.prs or self.issues)

    @property
    def files(self) -> Tuple[str, ...]:
        out: List[str] = []
        for m in self.ordered:
            for f in m.files:
                if f not in out:
                    out.append(f)
        return tuple(out)

    @property
    def symbols(self) -> Tuple[str, ...]:
        out: List[str] = []
        for m in self.ordered:
            for s in m.symbols:
                if s not in out:
                    out.append(s)
        return tuple(out)

    @property
    def effective_members(self) -> List[Member]:
        """Members that still belong in the patch series (reverts excluded)."""
        return [m for m in self.ordered
                if m.role != "revert" and m.sha not in self.reverted_shas]

    @property
    def fully_reverted(self) -> bool:
        return bool(self.members) and not self.effective_members

    @property
    def lines_changed(self) -> int:
        total = 0
        for m in self.effective_members:
            total += int(getattr(m, "lines", 0) or 0)
        return total

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id, "repo": self.repo, "title": self.title,
            "origin_ref": self.origin_ref, "prs": list(self.prs),
            "issues": list(self.issues), "confirmed": self.confirmed,
            "join_reasons": list(self.join_reasons),
            "members": [m.as_dict() for m in self.ordered],
            "effective": [m.sha for m in self.effective_members],
            "reverts": list(self.reverts), "reverted_shas": list(self.reverted_shas),
            "follow_ups": list(self.follow_ups),
            "fully_reverted": self.fully_reverted,
            "files": list(self.files), "lines_changed": self.lines_changed,
        }


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.reasons: Dict[Tuple[int, int], str] = {}

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int, reason: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            # Already together: keep the explanation for the group report.
            self.reasons.setdefault((min(ra, rb), max(ra, rb)), reason)
            return False
        self.parent[max(ra, rb)] = min(ra, rb)
        self.reasons[(min(ra, rb), max(ra, rb))] = reason
        return True


def _commit_fields(commit: Mapping[str, Any]) -> Dict[str, Any]:
    subject = str(commit.get("subject") or "").strip()
    body = str(commit.get("body") or "")
    text = f"{subject}\n{body}"
    files = tuple(str(f) for f in (commit.get("files") or ()))
    symbols = tuple(str(s) for s in (commit.get("symbols") or ()))
    return {
        "sha": str(commit.get("sha") or commit.get("id") or "")[:40],
        "subject": subject,
        "body": body,
        "author": str(commit.get("author") or ""),
        "date": str(commit.get("date") or ""),
        "files": files,
        "symbols": symbols,
        "pr": commit.get("pr") or pr_number_from_subject(subject),
        "issues": tuple(linked_issues(text)),
        "revert": revert_target(subject, body),
        "followup": followup_target(text),
        "fixup": is_fixup(subject),
        "deleted_files": tuple(str(f) for f in (commit.get("deleted_files") or ())),
        "lines": int(commit.get("lines") or 0),
    }


def group_commits(commits: Sequence[Mapping[str, Any]], *, repo: str = "") -> List[FeatureGroup]:
    """Deterministically group commits into feature histories."""
    fields = [_commit_fields(c) for c in commits if (c.get("sha") or c.get("id"))]
    fields.sort(key=lambda f: (f["date"] or "", f["sha"]))
    if not fields:
        return []

    uf = _UnionFind(len(fields))
    by_sha = {f["sha"]: i for i, f in enumerate(fields)}
    by_short = {f["sha"][:12]: i for i, f in enumerate(fields)}

    # 1. same merged PR
    by_pr: Dict[int, List[int]] = {}
    for i, f in enumerate(fields):
        if f["pr"]:
            by_pr.setdefault(int(f["pr"]), []).append(i)
    for pr, idxs in by_pr.items():
        for other in idxs[1:]:
            uf.union(idxs[0], other, f"same-pr#{pr}")

    # 2. same linked issue
    by_issue: Dict[int, List[int]] = {}
    for i, f in enumerate(fields):
        for n in f["issues"]:
            by_issue.setdefault(n, []).append(i)
    for issue, idxs in by_issue.items():
        for other in idxs[1:]:
            uf.union(idxs[0], other, f"same-issue#{issue}")

    # 3. follow-ups / reverts / fixups -- strongest link first
    for i, f in enumerate(fields):
        revert = f["revert"]
        if revert:
            target_sha = (revert.get("sha") or "")[:12]
            if target_sha and target_sha in by_short:
                uf.union(by_short[target_sha], i, f"revert-of:{target_sha}")
            elif revert.get("pr") and int(revert["pr"]) in by_pr:
                uf.union(by_pr[int(revert["pr"])][0], i, f"revert-of-pr#{revert['pr']}")
            elif revert.get("title"):
                for j, other in enumerate(fields):
                    if j != i and other["subject"] and revert["title"].startswith(
                            other["subject"][:40]):
                        uf.union(j, i, "revert-of-subject")
                        break
        if f["fixup"]:
            base_subject = f["subject"].split("!", 1)[1].strip()
            for j, other in enumerate(fields):
                if j != i and other["subject"] == base_subject:
                    uf.union(j, i, "fixup")
                    break
        if f["followup"] is not None:
            n = int(f["followup"])
            if n in by_pr:
                uf.union(by_pr[n][0], i, f"follow-up-to-pr#{n}")
            elif n in by_issue:
                uf.union(by_issue[n][0], i, f"follow-up-to-issue#{n}")

    # 4. path + symbol overlap with a strong group within 30 days (unconfirmed)
    weak_merges: List[int] = []
    for i, f in enumerate(fields):
        dt_i = _parse_dt(f["date"])
        for j, other in enumerate(fields):
            if j >= i or uf.find(i) == uf.find(j):
                continue
            if not (by_pr.get(f["pr"]) or f["issues"] or other["pr"] or other["issues"]):
                continue
            dt_j = _parse_dt(other["date"])
            if dt_i and dt_j and abs((dt_i - dt_j).days) > WINDOW_DAYS:
                continue
            shared_files = set(f["files"]) & set(other["files"])
            shared_symbols = set(f["symbols"]) & set(other["symbols"])
            smaller = max(1, min(len(f["files"]), len(other["files"])))
            if shared_symbols or len(shared_files) >= max(1, smaller // 2) and shared_files:
                if uf.union(i, j, "path-overlap"):
                    weak_merges.append(i)

    groups: Dict[int, List[int]] = {}
    for i in range(len(fields)):
        groups.setdefault(uf.find(i), []).append(i)

    result: List[FeatureGroup] = []
    for root, idxs in sorted(groups.items(), key=lambda kv: fields[kv[1][0]]["date"] or ""):
        fg = FeatureGroup(repo=repo)
        for i in idxs:
            f = fields[i]
            role = "member"
            reason = ""
            if f["revert"]:
                role = "revert"
                reason = "revert"
            elif f["fixup"]:
                role = "fixup"
                reason = "fixup"
            elif f["followup"] is not None:
                role = "follow_up"
                reason = f"follow-up to #{f['followup']}"
            fg.members.append(Member(
                sha=f["sha"], subject=f["subject"], role=role, reason=reason,
                author=f["author"], date=f["date"], files=f["files"],
                symbols=f["symbols"], pr=int(f["pr"]) if f["pr"] else None,
                issues=f["issues"], deleted_files=f["deleted_files"],
                lines=int(f.get("lines") or 0)))
            if f["pr"] and int(f["pr"]) not in fg.prs:
                fg.prs.append(int(f["pr"]))
            for n in f["issues"]:
                if n not in fg.issues:
                    fg.issues.append(n)
            if f["revert"]:
                fg.reverts.append(f["sha"])
                target = (f["revert"].get("sha") or "")[:12]
                if not target and f["revert"].get("pr"):
                    target = next((m.sha for m in fg.members
                                   if m.pr == int(f["revert"]["pr"])), "")
                if target:
                    fg.reverted_shas.append(target)
            if f["followup"] is not None:
                fg.follow_ups.append(f["sha"])

        # Resolve revert targets to full SHAs once every member is known.
        resolved: List[str] = []
        for sha in fg.reverted_shas:
            full = next((m.sha for m in fg.members if m.sha.startswith(sha)), sha)
            resolved.append(full)
        fg.reverted_shas = resolved
        fg.join_reasons = sorted({r for (a, b), r in uf.reasons.items()
                                  if a == root or b == root})
        fg.confirmed = not any(r.startswith("path-overlap") for r in fg.join_reasons)
        result.append(fg)

    # Feature-level coverage: a PR that only appears in a revert still identifies it.
    return sorted(result, key=lambda g: (g.ordered[0].date if g.ordered else "", g.id))


def persist_groups(ledger: Ledger, groups: Iterable[FeatureGroup], *,
                   state: str = STATE_DISCOVERED) -> List[str]:
    """Write feature groups and their candidate rows. Idempotent by id."""
    ids: List[str] = []
    for fg in groups:
        fid = ledger.upsert_feature({
            "id": fg.id, "repo": fg.repo, "origin_type": "feature",
            "origin_ref": fg.origin_ref, "title": fg.title,
            "merged_pr": f"#{fg.prs[0]}" if fg.prs else None,
            "issue": f"#{fg.issues[0]}" if fg.issues else None,
            "state": "reverted" if fg.fully_reverted else "open",
            **{k: v for k, v in fg.as_dict().items()
               if k in ("members", "files", "lines_changed", "confirmed")},
        })
        for member in fg.ordered:
            ledger.add_feature_member(fid, member.sha, role=member.role,
                                      reason=member.reason, author=member.author,
                                      committed_at=member.date, files=member.files)
        ledger.upsert_candidate({
            "id": f"cand:{fid}", "repo": fg.repo or "local", "origin_type": "feature",
            "origin_ref": fg.origin_ref, "title": fg.title,
            "summary": f"feature with {len(fg.effective_members)} commit(s)",
            "feature_id": fid, "files": list(fg.files),
            "lines_changed": fg.lines_changed,
            "closed": fg.fully_reverted,
        }, state=state)
        ids.append(fid)
    return ids
