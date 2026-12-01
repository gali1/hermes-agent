"""Build the minimal patch series for a feature, preserving upstream authorship.

Ordering is dependency order (chronological, reverts excluded). A commit that
carries unrelated changes has its out-of-scope files dropped from the series; the
feature's own paths and symbols define the scope. The patch text is a real
``git format-patch`` payload, so ``git am -3`` keeps the original ``From:`` line,
author date and message. Provenance trailers (spec 17.12) are inserted into the
message body, never into the authorship.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from .sources import Git


@dataclass
class SeriesItem:
    sha: str
    subject: str
    author: str = ""
    date: str = ""
    patch: str = ""
    files: List[str] = field(default_factory=list)
    excluded_files: List[str] = field(default_factory=list)
    trailers: Dict[str, str] = field(default_factory=dict)
    role: str = "member"

    @property
    def is_empty(self) -> bool:
        return not self.patch.strip()

    def as_dict(self) -> Dict[str, Any]:
        return {"sha": self.sha, "subject": self.subject, "author": self.author,
                "date": self.date, "files": list(self.files),
                "excluded_files": list(self.excluded_files),
                "trailers": dict(self.trailers), "role": self.role,
                "empty": self.is_empty}


def trailers_for(candidate_id: str, batch_number: int, *, upstream_sha: str,
                 pr: Optional[str] = None, issue: Optional[str] = None) -> Dict[str, str]:
    out = {
        "Upstream-Commit": upstream_sha,
        "RUSIE-Candidate": candidate_id,
        "RUSIE-Batch": f"{batch_number:03d}",
    }
    if pr:
        out["Upstream-PR"] = pr
    if issue:
        out["Upstream-Issue"] = issue
    return out


def render_trailers(trailers: Mapping[str, str]) -> str:
    return "\n".join(f"{k}: {v}" for k, v in trailers.items() if v)


def insert_trailers(patch: str, trailers: Mapping[str, str]) -> str:
    """Insert trailers into the commit message, above the ``---`` separator."""
    if not trailers:
        return patch
    block = render_trailers(trailers)
    marker = "\n---\n"
    idx = patch.find(marker)
    if idx == -1:
        return patch.rstrip("\n") + "\n\n" + block + "\n"
    head = patch[:idx].rstrip("\n")
    return f"{head}\n\n{block}\n{marker}{patch[idx + len(marker):]}"


def format_patch(git: Git, sha: str, *, binary: bool = True) -> str:
    args = ["format-patch", "-1", "--stdout", "--no-signature", "--full-index",
            "--no-color", sha]
    if binary:
        args.insert(1, "--binary")
    out = git.run(*args, check=False)
    return out.stdout if out.returncode == 0 else ""


def _scope(path: str, scope_paths: Sequence[str], scope_prefixes: Sequence[str]) -> bool:
    path = path.replace("\\", "/")
    if not scope_paths and not scope_prefixes:
        return True
    if path in scope_paths:
        return True
    return any(path.startswith(prefix) for prefix in scope_prefixes)


@dataclass
class PatchSeries:
    feature_id: str
    items: List[SeriesItem] = field(default_factory=list)
    dropped: List[str] = field(default_factory=list)

    @property
    def shas(self) -> List[str]:
        return [i.sha for i in self.items]

    @property
    def files(self) -> List[str]:
        out: List[str] = []
        for item in self.items:
            for f in item.files:
                if f not in out:
                    out.append(f)
        return out

    @property
    def empty(self) -> bool:
        return not any(not i.is_empty for i in self.items)

    def as_dict(self) -> Dict[str, Any]:
        return {"feature_id": self.feature_id,
                "items": [i.as_dict() for i in self.items],
                "dropped": list(self.dropped), "files": self.files}


def build_series(git: Git, group, *, candidate_id: str = "", batch_number: int = 0,
                 scope_paths: Optional[Sequence[str]] = None,
                 scope_prefixes: Sequence[str] = ("tests/",),
                 pr: Optional[str] = None, issue: Optional[str] = None,
                 binary: bool = True) -> PatchSeries:
    """Turn a feature group into an ordered, authorship-preserving patch series."""
    members = getattr(group, "effective_members", None)
    if members is None:  # dict form
        members = [m for m in group.get("members", []) if m.get("role") != "revert"]
    series = PatchSeries(feature_id=getattr(group, "id", "") or str(candidate_id))
    scoped = list(scope_paths if scope_paths is not None
                  else (getattr(group, "files", ()) or ()))

    for member in members:
        sha = member.sha if hasattr(member, "sha") else member["sha"]
        subject = member.subject if hasattr(member, "subject") else member.get("subject", "")
        role = member.role if hasattr(member, "role") else member.get("role", "member")
        author = member.author if hasattr(member, "author") else member.get("author", "")
        date = member.date if hasattr(member, "date") else member.get("date", "")
        paths = list(member.files if hasattr(member, "files") else member.get("files", []))

        excluded = [p for p in paths if not _scope(p, scoped, scope_prefixes)]
        patch = format_patch(git, sha, binary=binary)
        if excluded and patch:
            patch = _filter_patch(patch, keep=[p for p in paths if p not in excluded])
        item = SeriesItem(
            sha=sha, subject=subject, author=author, date=date, patch=patch,
            files=[p for p in paths if p not in excluded], excluded_files=excluded,
            role=role,
            trailers=(trailers_for(candidate_id or series.feature_id, batch_number,
                                   upstream_sha=sha, pr=pr, issue=issue)
                      if batch_number else {}),
        )
        if excluded:
            series.dropped.extend(p for p in excluded if p not in series.dropped)
        series.items.append(item)
    return series


def _filter_patch(patch: str, *, keep: Sequence[str]) -> str:
    """Drop file diffs that are outside the feature scope."""
    keep_set = {p.replace("\\", "/") for p in keep}
    lines = patch.splitlines(keepends=True)
    # Header ends at the first '---\n' (diffstat then diffs).
    out: List[str] = []
    i = 0
    while i < len(lines) and not lines[i].startswith("---"):
        out.append(lines[i])
        i += 1
    # Skip the diffstat section (up to the first 'diff --git').
    while i < len(lines) and not lines[i].startswith("diff --git "):
        i += 1
    blocks: List[List[str]] = []
    current: List[str] = []
    for line in lines[i:]:
        if line.startswith("diff --git "):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        blocks.append(current)

    kept_blocks = []
    for block in blocks:
        header = block[0]
        try:
            path = header.split(" b/", 1)[1].strip()
        except IndexError:
            kept_blocks.append(block)
            continue
        if path in keep_set:
            kept_blocks.append(block)
    body = "".join("".join(b) for b in kept_blocks)
    if not body.strip():
        return ""
    return "".join(out) + body


def materialize(series: PatchSeries, directory: Path) -> List[Path]:
    """Write ``NNNN-<sha>.patch`` files; returns the paths in apply order."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for index, item in enumerate(series.items, 1):
        if item.is_empty:
            continue
        text = insert_trailers(item.patch, item.trailers)
        path = directory / f"{index:04d}-{item.sha[:12]}.patch"
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def apply_series(git: Git, series: PatchSeries, *, worktree: Path,
                 fallback_to_am: bool = True) -> Dict[str, Any]:
    """Apply in order: ``cherry-pick -x`` first, ``git am -3`` as the fallback.

    Returns per-commit outcomes; the caller decides whether a failure is a conflict
    with user code (Needs review) or a hard error.
    """
    results: List[Dict[str, Any]] = []
    for item in series.items:
        if item.is_empty:
            results.append({"sha": item.sha, "applied": False, "method": "empty",
                            "detail": "no in-scope hunks"})
            continue
        pick = git.run("cherry-pick", "-x", item.sha, check=False, allow_write=True)
        if pick.returncode == 0:
            _add_trailers_amend(git, item.trailers)
            results.append({"sha": item.sha, "applied": True, "method": "cherry-pick -x"})
            continue
        git.run("cherry-pick", "--abort", check=False, allow_write=True)
        if not fallback_to_am:
            results.append({"sha": item.sha, "applied": False, "method": "cherry-pick -x",
                            "detail": (pick.stderr or pick.stdout)[-400:]})
            continue
        patch_file = Path(worktree) / f".rusie-{item.sha[:12]}.patch"
        patch_file.write_text(insert_trailers(item.patch, item.trailers), encoding="utf-8")
        am = git.run("am", "-3", str(patch_file), check=False, allow_write=True)
        if am.returncode == 0:
            results.append({"sha": item.sha, "applied": True, "method": "git am -3"})
        else:
            git.run("am", "--abort", check=False, allow_write=True)
            results.append({"sha": item.sha, "applied": False, "method": "git am -3",
                            "detail": (am.stderr or am.stdout)[-400:]})
        try:
            patch_file.unlink()
        except OSError:
            pass
    return {"feature_id": series.feature_id, "results": results,
            "applied": all(r["applied"] for r in results) if results else False}


def _add_trailers_amend(git: Git, trailers: Mapping[str, str]) -> None:
    """Append RUSIE trailers to the cherry-picked commit without touching authorship."""
    if not trailers:
        return
    message = git.run("log", "-1", "--format=%B", check=False).stdout.rstrip("\n")
    block = render_trailers(trailers)
    if block and block not in message:
        git.run("commit", "--amend", "-m", f"{message}\n\n{block}", "--no-verify",
                check=False, allow_write=True)
