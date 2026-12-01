"""Incremental, read-only upstream scanning (spec 17.1, 17.2, 17.10).

* ``git fetch --prune`` once, then compare refs (no per-commit network calls);
* ``gh api`` page by page with ``per_page=100``, ``Link`` pagination, ``ETag`` /
  ``If-None-Match`` and persisted cursors, so an unchanged upstream is a 304 and
  costs nothing;
* rate limits (``X-RateLimit-Remaining``, ``Retry-After``, secondary limits) back
  off with bounded exponential sleep instead of hammering;
* **every** operation is audited. RUSIE has no write path: ``git push``,
  ``gh pr create`` and ``hermes update`` raise :class:`WriteOperationRefused`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import evidence as ev
from . import features as feat
from . import history as hist
from . import sources
from .ledger import Ledger
from .sources import (CommandError, Git, Result, Source, WriteOperationRefused,
                      audit_gh_argv, audit_git_argv, _default_runner, _git_env)

DEFAULT_PER_PAGE = 100
DEFAULT_MAX_PAGES = 50
MAX_BACKOFF_SECONDS = 60.0


class ApiError(RuntimeError):
    def __init__(self, path: str, status: int, body: str = "") -> None:
        self.path = path
        self.status = status
        self.body = (body or "")[:500]
        super().__init__(f"gh api {path} -> HTTP {status}")


class RateLimited(ApiError):
    pass


class NoGh(WriteOperationRefused):
    """Raised when a gh-backed call is attempted without a transport."""


@dataclass
class HttpResponse:
    status: int
    headers: Dict[str, str] = field(default_factory=dict)
    body: str = ""

    def header(self, name: str, default: str = "") -> str:
        return self.headers.get(name) or self.headers.get(name.lower()) or default

    def json(self) -> Any:
        if not self.body.strip():
            return None
        return json.loads(self.body)


Link = Optional[str]


def parse_link_header(value: Optional[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for part in (value or "").split(","):
        m = re.search(r'<([^>]+)>\s*;\s*rel="([^"]+)"', part.strip())
        if m:
            out[m.group(2)] = m.group(1)
    return out


def _split_url(url: str) -> Tuple[str, Dict[str, str]]:
    """Split an api URL into (path for gh, query params)."""
    url = url.strip()
    for prefix in ("https://api.github.com/", "http://api.github.com/"):
        if url.startswith(prefix):
            url = url[len(prefix):]
            break
    if url.startswith("/"):
        url = url[1:]
    path, _, query = url.partition("?")
    params: Dict[str, str] = {}
    for pair in query.split("&"):
        if not pair:
            continue
        k, _, v = pair.partition("=")
        params[k] = v
    return path, params


def build_url(path: str, params: Optional[Mapping[str, Any]] = None) -> str:
    path = path.lstrip("/")
    if not params:
        return path
    query = "&".join(f"{k}={v}" for k, v in params.items() if v is not None)
    return f"{path}?{query}" if query else path


def parse_gh_headers(output: str) -> HttpResponse:
    """Parse ``gh api -i`` output (status line + headers + blank line + body)."""
    text = (output or "").replace("\r\n", "\n")
    head, _, body = text.partition("\n\n")
    lines = head.splitlines()
    status = 0
    if lines:
        m = re.search(r"\b(\d{3})\b", lines[0])
        if m:
            status = int(m.group(1))
    headers: Dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, _, v = line.partition(":")
            headers[k.strip().lower()] = v.strip()
    return HttpResponse(status=status, headers=headers, body=body)


class GhCliTransport:
    """``gh api`` transport. Only GET/HEAD are possible; audited before running."""

    def __init__(self, runner: Any = None, *, cwd: Optional[Path] = None,
                 timeout: float = 60.0) -> None:
        self.runner = runner or _default_runner
        self.cwd = cwd
        self.timeout = timeout

    def get(self, path: str, params: Optional[Mapping[str, Any]] = None,
            headers: Optional[Mapping[str, str]] = None) -> HttpResponse:
        argv = ["gh", "api", "-i", build_url(path, params)]
        for key, value in (headers or {}).items():
            argv += ["-H", f"{key}: {value}"]
        audit_gh_argv(argv)
        env = _git_env()
        env.pop("GH_TOKEN", None)  # gh uses its own stored auth; never pass a token
        env.pop("GITHUB_TOKEN", None)
        result = self.runner(argv, self.cwd, None, env, self.timeout)
        if result.returncode != 0 and not result.stdout:
            raise ApiError(build_url(path, params), 0,
                           result.stderr or "gh api failed")
        return parse_gh_headers(result.stdout)


@dataclass
class PageResult:
    status: int
    items: List[Any] = field(default_factory=list)
    cached: bool = False
    pages: int = 0
    etag: Optional[str] = None
    headers: Dict[str, str] = field(default_factory=dict)

    @property
    def not_modified(self) -> bool:
        return self.status == 304


@dataclass
class ScanReport:
    repo: str = ""
    remote: str = ""
    branch: str = ""
    from_sha: str = ""
    to_sha: str = ""
    cursor: str = ""
    started_at: str = ""
    finished_at: str = ""
    commits: int = 0
    features: int = 0
    candidates: int = 0
    api_calls: int = 0
    api_304: int = 0
    backoffs: List[float] = field(default_factory=list)
    rewrites: int = 0
    deletions: int = 0
    history: Dict[str, Any] = field(default_factory=dict)
    api_skipped: str = ""

    def boundary(self) -> Dict[str, Any]:
        """The exact claim RUSIE is allowed to make (spec 17.12)."""
        return {
            "repository": self.repo, "branch": self.branch,
            "from_sha": self.from_sha, "to_sha": self.to_sha,
            "api_cursor": self.cursor, "time": self.finished_at or self.started_at,
        }

    def as_dict(self) -> Dict[str, Any]:
        data = dict(self.__dict__)
        data["boundary"] = self.boundary()
        return data


class Scanner:
    def __init__(self, ledger: Ledger, repo_root: Path, *, source: Source,
                 git: Optional[Git] = None, transport: Any = None,
                 per_page: int = DEFAULT_PER_PAGE, max_pages: int = DEFAULT_MAX_PAGES,
                 max_retries: int = 3, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.time) -> None:
        self.ledger = ledger
        self.repo_root = Path(repo_root)
        self.source = source
        self.git = git or Git(self.repo_root)
        self.transport = transport
        self.per_page = per_page
        self.max_pages = max_pages
        self.max_retries = max_retries
        self.sleep = sleep
        self.clock = clock
        self.backoffs: List[float] = []
        self.api_calls = 0

    # -- safety ------------------------------------------------------------
    def execute(self, argv: Sequence[str]) -> Result:
        """Run an argv only if it is read-only. Any write is refused, not attempted."""
        audit_git_argv(argv)
        audit_gh_argv(argv)
        if argv and os.path.basename(str(argv[0])) == "hermes" and "update" in argv:
            raise WriteOperationRefused("RUSIE never calls `hermes update`")
        self.api_calls += 1
        return _default_runner(argv, self.repo_root, None, _git_env(), 120.0)

    def assert_read_only(self, operation: str) -> None:
        sources.ensure_read_only_request(operation)

    # -- git ---------------------------------------------------------------
    def fetch(self, *, remote: Optional[str] = None) -> Result:
        remote = remote or self.source.remote
        return self.git.run("fetch", "--prune", remote)

    def tips(self) -> Dict[str, str]:
        return hist.snapshot_refs(self.git, self.source.remote)

    def branch_ref(self, branch: Optional[str] = None) -> str:
        return f"{self.source.remote}/{branch or self.source.default_branch}"

    # -- gh ----------------------------------------------------------------
    def _request(self, path: str, params: Optional[Mapping[str, Any]],
                 headers: Mapping[str, str]) -> HttpResponse:
        if self.transport is None:
            raise NoGh("no gh transport configured (gh CLI unavailable)")
        last: Optional[HttpResponse] = None
        for attempt in range(self.max_retries + 1):
            self.api_calls += 1
            resp = self.transport.get(path, params, headers)
            last = resp
            remaining = resp.header("x-ratelimit-remaining")
            rate_limited = resp.status in (403, 429) and (
                remaining == "0" or resp.header("retry-after")
                or resp.header("x-ratelimit-reset")
                or "rate limit" in (resp.body or "").lower())
            if not rate_limited:
                return resp
            delay = self._backoff_delay(resp, attempt)
            self.backoffs.append(delay)
            if attempt >= self.max_retries:
                raise RateLimited(build_url(path, params), resp.status, resp.body)
            self.sleep(delay)
        raise RateLimited(build_url(path, params), 0, "exhausted")

    def _backoff_delay(self, resp: HttpResponse, attempt: int) -> float:
        retry_after = resp.header("retry-after")
        if retry_after:
            try:
                return min(MAX_BACKOFF_SECONDS, max(0.0, float(retry_after)))
            except ValueError:
                pass
        return min(MAX_BACKOFF_SECONDS, float(2 ** attempt))

    def paginate(self, path: str, *, kind: str, params: Optional[Mapping[str, Any]] = None,
                 use_etag: bool = True, source_key: Optional[str] = None) -> PageResult:
        """GET every page, following ``Link: rel="next"``, honouring a stored ETag."""
        source_key = source_key or self.source.source_key
        cursor = self.ledger.get_cursor(source_key, kind) if use_etag else None
        etag = (cursor or {}).get("etag") if use_etag else None

        url_path = path
        page_params: Dict[str, Any] = {**(params or {}), "per_page": self.per_page}
        items: List[Any] = []
        pages = 0
        first_etag: Optional[str] = None
        last_headers: Dict[str, str] = {}

        while url_path and pages < self.max_pages:
            headers = {"If-None-Match": etag} if (etag and pages == 0) else {}
            resp = self._request(url_path, page_params, headers)
            if resp.status == 304 and pages == 0:
                self.ledger.set_cursor(source_key, kind, etag=etag)
                return PageResult(status=304, items=[], cached=True, pages=0, etag=etag)
            if resp.status >= 400:
                raise ApiError(build_url(url_path, page_params), resp.status, resp.body)
            data = resp.json()
            if isinstance(data, dict):
                data = data.get("items", [data])
            if not isinstance(data, list):
                data = []
            items.extend(data)
            pages += 1
            last_headers = resp.headers
            if first_etag is None:
                first_etag = resp.header("etag") or None
            links = parse_link_header(resp.header("link"))
            nxt = links.get("next")
            if not nxt:
                break
            url_path, page_params = _split_url(nxt)

        payload_hash = hashlib.sha256(
            json.dumps(items, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
        self.ledger.set_cursor(source_key, kind, etag=first_etag, payload_hash=payload_hash,
                               last_page=pages)
        return PageResult(status=200, items=items, pages=pages, etag=first_etag,
                          headers=last_headers)

    def api(self, kind: str, path: str, *, params: Optional[Mapping[str, Any]] = None
            ) -> PageResult:
        self.assert_read_only(kind.replace("_", " "))
        return self.paginate(path, kind=kind, params=params)

    # -- github resources --------------------------------------------------
    def pull_requests(self, *, state: str = "closed", since: Optional[str] = None
                      ) -> PageResult:
        params: Dict[str, Any] = {"state": state, "sort": "updated", "direction": "desc"}
        if since:
            params["since"] = since
        return self.api("pulls", f"repos/{self.source.repo}/pulls", params=params)

    def issues(self, *, since: Optional[str] = None, state: str = "all") -> PageResult:
        params: Dict[str, Any] = {"state": state, "sort": "updated", "direction": "desc"}
        if since:
            params["since"] = since
        return self.api("issues", f"repos/{self.source.repo}/issues", params=params)

    def releases(self) -> PageResult:
        return self.api("releases", f"repos/{self.source.repo}/releases")

    def pr_commits(self, number: int) -> PageResult:
        return self.api(f"pr_commits_{number}",
                        f"repos/{self.source.repo}/pulls/{int(number)}/commits")

    def issue_timeline(self, number: int) -> PageResult:
        return self.api(f"issue_timeline_{number}",
                        f"repos/{self.source.repo}/issues/{int(number)}/timeline")

    # -- commits -----------------------------------------------------------
    def commits_since(self, since_sha: str = "", *, ref: Optional[str] = None,
                      limit: int = 2000) -> List[Dict[str, Any]]:
        ref = ref or self.branch_ref()
        rng = f"{since_sha}..{ref}" if since_sha else ref
        fmt = "%H%x00%an%x00%ae%x00%aI%x00%s%x00%b%x1e"
        out = self.git.run("log", f"-n{limit}", f"--format={fmt}", rng, check=False)
        if out.returncode != 0:
            raise CommandError(["git", "log", rng], out.returncode, out.stdout, out.stderr)
        commits: List[Dict[str, Any]] = []
        for chunk in out.stdout.split("\x1e"):
            chunk = chunk.strip("\n\x00")
            if not chunk:
                continue
            parts = chunk.split("\x00")
            if len(parts) < 5:
                continue
            sha, author, email, date, subject = parts[:5]
            body = parts[5] if len(parts) > 5 else ""
            files = self.changed_files(sha)
            commits.append({
                "sha": sha.strip(), "author": author.strip(), "email": email.strip(),
                "date": date.strip(), "subject": subject.strip(), "body": body,
                "files": files, "deleted_files": self.deleted_files(sha),
                "lines": self.lines_changed(sha),
            })
        return commits

    def changed_files(self, rev: str) -> List[str]:
        out = self.git.run("diff-tree", "--no-commit-id", "--name-only", "-r", rev,
                           check=False)
        return [line for line in out.stdout.splitlines() if line.strip()]

    def deleted_files(self, rev: str) -> List[str]:
        out = self.git.run("diff-tree", "--no-commit-id", "--name-status", "-r", rev,
                           check=False)
        deleted = []
        for line in out.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[0].startswith("D"):
                deleted.append(parts[1])
        return deleted

    def lines_changed(self, rev: str) -> int:
        out = self.git.run("show", "--numstat", "--format=", rev, check=False)
        total = 0
        for line in out.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                for value in parts[:2]:
                    if value.isdigit():
                        total += int(value)
        return total

    # -- orchestration -----------------------------------------------------
    def scan(self, *, full: bool = False, include_api: bool = True) -> ScanReport:
        started = datetime.now(timezone.utc).isoformat()
        report = ScanReport(repo=self.source.repo, remote=self.source.remote,
                            branch=self.source.default_branch,
                            started_at=started)
        cursor = self.ledger.get_cursor(self.source.source_key, "commits") or {}
        from_sha = "" if full else (cursor.get("last_sha") or "")

        self.fetch()
        history = hist.detect_history(self.ledger, self.git, repo=self.source.repo,
                                      remote=self.source.remote)
        report.history = history.as_dict()
        report.rewrites = len(history.rewrites)
        report.deletions = len(history.deletions)
        tip = self.git.rev(self.branch_ref()) or ""
        if from_sha and not self.git.rev(from_sha):
            # The recorded cursor was rewritten away; fall back to a bounded range.
            from_sha = self.git.rev(f"{self.branch_ref()}~1") or ""
        report.from_sha = from_sha or (self.git.rev(f"{self.branch_ref()}~1") or "")
        report.to_sha = tip

        commits = self.commits_since(from_sha)
        report.commits = len(commits)

        if include_api and self.transport is not None:
            try:
                pulls = self.pull_requests(since=self._since_iso(commits))
                issues = self.issues(since=self._since_iso(commits))
                report.api_304 += int(pulls.not_modified) + int(issues.not_modified)
                prs = [p for p in pulls.items if isinstance(p, dict)]
                issue_map = {int(i["number"]): i for i in issues.items
                             if isinstance(i, dict) and "number" in i}
                for commit in commits:
                    subject = commit.get("subject") or ""
                    m = re.search(r"\(#(\d+)\)\s*$", subject)
                    if m:
                        commit["pr"] = int(m.group(1))
                    commit["issues"] = list(
                        ev.linked_issues(f"{subject}\n{commit.get('body', '')}"))
                for commit in commits:
                    for n in commit.get("issues") or []:
                        issue = issue_map.get(int(n))
                        if issue:
                            commit.setdefault("issue_titles", {})[int(n)] = issue.get("title")
            except (NoGh, ApiError, RateLimited) as exc:
                report.api_skipped = f"{type(exc).__name__}: {exc}"
        else:
            report.api_skipped = report.api_skipped or "api disabled"

        groups = feat.group_commits(commits, repo=self.source.repo)
        feat.persist_groups(self.ledger, groups)
        report.features = len(groups)
        report.candidates = len(self.ledger.list_candidates())

        if tip:
            self.ledger.set_cursor(self.source.source_key, "commits", last_sha=tip)
        report.cursor = tip
        report.backoffs = list(self.backoffs)
        report.finished_at = datetime.now(timezone.utc).isoformat()
        self.ledger.set_meta("last_scan", report.as_dict())
        self.ledger.set_meta("scan_boundary", report.boundary())
        return report

    @staticmethod
    def _since_iso(commits: Sequence[Mapping[str, Any]]) -> Optional[str]:
        dates = sorted(str(c.get("date") or "") for c in commits if c.get("date"))
        return dates[0] if dates else None


def make_scanner(ledger: Ledger, repo_root: Path, *, remote: str = "upstream",
                 transport: Any = None, git: Optional[Git] = None) -> Scanner:
    git = git or Git(repo_root)
    source = sources.resolve_source(git, remote=remote)
    if transport is None and sources.gh_available():
        transport = GhCliTransport(cwd=repo_root)
    return Scanner(ledger, repo_root, source=source, git=git, transport=transport)
