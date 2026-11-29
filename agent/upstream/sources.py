"""Read-only git/gh access for RUSIE.

Everything that talks to a repository or to GitHub goes through here, so there is
exactly one place where a write could be introduced — and it refuses. RUSIE has no
write path to any remote: no ``git push``, no ``gh pr create``, no ``hermes update``
(spec 17.0/17.1).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

DEFAULT_UPSTREAM_REPO = "NousResearch/hermes-agent"
DEFAULT_UPSTREAM_REMOTE = "upstream"

#: Never executable, under any flag, from this package.
FORBIDDEN_GIT_SUBCOMMANDS = frozenset({"push"})
#: Local-mutating git subcommands: allowed only inside a batch worktree, by integrate.py.
GIT_WRITE_SUBCOMMANDS = frozenset({
    "checkout", "switch", "reset", "clean", "stash", "commit", "merge", "cherry-pick",
    "revert", "rebase", "am", "apply", "branch", "worktree", "tag", "gc", "prune",
})
#: ``gh`` subcommands that write to GitHub.
FORBIDDEN_GH_VERBS = frozenset({"create", "delete", "edit", "close", "reopen", "merge",
                                "comment", "review", "push", "upload", "set", "add"})
FORBIDDEN_TEXT_MARKERS = (
    "gh pr create", "gh issue create", "gh release create", "git push", "hermes update",
)


class CommandError(RuntimeError):
    def __init__(self, argv: Sequence[str], returncode: int, stdout: str = "",
                 stderr: str = "") -> None:
        self.argv = list(argv)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        super().__init__(
            f"{' '.join(self.argv[:4])}{' …' if len(self.argv) > 4 else ''} failed "
            f"with exit {returncode}: {(stderr or stdout).strip().splitlines()[:1]}")


class WriteOperationRefused(RuntimeError):
    """Raised when anything tries to make RUSIE write to a remote."""


@dataclass
class Result:
    returncode: int
    stdout: str = ""
    stderr: str = ""


Runner = Any  # callable(argv, cwd, stdin_text, env) -> Result


def _default_runner(argv: Sequence[str], cwd: Optional[Path], stdin_text: Optional[str],
                    env: Optional[Mapping[str, str]], timeout: float) -> Result:
    proc = subprocess.run(
        list(argv),
        cwd=str(cwd) if cwd else None,
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=dict(env) if env is not None else None,
        timeout=timeout,
    )
    return Result(proc.returncode, proc.stdout or "", proc.stderr or "")


def _git_env() -> Dict[str, str]:
    env = dict(os.environ)
    env.setdefault("LC_ALL", "C")
    env.setdefault("LANG", "C")
    env["GIT_TERMINAL_PROMPT"] = "0"
    # Never forward an askpass helper: no interactive credential path in a scan.
    env.pop("GIT_ASKPASS", None)
    return env


def _strip_exe(args: Sequence[str], *names: str) -> List[str]:
    out = list(args)
    if out and os.path.basename(str(out[0])).lower() in names:
        out = out[1:]
    return out


def git_subcommand(argv: Sequence[str]) -> tuple[str, List[str]]:
    """Return ``(subcommand, args_after_it)`` for a git argv."""
    args = _strip_exe(argv, "git", "git.exe")
    i = 0
    # Skip global options like -C <dir> / -c k=v.
    while i < len(args) and str(args[i]).startswith("-"):
        i += 2 if args[i] in ("-C", "-c", "--git-dir", "--work-tree") else 1
    return (str(args[i]) if i < len(args) else "", args[i + 1:])


def audit_git_argv(argv: Sequence[str]) -> None:
    """Raise if ``argv`` is a git command RUSIE may never run."""
    sub, rest = git_subcommand(argv)
    if sub in FORBIDDEN_GIT_SUBCOMMANDS:
        raise WriteOperationRefused(f"git {sub} is outside RUSIE's read-only scope")
    if sub == "remote" and rest and rest[0] in ("add", "set-url", "remove", "prune"):
        raise WriteOperationRefused("RUSIE never mutates remotes during a scan")
    if sub == "config" and any(str(a) in ("--global", "--system") for a in rest):
        raise WriteOperationRefused("RUSIE never writes global git config")


def audit_gh_argv(argv: Sequence[str]) -> None:
    args = _strip_exe(argv, "gh", "gh.exe")
    if not args:
        return
    if args[0] != "api":
        # Non-api gh commands: allow only read-only verbs.
        if len(args) >= 2 and args[0] in ("pr", "issue", "release", "repo", "run", "gist"):
            if args[1] in FORBIDDEN_GH_VERBS:
                raise WriteOperationRefused(f"gh {args[0]} {args[1]} is a write")
        return
    # ``gh api`` is read-only only when the method is GET/HEAD and no field payload
    # is present.
    for idx, arg in enumerate(args):
        arg = str(arg)
        if arg in ("-X", "--method") and idx + 1 < len(args):
            if str(args[idx + 1]).upper() not in ("GET", "HEAD"):
                raise WriteOperationRefused(f"gh api --method {args[idx+1]} is a write")
        if arg.startswith("--method=") and arg.split("=", 1)[1].upper() not in ("GET", "HEAD"):
            raise WriteOperationRefused("gh api with a non-GET method is a write")
        if arg in ("-f", "--raw-field", "--field", "-F", "--input"):
            raise WriteOperationRefused("gh api with a field payload is a write")


def contains_forbidden_marker(text: str) -> Optional[str]:
    low = (text or "").lower()
    for marker in FORBIDDEN_TEXT_MARKERS:
        if marker in low:
            return marker
    return None


def refuse_write(action: str) -> None:
    raise WriteOperationRefused(f"RUSIE has no write path: refusing {action!r}")


def ensure_read_only_request(request: str) -> None:
    """Refuse a requested operation that names a write, before anything runs."""
    marker = contains_forbidden_marker(request)
    if marker:
        raise WriteOperationRefused(
            f"RUSIE is read-only: {marker!r} is outside its scope")
    lowered = (request or "").lower()
    for verb in ("push", "force-push", "create pr", "open pr", "merge into main"):
        if verb in lowered:
            raise WriteOperationRefused(
                f"RUSIE is read-only: refusing {request!r}")


@dataclass
class Git:
    """Thin, audited git wrapper. Read-only unless ``allow_write`` is passed."""

    cwd: Path
    runner: Runner = None
    timeout: float = 180.0
    _calls: List[List[str]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.cwd = Path(self.cwd)
        if self.runner is None:
            self.runner = _default_runner

    def run(self, *args: str, check: bool = True, stdin_text: Optional[str] = None,
            allow_write: bool = False, env: Optional[Mapping[str, str]] = None) -> Result:
        argv = ["git", *map(str, args)]
        audit_git_argv(argv)
        sub, _rest = git_subcommand(argv)
        if not allow_write and sub in GIT_WRITE_SUBCOMMANDS:
            raise WriteOperationRefused(
                f"git {sub} needs allow_write=True and a batch worktree")
        self._calls.append(list(args))
        result = self.runner(argv, self.cwd, stdin_text, _git_env() if env is None else env,
                             self.timeout)
        if check and result.returncode != 0:
            raise CommandError(argv, result.returncode, result.stdout, result.stderr)
        return result

    def out(self, *args: str, **kwargs: Any) -> str:
        return self.run(*args, **kwargs).stdout.strip()

    def ok(self, *args: str, **kwargs: Any) -> bool:
        try:
            return self.run(*args, check=False, **kwargs).returncode == 0
        except WriteOperationRefused:
            raise
        except Exception:  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
            return False

    def is_repo(self) -> bool:
        return self.ok("rev-parse", "--git-dir")

    def rev(self, ref: str) -> Optional[str]:
        r = self.run("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False)
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


# -- repository identity -----------------------------------------------------

_SSH_RE = re.compile(r"^(?:ssh://)?git@([^:/]+)[:/](?P<slug>[^/]+/[^/]+?)(?:\.git)?/?$")
_HTTPS_RE = re.compile(r"^https?://(?:[^@/]+@)?([^/]+)/(?P<slug>[^/]+/[^/]+?)(?:\.git)?/?$")


def parse_repo_slug(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    url = url.strip()
    for pattern in (_SSH_RE, _HTTPS_RE):
        m = pattern.match(url)
        if m:
            slug = m.group("slug")
            if slug.count("/") == 1:
                return slug
    return None


def remotes(git: Git) -> Dict[str, str]:
    out = git.run("remote", "-v", check=False).stdout
    mapping: Dict[str, str] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] not in mapping:
            mapping[parts[0]] = parts[1]
    return mapping


@dataclass
class Source:
    remote: str
    repo: str
    default_branch: str
    url: str = ""

    @property
    def source_key(self) -> str:
        return f"{self.repo}@{self.remote}"


def default_branch(git: Git, remote: str) -> Optional[str]:
    r = git.run("symbolic-ref", "--quiet", "--short", f"refs/remotes/{remote}/HEAD",
                check=False)
    if r.returncode == 0 and r.stdout.strip():
        return r.stdout.strip().split("/", 1)[1]
    r = git.run("remote", "show", remote, check=False)
    if r.returncode == 0:
        for line in r.stdout.splitlines():
            if "HEAD branch:" in line:
                return line.split("HEAD branch:", 1)[1].strip() or None
    return None


def _origin_is_fork(git: Git) -> bool:
    """Reuse ``hermes_cli.update_cmd_git._is_fork`` when importable."""
    try:
        from hermes_cli.update_cmd_git import _get_origin_url, _is_fork

        return bool(_is_fork(_get_origin_url(["git"], git.cwd)))
    except Exception:  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan  # health: allow S110 -- upstream data is untrusted; degrade one item, never crash the scan
        pass
    origin = git.run("remote", "get-url", "origin", check=False)
    url = origin.stdout.strip() if origin.returncode == 0 else ""
    return bool(url) and parse_repo_slug(url) != DEFAULT_UPSTREAM_REPO


def has_upstream_remote(git: Git) -> bool:
    try:
        from hermes_cli.update_cmd_git import _has_upstream_remote

        return bool(_has_upstream_remote(["git"], git.cwd))
    except Exception:  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
        return git.run("remote", "get-url", "upstream", check=False).returncode == 0


def ensure_upstream_remote(git: Git, *, dry_run: bool = False) -> bool:
    """Add ``upstream`` via the existing ``hermes update`` helper. Never pushes.

    Returns True when an ``upstream`` remote exists afterwards (or would exist).
    """
    if has_upstream_remote(git):
        return True
    if dry_run:
        return False
    try:
        from hermes_cli.update_cmd_git import _add_upstream_remote

        return bool(_add_upstream_remote(["git"], git.cwd))
    except Exception:  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
        result = git.run("remote", "add", "upstream",
                         f"https://github.com/{DEFAULT_UPSTREAM_REPO}.git",
                         check=False, allow_write=True)
        return result.returncode == 0


def resolve_source(git: Git, *, remote: str = DEFAULT_UPSTREAM_REMOTE,
                   expect_repo: str = DEFAULT_UPSTREAM_REPO) -> Source:
    url = git.run("remote", "get-url", remote, check=False).stdout.strip()
    if not url:
        raise CommandError(["git", "remote", "get-url", remote], 1, "",
                           f"no such remote: {remote}")
    repo = parse_repo_slug(url) or expect_repo
    branch = default_branch(git, remote) or "main"
    return Source(remote=remote, repo=repo, default_branch=branch, url=url)


def list_sources(git: Git, configured: Optional[Iterable[str]] = None) -> List[Source]:
    """Sources to scan: ``upstream`` by default, plus any ``config.yaml`` entries."""
    wanted = list(configured or [DEFAULT_UPSTREAM_REMOTE])
    known = remotes(git)
    out: List[Source] = []
    for remote in wanted:
        if remote in known:
            try:
                out.append(resolve_source(git, remote=remote,
                                          expect_repo=parse_repo_slug(known[remote])
                                          or DEFAULT_UPSTREAM_REPO))
            except CommandError:
                continue
        elif "/" in remote:
            # A slug was configured instead of a remote name.
            out.append(Source(remote=DEFAULT_UPSTREAM_REMOTE, repo=remote,
                              default_branch="main", url=f"https://github.com/{remote}.git"))
    return out


def gh_available() -> bool:
    return shutil.which("gh") is not None


def gh_auth_status(runner: Runner = None, cwd: Optional[Path] = None) -> Dict[str, Any]:
    """Read-only ``gh auth status`` probe. Never prints the token."""
    if not gh_available():
        return {"authenticated": False, "detail": "gh CLI not installed"}
    runner = runner or _default_runner
    try:
        result = runner(["gh", "auth", "status"], cwd, None, _git_env(), 30.0)
    except Exception as exc:  # pragma: no cover - defensive  # health: allow BLE001 -- upstream data is untrusted; degrade one item, never crash the scan
        return {"authenticated": False, "detail": f"gh auth status failed: {exc}"}
    text = f"{result.stdout}\n{result.stderr}".strip()
    return {"authenticated": result.returncode == 0,
            "detail": "ok" if result.returncode == 0 else text.splitlines()[-1:] or ["failed"]}


def worktree_root(repo_root: Path) -> Path:
    return Path(repo_root) / ".worktrees" / "rusie"


def batch_worktree(repo_root: Path, number: int) -> Path:
    return worktree_root(repo_root) / f"batch-{number:03d}"
