"""Offline fixtures for RUSIE tests.

Two local **bare** repositories stand in for the upstream project and the fork, with
real commits, real refs and real patch-ids. ``gh api`` traffic is scripted in
``tests/upstream/fixtures_gh.py``; no test opens a socket.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pytest

GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "Upstream Dev",
    "GIT_AUTHOR_EMAIL": "dev@example.com",
    "GIT_COMMITTER_NAME": "Upstream Dev",
    "GIT_COMMITTER_EMAIL": "dev@example.com",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_TERMINAL_PROMPT": "0",
    "LC_ALL": "C",
    "TZ": "UTC",
}
GIT_ENV.pop("GIT_DIR", None)
GIT_ENV.pop("GIT_WORK_TREE", None)


def git(cwd: Path, *args: str, check: bool = True, input_text: Optional[str] = None
        ) -> str:
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True,
                          env=GIT_ENV, input=input_text)
    if check and proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed in {cwd}:\n{proc.stderr}\n"
                             f"{proc.stdout}")
    return proc.stdout.strip()


def init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-b", "main")
    git(path, "config", "user.name", "Upstream Dev")
    git(path, "config", "user.email", "dev@example.com")
    git(path, "config", "commit.gpgsign", "false")
    git(path, "config", "init.defaultBranch", "main")
    return path


def write(path: Path, rel: str, text: str) -> None:
    target = path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


@dataclass
class RepoBundle:
    """bare upstream + authoring clone + instance checkout whose fork remote is bare."""

    root: Path
    upstream: Path          # bare "NousResearch/hermes-agent"
    fork: Path              # bare "gali1/hermes-agent"
    author: Path            # working clone used to author upstream commits
    local: Path             # the instance's checkout
    history: List[str] = field(default_factory=list)

    # -- git helpers -------------------------------------------------------
    def git(self, cwd: Path, *args: str, check: bool = True) -> str:
        return git(cwd, *args, check=check)

    def commit(self, rel: str, text: str, message: str, *,
               extra_files: Optional[Dict[str, str]] = None) -> str:
        write(self.author, rel, text)
        for path, content in (extra_files or {}).items():
            write(self.author, path, content)
        self.git(self.author, "add", "-A")
        self.git(self.author, "commit", "-m", message)
        sha = self.git(self.author, "rev-parse", "HEAD")
        self.git(self.author, "push", "origin", "main")
        self.history.append(sha)
        return sha

    def commit_local(self, rel: str, text: str, message: str) -> str:
        write(self.local, rel, text)
        self.git(self.local, "add", "-A")
        self.git(self.local, "commit", "-m", message)
        return self.git(self.local, "rev-parse", "HEAD")

    def delete(self, rel: str, message: str) -> str:
        target = self.author / rel
        target.unlink()
        self.git(self.author, "add", "-A")
        self.git(self.author, "commit", "-m", message)
        sha = self.git(self.author, "rev-parse", "HEAD")
        self.git(self.author, "push", "origin", "main")
        self.history.append(sha)
        return sha

    def fetch(self) -> None:
        self.git(self.local, "fetch", "--prune", "upstream")

    def head(self, cwd: Optional[Path] = None, ref: str = "HEAD") -> str:
        return self.git(cwd or self.local, "rev-parse", ref)

    def show(self, sha: str, cwd: Optional[Path] = None) -> str:
        return self.git(cwd or self.local, "show", "--format=", "--patch", sha)

    def amend_upstream(self, message: str) -> str:
        self.git(self.author, "commit", "--amend", "-m", message)
        sha = self.git(self.author, "rev-parse", "HEAD")
        self.git(self.author, "push", "--force", "origin", "main")
        return sha

    def delete_upstream_branch(self, branch: str) -> None:
        self.git(self.author, "push", "origin", "--delete", branch, check=False)


def make_bundle(root: Path) -> RepoBundle:
    upstream = root / "upstream.git"
    fork = root / "fork.git"
    author = root / "author"
    local = root / "local"
    for bare in (upstream, fork):
        bare.mkdir(parents=True, exist_ok=True)
        git(bare, "init", "--bare", "-b", "main")
    init_repo(author)
    git(author, "remote", "add", "origin", str(upstream))
    write(author, "README.md", "hermes\n")
    write(author, "agent/core.py", "def core():\n    return 1\n")
    write(author, "hermes_cli/config_defaults.py", "DEFAULTS = {\n}\n")
    write(author, "tests/test_core.py", "def test_core():\n    assert True\n")
    git(author, "add", "-A")
    git(author, "commit", "-m", "chore: initial import")
    git(author, "push", "-u", "origin", "main")

    git(root, "clone", str(upstream), str(local))
    git(local, "config", "user.name", "Local User")
    git(local, "config", "user.email", "local@example.com")
    git(local, "config", "commit.gpgsign", "false")
    git(local, "remote", "rename", "origin", "upstream")
    git(local, "remote", "add", "origin", str(fork))
    return RepoBundle(root=root, upstream=upstream, fork=fork, author=author, local=local)


@pytest.fixture()
def bundle(tmp_path: Path) -> RepoBundle:
    return make_bundle(tmp_path / "repos")


@pytest.fixture()
def ledger(tmp_path: Path, clock):
    from agent.upstream.ledger import Ledger

    instance = Ledger(tmp_path / "rusie.db", clock=clock)
    yield instance
    instance.close()


class FakeClock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


@pytest.fixture()
def clock() -> FakeClock:
    return FakeClock()
