"""Run the pinned ruff and split its output into per-function CC and pattern hits.

The pin lives in pyproject's ``dev`` dependency group (the version CI installs); a different
local ruff is never used silently, because rule behaviour and CC counts drift between releases.

``python -m scripts.code_health.ruff_runner ARGS...`` runs that pinned ruff with ARGS from the
current directory (the ``just fix`` and pre-commit recipes).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from scripts.code_health.config import RUFF_CODES

_CC_MESSAGE = re.compile(r"is too complex \((\d+) >")
_CHUNK = 400


@dataclass
class RuffFile:
    cc_by_line: dict[int, int] = field(default_factory=dict)
    hits: list[tuple[str, int]] = field(default_factory=list)
    # Ruff could not parse the file (code-less diagnostics): its CC and hits are missing.
    errors: list[str] = field(default_factory=list)


def pinned_version(repo: Path) -> str:
    data = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8-sig"))
    for spec in data.get("dependency-groups", {}).get("dev", []):
        if isinstance(spec, str) and spec.startswith("ruff=="):
            return spec.split("==", 1)[1].strip()
    raise RuntimeError("pyproject.toml [dependency-groups].dev has no ruff==<version> pin")


def _version_of(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(
            [*cmd, "--version"], capture_output=True, text=True, timeout=60,
            stdin=subprocess.DEVNULL, check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    parts = out.split()
    return parts[1] if len(parts) >= 2 and parts[0] == "ruff" else None


def _candidate_ruffs(repo: Path) -> list[Path]:
    """Every plausible location of a ruff binary, most explicit first.

    ``uv tool install ruff==<pin>`` lands in ``~/.local/bin`` (both Windows and POSIX), which is
    routinely missing from the PATH of hooks, cron jobs and background shells -- so the user-level
    tool bin dirs are probed directly instead of trusting ``which``.
    """
    dirs: list[Path] = []
    for env in ("UV_TOOL_BIN_DIR", "XDG_BIN_HOME"):
        raw = os.environ.get(env)
        if raw:
            dirs.append(Path(raw))
    dirs.append(Path.home() / ".local" / "bin")
    dirs.append(Path(sys.prefix) / "bin")
    dirs.append(Path(sys.prefix) / "Scripts")
    found: list[Path] = []
    on_path = shutil.which("ruff")
    if on_path:
        found.append(Path(on_path))
    for d in dirs:
        for name in ("ruff", "ruff.exe"):
            cand = d / name
            if cand.exists():
                found.append(cand)
    return found


def _find_uv(repo: Path) -> str | None:
    """A usable uv: on PATH, else the repo-pinned toolchain under ``../tools/uv-*``."""
    on_path = shutil.which("uv")
    if on_path:
        return on_path
    tools = repo.parent / "tools"
    if tools.is_dir():
        for cand in sorted(tools.glob("uv-*/uv.exe"), reverse=True) + sorted(
            tools.glob("uv-*/uv"), reverse=True
        ):
            if cand.is_file():
                return str(cand)
    return None


def resolve_ruff(repo: Path) -> list[str]:
    """Command prefix for the pinned ruff: a matching install, else ``uvx ruff@<pin>``."""
    pin = pinned_version(repo)
    for cand in _candidate_ruffs(repo):
        if _version_of([str(cand)]) == pin:
            return [str(cand)]
    uv = _find_uv(repo)
    if uv:
        # ``uv tool run`` is uvx without needing a separate uvx shim on PATH.
        if _version_of([uv, "tool", "run", f"ruff@{pin}"]) == pin:
            return [uv, "tool", "run", f"ruff@{pin}"]
    uvx = shutil.which("uvx")
    if uvx and _version_of([uvx, f"ruff@{pin}"]) == pin:
        return [uvx, f"ruff@{pin}"]
    found = _version_of(["ruff"]) if shutil.which("ruff") else None
    raise RuntimeError(
        f"code health needs ruff {pin} (pyproject dev group); found {found or 'none'}. "
        f"Install it (`uv tool install ruff=={pin}`) or put uv on PATH so `uvx ruff@{pin}` works."
    )


def run_ruff(ruff: list[str], root: Path, paths: list[str]) -> dict[str, RuffFile]:
    """Ruff over ``paths`` (relative to ``root``), keyed by the same relative path."""
    results: dict[str, RuffFile] = {p: RuffFile() for p in paths}
    select = ",".join(("C901", *RUFF_CODES))
    for start in range(0, len(paths), _CHUNK):
        chunk = paths[start : start + _CHUNK]
        proc = subprocess.run(
            [*ruff, "check", "--isolated", "--ignore-noqa", "--no-cache", "--preview",
             "--target-version", "py311", "--select", select,
             "--config", "lint.mccabe.max-complexity=0",
             "--output-format", "json", "--exit-zero", *chunk],
            cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=600,
            stdin=subprocess.DEVNULL, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ruff failed: {proc.stderr.strip()[:2000]}")
        for diag in json.loads(proc.stdout or "[]"):
            _record(results, root, diag)
    return results


def _record(results: dict[str, RuffFile], root: Path, diag: dict) -> None:
    rel = Path(diag["filename"]).resolve().relative_to(root.resolve()).as_posix()
    entry = results.setdefault(rel, RuffFile())
    row = diag["location"]["row"]
    code = diag.get("code")
    if code == "C901":
        match = _CC_MESSAGE.search(diag.get("message", ""))
        if match:
            entry.cc_by_line[row] = int(match.group(1))
    elif code:
        entry.hits.append((code, row))
    else:
        entry.errors.append(f"line {row}: {diag.get('message', 'syntax error')}")


def main(argv: list[str]) -> int:
    repo = Path(__file__).resolve().parents[2]
    return subprocess.run([*resolve_ruff(repo), *argv], timeout=600, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
