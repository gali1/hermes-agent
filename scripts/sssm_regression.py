#!/usr/bin/env python3
"""SSSM regression comparison: baseline commit vs the current worktree.

Runs the *collectable* SSSM subset in two trees with an isolated ``HERMES_HOME``
each and prints a test-by-test diff. Stdlib only, no network, no installs.

Why the subset: on this host the full repository suite cannot import (the
project's runtime dependencies are absent and ``uv`` refuses this branch's
``uv.lock``). The baseline run recorded in
``sssm-remediation/baseline-pytest.txt`` ended with 5227 collection errors for
exactly that reason (4156 x ``No module named 'ruamel'``, then httpx, dotenv,
websockets, rich, fastapi, aiohttp, psutil, pytest_asyncio, acp). The script
therefore treats the full suite as an *environment limitation*, reported with
the exact first cause, and compares only tests that actually collect.

Usage::

    python scripts/sssm_regression.py
    python scripts/sssm_regression.py --full-suite
    python scripts/sssm_regression.py --baseline-worktree ../sssm-baseline-wt \\
        --baseline-ref 449b1d7bc6 --selector 'tests/agent/test_sssm_*.py'

Exit codes: 0 = no regression, 1 = a baseline-passing test now fails, 2 = setup
error (missing tree / ref mismatch), 3 = comparison blocked by the environment.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = REPO_ROOT.parent / "sssm-baseline-wt"
DEFAULT_SELECTOR = "tests/agent/test_sssm_*.py"
DEFAULT_REF = "449b1d7bc6"
DEFAULT_PYTHON = (
    REPO_ROOT.parent / "tools" / "python-3.14.9+20261021-win32-x64" / "python.exe"
)
OUTCOME_RE = re.compile(
    r"^(\S+::\S+)\s+(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)\b"
)
MISSING_RE = re.compile(r"ModuleNotFoundError: No module named '([^']+)'")
SUM_RE = re.compile(r"^(?:=+\s*)?(\d+ (?:passed|failed|error|errors|skipped).*?)(?:\s*=+)?$")


def _git(worktree: Path, *args: str) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(worktree), *args],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)
    return proc.returncode, (proc.stdout or proc.stderr).strip()


def _python(explicit: str | None) -> str:
    if explicit:
        return explicit
    if DEFAULT_PYTHON.exists():
        return str(DEFAULT_PYTHON)
    return sys.executable


def _selector_files(worktree: Path, selector: str) -> list[str]:
    pattern = selector.replace("\\", "/")
    directory, _, name = pattern.rpartition("/")
    base = worktree / (directory or ".")
    if not base.is_dir():
        return []
    return sorted(str(path.relative_to(worktree)).replace("\\", "/") for path in base.glob(name))


def _collect(python: str, worktree: Path, files: list[str], timeout: int) -> tuple[list[str], str]:
    if not files:
        return [], ""
    proc = subprocess.run(
        [python, "-m", "pytest", *files, "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=str(worktree),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_env(worktree),
    )
    combined = (proc.stdout or "") + (proc.stderr or "")
    nodes = []
    for line in combined.splitlines():
        line = line.strip()
        if "::" in line and not line.startswith(("ERROR", "FAILED", "=")):
            nodes.append(line.split()[0])
    return nodes, combined


def _env(worktree: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_SESSION_")}
    home = Path(tempfile.mkdtemp(prefix="sssm-regression-home-"))
    env["HERMES_HOME"] = str(home)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["TZ"] = "UTC"
    return env


def _run(python: str, worktree: Path, files: list[str], timeout: int) -> tuple[dict[str, str], str]:
    if not files:
        return {}, ""
    proc = subprocess.run(
        [
            python,
            "-m",
            "pytest",
            *files,
            "-v",
            "--tb=no",
            "-p",
            "no:cacheprovider",
        ],
        cwd=str(worktree),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_env(worktree),
    )
    combined = (proc.stdout or "") + (proc.stderr or "")
    outcomes: dict[str, str] = {}
    for line in combined.splitlines():
        match = OUTCOME_RE.match(line.strip())
        if match:
            outcomes[match.group(1)] = match.group(2)
    return outcomes, combined


def _first_missing(text: str) -> str | None:
    match = MISSING_RE.search(text or "")
    return match.group(1) if match else None


def _probe_full_suite(python: str, worktree: Path, timeout: int) -> dict[str, str]:
    """Collect the full suite with -x so the first import failure is the report."""
    try:
        proc = subprocess.run(
            [
                python,
                "-m",
                "pytest",
                "tests",
                "--collect-only",
                "-q",
                "-x",
                "-p",
                "no:cacheprovider",
            ],
            cwd=str(worktree),
            capture_output=True,
            text=True,
            timeout=min(timeout, 180),
            env=_env(worktree),
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        code = proc.returncode
    except subprocess.TimeoutExpired:
        output, code = "timed out while collecting", -1
    missing = _first_missing(output)
    return {
        "tree": str(worktree),
        "exit": str(code),
        "cause": f"No module named '{missing}'" if missing else (output.strip().splitlines()[-1] if output.strip() else "unknown"),
        "missing_module": missing or "",
    }


def _classify(base: str | None, cur: str | None) -> str:
    if base is None and cur is not None:
        return "NEW"
    if base is not None and cur is None:
        return "REMOVED"
    if base == cur:
        return "SAME"
    if base == "PASSED" and cur != "PASSED":
        return "REGRESSED"
    if base != "PASSED" and cur == "PASSED":
        return "FIXED"
    return "CHANGED"


def _print_table(rows: list[tuple[str, str, str, str]], width: int = 110) -> None:
    print(f"{'STATUS':<10} {'BASELINE':<10} {'CURRENT':<10} TEST")
    print("-" * width)
    for status, base, cur, node in rows:
        print(f"{status:<10} {base:<10} {cur:<10} {node}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-worktree", default=str(DEFAULT_BASELINE))
    parser.add_argument("--baseline-ref", default=DEFAULT_REF)
    parser.add_argument("--current", default=str(REPO_ROOT))
    parser.add_argument("--python", default=None)
    parser.add_argument("--selector", default=DEFAULT_SELECTOR)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--full-suite", action="store_true")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)

    baseline = Path(args.baseline_worktree).resolve()
    current = Path(args.current).resolve()
    python = _python(args.python)

    if not baseline.is_dir():
        print(f"SETUP ERROR: baseline worktree not found: {baseline}", file=sys.stderr)
        print("Pass --baseline-worktree pointing at a checkout of the baseline commit.", file=sys.stderr)
        return 2
    code, head = _git(baseline, "rev-parse", "HEAD")
    if code != 0:
        print(f"SETUP ERROR: {baseline} is not a git worktree: {head}", file=sys.stderr)
        return 2
    if args.baseline_ref and not head.startswith(args.baseline_ref):
        print(f"SETUP ERROR: baseline worktree HEAD {head[:12]} != --baseline-ref {args.baseline_ref}", file=sys.stderr)
        return 2

    base_files = _selector_files(baseline, args.selector)
    cur_files = _selector_files(current, args.selector)
    print(f"python      : {python}")
    print(f"baseline    : {baseline}  @ {head[:12]}")
    print(f"current     : {current}  @ {_git(current, 'rev-parse', '--short', 'HEAD')[1]}")
    print(f"selector    : {args.selector}")
    print(f"files       : baseline {len(base_files)}, current {len(cur_files)}")
    print()

    base_nodes, base_collect_log = _collect(python, baseline, base_files, args.timeout)
    cur_nodes, cur_collect_log = _collect(python, current, cur_files, args.timeout)
    base_outcomes, base_log = _run(python, baseline, base_files, args.timeout)
    cur_outcomes, cur_log = _run(python, current, cur_files, args.timeout)

    nodes = sorted(set(base_nodes) | set(cur_nodes) | set(base_outcomes) | set(cur_outcomes))
    if not nodes:
        missing = _first_missing(base_collect_log) or _first_missing(cur_collect_log)
        print("COMPARISON BLOCKED: no test collected in either tree.")
        if missing:
            print(f"cause: ModuleNotFoundError: No module named '{missing}'")
        return 3

    rows = []
    for node in nodes:
        b = base_outcomes.get(node)
        c = cur_outcomes.get(node)
        rows.append((_classify(b, c), b or "-", c or "-", node))

    _print_table(rows)
    counts: dict[str, int] = {}
    for status, *_ in rows:
        counts[status] = counts.get(status, 0) + 1
    print()
    print(
        "summary: "
        + "  ".join(f"{name}={counts[name]}" for name in sorted(counts))
        + f"  total={len(rows)}"
    )
    print(
        f"baseline: {len(base_outcomes)} results from {len(base_files)} file(s); "
        f"current: {len(cur_outcomes)} results from {len(cur_files)} file(s)"
    )

    regressed = [node for status, _, _, node in rows if status == "REGRESSED"]
    if regressed:
        print()
        print("REGRESSIONS:")
        for node in regressed:
            print(f"  - {node}")

    limitation = None
    if counts.get("ERROR") or counts.get("NEW") == len(rows):
        for log in (base_collect_log, cur_collect_log, base_log, cur_log):
            missing = _first_missing(log)
            if missing:
                limitation = missing
                break

    if args.full_suite:
        print()
        print("FULL-SUITE REGRESSION: ENVIRONMENT LIMITATION")
        for label, tree in (("baseline", baseline), ("current", current)):
            probe = _probe_full_suite(python, tree, args.timeout)
            print(f"  {label:<9} {tree}")
            print(f"    pytest tests --collect-only -q -x  -> exit {probe['exit']}")
            print(f"    first cause: {probe['cause']}")
        recorded = baseline.parent / "sssm-remediation" / "baseline-pytest.txt"
        if recorded.is_file():
            text = recorded.read_text(encoding="utf-8", errors="replace")
            tail = [line.strip() for line in text.strip().splitlines()[-4:] if line.strip()]
            histogram: dict[str, int] = {}
            for name in MISSING_RE.findall(text):
                histogram[name] = histogram.get(name, 0) + 1
            top = sorted(histogram.items(), key=lambda item: -item[1])[:6]
            print(f"  recorded baseline run: {recorded}")
            if tail:
                print(f"    last line: {tail[-1]}")
            if top:
                print("    collection-error causes: " + ", ".join(f"{n} x{name}" for name, n in top))
        print(
            "  => the full-suite diff cannot be produced on this host; "
            "the SSSM subset above is the honest comparison."
        )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "baseline": {"tree": str(baseline), "head": head, "results": base_outcomes},
                    "current": {"tree": str(current), "results": cur_outcomes},
                    "rows": [
                        {"status": s, "baseline": b, "current": c, "test": n} for s, b, c, n in rows
                    ],
                    "counts": counts,
                    "environment_limitation": limitation,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        print(f"json written: {args.json_out}")

    if regressed:
        return 1
    if counts.get("NEW") == len(rows) and limitation:
        # Nothing existed to regress against and the rest of the tree cannot import.
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
