#!/usr/bin/env python
"""CLI surface audit: every recently added command/flag must ACT, CONFIRM, and EXIT.

The `--adaptive-skills auto` defect was one instance of a class: a flag that parses
but is never read, so the invocation silently does nothing and falls through into a
session. This harness simulates the user for every new surface and fails on:

  * no output at all (silent no-op),
  * a mutating command that prints no confirmation,
  * a settings/one-shot invocation that does not exit 0 (it launched something),
  * an unexpected exit code,
  * a crash/traceback in output.

Run:  python cli_audit.py [--live]   (default uses a throwaway HERMES_HOME)
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

VENV = Path(os.environ["LOCALAPPDATA"]) / "hermes/installs/3ee89e10f946b84f/environments/d9d1277566c643028bc0e3e82fe60a66/venv"
PY = VENV / "Scripts" / "python.exe"
REPO = Path(os.environ["LOCALAPPDATA"]) / "hermes/hermes-agent"

# (label, argv, expect_exit, must_contain, must_not_contain, timeout)
CASES: list[tuple[str, list[str], set[int], list[str], list[str], int]] = [
    # ---- adaptive run flags (the reported defect class) -------------------
    ("flag: mode", ["--adaptive-skills", "off"], {0}, ["skills.adaptive.mode = off"], ["Traceback"], 180),
    ("flag: mode(semi)", ["--adaptive-skills", "semi"], {0}, ["skills.adaptive.mode = semi"], ["Traceback"], 30),
    ("flag: profile", ["--adaptive-skills-profile", "universal"], {0}, ["skills.adaptive.profile = universal"], ["Traceback"], 30),
    ("flag: max-active", ["--adaptive-skills-max-active", "3"], {0}, ["skills.adaptive.max_active = 3"], ["Traceback"], 30),
    ("flag: show-state", ["--adaptive-skills-show-state"], {0}, ["Adaptive skills"], ["Traceback"], 30),
    ("flag: reset-learning", ["--adaptive-skills-reset-learning"], {0}, ["cleared", "backup"], ["Traceback"], 90),
    # ---- adaptive subcommands --------------------------------------------
    ("skills adaptive status", ["skills", "adaptive", "status"], {0}, ["Adaptive skills"], ["Traceback"], 30),
    ("skills adaptive report", ["skills", "adaptive", "report"], {0}, ["report"], ["Traceback"], 30),
    ("skills adaptive why-not", ["skills", "adaptive", "why-not", "plan"], {0}, ["plan"], ["Traceback"], 30),
    ("skills adaptive pin", ["skills", "adaptive", "pin", "plan"], {0}, ["plan"], ["Traceback"], 30),
    ("skills adaptive exclude", ["skills", "adaptive", "exclude", "godmode"], {0}, ["godmode"], ["Traceback"], 30),
    ("skills adaptive mode", ["skills", "adaptive", "mode", "auto"], {0}, ["skills.adaptive.mode"], ["Traceback"], 30),
    ("skills adaptive export", ["skills", "adaptive", "export"], {0}, ["mode"], ["Traceback"], 30),
    # ---- cleanup ----------------------------------------------------------
    ("skills cleanup status", ["skills", "cleanup", "status"], {0}, ["Skill artifact cleanup"], ["Traceback"], 30),
    ("skills cleanup run --dry-run", ["skills", "cleanup", "run", "--dry-run"], {0}, ["clean"], ["Traceback"], 30),
    ("skills cleanup purge-trash", ["skills", "cleanup", "purge-trash"], {0}, ["purge"], ["Traceback"], 30),
    # ---- upstream ---------------------------------------------------------
    ("upstream status", ["upstream", "status"], {0}, ["Upstream (RUSIE) status"], ["Traceback"], 30),
    ("upstream backlog", ["upstream", "backlog"], {0}, ["backlog"], ["Traceback"], 60),
    ("upstream config", ["upstream", "config"], {0}, ["upstream"], ["Traceback"], 30),
    ("upstream integrate refusal", ["upstream", "integrate", "--candidate", "cand:feat:hermes-agent:feature:6c5a053ee4c68933a93ea75d210d3d0511388c1a"],
     {0, 1}, ["LIVE", "auto_integrate"], ["Traceback"], 60),
    ("upstream defer", ["upstream", "defer", "cand:nope", "--reason", "audit"], {2},
     ["no candidate"], ["Traceback"], 30),
    # ---- integrity --------------------------------------------------------
    ("integrity status", ["integrity", "status"], {0}, ["Integrity guard"], ["Traceback"], 30),
    ("integrity self-test", ["integrity", "self-test"], {0}, ["PASS"], ["Traceback"], 40),
    ("integrity ledger", ["integrity", "ledger", "--last", "2"], {0}, ["ledger"], ["Traceback"], 30),
    ("integrity cards", ["integrity", "cards"], {0}, ["vmware"], ["Traceback"], 30),
]


def run(argv: list[str], home: Path, timeout: int) -> tuple[int, str]:
    env = {**os.environ, "HERMES_HOME": str(home), "PYTHONPATH": str(REPO)}
    env.pop("HERMES_INTERACTIVE", None)
    try:
        proc = subprocess.run([str(PY), "-m", "hermes_cli.main", *argv], cwd=str(REPO),
                              capture_output=True, text=True, timeout=timeout, env=env)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "<timed out>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="use the live HERMES_HOME instead of a throwaway")
    ap.add_argument("--only", default="", help="substring filter on the case label")
    args = ap.parse_args()

    home = Path(os.environ.get("HERMES_HOME") or Path(os.environ["LOCALAPPDATA"]) / "hermes")
    tmp = None
    if not args.live:
        tmp = Path(tempfile.mkdtemp(prefix="cli-audit-"))
        home = tmp
        try:
            shutil.copytree(Path(os.environ["LOCALAPPDATA"]) / "hermes" / "skills", home / "skills",
                            dirs_exist_ok=True)
        except Exception:
            pass  # long-path names on Windows; a missing catalog only weakens pin/exclude cases
        for name in ("config.yaml",):
            src = Path(os.environ["LOCALAPPDATA"]) / "hermes" / name
            if src.exists():
                shutil.copy2(src, home / name)

    # Warm the runtime once: a cold HERMES_HOME stages dependencies on first use,
    # which is not a CLI defect and would otherwise time out the first case.
    run(["--version"], home, 240)

    failures = []
    try:
        live_home = Path(os.environ.get("LOCALAPPDATA")) / "hermes"
        for label, argv, want_rc, must, must_not, timeout in CASES:
            if args.only and args.only not in label:
                continue
            case_home = live_home if "LIVE" in must else home
            if "LIVE" in must:
                must = [m for m in must if m != "LIVE"]
            rc, out = run(argv, case_home, timeout)
            problems = []
            if rc not in want_rc:
                problems.append(f"exit {rc} (want {sorted(want_rc)})")
            if not out.strip():
                problems.append("no output")
            for needle in must:
                if needle.lower() not in out.lower():
                    problems.append(f"missing {needle!r}")
            for needle in must_not:
                if needle.lower() in out.lower():
                    problems.append(f"contains {needle!r}")
            if "<timed out>" in out:
                problems.append("timed out (probably launched a session)")
            first = next((l for l in out.splitlines() if l.strip()), "")
            status = "PASS" if not problems else "FAIL"
            print(f"[{status}] {label:32} rc={rc:<3} {first[:70]}")
            if problems:
                failures.append((label, problems, out))
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)

    print()
    if failures:
        print(f"{len(failures)} surface(s) failed:")
        for label, problems, out in failures:
            print(f"  - {label}: {'; '.join(problems)}")
            tail = "\n".join(out.strip().splitlines()[-4:])
            print("      " + tail.replace("\n", "\n      "))
        return 1
    print("all surfaces act, confirm and exit as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
