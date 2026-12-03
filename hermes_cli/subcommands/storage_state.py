"""``branch`` / ``branches`` / ``restore`` subcommand parsers for agent state.

The command bodies live in :mod:`hermes_state_branch`; this module only wires
argparse and prints one JSON object per invocation so callers can parse it.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from hermes_state_branch import (
    BranchError,
    create_branch,
    delete_snapshot,  # noqa: F401  (re-exported for callers that import the CLI module)
    list_branches,
    restore_branch,
    snapshot_for_subagent,  # noqa: F401
)

__all__ = ["build_state_parser"]


def _print_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    sys.stdout.flush()


def _home() -> Path:
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home())


def _state_path(home: Path) -> Path:
    return home / "state.db"


def _fail(exc: BaseException, **extra: Any) -> int:
    payload: dict[str, Any] = {
        "ok": False,
        "error": str(exc),
        "error_type": type(exc).__name__,
    }
    payload.update(extra)
    _print_json(payload)
    return 1


def cmd_branch(args: argparse.Namespace) -> int:
    home = _home()
    state = _state_path(home)
    if not state.is_file():
        return _fail(BranchError(f"live state db not found: {str(state)!r}"), name=args.name)
    conn = None
    try:
        conn = sqlite3.connect(str(state), timeout=30.0)
        record = create_branch(conn, home, args.name, note=getattr(args, "note", "") or "")
    except (BranchError, sqlite3.Error, OSError) as exc:
        return _fail(exc, name=args.name)
    finally:
        if conn is not None:
            conn.close()
    _print_json({"ok": True, "branch": record})
    return 0


def cmd_branches(args: argparse.Namespace) -> int:
    home = _home()
    try:
        records = list_branches(home)
    except (BranchError, OSError) as exc:
        return _fail(exc)
    _print_json({"ok": True, "branches": records})
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    home = _home()
    state = _state_path(home)
    if not getattr(args, "yes", False):
        return _fail(
            BranchError(
                "refusing to restore without --yes: this replaces the live state.db "
                "(a safety copy is kept in the branches directory)"
            ),
            name=args.name,
        )
    try:
        safety = restore_branch(home, args.name, state, stop_writers=None)
    except (BranchError, sqlite3.Error, OSError) as exc:
        return _fail(exc, name=args.name)
    _print_json(
        {
            "ok": True,
            "name": args.name,
            "state_db": str(state),
            "safety_copy": safety,
        }
    )
    return 0


def build_state_parser(subparsers) -> None:
    """Attach ``branch``, ``branches`` and ``restore`` to ``subparsers``."""
    branch_parser = subparsers.add_parser(
        "branch",
        help="Snapshot the live agent state.db as a named branch",
        description="Copy the live state database into <hermes-home>/branches/<name>.db "
        "with VACUUM INTO and record it in the branch index. Refuses to overwrite "
        "an existing branch.",
    )
    branch_parser.add_argument("name", help="Branch name (letters, digits, '-' and '_')")
    branch_parser.add_argument("--note", default="", help="Free-form note stored with the branch")
    branch_parser.set_defaults(func=cmd_branch)

    branches_parser = subparsers.add_parser(
        "branches",
        help="List agent-state branches",
        description="Print the branch index (<hermes-home>/branches/index.json) as JSON.",
    )
    branches_parser.set_defaults(func=cmd_branches)

    restore_parser = subparsers.add_parser(
        "restore",
        help="Restore the live agent state.db from a branch",
        description="Verify a branch, take a pre-restore safety copy with VACUUM INTO, "
        "then atomically replace the live state.db. Requires --yes.",
    )
    restore_parser.add_argument("name", help="Branch name to restore")
    restore_parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm replacing the live state.db (a safety copy is kept)",
    )
    restore_parser.set_defaults(func=cmd_restore)
