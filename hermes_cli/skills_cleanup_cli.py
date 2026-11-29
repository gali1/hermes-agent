"""``hermes skills cleanup`` — inspect and drive session skill-artifact cleanup.

Sub-actions (see ``hermes_cli/subcommands/skills.py``):

    status [--session ID] [--json]   workspace size, trash size, last cleanup result
    run [--session ID] [--dry-run]   clean the current (or named) session's artifacts now
    restore <session_id>             put a session's trashed artifacts back
    purge-trash                      delete trash older than skills.session_cleanup.trash_ttl_hours
"""

from __future__ import annotations

import json
import sys
from typing import Any


def _human_bytes(value: Any) -> str:
    try:
        size = float(value or 0)
    except (TypeError, ValueError):
        size = 0.0
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _print_status(info: dict[str, Any]) -> None:
    from hermes_cli.colors import Colors, color

    state = "enabled" if info.get("enabled") else "disabled"
    print(color(f"Skill artifact cleanup: {state}", Colors.BOLD))
    print(f"  mode:                 {info.get('mode')}")
    print(f"  workspace:            {info.get('workspace_root')}")
    print(f"  workspace bytes:      {_human_bytes(info.get('workspace_bytes'))}")
    trash = info.get("trash") or {}
    print(f"  trash:                {trash.get('dirs', 0)} dir(s), {_human_bytes(trash.get('bytes'))}"
          f" (ttl {info.get('trash_ttl_hours')}h)")
    print(f"  orphan sweep after:   {info.get('orphan_after_hours')}h")
    print(f"  track outside:        {info.get('track_outside_workspace')}")
    sessions = info.get("sessions") or []
    if sessions:
        print("  sessions:")
        for entry in sessions:
            print(f"    {entry['session']}: {entry['files']} file(s), {_human_bytes(entry['bytes'])}")
    else:
        print("  sessions:             none")
    if not info.get("enabled"):
        print("  note: disabled — set skills.session_cleanup.enabled: true to turn it on.")
    last = info.get("last_cleanup")
    if last:
        print(f"  last cleanup:         {last.get('started_at')} session={last.get('session')} "
              f"status={last.get('status')} moved={last.get('moved')}")
        if last.get("errors"):
            print(f"  last cleanup errors:  {'; '.join(map(str, last['errors']))}")
    scoped = info.get("session")
    if scoped:
        print(f"  session {scoped.get('id')}: kept={scoped.get('kept')} "
              f"tracked={scoped.get('entries')}")
        for item in (scoped.get("tracked") or [])[:20]:
            flag = " (delivered)" if item.get("delivered") else ""
            print(f"    [{item.get('kind')}] {item.get('path')}{flag}")


def _print_run(result: dict[str, Any]) -> None:
    print(f"cleanup {result.get('session') or ''}: {result.get('status')} "
          f"(moved {result.get('moved', 0)})")
    for item in (result.get("skipped") or [])[:20]:
        print(f"  kept {item.get('path')} — {item.get('reason')}")
    if result.get("deferred"):
        print("  deferred: the inline budget ran out; the startup sweep finishes the rest.")
    for err in result.get("errors") or []:
        print(f"  error: {err}", file=sys.stderr)


def skills_cleanup_command(args) -> int:
    """Dispatch ``hermes skills cleanup <action>``. Returns a process exit code."""
    action = getattr(args, "cleanup_action", None) or "status"
    as_json = bool(getattr(args, "json", False))
    try:
        from agent import skill_artifacts
    except Exception as exc:  # health: allow BLE001 -- report the import failure, then exit
        print(f"skill artifact subsystem unavailable: {exc}", file=sys.stderr)
        return 1

    session = getattr(args, "session", None) or getattr(args, "session_id", None)

    if action == "status":
        info = skill_artifacts.status(session_id=session)
        if as_json:
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            _print_status(info)
        return 0

    if action == "run":
        target = session or skill_artifacts.current_session_id()
        if not target:
            print("No session to clean: pass --session <id> (no HERMES_SESSION_ID in this shell).",
                  file=sys.stderr)
            return 2
        result = skill_artifacts.cleanup_session(
            target, reason="cli", dry_run=bool(getattr(args, "dry_run", False)))
        if as_json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            _print_run(result)
        return 0 if result.get("status") not in ("error",) else 1

    if action == "restore":
        sid = getattr(args, "session_id", None) or session
        if not sid:
            print("restore needs a session id: hermes skills cleanup restore <session_id>",
                  file=sys.stderr)
            return 2
        result = skill_artifacts.restore_session(sid)
        if as_json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"restored {result.get('restored', 0)} item(s) for {result.get('session')}")
            for item in (result.get("skipped") or [])[:20]:
                print(f"  skipped {item.get('path')} — {item.get('reason')}")
            for err in result.get("errors") or []:
                print(f"  error: {err}", file=sys.stderr)
        return 0 if result.get("status") != "error" else 1

    if action == "purge-trash":
        result = skill_artifacts.purge_trash()
        if as_json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"purged {result.get('removed', 0)} trash dir(s), "
                  f"{_human_bytes(result.get('bytes'))} freed")
            for err in result.get("errors") or []:
                print(f"  error: {err}", file=sys.stderr)
        return 0

    print(f"Unknown cleanup action: {action}", file=sys.stderr)
    return 2
