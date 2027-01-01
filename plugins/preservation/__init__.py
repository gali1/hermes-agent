"""Preservation plugin: hook registration only. Capture logic lives in store.py (no LLM, no tools, no prompt text)."""
from __future__ import annotations

import json
import os
import re
import shlex
import time

try:
    from .store import Store, trim_memory
except ImportError:  # plain-module load
    from store import Store, trim_memory  # type: ignore

_PATHY = ("path", "file_path", "filepath", "source", "src", "destination", "dest", "dst", "old_path", "new_path",
          "from", "to", "target", "directory")
_V4A = re.compile(r"^\*\*\* (?:Update|Add|Delete) File:\s*(.+?)\s*$|^\*\*\* Move to:\s*(.+?)\s*$", re.M)
_DESTRUCTIVE = re.compile(r"(?:^|[;&|(\s])(?:rm|rmdir|mv|shred|truncate|rsync|chmod|chown|unlink|git\s+(?:clean|checkout|reset|restore))\b|find\b.*-delete")
_PENDING: dict = {}
_STORE: Store | None = None


def load_hook_busy() -> int:
    return 8000


def _store() -> Store:
    global _STORE
    if _STORE is None:
        _STORE = Store(busy_ms=load_hook_busy())
    return _STORE


def _cwd(args) -> str:
    return os.path.abspath(os.path.expanduser(args.get("workdir") or args.get("cwd") or os.environ.get("TERMINAL_CWD") or os.getcwd()))


def _abs(p, base) -> str:
    p = os.path.expanduser(str(p))
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(base, p))


def _affected(tool, args):
    """-> (explicit file paths, context dirs scanned shallowly, tree paths scanned recursively)."""
    args = args if isinstance(args, dict) else {}
    base = _cwd(args)
    explicit = []
    for k in _PATHY:
        v = args.get(k)
        if isinstance(v, str) and v:
            explicit.append(_abs(v, base))
    if isinstance(args.get("patch"), str):
        for a, b in _V4A.findall(args["patch"]):
            explicit.append(_abs(a or b, base))
    ctx, tree = [], []
    if tool in ("terminal", "execute_code") or "command" in args:
        ctx.append(base)
        cmd = args.get("command") or ""
        try:
            toks = shlex.split(cmd, comments=False, posix=True)
        except ValueError:
            toks = cmd.split()
        for t in toks:
            t = t.strip("\"';&|<>()")
            if not t or t.startswith("-") or t.startswith("$"):
                continue
            if "/" in t or t.startswith("~") or t.startswith("."):
                p = _abs(t, base)
                if os.path.isdir(p):
                    (tree if _DESTRUCTIVE.search(cmd) else ctx).append(p)
                elif os.path.lexists(p) or os.path.isdir(os.path.dirname(p)):
                    explicit.append(p)
                    ctx.append(os.path.dirname(p))
            elif os.path.lexists(_abs(t, base)):
                p = _abs(t, base)
                (tree if os.path.isdir(p) and _DESTRUCTIVE.search(cmd) else ctx if os.path.isdir(p) else explicit).append(p)
    return list(dict.fromkeys(explicit)), list(dict.fromkeys(ctx)), list(dict.fromkeys(tree))


def _relevant(s: Store, tool, args):
    if tool in s.cfg["tools"]:
        return True
    return bool(re.search(r"write|edit|move|delete|rename|mkdir|patch|create|remove", tool or "")) and isinstance(args, dict)


def _run(s: Store, tool, args, phase, op, task):
    explicit, ctx, tree = _affected(tool, args)
    budget = time.monotonic() + float(s.cfg["scan_budget_s"])
    limit = int(s.cfg["hook_max_file_mb"]) << 20
    scopes = [(p, False) for p in explicit] + [(p, False) for p in ctx] + [(p, True) for p in tree]
    try:
        s.capture(scopes, op_id=op, phase=phase, deadline=budget, hook_limit=limit, max_entries=int(s.cfg["hook_max_entries"]), essential=explicit, task=task, source="hook:" + str(tool))
    except TimeoutError as e:  # scan budget only bounds context; explicit paths are captured first
        s.log_error(f"context capture: {e}")
    trim_memory()
    return explicit


def before(tool_name="", args=None, tool_call_id="", task_id="", **kw):
    s = None
    try:
        s = _store()
        if not _relevant(s, tool_name, args):
            return None
        op = tool_call_id or f"{task_id}-{time.time_ns()}"
        _PENDING[op] = (tool_name, time.time())
        for k in [k for k, v in _PENDING.items() if time.time() - v[1] > 3600]:
            _PENDING.pop(k, None)
        _run(s, tool_name, args, "before", op, None)
    except Exception as e:  # fail-open is the hook default, so block explicitly
        if s is not None:
            s.log_error(f"pre-change record failed for {tool_name}: {e}")
        if s is None or s.cfg["block_on_error"]:
            return {"action": "block", "message": f"preservation: could not save pre-change record ({type(e).__name__}: {e}). Free disk space or fix permissions, then retry."}
    return None


def after(tool_name="", args=None, result=None, tool_call_id="", task_id="", status=None, **kw):
    try:
        s = _store()
        if not _relevant(s, tool_name, args):
            return None
        op = tool_call_id or f"{task_id}-{time.time_ns()}"
        known = _PENDING.pop(op, None)
        explicit = _run(s, tool_name, args, "after", op, kw.get("task") or None)
        s.close_op(op)
        code = None
        if tool_name == "terminal":
            try:
                code = json.loads(result).get("exit_code") if isinstance(result, str) else (result or {}).get("exit_code")
            except Exception:
                code = None
        ok = (status == "ok" and code in (None, 0)) if code is not None or status else None
        if ok is not None and tool_name == "terminal":
            cmd = (args or {}).get("command", "")
            runnable = re.search(r"(?:^|[;&|]\s*|python3?\s+|bash\s+|sh\s+|node\s+|pytest\s+)", cmd)
            for p in explicit:
                if os.path.isfile(p) and runnable and (p in cmd or os.path.basename(p) in cmd):
                    s.record_result(p, "passed" if ok else "failed", cmd[:300], op)
    except Exception as e:
        try:
            _store().log_error(f"post-change record failed for {tool_name}: {e}")
        except Exception:
            pass
    return None


def register(ctx) -> None:
    ctx.register_hook("pre_tool_call", before)
    ctx.register_hook("post_tool_call", after)
    try:
        from . import cli as _cli
    except ImportError:  # plain-module load
        import cli as _cli  # type: ignore
    ctx.register_cli_command(
        name="archive",
        help="Preservation archive: structure backup + file-content archive (status, search, restore, watch)",
        description="Read-only, zero-LLM archive of file/folder structure and file contents (opt-in plugin).",
        setup_fn=_cli.register_cli,
        handler_fn=_cli.dispatch,
    )
