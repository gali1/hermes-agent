"""Per-session skill workspace, artifact manifest, and true-session-end cleanup.

Why this exists: skills leave scratch files behind because nothing records what they create.
This module gives every session a workspace (``<HERMES_HOME>/skill-workspace/<session_id>``,
exposed to skills as ``${HERMES_SKILL_OUTPUT_DIR}`` / ``HERMES_SKILL_OUTPUT_DIR``), records the
files Hermes's own tools create while a skill is active, and moves them to a recoverable trash
when the session *truly* ends (``on_session_finalize`` / ``on_session_reset`` / the startup orphan
sweep — never the per-turn ``on_session_end``).

Safety rules (every one is enforced in :func:`cleanup_session`):

* only files Hermes created in this session (``pre_existed: false`` verified by a stat before the
  write) are candidates;
* a candidate is skipped when its SHA-256 no longer matches, when it was delivered or marked
  ``keep``, when it is git-tracked/staged, when it lives under a protected root or a skills
  directory, or when its real path differs from the recorded path (symlink / ``..`` escape);
* nothing here ever raises into the caller, and inline work is bounded — overflow is deferred to
  the startup sweep.

Everything is a no-op with ``skills.session_cleanup.enabled: false`` (the default): no directory,
manifest, trash or status file is created.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterable, Mapping
from datetime import UTC

logger = logging.getLogger(__name__)

ENV_VAR = "HERMES_SKILL_OUTPUT_DIR"
MANIFEST_NAME = "manifest.jsonl"
KEEP_MARKER = "keep-artifacts"
TRASH_DIRNAME = ".trash"
LAST_RUN_NAME = ".last-cleanup.json"

# Defaults mirror ``hermes_cli.config_defaults``; duplicated so an older config file (or a
# config read failure) still yields the documented behaviour.
DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "mode": "trash",
    "trash_ttl_hours": 24,
    "orphan_after_hours": 12,
    "track_outside_workspace": True,
    "protected_paths": [],
}

# Inline budget per session (directive A.3.7): whatever does not fit is left for the sweep.
CLEANUP_BUDGET_S = 2.0
_RESTORE_FLUSH_EVERY = 20
_HASH_CHUNK = 1 << 20
_GIT_TIMEOUT_S = 1.5
_MAX_STATUS_FILES = 5000

# Explicit session override (tests, and callers that know the session).  Never authoritative
# over the gateway ContextVar: ``current_session_id`` consults that first.
_session_override: ContextVar[str | None] = ContextVar("hermes_skill_artifacts_session", default=None)

_live_sessions: set[str] = set()
_active_skills: dict[str, dict[str, float]] = {}
_keep_all = False
_lock = threading.RLock()
_sweep_started = False
_config_cache: dict[tuple[str, int, int], dict[str, Any]] = {}

# Writing outside the workspace is refused for these roots even if a caller asks: the user's
# own folders and every skills directory are never cleanup targets.
_DEFAULT_PROTECTED_SUBDIRS = ("Documents", "Desktop", "Downloads")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def _hermes_home() -> Path:
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home())


def _config_signature() -> tuple[str, int, int]:
    home = _hermes_home()
    path = home / "config.yaml"
    try:
        stat = path.stat()
        return str(home), stat.st_mtime_ns, stat.st_size
    except OSError:
        return str(home), 0, 0


def load_cleanup_config() -> dict[str, Any]:
    """``skills.session_cleanup`` merged over :data:`DEFAULTS` (never raises)."""
    try:
        key = _config_signature()
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        return dict(DEFAULTS)
    with _lock:
        cached = _config_cache.get(key)
    if cached is not None:
        return dict(cached)
    section: Mapping[str, Any] = {}
    try:
        from hermes_cli.config import read_raw_config_readonly

        raw = read_raw_config_readonly() or {}
        skills = raw.get("skills") if isinstance(raw, Mapping) else None
        candidate = skills.get("session_cleanup") if isinstance(skills, Mapping) else None
        if isinstance(candidate, Mapping):
            section = candidate
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("Could not read skills.session_cleanup config", exc_info=True)
    merged = dict(DEFAULTS)
    for name, default in DEFAULTS.items():
        if name in section:
            value = section[name]
            if isinstance(default, bool):
                merged[name] = bool(value)
            elif isinstance(default, int):
                try:
                    merged[name] = int(value)
                except (TypeError, ValueError):
                    merged[name] = default
            elif isinstance(default, list):
                merged[name] = list(value) if isinstance(value, (list, tuple)) else default
            else:
                merged[name] = value
    if merged["mode"] not in ("trash", "delete"):
        merged["mode"] = "trash"
    with _lock:
        if len(_config_cache) > 8:
            _config_cache.clear()
        _config_cache[key] = merged
    return dict(merged)


def cleanup_enabled() -> bool:
    try:
        return bool(load_cleanup_config().get("enabled"))
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        return False


def reset_cache() -> None:
    """Drop memoized config and session state (tests, profile switches)."""
    with _lock:
        _config_cache.clear()
        _active_skills.clear()
        _live_sessions.clear()


# ---------------------------------------------------------------------------
# Session / workspace resolution
# ---------------------------------------------------------------------------
def _sanitize_session(session_id: Any) -> str:
    """A directory-safe session component: no separators, no ``..``, no absolute paths."""
    raw = str(session_id or "").strip()
    if not raw:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).lstrip(".")
    if not cleaned or cleaned in (".", ".."):
        return ""
    return cleaned[:128]


def current_session_id() -> str | None:
    """The live session id: explicit override, then the gateway ContextVar, then ``os.environ``."""
    override = _session_override.get()
    if override:
        return str(override)
    try:
        from gateway.session_context import get_session_env

        value = get_session_env("HERMES_SESSION_ID", "")
        if value:
            return str(value)
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact step failed", exc_info=True)
    value = os.environ.get("HERMES_SESSION_ID") or ""
    return str(value) or None


@contextmanager
def session_scope(session_id: str | None):
    """Bind *session_id* for the current context (tests, background workers)."""
    token = _session_override.set(str(session_id) if session_id else None)
    try:
        yield
    finally:
        _session_override.reset(token)


def workspace_root() -> Path:
    return _hermes_home() / "skill-workspace"


def workspace_for_session(session_id: Any) -> Path | None:
    sid = _sanitize_session(session_id)
    if not sid:
        return None
    return workspace_root() / sid


def skill_output_dir(session_id: Any = None) -> str:
    """Value for ``${HERMES_SKILL_OUTPUT_DIR}`` — empty when there is no session to scope it to.

    Exposed whether or not cleanup is enabled: the token is a workspace location, not a switch
    (with cleanup off the files simply stay put, exactly like today).
    """
    sid = session_id if session_id else current_session_id()
    ws = workspace_for_session(sid)
    return str(ws) if ws is not None else ""


def child_env_output_dir() -> str:
    """``HERMES_SKILL_OUTPUT_DIR`` for a child process spawned by the current turn."""
    try:
        return skill_output_dir()
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        return ""


def manifest_path(session_id: Any) -> Path | None:
    ws = workspace_for_session(session_id)
    return ws / MANIFEST_NAME if ws is not None else None


def mark_session_started(session_id: Any = None) -> None:
    """Remember that this session is live so the orphan sweep never touches it."""
    if not cleanup_enabled():
        return
    sid = _sanitize_session(session_id if session_id else current_session_id())
    if not sid:
        return
    with _lock:
        _live_sessions.add(sid)


def mark_skill_active(skill: str, session_id: Any = None) -> None:
    """Record that a skill is active in this session (manifest tracking gate)."""
    if not cleanup_enabled():
        return
    name = str(skill or "").strip()
    sid = _sanitize_session(session_id if session_id else current_session_id())
    if not name or not sid:
        return
    with _lock:
        _active_skills.setdefault(sid, {})[name] = time.time()


def active_skills(session_id: Any = None) -> list[str]:
    sid = _sanitize_session(session_id if session_id else current_session_id())
    if not sid:
        return []
    with _lock:
        return sorted(_active_skills.get(sid, {}))


def note_skill_activity(skill: str, session_id: Any = None) -> None:
    """One call from the skill-load path: mark the skill active, the session live, and sweep
    orphaned workspaces once per process (all no-ops unless cleanup is enabled)."""
    try:
        mark_skill_active(skill, session_id=session_id)
        mark_session_started(session_id)
        maybe_sweep_on_startup()
    except Exception:  # health: allow BLE001 -- tracking must never break a skill load
        logger.debug("skill artifact activity note failed", exc_info=True)


def _current_skill(session_id: str) -> str:
    with _lock:
        skills = _active_skills.get(session_id) or {}
    if not skills:
        return ""
    return max(skills.items(), key=lambda item: item[1])[0]


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(UTC).isoformat()


def _sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()


def _file_size(path: Path | str) -> int:
    try:
        return int(os.path.getsize(path))
    except OSError:
        return 0


def _normalize(path: Path | str) -> str:
    """Absolute, ``..``-folded path — the spelling recorded in the manifest."""
    try:
        return os.path.abspath(os.path.expanduser(str(path)))
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        return ""


def _has_symlink_component(path: str) -> bool:
    """True when any component of *path* is a symlink (a ``..``/symlink escape vector)."""
    try:
        current = Path(path)
        parts = list(current.parts)
        probe = Path(parts[0]) if parts else Path("/")
        for part in parts[1:]:
            probe = probe / part
            if os.path.islink(probe):
                return True
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        return True
    return False


def _within(path: str, root: Path | str) -> bool:
    """Containment test on real paths (so a Windows 8.3 short spelling still matches)."""
    try:
        path_n = os.path.normcase(os.path.realpath(os.path.abspath(path)))
        root_n = os.path.normcase(os.path.realpath(os.path.abspath(str(root))))
        return path_n == root_n or path_n.startswith(root_n + os.sep)
    except Exception:  # health: allow BLE001 -- an unresolvable path is "not within" (fail closed)
        return False


def read_manifest(session_id: Any) -> dict[str, dict[str, Any]]:
    """Manifest entries for *session_id*, last-write-wins per path (never raises)."""
    path = manifest_path(session_id)
    entries: dict[str, dict[str, Any]] = {}
    if path is None:
        return entries
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(entry, dict):
                    continue
                recorded = str(entry.get("path") or "")
                if not recorded:
                    continue
                previous = entries.get(recorded, {})
                merged = {**previous, **entry}
                # A delivered/kept flag is sticky: a later size/sha refresh must not clear it.
                if previous.get("delivered"):
                    merged["delivered"] = True
                if previous.get("keep"):
                    merged["keep"] = True
                entries[recorded] = merged
    except FileNotFoundError:
        return entries
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("Could not read skill artifact manifest %s", path, exc_info=True)
    return entries


def _append_entry(session_id: Any, entry: Mapping[str, Any]) -> None:
    """Append one manifest line (creates the workspace lazily). Never raises."""
    path = manifest_path(session_id)
    if path is None or not entry.get("path"):
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(dict(entry), ensure_ascii=False, sort_keys=True)
        with _lock, open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("Could not append to skill artifact manifest %s", path, exc_info=True)


def _record_entry(session_id: str, path: str, *, skill: str, pre_existed: bool,
                  kind: str = "file") -> dict[str, Any] | None:
    if not path:
        return None
    entry = {
        "path": path,
        "session": session_id,
        "skill": skill,
        "created_at": _now_iso(),
        "size": _file_size(path) if kind == "file" else 0,
        "sha256": _sha256_file(path) if kind == "file" else "",
        "pre_existed": bool(pre_existed),
        "kind": kind,
    }
    _append_entry(session_id, entry)
    return entry


# ---------------------------------------------------------------------------
# Tracking file creation
# ---------------------------------------------------------------------------
def _missing_ancestors(path: str, stop: Path | None = None) -> list[str]:
    """Directories that would have to be created for *path* (deepest last)."""
    missing: list[str] = []
    try:
        parent = os.path.dirname(path)
        while parent and parent not in ("/", "") and not os.path.isdir(parent):
            missing.append(parent)
            next_parent = os.path.dirname(parent)
            if next_parent == parent:
                break
            parent = next_parent
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        return []
    missing.reverse()
    return missing


def begin_write(path: Any, *, session_id: Any = None) -> dict[str, Any] | None:
    """Pre-write snapshot for :func:`record_write`; ``None`` when tracking is off.

    Called by ``write_file`` / ``patch`` before they touch the filesystem so ``pre_existed`` is a
    real stat, not a guess made after the write.
    """
    try:
        if not cleanup_enabled():
            return None
        sid = _sanitize_session(session_id if session_id else current_session_id())
        if not sid:
            return None
        return _begin_write_impl(path, sid)
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact begin_write failed", exc_info=True)
        return None


def _begin_write_impl(path: Any, sid: str) -> dict[str, Any] | None:
    if not sid:
        return None
    resolved = _normalize(path)
    if not resolved:
        return None
    return {
        "session": sid,
        "path": resolved,
        "pre_existed": os.path.lexists(resolved),
        "created_dirs": _missing_ancestors(resolved),
        "skill": _current_skill(sid),
    }


def record_write(handle: Mapping[str, Any] | None, path: Any = None) -> dict[str, Any] | None:
    """Record a successful write described by a :func:`begin_write` handle."""
    try:
        if not handle or not cleanup_enabled():
            return None
        sid = str(handle.get("session") or "")
        if not sid:
            return None
        resolved = _normalize(path) if path else str(handle.get("path") or "")
        if not resolved or not os.path.isfile(resolved):
            return None
        if handle.get("pre_existed"):
            return None
        skill = str(handle.get("skill") or _current_skill(sid))
        entry = _record_entry(sid, resolved, skill=skill, pre_existed=False)
        for directory in handle.get("created_dirs") or []:
            if os.path.isdir(directory):
                _record_entry(sid, str(directory), skill=skill, pre_existed=False, kind="dir")
        return entry
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact record_write failed", exc_info=True)
        return None


def record_created_file(path: Any, *, session_id: Any = None, skill: str | None = None,
                        pre_existed: bool = False, kind: str = "file") -> dict[str, Any] | None:
    """Record *path* as created by Hermes while a skill was active (below-workspace scans)."""
    try:
        if not cleanup_enabled():
            return None
        sid = _sanitize_session(session_id if session_id else current_session_id())
        if not sid:
            return None
        resolved = _normalize(path)
        if not resolved:
            return None
        cfg = load_cleanup_config()
        inside = _within(resolved, workspace_for_session(sid) or workspace_root())
        if not inside and not cfg.get("track_outside_workspace", True):
            return None
        if kind == "file" and not os.path.isfile(resolved):
            return None
        if kind == "dir" and not os.path.isdir(resolved):
            return None
        existing = read_manifest(sid)
        if resolved in existing:
            return existing[resolved]
        return _record_entry(sid, resolved, skill=skill or _current_skill(sid),
                             pre_existed=pre_existed, kind=kind)
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact record_created_file failed", exc_info=True)
        return None


def record_delivered(paths: Iterable[Any], *, session_id: Any = None) -> int:
    """Mark artifacts delivered to the user so cleanup can never remove them."""
    try:
        if not cleanup_enabled():
            return 0
        sid = _sanitize_session(session_id if session_id else current_session_id())
        if not sid:
            return 0
        existing = read_manifest(sid)
        marked = 0
        for raw in paths or ():
            resolved = _normalize(raw)
            if not resolved:
                continue
            entry = existing.get(resolved) or {
                "path": resolved, "session": sid, "skill": _current_skill(sid),
                "created_at": _now_iso(), "size": _file_size(resolved),
                "sha256": _sha256_file(resolved), "pre_existed": False, "kind": "file",
            }
            _append_entry(sid, {**entry, "path": resolved, "delivered": True})
            marked += 1
        return marked
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact record_delivered failed", exc_info=True)
        return 0


def mark_keep(session_id: Any = None) -> str | None:
    """``/keep-artifacts``: keep everything this session created."""
    try:
        if not cleanup_enabled():
            return None
        sid = _sanitize_session(session_id if session_id else current_session_id())
        ws = workspace_for_session(sid)
        if ws is None:
            return None
        ws.mkdir(parents=True, exist_ok=True)
        marker = ws / KEEP_MARKER
        marker.write_text(_now_iso() + "\n", encoding="utf-8")
        return str(marker)
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact mark_keep failed", exc_info=True)
        return None


def session_kept(session_id: Any) -> bool:
    ws = workspace_for_session(session_id)
    try:
        return bool(ws and (ws / KEEP_MARKER).exists())
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        return False


def set_keep_all(enabled: bool = True) -> None:
    """``--keep-skill-artifacts``: never clean this process's sessions."""
    global _keep_all
    _keep_all = bool(enabled)


def keep_all_enabled() -> bool:
    return bool(_keep_all)


# ---------------------------------------------------------------------------
# Workspace / directory snapshots (terminal + execute_code outputs)
# ---------------------------------------------------------------------------
def snapshot_dir(path: Any, *, limit: int = 1000) -> dict[str, tuple[int, float]]:
    """Cheap before/after listing of one directory: ``{name: (size, mtime)}``."""
    snapshot: dict[str, tuple[int, float]] = {}
    try:
        with os.scandir(str(path)) as entries:
            for index, entry in enumerate(entries):
                if index >= limit:
                    break
                try:
                    stat = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                snapshot[entry.name] = (int(stat.st_size), float(stat.st_mtime))
    except OSError:
        return {}
    return snapshot


def snapshot_paths(paths: Iterable[Any]) -> dict[str, dict[str, tuple[int, float]]]:
    return {str(p): snapshot_dir(p) for p in paths if p}


def record_new_in_dirs(before: Mapping[str, Mapping[str, tuple[int, float]]],
                       *, session_id: Any = None) -> list[str]:
    """Record files that appeared in the snapshotted directories since *before*."""
    created: list[str] = []
    try:
        if not cleanup_enabled():
            return created
        sid = _sanitize_session(session_id if session_id else current_session_id())
        if not sid:
            return created
        for directory, old in (before or {}).items():
            for name, (size, mtime) in snapshot_dir(directory).items():
                previous = old.get(name)
                if previous is not None and previous[0] == size:
                    continue
                full = os.path.join(directory, name)
                if not os.path.isfile(full) or os.path.islink(full):
                    continue
                if record_created_file(full, session_id=sid):
                    created.append(full)
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact dir-diff failed", exc_info=True)
    return created


def begin_process_output_snapshot(extra_paths: Iterable[Any] = (),
                                  *, session_id: Any = None) -> dict[str, Any] | None:
    """Before/after listing for a terminal/execute_code call (``None`` when tracking is off)."""
    try:
        if not cleanup_enabled():
            return None
        sid = _sanitize_session(session_id if session_id else current_session_id())
        if not sid:
            return None
        if not load_cleanup_config().get("track_outside_workspace", True):
            return None
        with _lock:
            active = bool(_active_skills.get(sid))
        if not active:
            return None
        dirs: list[str] = []
        try:
            dirs.append(os.getcwd())
        except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
            logger.debug("skill artifact step failed", exc_info=True)
        for candidate in extra_paths or ():
            try:
                path = _normalize(candidate)
                if path and os.path.isdir(path):
                    dirs.append(path)
            except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
                continue
        seen: set[str] = set()
        unique = [d for d in dirs if not (os.path.normcase(d) in seen or seen.add(os.path.normcase(d)))]
        return {"session": sid, "dirs": snapshot_paths(unique[:6])}
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact snapshot failed", exc_info=True)
        return None


def end_process_output_snapshot(snapshot: Mapping[str, Any] | None) -> list[str]:
    """Record files that appeared since :func:`begin_process_output_snapshot`."""
    try:
        if not snapshot:
            return []
        created = record_new_in_dirs(snapshot.get("dirs") or {}, session_id=snapshot.get("session"))
        scan_workspace(snapshot.get("session"))
        return created
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact snapshot close failed", exc_info=True)
        return []


_PATH_TOKEN_RE = re.compile(r"""(?:(?<=\s)|^)((?:/|[A-Za-z]:[\\/])[^\s'";|&)]+)""")


def command_scan_dirs(command: str, cwd: Any = None, *, limit: int = 4) -> list[str]:
    """Directories named in *command* that Hermes may write into outside the workspace.

    Only temp-tree paths are polled (``/tmp`` and the process temp dir): a command's own cwd is
    always included by the caller, and guessing at project directories would be exactly the
    name-pattern cleanup the directive forbids.
    """
    dirs: list[str] = []
    try:
        temp_root = os.path.normcase(os.path.abspath(tempfile.gettempdir()))
        for token in _PATH_TOKEN_RE.findall(str(command or ""))[:40]:
            try:
                parent = os.path.dirname(os.path.abspath(os.path.expanduser(token)))
            except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
                continue
            norm = os.path.normcase(parent)
            if not (norm == temp_root or norm.startswith(temp_root + os.sep)
                    or norm.startswith(os.path.normcase("/tmp"))):
                continue
            if os.path.isdir(parent) and parent not in dirs:
                dirs.append(parent)
            if len(dirs) >= limit:
                break
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        return dirs
    return dirs


def scan_workspace(session_id: Any = None) -> int:
    """Record every file currently in the session workspace that the manifest lacks."""
    try:
        if not cleanup_enabled():
            return 0
        sid = _sanitize_session(session_id if session_id else current_session_id())
        ws = workspace_for_session(sid)
        if ws is None or not ws.is_dir():
            return 0
        known = read_manifest(sid)
        added = 0
        for dirpath, dirnames, filenames in os.walk(ws, followlinks=False):
            dirnames[:] = [d for d in dirnames if d not in (TRASH_DIRNAME,)]
            for name in filenames:
                if name in (MANIFEST_NAME, KEEP_MARKER):
                    continue
                full = _normalize(os.path.join(dirpath, name))
                if not full or full in known:
                    continue
                if record_created_file(full, session_id=sid):
                    added += 1
        return added
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact workspace scan failed", exc_info=True)
        return 0


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------
def _protected_roots(cfg: Mapping[str, Any]) -> list[Path]:
    roots: list[Path] = []
    try:
        home = Path.home()
        roots.extend(home / name for name in _DEFAULT_PROTECTED_SUBDIRS)
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact step failed", exc_info=True)
    for raw in cfg.get("protected_paths") or ():
        try:
            roots.append(Path(os.path.expanduser(str(raw))))
        except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
            continue
    # Every skills directory, wherever it lives.
    try:
        from tools.skills_tool import _skill_search_dirs

        roots_in = _skill_search_dirs()
        for _tier, directory in (roots_in[0] if isinstance(roots_in, tuple) else roots_in) or ():
            roots.append(Path(directory))
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact step failed", exc_info=True)
    home = _hermes_home()
    roots.extend([home / "skills", home / "optional-skills", home / "skill-workspace" / TRASH_DIRNAME])
    try:
        from hermes_cli._startup_fast import project_root_str

        root = Path(project_root_str())
        roots.extend([root / "skills", root / "optional-skills"])
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact step failed", exc_info=True)
    try:
        from agent.skill_preprocessing import load_skills_config

        skills_cfg = load_skills_config() or {}
        for key in ("create_dir", "external_dirs"):
            value = skills_cfg.get(key)
            if isinstance(value, str):
                value = [value]
            for item in value or ():
                if str(item).strip():
                    roots.append(Path(os.path.expanduser(str(item))))
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("skill artifact step failed", exc_info=True)
    return roots


def _git_refusal(path: str) -> str | None:
    """``"git-tracked"`` when *path* is tracked/staged in its work tree."""
    directory = os.path.dirname(path)
    try:
        top = subprocess.run(
            ["git", "-C", directory, "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=_GIT_TIMEOUT_S, check=False,
        )
        if top.returncode != 0:
            return None
        top_path = (top.stdout or "").strip()
        if not top_path:
            return None
        rel = os.path.relpath(path, top_path)
        tracked = subprocess.run(
            ["git", "-C", top_path, "ls-files", "--error-unmatch", "--", rel],
            capture_output=True, text=True, timeout=_GIT_TIMEOUT_S, check=False,
        )
        return "git-tracked" if tracked.returncode == 0 else None
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        return None


def _external_refusal(path: str, cfg: Mapping[str, Any]) -> str | None:
    """Why *path* must not be removed, or ``None`` when it is a legal cleanup target."""
    if not path or not os.path.isabs(path):
        return "not-absolute"
    if os.path.islink(path):
        return "symlink"
    # Structural symlink check, not a ``realpath`` string compare: on Windows a shell can hand
    # back an 8.3 short spelling (C:\Users\GADAFI~1\...) whose realpath is the long form, which
    # would read as an "escape" and silently keep every tracked file.
    if _has_symlink_component(path):
        return "symlink-escape"
    home = _hermes_home()
    if _within(path, home):
        return "hermes-home"
    for root in _protected_roots(cfg):
        if _within(path, root):
            return "protected-path"
    return _git_refusal(path)


def _move_to(src: str, dest: Path, *, verify_sha: str | None = None) -> None:
    """Move *src* to *dest*: ``os.replace`` (same filesystem), else copy + verify + unlink."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if os.path.isdir(src) and not os.path.islink(src):
        try:
            os.replace(src, dest)
            return
        except OSError:
            shutil.move(src, str(dest))
            return
    try:
        os.replace(src, dest)
        return
    except OSError:
        pass
    shutil.copy2(src, dest)
    if verify_sha is not None:
        moved_hash = _sha256_file(dest)
        if verify_sha and moved_hash != verify_sha:
            try:
                os.unlink(dest)
            except OSError:
                pass
            raise OSError("hash mismatch after copy")
    os.unlink(src)


def _new_trash_dir(session_id: str, now: float | None = None) -> Path:
    """A per-run trash path (NOT created here: an empty cleanup must not litter the trash)."""
    stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime(now if now is not None else time.time()))
    base = workspace_root() / TRASH_DIRNAME
    candidate = base / f"{stamp}-{session_id}"
    suffix = 1
    while candidate.exists():
        suffix += 1
        candidate = base / f"{stamp}-{session_id}-{suffix}"
    return candidate


def _write_restore_map(trash_dir: Path, session_id: str, items: Mapping[str, str]) -> None:
    payload = {"session": session_id, "created_at": _now_iso(), "items": dict(items)}
    try:
        target = trash_dir / "restore.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, target)
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("Could not write restore map %s", trash_dir, exc_info=True)


def _record_run(result: Mapping[str, Any]) -> None:
    """Append to ``.last-cleanup.json`` so ``hermes skills cleanup status`` can report it."""
    try:
        root = workspace_root()
        root.mkdir(parents=True, exist_ok=True)
        path = root / LAST_RUN_NAME
        runs: list[Any] = []
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    runs = loaded
            except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
                runs = []
        runs.append(dict(result))
        runs = runs[-20:]
        path.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.debug("Could not record skill cleanup run", exc_info=True)


def _flush_restore(state: Mapping[str, Any]) -> None:
    """Persist the trash→original mapping so a partial run is still restorable."""
    if state.get("trash") is not None and state.get("restore"):
        _write_restore_map(state["trash"], str(state["session"]), state["restore"])


def _spent(state: Mapping[str, Any]) -> bool:
    """True when the inline budget is gone: the rest is left for the sweep."""
    if time.monotonic() > float(state["deadline"]):
        state["result"]["deferred"] = True
        return True
    return False


def _trash_move(state: Mapping[str, Any], src: str, key: str,
                verify_sha: str | None = None) -> bool:
    """Move one item into the trash, counting it and flushing the restore map periodically."""
    if state["dry_run"]:
        state["moved"] += 1
        return True
    try:
        _move_to(src, state["trash"] / key, verify_sha=verify_sha)
    except Exception as exc:  # health: allow BLE001 -- one unreadable item must not abort the pass
        state["result"]["skipped"].append({"path": src, "reason": f"move-failed: {exc}"})
        return False
    state["restore"][key] = src
    state["moved"] += 1
    if state["moved"] % _RESTORE_FLUSH_EVERY == 0:
        _flush_restore(state)
    return True


def _cleanup_workspace(ws: Path, entries: Mapping[str, Mapping[str, Any]],
                       state: dict[str, Any]) -> None:
    """Move every file in the session workspace, except delivered/kept ones and symlinks' targets."""
    if not ws.is_dir() or os.path.islink(ws):
        return
    for dirpath, dirnames, filenames in os.walk(ws, followlinks=False):
        dirnames[:] = [d for d in dirnames if d != TRASH_DIRNAME]
        for name in filenames:
            if _spent(state):
                return
            full = os.path.join(dirpath, name)
            if name in (MANIFEST_NAME, KEEP_MARKER):
                continue
            meta = entries.get(_normalize(full)) or {}
            if meta.get("delivered") or meta.get("keep"):
                state["result"]["skipped"].append({
                    "path": full, "reason": "delivered" if meta.get("delivered") else "keep"})
                continue
            rel = Path(os.path.relpath(full, ws)).as_posix()
            verify = None if os.path.islink(full) else _sha256_file(full)
            _trash_move(state, full, f"workspace/{rel}", verify_sha=verify)


def _external_verdict(recorded: str, entry: Mapping[str, Any], ws: Path,
                      cfg: Mapping[str, Any]) -> str | None:
    """Reason to keep *recorded* (a skip reason), or ``None`` when it may be trashed."""
    kind = str(entry.get("kind") or "file")
    if entry.get("delivered"):
        return "delivered"
    if entry.get("keep"):
        return "keep"
    if _within(recorded, str(ws)):
        return "in-workspace"
    normalized = _normalize(recorded)
    if not normalized or os.path.normcase(normalized) != os.path.normcase(recorded):
        # A hand-edited/foreign manifest entry with '..' or a relative spelling.
        return "path-not-normalized"
    if not os.path.lexists(recorded):
        return "missing"
    refusal = _external_refusal(recorded, cfg)
    if refusal:
        return refusal
    if kind == "dir":
        return "dir-not-empty" if (not os.path.isdir(recorded) or os.listdir(recorded)) else None
    if not os.path.isfile(recorded):
        return "missing"
    expected = str(entry.get("sha256") or "")
    if expected and _sha256_file(recorded) != expected:
        return "hash-mismatch"
    return None


def _cleanup_externals(entries: Mapping[str, Mapping[str, Any]], ws: Path,
                       cfg: Mapping[str, Any], state: dict[str, Any]) -> None:
    """Trash the manifest entries recorded outside the workspace, one verified path at a time."""
    for recorded, entry in sorted(entries.items()):
        if _spent(state):
            return
        reason = _external_verdict(recorded, entry, ws, cfg)
        if reason == "missing":
            continue
        if reason == "in-workspace":
            continue  # handled by the workspace pass
        if reason:
            state["result"]["skipped"].append({"path": recorded, "reason": reason})
            continue
        kind = str(entry.get("kind") or "file")
        key = f"external/{state['moved']:04d}-{Path(recorded).name}"
        verify = None if kind == "dir" else (entry.get("sha256") or None)
        _trash_move(state, recorded, key, verify_sha=verify)


def _cleanup_empty_dirs(entries: Mapping[str, Mapping[str, Any]], ws: Path,
                        cfg: Mapping[str, Any], state: dict[str, Any]) -> None:
    """Remove directories Hermes created in this session, deepest first, only when empty."""
    for recorded, entry in sorted(entries.items(), key=lambda kv: -len(kv[0])):
        if str(entry.get("kind")) != "dir" or _within(recorded, str(ws)):
            continue
        if not os.path.isdir(recorded) or os.path.islink(recorded):
            continue
        if os.listdir(recorded):
            continue
        if _spent(state):
            return
        if _external_refusal(recorded, cfg):
            continue
        _trash_move(state, recorded, f"external/dir-{len(state['restore'])}")


def _finish_workspace(ws: Path, state: Mapping[str, Any]) -> None:
    """Copy the manifest into trash, then drop the empty workspace shell.

    A workspace that still holds delivered/kept files is left alone, manifest included, so a
    later pass can still see their flags.
    """
    trash_dir = state.get("trash")
    try:
        if not ws.is_dir():
            return
        remaining = [name for name in os.listdir(ws) if name not in (MANIFEST_NAME, KEEP_MARKER)]
        if remaining:
            logger.debug("Workspace %s keeps %d item(s)", ws, len(remaining))
            return
        if trash_dir is not None:
            trash_dir.mkdir(parents=True, exist_ok=True)
            for name in (MANIFEST_NAME, KEEP_MARKER):
                source = ws / name
                if source.exists():
                    try:
                        shutil.copy2(source, trash_dir / name)
                    except OSError as exc:
                        logger.debug("Could not copy %s into trash: %s", name, exc)
        for name in (MANIFEST_NAME, KEEP_MARKER):
            try:
                os.unlink(ws / name)
            except OSError:
                continue
        for dirpath, dirnames, filenames in os.walk(ws, topdown=False, followlinks=False):
            if dirpath == str(ws):
                continue
            if not dirnames and not filenames:
                try:
                    os.rmdir(dirpath)
                except OSError:
                    continue
        try:
            os.rmdir(ws)
        except OSError:
            logger.debug("Workspace %s not empty after cleanup", ws)
    except Exception:  # health: allow BLE001 -- leaving the shell is harmless; never raise
        logger.debug("Could not finish workspace cleanup for %s", ws, exc_info=True)


def cleanup_session(session_id: Any, *, reason: str = "", now: float | None = None,
                    budget: float = CLEANUP_BUDGET_S,
                    dry_run: bool = False) -> dict[str, Any]:
    """Move this session's artifacts to trash (or delete them, with hashes verified).

    Never raises. Returns a summary dict: ``status`` is one of ``disabled``, ``noop``,
    ``kept``, ``cleaned``, ``deferred``, ``dry-run``, ``error``.
    """
    started = time.monotonic()
    _budget = CLEANUP_BUDGET_S if budget is None else float(budget)
    deadline = started + max(0.0, _budget)
    result: dict[str, Any] = {
        "status": "noop", "session": str(session_id or ""), "reason": reason,
        "moved": 0, "skipped": [], "deferred": False, "errors": [], "started_at": _now_iso(),
    }
    try:
        cfg = load_cleanup_config()
        if not cfg.get("enabled"):
            result["status"] = "disabled"
            return result
        sid = _sanitize_session(session_id)
        if not sid:
            return result
        result["session"] = sid
        ws = workspace_for_session(sid)
        if ws is None:
            return result
        if session_kept(sid) or keep_all_enabled():
            result["status"] = "kept"
            _record_run(result)
            return result
        entries = read_manifest(sid)
        trash_dir = _new_trash_dir(sid, now) if not dry_run else None
        state: dict[str, Any] = {
            "result": result, "session": sid, "trash": trash_dir, "deadline": deadline,
            "dry_run": dry_run, "moved": 0, "restore": {},
        }

        # 1. Session workspace contents (directories and files Hermes created there).
        _cleanup_workspace(ws, entries, state)

        # 2. External entries recorded by the manifest.
        if cfg.get("track_outside_workspace", True):
            _cleanup_externals(entries, ws, cfg, state)

        if dry_run:
            result["status"] = "dry-run"
            result["moved"] = state["moved"]
            return result

        _flush_restore(state)

        # 3. Empty directories the manifest says Hermes created (deepest first).
        _cleanup_empty_dirs(entries, ws, cfg, state)

        # 4. Bookkeeping files, then the (now empty) workspace shell.
        _finish_workspace(ws, state)

        result["moved"] = state["moved"]
        result["status"] = "deferred" if result["deferred"] else (
            "cleaned" if state["moved"] else "noop")
        with _lock:
            _live_sessions.discard(sid)
            _active_skills.pop(sid, None)
        return result
    except Exception as exc:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.warning("Skill artifact cleanup failed for %s: %s", session_id, exc, exc_info=True)
        result["status"] = "error"
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        return result
    finally:
        try:
            if result.get("status") not in ("disabled", "kept"):
                result["duration_seconds"] = round(time.monotonic() - started, 4)
                _record_run(result)
        except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
            logger.debug("skill artifact step failed", exc_info=True)


def cleanup_for_hook(hook_name: str, **kwargs: Any) -> dict[str, Any] | None:
    """Entry point for ``on_session_finalize`` / ``on_session_reset`` core dispatch."""
    try:
        if not cleanup_enabled():
            return None
        target = kwargs.get("old_session_id") or kwargs.get("session_id")
        return cleanup_session(target, reason=str(kwargs.get("reason") or hook_name))
    except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        logger.warning("Skill artifact hook cleanup failed for %s", hook_name, exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Orphan sweep / trash
# ---------------------------------------------------------------------------
def _trash_dirs(session_id: str | None = None) -> list[Path]:
    base = workspace_root() / TRASH_DIRNAME
    try:
        dirs = [p for p in base.iterdir() if p.is_dir()]
    except OSError:
        return []
    if session_id:
        sid = _sanitize_session(session_id)
        dirs = [p for p in dirs if p.name.endswith(f"-{sid}") or f"-{sid}-" in p.name]
    return sorted(dirs, key=lambda p: p.name)


def sweep_orphans(*, now: float | None = None, budget: float = CLEANUP_BUDGET_S) -> dict[str, Any]:
    """Clean workspaces whose session died before finalize; purge expired trash."""
    summary: dict[str, Any] = {"sessions": [], "purged": 0, "errors": []}
    try:
        cfg = load_cleanup_config()
        if not cfg.get("enabled"):
            summary["status"] = "disabled"
            return summary
        current = time.time() if now is None else float(now)
        orphan_age = float(cfg.get("orphan_after_hours") or 0) * 3600.0
        root = workspace_root()
        try:
            candidates = [p for p in root.iterdir() if p.is_dir() and p.name != TRASH_DIRNAME]
        except OSError:
            candidates = []
        for directory in candidates:
            try:
                if directory.name in _live_sessions:
                    continue
                newest = 0.0
                for dirpath, dirnames, filenames in os.walk(directory, followlinks=False):
                    dirnames[:] = [d for d in dirnames if d != TRASH_DIRNAME]
                    for name in filenames:
                        try:
                            newest = max(newest, os.path.getmtime(os.path.join(dirpath, name)))
                        except OSError:
                            continue
                    try:
                        newest = max(newest, os.path.getmtime(dirpath))
                    except OSError:
                        continue
                if orphan_age and (current - newest) < orphan_age:
                    continue
                summary["sessions"].append(
                    cleanup_session(directory.name, reason="orphan_sweep", now=now, budget=budget))
            except Exception as exc:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
                summary["errors"].append(f"{directory.name}: {exc}")
        purge = purge_trash(now=now)
        summary["purged"] = purge.get("removed", 0)
        summary["status"] = "ok"
    except Exception as exc:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        summary["errors"].append(f"{type(exc).__name__}: {exc}")
    return summary


def maybe_sweep_on_startup() -> bool:
    """Kick the orphan sweep once per process (never blocks, never raises)."""
    global _sweep_started
    try:
        if _sweep_started or not cleanup_enabled():
            return False
        _sweep_started = True
        from agent.memory_provider import spawn_context_thread

        spawn_context_thread(sweep_orphans, name="skill-artifact-sweep").start()
        return True
    except Exception:  # health: allow BLE001 -- the sweep is best-effort; never fail a session
        logger.debug("Could not start skill artifact sweep", exc_info=True)
        return False


def purge_trash(*, now: float | None = None, ttl_hours: float | None = None) -> dict[str, Any]:
    """Delete trash directories older than ``trash_ttl_hours`` (never raises)."""
    result: dict[str, Any] = {"removed": 0, "bytes": 0, "errors": []}
    try:
        cfg = load_cleanup_config()
        if not cfg.get("enabled"):
            result["status"] = "disabled"
            return result
        ttl = float(cfg.get("trash_ttl_hours") if ttl_hours is None else ttl_hours) * 3600.0
        current = time.time() if now is None else float(now)
        for directory in _trash_dirs():
            try:
                newest = os.path.getmtime(directory)
                for dirpath, _dirnames, filenames in os.walk(directory):
                    for name in filenames:
                        try:
                            newest = max(newest, os.path.getmtime(os.path.join(dirpath, name)))
                        except OSError:
                            continue
                if ttl and (current - newest) < ttl:
                    continue
                size = 0
                for dirpath, _dirnames, filenames in os.walk(directory):
                    for name in filenames:
                        try:
                            size += os.path.getsize(os.path.join(dirpath, name))
                        except OSError:
                            continue
                shutil.rmtree(directory, ignore_errors=False)
                result["removed"] += 1
                result["bytes"] += size
            except Exception as exc:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
                result["errors"].append(f"{directory.name}: {exc}")
        result["status"] = "ok"
    except Exception as exc:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    return result


def restore_session(session_id: Any, *, trash_dir: Any = None) -> dict[str, Any]:
    """Put every trashed item for *session_id* back at its original path."""
    result: dict[str, Any] = {"session": str(session_id or ""), "restored": 0,
                              "skipped": [], "errors": []}
    try:
        sid = _sanitize_session(session_id)
        if not sid:
            result["status"] = "noop"
            return result
        dirs = [Path(trash_dir)] if trash_dir else _trash_dirs(sid)
        if not dirs:
            result["status"] = "nothing-to-restore"
            return result
        for directory in dirs:
            mapping_path = directory / "restore.json"
            if not mapping_path.exists():
                continue
            try:
                payload = json.loads(mapping_path.read_text(encoding="utf-8"))
            except Exception as exc:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
                result["errors"].append(f"{directory.name}: {exc}")
                continue
            items = payload.get("items") if isinstance(payload, dict) else None
            for key, original in (items or {}).items():
                source = directory / key
                if not os.path.lexists(source):
                    continue
                target = _normalize(original)
                if not target or os.path.lexists(target):
                    result["skipped"].append({"path": str(original), "reason": "target-exists"})
                    continue
                try:
                    Path(target).parent.mkdir(parents=True, exist_ok=True)
                    _move_to(str(source), Path(target))
                    result["restored"] += 1
                except Exception as exc:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
                    result["skipped"].append({"path": str(original), "reason": f"restore-failed: {exc}"})
            try:
                shutil.rmtree(directory)
            except OSError:
                pass
        result["status"] = "ok"
    except Exception as exc:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        result["status"] = "error"
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    return result


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------
def _dir_stats(path: Path, *, limit: int = _MAX_STATUS_FILES) -> tuple[int, int]:
    files = 0
    size = 0
    try:
        for dirpath, _dirnames, filenames in os.walk(path, followlinks=False):
            for name in filenames:
                if files >= limit:
                    return files, size
                try:
                    size += os.path.getsize(os.path.join(dirpath, name))
                    files += 1
                except OSError:
                    continue
    except OSError:
        pass
    return files, size


def status(*, session_id: Any = None) -> dict[str, Any]:
    """Summary for ``hermes skills cleanup status`` and the doctor section."""
    cfg = load_cleanup_config()
    root = workspace_root()
    info: dict[str, Any] = {
        "enabled": bool(cfg.get("enabled")), "mode": cfg.get("mode"),
        "trash_ttl_hours": cfg.get("trash_ttl_hours"),
        "orphan_after_hours": cfg.get("orphan_after_hours"),
        "track_outside_workspace": bool(cfg.get("track_outside_workspace", True)),
        "workspace_root": str(root), "sessions": [], "workspace_bytes": 0,
        "trash": {"dirs": 0, "bytes": 0}, "last_cleanup": None, "live_sessions": [],
    }
    try:
        if root.is_dir():
            for child in sorted(root.iterdir()):
                if not child.is_dir():
                    continue
                if child.name == TRASH_DIRNAME:
                    continue
                files, size = _dir_stats(child)
                info["sessions"].append({"session": child.name, "files": files, "bytes": size})
                info["workspace_bytes"] += size
            trash_root = root / TRASH_DIRNAME
            if trash_root.is_dir():
                trash_dirs = [p for p in trash_root.iterdir() if p.is_dir()]
                info["trash"]["dirs"] = len(trash_dirs)
                info["trash"]["bytes"] = sum(_dir_stats(p)[1] for p in trash_dirs)
            last = root / LAST_RUN_NAME
            if last.exists():
                try:
                    runs = json.loads(last.read_text(encoding="utf-8"))
                    info["last_cleanup"] = runs[-1] if isinstance(runs, list) and runs else None
                except Exception:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
                    info["last_cleanup"] = None
        with _lock:
            info["live_sessions"] = sorted(_live_sessions)
        if session_id:
            sid = _sanitize_session(session_id)
            entries = read_manifest(sid)
            info["session"] = {
                "id": sid,
                "workspace": str(workspace_for_session(sid)),
                "kept": session_kept(sid),
                "entries": len(entries),
                "tracked": [{"path": p, "kind": e.get("kind"),
                             "delivered": bool(e.get("delivered"))}
                            for p, e in sorted(entries.items())],
            }
    except Exception as exc:  # health: allow BLE001 -- skill-artifact tracking/cleanup must never raise into a tool, turn or shutdown path
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info
