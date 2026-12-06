"""``hermes sssm`` subcommand parser and handlers.

Active surface for Semantic State Space Memory (``agent/sssm``).  The parser is
built here and the handler is dependency-injected by ``hermes_cli/main.py``
(``build_sssm_parser(subparsers, cmd_sssm=cmd_sssm)``); every ``agent.sssm``
import stays lazy inside a handler so ``hermes --help`` pays nothing.

Two data paths, in this order:

1. the real manager (``agent.sssm.manager.SemanticStateManager`` over
   ``agent.sssm.store.SSSMStore``) when the SSSM package is installed — this is
   the only path allowed to write;
2. a read-only view of the same ``sssm.db`` (SQLite, schema per the SSSM spec)
   so ``status`` / ``tasks`` / ``show`` / ``history`` / ``verify`` / ``export``
   still answer on a host where only the schema exists, and never write.

Exit codes (stable, documented in ``--help``):

* ``0`` ok
* ``1`` task/version (or file) not found
* ``2`` usage error / invalid argument
* ``3`` integrity failure, degraded store, or a write the backend cannot perform

``--json`` emits one sorted JSON object; secret-looking keys are redacted in both
renderings, and ``export`` redacts the whole bundle (keys and free text) before it
writes or prints anything.  Import validates the bundle format and refuses a
degraded (redacted) bundle unless the operator says so explicitly.  Export also
refuses to write inside this repository tree.

Importing the module is standard-library only; ``agent.redact`` is imported lazily
on the export path and a local pattern set stands in when it is unavailable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

EXIT_OK = 0
EXIT_NOT_FOUND = 1
EXIT_USAGE = 2
EXIT_INTEGRITY = 3

DEFAULT_DATA_DIR = "sssm"
DEFAULT_DB_FILENAME = "sssm.db"
DEFAULT_KEEP_VERSIONS = 200
DEFAULT_ARCHIVE_DAYS = 90

#: Export bundle format this build writes and the newest one it accepts.
BUNDLE_VERSION = 1
#: Largest bundle the CLI will read into memory (a hostile file must not OOM us).
MAX_BUNDLE_BYTES = 64 * 1024 * 1024
#: Append-only audit trail for explicit task deletion (one JSON object per line).
DELETION_LOG = "deletions.jsonl"
_REDACTED = "<redacted>"

_SECRET_KEY_RE = re.compile(
    r"(token|secret|password|passwd|api[_-]?key|apikey|authorization|cookie|credential|private[_-]?key)",
    re.IGNORECASE,
)
_SECRET_TEXT_RE = re.compile(
    r"(?i)\b(pass(?:word|wd)?|token|secret|api[_-]?key|authorization)(\s*[=:]\s*)(\S+)"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+\S+")


# ---------------------------------------------------------------------------
# Paths and config
# ---------------------------------------------------------------------------


def _hermes_home() -> Path:
    """``$HERMES_HOME`` or ``~/.hermes`` (profile-scoped, same as the host)."""
    explicit = str(os.environ.get("HERMES_HOME") or "").strip()
    return Path(explicit) if explicit else Path.home() / ".hermes"


def _load_section(home: Path) -> Dict[str, Any]:
    """Read ``memory.sssm`` without importing the engine when that is unnecessary."""
    try:
        from agent.sssm.engine import read_config_section

        return dict(read_config_section(str(home)) or {})
    except Exception:
        return {}


def _engine_config(home: Path) -> Dict[str, Any]:
    """Effective config for display/backends; ``agent.sssm.config`` wins when present."""
    merged: Dict[str, Any] = {
        "enabled": False,
        "mode": "adaptive",
        "data_dir": DEFAULT_DATA_DIR,
        "db_filename": DEFAULT_DB_FILENAME,
        "keep_versions": DEFAULT_KEEP_VERSIONS,
        "archive_after_days": DEFAULT_ARCHIVE_DAYS,
        "export_redaction": True,
    }
    try:
        from agent.sssm.config import DEFAULTS as _DEFAULTS  # type: ignore[import-not-found]
        from agent.sssm.config import load_config  # type: ignore[import-not-found]

        merged.update(dict(_DEFAULTS))
        cfg = load_config(str(home))
        for key in list(merged):
            if hasattr(cfg, key):
                merged[key] = getattr(cfg, key)
        return merged
    except Exception:
        pass
    section = _load_section(home)
    merged.update(section)
    return merged


def _retention(home: Path) -> Tuple[int, int]:
    """``(keep_versions, archive_after_days)`` from the existing retention config.

    ``gc`` and the archive step both read the same two keys the engine/store use, so
    a scheduled run needs no numbers on the command line.  An explicit
    ``memory.sssm`` value wins even while SSSM is disabled — otherwise turning the
    subsystem off would silently reset the retention policy.
    """
    section = _load_section(home) or {}
    cfg = _engine_config(home)

    def _pick(key: str, fallback: int) -> int:
        if isinstance(section, Mapping) and key in section and section[key] is not None:
            try:
                return int(section[key])
            except (TypeError, ValueError):
                pass
        try:
            return int(cfg.get(key) or fallback)
        except (TypeError, ValueError):
            return fallback

    return max(50, _pick("keep_versions", DEFAULT_KEEP_VERSIONS)), max(
        0, _pick("archive_after_days", DEFAULT_ARCHIVE_DAYS)
    )


def _export_redaction_policy(home: Path) -> str:
    """``"keys+text"`` (default) or ``"keys"`` when ``export_redaction: false``."""
    raw = _engine_config(home).get("export_redaction", True)
    if isinstance(raw, str):
        return "keys" if raw.strip().lower() in {"0", "false", "no", "off", ""} else "keys+text"
    return "keys+text" if raw else "keys"



def _db_path(home: Path) -> Path:
    cfg = _engine_config(home)
    data_dir = str(cfg.get("data_dir") or DEFAULT_DATA_DIR)
    filename = str(cfg.get("db_filename") or DEFAULT_DB_FILENAME)
    return home / data_dir / filename


def _repository_root() -> Optional[Path]:
    """The Hermes source checkout this module belongs to, when it runs from one."""
    try:
        root = Path(__file__).resolve().parents[2]
    except (IndexError, OSError):  # pragma: no cover - frozen/odd layouts
        return None
    if (root / "hermes_cli").is_dir() and (root / "agent").is_dir():
        return root
    return None


def _export_target_refusal(target: Path) -> Optional[str]:
    """Why writing ``target`` is refused, or ``None`` when the path is acceptable.

    An exported bundle is operator data, never a repository artefact: writing it into
    the checkout makes it look like a source change and can commit task state (or the
    redacted copy of it) to git.
    """
    root = _repository_root()
    if root is None:
        return None
    try:
        resolved = target.expanduser().resolve()
    except OSError:  # pragma: no cover - unresolvable path, let the write fail normally
        return None
    try:
        resolved.relative_to(root)
    except ValueError:
        return None
    return (
        f"refusing to write the export inside the source tree ({root}); "
        "choose a path outside the checkout"
    )



# ---------------------------------------------------------------------------
# Redaction / output
# ---------------------------------------------------------------------------


def _redact_text(text: str) -> str:
    """Redact secrets inside one string: repository utility first, local patterns after.

    ``agent/redact.py`` is the repository's redaction utility.  It is imported lazily
    (this module must stay importable on a host where the agent package is absent) and
    ``force=True`` is used because an export is a hard egress boundary — the
    ``security.redact_secrets`` preference must not turn it off.
    """
    if not text:
        return text
    out = text
    try:
        from agent.redact import redact_sensitive_text  # type: ignore[import-not-found]

        redacted = redact_sensitive_text(text, force=True)
        if isinstance(redacted, str):
            out = redacted
    except Exception:  # noqa: BLE001 - the local pattern set below still runs
        pass
    # Defence in depth: the repository pass is prose-aware and deliberately conservative,
    # so an explicit ``password=<value>`` inside a sentence still gets the local pass.
    out = _SECRET_TEXT_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{_REDACTED}", out)
    return _BEARER_RE.sub(lambda m: f"{m.group(1)} {_REDACTED}", out)


def _redact(value: Any, *, text: bool = True) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): (_REDACTED if _SECRET_KEY_RE.search(str(key)) else _redact(item, text=text))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(item, text=text) for item in value]
    if isinstance(value, str):
        return _redact_text(value) if text else value
    return value


def _redact_bundle(bundle: Mapping[str, Any], *, policy: str = "keys+text") -> Dict[str, Any]:
    """Redact an export bundle without changing its shape.

    Payload hashes are computed over the *unredacted* payload, so a redacted bundle
    drops them and is marked ``redacted: true``: import then treats it as a degraded
    handoff instead of pretending the chain still verifies.
    """
    cleaned = _redact(dict(bundle), text=(policy != "keys"))
    if not isinstance(cleaned, dict):
        return dict(bundle)
    if json.dumps(cleaned, sort_keys=True, default=str) == json.dumps(dict(bundle), sort_keys=True, default=str):
        # Nothing was secret: keep the hashes so the bundle still verifies on import.
        return dict(bundle)
    cleaned["redacted"] = True
    cleaned["redaction"] = policy
    for entry in cleaned.get("versions") or []:
        if isinstance(entry, dict):
            entry.pop("payload_hash", None)
            entry.pop("parent_hash", None)
            entry["redacted"] = True
    return cleaned



def _emit_json(payload: Any) -> None:
    print(json.dumps(_redact(payload), indent=2, sort_keys=True, default=str))


def _line(label: str, value: Any, width: int = 16) -> None:
    print(f"  {label:<{width}}: {_redact(value)}")


def _clip(value: Any, limit: int) -> str:
    text = " ".join(str(value if value is not None else "").split())
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "~"


# ---------------------------------------------------------------------------
# Read-only SQLite view (works without agent/sssm/store.py)
# ---------------------------------------------------------------------------


class ReadOnlyStore:
    """Minimal read-only reader for ``sssm.db``; never writes, never raises."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    # -- plumbing ---------------------------------------------------------
    @property
    def exists(self) -> bool:
        return self.path.is_file()

    @property
    def available(self) -> bool:
        return self.exists and self._has_table("sssm_tasks")

    def _connect(self) -> sqlite3.Connection:
        uri = self.path.as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _query(self, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        if not self.exists:
            return []
        try:
            conn = self._connect()
        except sqlite3.Error:
            return []
        try:
            return [dict(row) for row in conn.execute(sql, tuple(params)).fetchall()]
        except sqlite3.Error:
            return []
        finally:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def _has_table(self, name: str) -> bool:
        rows = self._query("SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name = ?", (name,))
        return bool(rows)

    def size_bytes(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    # -- reads ------------------------------------------------------------
    def diagnostics(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "exists": self.exists,
            "available": self.available,
            "size_bytes": self.size_bytes(),
            "tasks": len(self.list_tasks(limit=1_000_000)),
        }

    def list_tasks(self, *, project: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        sql = (
            "SELECT task_id, project, title, objective_original, status, mode, "
            "created_at, updated_at, current_version, checkpoint_version "
            "FROM sssm_tasks"
        )
        params: List[Any] = []
        if project:
            sql += " WHERE project = ?"
            params.append(project)
        sql += " ORDER BY updated_at DESC, task_id LIMIT ?"
        params.append(max(1, int(limit)))
        return self._query(sql, params)

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        rows = self._query(
            "SELECT task_id, project, title, objective_original, status, mode, created_at, "
            "updated_at, current_version, checkpoint_version, origin_session_id "
            "FROM sssm_tasks WHERE task_id = ?",
            (task_id,),
        )
        return rows[0] if rows else None

    def latest_task(self) -> Optional[Dict[str, Any]]:
        rows = self.list_tasks(limit=1)
        return rows[0] if rows else None

    def list_versions(self, task_id: str, *, limit: int = 20) -> List[Dict[str, Any]]:
        return self._query(
            "SELECT task_id, version, parent_hash, payload_hash, schema_version, kind, reason, "
            "actor, quarantined, created_at, length(payload) AS payload_bytes "
            "FROM sssm_versions WHERE task_id = ? ORDER BY version DESC LIMIT ?",
            (task_id, max(1, int(limit))),
        )

    def all_versions(self, task_id: str) -> List[Dict[str, Any]]:
        return self._query(
            "SELECT version, parent_hash, payload_hash, payload, schema_version, kind, "
            "quarantined, created_at FROM sssm_versions WHERE task_id = ? ORDER BY version ASC",
            (task_id,),
        )

    def get_version(self, task_id: str, version: int) -> Optional[Dict[str, Any]]:
        rows = self._query(
            "SELECT task_id, version, parent_hash, payload, payload_hash, schema_version, kind, "
            "reason, actor, quarantined, created_at FROM sssm_versions "
            "WHERE task_id = ? AND version = ?",
            (task_id, int(version)),
        )
        return rows[0] if rows else None

    def current_version(self, task_id: str) -> Optional[Dict[str, Any]]:
        task = self.get_task(task_id)
        if task is None:
            return None
        return self.get_version(task_id, int(task.get("current_version") or 0))

    def task_ids(self) -> List[str]:
        return [str(row["task_id"]) for row in self._query("SELECT task_id FROM sssm_tasks")]


# ---------------------------------------------------------------------------
# Optional manager backend (write path)
# ---------------------------------------------------------------------------


def _has_package(module: str) -> bool:
    """True when ``module`` can be imported here (no import side effects)."""
    try:
        import importlib.util

        return importlib.util.find_spec(module) is not None
    except Exception:
        return False


def _open_manager(home: Path) -> Tuple[Any, Any]:
    """Return ``(manager, store)`` or ``(None, None)`` when the package is absent."""
    try:
        from agent.sssm.config import load_config  # type: ignore[import-not-found]
        from agent.sssm.manager import SemanticStateManager  # type: ignore[import-not-found]
        from agent.sssm.store import SSSMStore  # type: ignore[import-not-found]
    except Exception:
        return None, None
    try:
        cfg = load_config(str(home))
        store = SSSMStore(str(_db_path(home)), config=cfg)
        store.open()
        manager = SemanticStateManager(store, cfg, project=str(getattr(cfg, "project", "") or ""))
        return manager, store
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _canonical_hash(payload_json: str) -> str:
    data = json.loads(payload_json)
    blob = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8", "replace")).hexdigest()


def _resolve_task(store: ReadOnlyStore, wanted: Optional[str]) -> Optional[Dict[str, Any]]:
    """Resolve a task argument (exact id, unique prefix, or the most recent task)."""
    token = str(wanted or "").strip()
    if not token:
        return store.latest_task() if store.available else None
    row = store.get_task(token)
    if row:
        return row
    if len(token) >= 4:
        matches = [r for r in store.list_tasks(limit=1_000_000) if str(r.get("task_id", "")).startswith(token)]
        if len(matches) == 1:
            return matches[0]
    return None


def _decode_payload_value(raw: Any) -> str:
    """Plain-text payload for a stored value (compressed blobs included).

    Version payloads are stored zlib-compressed (``agent.sssm.payload_codec``).
    The CLI must decode them before hashing or parsing; legacy plain-text rows
    pass through unchanged.  Import lazily so ``hermes --help`` stays cheap.
    """
    if isinstance(raw, (bytes, bytearray, memoryview)):
        try:
            from agent.sssm import payload_codec

            return payload_codec.decode(raw)
        except Exception:  # noqa: BLE001 - fall back to a plain read
            return bytes(raw).decode("utf-8", "replace")
    return raw if isinstance(raw, str) else str(raw or "")


def _payload(row: Mapping[str, Any]) -> Dict[str, Any]:
    raw = row.get("payload")
    if isinstance(raw, Mapping):
        return dict(raw)
    try:
        data = json.loads(_decode_payload_value(raw) or "{}")
    except (TypeError, ValueError):
        return {}
    return dict(data) if isinstance(data, Mapping) else {}


def _verify_task(store: ReadOnlyStore, task: Mapping[str, Any]) -> Dict[str, Any]:
    """Recompute the hash chain for one task; the code-3 condition."""
    task_id = str(task.get("task_id") or "")
    rows = store.all_versions(task_id)
    issues: List[str] = []
    previous_hash: Optional[str] = None
    # A legally pruned history starts above 1 (``prune_versions`` keeps the tail);
    # gaps *inside* the surviving range are still corruption.
    expected = int(rows[0].get("version") or 1) if rows else 1
    last_ok = 0
    for row in rows:
        version = int(row.get("version") or 0)
        if row.get("quarantined"):
            issues.append(f"v{version}: quarantined")
            continue
        if version != expected:
            issues.append(f"v{version}: expected version {expected} (gap)")
        expected = version + 1
        try:
            computed = _canonical_hash(_decode_payload_value(row.get("payload")))
        except (TypeError, ValueError) as exc:
            issues.append(f"v{version}: payload does not parse ({exc})")
            continue
        if computed != str(row.get("payload_hash") or ""):
            issues.append(f"v{version}: payload_hash mismatch (stored {str(row.get('payload_hash'))[:12]})")
        parent = row.get("parent_hash")
        if version > 1 and parent and previous_hash and str(parent) != previous_hash:
            issues.append(f"v{version}: parent_hash does not match v{version - 1}")
        previous_hash = str(row.get("payload_hash") or "")
        last_ok = version
    current = int(task.get("current_version") or 0)
    if rows and current != int(rows[-1].get("version") or 0):
        issues.append(f"tasks.current_version={current} but newest version is {int(rows[-1].get('version') or 0)}")
    return {
        "task_id": task_id,
        "ok": not issues,
        "versions": len(rows),
        "current_version": current,
        "last_verified_version": last_ok,
        "issues": issues,
    }


def _render_state(payload: Mapping[str, Any], *, section: str = "") -> List[str]:
    """Plain-text rendering of a TaskState payload (tolerant of missing fields)."""
    name = section.strip().lower()
    lines: List[str] = []
    if not name or name in ("objective", "all"):
        original = str(payload.get("objective_original") or payload.get("objective") or "")
        current = str(payload.get("objective_current") or "")
        lines.append("OBJECTIVE (original): " + _clip(original, 400))
        if current and current != original:
            reason = str(payload.get("objective_change_reason") or "")
            lines.append("OBJECTIVE (current) : " + _clip(current, 400) + (f"  ({reason})" if reason else ""))
    if not name or name in ("constraints", "all"):
        pinned = [
            r
            for r in payload.get("requirements") or []
            if isinstance(r, Mapping) and bool(r.get("pinned", True)) and r.get("status", "active") == "active"
        ]
        if pinned:
            lines.append("CONSTRAINTS:")
            lines += [f"  - [{r.get('id', '-')}] {_clip(r.get('text'), 240)}" for r in pinned[:20]]
    if not name or name in ("facts", "all"):
        facts = [
            c for c in payload.get("claims") or [] if isinstance(c, Mapping) and c.get("claim_type") == "fact"
        ]
        if facts:
            lines.append("FACTS:")
            for claim in facts[:20]:
                refs = ", ".join(str(e) for e in claim.get("evidence_ids") or []) or "no evidence"
                lines.append(f"  - {_clip(claim.get('text'), 220)}  [{refs}]")
    if not name or name in ("decisions", "all"):
        decisions = [d for d in payload.get("decisions") or [] if isinstance(d, Mapping)]
        if decisions:
            lines.append("DECISIONS:")
            for decision in decisions[:20]:
                why = _clip(decision.get("rationale"), 220)
                lines.append(f"  - {_clip(decision.get('text'), 200)}" + (f" — because {why}" if why else ""))
    if not name or name in ("actions", "all"):
        actions = [a for a in payload.get("actions") or [] if isinstance(a, Mapping)]
        if actions:
            lines.append("ACTIONS:")
            for action in actions[-20:]:
                detail = action.get("error") or action.get("output_evidence_id") or ""
                lines.append(
                    f"  - {action.get('status', 'unknown'):<17} {_clip(action.get('tool_name') or action.get('intent'), 80)}"
                    + (f"  {_clip(detail, 120)}" if detail else "")
                )
    if not name or name in ("next", "all"):
        lines.append("NEXT ACTION: " + _clip(payload.get("next_action") or "-", 300))
        if payload.get("progress"):
            lines.append("PROGRESS   : " + _clip(payload.get("progress"), 300))
    if name not in ("", "all") and not lines:
        lines.append(f"no content for section {name!r}")
    return lines


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _cmd_status(args: argparse.Namespace) -> int:
    home = _hermes_home()
    cfg = _engine_config(home)
    db = _db_path(home)
    store = ReadOnlyStore(db)
    info: Dict[str, Any] = {
        "enabled": bool(cfg.get("enabled", True)),
        "mode": cfg.get("mode", "adaptive"),
        "hermes_home": str(home),
        "db_path": str(db),
        "db_exists": store.exists,
        "db_size_bytes": store.size_bytes(),
        "backend": "read-only",
        "tasks": 0,
        "integrity": "not-checked",
    }
    info["backend"] = "manager" if _has_package("agent.sssm.manager") else "read-only"
    if store.available:
        tasks = store.list_tasks(limit=1_000_000)
        info["tasks"] = len(tasks)
        latest = tasks[0] if tasks else None
        if latest:
            info["latest_task"] = latest.get("task_id")
            info["latest_version"] = latest.get("current_version")
            info["latest_updated_at"] = latest.get("updated_at")
            verdict = _verify_task(store, latest)
            info["integrity"] = "ok" if verdict["ok"] else "failed"
            info["integrity_issues"] = verdict["issues"]
    elif store.exists:
        info["integrity"] = "unreadable"
        info["note"] = "sssm.db exists but has no sssm_tasks table (schema not migrated?)"
    else:
        info["note"] = "no SSSM state yet (created on the first session with SSSM enabled)"

    if getattr(args, "json", False):
        _emit_json(info)
    else:
        print("SSSM (Semantic State Space Memory)")
        _line("enabled", "yes" if info["enabled"] else "no")
        _line("mode", info["mode"])
        _line("backend", info["backend"])
        _line("db", info["db_path"] + ("" if info["db_exists"] else " (absent)"))
        _line("db size", f"{info['db_size_bytes']} bytes")
        _line("tasks", info["tasks"])
        if info.get("latest_task"):
            _line("latest task", f"{info['latest_task']} (v{info.get('latest_version')})")
        _line("integrity", info["integrity"])
        if info.get("integrity_issues"):
            for issue in info["integrity_issues"]:
                print(f"    ! {issue}")
        if info.get("note"):
            _line("note", info["note"])
    return EXIT_OK if info["integrity"] != "failed" else EXIT_INTEGRITY


def _cmd_tasks(args: argparse.Namespace) -> int:
    store = ReadOnlyStore(_db_path(_hermes_home()))
    limit = max(1, int(getattr(args, "limit", 20) or 20))
    rows = store.list_tasks(project=getattr(args, "project", None), limit=limit) if store.available else []
    if getattr(args, "json", False):
        _emit_json({"tasks": rows, "count": len(rows), "limit": limit})
        return EXIT_OK
    if not store.exists:
        print("no SSSM state yet")
        return EXIT_OK
    if not rows:
        print("no SSSM tasks recorded")
        return EXIT_OK
    print(f"{'task':<14} {'v':>4}  {'status':<9}  {'updated (UTC)':<19}  objective")
    for row in rows:
        print(
            f"{str(row.get('task_id'))[:12]:<14} {int(row.get('current_version') or 0):>4}  "
            f"{_clip(row.get('status'), 9):<9}  {str(row.get('updated_at') or '')[:19]:<19}  "
            f"{_clip(row.get('objective_original') or row.get('title'), 70)}"
        )
    return EXIT_OK


def _cmd_show(args: argparse.Namespace) -> int:
    store = ReadOnlyStore(_db_path(_hermes_home()))
    if not store.available:
        print("no SSSM state yet", file=sys.stderr)
        return EXIT_NOT_FOUND
    task = _resolve_task(store, getattr(args, "task", None))
    if task is None:
        print(f"task not found: {getattr(args, 'task', '')!r}", file=sys.stderr)
        return EXIT_NOT_FOUND
    task_id = str(task.get("task_id"))
    if getattr(args, "version", None) is not None:
        row = store.get_version(task_id, int(args.version))
        if row is None:
            print(f"version {args.version} not found for {task_id}", file=sys.stderr)
            return EXIT_NOT_FOUND
    else:
        row = store.current_version(task_id)
        if row is None:
            print(f"task {task_id} has no committed version", file=sys.stderr)
            return EXIT_NOT_FOUND
    payload = _payload(row)
    section = str(getattr(args, "section", "") or "")
    if getattr(args, "json", False):
        _emit_json(
            {
                "task": task,
                "version": row.get("version"),
                "kind": row.get("kind"),
                "created_at": row.get("created_at"),
                "payload_hash": row.get("payload_hash"),
                "state": payload,
                "section": section or "all",
            }
        )
        return EXIT_OK
    print(
        f"task {task_id}  v{row.get('version')}  {row.get('kind') or ''}  "
        f"{str(row.get('created_at') or '')[:19]}"
    )
    if task.get("project"):
        print(f"project: {task.get('project')}")
    for line in _render_state(payload, section=section):
        print(line)
    return EXIT_OK


def _cmd_history(args: argparse.Namespace) -> int:
    store = ReadOnlyStore(_db_path(_hermes_home()))
    if not store.available:
        print("no SSSM state yet", file=sys.stderr)
        return EXIT_NOT_FOUND
    task = _resolve_task(store, getattr(args, "task", None))
    if task is None:
        print(f"task not found: {getattr(args, 'task', '')!r}", file=sys.stderr)
        return EXIT_NOT_FOUND
    task_id = str(task.get("task_id"))
    rows = store.list_versions(task_id, limit=max(1, int(getattr(args, "limit", 20) or 20)))
    if getattr(args, "json", False):
        _emit_json({"task_id": task_id, "versions": rows, "count": len(rows)})
        return EXIT_OK
    print(f"history for {task_id} (newest first)")
    if not rows:
        print("  no versions")
        return EXIT_OK
    for row in rows:
        flags = " QUARANTINED" if row.get("quarantined") else ""
        print(
            f"  v{int(row.get('version') or 0):<4} {str(row.get('created_at') or '')[:19]}  "
            f"{_clip(row.get('kind'), 20):<20} {_clip(row.get('actor'), 8):<8} "
            f"{str(row.get('payload_hash') or '')[:12]}  {_clip(row.get('reason'), 50)}{flags}"
        )
    return EXIT_OK


def _cmd_export(args: argparse.Namespace) -> int:
    home = _hermes_home()
    store = ReadOnlyStore(_db_path(home))
    if not store.available:
        print("no SSSM state yet", file=sys.stderr)
        return EXIT_NOT_FOUND
    task = _resolve_task(store, getattr(args, "task", None))
    if task is None:
        print(f"task not found: {getattr(args, 'task', '')!r}", file=sys.stderr)
        return EXIT_NOT_FOUND
    task_id = str(task.get("task_id"))
    versions = store.all_versions(task_id)
    current = store.current_version(task_id)
    bundle = {
        "bundle_version": 1,
        "exported_at": _utc_now(),
        "task_id": task_id,
        "task": task,
        "state": _payload(current) if current else None,
        "versions": [
            {
                "version": row.get("version"),
                "kind": row.get("kind"),
                "payload_hash": row.get("payload_hash"),
                "parent_hash": row.get("parent_hash"),
                "schema_version": row.get("schema_version"),
                "created_at": row.get("created_at"),
                "payload": _payload(row),
            }
            for row in versions
        ],
        "evidence_index": [
            {"id": e.get("id"), "kind": e.get("kind"), "locator": e.get("locator")}
            for e in (bundle_evidence(current) if current else [])
        ],
    }
    text_bundle = _redact_bundle(bundle, policy=_export_redaction_policy(home))
    text = json.dumps(text_bundle, indent=2, sort_keys=True, default=str)
    out = str(getattr(args, "out", "") or "").strip()
    if out:
        target = Path(out).expanduser()
        refusal = _export_target_refusal(target)
        if refusal:
            print(refusal, file=sys.stderr)
            return EXIT_USAGE
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"cannot write {target}: {exc}", file=sys.stderr)
            return EXIT_USAGE
        if getattr(args, "json", False):
            _emit_json({"ok": True, "path": str(target), "bytes": len(text), "versions": len(versions),
                        "redacted": bool(text_bundle.get("redacted"))})
        else:
            print(f"exported {task_id} ({len(versions)} versions) -> {target}")
        return EXIT_OK
    if getattr(args, "json", False):
        _emit_json(text_bundle)
    else:
        print(text)
    return EXIT_OK


def bundle_evidence(row: Mapping[str, Any]) -> List[Dict[str, Any]]:
    payload = _payload(row)
    return [dict(e) for e in payload.get("evidence") or [] if isinstance(e, Mapping)]


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _state_schema_version() -> int:
    """``agent.sssm.schema.STATE_FORMAT_VERSION`` when importable, else this build's 1."""
    try:
        from agent.sssm.schema import STATE_FORMAT_VERSION  # type: ignore[import-not-found]

        return int(STATE_FORMAT_VERSION)
    except Exception:
        return 1


def _validate_bundle(bundle: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return ``(bundle, None)`` when the file is a usable bundle, else ``(None, why)``.

    Validation runs *before* anything is written, so an invalid or truncated file can
    never replace the last-known-good state.  It is deliberately structural (versions,
    schema, task identity) rather than a hash check: hashes only exist on an
    unredacted export, and the manager re-verifies them on import anyway.
    """
    if not isinstance(bundle, Mapping):
        return None, "bundle is not a JSON object"
    raw_version = bundle.get("bundle_version", bundle.get("schema_version"))
    if raw_version is None:
        return None, "bundle has no bundle_version (not a `hermes sssm export` file?)"
    try:
        version = int(raw_version)
    except (TypeError, ValueError):
        return None, f"bundle_version={raw_version!r} is not an integer"
    if version < 1:
        return None, f"bundle_version={version} is not valid"
    if version > BUNDLE_VERSION:
        return None, (
            f"bundle_version={version} is newer than this build supports ({BUNDLE_VERSION}); "
            "upgrade Hermes before importing it"
        )

    state = bundle.get("state")
    if not isinstance(state, Mapping):
        state = bundle.get("payload")
    if not isinstance(state, Mapping):
        return None, "bundle has no state/payload object"

    raw_task = bundle.get("task")
    task: Mapping[str, Any] = raw_task if isinstance(raw_task, Mapping) else {}
    task_id = str(task.get("task_id") or bundle.get("task_id") or state.get("task_id") or "").strip()
    if not task_id:
        return None, "bundle has no task_id"

    state_version = state.get("schema_version", state.get("format_version"))
    if state_version is not None:
        try:
            state_number = int(state_version)
        except (TypeError, ValueError):
            return None, f"state schema_version={state_version!r} is not an integer"
        supported = _state_schema_version()
        if state_number > supported:
            return None, (
                f"state schema_version={state_number} is newer than this build supports "
                f"({supported}); refusing a partial read"
            )

    versions = bundle.get("versions")
    if versions is not None:
        if not isinstance(versions, list):
            return None, "versions is not a list"
        previous = 0
        for entry in versions:
            if not isinstance(entry, Mapping):
                return None, "versions contains a non-object entry"
            raw_number = entry.get("version")
            try:
                number = int(raw_number) if raw_number is not None else 0
            except (TypeError, ValueError):
                number = 0
            if number < 1:
                return None, "a versions entry has no integer version"
            if number <= previous:
                return None, f"versions are not strictly increasing (v{previous} then v{number})"
            previous = number
            payload = entry.get("payload")
            if payload is not None and not isinstance(payload, Mapping):
                return None, f"v{number} payload is not an object"
    return dict(bundle), None


def _cmd_import(args: argparse.Namespace) -> int:
    path = Path(str(getattr(args, "path", "") or "")).expanduser()
    if not path.is_file():
        print(f"bundle not found: {path}", file=sys.stderr)
        return EXIT_NOT_FOUND
    try:
        if path.stat().st_size > MAX_BUNDLE_BYTES:
            print(f"bundle is larger than {MAX_BUNDLE_BYTES} bytes; refusing to read it", file=sys.stderr)
            return EXIT_INTEGRITY
        bundle = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"bundle is not valid JSON: {exc}", file=sys.stderr)
        return EXIT_INTEGRITY
    bundle, problem = _validate_bundle(bundle)
    if problem or bundle is None:
        print(f"invalid bundle, nothing written: {problem}", file=sys.stderr)
        return EXIT_INTEGRITY
    if bundle.get("redacted") and not getattr(args, "accept_redacted", False):
        print(
            "bundle is redacted (secrets replaced by placeholders); importing it would "
            "replace the live state with a degraded copy. Re-export without redaction or "
            "pass --accept-redacted on purpose.",
            file=sys.stderr,
        )
        return EXIT_INTEGRITY
    if getattr(args, "dry_run", False):
        raw_task = bundle.get("task")
        task: Mapping[str, Any] = raw_task if isinstance(raw_task, Mapping) else {}
        result = {
            "ok": True,
            "dry_run": True,
            "task_id": task.get("task_id") or bundle.get("task_id"),
            "bundle_version": bundle.get("bundle_version", bundle.get("schema_version")),
            "redacted": bool(bundle.get("redacted")),
            "versions": len(bundle.get("versions") or []),
            "would_replace": bool(getattr(args, "replace", False)),
        }
        if getattr(args, "json", False):
            _emit_json(result)
        else:
            print(
                f"bundle valid: task {result['task_id']} "
                f"({result['versions']} versions), replace={result['would_replace']} (dry run, nothing written)"
            )
        return EXIT_OK
    manager, _ = _open_manager(_hermes_home())
    if manager is None or not hasattr(manager, "import_state"):
        print(
            "import needs agent.sssm.manager (SemanticStateManager.import_state); "
            "the SSSM package is not installed here",
            file=sys.stderr,
        )
        return EXIT_INTEGRITY
    try:
        result = manager.import_state(str(path), replace=bool(getattr(args, "replace", False)), actor="cli")
    except TypeError:
        try:
            result = manager.import_state(str(path))
        except Exception as exc:  # noqa: BLE001 - surfacing to the operator
            print(f"import failed: {exc}", file=sys.stderr)
            return EXIT_INTEGRITY
    except Exception as exc:  # noqa: BLE001
        print(f"import failed: {exc}", file=sys.stderr)
        return EXIT_INTEGRITY
    payload = result if isinstance(result, Mapping) else {"result": result}
    if getattr(args, "json", False):
        _emit_json({"ok": True, "import": payload})
    else:
        print("imported: " + _clip(payload, 300))
    return EXIT_OK


def _cmd_verify(args: argparse.Namespace) -> int:
    store = ReadOnlyStore(_db_path(_hermes_home()))
    if not store.available:
        print("no SSSM state yet", file=sys.stderr)
        return EXIT_NOT_FOUND
    wanted = getattr(args, "task", None)
    tasks = [_resolve_task(store, wanted)] if wanted else store.list_tasks(limit=1_000_000)
    tasks = [t for t in tasks if t]
    if wanted and not tasks:
        print(f"task not found: {wanted!r}", file=sys.stderr)
        return EXIT_NOT_FOUND
    reports = [_verify_task(store, task) for task in tasks]
    ok = all(report["ok"] for report in reports) if reports else True

    repaired: Optional[List[Dict[str, Any]]] = None
    repair_note: Optional[str] = None
    if not ok and getattr(args, "repair", False):
        manager, _ = _open_manager(_hermes_home())
        if manager is None or not hasattr(manager, "recover"):
            repair_note = "repair needs agent.sssm.integrity (recover()); no writes were made"
        else:
            repaired = []
            for report in reports:
                if report["ok"]:
                    continue
                try:
                    outcome = manager.recover(report["task_id"])
                    repaired.append(
                        {
                            "task_id": report["task_id"],
                            "action": str(getattr(outcome, "action", "") or ""),
                            "verified_version": getattr(outcome, "verified_version", None),
                        }
                    )
                except Exception as exc:  # noqa: BLE001 - report, never mask
                    repaired.append({"task_id": report["task_id"], "error": str(exc)})
            reports = [_verify_task(store, task) for task in tasks]
            ok = all(report["ok"] for report in reports) if reports else True

    if getattr(args, "json", False):
        _emit_json(
            {
                "ok": ok,
                "reports": reports,
                "repair": bool(getattr(args, "repair", False)),
                "repaired": repaired,
                "note": repair_note,
            }
        )
    else:
        print(f"SSSM integrity: {'OK' if ok else 'FAILED'} ({len(reports)} task(s))")
        for report in reports:
            mark = "ok  " if report["ok"] else "FAIL"
            print(
                f"  {mark} {report['task_id']:<14} v{report['current_version']:<5} "
                f"{report['versions']} version(s)"
            )
            for issue in report["issues"]:
                print(f"       ! {issue}")
        for item in repaired or []:
            detail = item.get("error") or (
                f"{item.get('action')} -> v{item.get('verified_version')}"
            )
            print(f"  repaired {item.get('task_id')}: {detail}")
        if repair_note:
            print(f"  {repair_note}")
    return EXIT_OK if ok else EXIT_INTEGRITY


def _cmd_compact(args: argparse.Namespace) -> int:
    home = _hermes_home()
    store = ReadOnlyStore(_db_path(home))
    if not store.available:
        print("no SSSM state yet", file=sys.stderr)
        return EXIT_NOT_FOUND
    task_arg = getattr(args, "task", None)
    task = _resolve_task(store, task_arg)
    if task is None:
        print(f"task not found: {task_arg!r}", file=sys.stderr)
        return EXIT_NOT_FOUND
    task_id = str(task.get("task_id"))
    dry_run = bool(getattr(args, "dry_run", False))

    manager, _ = _open_manager(home)
    if manager is None:
        print(
            "compaction needs agent.sssm.manager + agent.sssm.compaction; "
            "the SSSM package is not installed here",
            file=sys.stderr,
        )
        return EXIT_INTEGRITY
    try:
        from agent.sssm.compaction import ContextCompactionEngine  # type: ignore[import-not-found]
        from agent.sssm.config import load_config  # type: ignore[import-not-found]

        cfg = load_config(str(home))
        state = manager.load(task_id)
        if state is None:
            print(f"task {task_id} has no loadable state", file=sys.stderr)
            return EXIT_NOT_FOUND
        budget = int(getattr(cfg, "state_block_budget_chars", 2600) or 2600)
        block = ContextCompactionEngine(cfg, manager).render_state_block(state, budget_chars=budget)
        current = store.current_version(task_id) or {}
        result: Dict[str, Any] = {
            "task_id": task_id,
            "dry_run": dry_run,
            "block_chars": len(block),
            "budget_chars": budget,
            "payload_chars_before": len(_decode_payload_value(current.get("payload"))),
            "truncated": 'truncated="true"' in block,
        }
        if not dry_run:
            outcome = manager.commit(kind="compaction", reason="cli compact")
            result["committed"] = bool(getattr(outcome, "committed", False))
            result["version"] = getattr(outcome, "version", None)
            result["notes"] = list(getattr(outcome, "notes", []) or [])
        ok = bool(result.get("committed", True))
    except Exception as exc:  # noqa: BLE001 - surface, never traceback at a CLI
        print(f"compaction failed: {exc}", file=sys.stderr)
        return EXIT_INTEGRITY

    if getattr(args, "json", False):
        _emit_json({"ok": ok, "compact": result})
    else:
        print(
            f"compaction {task_id}: state block {result['block_chars']} chars "
            f"(budget {result['budget_chars']}), payload was {result['payload_chars_before']} chars"
        )
        if dry_run:
            print("  dry run: nothing written")
        elif ok:
            print(f"  committed as v{result.get('version')}")
        else:
            print("  NOT committed:" + " " + _clip(", ".join(result.get("notes") or []) or "store refused", 200))
    return EXIT_OK if ok else EXIT_INTEGRITY


# ---------------------------------------------------------------------------
# Retention: gc, archive, delete
# ---------------------------------------------------------------------------


def _db_write(home: Path, operation: Callable[[sqlite3.Connection], Any]) -> Any:
    """Run one ``BEGIN IMMEDIATE`` transaction on ``sssm.db``.

    The CLI is a separate process from the agent, so it takes the same write lock the
    store takes instead of touching rows behind the writer thread's back.
    """
    conn = sqlite3.connect(str(_db_path(home)), timeout=5.0, isolation_level=None)
    try:
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("BEGIN IMMEDIATE")
        try:
            changed = operation(conn)
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        return changed
    finally:
        conn.close()


_TASK_SCOPED_TABLES = (
    "sssm_versions",
    "sssm_requirements",
    "sssm_claims",
    "sssm_decisions",
    "sssm_actions",
    "sssm_artifacts",
    "sssm_evidence",
    "sssm_links",
    "sssm_conflicts",
    "sssm_mode_state",
)


def _archive_task(home: Path, task_id: str) -> bool:
    """Mark a task archived (the only status explicit deletion accepts)."""
    stamp = _utc_now()
    changed = _db_write(
        home,
        lambda conn: conn.execute(
            "UPDATE sssm_tasks SET status = 'archived', updated_at = ? "
            "WHERE task_id = ? AND status <> 'archived'",
            (stamp, task_id),
        ).rowcount,
    )
    return int(changed or 0) > 0


def _delete_task(home: Path, task_id: str) -> Dict[str, int]:
    """Delete an archived task and its rows; returns the per-table row counts."""

    def _op(conn: sqlite3.Connection) -> Dict[str, int]:
        removed: Dict[str, int] = {}
        for table in _TASK_SCOPED_TABLES:
            try:
                removed[table] = int(
                    conn.execute(f"DELETE FROM {table} WHERE task_id = ?", (task_id,)).rowcount or 0
                )
            except sqlite3.Error:
                removed[table] = 0
        removed["sssm_tasks"] = int(
            conn.execute("DELETE FROM sssm_tasks WHERE task_id = ?", (task_id,)).rowcount or 0
        )
        return removed

    result = _db_write(home, _op)
    return dict(result) if isinstance(result, Mapping) else {}


def _deletion_log_path(home: Path) -> Path:
    return home / DEFAULT_DATA_DIR / DELETION_LOG


def _log_deletion(home: Path, record: Mapping[str, Any]) -> Path:
    """Append one JSON object to the deletion audit trail, flushed to disk."""
    path = _deletion_log_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(dict(record), sort_keys=True, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return path


def _older_than(stamp: Any, days: int) -> bool:
    if days <= 0:
        return False
    text = str(stamp or "").strip()
    if not text:
        return False
    try:
        from datetime import datetime, timezone

        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - parsed).total_seconds() > days * 86400
    except (TypeError, ValueError):
        return False


def _cmd_archive(args: argparse.Namespace) -> int:
    home = _hermes_home()
    store = ReadOnlyStore(_db_path(home))
    if not store.available:
        print("no SSSM state yet", file=sys.stderr)
        return EXIT_NOT_FOUND
    task = _resolve_task(store, getattr(args, "task", None))
    if task is None:
        print(f"task not found: {getattr(args, 'task', '')!r}", file=sys.stderr)
        return EXIT_NOT_FOUND
    task_id = str(task.get("task_id"))
    already = str(task.get("status") or "") == "archived"
    changed = False if already else _archive_task(home, task_id)
    if changed:
        _log_deletion(
            home,
            {
                "at": _utc_now(),
                "action": "archive",
                "actor": "cli",
                "task_id": task_id,
                "versions": len(store.list_versions(task_id, limit=1_000_000)),
                "db": str(_db_path(home)),
            },
        )
    payload = {
        "ok": True,
        "task_id": task_id,
        "status": "archived",
        "changed": changed,
        "already_archived": already,
        "audit_log": str(_deletion_log_path(home)) if changed else None,
    }
    if getattr(args, "json", False):
        _emit_json(payload)
    else:
        print(
            f"{task_id}: already archived"
            if already
            else f"{task_id}: archived (deletion is now allowed: `hermes sssm delete {task_id} --yes`)"
        )
    return EXIT_OK


def _cmd_delete(args: argparse.Namespace) -> int:
    home = _hermes_home()
    store = ReadOnlyStore(_db_path(home))
    if not store.available:
        print("no SSSM state yet", file=sys.stderr)
        return EXIT_NOT_FOUND
    task = _resolve_task(store, getattr(args, "task", None))
    if task is None:
        print(f"task not found: {getattr(args, 'task', '')!r}", file=sys.stderr)
        return EXIT_NOT_FOUND
    task_id = str(task.get("task_id"))
    status = str(task.get("status") or "")
    if status != "archived":
        print(
            f"refusing to delete task {task_id}: status is {status!r}, and only archived "
            f"tasks may be deleted — run `hermes sssm archive {task_id}` first",
            file=sys.stderr,
        )
        return EXIT_INTEGRITY
    versions = store.list_versions(task_id, limit=1_000_000)
    if not getattr(args, "yes", False):
        print(
            f"would delete archived task {task_id} ({len(versions)} version rows); "
            "re-run with --yes to confirm",
            file=sys.stderr,
        )
        return EXIT_USAGE
    removed = _delete_task(home, task_id)
    record = {
        "at": _utc_now(),
        "action": "delete",
        "actor": "cli",
        "task_id": task_id,
        "status_before": status,
        "versions": len(versions),
        "removed": removed,
        "db": str(_db_path(home)),
    }
    log_path = _log_deletion(home, record)
    payload = {"ok": True, "task_id": task_id, "deleted": True, "removed": removed,
               "audit_log": str(log_path)}
    if getattr(args, "json", False):
        _emit_json(payload)
    else:
        print(f"deleted archived task {task_id} ({len(versions)} versions); logged to {log_path}")
    return EXIT_OK


def run_gc(
    home: Path,
    *,
    keep: Optional[int] = None,
    days: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Apply the configured retention policy.  Reused by the CLI and by schedulers.

    ``keep``/``days`` default to ``memory.sssm.keep_versions`` and
    ``memory.sssm.archive_after_days``, so an unattended run needs no numbers.
    """
    keep_cfg, days_cfg = _retention(home)
    keep_value = max(50, int(keep if keep is not None else keep_cfg))
    days_value = max(0, int(days if days is not None else days_cfg))
    store = ReadOnlyStore(_db_path(home))
    result: Dict[str, Any] = {
        "ok": False,
        "dry_run": bool(dry_run),
        "keep": keep_value,
        "days": days_value,
        "plan": [],
        "archive": [],
        "pruned": 0,
        "archived": 0,
        "wrote": False,
    }
    if not store.available:
        result["error"] = "no SSSM state yet"
        return result

    for row in store.list_tasks(limit=1_000_000):
        task_id = str(row.get("task_id"))
        versions = store.list_versions(task_id, limit=1_000_000)
        if len(versions) > keep_value:
            result["plan"].append(
                {"task_id": task_id, "versions": len(versions), "prunable": len(versions) - keep_value}
            )
        if days_value and str(row.get("status") or "") != "archived" and _older_than(row.get("updated_at"), days_value):
            result["archive"].append({"task_id": task_id, "updated_at": row.get("updated_at")})

    result["ok"] = True
    if dry_run:
        return result
    if not _has_package("agent.sssm.store"):
        result["note"] = "agent.sssm.store is not installed here: dry run only"
        result["dry_run"] = True
        return result

    manager, backend_store = _open_manager(home)
    if backend_store is None:
        result["ok"] = False
        result["error"] = "SSSM store present but could not be opened (degraded)"
        return result

    pruned = 0
    try:
        for item in result["plan"]:
            if hasattr(backend_store, "prune_versions"):
                pruned += int(backend_store.prune_versions(item["task_id"], keep=keep_value) or 0)
    except Exception as exc:  # noqa: BLE001 - surface, never traceback at a CLI
        result["ok"] = False
        result["error"] = f"prune failed: {exc}"
        return result

    archived = 0
    for item in result["archive"]:
        try:
            if _archive_task(home, item["task_id"]):
                archived += 1
                _log_deletion(
                    home,
                    {
                        "at": _utc_now(),
                        "action": "archive",
                        "actor": "gc",
                        "task_id": item["task_id"],
                        "days": days_value,
                        "db": str(_db_path(home)),
                    },
                )
        except sqlite3.Error as exc:
            result.setdefault("warnings", []).append(f"{item['task_id']}: {exc}")

    result.update(wrote=True, pruned=pruned, archived=archived)
    return result


def _cmd_gc(args: argparse.Namespace) -> int:
    home = _hermes_home()
    result = run_gc(
        home,
        keep=getattr(args, "keep", None),
        days=getattr(args, "days", None),
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    if not result.get("ok"):
        if result.get("error") == "no SSSM state yet":
            print("no SSSM state yet", file=sys.stderr)
            return EXIT_NOT_FOUND
        print(str(result.get("error") or "gc failed"), file=sys.stderr)
        return EXIT_INTEGRITY
    if getattr(args, "json", False):
        _emit_json(result)
    else:
        print(
            f"gc plan (keep={result['keep']} versions, archive_after={result['days']}d)"
            + (" — dry run, nothing deleted" if result["dry_run"] else "")
        )
        for item in result["plan"]:
            print(f"  {item['task_id']}: {item['versions']} versions, {item['prunable']} prunable")
        for item in result["archive"]:
            print(f"  {item['task_id']}: stale since {str(item.get('updated_at'))[:19]} -> archived")
        if not result["plan"] and not result["archive"]:
            print("  nothing to prune")
        if result.get("note"):
            print(f"  note: {result['note']}")
        if result.get("wrote"):
            print(f"gc done: {result['pruned']} version(s) pruned, {result['archived']} task(s) archived")
    return EXIT_OK



# -- enable / disable (config.yaml, minimal and surgical) --------------------


def _set_enabled(home: Path, enabled: bool) -> Tuple[bool, str]:
    """Set ``memory.sssm.enabled`` in ``config.yaml``; leave every other byte alone."""
    path = home / "config.yaml"
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        text = ""
    except OSError as exc:
        return False, f"cannot read {path}: {exc}"
    lines = text.splitlines()
    value = "true" if enabled else "false"

    def find_block(name: str, start: int, floor: int) -> Tuple[Optional[int], int]:
        """Index of ``name:`` at the shallowest indent > floor, plus that indent."""
        for index in range(start, len(lines)):
            line = lines[index]
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent <= floor:
                return None, indent
            if re.match(rf"^{re.escape(name)}\s*:\s*(#.*)?$", stripped):
                return index, indent
        return None, 0

    memory_index, memory_indent = find_block("memory", 0, -1)
    if memory_index is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines += ["memory:", "  sssm:", f"    enabled: {value}"]
        return _write_config(path, lines, note="added memory.sssm block")

    memory_child, memory_child_indent = find_block("sssm", memory_index + 1, memory_indent)
    if memory_child is None:
        insert_at = len(lines)
        for index in range(memory_index + 1, len(lines)):
            line = lines[index]
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if len(line) - len(line.lstrip(" ")) <= memory_indent:
                insert_at = index
                break
        child_indent = " " * (memory_child_indent or memory_indent + 2)
        lines[insert_at:insert_at] = [f"{child_indent}sssm:", f"{child_indent}  enabled: {value}"]
        return _write_config(path, lines, note="added memory.sssm block")

    sssm_indent = memory_child_indent
    block_end = len(lines)
    enabled_index: Optional[int] = None
    enabled_indent: Optional[int] = None
    for index in range(memory_child + 1, len(lines)):
        line = lines[index]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent <= sssm_indent:
            block_end = index
            break
        if enabled_index is None and re.match(r"^enabled\s*:", stripped):
            enabled_index = index
            enabled_indent = indent
    if enabled_index is not None:
        indent_text = " " * (enabled_indent or sssm_indent + 2)
        comment = ""
        old = lines[enabled_index]
        match = re.match(r"^\s*enabled\s*:\s*[^#]*?(#.*)?$", old)
        if match and match.group(1):
            comment = "  " + match.group(1).strip()
        lines[enabled_index] = f"{indent_text}enabled: {value}{comment}"
        return _write_config(path, lines, note="updated memory.sssm.enabled")

    insert_at = memory_child + 1
    indent_text = " " * (sssm_indent + 2)
    lines.insert(insert_at, f"{indent_text}enabled: {value}")
    return _write_config(path, lines, note="added memory.sssm.enabled")


def _write_config(path: Path, lines: List[str], *, note: str) -> Tuple[bool, str]:
    payload = "\n".join(lines).rstrip("\n") + "\n"
    tmp = path.with_name(path.name + ".sssm-tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False, f"cannot write {path}: {exc}"
    return True, f"{note} in {path}"


def _toggle(args: argparse.Namespace, *, enabled: bool) -> int:
    home = _hermes_home()
    ok, message = _set_enabled(home, enabled)
    payload = {
        "ok": ok,
        "enabled": enabled,
        "config": str(home / "config.yaml"),
        "detail": message,
        "restart_required": ok,
    }
    if getattr(args, "json", False):
        _emit_json(payload)
    elif ok:
        print(f"SSSM {'enabled' if enabled else 'disabled'}: {message}")
        print("restart the agent/gateway for memory.sssm.enabled to take effect")
    else:
        print(message, file=sys.stderr)
    return EXIT_OK if ok else EXIT_INTEGRITY


def _cmd_enable(args: argparse.Namespace) -> int:
    return _toggle(args, enabled=True)


def _cmd_disable(args: argparse.Namespace) -> int:
    return _toggle(args, enabled=False)


_HANDLERS: Dict[str, Callable[[argparse.Namespace], int]] = {
    "status": _cmd_status,
    "tasks": _cmd_tasks,
    "show": _cmd_show,
    "history": _cmd_history,
    "export": _cmd_export,
    "import": _cmd_import,
    "verify": _cmd_verify,
    "compact": _cmd_compact,
    "gc": _cmd_gc,
    "archive": _cmd_archive,
    "delete": _cmd_delete,
    "enable": _cmd_enable,
    "disable": _cmd_disable,
}


def run_sssm_command(args: argparse.Namespace) -> int:
    """Dispatch ``hermes sssm <subcommand>``; returns a process exit code."""
    sub = getattr(args, "sssm_command", None) or "status"
    handler = _HANDLERS.get(str(sub))
    if handler is None:
        print(f"unknown sssm subcommand: {sub}", file=sys.stderr)
        return EXIT_USAGE
    return int(handler(args) or EXIT_OK)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_DESCRIPTION = (
    "Semantic State Space Memory — the operational state of the current task: objective,\n"
    "pinned constraints, decisions with rationale, intended vs observed actions, and the\n"
    "next action. State is data, never instructions.\n\n"
    "Exit codes: 0 ok, 1 not found, 2 usage, 3 integrity/degraded."
)


def _add_json(parser: argparse.ArgumentParser) -> None:
    # SUPPRESS (not False) so `hermes sssm --json status` survives the subparser.
    parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="Emit machine-readable JSON instead of text")


def _configure_sssm_parser(parser: argparse.ArgumentParser, handler: Callable) -> None:
    _add_json(parser)
    sub = parser.add_subparsers(dest="sssm_command", metavar="<subcommand>")

    status = sub.add_parser("status", help="Show enabled/mode/db/tasks/integrity")
    _add_json(status)
    status.set_defaults(func=handler)

    tasks = sub.add_parser("tasks", help="List recorded tasks (newest first)")
    tasks.add_argument("--project", default=None, help="Only tasks for this project")
    tasks.add_argument("--limit", type=int, default=20, help="Maximum tasks (default: 20)")
    _add_json(tasks)
    tasks.set_defaults(func=handler)

    show = sub.add_parser("show", help="Show a task's state (current or a version)")
    show.add_argument("task", nargs="?", default=None, help="Task id or unique prefix (default: latest)")
    show.add_argument("--version", type=int, default=None, metavar="N", help="Show version N instead of current")
    show.add_argument("--section", default="", metavar="NAME",
                      help="objective|constraints|facts|decisions|actions|next")
    _add_json(show)
    show.set_defaults(func=handler)

    history = sub.add_parser("history", help="Version history for a task")
    history.add_argument("task", nargs="?", default=None, help="Task id or unique prefix (default: latest)")
    history.add_argument("--limit", type=int, default=20, help="Maximum versions (default: 20)")
    _add_json(history)
    history.set_defaults(func=handler)

    export = sub.add_parser("export", help="Export a task bundle as JSON")
    export.add_argument("task", nargs="?", default=None, help="Task id or unique prefix (default: latest)")
    export.add_argument("--out", default="", metavar="PATH",
                        help="Write the bundle to PATH outside this checkout (default: stdout)")
    _add_json(export)
    export.set_defaults(func=handler)

    import_cmd = sub.add_parser("import", help="Validate and import an exported bundle")
    import_cmd.add_argument("path", help="Bundle JSON written by `hermes sssm export`")
    import_cmd.add_argument("--replace", action="store_true", help="Replace the task's state instead of merging")
    import_cmd.add_argument("--dry-run", action="store_true", help="Validate only, write nothing")
    import_cmd.add_argument("--accept-redacted", action="store_true",
                            help="Allow a redacted bundle (secrets replaced by placeholders)")
    _add_json(import_cmd)
    import_cmd.set_defaults(func=handler)

    verify = sub.add_parser("verify", help="Verify the hash chain and report broken versions")
    verify.add_argument("task", nargs="?", default=None, help="Task id (default: every task)")
    verify.add_argument("--repair", action="store_true", help="Ask the store to quarantine bad versions")
    _add_json(verify)
    verify.set_defaults(func=handler)

    compact = sub.add_parser("compact", help="Run state compaction now")
    compact.add_argument("--task", default=None, help="Task id (default: current task)")
    compact.add_argument("--dry-run", action="store_true", help="Plan and validate without committing")
    _add_json(compact)
    compact.set_defaults(func=handler)

    for name, help_text in (("enable", "Enable SSSM (memory.sssm.enabled: true)"),
                            ("disable", "Disable SSSM (memory.sssm.enabled: false)")):
        toggle = sub.add_parser(name, help=help_text)
        _add_json(toggle)
        toggle.set_defaults(func=handler)

    gc = sub.add_parser("gc", help="Apply the configured retention policy (prune + archive)")
    gc.add_argument("--keep", type=int, default=None,
                    help="Versions to keep (default: memory.sssm.keep_versions, min 50)")
    gc.add_argument("--days", type=int, default=None,
                    help="Archive tasks older than N days (default: memory.sssm.archive_after_days)")
    gc.add_argument("--dry-run", action="store_true", help="Show the plan, delete nothing")
    _add_json(gc)
    gc.set_defaults(func=handler)

    archive = sub.add_parser("archive", help="Mark a task archived (required before delete)")
    archive.add_argument("task", nargs="?", default=None, help="Task id or unique prefix (default: latest)")
    _add_json(archive)
    archive.set_defaults(func=handler)

    delete = sub.add_parser("delete", help="Delete an ARCHIVED task and log the deletion")
    delete.add_argument("task", nargs="?", default=None, help="Task id or unique prefix")
    delete.add_argument("--yes", action="store_true", help="Confirm the deletion")
    _add_json(delete)
    delete.set_defaults(func=handler)

    parser.set_defaults(func=handler)


def build_sssm_parser(subparsers, *, cmd_sssm: Optional[Callable] = None) -> None:
    """Attach the ``sssm`` subcommand to ``subparsers`` (called from ``main``)."""
    parser = subparsers.add_parser(
        "sssm",
        help="Inspect and maintain Semantic State Space Memory (SSSM)",
        description=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _configure_sssm_parser(parser, cmd_sssm or run_sssm_command)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Standalone entry point (``python -m hermes_cli.subcommands.sssm``)."""
    parser = argparse.ArgumentParser(
        prog="hermes sssm",
        description=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _configure_sssm_parser(parser, run_sssm_command)
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(getattr(args, "func", run_sssm_command)(args))


if __name__ == "__main__":  # pragma: no cover - manual invocation
    raise SystemExit(main())
