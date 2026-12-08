"""SSSM integrity: hash-chain verification, SQLite integrity checks, recovery.

The one invariant that matters here: **a failed or unverifiable write never
replaces the last known-good version**.  Corruption is detected, quarantined
(``sssm_versions.quarantined = 1``) and reported -- never deleted, never
silently dropped.

Quarantined rows are excluded from chain validation: the recovered version is
appended with ``parent_hash`` = the last verifying version's payload hash, so
the live chain stays contiguous while the damaged rows remain on disk for
forensics.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

from . import payload_codec

#: Optional native accelerator (rust/hermes_native).  ``HERMES_NATIVE=0`` forces
#: the pure-Python path; any import/runtime problem falls back automatically.
#: Only ``payload_hash`` is used here: ``verify_chain`` returns just an ok/version
#: verdict, while ``_walk``/``_walk_from`` must also return the verifying rows
#: (``recover`` consumes them) and may start from a known ``prev_hash`` (tail
#: walk) on rows whose payloads are still compressed blobs.  Forcing it would
#: change those semantics, so the walk stays Python and only the expensive
#: per-row hash recomputation is accelerated.
_NATIVE = os.environ.get("HERMES_NATIVE", "1") != "0"
try:
    if not _NATIVE:
        raise ImportError
    from hermes_native import payload_hash as _native_payload_hash
except Exception:  # pragma: no cover - optional accelerator
    _native_payload_hash = None
from .store import (
    SCHEMA_VERSION,
    CorruptionError,
    canonical_json,
    payload_hash,
    utcnow,
)

__all__ = [
    "RecoveryReport",
    "atomic_commit",
    "db_integrity",
    "recover",
    "verify_chain",
    "verify_task",
]

_CHILD_TABLES = (
    ("sssm_requirements", "requirements"),
    ("sssm_claims", "claims"),
    ("sssm_decisions", "decisions"),
    ("sssm_actions", "actions"),
    ("sssm_artifacts", "artifacts"),
    ("sssm_conflicts", "conflicts"),
)


@dataclass
class RecoveryReport:
    task_id: str
    state: dict | None = None
    action: str = "ok"  # ok | recovered_previous | checkpoint_restored | corrupt
    verified_version: int | None = None
    broken_at: int | None = None
    declined_versions: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.action == "ok"

    @property
    def recovered(self) -> bool:
        return self.action in ("recovered_previous", "checkpoint_restored")

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "action": self.action,
            "verified_version": self.verified_version,
            "broken_at": self.broken_at,
            "declined_versions": list(self.declined_versions),
            "notes": list(self.notes),
            "state_version": (self.state or {}).get("version"),
        }


# ---------------------------------------------------------------------------
# transactions
# ---------------------------------------------------------------------------


def atomic_commit(conn: sqlite3.Connection, fn: Callable[[sqlite3.Connection], Any]) -> Any:
    """Run ``fn(conn)`` in one transaction: BEGIN IMMEDIATE / COMMIT / ROLLBACK.

    Nested use is safe -- an already-open transaction gets a SAVEPOINT instead
    of a second (illegal) BEGIN.
    """
    if conn.in_transaction:
        conn.execute("SAVEPOINT sssm_atomic")
        try:
            result = fn(conn)
        except BaseException:
            conn.execute("ROLLBACK TO sssm_atomic")
            conn.execute("RELEASE sssm_atomic")
            raise
        conn.execute("RELEASE sssm_atomic")
        return result

    conn.execute("BEGIN IMMEDIATE")
    try:
        result = fn(conn)
    except BaseException:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    conn.execute("COMMIT")
    return result


# ---------------------------------------------------------------------------
# chain verification
# ---------------------------------------------------------------------------


def _version_rows(store: Any, task_id: str) -> list[dict]:
    return store.read_sql(
        "SELECT version, parent_hash, payload, payload_hash, quarantined, kind "
        "FROM sssm_versions WHERE task_id = ? ORDER BY version ASC",
        (task_id,),
    )


def _row_hash(row: Mapping[str, Any]) -> str | None:
    # Native ``payload_hash`` consumes the *plain JSON text*.  ``payload_codec.decode``
    # is the same decompression the Python path performs, so hashing the decoded
    # document is byte-identical.  We only take the native result when it agrees
    # with the stored hash: that is the common valid-row fast path.  Any native
    # error, or a disagreement (tampering *or* the documented Rust/Python float
    # formatting gap, e.g. ``1e-07`` vs ``1e-7``), falls through to Python, which
    # stays authoritative.  Stored bytes, hash format and chain order are unchanged.
    if _native_payload_hash is not None:
        try:
            native = _native_payload_hash(payload_codec.decode(row["payload"]))
        except Exception:  # pragma: no cover - accelerator fallback
            native = None
        if native is not None and native == row.get("payload_hash"):
            return native
    try:
        payload = payload_codec.loads(row["payload"])
    except (TypeError, ValueError, KeyError):
        return None
    try:
        return payload_hash(payload)
    except Exception:  # unhashable payload is corruption
        return None


def _walk_from(rows: Sequence[Mapping[str, Any]], prev_hash: str | None) -> tuple[list[dict], int | None]:
    """Walk ``rows`` oldest->newest from a known ``prev_hash``; return (good, first broken)."""
    good: list[dict] = []
    for row in rows:
        version = int(row["version"])
        if int(row.get("quarantined") or 0):
            continue
        recomputed = _row_hash(row)
        if recomputed is None or recomputed != row["payload_hash"]:
            return good, version
        if version == 1 and row["parent_hash"]:
            return good, version
        if prev_hash is not None and row["parent_hash"] != prev_hash:
            return good, version
        prev_hash = row["payload_hash"]
        good.append(dict(row))
    return good, None


def _walk(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict], int | None]:
    """Return (verifying rows in order, first broken version)."""
    return _walk_from(rows, None)


# ---------------------------------------------------------------------------
# verification bookkeeping
# ---------------------------------------------------------------------------
#
# Re-walking a long chain is expensive: one task here holds 1,387 versions / 336 MB of payload,
# and ``manager.load`` calls this on every store open, on the gateway's event loop. Recomputing
# every payload hash each time blocked the loop long enough for the shutdown watchdog to exit the
# gateway. A verified (version, hash) is therefore remembered per task, in-process and in a sidecar
# next to the store, so:
#   * an unchanged head returns without touching a payload;
#   * a new version verifies only the rows past the last verified head;
#   * anything else (rewritten history, lowered head) forces a full walk;
#   * a missing/unreadable sidecar merely costs a full walk, never a false "ok".
# Explicit deep checks keep the old behaviour: ``verify_chain(..., full=True)`` (used by
# ``verify_task``) always walks every row.

_CHAIN_CACHE_LOCK = threading.Lock()
_CHAIN_CACHE: dict[tuple[str, str], tuple[int, str | None]] = {}
_SIDECAR_SUFFIX = ".chain.json"
# Commit-time remembers update the in-process cache immediately but hit the disk at most this
# often per (db, task). A stale sidecar only costs a short tail walk on the next cold start.
_SIDECAR_MIN_INTERVAL = 5.0
_SIDECAR_LAST: dict[tuple[str, str], float] = {}


def _sidecar_path(db_path: str) -> str:
    return db_path + _SIDECAR_SUFFIX


def _sidecar_read(db_path: str) -> dict:
    try:
        with open(_sidecar_path(db_path), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _sidecar_write(db_path: str, task_id: str, version: int, head_hash: str | None) -> None:
    data = _sidecar_read(db_path)
    tasks = data.get("tasks")
    if not isinstance(tasks, dict):
        tasks = {}
    key = str(task_id)
    entry = tasks.get(key)
    if not isinstance(entry, dict):
        entry = {}
    # Preserve keys this engine does not own (a sibling implementation's ``stamp`` is one):
    # the sidecar is shared state, and dropping an unknown field would invalidate its cache.
    entry["version"] = int(version)
    entry["hash"] = head_hash
    tasks[key] = entry
    data["tasks"] = tasks
    target = _sidecar_path(db_path)
    tmp = ""
    try:
        # Unique temp + replace: atomic for readers, and two processes cannot collide on one
        # fixed ``.tmp`` name. fsync before replace so a power loss cannot leave a truncated
        # sidecar where a valid one used to be.
        directory = os.path.dirname(target) or "."
        fd, tmp = tempfile.mkstemp(
            prefix=os.path.basename(target) + ".", suffix=".tmp", dir=directory)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except OSError:
        with suppress(OSError):
            if tmp:
                os.unlink(tmp)


def _head(store: Any, task_id: str) -> tuple[int, str | None]:
    rows = store.read_sql(
        "SELECT version, payload_hash FROM sssm_versions "
        "WHERE task_id = ? AND COALESCE(quarantined, 0) = 0 ORDER BY version DESC LIMIT 1",
        (task_id,),
    )
    if not rows:
        return 0, None
    return int(rows[0]["version"]), rows[0]["payload_hash"]


def _remember(
    store: Any, task_id: str, version: int, head_hash: str | None, *, flush: bool = True
) -> None:
    db_path = getattr(store, "db_path", None)
    if not db_path:
        return
    key = (str(db_path), task_id)
    with _CHAIN_CACHE_LOCK:
        _CHAIN_CACHE[key] = (int(version), head_hash)
        now = time.monotonic()
        last = _SIDECAR_LAST.get(key)
        if not flush and last is not None and now - last < _SIDECAR_MIN_INTERVAL:
            return
        _SIDECAR_LAST[key] = now
    _sidecar_write(str(db_path), task_id, version, head_hash)


def _recall(store: Any, task_id: str) -> tuple[int, str | None] | None:
    db_path = getattr(store, "db_path", None)
    if not db_path:
        return None
    key = (str(db_path), task_id)
    with _CHAIN_CACHE_LOCK:
        cached = _CHAIN_CACHE.get(key)
    if cached is not None:
        return cached
    entry = _sidecar_read(str(db_path)).get("tasks", {}).get(str(task_id))
    if not isinstance(entry, dict):
        return None
    try:
        return int(entry["version"]), entry.get("hash")
    except (KeyError, TypeError, ValueError):
        return None


def remember_verified(store: Any, task_id: str, version: int, head_hash: str | None) -> None:
    """Record a version this process just committed when its parent was already trusted.

    A commit proves the new row hashes to ``head_hash`` and chains onto the CAS parent, but the
    cached head is only safe to advance when the sidecar/cache already held that parent. A cold
    sidecar, a foreign writer or a recovery commit falls back to the normal tail/full walk.
    """
    try:
        version = int(version)
        known = _recall(store, task_id)
        rows = store.read_sql(
            "SELECT parent_hash, payload_hash FROM sssm_versions "
            "WHERE task_id = ? AND version = ?",
            (task_id, version),
        )
        if not rows or rows[0]["payload_hash"] != head_hash:
            return
        parent = rows[0]["parent_hash"] or None
        if known is None:
            trusted = version == 1 and parent is None
        else:
            trusted = known[0] == version - 1 and (known[1] or None) == parent
        # Only extend a chain this process already verified. A cold sidecar, a foreign writer or a
        # recovery commit (parent != previous head) falls back to the normal tail/full walk.
        if trusted:
            _remember(store, task_id, version, head_hash, flush=False)
    except (OSError, TypeError, ValueError, KeyError, sqlite3.Error):
        pass


def _recent_rows_verified(store: Any, task_id: str, limit: int = 8) -> bool:
    """Recompute the newest rows even when the sidecar head is trusted.

    Cheap (a handful of rows) and catches a tampered newest payload before the
    session serves it; older history remains covered by the daily full verify and
    explicit ``verify_task`` deep checks.
    """
    try:
        rows = store.read_sql(
            "SELECT version, parent_hash, payload, payload_hash, quarantined, kind "
            "FROM sssm_versions WHERE task_id = ? AND COALESCE(quarantined, 0) = 0 "
            "ORDER BY version DESC LIMIT ?",
            (task_id, max(1, int(limit))),
        )
    except Exception:
        return False
    if not rows:
        return True
    window = list(reversed(rows))
    _good, broken = _walk_from(window, window[0]["parent_hash"] or None)
    return broken is None


def verify_chain(store: Any, task_id: str, *, full: bool = False) -> tuple[bool, int | None]:
    """Walk versions oldest->newest recomputing ``payload_hash`` and parent links.

    Returns ``(ok, first_broken_version)``; ``(True, None)`` for a task with an
    empty (never committed) history. A previously verified head is reused (in-process and via the
    store sidecar) so an unchanged chain costs one indexed read; when the head advanced, only the
    rows past it are walked. ``full=True`` always walks every row (explicit deep verification).
    """
    if store.get_task(task_id) is None:
        return False, None
    head_version, head_hash = _head(store, task_id)
    if head_version == 0:
        _remember(store, task_id, 0, None)
        return True, None

    if not full:
        known = _recall(store, task_id)
        if known is not None:
            known_version, known_hash = known
            if known_version == head_version and known_hash == head_hash:
                return True, None
            if known_version < head_version:
                # Only the rows past the verified head are new; they must chain onto it.
                tail = store.read_sql(
                    "SELECT version, parent_hash, payload, payload_hash, quarantined, kind "
                    "FROM sssm_versions WHERE task_id = ? AND version > ? ORDER BY version ASC",
                    (task_id, known_version),
                )
                _good, broken = _walk_from(tail, known_hash)
                if broken is None:
                    _remember(store, task_id, head_version, head_hash)
                    return True, None
                # A broken tail may still be a broken chain overall: fall through to the full walk
                # so the reported version is the true first offender.
    rows = _version_rows(store, task_id)
    if not rows:
        _remember(store, task_id, 0, None)
        return True, None
    _good, broken = _walk(rows)
    if broken is not None:
        return False, broken
    _remember(store, task_id, head_version, head_hash)
    return True, None


def verify_task(store: Any, task_id: str, *, steps: int = 5) -> dict:
    """Verify one task: drain pending writes, then chain + structural invariants."""
    drained = True
    for _ in range(max(1, int(steps))):
        if store.drain(timeout=0.2):
            drained = True
            break
        drained = False

    task = store.get_task(task_id)
    result: dict[str, Any] = {
        "task_id": task_id,
        "ok": False,
        "drained": drained,
        "exists": task is not None,
        "hash_chain_ok": False,
        "broken_at": None,
        "current_version": None,
        "max_version": None,
        "gapless": False,
        "current_matches_max": False,
        "quarantined": [],
        "notes": [],
    }
    if task is None:
        result["notes"].append("task_not_found")
        return result

    rows = _version_rows(store, task_id)
    versions = [int(r["version"]) for r in rows]
    current = int(task["current_version"])
    max_version = max(versions) if versions else 0
    result["current_version"] = current
    result["max_version"] = max_version
    # a legally pruned history starts above 1; gaps *inside* the surviving range
    # are still corruption.
    result["history_starts_at"] = versions[0] if versions else None
    result["gapless"] = (
        bool(versions) and versions == list(range(versions[0], max_version + 1))
    ) or not versions
    result["current_matches_max"] = current == max_version
    result["quarantined"] = [int(r["version"]) for r in rows if int(r["quarantined"] or 0)]
    if not result["gapless"]:
        result["notes"].append("version_gap")
    elif versions and versions[0] > 1:
        result["notes"].append("pruned_prefix")

    ok, broken = verify_chain(store, task_id, full=True)
    result["hash_chain_ok"] = ok
    result["broken_at"] = broken
    if not ok:
        result["notes"].append("hash_chain_broken")
    if not result["current_matches_max"]:
        result["notes"].append("current_version_mismatch")

    result["ok"] = bool(
        ok and result["gapless"] and result["current_matches_max"] and drained
    )
    return result


# ---------------------------------------------------------------------------
# sqlite-level integrity
# ---------------------------------------------------------------------------


def db_integrity(store: Any) -> dict:
    """``PRAGMA integrity_check`` + ``foreign_key_check`` + orphan / gap scan."""
    base = store.integrity_check()
    out: dict[str, Any] = {
        "ok": bool(base.get("ok")),
        "db_path": base.get("db_path"),
        "integrity_check": base.get("integrity_check", []),
        "foreign_key_violations": base.get("foreign_key_violations", []),
        "orphans": {},
        "version_gaps": [],
        "current_version_mismatches": [],
        "quarantined_versions": 0,
    }

    for table, label in _CHILD_TABLES:
        try:
            n = store.read_sql(
                f"SELECT count(*) AS n FROM {table} c "
                f"WHERE c.task_id <> '' AND NOT EXISTS "
                f"(SELECT 1 FROM sssm_tasks t WHERE t.task_id = c.task_id)"
            )[0]["n"]
        except sqlite3.Error:
            n = -1
        out["orphans"][label] = int(n)
        if n:
            out["ok"] = False

    try:
        out["quarantined_versions"] = int(
            store.read_sql("SELECT count(*) AS n FROM sssm_versions WHERE quarantined = 1")[0]["n"]
        )
        tasks = store.read_sql("SELECT task_id, current_version FROM sssm_tasks")
        for task in tasks:
            rows = store.read_sql(
                "SELECT version FROM sssm_versions WHERE task_id = ? ORDER BY version ASC",
                (task["task_id"],),
            )
            versions = [int(r["version"]) for r in rows]
            max_version = max(versions) if versions else 0
            contiguous = (
                not versions or versions == list(range(versions[0], max_version + 1))
            )
            if not contiguous:
                out["version_gaps"].append(task["task_id"])
            if int(task["current_version"]) != max_version:
                out["current_version_mismatches"].append(task["task_id"])
        if out["version_gaps"] or out["current_version_mismatches"]:
            out["ok"] = False
    except sqlite3.Error as exc:
        out.setdefault("errors", []).append(str(exc))
        out["ok"] = False

    out["sqlite_ok"] = bool(base.get("ok"))
    return out


# ---------------------------------------------------------------------------
# recovery
# ---------------------------------------------------------------------------


def _safe_read(store: Any, task_id: str, version: int) -> dict | None:
    try:
        return store.read_state(task_id, version, verify=False)
    except (CorruptionError, sqlite3.Error, ValueError):
        return None


def _restore(store: Any, task_id: str, target: Mapping[str, Any], *, kind_reason: str
             ) -> tuple[dict | None, int | None, list[str]]:
    """Append ``target``'s payload as the new current version (nothing deleted)."""
    notes: list[str] = []
    payload = _safe_read(store, task_id, int(target["version"]))
    if payload is None:
        return None, None, ["target_payload_unreadable"]
    payload = dict(payload)
    payload["updated_at"] = utcnow()

    for attempt in range(3):
        task = store.get_task(task_id) or {}
        current = int(task.get("current_version") or 0)
        payload["version"] = current + 1
        result = store.commit_state(
            task_id=task_id,
            expected_version=current,
            payload=payload,
            kind="recovery",
            reason=kind_reason,
            actor="system",
            parent_hash=target["payload_hash"],
        )
        if result.committed:
            state = _safe_read(store, task_id, result.version)
            return state, result.version, notes
        if not result.conflict:
            return None, None, [f"recovery_commit_failed:{result.reason}"]
        notes.append(f"recovery_cas_retry:{attempt + 1}")
    return None, None, notes + ["recovery_commit_conflicted"]


def recover(store: Any, task_id: str, *, config: Any = None) -> RecoveryReport:
    """Verify -> fall back to checkpoint / newest verifying version -> quarantine.

    Never deletes a row; declined versions are flagged ``quarantined = 1`` and a
    new ``recovery`` version carrying the last known-good payload becomes
    current.
    """
    task = store.get_task(task_id)
    if task is None:
        return RecoveryReport(task_id, None, "corrupt", None, None, [], ["task_not_found"])

    # Sidecar-aware incremental walk plus a cheap re-check of the newest rows:
    # a tampered latest payload is caught even when its stored hash is unchanged.
    # Older history is covered by the daily full verify and explicit verify_task().
    ok, broken = verify_chain(store, task_id)
    if ok and not _recent_rows_verified(store, task_id):
        ok, broken = False, None
    if ok:
        payload = _safe_read(store, task_id, int(task["current_version"]))
        if payload is not None:
            return RecoveryReport(
                task_id,
                payload,
                "ok",
                int(task["current_version"]),
                None,
                [],
                [],
            )
        broken = int(task["current_version"])

    rows = _version_rows(store, task_id)
    good, first_bad = _walk(rows)
    broken_at = broken if broken is not None else first_bad
    checkpoint = int(task.get("checkpoint_version") or 0)

    target: dict | None = None
    action = "corrupt"
    notes: list[str] = []

    good_by_version = {int(r["version"]): r for r in good}
    if checkpoint and checkpoint in good_by_version:
        target = good_by_version[checkpoint]
        action = "checkpoint_restored"
        notes.append(f"checkpoint_verified:{checkpoint}")
    elif good:
        target = good[-1]
        action = "recovered_previous"
        notes.append(f"last_verified_version:{target['version']}")

    if target is None:
        notes.append("no_verifying_version")
        report = RecoveryReport(task_id, None, "corrupt", None, broken_at, [], notes)
        store.set_meta("last_recovery", report.to_dict())
        store.append_event("recovery_failed", {"task_id": task_id, "broken_at": broken_at})
        return report

    target_version = int(target["version"])
    declined = [
        int(r["version"])
        for r in rows
        if int(r["version"]) > target_version and not int(r["quarantined"] or 0)
    ]
    quarantined = 0
    if declined:
        quarantined = store.quarantine_versions(
            task_id, declined, note=f"recovery from v{target_version}"
        )
        notes.append(f"quarantined:{quarantined}")

    state, new_version, extra = _restore(
        store,
        task_id,
        target,
        kind_reason=f"recovery:{action}:from_v{target_version}",
    )
    notes.extend(extra)
    if state is None:
        report = RecoveryReport(
            task_id, None, "corrupt", None, broken_at, declined, notes + ["restore_failed"]
        )
        store.set_meta("last_recovery", report.to_dict())
        store.append_event("recovery_failed", {"task_id": task_id, "broken_at": broken_at})
        return report

    # a restore is only trusted if the new chain verifies end to end
    recheck_ok, recheck_broken = verify_chain(store, task_id, full=True)
    if not recheck_ok:
        notes.append(f"post_recovery_chain_broken:{recheck_broken}")

    report = RecoveryReport(
        task_id,
        state,
        action,
        new_version,
        broken_at,
        declined,
        notes,
    )
    store.set_meta("last_recovery", report.to_dict())
    store.append_event(
        "recovery",
        {
            "task_id": task_id,
            "action": action,
            "broken_at": broken_at,
            "from_version": target_version,
            "new_version": new_version,
            "declined": declined,
            "at": utcnow(),
        },
    )
    return report
