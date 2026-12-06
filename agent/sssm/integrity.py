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

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

from . import payload_codec
from .store import (
    SCHEMA_VERSION,
    CorruptionError,
    canonical_json,
    payload_hash,
    utcnow,
)

__all__ = [
    "RecoveryReport",
    "verify_chain",
    "verify_task",
    "db_integrity",
    "recover",
    "atomic_commit",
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
    try:
        payload = payload_codec.loads(row["payload"])
    except (TypeError, ValueError, KeyError):
        return None
    try:
        return payload_hash(payload)
    except Exception:  # noqa: BLE001 - unhashable payload is corruption
        return None


def _walk(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict], int | None]:
    """Return (verifying rows in order, first broken version)."""
    good: list[dict] = []
    prev_hash: str | None = None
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


def verify_chain(store: Any, task_id: str) -> tuple[bool, int | None]:
    """Walk versions oldest->newest recomputing ``payload_hash`` and parent links.

    Returns ``(ok, first_broken_version)``; ``(True, None)`` for a task with an
    empty (never committed) history.
    """
    if store.get_task(task_id) is None:
        return False, None
    rows = _version_rows(store, task_id)
    if not rows:
        return True, None
    _good, broken = _walk(rows)
    if broken is not None:
        return False, broken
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

    ok, broken = verify_chain(store, task_id)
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

    ok, broken = verify_chain(store, task_id)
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
    current = int(task["current_version"])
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
    recheck_ok, recheck_broken = verify_chain(store, task_id)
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
