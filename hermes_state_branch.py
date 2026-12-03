"""Agent-state branches (F2) and subagent snapshots (F3).

A *branch* is a self-contained copy of the live ``state.db`` made with
``VACUUM INTO`` and recorded in ``<home>/branches/index.json``.  A *snapshot* is
the same kind of copy, keyed by a subagent run id, that callers open read-only
and delete when the run ends.

Design rules enforced here:

* branch names are ``[A-Za-z0-9_-]{1,64}`` — no separators, no dots, no NULs;
* an existing branch is never overwritten unless ``overwrite=True``;
* nothing is written through a symlink that leaves ``<home>/branches``;
* every produced database is checked with ``PRAGMA integrity_check`` before it
  is promoted into place;
* ``restore_branch`` verifies the branch, takes a safety copy of the live db,
  stages the replacement next to the live file and swaps it with ``os.replace``
  only after removing ``-wal`` / ``-shm`` / ``-journal`` sidecars.

Stdlib only.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

__all__ = [
    "BranchError",
    "InvalidBranchName",
    "BRANCHES_DIRNAME",
    "SNAPSHOTS_DIRNAME",
    "create_branch",
    "list_branches",
    "restore_branch",
    "snapshot_for_subagent",
    "delete_snapshot",
]

BRANCHES_DIRNAME = "branches"
SNAPSHOTS_DIRNAME = "subagent-snapshots"
INDEX_FILENAME = "index.json"

_NAME_RE = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")
_RUN_ID_RE = re.compile(r"\A[A-Za-z0-9._-]{1,128}\Z")
_SQLITE_SIDECARS = ("-wal", "-shm", "-journal")


class BranchError(RuntimeError):
    """A branch/snapshot operation failed and nothing unsafe was done."""


class InvalidBranchName(BranchError, ValueError):
    """The requested branch name is not in the allowed alphabet."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def _validate_name(name: Any) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise InvalidBranchName(
            f"invalid branch name {name!r}: use 1-64 characters from letters, digits, '-' and '_'"
        )
    return name


def _validate_run_id(run_id: Any) -> str:
    if (
        not isinstance(run_id, str)
        or not _RUN_ID_RE.match(run_id)
        or run_id in (".", "..")
    ):
        raise InvalidBranchName(
            f"invalid run id {run_id!r}: use 1-128 characters from letters, digits, '.', '-' and '_'"
        )
    return run_id


def _branches_root(home: str | os.PathLike[str]) -> Path:
    return Path(home) / BRANCHES_DIRNAME


def _snapshots_root(home: str | os.PathLike[str]) -> Path:
    return Path(home) / SNAPSHOTS_DIRNAME


def _ensure_real_dir(root: Path) -> Path:
    """Create ``root`` (if needed) and refuse to operate through a symlinked root."""
    if root.is_symlink():
        raise BranchError(f"refusing to use symlinked directory {str(root)!r}")
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():  # raced into a symlink between the check and mkdir
        raise BranchError(f"refusing to use symlinked directory {str(root)!r}")
    return root


def _contained_file(root: Path, filename: str) -> Path:
    """Return ``root/filename`` after proving it cannot escape ``root`` via symlinks."""
    if root.is_symlink():
        raise BranchError(f"refusing to use symlinked directory {str(root)!r}")
    path = root / filename
    if os.path.islink(path):  # lexists-style: also catches broken links
        raise BranchError(f"refusing to follow symlink {str(path)!r}")
    if os.path.lexists(path):
        real_root = Path(os.path.realpath(root))
        real_path = Path(os.path.realpath(path))
        try:
            real_path.relative_to(real_root)
        except ValueError:
            raise BranchError(
                f"refusing to use {str(path)!r}: it resolves outside {str(root)!r}"
            ) from None
    return path


def _branch_file(home: str | os.PathLike[str], name: str, *, must_exist: bool) -> Path:
    _validate_name(name)
    root = _branches_root(home)
    path = _contained_file(root, f"{name}.db")
    if must_exist and not path.is_file():
        raise BranchError(f"branch {name!r} does not exist at {str(path)!r}")
    return path


def _open_readonly(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise BranchError(f"database not found: {str(path)!r}")
    uri = path.absolute().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=30.0)


def _integrity_problem(path: Path) -> str | None:
    """Return ``None`` when ``path`` passes ``PRAGMA integrity_check``, else the problem."""
    try:
        conn = _open_readonly(path)
    except (sqlite3.Error, OSError) as exc:
        return f"cannot open: {exc}"
    try:
        rows = conn.execute("PRAGMA integrity_check").fetchall()
    except sqlite3.Error as exc:
        return f"integrity_check failed: {exc}"
    finally:
        conn.close()
    values = [str(row[0]) for row in rows]
    if not values:
        return "integrity_check returned no rows"
    if values[0].lower() != "ok":
        return "; ".join(values[:5])
    return None


def _assert_integrity(path: Path, what: str) -> None:
    problem = _integrity_problem(path)
    if problem is not None:
        raise BranchError(f"{what} failed PRAGMA integrity_check: {problem}")


def _vacuum_into(conn: sqlite3.Connection, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(target):
        raise BranchError(f"refusing to overwrite existing file {str(target)!r}")
    try:
        conn.execute("VACUUM INTO ?", (str(target),))
    except sqlite3.Error:
        # Older SQLite builds reject a bound parameter in VACUUM INTO.
        escaped = str(target).replace("'", "''")
        conn.execute(f"VACUUM INTO '{escaped}'")


def _count_messages(conn: sqlite3.Connection) -> int:
    try:
        row = conn.execute("SELECT COUNT(*) FROM messages").fetchone()
    except sqlite3.Error:
        return 0
    return int(row[0]) if row else 0


def _tmp_path(near: Path, label: str) -> Path:
    return near.with_name(f".{near.name}.{label}-{os.getpid()}-{uuid.uuid4().hex}.tmp")


def _fsync_file(path: Path) -> None:
    try:
        with open(path, "rb+") as fh:
            fh.flush()
            os.fsync(fh.fileno())
    except OSError:
        pass


def _remove_sidecars(db_path: Path) -> None:
    for suffix in _SQLITE_SIDECARS:
        sidecar = Path(str(db_path) + suffix)
        if not os.path.lexists(sidecar):
            continue
        try:
            os.remove(sidecar)
        except OSError as exc:
            raise BranchError(
                f"cannot remove {str(sidecar)!r} (writers still active?): {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# index.json
# ---------------------------------------------------------------------------


def _index_path(home: str | os.PathLike[str]) -> Path:
    return _branches_root(home) / INDEX_FILENAME


def _read_index(home: str | os.PathLike[str]) -> list[dict[str, Any]]:
    path = _index_path(home)
    if not path.exists():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BranchError(f"cannot read branch index {str(path)!r}: {exc}") from exc
    if not raw.strip():
        return []
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise BranchError(f"branch index {str(path)!r} is not valid JSON: {exc}") from exc
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise BranchError(f"branch index {str(path)!r} is not a list of records")
    return data


def _write_index(home: str | os.PathLike[str], records: list[dict[str, Any]]) -> None:
    root = _branches_root(home)
    root.mkdir(parents=True, exist_ok=True)
    target = _index_path(home)
    tmp = _tmp_path(target, "index")
    payload = json.dumps(records, indent=2, sort_keys=True) + "\n"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except OSError as exc:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise BranchError(f"cannot write branch index {str(target)!r}: {exc}") from exc


# ---------------------------------------------------------------------------
# F2: branches
# ---------------------------------------------------------------------------


def create_branch(
    conn: sqlite3.Connection,
    home: str | os.PathLike[str],
    name: str,
    note: str = "",
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Copy the live state database ``conn`` points at into ``<home>/branches``.

    Returns the index record ``{path, created, note, messages}``.
    """
    _validate_name(name)
    root = _ensure_real_dir(_branches_root(home))
    path = _contained_file(root, f"{name}.db")

    if os.path.lexists(path):
        if not overwrite:
            raise BranchError(
                f"branch {name!r} already exists at {str(path)!r}; pass overwrite=True to replace it"
            )
        if os.path.islink(path):
            raise BranchError(f"refusing to overwrite symlink {str(path)!r}")

    tmp = _tmp_path(path, "vacuum")
    try:
        _vacuum_into(conn, tmp)
        _assert_integrity(tmp, f"branch {name!r}")
        _fsync_file(tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise

    record = {
        "path": str(path),
        "created": _now_iso(),
        "note": str(note or ""),
        "messages": _count_messages(conn),
    }

    records = [r for r in _read_index(home) if r.get("path") != record["path"]]
    records.append(record)
    _write_index(home, records)
    return record


def list_branches(home: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Return the branch index records, oldest first."""
    return _read_index(home)


def restore_branch(
    home: str | os.PathLike[str],
    name: str,
    state_path: str | os.PathLike[str],
    stop_writers: Callable[[], Any] | None = None,
) -> str:
    """Replace the live state database with branch ``name``.

    Returns the path of the pre-restore safety copy.  ``stop_writers`` is called
    once the branch is verified and before anything is copied, so it must close
    or quiesce every writer of ``state_path``.
    """
    _validate_name(name)
    branch = _branch_file(home, name, must_exist=True)
    _assert_integrity(branch, f"branch {name!r}")

    live = Path(state_path)
    if os.path.islink(live):
        raise BranchError(f"refusing to restore onto symlinked state db {str(live)!r}")
    if not live.is_file():
        raise BranchError(f"live state db not found: {str(live)!r}")

    if stop_writers is not None:
        stop_writers()

    root = _ensure_real_dir(_branches_root(home))
    safety = _contained_file(
        root, f"pre-restore-{name}-{_stamp()}-{uuid.uuid4().hex[:8]}.db"
    )
    safety_tmp = _tmp_path(safety, "vacuum")
    try:
        conn = sqlite3.connect(str(live), timeout=30.0, isolation_level=None)
        try:
            _vacuum_into(conn, safety_tmp)
        finally:
            conn.close()
        _assert_integrity(safety_tmp, "pre-restore safety copy")
        _fsync_file(safety_tmp)
        os.replace(safety_tmp, safety)
    except BaseException:
        for leftover in (safety_tmp, safety):
            try:
                os.remove(leftover)
            except OSError:
                pass
        raise

    staging = live.with_name(f".{live.name}.restore-{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(branch, staging)
        _assert_integrity(staging, "staged restore")
        _fsync_file(staging)
        _remove_sidecars(live)
        os.replace(staging, live)
    except BaseException:
        try:
            os.remove(staging)
        except OSError:
            pass
        raise
    return str(safety)


# ---------------------------------------------------------------------------
# F3: subagent snapshots
# ---------------------------------------------------------------------------


def snapshot_for_subagent(
    conn: sqlite3.Connection,
    home: str | os.PathLike[str],
    run_id: str,
) -> str:
    """Write a private snapshot of ``conn`` for subagent run ``run_id``; return its path."""
    _validate_run_id(run_id)
    root = _ensure_real_dir(_snapshots_root(home))
    path = _contained_file(root, f"{run_id}.db")
    tmp = _tmp_path(path, "vacuum")
    try:
        _vacuum_into(conn, tmp)
        _assert_integrity(tmp, f"snapshot {run_id!r}")
        _fsync_file(tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return str(path)


def delete_snapshot(home: str | os.PathLike[str], run_id: str) -> bool:
    """Delete the snapshot for ``run_id`` (plus sidecars); return whether anything was removed."""
    _validate_run_id(run_id)
    root = _snapshots_root(home)
    path = _contained_file(root, f"{run_id}.db")
    removed = False
    targets: Iterable[Path] = [path] + [
        Path(str(path) + suffix) for suffix in _SQLITE_SIDECARS
    ]
    for target in targets:
        if os.path.lexists(target):
            try:
                os.remove(target)
                removed = True
            except OSError as exc:
                raise BranchError(f"cannot remove snapshot file {str(target)!r}: {exc}") from exc
    # Stale staging files from an interrupted snapshot of this run.
    for leftover in root.glob(f".{run_id}.db.vacuum-*.tmp"):
        try:
            os.remove(leftover)
            removed = True
        except OSError as exc:
            raise BranchError(f"cannot remove {str(leftover)!r}: {exc}") from exc
    try:
        root.rmdir()
    except OSError:
        pass
    return removed
