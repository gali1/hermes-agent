"""Tests for agent-state branches (F2) and subagent snapshots (F3).

Everything runs against ``tmp_path``; the real state.db is never touched.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from hermes_state_branch import (
    BranchError,
    InvalidBranchName,
    create_branch,
    delete_snapshot,
    list_branches,
    restore_branch,
    snapshot_for_subagent,
)


def _make_db(path: Path, rows: int = 2) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, content TEXT)")
    conn.executemany(
        "INSERT INTO messages (content) VALUES (?)",
        [(f"message {i}",) for i in range(rows)],
    )
    conn.commit()
    return conn


def _count(path: Path) -> int:
    conn = sqlite3.connect(str(path))
    try:
        return int(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0])
    finally:
        conn.close()


def _integrity(path: Path) -> str:
    conn = sqlite3.connect(str(path))
    try:
        return str(conn.execute("PRAGMA integrity_check").fetchone()[0])
    finally:
        conn.close()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _home(tmp_path: Path) -> Path:
    home = tmp_path / "hermes-home"
    home.mkdir()
    return home


def test_create_and_list(tmp_path: Path) -> None:
    home = _home(tmp_path)
    db = home / "state.db"
    conn = _make_db(db, rows=3)
    try:
        record = create_branch(conn, home, "base", note="initial")
        assert record["messages"] == 3
        assert record["note"] == "initial"
        branch_path = home / "branches" / "base.db"
        assert record["path"] == str(branch_path)
        assert branch_path.is_file()
        assert _integrity(branch_path) == "ok"
        assert _count(branch_path) == 3

        index_path = home / "branches" / "index.json"
        assert json.loads(index_path.read_text(encoding="utf-8")) == [record]
        assert list_branches(home) == [record]

        second = create_branch(conn, home, "after-edit")
        assert [r["path"] for r in list_branches(home)] == [record["path"], second["path"]]

        with pytest.raises(BranchError, match="already exists"):
            create_branch(conn, home, "base")
        replaced = create_branch(conn, home, "base", note="replaced", overwrite=True)
        assert replaced["note"] == "replaced"
        records = list_branches(home)
        assert len(records) == 2
        assert [r["note"] for r in records if r["path"] == record["path"]] == ["replaced"]
    finally:
        conn.close()


def test_restore_returns_valid_safety_copy(tmp_path: Path) -> None:
    home = _home(tmp_path)
    db = home / "state.db"
    conn = _make_db(db, rows=2)
    create_branch(conn, home, "clean")
    # Diverge the live db after the branch was taken.
    conn.execute("INSERT INTO messages (content) VALUES ('post-branch')")
    conn.commit()
    conn.close()

    calls: list[str] = []
    safety = restore_branch(home, "clean", db, stop_writers=lambda: calls.append("stopped"))
    assert calls == ["stopped"]

    safety_path = Path(safety)
    assert safety_path.is_file()
    assert safety_path.parent == home / "branches"
    assert _integrity(safety_path) == "ok"
    # Safety copy holds the pre-restore (diverged) state...
    assert _count(safety_path) == 3
    # ...and the live db is back to the branch contents.
    assert _count(db) == 2
    assert _integrity(db) == "ok"
    for suffix in ("-wal", "-shm", "-journal"):
        assert not Path(str(db) + suffix).exists()

    with pytest.raises(BranchError, match="does not exist"):
        restore_branch(home, "missing", db)


def test_corrupt_branch_refused_and_live_untouched(tmp_path: Path) -> None:
    home = _home(tmp_path)
    db = home / "state.db"
    conn = _make_db(db, rows=4)
    create_branch(conn, home, "good")
    conn.close()

    live_hash_before = _sha256(db)
    live_bytes_before = db.read_bytes()

    corrupt = home / "branches" / "good.db"
    corrupt.write_bytes(b"this is not a sqlite database\n" * 512)

    with pytest.raises(BranchError, match="integrity_check"):
        restore_branch(home, "good", db)

    live_hash_after = _sha256(db)
    assert live_hash_after == live_hash_before
    assert db.read_bytes() == live_bytes_before
    assert not list((home / "branches").glob("pre-restore-*.db"))
    assert not list(db.parent.glob(f".{db.name}.restore-*.tmp"))
    print(f"[evidence] corrupt branch refusal -> BranchError (integrity_check)")
    print(f"[evidence] live state.db sha256 before={live_hash_before}")
    print(f"[evidence] live state.db sha256 after ={live_hash_after}")
    print(f"[evidence] live state.db untouched={live_hash_after == live_hash_before}")


@pytest.mark.parametrize(
    "bad_name",
    ["", "a/b", "a\\b", "..", ".", "a b", "a.db", "name:1", "ümlaut", "x" * 65, "a\nb"],
)
def test_bad_names_refused(tmp_path: Path, bad_name: str) -> None:
    home = _home(tmp_path)
    db = home / "state.db"
    conn = _make_db(db, rows=1)
    try:
        with pytest.raises(InvalidBranchName):
            create_branch(conn, home, bad_name)
        with pytest.raises(InvalidBranchName):
            restore_branch(home, bad_name, db)
        assert list_branches(home) == []
        assert not (home / "branches").exists()
    finally:
        conn.close()


def test_bad_run_ids_refused(tmp_path: Path) -> None:
    home = _home(tmp_path)
    db = home / "state.db"
    conn = _make_db(db, rows=1)
    try:
        for bad_run_id in ["", "..", ".", "a/b", "a\\b", "a b", "x" * 129, "run\n1"]:
            with pytest.raises(InvalidBranchName):
                snapshot_for_subagent(conn, home, bad_run_id)
            with pytest.raises(InvalidBranchName):
                delete_snapshot(home, bad_run_id)
        assert not (home / "subagent-snapshots").exists()
    finally:
        conn.close()


def test_snapshot_create_delete_leaves_nothing(tmp_path: Path) -> None:
    home = _home(tmp_path)
    db = home / "state.db"
    conn = _make_db(db, rows=2)
    try:
        path = Path(snapshot_for_subagent(conn, home, "run-abc.123"))
        assert path.is_file()
        assert path.parent == home / "subagent-snapshots"
        assert path.name == "run-abc.123.db"
        assert _integrity(path) == "ok"
        assert _count(path) == 2

        assert delete_snapshot(home, "run-abc.123") is True
        assert not path.exists()
        assert not Path(str(path) + "-wal").exists()
        assert not Path(str(path) + "-shm").exists()
        assert not (home / "subagent-snapshots").exists()

        assert delete_snapshot(home, "run-abc.123") is False
    finally:
        conn.close()


def test_branch_symlink_outside_home_refused(tmp_path: Path) -> None:
    home = _home(tmp_path)
    db = home / "state.db"
    conn = _make_db(db, rows=1)
    create_branch(conn, home, "real")
    conn.close()

    outside = tmp_path / "outside.db"
    outside.write_bytes(b"outside")

    link = home / "branches" / "linked.db"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform/user")

    with pytest.raises(BranchError, match="symlink"):
        restore_branch(home, "linked", db)
    assert outside.read_bytes() == b"outside"
    assert _integrity(db) == "ok"
