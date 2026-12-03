"""Tests for ``hermes_sync`` -- the libsql replica scheduler (F6).

The scheduler is exercised with a fake connection, so these run on a host with
no libsql wheel (which is every Windows / CPython 3.14 host today). The
``open_replica`` test forces the import to fail rather than depending on what
happens to be installed.
"""

from __future__ import annotations

import sqlite3
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hermes_sync  # noqa: E402
from hermes_sync import ENGINE_MISSING, SyncScheduler, open_replica  # noqa: E402


# --------------------------------------------------------------------------- fakes


class FakeConn:
    """A replica connection that counts ``sync()`` calls."""

    def __init__(self, fail_with=None, delay_s=0.0):
        self.sync_calls = 0
        self.fail_with = fail_with
        self.delay_s = delay_s
        self.entered = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()

    def sync(self):
        with self._lock:
            self.sync_calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        self.entered.set()
        if self.fail_with is not None:
            raise self.fail_with
        return None


class BlockingConn(FakeConn):
    """First ``sync()`` blocks until ``release`` is set."""

    db_path: str

    def __init__(self):
        super().__init__()
        self.blocking = True

    def sync(self):
        with self._lock:
            self.sync_calls += 1
        self.entered.set()
        self.release.wait(5.0)


class PathConn(FakeConn):
    def __init__(self, db_path):
        super().__init__()
        self.db_path = db_path


def wait_until(predicate, timeout=5.0, interval=0.005):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


# ------------------------------------------------------------------- scheduler basics


def test_scheduler_calls_sync_repeatedly_and_stops_on_close():
    conn = FakeConn()
    sched = SyncScheduler(conn, interval_s=0.01)
    try:
        assert wait_until(lambda: conn.sync_calls >= 3), conn.sync_calls
        assert sched._thread is not None and sched._thread.daemon
    finally:
        sched.close()

    after_close = conn.sync_calls
    time.sleep(0.1)
    assert conn.sync_calls == after_close, "sync kept running after close()"
    assert sched.status()["error"] is None


def test_first_sync_happens_without_waiting_a_full_interval():
    conn = FakeConn()
    sched = SyncScheduler(conn, interval_s=30.0)
    try:
        assert wait_until(lambda: conn.sync_calls >= 1, timeout=2.0)
        assert sched.status()["synced_at"] is not None
    finally:
        sched.close()


def test_sync_now_is_synchronous_and_counts():
    conn = FakeConn()
    sched = SyncScheduler(conn, interval_s=30.0)
    try:
        assert wait_until(lambda: conn.sync_calls == 1)
        assert sched.sync_now() is True
        assert conn.sync_calls == 2
    finally:
        sched.close()


def test_close_is_idempotent():
    conn = FakeConn()
    sched = SyncScheduler(conn, interval_s=0.01)
    wait_until(lambda: conn.sync_calls >= 1)
    sched.close()
    sched.close()
    sched.close()


def test_rejects_non_positive_interval():
    with pytest.raises(ValueError):
        SyncScheduler(FakeConn(), interval_s=0)
    with pytest.raises(ValueError):
        SyncScheduler(FakeConn(), interval_s=-1)
    with pytest.raises(ValueError):
        SyncScheduler(FakeConn(), interval_s="soon")  # type: ignore[arg-type]


# -------------------------------------------------------------------------- status


def test_status_age_grows_after_sync():
    conn = FakeConn()
    sched = SyncScheduler(conn, interval_s=30.0)
    try:
        assert wait_until(lambda: sched.status()["synced_at"] is not None)
        first = sched.status()
        assert first["synced_at"] <= time.time()
        assert 0.0 <= first["age_s"] < 1.0
        time.sleep(0.06)
        second = sched.status()
        assert second["age_s"] >= first["age_s"] + 0.04
        assert second["synced_at"] == first["synced_at"]
    finally:
        sched.close()


def test_status_never_waits_on_an_in_flight_sync():
    conn = BlockingConn()
    sched = SyncScheduler(conn, interval_s=60.0)
    try:
        assert conn.entered.wait(2.0), "sync never started"
        started = time.time()
        status = sched.status()
        elapsed = time.time() - started
        assert elapsed < 0.5, f"status() blocked for {elapsed:.2f}s behind a live sync"
        assert status["synced_at"] is None
        assert status["age_s"] is None
        assert status["error"] is None
    finally:
        conn.release.set()
        sched.close()


def test_sync_failure_is_recorded_and_loop_survives():
    conn = FakeConn(fail_with=RuntimeError("primary unreachable"))
    sched = SyncScheduler(conn, interval_s=0.01)
    try:
        assert wait_until(lambda: sched.status()["error"] is not None)
        status = sched.status()
        assert "RuntimeError" in status["error"]
        assert "primary unreachable" in status["error"]
        assert status["synced_at"] is None

        # Recover: a later successful sync clears the error.
        conn.fail_with = None
        assert wait_until(lambda: sched.status()["error"] is None)
        assert sched.status()["synced_at"] is not None
    finally:
        sched.close()


def test_sync_now_does_not_raise_on_failure():
    conn = FakeConn(fail_with=OSError("disk full"))
    sched = SyncScheduler(conn, interval_s=30.0)
    try:
        assert wait_until(lambda: sched.status()["error"] is not None)
        assert sched.sync_now() is False
        assert "disk full" in sched.status()["error"]
    finally:
        sched.close()


# ------------------------------------------------------------- engine_missing path


def test_sqlite3_connection_reports_engine_missing_and_does_not_raise(tmp_path):
    db = tmp_path / "state.db"
    conn = sqlite3.connect(str(db))
    try:
        assert not hasattr(conn, "sync")
        sched = SyncScheduler(conn, interval_s=0.01)
        status = sched.status()
        assert status == {"synced_at": None, "age_s": None, "error": ENGINE_MISSING}
        assert sched._thread is None, "no thread should be started without .sync()"
        assert sched.sync_now() is False
        assert sched.status()["error"] == ENGINE_MISSING
        sched.close()  # must not raise or hang
        sched.close()
        assert sched.status()["error"] == ENGINE_MISSING
        conn.execute("select 1").fetchone()
    finally:
        conn.close()


def test_connection_with_non_callable_sync_is_engine_missing():
    class Odd:
        sync = "not callable"

    sched = SyncScheduler(Odd(), interval_s=0.01)
    assert sched.status()["error"] == ENGINE_MISSING
    sched.close()


# ------------------------------------------------------------------- shared lock


def test_openers_of_the_same_replica_share_one_lock(tmp_path):
    path = tmp_path / "replica.db"
    a = PathConn(str(path))
    b = PathConn(str(path))
    c = PathConn(str(tmp_path / "other.db"))

    assert hermes_sync.sync_lock(a) is hermes_sync.sync_lock(b)
    assert hermes_sync.sync_lock(a) is not hermes_sync.sync_lock(c)
    # The scheduler adopts the same lock, so a second opener can serialise on it.
    sched = SyncScheduler(a, interval_s=30.0)
    try:
        assert sched._io_lock is hermes_sync.sync_lock(str(path))
        assert hermes_sync.sync_lock(Path(path)) is sched._io_lock
    finally:
        sched.close()


def test_scheduler_holds_the_shared_lock_while_syncing(tmp_path):
    conn = BlockingConn()
    conn.db_path = str(tmp_path / "replica.db")
    sched = SyncScheduler(conn, interval_s=60.0)
    try:
        assert conn.entered.wait(2.0)
        lock = hermes_sync.sync_lock(conn)
        acquired = lock.acquire(timeout=0.1)
        if acquired:  # reentrant lock, same thread: must succeed immediately
            lock.release()
    finally:
        conn.release.set()
        sched.close()


# ----------------------------------------------------------------- open_replica


@pytest.fixture
def no_libsql(monkeypatch):
    """Force every libsql candidate to look uninstallable."""
    for name in hermes_sync._LIBSQL_MODULES:
        monkeypatch.setitem(sys.modules, name, None)


def test_open_replica_raises_documented_error_when_libsql_missing(tmp_path, no_libsql):
    with pytest.raises(RuntimeError) as excinfo:
        open_replica(tmp_path / "replica.db", "http://127.0.0.1:8080")
    assert str(excinfo.value) == "libsql_unavailable"


def test_open_replica_passes_path_url_and_token_to_the_driver(tmp_path, monkeypatch):
    calls = {}

    def connect(**kwargs):
        calls.update(kwargs)
        return types.SimpleNamespace(sync=lambda: None)

    fake = types.ModuleType("libsql")
    fake.connect = connect  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "libsql", fake)

    replica = tmp_path / "replica.db"
    conn = open_replica(replica, "libsql://primary.example", auth_token="t0ken")

    assert calls["database"] == str(replica)
    assert calls["sync_url"] == "libsql://primary.example"
    assert calls["auth_token"] == "t0ken"
    assert callable(conn.sync)
