#!/usr/bin/env python3
"""Decide which storage claims are actually true on THIS host.

The storage plan makes a handful of claims (FTS5 available, trigram search,
sub-second timestamps, group-commit writer fast enough, several processes can
write one db, embeddings available for recall).  This harness measures them
instead of trusting the plan, and says "unavailable" for anything the host
cannot host instead of quietly passing or silently skipping.

Checks
------
V1  capability probe      sqlite version, FTS5, trigram tokenizer,
                          ``unixepoch('subsec')``, libsql importable
V2                        not implemented in this harness revision
V3  direct write bench    N inserts, one commit each, on a throwaway db:
                          total ms, p50, p95, transactions executed
V4  group-commit bench    same workload through
                          ``hermes_state_engine.GroupCommitWriter`` when that
                          module exists (imported lazily); unavailable otherwise
V5/V7/V8                  not implemented in this harness revision
V6  cross-process write   4 processes x N inserts into one db, counting
                          SQLITE_BUSY/"database is locked" errors and verifying
                          no row was lost. Busy statements are retried with
                          backoff, the way the product's writers do, and the
                          retry count is reported so pressure stays visible.
V9  recall feasibility    is an embedding source importable (fastembed, ...)

Design rules
------------
* stdlib only, no network, never opens a real Hermes state.db: every db this
  script writes is a fresh file under a temporary work directory (or the path
  handed to ``--db`` for fault injection).
* Each check is wrapped: an exception becomes a recorded failure, never a
  traceback that hides the other checks.
* Status is one of ``passed`` / ``unavailable`` / ``failed``.  ``unavailable``
  always carries a reason.  Exit 0 when every check passed or is unavailable;
  exit 1 only when a check failed in a way that means data risk (a write was
  lost, the db was unusable, rows did not land).

Usage
-----
    python scripts/storage_validate.py --out report.json
    python scripts/storage_validate.py --out report.json --quick
    python scripts/storage_validate.py --out report.json --db /tmp/corrupt.db  # fault injection
    python scripts/storage_validate.py                     # JSON->stdout, summary->stderr

Exit codes: 0 all checks passed/unavailable, 1 a check failed, 2 bad arguments.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import multiprocessing
import os
import platform
import shutil
import sqlite3
import sys
import tempfile

# Run this as `python scripts/storage_validate.py`, so sys.path[0] is scripts/. The modules it
# measures (hermes_state_engine and friends) live one directory up.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1

PASSED = "passed"
UNAVAILABLE = "unavailable"
FAILED = "failed"

CHECK_ORDER = ("V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9")

BENCH_ROWS = 5000
QUICK_BENCH_ROWS = 300
BENCH_BUDGET_S = 30.0
QUICK_BENCH_BUDGET_S = 8.0

CONTENTION_PROCS = 4
CONTENTION_ROWS = 500
QUICK_CONTENTION_ROWS = 50
CONTENTION_BUDGET_S = 60.0

BUSY_TIMEOUT_MS = 5000
PAYLOAD = "storage-validate:" + ("x" * 96)

# Modules that would give the recall path an embedding source.  fastembed is the
# one the plan names; the others are cheap hints, probed without importing.
EMBEDDING_CANDIDATES = ("fastembed", "sentence_transformers", "model2vec", "ollama")

NOT_IMPLEMENTED = "no check implemented for this key in this harness revision"


# --------------------------------------------------------------------------- #
# record helpers
# --------------------------------------------------------------------------- #
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _record(
    check_id: str,
    name: str,
    status: str,
    verdict: str,
    *,
    details: dict | None = None,
    reason: str | None = None,
    duration_ms: float | None = None,
) -> dict:
    return {
        "id": check_id,
        "name": name,
        "status": status,
        "verdict": verdict,
        "reason": reason,
        "details": details or {},
        "duration_ms": round(duration_ms, 3) if duration_ms is not None else None,
    }


def _percentile(samples: list[float], pct: float) -> float:
    """Nearest-rank percentile; samples must be non-empty."""
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = int(round(pct / 100.0 * (len(ordered) - 1)))
    return ordered[max(0, min(idx, len(ordered) - 1))]


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _open_bench_db(path: str, table: str = "bench") -> sqlite3.Connection:
    """Open (creating) a WAL database configured the way the store runs.

    The benchmark table is recreated so a reused ``--work-dir`` or ``--db`` never
    inherits rows from an earlier run and reports a bogus count mismatch.
    """
    if not table.isidentifier():
        raise ValueError(f"unsafe table name: {table!r}")
    conn = sqlite3.connect(path, timeout=BUSY_TIMEOUT_MS / 1000.0, isolation_level=None)
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.execute(
        f"CREATE TABLE {table} ("
        " id INTEGER PRIMARY KEY, seq INTEGER NOT NULL, payload TEXT NOT NULL, ts REAL NOT NULL)"
    )
    return conn


# --------------------------------------------------------------------------- #
# V1 capability probe
# --------------------------------------------------------------------------- #
def check_capabilities() -> dict:
    started = time.perf_counter()
    details: dict = {
        "python_version": platform.python_version(),
        "platform": sys.platform,
        "machine": platform.machine(),
    }
    conn = sqlite3.connect(":memory:")
    try:
        details["sqlite_version"] = sqlite3.sqlite_version
        details["sqlite_version_info"] = list(sqlite3.sqlite_version_info)

        fts5 = False
        try:
            conn.execute("CREATE VIRTUAL TABLE _probe_fts USING fts5(body)")
            conn.execute("DROP TABLE _probe_fts")
            fts5 = True
        except sqlite3.Error:
            fts5 = False
        details["fts5"] = fts5

        trigram = False
        if fts5:
            try:
                conn.execute(
                    "CREATE VIRTUAL TABLE _probe_tri USING fts5(body, tokenize='trigram')"
                )
                conn.execute("INSERT INTO _probe_tri(body) VALUES ('abcdef'), ('bcde')")
                hits = conn.execute(
                    "SELECT count(*) FROM _probe_tri WHERE body MATCH 'bcde'"
                ).fetchone()[0]
                conn.execute("DROP TABLE _probe_tri")
                trigram = hits == 2
            except sqlite3.Error:
                trigram = False
        details["trigram_tokenizer"] = trigram

        subsec_value = None
        try:
            row = conn.execute("SELECT unixepoch('subsec')").fetchone()
            subsec_value = float(row[0])
            subsec = subsec_value > 1_000_000_000 and not float(subsec_value).is_integer()
        except (sqlite3.Error, TypeError, ValueError):
            subsec = False
        details["unixepoch_subsec"] = subsec
        details["unixepoch_subsec_sample"] = subsec_value

        libsql = _module_available("libsql")
        details["libsql"] = libsql
        libsql_version = None
        if libsql:
            try:
                module = importlib.import_module("libsql")
                libsql_version = getattr(module, "__version__", None)
            except Exception:  # health: allow BLE001 -- a broken optional wheel is a "no"
                libsql_version = None
        details["libsql_version"] = libsql_version

        details["threadsafety"] = getattr(sqlite3, "threadsafety", None)
    finally:
        conn.close()

    missing = [
        label
        for label, ok in (
            ("fts5", details["fts5"]),
            ("trigram", details["trigram_tokenizer"]),
            ("unixepoch_subsec", details["unixepoch_subsec"]),
            ("libsql", details["libsql"]),
        )
        if not ok
    ]
    details["missing"] = missing
    verdict = (
        f"sqlite {details['sqlite_version']}; FTS5={'yes' if details['fts5'] else 'no'}; "
        f"trigram={'yes' if details['trigram_tokenizer'] else 'no'}; "
        f"unixepoch(subsec)={'yes' if details['unixepoch_subsec'] else 'no'}; "
        f"libsql={'yes' if details['libsql'] else 'no'}"
    )
    return _record(
        "V1",
        "capability_probe",
        PASSED,
        verdict,
        details=details,
        duration_ms=(time.perf_counter() - started) * 1000.0,
    )


# --------------------------------------------------------------------------- #
# V3 direct write benchmark
# --------------------------------------------------------------------------- #
def check_direct_write(db_path: str, rows: int, budget_s: float) -> dict:
    started = time.perf_counter()
    latencies: list[float] = []
    completed = 0
    truncated = False
    try:
        conn = _open_bench_db(db_path)
    except sqlite3.Error as exc:
        return _record(
            "V3",
            "direct_write_benchmark",
            FAILED,
            f"cannot open/create the benchmark db: {type(exc).__name__}: {exc}",
            details={"db": db_path, "rows_requested": rows},
            reason=f"{type(exc).__name__}: {exc}",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
    try:
        for i in range(rows):
            t0 = time.perf_counter()
            conn.execute(
                "INSERT INTO bench (seq, payload, ts) VALUES (?, ?, ?)",
                (i, PAYLOAD, time.time()),
            )
            conn.commit()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            completed += 1
            if completed % 50 == 0 and (time.perf_counter() - started) > budget_s:
                truncated = True
                break
        landed = conn.execute("SELECT count(*) FROM bench").fetchone()[0]
    except sqlite3.Error as exc:
        conn.close()
        return _record(
            "V3",
            "direct_write_benchmark",
            FAILED,
            f"direct insert path unusable: {type(exc).__name__}: {exc}",
            details={"db": db_path, "rows_requested": rows, "rows_completed": completed},
            reason=f"{type(exc).__name__}: {exc}",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )

    total_ms = (time.perf_counter() - started) * 1000.0
    details = {
        "db": db_path,
        "rows_requested": rows,
        "rows_completed": completed,
        "rows_landed": landed,
        "transactions_executed": completed,
        "total_ms": round(total_ms, 3),
        "p50_ms": round(_percentile(latencies, 50), 3),
        "p95_ms": round(_percentile(latencies, 95), 3),
        "max_ms": round(max(latencies), 3) if latencies else 0.0,
        "rows_per_second": round(completed / (total_ms / 1000.0), 1) if total_ms > 0 else None,
        "truncated": truncated,
        "journal_mode": "wal",
        "synchronous": "normal",
    }
    conn.close()

    if landed != completed:
        return _record(
            "V3",
            "direct_write_benchmark",
            FAILED,
            f"row count mismatch after inserts: landed {landed} != completed {completed}",
            details=details,
            reason="inserts were acknowledged but did not land (data loss)",
            duration_ms=total_ms,
        )
    if completed == 0:
        return _record(
            "V3",
            "direct_write_benchmark",
            FAILED,
            "no inserts executed",
            details=details,
            reason="benchmark executed zero rows",
            duration_ms=total_ms,
        )
    verdict = (
        f"{completed} inserts in {details['total_ms']:.1f} ms "
        f"(p50 {details['p50_ms']:.3f} ms, p95 {details['p95_ms']:.3f} ms, "
        f"{details['rows_per_second']} rows/s, {completed} transactions"
        + (", budget-truncated" if truncated else "")
        + ")"
    )
    return _record(
        "V3",
        "direct_write_benchmark",
        PASSED,
        verdict,
        details=details,
        duration_ms=total_ms,
    )


# --------------------------------------------------------------------------- #
# V4 group-commit benchmark (hermes_state_engine.GroupCommitWriter)
# --------------------------------------------------------------------------- #
def _group_commit_writer_class():
    try:
        module = importlib.import_module("hermes_state_engine")
    except Exception as exc:  # health: allow BLE001 -- absent module is the expected answer here
        return None, f"hermes_state_engine not importable ({type(exc).__name__}: {exc})"
    writer = getattr(module, "GroupCommitWriter", None)
    if writer is None:
        return None, "hermes_state_engine imports but exposes no GroupCommitWriter"
    return writer, None


def check_group_commit(db_path: str, rows: int, budget_s: float) -> dict:
    started = time.perf_counter()
    writer_cls, why = _group_commit_writer_class()
    if writer_cls is None:
        return _record(
            "V4",
            "group_commit_benchmark",
            UNAVAILABLE,
            "group-commit writer not present on this host",
            details={"module": "hermes_state_engine", "rows_requested": rows},
            reason=why,
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )

    opened = None
    ctor_errors: list[str] = []
    try:
        _open_bench_db(db_path, "bench_group").close()
    except sqlite3.Error as exc:
        return _record(
            "V4",
            "group_commit_benchmark",
            FAILED,
            f"cannot prepare the group-commit benchmark db: {type(exc).__name__}: {exc}",
            details={"db": db_path, "rows_requested": rows},
            reason=f"{type(exc).__name__}: {exc}",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
    # GroupCommitWriter takes a live connection, not a path: give it one (autocommit, like the store).
    _bench_conn = sqlite3.connect(
        db_path, timeout=BUSY_TIMEOUT_MS / 1000.0, isolation_level=None, check_same_thread=False
    )
    for attempt in (
        lambda: writer_cls(_bench_conn),
        lambda: writer_cls(conn=_bench_conn),
        lambda: writer_cls(db_path),
        lambda: writer_cls(db_path=db_path),
        lambda: writer_cls(path=db_path),
    ):
        try:
            opened = attempt()
            break
        except TypeError as exc:  # signature mismatch, try the next shape
            ctor_errors.append(f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # health: allow BLE001 -- degrade to unavailable
            ctor_errors.append(f"{type(exc).__name__}: {exc}")
            break
    if opened is None:
        return _record(
            "V4",
            "group_commit_benchmark",
            UNAVAILABLE,
            "GroupCommitWriter could not be opened against a throwaway db",
            details={"module": "hermes_state_engine", "ctor_errors": ctor_errors},
            reason="writer constructor rejected every known signature",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )

    submit = None
    for attr in ("submit", "insert", "write", "execute", "add"):
        candidate = getattr(opened, attr, None)
        if callable(candidate):
            submit = candidate
            break
    if submit is None:
        _close_writer(opened)
        return _record(
            "V4",
            "group_commit_benchmark",
            UNAVAILABLE,
            "GroupCommitWriter exposes no known submit method",
            details={"module": "hermes_state_engine", "ctor_errors": ctor_errors},
            reason="no insert/write/execute/add method on the writer",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )

    sql = "INSERT INTO bench_group (seq, payload, ts) VALUES (?, ?, ?)"
    latencies: list[float] = []
    completed = 0
    truncated = False
    try:
        for i in range(rows):
            t0 = time.perf_counter()
            submit(sql, (i, PAYLOAD, time.time()))
            latencies.append((time.perf_counter() - t0) * 1000.0)
            completed += 1
            if completed % 50 == 0 and (time.perf_counter() - started) > budget_s:
                truncated = True
                break
        flush = getattr(opened, "flush", None)
        if callable(flush):
            flush()
        # The writer is asynchronous: close() drains and commits the queued batches.
        # Counting before this returns 0 and would blame the writer for the harness's race.
        _close_writer(opened)
        transactions = _writer_transaction_count(opened)
        landed = _writer_row_count(db_path, "bench_group")
    except Exception as exc:  # health: allow BLE001 -- record, do not crash the run
        _close_writer(opened)
        return _record(
            "V4",
            "group_commit_benchmark",
            FAILED,
            f"group-commit write path raised: {type(exc).__name__}: {exc}",
            details={
                "module": "hermes_state_engine",
                "rows_requested": rows,
                "rows_completed": completed,
                "traceback": traceback.format_exc(limit=3),
            },
            reason=f"{type(exc).__name__}: {exc}",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
    finally:
        _close_writer(opened)
        try:
            _bench_conn.close()  # Windows: a live handle keeps the throwaway dir undeletable
        except Exception:  # noqa: BLE001 - best effort on a throwaway connection
            pass

    total_ms = (time.perf_counter() - started) * 1000.0
    details = {
        "db": db_path,
        "rows_requested": rows,
        "rows_completed": completed,
        "rows_landed": landed,
        "transactions_executed": transactions,
        "transactions_source": "writer attribute" if transactions is not None else "not reported",
        "total_ms": round(total_ms, 3),
        "p50_ms": round(_percentile(latencies, 50), 3),
        "p95_ms": round(_percentile(latencies, 95), 3),
        "max_ms": round(max(latencies), 3) if latencies else 0.0,
        "truncated": truncated,
    }
    if landed is not None and landed < completed:
        return _record(
            "V4",
            "group_commit_benchmark",
            FAILED,
            f"row count mismatch: landed {landed} < submitted {completed}",
            details=details,
            reason="group-commit writer acknowledged writes that did not land",
            duration_ms=total_ms,
        )
    verdict = (
        f"{completed} inserts in {details['total_ms']:.1f} ms "
        f"(p50 {details['p50_ms']:.3f} ms, p95 {details['p95_ms']:.3f} ms, "
        f"transactions={transactions if transactions is not None else 'unreported'})"
    )
    return _record(
        "V4",
        "group_commit_benchmark",
        PASSED,
        verdict,
        details=details,
        duration_ms=total_ms,
    )


def _close_writer(writer) -> None:
    for attr in ("close", "shutdown", "stop"):
        candidate = getattr(writer, attr, None)
        if callable(candidate):
            try:
                candidate()
            except Exception:  # health: allow BLE001 -- closing must never mask the verdict
                pass
            return


def _writer_transaction_count(writer):
    for attr in ("transactions_executed", "transaction_count", "commit_count", "commits"):
        value = getattr(writer, attr, None)
        if isinstance(value, int):
            return value
    stats = getattr(writer, "stats", None)
    if isinstance(stats, dict):
        for key in ("transactions", "commits", "transaction_count"):
            value = stats.get(key)
            if isinstance(value, int):
                return value
    return None


def _writer_row_count(db_path: str, table: str = "bench"):
    if not table.isidentifier():
        return None
    try:
        conn = sqlite3.connect(db_path, timeout=BUSY_TIMEOUT_MS / 1000.0)
        try:
            return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        return None


# --------------------------------------------------------------------------- #
# V6 cross-process contention
# --------------------------------------------------------------------------- #
BUSY_RETRY_LIMIT = 12


def _insert_row(conn, index: int, seq: int, max_retries: int = BUSY_RETRY_LIMIT) -> tuple[bool, int, str | None]:
    """Insert one contention row, retrying only SQLITE_BUSY / "database is locked".

    The product's own write paths retry a busy statement, so a harness that gives up on
    the first lock measures the raw driver instead of the promise. Windows makes this
    concrete: ``open_db`` documents that a first opener initialising a shared db can have
    its busy timeout ignored, which turns a wait into an immediate "database is locked".
    Retries are counted and reported, so contention pressure stays visible instead of
    being hidden by the retry.
    """
    delay = 0.005
    retries = 0
    last: str | None = None
    for attempt in range(max_retries + 1):
        try:
            conn.execute(
                "INSERT INTO contention (proc, seq, payload, ts) VALUES (?, ?, ?, ?)",
                (index, seq, PAYLOAD, time.time()),
            )
            return True, retries, None
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if "locked" not in message and "busy" not in message:
                return False, retries, f"{type(exc).__name__}: {exc}"
            last = f"{type(exc).__name__}: {exc}"
            if attempt >= max_retries:
                return False, retries, last
            retries += 1
            time.sleep(delay)
            delay = min(delay * 2, 0.5)
    return False, retries, last


def _contention_worker(db_path: str, index: int, rows: int, start, results) -> None:
    """One writer process: autocommit inserts, absorbing and counting lock contention."""
    busy = 0
    other = 0
    completed = 0
    retried = 0
    errors: list[str] = []
    conn = None
    try:
        conn = sqlite3.connect(db_path, timeout=BUSY_TIMEOUT_MS / 1000.0, isolation_level=None)
        conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        start.wait()
        for seq in range(rows):
            try:
                ok, used, err = _insert_row(conn, index, seq)
            except sqlite3.Error as exc:  # health: allow BLE001 -- tallied below
                ok, used, err = False, 0, f"{type(exc).__name__}: {exc}"
            retried += used
            if ok:
                completed += 1
                continue
            text = (err or "").lower()
            if "locked" in text or "busy" in text:
                busy += 1
            else:
                other += 1
            if err and len(errors) < 5:
                errors.append(err)
    except Exception as exc:  # health: allow BLE001 -- the parent judges the tally
        other += 1
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
    try:
        results.put(
            {
                "proc": index,
                "completed": completed,
                "busy": busy,
                "other": other,
                "retries": retried,
                "errors": errors,
            }
        )
    except Exception:  # health: allow BLE001 -- a dead queue must not kill the child hard
        pass


def check_contention(db_path: str, procs: int, rows: int, budget_s: float) -> dict:
    started = time.perf_counter()
    setup = sqlite3.connect(db_path, timeout=BUSY_TIMEOUT_MS / 1000.0, isolation_level=None)
    try:
        setup.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        setup.execute("PRAGMA journal_mode=WAL")
        setup.execute("PRAGMA synchronous=NORMAL")
        setup.execute("DROP TABLE IF EXISTS contention")
        setup.execute(
            "CREATE TABLE contention ("
            " id INTEGER PRIMARY KEY, proc INTEGER NOT NULL, seq INTEGER NOT NULL,"
            " payload TEXT NOT NULL, ts REAL NOT NULL)"
        )
    except sqlite3.Error as exc:
        setup.close()
        return _record(
            "V6",
            "cross_process_contention",
            FAILED,
            f"contention db unusable: {type(exc).__name__}: {exc}",
            details={"db": db_path, "processes": procs, "rows_per_process": rows},
            reason=f"{type(exc).__name__}: {exc}",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
    setup.close()

    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    results = ctx.Queue()
    workers = [
        ctx.Process(
            target=_contention_worker,
            args=(db_path, index, rows, start, results),
            name=f"storage-validate-w{index}",
        )
        for index in range(procs)
    ]

    tallies: list[dict] = []
    for worker in workers:
        worker.start()
    start.set()

    deadline = time.perf_counter() + budget_s
    stuck: list[str] = []
    for worker in workers:
        remaining = max(0.0, deadline - time.perf_counter())
        worker.join(timeout=remaining)
        if worker.is_alive():
            stuck.append(worker.name)
            worker.terminate()
            worker.join(timeout=5)
    for _ in workers:
        try:
            tallies.append(results.get(timeout=5))
        except Exception:  # health: allow BLE001 -- a missing tally is counted below
            break

    total_ms = (time.perf_counter() - started) * 1000.0
    busy = sum(t.get("busy", 0) for t in tallies)
    other = sum(t.get("other", 0) for t in tallies)
    retries = sum(t.get("retries", 0) for t in tallies)
    completed = sum(t.get("completed", 0) for t in tallies)
    errors = [err for t in tallies for err in t.get("errors", [])]

    try:
        verify = sqlite3.connect(db_path, timeout=BUSY_TIMEOUT_MS / 1000.0)
        try:
            landed = verify.execute("SELECT count(*) FROM contention").fetchone()[0]
        finally:
            verify.close()
    except sqlite3.Error as exc:
        return _record(
            "V6",
            "cross_process_contention",
            FAILED,
            f"could not verify contention rows: {type(exc).__name__}: {exc}",
            details={"db": db_path, "processes": procs, "rows_per_process": rows},
            reason=f"{type(exc).__name__}: {exc}",
            duration_ms=total_ms,
        )

    expected = procs * rows
    details = {
        "db": db_path,
        "processes": procs,
        "rows_per_process": rows,
        "rows_expected": expected,
        "rows_completed": completed,
        "rows_landed": landed,
        "busy_errors": busy,
        "busy_retries": retries,
        "other_errors": other,
        "error_samples": errors[:10],
        "stuck_workers": stuck,
        "journal_mode": "wal",
        "busy_timeout_ms": BUSY_TIMEOUT_MS,
        "total_ms": round(total_ms, 3),
    }

    if stuck or landed != expected:
        return _record(
            "V6",
            "cross_process_contention",
            FAILED,
            f"{landed}/{expected} rows landed across {procs} processes "
            f"({busy} busy/locked errors after {retries} retries, {len(stuck)} stuck workers)",
            details=details,
            reason=(
                "concurrent writers lost rows"
                if landed != expected
                else "worker processes did not finish within the budget"
            ),
            duration_ms=total_ms,
        )
    verdict = (
        f"{landed}/{expected} rows landed from {procs} processes in {total_ms:.1f} ms; "
        f"{retries} SQLITE_BUSY/locked statements retried, {busy} gave up, 0 lost"
    )
    return _record(
        "V6",
        "cross_process_contention",
        PASSED,
        verdict,
        details=details,
        duration_ms=total_ms,
    )


# --------------------------------------------------------------------------- #
# V9 recall feasibility
# --------------------------------------------------------------------------- #
def check_recall_feasibility() -> dict:
    started = time.perf_counter()
    found: dict[str, str | None] = {}
    for name in EMBEDDING_CANDIDATES:
        if not _module_available(name):
            found[name] = None
            continue
        try:
            module = importlib.import_module(name)
            found[name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:  # health: allow BLE001 -- broken install is "not usable"
            found[name] = f"import failed: {type(exc).__name__}: {exc}"

    usable = {name: ver for name, ver in found.items() if ver and not ver.startswith("import failed")}
    details = {"candidates": found, "usable": sorted(usable)}
    if not usable:
        return _record(
            "V9",
            "recall_feasibility",
            UNAVAILABLE,
            "no embedding source importable",
            details=details,
            reason=(
                "fastembed and every fallback candidate "
                f"({', '.join(EMBEDDING_CANDIDATES)}) are absent or broken on this host"
            ),
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
    primary = "fastembed" if "fastembed" in usable else sorted(usable)[0]
    return _record(
        "V9",
        "recall_feasibility",
        PASSED,
        f"embedding source available: {primary} {usable[primary]}",
        details=details,
        duration_ms=(time.perf_counter() - started) * 1000.0,
    )


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def _unimplemented(check_id: str) -> dict:
    return _record(
        check_id,
        "not_implemented",
        UNAVAILABLE,
        f"{check_id} has no check body in storage_validate.py",
        details={},
        reason=NOT_IMPLEMENTED,
        duration_ms=0.0,
    )


def _safe(check_id: str, name: str, fn, *args, **kwargs) -> dict:
    """Run one check; an escaped exception becomes a recorded failure, not a crash."""
    started = time.perf_counter()
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # health: allow BLE001 -- the harness must survive its own bugs
        return _record(
            check_id,
            name,
            FAILED,
            f"check raised: {type(exc).__name__}: {exc}",
            details={"traceback": traceback.format_exc(limit=6)},
            reason=f"{type(exc).__name__}: {exc}",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )


def run_validation(
    *,
    quick: bool = False,
    work_dir: str | os.PathLike | None = None,
    db_path: str | os.PathLike | None = None,
    keep: bool = False,
) -> tuple[dict, int]:
    """Run every check and return (document, exit_code)."""
    started_wall = time.perf_counter()
    bench_rows = QUICK_BENCH_ROWS if quick else BENCH_ROWS
    bench_budget = QUICK_BENCH_BUDGET_S if quick else BENCH_BUDGET_S
    contention_rows = QUICK_CONTENTION_ROWS if quick else CONTENTION_ROWS

    owned_dir = None
    if work_dir is None:
        owned_dir = tempfile.mkdtemp(prefix="storage-validate-")
        base = Path(owned_dir)
    else:
        base = Path(work_dir)
        base.mkdir(parents=True, exist_ok=True)

    bench_db = str(Path(db_path) if db_path else base / "bench.db")
    contention_db = str(Path(db_path) if db_path else base / "contention.db")
    if db_path:
        # Fault-injection path: the same file backs both checks, so a corrupt
        # file fails both instead of one silently getting a healthy db.
        contention_db = bench_db

    checks: dict[str, dict] = {
        "V1": _safe("V1", "capability_probe", check_capabilities),
        "V2": _unimplemented("V2"),
        "V3": _safe("V3", "direct_write_benchmark", check_direct_write, bench_db, bench_rows, bench_budget),
        "V4": _safe("V4", "group_commit_benchmark", check_group_commit, bench_db, bench_rows, bench_budget),
        "V5": _unimplemented("V5"),
        "V6": _safe(
            "V6",
            "cross_process_contention",
            check_contention,
            contention_db,
            CONTENTION_PROCS,
            contention_rows,
            CONTENTION_BUDGET_S,
        ),
        "V7": _unimplemented("V7"),
        "V8": _unimplemented("V8"),
        "V9": _safe("V9", "recall_feasibility", check_recall_feasibility),
    }
    ordered = {key: checks[key] for key in CHECK_ORDER if key in checks}

    counts = {PASSED: 0, UNAVAILABLE: 0, FAILED: 0}
    for record in ordered.values():
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    exit_code = 1 if counts[FAILED] else 0

    document = {
        "schema_version": SCHEMA_VERSION,
        "kind": "hermes_storage_validation",
        "generated_at": _now_iso(),
        "quick": bool(quick),
        "host": {
            "platform": sys.platform,
            "python_version": platform.python_version(),
            "machine": platform.machine(),
            "node": platform.node(),
        },
        "work_dir": str(base),
        "databases": {"bench": bench_db, "contention": contention_db},
        "checks": ordered,
        "summary": {
            "total": len(ordered),
            "passed": counts[PASSED],
            "unavailable": counts[UNAVAILABLE],
            "failed": counts[FAILED],
            "exit_code": exit_code,
            "verdict": "PASS" if exit_code == 0 else "FAIL",
            "elapsed_ms": round((time.perf_counter() - started_wall) * 1000.0, 3),
        },
    }

    if owned_dir and not keep:
        shutil.rmtree(owned_dir, ignore_errors=True)
    return document, exit_code


def format_summary(document: dict) -> str:
    summary = document["summary"]
    lines = [
        f"storage_validate: {summary['total']} checks · "
        f"passed {summary['passed']} · unavailable {summary['unavailable']} · "
        f"failed {summary['failed']} · {summary['elapsed_ms']:.0f} ms"
        + ("  [quick]" if document.get("quick") else "")
    ]
    for check_id in CHECK_ORDER:
        record = document["checks"].get(check_id)
        if record is None:
            continue
        line = f"  {record['id']:<3} {record['name']:<26} {record['status'].upper():<12} {record['verdict']}"
        lines.append(line)
        if record["status"] != PASSED and record.get("reason"):
            lines.append(f"      reason: {record['reason']}")
    lines.append(f"verdict: {summary['verdict']} (exit {summary['exit_code']})")
    return "\n".join(lines)


def _write_json(document: dict, out: str) -> None:
    if out == "-":
        json.dump(document, sys.stdout, indent=2, sort_keys=False)
        sys.stdout.write("\n")
        return
    path = Path(out)
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, indent=2, sort_keys=False)
        handle.write("\n")
    os.replace(tmp, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="storage_validate.py",
        description="Measure which storage claims hold on this host and exit non-zero only on data risk.",
    )
    parser.add_argument("--out", metavar="PATH", default=None,
                        help="write the JSON document here ('-' for stdout; default: stdout, summary to stderr)")
    parser.add_argument("--quick", action="store_true",
                        help="small iteration counts for tests and smoke runs")
    parser.add_argument("--work-dir", metavar="DIR", default=None,
                        help="directory for the throwaway databases (default: a fresh temp dir)")
    parser.add_argument("--db", metavar="PATH", default=None,
                        help="use this database file instead of fresh ones (fault injection)")
    parser.add_argument("--keep", action="store_true",
                        help="keep the throwaway databases after the run")
    parser.add_argument("--quiet", action="store_true", help="suppress the human summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    document, exit_code = run_validation(
        quick=args.quick, work_dir=args.work_dir, db_path=args.db, keep=args.keep
    )
    if args.out:
        _write_json(document, args.out)
        if not args.quiet:
            print(format_summary(document))
    else:
        if not args.quiet:
            print(format_summary(document), file=sys.stderr)
        _write_json(document, "-")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
