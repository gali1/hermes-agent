"""Single driver seam for Hermes state stores: sqlite3 today, libsql when it is installable.

Everything that needs a state database goes through :func:`connect` so that the driver choice is
one flag (``storage.engine``), the capability surface is one call (:func:`probe`) and the durability
policy stays in one place.

Design rules, in priority order:

1. **sqlite3 is the default and the reference behaviour.** ``storage.engine`` unset, misspelled, or
   naming a driver this install cannot import resolves to sqlite3. The resolution is recorded
   (:func:`last_resolution`) instead of being swallowed, so an operator who asked for libsql can see
   that they got sqlite3 and why.
2. **libsql is optional and flag-gated.** The wheel does not build on every host. Import it lazily,
   inside :func:`connect`, and never at module import time; a missing module must degrade to sqlite3
   rather than fail an import of this module.
3. **This module never owns the journal mode.** ``sqlite_support.apply_wal_with_fallback`` is the
   authoritative durability policy: it carries the WAL-reset-bug gate, the network/cross-VM
   filesystem refusals, the never-live-downgrade invariant and the macOS write barriers. A second
   ``PRAGMA journal_mode`` writer here would race that policy and could downgrade a live WAL
   database. Hence ``pragma_mode='compat'`` (the default) applies only the pragmas that cannot change
   durability — ``busy_timeout``, ``cache_size``, ``temp_store``, ``mmap_size`` — and leaves
   ``journal_mode`` and ``synchronous`` alone. ``pragma_mode='wal'`` explicitly delegates to
   ``sqlite_support``, and ``pragma_mode='none'`` applies nothing at all.
4. **Transactions are explicit.** Connections open in autocommit (``isolation_level=None``) so
   :class:`GroupCommitWriter` can wrap a batch in exactly one ``BEGIN IMMEDIATE ... COMMIT`` and
   callers never inherit sqlite3's implicit-BEGIN surprise. ``BEGIN IMMEDIATE`` also takes the write
   lock up front, so a busy database fails the batch instead of deadlocking mid-commit.

Everything here is stdlib-only.
"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import os
import queue
import sqlite3
import threading
import time
import uuid
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

logger = logging.getLogger("hermes.state_engine")

__all__ = [
    "COMPAT_CACHE_SIZE_KIB",
    "COMPAT_MMAP_SIZE_BYTES",
    "KNOWN_ENGINES",
    "PRAGMA_MODES",
    "READ_DRIVERS",
    "EngineResolution",
    "GroupCommitWriter",
    "backup_to",
    "connect",
    "engine_from_config",
    "last_resolution",
    "probe",
    "read_driver_from_config",
    "resolutions",
]

# Engines a caller may ask for. Anything else is a typo, not a driver.
KNOWN_ENGINES = ("sqlite3", "libsql")
# Drivers that can serve a separate read-only connection (``storage.read_driver``). Only stdlib
# sqlite3: a second libsql handle would need its own replica bookkeeping, which this build does not
# implement, so any other value follows ``storage.engine`` instead of pretending.
READ_DRIVERS = ("sqlite3",)
# Accepted spellings, canonicalised on the way in.
_ENGINE_ALIASES = {"sqlite": "sqlite3", "sqlite3": "sqlite3", "libsql": "libsql"}
PRAGMA_MODES = ("compat", "wal", "none")

# 'compat' pragma values. Deliberately modest: they trade memory for fewer syscalls and never touch
# durability. cache_size is negative => KiB (8 MiB); temp_store=2 => MEMORY; mmap_size 256 MiB.
COMPAT_CACHE_SIZE_KIB = 8000
COMPAT_MMAP_SIZE_BYTES = 256 * 1024 * 1024
COMPAT_TEMP_STORE = 2

# libsql Python bindings that expose a sqlite3-shaped DB-API ``connect``. Order matters: the
# experimental binding is the DB-API one, ``libsql`` is the client wrapper.
_LIBSQL_MODULES = ("libsql_experimental", "libsql")

_RESOLUTION_HISTORY_LIMIT = 64


@dataclass(frozen=True)
class EngineResolution:
    """What a :func:`connect` call actually opened, and why it differs from the request."""

    requested: str
    engine: str
    fallback: bool
    reason: str = ""

    @property
    def module(self) -> str:
        """Driver module that served the connection."""
        return "sqlite3" if self.engine == "sqlite3" else "libsql"


_resolutions: list[EngineResolution] = []
_resolutions_lock = threading.Lock()

# A fallback that repeats (a 5-second poller asking for libsql on a host without the wheel) must be
# observable once per process, not once per connect: the warning is for an operator reading the log,
# and one line per tick turned into ~17k lines/day on this host.
_warned_resolutions: set[tuple[str, str]] = set()

# Import probes are not free (two importlib scans of sys.path); cache a *failure* briefly so a tick
# loop cannot re-scan every tick, while a wheel installed later is still picked up without a restart.
_LIBSQL_FAILURE_TTL_S = 60.0
_libsql_probe: Optional[tuple[float, Any, Any]] = None
_libsql_probe_lock = threading.Lock()


def _record(resolution: EngineResolution) -> EngineResolution:
    with _resolutions_lock:
        _resolutions.append(resolution)
        if len(_resolutions) > _RESOLUTION_HISTORY_LIMIT:
            del _resolutions[:-_RESOLUTION_HISTORY_LIMIT]
    if resolution.fallback:
        key = (resolution.requested, resolution.reason or "unknown reason")
        with _resolutions_lock:
            first = key not in _warned_resolutions
            _warned_resolutions.add(key)
        if first:
            logger.warning(
                "storage engine %r unavailable (%s); using %s",
                resolution.requested,
                key[1],
                resolution.engine,
            )
    else:
        logger.debug("storage engine %r -> %s", resolution.requested, resolution.engine)
    return resolution


def resolutions() -> list[EngineResolution]:
    """Every engine resolution this process has made, oldest first (bounded history)."""
    with _resolutions_lock:
        return list(_resolutions)


def last_resolution() -> Optional[EngineResolution]:
    """The most recent :class:`EngineResolution`, or ``None`` before the first :func:`connect`."""
    with _resolutions_lock:
        return _resolutions[-1] if _resolutions else None


# --------------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------------


def _canonical_engine(raw: Any) -> Optional[str]:
    """Canonical engine name for *raw*, or ``None`` when it is not a known engine."""
    if not isinstance(raw, str):
        return None
    return _ENGINE_ALIASES.get(raw.strip().lower())


def engine_from_config(cfg: Optional[dict] = None) -> str:
    """Engine named by ``storage.engine`` (``database.driver`` as a deprecated alias), else sqlite3.

    Never raises: an unreadable/missing config, a non-mapping section, or an unknown value all mean
    sqlite3, which is the reference driver. ``storage.engine`` wins when both keys are present.
    """
    if cfg is None:
        try:
            from hermes_cli.config import load_config_readonly

            cfg = load_config_readonly()
        except Exception:  # health: allow BLE001 -- a missing/broken config means the default engine
            logger.debug("engine_from_config: config unavailable; defaulting to sqlite3")
            return "sqlite3"
    if not isinstance(cfg, dict):
        return "sqlite3"

    raw: Any = None
    source = "storage.engine"
    storage = cfg.get("storage")
    if isinstance(storage, dict):
        raw = storage.get("engine")
    if raw is None:
        database = cfg.get("database")
        if isinstance(database, dict) and database.get("driver") is not None:
            raw = database.get("driver")
            source = "database.driver"
            logger.warning(
                "config: %s is deprecated; move the value to storage.engine (read as %r for now)",
                source,
                raw,
            )
    if raw is None:
        return "sqlite3"

    resolved = _canonical_engine(raw)
    if resolved is None:
        logger.warning("config: ignoring unknown %s=%r; using sqlite3", source, raw)
        return "sqlite3"
    return resolved


# Values already reported as an unusable storage.read_driver, so the fallback is one line per process.
_ignored_read_drivers: set[str] = set()
_ignored_read_drivers_lock = threading.Lock()


def _warn_ignored_read_driver(raw: Any) -> None:
    """Log (once per process per value) that ``storage.read_driver`` is not an implemented read driver."""
    key = repr(raw)
    with _ignored_read_drivers_lock:
        if key in _ignored_read_drivers:
            return
        _ignored_read_drivers.add(key)
    logger.warning(
        "config: ignoring storage.read_driver=%r (implemented read drivers: %s); following "
        "storage.engine instead",
        raw,
        ", ".join(READ_DRIVERS),
    )


def read_driver_from_config(cfg: Optional[dict] = None) -> Optional[str]:
    """Read driver named by ``storage.read_driver``, or ``None`` to follow ``storage.engine``.

    ``None`` (the default), an empty string, a missing ``storage`` section and an unreadable config
    all mean *follow*: no second connection is opened, so the pre-existing single-connection
    behaviour is unchanged. ``"sqlite3"`` asks for a separate query-only stdlib connection
    (``sqlite_support.read_connection``) while writes stay on the ``storage.engine`` connection.

    Any other value — a typo, or a known engine this build has no read path for — is logged once and
    treated as *follow*, matching :func:`engine_from_config`'s fail-open resolution. Never raises.
    """
    if cfg is None:
        try:
            from hermes_cli.config import load_config_readonly

            cfg = load_config_readonly()
        except Exception:  # health: allow BLE001 -- an unreadable config means "follow storage.engine"
            logger.debug("read_driver_from_config: config unavailable; following storage.engine")
            return None
    if not isinstance(cfg, dict):
        return None
    storage = cfg.get("storage")
    if not isinstance(storage, dict):
        return None
    raw = storage.get("read_driver")
    if raw is None:
        return None
    if not isinstance(raw, str):
        _warn_ignored_read_driver(raw)
        return None
    if not raw.strip():
        return None
    if _canonical_engine(raw) == "sqlite3":
        return "sqlite3"
    _warn_ignored_read_driver(raw)
    return None


# --------------------------------------------------------------------------------------------------
# libsql discovery (lazy: never imported at module import time)
# --------------------------------------------------------------------------------------------------


def _load_libsql() -> tuple[Any, Any]:
    """``(module, connect)`` for an importable libsql binding, else ``(None, None)``.

    A successful import is cached for the process; a failed one is cached for
    ``_LIBSQL_FAILURE_TTL_S`` so a tick loop cannot re-scan ``sys.path`` on every connect while a
    wheel installed after start is still picked up.
    """
    global _libsql_probe
    now = time.monotonic()
    with _libsql_probe_lock:
        cached = _libsql_probe
        if cached is not None:
            cached_at, module, connector = cached
            if module is not None or (now - cached_at) < _LIBSQL_FAILURE_TTL_S:
                return module, connector
    module: Any = None
    connector: Any = None
    for name in _LIBSQL_MODULES:
        try:
            candidate = importlib.import_module(name)
        except Exception:  # health: allow BLE001 -- a broken optional wheel is still "not available"
            continue
        candidate_connect = getattr(candidate, "connect", None)
        if callable(candidate_connect):
            module, connector = candidate, candidate_connect
            break
    with _libsql_probe_lock:
        _libsql_probe = (now, module, connector)
    return module, connector


def _call_libsql_connect(connector: Any, target: str, *, sync_url: Optional[str],
                         auth_token: Optional[str]) -> Any:
    """Call the binding's ``connect`` with only the kwargs it actually accepts.

    ``autocommit=False`` (legacy transaction control) is requested deliberately: it is what
    ``sqlite3.connect()`` does by default, so ``with conn:`` still commits on success and rolls
    back on exception, and a bare DML stays pending until ``commit()`` exactly as it does under
    sqlite3. True autocommit would make every ``with conn:`` rollback a silent no-op - the first
    version of this shim did that and a test caught it.
    """
    kwargs: dict[str, Any] = {"autocommit": False}
    if sync_url:
        kwargs["sync_url"] = sync_url
    if auth_token:
        kwargs["auth_token"] = auth_token
    if kwargs:
        try:
            signature = inspect.signature(connector)
        except (TypeError, ValueError):  # pragma: no cover - C callables may not expose a signature
            signature = None
        if signature is not None:
            accepted = signature.parameters
            if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values()):
                for key in list(kwargs):
                    if key not in accepted:
                        logger.warning("libsql connect() does not accept %s; ignoring it", key)
                        kwargs.pop(key)
    return connector(target, **kwargs) if kwargs else connector(target)


# --------------------------------------------------------------------------------------------------
# Connection plumbing
# --------------------------------------------------------------------------------------------------

def _is_memory(path: str) -> bool:
    return path in (":memory:", "") or path == "file::memory:" or "mode=memory" in path


def _read_only_uri(path: Path) -> str:
    """``file:`` URI for a ``mode=ro`` open; percent-encoded so ``?``/``#`` in a home path are safe.

    Same rule as ``sqlite_support.read_only_db_uri`` (kept local so this module imports nothing from
    the SQLite backend).
    """
    return path.resolve().as_uri() + "?mode=ro"


def _in_transaction(conn: Any) -> bool:
    """Best-effort transaction state; libsql connections may not expose ``in_transaction``."""
    try:
        return bool(getattr(conn, "in_transaction", False))
    except Exception:  # health: allow BLE001 -- an unreadable flag is treated as "no transaction"
        return False


def _apply_compat_pragmas(conn: Any, busy_timeout_ms: int) -> None:
    """busy_timeout + cache_size + temp_store + mmap_size. Never journal_mode, never synchronous.

    journal_mode belongs to ``sqlite_support.apply_wal_with_fallback`` (single owner of the WAL gate
    and the never-live-downgrade rule); synchronous belongs to whoever owns the journal mode, since
    lowering it below what the journal mode assumes is how half-written btree pages appear.
    """
    statements = (
        f"PRAGMA busy_timeout={int(busy_timeout_ms)}",
        f"PRAGMA cache_size=-{int(COMPAT_CACHE_SIZE_KIB)}",
        f"PRAGMA temp_store={int(COMPAT_TEMP_STORE)}",
        f"PRAGMA mmap_size={int(COMPAT_MMAP_SIZE_BYTES)}",
    )
    for statement in statements:
        try:
            conn.execute(statement)
        except Exception as exc:  # health: allow BLE001 -- a pragma rejection must not block the open
            logger.debug("pragma not applied (%s): %s", statement, exc)


def _apply_wal_policy(conn: Any, target: str) -> None:
    """Hand journal-mode ownership to ``sqlite_support`` (the authoritative policy)."""
    try:
        from sqlite_support import apply_wal_with_fallback
    except Exception as exc:  # health: allow BLE001 -- no backend available: stay on the SQLite default
        logger.warning("journal-mode policy unavailable (%s); leaving the on-disk mode untouched", exc)
        return
    apply_wal_with_fallback(conn, db_label=os.path.basename(target) or "state.db")


def connect(
    path: Path | str,
    *,
    engine: str = "sqlite3",
    read_only: bool = False,
    encryption_key: Optional[bytes | str] = None,
    sync_url: Optional[str] = None,
    auth_token: Optional[str] = None,
    check_same_thread: bool = False,
    busy_timeout_ms: int = 5000,
    pragma_mode: str = "compat",
):
    """Open ``path`` and return a DB-API connection from the resolved engine.

    ``engine='libsql'`` is honoured only when a libsql binding imports; otherwise sqlite3 is opened
    and the downgrade is recorded (:func:`last_resolution`). Unknown engine names downgrade the same
    way. ``encryption_key`` is libsql-only and raises on sqlite3 rather than silently writing an
    unencrypted database. ``sync_url``/``auth_token`` configure a libsql embedded replica and are
    ignored (with a warning) on sqlite3.

    ``pragma_mode``: ``'compat'`` (default) applies busy_timeout/cache_size/temp_store/mmap_size and
    nothing else, so ``sqlite_support.apply_wal_with_fallback`` keeps sole ownership of
    ``journal_mode``/``synchronous``; ``'wal'`` applies 'compat' and then delegates the journal mode
    to that policy; ``'none'`` applies no pragmas.
    """
    if pragma_mode not in PRAGMA_MODES:
        raise ValueError(f"pragma_mode must be one of {PRAGMA_MODES}, got {pragma_mode!r}")

    requested = engine if isinstance(engine, str) else repr(engine)
    resolved = _canonical_engine(engine)
    reason = ""
    if resolved is None:
        reason = "unknown engine name"
        resolved = "sqlite3"
    elif resolved == "libsql" and _load_libsql()[1] is None:
        reason = "libsql binding not importable"
        resolved = "sqlite3"

    target = str(path)
    # ``reason`` is set exactly when the requested engine could not be served.
    fallback = bool(reason)

    if resolved == "libsql":
        return _connect_libsql(
            target,
            requested=requested,
            read_only=read_only,
            encryption_key=encryption_key,
            sync_url=sync_url,
            auth_token=auth_token,
            check_same_thread=check_same_thread,
            busy_timeout_ms=busy_timeout_ms,
            pragma_mode=pragma_mode,
            fallback=fallback,
            reason=reason,
        )
    return _connect_sqlite(
        target,
        requested=requested,
        read_only=read_only,
        encryption_key=encryption_key,
        sync_url=sync_url,
        check_same_thread=check_same_thread,
        busy_timeout_ms=busy_timeout_ms,
        pragma_mode=pragma_mode,
        fallback=fallback,
        reason=reason,
    )


def _connect_sqlite(
    target: str,
    *,
    requested: str,
    read_only: bool,
    encryption_key: Optional[bytes | str],
    sync_url: Optional[str],
    check_same_thread: bool,
    busy_timeout_ms: int,
    pragma_mode: str,
    fallback: bool,
    reason: str,
):
    if encryption_key is not None:
        # Honouring this would need SQLCipher/libsql. Opening plaintext while the caller believes the
        # file is encrypted is a security failure, not a capability gap.
        raise ValueError(
            "encryption_key requires engine='libsql' (or a SQLCipher-enabled sqlite3); refusing to open "
            "an unencrypted state database"
        )
    if sync_url:
        logger.warning("sync_url is a libsql feature; ignoring it for the sqlite3 connection to %s", target)

    memory = _is_memory(target)
    is_uri = target.startswith("file:")
    if not memory and not is_uri:
        db_path = Path(target)
        if read_only:
            if not db_path.exists():
                raise FileNotFoundError(f"cannot open read-only database that does not exist: {db_path}")
            connect_target = _read_only_uri(db_path)
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            connect_target = target
    else:
        connect_target = target

    conn = sqlite3.connect(
        connect_target,
        timeout=busy_timeout_ms / 1000,
        check_same_thread=check_same_thread,
        isolation_level=None,  # autocommit: GroupCommitWriter owns BEGIN IMMEDIATE..COMMIT
        uri=is_uri or (read_only and not memory),
    )
    try:
        if pragma_mode in ("compat", "wal"):
            _apply_compat_pragmas(conn, busy_timeout_ms)
        if pragma_mode == "wal" and not read_only and not memory:
            _apply_wal_policy(conn, target)
    except BaseException:
        conn.close()
        raise

    _record(EngineResolution(requested=requested, engine="sqlite3", fallback=fallback, reason=reason))
    return conn


def _connect_libsql(
    target: str,
    *,
    requested: str,
    read_only: bool,
    encryption_key: Optional[bytes | str],
    sync_url: Optional[str],
    auth_token: Optional[str],
    check_same_thread: bool,
    busy_timeout_ms: int,
    pragma_mode: str,
    fallback: bool,
    reason: str,
):
    module, connector = _load_libsql()
    if connector is None:  # pragma: no cover - connect() resolved sqlite3 before calling this
        raise RuntimeError("libsql was requested but no binding is importable")
    if read_only:
        logger.warning("read_only is not enforced by the libsql binding; opening %s read-write", target)
    try:
        conn = _call_libsql_connect(
            connector,
            target,
            sync_url=sync_url,
            auth_token=auth_token,
        )
    except TypeError:
        # Older/bare bindings that reject a kwarg even though the signature advertised it.
        # Retry with the bare path rather than failing the open: the pragmas below still apply
        # and sync_url is re-reported by the caller when it matters.
        logger.warning("%s connect() rejected the keyword set; retrying with the bare path",
                       getattr(getattr(connector, "__self__", None), "__name__", "libsql"))
        conn = connector(target)
    if encryption_key is not None:
        # The bindings that accept a key take it at connect(); the DB-API one does not, so a key here
        # cannot be honoured and pretending otherwise would leave plaintext on disk.
        logger.warning("encryption_key was not accepted by %s; the file is NOT encrypted", module.__name__)

    if pragma_mode in ("compat", "wal"):
        _apply_compat_pragmas(conn, busy_timeout_ms)
        # libsql enforces foreign keys by default; sqlite3 (and therefore every caller that never
        # asked for them) does not. Without this, an out-of-order insert that has always worked
        # starts raising IntegrityError the moment the engine changes. open_db re-enables them
        # after this call when it was asked to (foreign_keys=True).
        try:
            conn.execute("PRAGMA foreign_keys=OFF")
        except Exception:  # health: allow BLE001 -- a pragma the binding lacks must not block the open
            logger.debug("libsql rejected PRAGMA foreign_keys=OFF")
    if pragma_mode == "wal":
        logger.debug("pragma_mode='wal' is sqlite3-only; libsql keeps its own journal policy")

    # The binding returns a Rust object that cannot carry row_factory, is not iterable as a
    # cursor, and raises builtins.ValueError for every failure. sqlite_libsql_compat restores the
    # sqlite3 contract (Row, iterable cursors, honest exhaustion/rowcount, error classes) so the
    # 244 `except sqlite3.*` handlers and the 23 row_factory sites keep working unchanged.
    from sqlite_libsql_compat import wrap as _wrap_libsql

    conn = _wrap_libsql(conn, path=target)

    _record(EngineResolution(requested=requested, engine="libsql", fallback=fallback, reason=reason))
    return conn


# --------------------------------------------------------------------------------------------------
# Capability probe
# --------------------------------------------------------------------------------------------------


def _probe_capability(conn: Any, ddl: str, exercise: Optional[Sequence[str]] = None) -> bool:
    """Create one temp virtual table, optionally exercise it, always drop it. True on success."""
    name = f"hermes_probe_{uuid.uuid4().hex}"
    script = [ddl.format(name=name)]
    if exercise:
        script.extend(statement.format(name=name) for statement in exercise)
    try:
        for statement in script:
            conn.execute(statement)
        return True
    except Exception:  # health: allow BLE001 -- "module missing" has a different class per driver
        return False
    finally:
        try:
            conn.execute(f"DROP TABLE IF EXISTS temp.{name}")
        except Exception:  # health: allow BLE001 -- a temp table that never existed needs no drop
            pass


def probe(conn: Any) -> dict:
    """``{fts5, trigram, vector, sqlite_version}`` measured on *conn* with temp virtual tables.

    Each capability is an independent try/except, so one missing module never hides the others, and
    every temp table is dropped in a ``finally``. Requires no open transaction (temp DDL would join
    it and a failure would poison the caller's batch).
    """
    if _in_transaction(conn):
        raise RuntimeError("probe() requires a connection with no open transaction")

    capabilities: dict[str, Any] = {
        "fts5": _probe_capability(
            conn,
            "CREATE VIRTUAL TABLE temp.{name} USING fts5(body)",
            ("INSERT INTO temp.{name}(body) VALUES ('hello world')",
             # MATCH takes the bare table name: ``temp.name MATCH`` parses as db.table and fails.
             "SELECT count(*) FROM {name} WHERE {name} MATCH 'hello'"),
        ),
        # trigram (SQLite >= 3.34) is what powers substring search; 'bcd' inside 'abcdef' matches only
        # under the trigram tokenizer, so the exercise proves the tokenizer, not just the module.
        "trigram": _probe_capability(
            conn,
            "CREATE VIRTUAL TABLE temp.{name} USING fts5(body, tokenize='trigram')",
            ("INSERT INTO temp.{name}(body) VALUES ('abcdef')",
             "SELECT count(*) FROM {name} WHERE {name} MATCH 'bcd'"),
        ),
        # vec0 is sqlite-vec. The insert proves the vector type parsed, not just the module name.
        "vector": _probe_capability(
            conn,
            "CREATE VIRTUAL TABLE temp.{name} USING vec0(embedding float[4])",
            ("INSERT INTO temp.{name}(rowid, embedding) VALUES (1, '[0.1, 0.2, 0.3, 0.4]')",
             "SELECT count(*) FROM temp.{name}"),
        ),
    }

    version = ""
    try:
        row = conn.execute("SELECT sqlite_version()").fetchone()
        version = str(row[0]) if row and row[0] is not None else ""
    except Exception:  # health: allow BLE001 -- version is informational, capabilities are not
        version = ""
    if not version:
        version = str(getattr(sqlite3, "sqlite_version", ""))
    capabilities["sqlite_version"] = version
    return capabilities


# --------------------------------------------------------------------------------------------------
# Snapshot
# --------------------------------------------------------------------------------------------------


def backup_to(conn: Any, dest_path: Path | str) -> Path:
    """Write a consistent snapshot of *conn* to *dest_path* with ``VACUUM INTO``.

    Refuses to overwrite an existing file (``FileExistsError``): ``VACUUM INTO`` would fail anyway,
    and clobbering a previous snapshot is never what the caller meant. Any pending work on a
    non-autocommit connection is committed first, because ``VACUUM`` cannot run inside a transaction.
    """
    dest = Path(dest_path)
    if dest.exists():
        raise FileExistsError(f"refusing to overwrite existing backup: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _in_transaction(conn):
        conn.commit()
    try:
        conn.execute("VACUUM INTO ?", (str(dest),))
        if _in_transaction(conn):
            conn.commit()
    except Exception as exc:
        message = str(exc).lower()
        if "already exists" in message or "output file" in message:
            raise FileExistsError(f"refusing to overwrite existing backup: {dest}") from exc
        raise
    return dest


# --------------------------------------------------------------------------------------------------
# Group commit
# --------------------------------------------------------------------------------------------------

_SENTINEL = object()


class GroupCommitWriter:
    """Serialize small writes through one background thread, one transaction per drained batch.

    ``submit`` returns a :class:`~concurrent.futures.Future` that *always* settles: the batch commits
    and every future gets its statement's rowcount, or the batch fails, is rolled back, and each
    statement is retried alone so one bad statement fails only its own future instead of poisoning
    the batch. Statements that already failed the batch are retried individually and may then succeed
    (a batch failure can be a per-statement constraint, not a driver fault).

    The queue is bounded (backpressure instead of unbounded memory) and ``close(timeout)`` drains
    everything still queued before the worker exits. Use the connection from this writer's thread
    only; the connection must have been opened with ``check_same_thread=False`` (the default of
    :func:`connect`).
    """

    def __init__(
        self,
        conn: Any,
        max_queue: int = 10000,
        max_batch: int = 512,
        log_path: Path | str | None = None,
        slow_ms: float = 50.0,
    ) -> None:
        self._conn = conn
        self._max_batch = max(1, int(max_batch))
        self._slow_ms = float(slow_ms)
        self._log_path = Path(log_path) if log_path else None
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(max_queue)))
        # Gate held for the (short) submit-put and the close-sentinel-put: this is what makes the
        # sentinel a true terminator, so a submit can never land behind it and hang.
        self._gate = threading.Lock()
        self._state_lock = threading.Lock()
        self._closing = False
        self._closed = False
        self._stats = {
            "batches": 0,
            "batch_failures": 0,
            "statements": 0,
            "statement_failures": 0,
            "retried": 0,
        }
        self._thread = threading.Thread(
            target=self._run, name="hermes-group-commit", daemon=True
        )
        self._thread.start()

    # -- public API ---------------------------------------------------------------------------

    def submit(self, sql: str, params: Iterable = ()) -> Future:
        """Queue one statement; the returned future settles with its rowcount or its exception."""
        future: Future = Future()
        with self._gate:
            if self._closed or self._closing:
                raise RuntimeError("GroupCommitWriter is closed")
            self._queue.put((future, sql, tuple(params)))
        return future

    def close(self, timeout: Optional[float] = 30.0) -> bool:
        """Stop accepting work, drain the queue, join the worker. True when it drained in *timeout*."""
        with self._state_lock:
            if self._closed:
                return True
            self._closing = True
        with self._gate:
            self._queue.put(_SENTINEL)
        self._thread.join(timeout)
        drained = not self._thread.is_alive()
        if not drained:
            # The worker is still finishing the batch it is in; anything still queued can no longer
            # run, so settle it with an error rather than leaving a Future pending forever.
            self._fail_pending(RuntimeError("GroupCommitWriter.close() timed out before executing this statement"))
        with self._state_lock:
            self._closed = True
        return drained

    def stats(self) -> dict:
        """Counters snapshot (``batches`` = transactions attempted, ``retried`` = one-by-one replays)."""
        with self._state_lock:
            return dict(self._stats)

    def __enter__(self) -> GroupCommitWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # -- worker -------------------------------------------------------------------------------

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is _SENTINEL:
                    return
                if self._run_batch(item):
                    # Sentinel picked up mid-drain: everything queued before it is now durable.
                    return
        except BaseException as exc:  # health: allow BLE001 -- the worker must never die silently
            logger.exception("group-commit worker crashed: %s", exc)
        finally:
            self._fail_pending(RuntimeError("GroupCommitWriter stopped before executing this statement"))

    def _run_batch(self, first: tuple) -> bool:
        """Execute one drained batch in a single transaction. Returns True when a sentinel ended it.

        ``BEGIN IMMEDIATE`` is taken *before* draining: the write lock is acquired while the queue is
        still filling, so every statement that arrived during the wait joins this one transaction
        (that is what makes a burst one commit instead of N), and the drain itself is a
        ``get_nowait`` scan of items that are already enqueued.
        """
        batch = [first]
        rowcounts: list[int] = []
        stop = False
        started = time.perf_counter()
        try:
            self._begin()
            while len(batch) < self._max_batch:
                try:
                    nxt = self._queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is _SENTINEL:
                    stop = True
                    break
                batch.append(nxt)
            for _future, sql, params in batch:
                rowcounts.append(self._execute(sql, params))
            self._conn.commit()
        except Exception as exc:
            self._rollback()
            with self._state_lock:
                self._stats["batch_failures"] += 1
            self._log_event(
                {
                    "event": "batch_failed",
                    "count": len(batch),
                    "error": repr(exc),
                    "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
                }
            )
            for retried, (future, sql, params) in enumerate(batch):
                self._retry_single(future, sql, params)
        else:
            for (future, _sql, _params), rowcount in zip(batch, rowcounts):
                self._settle(future, result=rowcount)
            with self._state_lock:
                self._stats["batches"] += 1
                self._stats["statements"] += len(batch)
            self._log_slow(started, len(batch), batch_succeeded=True)
        # A sentinel picked up mid-drain ends the worker after this batch is durable.
        return stop

    def _retry_single(self, future: Future, sql: str, params: tuple) -> None:
        """Replay one statement in its own transaction so a neighbour's failure stays local."""
        if future.done():  # cancelled by the caller
            return
        try:
            self._begin()
            rowcount = self._execute(sql, params)
            self._conn.commit()
        except Exception as exc:
            self._rollback()
            with self._state_lock:
                self._stats["statement_failures"] += 1
                self._stats["retried"] += 1
            self._settle(future, exception=exc)
            self._log_event({"event": "statement_failed", "sql": sql, "error": repr(exc)})
        else:
            with self._state_lock:
                self._stats["retried"] += 1
                self._stats["statements"] += 1
            self._settle(future, result=rowcount)
            self._log_event({"event": "statement_retried_ok", "sql": sql})

    # -- primitives ---------------------------------------------------------------------------

    def _begin(self) -> None:
        if _in_transaction(self._conn):
            # A dedicated writer connection should never carry a leftover transaction; drop it rather
            # than commit work nobody asked to keep.
            self._rollback()
        self._conn.execute("BEGIN IMMEDIATE")

    def _execute(self, sql: str, params: tuple) -> int:
        cursor = self._conn.execute(sql, params)
        return int(cursor.rowcount if cursor.rowcount is not None else -1)

    def _rollback(self) -> None:
        try:
            self._conn.rollback()
        except Exception as exc:  # health: allow BLE001 -- nothing left to roll back
            logger.debug("rollback failed: %s", exc)

    @staticmethod
    def _settle(future: Future, *, result: Any = None, exception: Optional[BaseException] = None) -> None:
        if future.done():
            return
        try:
            if exception is not None:
                future.set_exception(exception)
            else:
                future.set_result(result)
        except Exception:  # pragma: no cover - InvalidStateError only on a cancelled future
            logger.debug("future already settled", exc_info=True)

    def _fail_pending(self, error: BaseException) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            if item is _SENTINEL:
                continue
            self._settle(item[0], exception=error)

    # -- logging ------------------------------------------------------------------------------

    def _log_slow(self, started: float, count: int, *, batch_succeeded: bool) -> None:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if elapsed_ms < self._slow_ms:
            return
        logger.warning("group-commit batch of %d took %.1f ms (slow_ms=%.1f)", count, elapsed_ms, self._slow_ms)
        self._log_event(
            {
                "event": "slow_batch",
                "count": count,
                "elapsed_ms": round(elapsed_ms, 3),
                "ok": batch_succeeded,
            }
        )

    def _log_event(self, record: dict) -> None:
        """Append one JSON line to ``log_path``; logging must never fail a write."""
        if self._log_path is None:
            return
        record = dict(record)
        record.setdefault("ts", time.time())
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
        except OSError as exc:
            logger.debug("group-commit log write failed: %s", exc)
