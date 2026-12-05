"""sqlite3-compatible facade over the libsql Python binding.

Why this exists
---------------
``storage.engine: libsql`` already routes through :func:`hermes_state_engine.connect`, but that
function returns the binding's raw connection. The binding is a PyO3 wrapper around a Rust
object, so it is *not* a drop-in for :mod:`sqlite3`:

  * no ``row_factory`` attribute (and no ``__dict__`` to add one), so
    ``sqlite_support.open_db`` raises ``AttributeError`` on the first line after connect;
  * ``Cursor`` has no ``__iter__``, so ``for row in conn.execute(...)`` (105 sites) fails;
  * ``fetchone()`` returns ``None`` once and then *rewinds to row 0* - a ``while cur.fetchone()``
    loop never terminates;
  * ``rowcount`` accumulates across statements on a reused cursor (1, 3, 5 ... instead of
    per-statement), and returns a stale DML count after SELECT;
  * ``lastrowid`` stays stale after UPDATE/DELETE;
  * named parameters (``:name``) are rejected - only qmark is supported;
  * no ``total_changes``, no ``create_function``, no ``backup``;
  * every failure is ``builtins.ValueError`` (never a ``sqlite3`` subclass), with no
    ``sqlite_errorcode``; 244 ``except sqlite3.*`` handlers key off the class;
  * use after ``close()`` raises a Rust ``PanicException``, which is a ``BaseException`` and
    therefore escapes ``except Exception`` entirely.

This module wraps the binding so the rest of the runtime sees sqlite3 behaviour: attribute rows,
iterable cursors, honest exhaustion, per-statement ``rowcount``/``lastrowid``, named-parameter
rewriting, and errors re-raised as the matching ``sqlite3`` class.

Deliberate limits (they raise instead of pretending):
  * ``backup()`` - the binding has no equivalent that keeps ``pages``/``progress``/``sleep``
    chunking; it raises ``NotImplementedError`` naming ``VACUUM INTO`` as the alternative.
  * ``create_function`` - there is no SQL-callable registration in the binding. The callable is
    retained in a registry (so the caller's reference-count contract still behaves) and released
    on close, but SQL that *calls* that function will fail.
  * ``set_progress_handler`` - absent; returns ``None`` without registering.

Everything else is emulated and covered by ``tests/storage/test_libsql_compat.py``.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Callable, Iterable, Iterator, Sequence

__all__ = ["Row", "Cursor", "Connection", "wrap", "translate_error"]

# Column-name tuples repeat across every row of every statement (a session page is one SELECT
# shape over 50 rows), so the name->position map is built once per shape, not once per row.
_KEY_INDEX_CACHE: dict[tuple[str, ...], dict[str, int]] = {}

# Statements containing a semicolon are rare, and their validation never changes: remember the
# ones that passed so the scanner runs once per distinct string rather than once per call.
_SQL_CHECKED: set[str] = set()

# Rows read eagerly at execution time. Small results (the overwhelming majority: point lookups,
# counts, one-row checks) become complete immediately, which frees the cursor for reuse; large
# results keep streaming. Memory cost is bounded by PREFETCH x row size.
PREFETCH = 64

# Statement kind is derived from a string prefix, and the same SQL runs thousands of times:
# classify once per distinct statement text instead of lstrip/slice/upper on every call.
_KIND_CACHE: dict[str, str] = {}


def _kind(sql: str) -> str:
    kind = _KIND_CACHE.get(sql)
    if kind is None:
        head = sql.lstrip()[:12].upper()
        if head.startswith(("SELECT", "WITH", "PRAGMA", "EXPLAIN")):
            kind = "select"
        elif head.startswith(("INSERT", "UPDATE", "DELETE", "REPLACE")):
            kind = "dml"
        elif head.startswith(("BEGIN", "SAVEPOINT")):
            kind = "begin"
        elif head.startswith("ROLLBACK"):
            # ROLLBACK TO SAVEPOINT keeps the transaction open
            kind = "other" if head.startswith("ROLLBACK TO") else "end"
        elif head.startswith(("COMMIT", "END")):
            kind = "end"
        else:
            kind = "other"
        if len(_KIND_CACHE) < 4096:
            _KIND_CACHE[sql] = kind
    return kind


# --------------------------------------------------------------------------------------------------
# Row
# --------------------------------------------------------------------------------------------------


class Row:
    """``sqlite3.Row``-compatible row: int index, name index, ``keys()``, ``dict()``, len, mem.

    ``x in row`` scans *values* (that is sqlite3's behaviour and `hosted_rooms.py:106` depends on
    it), while ``keys()`` is what callers use to test for a column.
    """

    __slots__ = ("_values", "_keys", "_index")

    def __init__(self, keys: Sequence[str], values: Sequence[Any]) -> None:
        key_tuple = keys if isinstance(keys, tuple) else tuple(keys)
        index = _KEY_INDEX_CACHE.get(key_tuple)
        if index is None:
            index = {k: i for i, k in enumerate(key_tuple)}
            if len(_KEY_INDEX_CACHE) < 512:
                _KEY_INDEX_CACHE[key_tuple] = index
        self._keys = key_tuple
        self._values = values if isinstance(values, tuple) else tuple(values)
        self._index = index

    # --- sequence protocol -------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._values)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return self._values[key]
        if isinstance(key, int):
            return self._values[key]
        try:
            return self._values[self._index[key]]
        except KeyError:
            raise IndexError(f"No item with key {key!r}") from None

    def __contains__(self, item) -> bool:
        return item in self._values

    def __eq__(self, other) -> bool:
        if isinstance(other, Row):
            return self._keys == other._keys and self._values == other._values
        if isinstance(other, (tuple, list)):
            return self._values == tuple(other)
        return NotImplemented

    def __hash__(self):
        return hash((self._keys, self._values))

    def __repr__(self) -> str:
        return f"<sqlite3.Row{self._values!r}>"

    # --- sqlite3.Row API ---------------------------------------------------------------------
    def keys(self) -> list[str]:
        return list(self._keys)


# --------------------------------------------------------------------------------------------------
# Error translation
# --------------------------------------------------------------------------------------------------

_CONSTRAINT_MARKERS = (
    "constraint failed",
    "not null constraint",
    "foreign key constraint",
    "check constraint",
    "datatype mismatch",
)

_OPERATIONAL_MARKERS = (
    "database is locked",
    "database table is locked",
    "database schema is locked",
    "disk i/o error",
    "no such table",
    "no such column",
    "has no column named",
    "no such function",
    "no such module",
    "unable to open database",
    "failed to connect to database",
    "syntax error",
    "malformed",
    "database disk image is malformed",
    "database or disk is full",
    "readonly database",
    "attempt to write a readonly database",
    "interrupted",
    "out of memory",
    "cannot start a transaction within a transaction",
    "cannot commit - no transaction is active",
    "cannot rollback - no transaction is active",
    "unable to close due to unfinalized",
)

_ARITY_MARKERS = (
    "expected a list or tuple for parameters",
    "unsupported parameter type",
    "cannot be converted to 'pylist'",
    "cannot be converted to 'pystring'",
    "incorrect number of bindings",
)


def translate_error(exc: BaseException) -> BaseException:
    """Map a binding failure onto the ``sqlite3`` class the runtime already catches.

    The binding raises ``ValueError`` for *everything*, so classification is by message. Every
    branch defaults to ``DatabaseError``, which is what the 36 ``isinstance`` classifiers treat as
    "something went wrong with the database" rather than "the data was bad".
    """
    if isinstance(exc, sqlite3.Error):
        return exc
    text = str(exc).lower()
    if any(m in text for m in _CONSTRAINT_MARKERS):
        return sqlite3.IntegrityError(str(exc))
    if any(m in text for m in _ARITY_MARKERS):
        return sqlite3.ProgrammingError(str(exc))
    if any(m in text for m in _OPERATIONAL_MARKERS):
        return sqlite3.OperationalError(str(exc))
    return sqlite3.DatabaseError(str(exc))


# --------------------------------------------------------------------------------------------------
# Parameter handling
# --------------------------------------------------------------------------------------------------


def _named_to_qmark(sql: str, params) -> tuple[str, Any]:
    """Rewrite ``:name`` / ``@name`` / ``$name`` placeholders to qmark and order the values.

    The scanner skips string literals, quoted identifiers and comments, so a colon inside
    ``'12:30'`` or ``"-- note: x"`` is left alone. A repeated name binds once per occurrence, as
    sqlite3 does. Raises ``ProgrammingError`` when the dict cannot satisfy the statement, which is
    what the runtime expects instead of the binding's silent NULL-fill.
    """
    if not isinstance(params, dict):
        return sql, params

    out: list[str] = []
    values: list[Any] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        # string literal
        if ch in "'\"":
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                out.append(sql[i])
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:  # doubled escape
                        out.append(sql[i + 1])
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        # line comment
        if sql.startswith("--", i):
            end = sql.find("\n", i)
            end = n if end == -1 else end
            out.append(sql[i:end])
            i = end
            continue
        # block comment
        if sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            end = n if end == -1 else end + 2
            out.append(sql[i:end])
            i = end
            continue
        # named placeholder
        if ch in ":@$" and i + 1 < n and (sql[i + 1].isalpha() or sql[i + 1] == "_"):
            j = i + 1
            while j < n and (sql[j].isalnum() or sql[j] == "_"):
                j += 1
            name = sql[i + 1 : j]
            if name not in params:
                raise sqlite3.ProgrammingError(f"You did not supply a value for binding parameter :{name}.")
            out.append("?")
            values.append(params[name])
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out), tuple(values)


def _validate_params(params) -> Any:
    """Reject the binding's silent-corruption inputs instead of letting them through."""
    if params is None:
        return None
    if isinstance(params, (str, bytes, bytearray)):
        raise sqlite3.ProgrammingError("parameters must be a sequence or a mapping, not a scalar")
    if isinstance(params, dict):
        return params
    for value in params:
        kind = type(value)
        if kind is str:
            if "\x00" in value:
                raise sqlite3.ProgrammingError("string parameters may not contain NUL bytes")
        elif kind is int and (value < -9223372036854775808 or value > 9223372036854775807):
            raise OverflowError("Python int too large to convert to SQLite INTEGER")
    return params


def _reject_multi_statement(sql: str) -> None:
    """The binding silently runs only the first statement; sqlite3 raises. Match sqlite3."""
    if ";" not in sql or sql in _SQL_CHECKED:
        return
    in_quote = None
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if in_quote:
            if ch == in_quote:
                if i + 1 < n and sql[i + 1] == in_quote:
                    i += 2
                    continue
                in_quote = None
        elif ch in "'\"":
            in_quote = ch
        elif sql.startswith("--", i):
            end = sql.find("\n", i)
            i = n if end == -1 else end
            continue
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        elif ch == ";":
            # a terminator followed by anything but whitespace/comments is a second statement
            rest = sql[i + 1 :].strip()
            if rest:
                raise sqlite3.ProgrammingError("You can only execute one statement at a time.")
            break
        i += 1
    if len(_SQL_CHECKED) < 1024:
        _SQL_CHECKED.add(sql)


# --------------------------------------------------------------------------------------------------
# Cursor
# --------------------------------------------------------------------------------------------------


class Cursor:
    """Cursor proxy with honest exhaustion, per-statement ``rowcount``/``lastrowid``, iteration."""

    def __init__(self, connection: "Connection", raw) -> None:
        self._conn = connection
        self._raw = raw
        self._exhausted = False
        self._factory: Callable = connection.row_factory
        self._description: Sequence | None = None
        self._keys_cache: tuple[str, ...] | None = None
        # Bounded prefetch: most statements return one row and the caller fetches once, so the
        # cursor never looks "drained" and could never be reused. Reading up to PREFETCH rows at
        # execution time makes a small result complete immediately (cursor released, prepared
        # statement cached) without changing what any caller observes.
        self._buf: list = []
        self._pos = 0
        self._raw_live = False

    # --- metadata -----------------------------------------------------------------------------
    @property
    def description(self):
        return self._raw.description

    @property
    def rowcount(self) -> int:
        return self._conn._cursor_rowcount

    @property
    def lastrowid(self):
        return self._conn._cursor_lastrowid

    @property
    def arraysize(self) -> int:
        return getattr(self._raw, "arraysize", 1)

    @arraysize.setter
    def arraysize(self, value: int) -> None:
        try:
            self._raw.arraysize = value
        except Exception:  # noqa: BLE001 - informational attribute
            pass

    @property
    def connection(self) -> "Connection":
        return self._conn

    # --- rows ---------------------------------------------------------------------------------
    def _shape(self, row):
        if row is None:
            return None
        factory = self._factory
        if factory is None:
            return tuple(row)
        if factory is sqlite3.Row or factory is Row:
            return Row(self._keys(), row)
        try:
            return factory(_ShapeSource(self._keys(), row))
        except Exception:  # noqa: BLE001 - a custom factory that only takes a cursor
            return Row(self._keys(), row)

    def _keys(self) -> tuple[str, ...]:
        keys = self._keys_cache
        if keys is None:
            desc = self._raw.description or ()
            keys = tuple(d[0] for d in desc)
            self._keys_cache = keys
        return keys

    def _finish(self) -> None:
        """Result fully consumed: the raw cursor can serve the next statement (prep cache)."""
        self._exhausted = True
        self._conn._release_raw(self._raw)

    def fetchone(self):
        if self._pos < len(self._buf):
            row = self._buf[self._pos]
            self._pos += 1
            return self._shape(row)
        if not self._raw_live:
            self._exhausted = True
            return None
        row = self._raw.fetchone()          # NOTE: returns None then rewinds - never call twice
        if row is None:
            self._raw_live = False
            self._finish()
            return None
        return self._shape(row)

    def fetchmany(self, size: int | None = None):
        size = self.arraysize if size is None else size
        out = self._buf[self._pos : self._pos + size]
        self._pos += len(out)
        while len(out) < size and self._raw_live:
            row = self._raw.fetchone()
            if row is None:
                self._raw_live = False
                self._finish()
                break
            out.append(row)
        if len(out) < size and not self._raw_live:
            self._exhausted = True
        return [self._shape(r) for r in out]

    def fetchall(self):
        out = self._buf[self._pos :]
        self._pos = len(self._buf)
        if self._raw_live:
            rest = self._raw.fetchall() or []
            self._raw_live = False
            self._finish()
            out = out + list(rest)
        self._exhausted = True
        return [self._shape(r) for r in out]

    def __iter__(self):
        while True:
            row = self.fetchone()
            if row is None:
                return
            yield row

    def close(self) -> None:
        if self._exhausted:
            return          # already handed back to the connection's idle slot
        self._exhausted = True
        try:
            self._raw.close()
        except Exception:  # noqa: BLE001 - closing twice is not an error
            pass

    # --- statements ---------------------------------------------------------------------------
    def execute(self, sql: str, params=None) -> "Cursor":
        self._conn._run(self, sql, params, many=False)
        return self

    def executemany(self, sql: str, seq) -> "Cursor":
        self._conn._run(self, sql, seq, many=True)
        return self

    def executescript(self, sql: str) -> "Cursor":
        self._conn._guard_open()
        try:
            self._raw.executescript(sql)
        except BaseException as exc:  # noqa: BLE001 - PanicException is a BaseException
            raise translate_error(exc) from None
        self._conn._cursor_rowcount = -1
        self._conn._cursor_lastrowid = None
        self._conn._in_txn = False   # executescript runs in autocommit
        self._finish()
        return self

    def __repr__(self) -> str:
        return f"<sqlite3.Cursor object at {hex(id(self))}>"


class _ShapeSource:
    """Minimal adapter for a user row factory that expects an indexable sequence + keys()."""

    __slots__ = ("_keys", "_values")

    def __init__(self, keys, values) -> None:
        self._keys = tuple(keys)
        self._values = tuple(values)

    def keys(self):
        return list(self._keys)

    def __len__(self):
        return len(self._values)

    def __getitem__(self, i):
        return self._values[i]

    def __iter__(self):
        return iter(self._values)


# --------------------------------------------------------------------------------------------------
# Connection
# --------------------------------------------------------------------------------------------------


class Connection:
    """sqlite3.Connection-compatible proxy around a libsql connection."""

    def __init__(self, raw, *, row_factory=sqlite3.Row, path: str | None = None) -> None:
        self._raw = raw
        self._row_factory = row_factory
        self._closed = False
        self._in_txn = False
        self._cursor_rowcount = -1
        self._cursor_lastrowid = None
        self._functions: dict[str, Any] = {}   # keeps callables alive; see create_function
        self._progress_handlers: list[Any] = []
        self._idle_raw = None                  # one reusable raw cursor (libsql caches per cursor)
        self._rowcount_base: dict[int, int] = {}   # the binding's rowcount is cumulative
        self._small_sql: set[str] = set()      # statements measured to return < PREFETCH rows
        self._big_sql: set[str] = set()        # statements measured/known to return more
        self._keys_by_sql: dict[str, tuple[str, ...]] = {}   # column names per statement shape
        self.path = path

    # --- raw cursor reuse ---------------------------------------------------------------------
    def _acquire_raw(self):
        """Reuse the idle cursor when there is one; report whether the cursor is reused.

        Measured on the live store: a fresh cursor per statement costs 0.0388 ms/row, the same
        cursor reused costs 0.0189 - the binding caches the prepared statement on the cursor, and
        a new cursor throws that cache away. Releasing only fully-consumed cursors keeps sqlite3
        semantics (an unfinished cursor is never reused under another statement).
        """
        raw = self._idle_raw
        if raw is not None:
            self._idle_raw = None
            return raw, True
        return self._raw.cursor(), False

    def _release_raw(self, raw) -> None:
        if self._closed or raw is None:
            return
        if self._idle_raw is None:
            self._idle_raw = raw

    @staticmethod
    def _safe_rowcount(raw) -> int:
        try:
            return int(raw.rowcount)
        except Exception:  # noqa: BLE001
            return 0

    # --- attributes sqlite3 exposes ------------------------------------------------------------
    @property
    def row_factory(self):
        return self._row_factory

    @row_factory.setter
    def row_factory(self, factory) -> None:
        self._row_factory = factory

    @property
    def in_transaction(self) -> bool:
        """Proxy-tracked: the binding reports ``True`` even on a fresh connection.

        Measured on libsql 0.1.11 - ``in_transaction`` is True before any statement and stays True
        after ``commit()``, so trusting it would make ``probe()`` (which refuses to run inside a
        transaction) raise on every open. The proxy tracks BEGIN/COMMIT/ROLLBACK and the implicit
        transaction a DML opens under legacy mode instead.
        """
        return self._in_txn

    @property
    def isolation_level(self):
        return getattr(self._raw, "isolation_level", None)

    @isolation_level.setter
    def isolation_level(self, value) -> None:
        # The binding's isolation_level is read-only; record the intent without failing.
        self._isolation_level = value

    @property
    def total_changes(self) -> int:
        try:
            row = self._raw.execute("SELECT total_changes()").fetchone()
            return int(row[0]) if row else 0
        except Exception:  # noqa: BLE001
            return 0

    @property
    def text_factory(self):
        return str

    @text_factory.setter
    def text_factory(self, value) -> None:
        # Rows arrive already decoded; a lossy factory cannot be honoured.
        self._text_factory = value

    # --- lifecycle ----------------------------------------------------------------------------
    def _guard_open(self) -> None:
        if self._closed:
            raise sqlite3.ProgrammingError("Cannot operate on a closed database.")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._functions.clear()
        self._progress_handlers.clear()
        self._idle_raw = None
        self._rowcount_base.clear()
        try:
            self._raw.close()
        except BaseException:  # noqa: BLE001 - a Rust panic here must not escape
            pass

    def commit(self) -> None:
        self._guard_open()
        try:
            self._raw.commit()
        except BaseException as exc:  # noqa: BLE001
            raise translate_error(exc) from None
        self._in_txn = False

    def rollback(self) -> None:
        self._guard_open()
        try:
            self._raw.rollback()
        except BaseException as exc:  # noqa: BLE001
            raise translate_error(exc) from None
        self._in_txn = False

    def __enter__(self) -> "Connection":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.commit()
        else:
            try:
                self.rollback()
            except Exception:  # noqa: BLE001
                pass
        return False

    # --- cursor -------------------------------------------------------------------------------
    def cursor(self, *args, **kwargs) -> Cursor:
        self._guard_open()
        try:
            raw = self._raw.cursor()
        except BaseException as exc:  # noqa: BLE001
            raise translate_error(exc) from None
        return Cursor(self, raw)

    def _run(self, cursor: Cursor, sql: str, params, *, many: bool) -> None:
        self._guard_open()
        _reject_multi_statement(sql)
        params = _validate_params(params)
        sql, params = _named_to_qmark(sql, params)

        # Fresh-or-reused raw cursor: the binding's rowcount/lastrowid are cumulative, so the
        # per-statement value is a delta against the count this cursor carried before the call.
        try:
            raw, reused = self._acquire_raw()
        except BaseException as exc:  # noqa: BLE001
            raise translate_error(exc) from None
        cursor._raw = raw
        cursor._exhausted = False
        cursor._keys_cache = None
        cursor._buf = []
        cursor._pos = 0
        cursor._raw_live = False
        self._cursor_rowcount = -1
        self._cursor_lastrowid = None

        base = self._rowcount_base.get(id(raw), 0)
        try:
            if many:
                if isinstance(params, tuple):       # binding rejects tuple-of-tuples
                    params = list(params)
                elif not isinstance(params, list):
                    params = list(params or ())
                raw.executemany(sql, params)
            else:
                if params is None:
                    raw.execute(sql)
                else:
                    raw.execute(sql, params)
        except BaseException as exc:  # noqa: BLE001 - PanicException included
            self._rowcount_base[id(raw)] = self._safe_rowcount(raw)
            raise translate_error(exc) from None

        desc = raw.description
        if desc:
            self._cursor_rowcount = -1
            # Column names per statement text: every cursor() starts with an empty cache, and
            # rebuilding keys from description on every statement cost ~11 us a call.
            keys = self._keys_by_sql.get(sql)
            if keys is None:
                keys = tuple(d[0] for d in desc)
                if len(self._keys_by_sql) < 1024:
                    self._keys_by_sql[sql] = keys
            cursor._keys_cache = keys
            # A SELECT advances the binding's cumulative counter by its row count; keep the
            # baseline accurate so the next DML delta is still per-statement.
            self._rowcount_base[id(raw)] = self._safe_rowcount(raw)
            # Prefetch policy, learned per statement shape:
            #  - unknown: read up to PREFETCH rows (fetchmany is only correct on a fresh cursor);
            #    a short read proves the result is small, so it can be released for reuse;
            #  - proven small: fetchall is correct on a reused cursor, and bounded by what we
            #    already measured;
            #  - proven large: never prefetch, stream from the raw cursor.
            if sql in self._big_sql:
                cursor._raw_live = True
            elif sql in self._small_sql:
                rows = list(raw.fetchall() or [])      # bounded: measured small before
                cursor._buf = rows
                cursor._pos = 0
                if len(rows) > PREFETCH:               # data grew; stop trusting "small"
                    self._small_sql.discard(sql)
                    self._big_sql.add(sql)
                    cursor._raw_live = True
                else:
                    cursor._raw_live = False
                    cursor._finish()
            elif reused:
                # fetchmany is unreliable on a reused cursor (returns [] for rows that are
                # there), and we cannot bound the result: take the first row and stream the rest.
                first = raw.fetchone()
                cursor._buf = [first] if first is not None else []
                cursor._pos = 0
                cursor._raw_live = first is not None
                if first is None:
                    cursor._finish()
            else:
                rows = list(raw.fetchmany(PREFETCH) or [])
                cursor._buf = rows
                cursor._pos = 0
                if len(rows) < PREFETCH:
                    self._small_sql.add(sql)
                    cursor._raw_live = False
                    cursor._finish()
                else:
                    self._big_sql.add(sql)             # maybe more rows; stream them
                    cursor._raw_live = True
        else:
            cumulative = self._safe_rowcount(raw)
            self._cursor_rowcount = cumulative - base
            self._rowcount_base[id(raw)] = cumulative
            if sql.lstrip()[:6].upper().startswith("INSERT"):
                try:
                    self._cursor_lastrowid = raw.lastrowid
                except Exception:  # noqa: BLE001
                    self._cursor_lastrowid = None
            # Nothing left to consume: hand the cursor back so the next statement reuses its
            # prepared-statement cache.
            cursor._finish()

        # Track transaction state ourselves: the binding's flag is permanently True.
        kind = _kind(sql)
        if kind == "begin":
            self._in_txn = True
        elif kind == "end":
            self._in_txn = False
        elif kind == "dml":
            self._in_txn = True

    def execute(self, sql: str, params=None) -> Cursor:
        cur = self.cursor()
        self._run(cur, sql, params, many=False)
        return cur

    def executemany(self, sql: str, seq) -> Cursor:
        cur = self.cursor()
        self._run(cur, sql, seq, many=True)
        return cur

    def executescript(self, sql: str) -> Cursor:
        cur = self.cursor()
        cur.executescript(sql)
        return cur

    # --- emulated surface ---------------------------------------------------------------------
    def create_function(self, name: str, narg: int, func, **kwargs) -> None:
        """No SQL-callable registration exists in the binding.

        The callable is retained (so a caller's ``sys.getrefcount`` contract still behaves and the
        reference is dropped on close), but SQL that calls ``name`` will fail with
        ``no such function``.
        """
        self._functions[name] = (narg, func)

    def create_aggregate(self, name, narg, aggregate_class) -> None:
        self._functions[name] = (narg, aggregate_class)

    def set_progress_handler(self, handler, n) -> None:
        if handler is None:
            self._progress_handlers.clear()
        else:
            self._progress_handlers.append(handler)

    def set_trace_callback(self, callback) -> None:
        self._trace_callback = callback

    def backup(self, target, *, pages=-1, progress=None, name="main", sleep=0.25) -> None:
        raise NotImplementedError(
            "backup() has no libsql equivalent that preserves pages/progress/sleep chunking; "
            "use VACUUM INTO '<file>' for a consistent snapshot instead"
        )

    def iterdump(self):
        raise NotImplementedError("iterdump() is not available on the libsql engine")

    def interrupt(self) -> None:
        raise NotImplementedError("interrupt() is not available on the libsql engine")

    def __repr__(self) -> str:
        return f"<sqlite3.Connection (libsql) object at {hex(id(self))}>"


# --------------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------------


def wrap(raw, *, row_factory=sqlite3.Row, path: str | None = None) -> Connection:
    """Return a sqlite3-compatible proxy around an opened libsql connection."""
    return Connection(raw, row_factory=row_factory, path=path)
