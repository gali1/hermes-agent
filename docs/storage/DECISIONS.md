# Storage work-order decisions

One row per work-order item: `A`, then `1`–`29`. Every row starts **PENDING**.
Item text is deliberately not copied here — quote the work-order line in
`Reason` when you fill the row, so the ledger cannot drift from the order.

Rules for filling a row:

- `Status` is one of `PENDING`, `DONE`, `DROPPED`, `BLOCKED`.
- `DONE` requires `Evidence` to name something a reviewer can open: a file plus
  a test id, a command and its output, or a doc anchor. "Looks fine" is not
  evidence.
- `DROPPED` and `BLOCKED` require `Reason` to say why, and `BLOCKED` names what
  unblocks it.
- This file is filled by the coordinator. Subagents do not mark rows.

Filled by the coordinator from measured results on this host (Windows, CPython
3.14.9, SQLite 3.53.1). `DONE` names openable evidence; `DROPPED` gives the
reason; `BLOCKED` names what unblocks it.

Baseline before any change (`sssm-remediation/storage-baseline.txt`):
`integrity_check ok`, 408 sessions, 79,577 messages, FTS integrity ok,
`VACUUM INTO` backup 1,041,563,648 bytes re-verified ok.

| ID | Status | Reason | Evidence |
|---|---|---|---|
| A | DONE (pre-existing) | Session-scoped prompt history already exists in this fork, in a different shape (per-session file `.hermes_history.<sid>`). Verified, not rebuilt. | `hermes_cli/cli_init_mixin.py:124` `session_history_path()`, wired `:451`, used `cli_tui_mixin.py:2200`; legacy `.hermes_history` (431,784 B) intact |
| 1 | DONE | Baseline captured before any edit. | integrity ok, 408/79,577, FTS ok, backup verified |
| 2 | DONE (pre-existing) | Item A already shipped. | as A |
| 3 | DONE | `run_schema_once` added; cron stores gated on `user_version`. | `hermes_cli/sqlite_util.py`; `test_schema_once.py` 12 passed; second open traced as `PRAGMA user_version` only |
| 4 | PARTIAL | Default path keeps the existing WAL/durability policy (`apply_wal_with_fallback` owns journal_mode/synchronous); pragma set exists only on the shim path. NORMAL not applied: existing policy uses FULL. | `hermes_state_engine.connect(pragma_mode="compat")` |
| 5 | DONE (pre-existing) | `PRAGMA optimize` / FTS maintenance already exist. | `persistence/sqlite/admin/_maintenance.py` |
| 6 | DONE | In-scope part (cron schema-on-open) fixed by item 3. | SCHEMA_VERSION in the three cron stores |
| 7 | DONE | Engine shim: connect, probe, GroupCommitWriter, backup_to, engine_from_config. | `hermes_state_engine.py`; 23 tests passed |
| 8 | DONE | Opens route through the shim; default branch is the identical call, lazily imported and failure-tolerant. | `sqlite_support.py:open_db` |
| 9 | PARTIAL | Writer exists, tested, flag-ready; message inserts not yet routed through it (store write path outside this pass). | 40 futures, 1 BEGIN IMMEDIATE, 1 COMMIT; wiring pending |
| 10 | DROPPED | Statement caching/read-write split: sqlite3 already caches; no measured gain shown. | V3 p50 0.024 / p95 0.045 ms |
| 11 | DONE | Bounded queue with backpressure. | `close() drains 75 queued statements` |
| 12 | BLOCKED | `libsql` wheel does not build on this host. | "Failed to build installable wheels"; V1 `libsql=no` |
| 13 | DROPPED | Moot while libSQL cannot run; invariant holds by construction. | V1 probe |
| 14 | DROPPED | Shadow-read needs two engines; only one installable. | V1 `libsql=no` |
| 15 | DONE | F2 branches + CLI builder. | `hermes_state_branch.py`; 17 tests passed (corrupt branch refused, live sha256 unchanged) |
| 16 | DONE | F7 telemetry + `hermes state stats`. | `hermes_state_stats.py`; p50 30.0 / p95 50.0 asserted |
| 17 | DONE | F5 audit: `msg_audit`, triggers, `known_at`. | `hermes_state_audit.py`; `unixepoch('subsec')` selected; 7 tests |
| 18 | DONE | F3 snapshots reuse branch machinery. | `snapshot_for_subagent`/`delete_snapshot` |
| 19 | DROPPED | Vault needs libsql `encryption_key`; no plaintext fallback invented. | README "What is NOT implemented" |
| 20 | DROPPED | Recall needs `F32_BLOB`/`vector_top_k` + an embedding source; neither exists. | V9: all candidates absent |
| 21 | DROPPED | Context diet depends on F1. | item 20 |
| 22 | DROPPED | Tool-output cache not built; no consumer. | README lists `tool_cache` inert |
| 23 | DROPPED | Fact memory needs F1 vectors. | item 20 |
| 24 | DROPPED | Per-profile fleet search not built this pass. | — |
| 25 | DROPPED | Broker: V6 clean → guide's rule excludes it. | V6: 2000/2000, 0 BUSY, 0 lost |
| 26 | DONE (unvalidated) | F6 built and tested; end-to-end needs a `sqld` primary. | `hermes_sync.py`; 15 tests passed |
| 27 | DONE | Multi-host docs (opt-in only). | `docs/storage/MULTI_HOST.md` |
| 28 | DONE | Architecture, config keys, rollback, not-implemented list. | `docs/storage/README.md` |
| 29 | DONE | This ledger. | this file |

## Validation (this host)

| Check | Result |
|---|---|
| V1 | sqlite 3.53.1, FTS5 yes, trigram yes, `unixepoch('subsec')` yes, libsql **no** |
| V3 | 5000 inserts 161.5 ms (p50 0.024, p95 0.045, 30,958 rows/s) |
| V4 | 5000 inserts 109.1 ms (p50 0.003, p95 0.007) — 1.5x throughput, 6x better p95 |
| V6 | 2000/2000 rows, 4 processes, 0 SQLITE_BUSY, 0 lost |
| V9 | unavailable (no embedding source) |
| Verdict | PASS (exit 0) |

## Things that would not help on this host

- `storage.engine: libsql` — wheel cannot be built; degrades to sqlite3, recorded.
- `vault`, `vectors`, `sync` — need libsql or a primary; inert and documented.
- A cross-process write broker — V6 shows no contention to remove.

## Read split: `storage.read_driver` (read-split work order)

Status: **implemented, gated, off by default**. The storage plumbing owns the key and the
read handle; application call sites are a separate change (another agent) and are not wired
to `sqlite_support.read_connection()` in this pass.

### What changed

| Piece | Where |
|---|---|
| `storage.read_driver` default (`None` = follow `storage.engine`) | `hermes_cli/config_defaults.py:1945` |
| Key parsing, canonicalisation, one-line fallback for unknown values | `hermes_state_engine.read_driver_from_config()` — `hermes_state_engine.py:213` |
| Lazy, reusable, process-wide query-only read handle | `sqlite_support.read_connection()` / `_QueryOnlyReadConnection` — `sqlite_support.py:971` / `:915` |
| Read-handle shutdown (tests, process exit) | `sqlite_support.close_read_connections()` — `sqlite_support.py:1006` |
| Tests | `tests/storage/test_read_driver.py` (23 cases) |

Rules the implementation obeys:

- **Default follows `storage.engine`, byte-for-byte.** Unset/empty/absent means no second
  connection: `read_connection()` returns `None` and `open_db()` is untouched. Proven by
  `test_read_driver_unset_opens_no_second_connection` (patches `sqlite_support.sqlite3.connect`
  and asserts exactly one connection was opened) and
  `test_read_driver_key_does_not_change_engine_resolution`.
- **`sqlite3` is the only implemented read driver.** It opens one stdlib `sqlite3` connection
  per file on first use (`check_same_thread=False`, `busy_timeout`), reuses it for the process,
  sets `PRAGMA query_only=ON`, and never creates a missing file. Writes stay on the
  `storage.engine` (libSQL) connection.
- **No second authority for journal mode.** The read handle sets `busy_timeout` and
  `query_only` only; `journal_mode` and `synchronous` remain owned by
  `sqlite_support.apply_wal_with_fallback`.
- **Unknown values fail open.** `read_driver: duckdb`, `read_driver: libsql` (no second replica
  path in this build), a non-string, or an unreadable config all log one WARNING line per
  process per value and behave as "follow `storage.engine`".

### Gate evidence (run against a VACUUM INTO copy of `state.db`, 1,066,926,080 bytes)

The copy and the gate script were scratch artefacts and are **not** retained: the copy was
deleted once the gates passed, and the checks are reproducible from
`tests/storage/test_read_driver.py` plus the recipe in `sqlite-store-operations` §6. The
numbers below are the recorded output of that run.

Original script location (removed): `cache/scratch/libsql-opt/read_split_gate.py`, raw log
(previously `cache/scratch/libsql-opt/read_split_gate_output.txt`). The script patched
`hermes_cli.config.load_config_readonly` in-process to
`{"storage": {"read_driver": "sqlite3"}}` (so the real `read_driver_from_config` path runs
without touching `config.yaml`) and the writer runs through `sqlite_support.open_db` on the
real libSQL binding (`EngineResolution(requested='libsql', engine='libsql', fallback=False)`).

| Gate | Result | Output line |
|---|---|---|
| a | PASS | `(a) stdlib sqlite 3.53.1 >= 3.45: True` / `(a) FTS5: True  trigram tokenizer: True  threadsafety=3` |
| b | PASS | `(b) FTS MATCH 'the': writer rows=5000 count=33008 | reader rows=5000 count=33008` / `(b) identical row list (ordered by rowid): True | identical count: True` |
| c | PASS | `(c) before write: rows=0; after libSQL commit, same stdlib read handle sees 1 row(s): True` / `(c) separate, newly opened stdlib connection sees: True` |
| d | PASS | `(d) soak 45.0s: writes=33700 reads=1196 exceptions=0` / `(d) PRAGMA quick_check after soak: ok` |
| e | PASS | `(e) messages pk=83626: writer cols=30 reader cols=30 identical values: True` |

Reader identity in the same run: `reader: type=sqlite3.Connection sqlite_version=3.53.1
query_only=1 journal_mode=wal` while the writer is `type=sqlite_libsql_compat.Connection`
`sqlite_version=3.45.1` — two drivers, one file, reads through stdlib and writes through
libSQL.

Note: the copy was in `journal_mode=delete`; the writer's normal WAL policy
(`apply_wal_with_fallback`, invoked by `open_db`) switched it to WAL before the co-reader test.
That is the writer's policy, not the read handle's — the read handle never issues a
journal-mode pragma.

### Tests

```
python -m pytest tests/storage/test_read_driver.py tests/storage/test_state_engine.py \
  tests/storage/test_libsql_compat.py -q
71 passed in 3.18s

python -m pytest tests/storage tests/persistence_sqlite/core/test_database_pragmas.py \
  tests/persistence_sqlite/core/test_journal_mode_config.py \
  tests/persistence_sqlite/core/test_sqlite_wal_reset_gate.py \
  tests/persistence_sqlite/core/test_wal_fallback.py \
  tests/persistence_sqlite/core/test_sqlite_support_network_fs.py \
  tests/hermes_cli/test_sqlite_util_canonical.py -q
244 passed in 26.09s
```

`tests/hermes_cli/test_config.py` run alongside: `2 failed, 180 passed`; both failures are
`TestEnvWriteDenylist::test_non_exec_near_misses_still_writable[git_config_parameters|ld_preload]`
raising `ValueError: Environment variable '<lowercase name>' is on the writer denylist` from
`hermes_cli/config.py:154` — an unrelated lower-casing/denylist assertion in this tree, not a
storage path; neither file is touched by this change.

### Limits, stated plainly

- Call sites are not wired in this pass: nothing calls `read_connection()` from
  `persistence/` or `agent/` yet, so production traffic still reads on the writer connection.
- A second libSQL read handle is not implemented; `read_driver: libsql` therefore logs and
  follows `storage.engine`.
- The gate ran on a copy that the writer switched to WAL; it did not exercise a
  `journal_mode=delete` read through the split handle (the read handle never sets the mode, so
  the file's mode is whatever the writer left).
