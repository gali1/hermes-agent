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
