# Storage architecture — `state.db`, the optional libsql engine, and derived sidecars

**Read this first:** on this host the only engine that actually serves a
connection is stock SQLite. The libsql engine is written but cannot be installed
on Windows / CPython 3.14, so `storage.engine: libsql` here **degrades to
sqlite3** and records why. Every other `storage.*` key below is documented for
forward compatibility and is **inert**. See
[What is NOT implemented on this host](#what-is-not-implemented-on-this-host).

## Invariants

1. **`state.db` is canonical and stays a stock SQLite database.** Same file name,
   same schema, same WAL journal mode, same `PRAGMA` set (`sqlite_support.py`
   owns the durability policy). Nothing in this feature adds a required table,
   column, or file format — extra tables (`msg_audit`) are additive and optional.
   A stock Hermes opens a file written by this build and vice versa; that is the
   compatibility contract, and it is what makes rollback a config edit rather
   than a migration.
2. **libsql is optional and lives behind `storage.engine`.** The seam is
   `hermes_state_engine.connect()`: every state connection resolves one flag, and
   `sqlite3` (the default) opens `state.db` directly. `libsql` instead opens an
   *embedded replica* — a local file kept in sync with a remote primary — via
   `hermes_sync.open_replica()` + `SyncScheduler`. Code above the connection is
   unchanged: it still speaks SQL to a DB-API connection.
   When the binding cannot be imported, `connect()` does not fail: it opens
   sqlite3 and records the downgrade in `last_resolution()` with
   `reason == "libsql binding not importable"`. The standalone `open_replica()`
   helper is stricter — it raises `RuntimeError("libsql_unavailable")`.
3. **Sidecars are derived.** Anything outside `state.db` — branch copies,
   subagent snapshots, the group-commit log, a vector index, a tool cache — is a
   projection of `state.db` (or of statements already committed to it). It can be
   deleted and rebuilt, and `state.db` never depends on one to be correct. Two
   exceptions: the vault holds secrets that exist nowhere else
   (`storage.vault`, not built), and the audit table is evidence you cannot
   reconstruct — losing it loses history, not correctness.

```
                        ┌────────────────────────────────┐
   writes/reads ───────▶│ hermes_state_engine.connect()  │──▶ state.db (canonical, WAL)
                        │   storage.engine: sqlite3      │
                        └────────────────────────────────┘
                                     │ engine: libsql (degrades when not importable)
                                     ▼
                        ┌────────────────────────────────┐    sync (30 s, shared lock)
                        │ libsql embedded replica        │◀──────────────────────────▶ primary (sqld)
                        └────────────────────────────────┘
                                     │
  derived: branches/ · subagent-snapshots/ · group-commit JSONL · msg_audit · [vectors] · [tool_cache]
```

## Configuration keys

All keys live under one `storage:` block in `config.yaml`. The *Wired here*
column is the truth for this checkout: `no` means nothing reads the key, so
setting it changes nothing.

| Key | Default | Effect when implemented | Wired here |
|---|---|---|---|
| `storage.engine` | `sqlite3` | Which driver every state connection uses. `sqlite3` = open `state.db` directly. `libsql` = open an embedded replica (`sync_url` / `auth_token`). Unknown or unimportable values fall back to `sqlite3` and record the reason. | **yes** — `hermes_state_engine.engine_from_config()`; `database.driver` is a deprecated alias |
| `storage.read_driver` | `null` (follow `storage.engine`) | Driver for read-only queries on their own connection while writes stay on `storage.engine`. `null`/`""` = one connection, unchanged behaviour. `sqlite3` = a lazily opened, process-reused stdlib `sqlite3` connection with `PRAGMA query_only=ON` and `busy_timeout`; `journal_mode`/`synchronous` are not touched (the WAL policy still owns them). Unknown values log one line and follow `storage.engine`. | **yes** — `hermes_state_engine.read_driver_from_config()` + `sqlite_support.read_connection()` |
| `storage.group_commit` | `false` | Batch commits from concurrent sessions into one fsync window (`GroupCommitWriter`): lower commit latency, up to one window of extra durability risk on power loss. | no — the writer class exists and callers can opt in; no config key is read |
| `storage.slow_log` | `0` (disabled) | Write any statement slower than *N* ms to a log file. `0` disables it. | no |
| `storage.shadow_read_pct` | `0` | Percentage of reads served from the replica while the primary keeps all writes. `0` = every read is local. Meaningful only with `engine: libsql`. | no |
| `storage.broker_socket` | `""` (unset) | Path of the single-writer broker's socket (Unix socket / named pipe) so several processes serialise writes through one owner. Empty = in-process connections, no broker. | no |
| `storage.vectors` | `false` | Build the vector sidecar and enable semantic recall. Requires libsql (`F32_BLOB`, vector index). | no |
| `storage.context_diet` | `false` | Assemble context from an index under a token budget instead of scanning full history. | no |
| `storage.tool_cache` | `false` | Enable the derived tool-result cache (deterministic keys, TTL, dependency invalidation). | no |
| `storage.vault` | `false` | Enable the encrypted secrets store. Requires libsql `encryption_key`; without it there is no encryption at rest. | no |
| `storage.audit` | `false` | Append-only record of state-changing message operations. In this build that is the in-database `msg_audit` table, installed explicitly by `install_audit()`. | no — the table exists; the key is not read |
| `storage.branches` | `false` | Copy-on-write session branches. In this build branching is `VACUUM INTO` copies under `$HERMES_HOME/branches/`, driven by `hermes_state_branch.create_branch()` / `restore_branch()`. | no — the library exists; the key is not read |
| `storage.sync` | `false` | When `true` and `engine: libsql`, start one `SyncScheduler(conn, 30.0)` per replica for the process lifetime. | no — `SyncScheduler` is never started by the runtime |

Key naming is `storage.<leaf>`; the block is read when a connection is opened
(`connect()`), so a change takes effect on restart, not on reload.

## Sidecars

| Sidecar | Path | Derived from | If deleted |
|---|---|---|---|
| branches | `$HERMES_HOME/branches/<name>.db` + `index.json` | `VACUUM INTO` copy of `state.db` | branch history gone; live `state.db` untouched |
| subagent snapshots | `$HERMES_HOME/subagent-snapshots/` | same | per-run copies, deleted when the run ends anyway |
| audit | table `msg_audit` **inside** `state.db` | message replace/remove operations | `drop table msg_audit`; history lost (evidence, not state) |
| group-commit log | JSONL at a caller-chosen path | `GroupCommitWriter` | discarded telemetry; nothing else reads it |
| vector index | not built (`$HERMES_HOME/storage/vectors.db` when it lands) | messages + memories | would reindex; recall cold until then |
| tool cache | not built (`$HERMES_HOME/storage/tool_cache.db` when it lands) | committed tool results | would be discarded; the next call re-executes |
| vault | not built (`$HERMES_HOME/storage/vault.db` when it lands) | **nothing — it is the only copy** | secrets gone; back this one up |

## Rollback (libsql → stock SQLite)

Rollback is a config edit plus deleting derived files; `state.db` is never
rewritten by it.

1. Stop every process for the profile (`hermes status` must show none). A replica
   must not be syncing while you delete it.
2. In `config.yaml`:

   ```yaml
   storage:
     engine: sqlite3
   ```

3. Delete each derived sidecar:

   ```bash
   rm -rf "$HERMES_HOME/branches" \
          "$HERMES_HOME/subagent-snapshots"
   rm -f  "$HERMES_HOME/storage/vectors.db" \
          "$HERMES_HOME/storage/tool_cache.db"
   # the group-commit JSONL, wherever it was pointed:
   rm -f  "$HERMES_HOME/logs/group-commit.jsonl"
   # optional: drop the audit table (destroys audit history, not session data)
   sqlite3 "$HERMES_HOME/state.db" "drop table if exists msg_audit;"
   ```

   ```powershell
   Remove-Item "$env:HERMES_HOME\branches", `
               "$env:HERMES_HOME\subagent-snapshots" `
               -Recurse -Force -ErrorAction SilentlyContinue
   Remove-Item "$env:HERMES_HOME\storage\vectors.db", `
               "$env:HERMES_HOME\storage\tool_cache.db" `
               -Force -ErrorAction SilentlyContinue
   ```

4. Delete the **replica**, never `state.db`:

   ```bash
   rm -f "$HERMES_HOME/replica/state.db" \
         "$HERMES_HOME/replica/state.db-wal" \
         "$HERMES_HOME/replica/state.db-shm"
   ```

5. Verify:

   ```bash
   sqlite3 "$HERMES_HOME/state.db" "pragma integrity_check;"   # -> ok
   ```

6. Start Hermes. It opens `state.db` exactly as before; nothing else to undo.

Do **not** delete `storage/vault.db` as part of rollback — it is not derived and
does not exist unless vault was enabled. `msg_audit` is safe to leave in place:
an extra table never stops a stock build from opening the file.

## What is NOT implemented on this host

Everything below is specified but **absent or inert in this build**.
`storage.engine` is the one key that is read, and it has exactly one value that
serves a connection here: `sqlite3`.

- **libsql** — the Python wheel does not build on Windows / CPython 3.14, so the
  engine cannot be selected. `storage.engine: libsql` is accepted and then
  **degrades to sqlite3**, recording `reason: "libsql binding not importable"` in
  `hermes_state_engine.last_resolution()`. The standalone `open_replica()` raises
  `RuntimeError("libsql_unavailable")`. No embedded replica can be opened here.
- **vault** — needs libsql's `encryption_key` support. Without libsql there is no
  encrypted store: `vault: true` is a no-op, no secrets table is created, and
  nothing is encrypted at rest.
- **vectors / recall** — needs libsql `F32_BLOB` columns and a vector index.
  Stock SQLite has no such type: `vectors: true` is a no-op and no index is
  built, so semantic recall does not exist here.
- **sync** — needs a primary (`sqld`) to sync from. No primary is configured on
  this host, the runtime never starts a `SyncScheduler`, and `sync: true` is a
  no-op.

The remaining keys — `group_commit`, `slow_log`, `shadow_read_pct`,
`broker_socket`, `context_diet`, `tool_cache`, `audit`, `branches` — are also
unwired here: the underlying feature exists for some of them, but no config key
reaches it. `hermes_sync.py` itself is real and tested: with a `sqlite3`
connection it starts no thread and reports `error: engine_missing` instead of
failing.

## Integration notes

Two doors reach the libsql binding, with different failure behaviour. That is
deliberate, but it is the first thing to reconcile when the engine is wired end
to end:

| Entry point | When the wheel is missing |
|---|---|
| `hermes_state_engine.connect(engine="libsql", …)` | opens sqlite3, records a fallback resolution with the reason |
| `hermes_sync.open_replica(path, url, token)` | raises `RuntimeError("libsql_unavailable")` |

`connect()` returns a connection but does **not** construct a `SyncScheduler`: a
replica opened through it is never refreshed until something wraps it. That
wrapper is `storage.sync`, and nothing starts it today.

The branch/restore parsers in `hermes_cli/subcommands/storage_state.py` are not
attached to the root parser yet — nothing imports that module — so branching is
library-only (`hermes_state_branch`) for now. `hermes_state_stats` likewise has
no CLI command; call `read_group_commit_log()` / `format_stats()` directly.

## Related

- `docs/storage/MULTI_HOST.md` — running `sqld` with embedded replicas and
  bottomless storage. Opt-in only; cannot be run from this host.
- `docs/storage/DECISIONS.md` — per-item status ledger for the work order.
- `hermes_sync.py` — `open_replica`, `SyncScheduler`, `sync_lock`.
- `hermes_state_engine.py` — the single driver seam (`connect`, `probe`,
  `GroupCommitWriter`, `last_resolution`).
- `tests/storage/test_sync.py` — scheduler behaviour against fake connections.
