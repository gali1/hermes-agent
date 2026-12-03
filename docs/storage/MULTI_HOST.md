# Multi-host storage: `sqld`, embedded replicas, bottomless

> **Opt-in only. Nothing here is on by default.** The default engine is
> `sqlite3`, which needs no server, no network and no extra package. Everything
> in this document requires the libsql wheel — which **does not build on Windows
> or CPython 3.14**, so it cannot be run from this host. Validate it on a Linux
> box with a supported Python before pointing a real profile at it.
>
> **Never open the local replica file while a sync is running.** See
> [The one hard rule](#the-one-hard-rule).

## Topology

```
   ┌──────────────┐        ┌─────────────────────────┐
   │  sqld        │◀──────▶│  S3 bucket (bottomless)  │   durable log, point-in-time recovery
   │  primary     │        └─────────────────────────┘
   └──────┬───────┘
          │  HTTP / Hrana, TLS when exposed
   ┌──────┴────────┐        ┌──────────────┐
   │ host A replica│        │ host B replica│   each a local file, one owner process
   └───────────────┘        └──────────────┘
```

Writes go to the primary. Each Hermes host keeps a local replica file that it
reads from and refreshes with `SyncScheduler`. Bottomless makes the primary's log
durable in object storage, so the primary's local disk becomes a cache rather
than the authority.

## 1. Run the primary

```bash
docker run -d --name hermes-sqld \
  -p 127.0.0.1:8080:8080 \
  -p 127.0.0.1:5001:5001 \
  -v hermes-sqld-data:/var/lib/sqld \
  -e SQLD_LOG_LEVEL=info \
  ghcr.io/tursodatabase/libsql-server:latest
```

`8080` is the SQL/HTTP endpoint, `5001` is Prometheus metrics.
Binding to `127.0.0.1` is deliberate: only expose the port beyond loopback
behind TLS.

Health check — must print `ok` before any replica is opened:

```bash
curl -sS http://127.0.0.1:8080/health
```

Pin the image tag in anything long-lived (`:latest` moves under you). Confirm the
flags your tag supports before adding any:

```bash
docker run --rm ghcr.io/tursodatabase/libsql-server:latest sqld --help
```

### Authentication

For a loopback-only development primary, leave auth off. For anything reachable
over a network, give `sqld` an Ed25519 key and require JWTs:

```bash
openssl genpkey -algorithm ed25519 -out ./sqld-jwt-key.pem

docker run -d --name hermes-sqld \
  -p 8080:8080 \
  -v "$PWD/sqld-jwt-key.pem:/etc/sqld/jwt-key.pem:ro" \
  -v hermes-sqld-data:/var/lib/sqld \
  -e SQLD_AUTH_JWT_KEY_FILE=/etc/sqld/jwt-key.pem \
  ghcr.io/tursodatabase/libsql-server:latest
```

Mint a token signed with that key and pass it as `auth_token` to
`open_replica()`. Without a token the replica's `sync()` fails with a 401, which
`status()["error"]` reports verbatim.

### Bottomless (durable primary)

```bash
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...

docker run -d --name hermes-sqld \
  -p 127.0.0.1:8080:8080 \
  -v hermes-sqld-data:/var/lib/sqld \
  -e SQLD_BOTTOMLESS=true \
  -e SQLD_BUCKET=hermes-sqld-backups \
  -e SQLD_AWS_REGION=us-east-1 \
  -e SQLD_AWS_ACCESS_KEY_ID="$AWS_ACCESS_KEY_ID" \
  -e SQLD_AWS_SECRET_ACCESS_KEY="$AWS_SECRET_ACCESS_KEY" \
  ghcr.io/tursodatabase/libsql-server:latest
```

Notes that matter:

- The `SQLD_*` variables mirror the CLI flags (`--bottomless`, `--bucket`,
  `--aws-access-key-id`, `--aws-secret-access-key`, `--aws-region`,
  `--aws-endpoint`). Env names have changed between releases — verify with the
  `sqld --help` command above for your pinned tag rather than trusting this list
  blind.
- S3-compatible stores (MinIO, R2, B2) need `SQLD_AWS_ENDPOINT`/`--aws-endpoint`
  plus path-style access; AWS proper does not.
- Bottomless keeps the *log* in object storage, not a restorable `.db` file.
  Restore is "start a new `sqld` against the same bucket", which replays the log.
- Losing the bucket loses the primary. The replicas are not a backup: they hold
  only what has been synced.

## 2. Open an embedded replica (per host)

```python
from hermes_sync import SyncScheduler, open_replica

conn = open_replica(
    "/srv/hermes/replica/state.db",          # local replica file, created if absent
    "http://127.0.0.1:8080",                 # primary; https:// or libsql:// behind TLS
    auth_token=None,                         # token when the primary requires one
)
sched = SyncScheduler(conn, interval_s=30.0)  # first sync immediately, then every 30 s
```

- `sync_url` takes `http://` for a loopback `sqld` without TLS. If your libsql
  client refuses `http://`, terminate TLS in front of `sqld` and use
  `https://…` — do not "fix" it by disabling verification.
- `open_replica()` here is the standalone helper: it **raises** when the binding
  is missing. The runtime path is
  `hermes_state_engine.connect(engine="libsql", sync_url=…, auth_token=…)`, which
  instead **degrades to sqlite3** and records the fallback reason — check
  `last_resolution()` after opening. Neither one starts a scheduler.
- One `SyncScheduler` per replica file, per process, held for the process
  lifetime. `close()` on shutdown (`atexit` or the process teardown path).
- The replica path must not be `state.db` itself. Use a separate directory
  (`$HERMES_HOME/replica/`) so a stale replica can be deleted without touching
  the canonical file.

Check it:

```python
sched.status()   # {'synced_at': 1764..., 'age_s': 3.4, 'error': None}
sched.sync_now() # True
conn.execute("select count(*) from sqlite_master").fetchone()
```

`age_s` growing past ~2× `interval_s` while `error` stays `None` means the
scheduler thread is blocked (a sync in flight, or a lock held elsewhere) — not
that it is healthy.

## The one hard rule

**Never open the local replica file while a sync is running.** No `sqlite3` CLI,
no second `libsql.connect()`, no backup/rsync/copy tool, no editor extension.

Why it breaks:

- `sync()` writes pages and advances the WAL/changeset. A reader that attaches
  mid-sync can observe a torn page set, and on Windows it holds a file handle
  that makes the sync's rename/checkpoint fail with `PermissionError` or
  `database is locked`.
- libsql assumes **one owner** per replica file. A second connection is a second
  writer racing a checkpoint; the failure mode is corruption, not an error.
- A copy taken during a sync is not a valid database. It looks fine and fails
  later, which is the worst kind of backup.

Safe procedure for anything that needs the file (inspection, backup, migration):

1. `sched.close()` — stop the timer and wait for any sync in flight.
2. `sched.sync_now()` is **not** needed here; `close()` after a successful sync
   is enough. If you want the newest data, call `sync_now()` *before* `close()`.
3. Now open/copy the file, do the work, close it.
4. Reopen the replica and construct a fresh `SyncScheduler`.

If another thread in the same process must touch the replica, take the shared
lock first — `hermes_sync.sync_lock(conn)` — and still do not open a second
connection while a sync is in flight. The lock serialises `sync()` calls; it does
not make concurrent opens safe.

## 3. Multi-host rules

- **One writer.** All writes go to the primary. Replicas are read-mostly; a
  write issued against a replica either fails or is replayed to the primary
  depending on the client, and both outcomes are worse than routing writes
  correctly.
- **One scheduler per file per host.** Two schedulers on the same path share a
  lock and take turns, so they mostly work — but two *processes* on one file do
  not, because the lock is in-process. Use one owner process per replica.
- **A replica is disposable.** Delete it and let it re-sync rather than repair
  it. Never copy a replica between hosts; copy `state.db` from a stopped owner
  instead.
- **Clock and interval.** `age_s` is wall-clock. A host that suspends will report
  a large `age_s` on wake and then catch up; the sync is idempotent, so that is
  fine.
- **Rollback** is the single-host procedure in
  [`README.md`](README.md#rollback-libsql--stock-sqlite): set
  `storage.engine: sqlite3`, delete the derived sidecars, delete the replica
  directory, verify `state.db` with `pragma integrity_check`.

## Failure modes

| Symptom | Meaning | Action |
|---|---|---|
| `RuntimeError: libsql_unavailable` from `open_replica()` | the libsql binding is not importable | expected on Windows / CPython 3.14; run this topology on Linux only |
| `status()["error"] == "engine_missing"` | the connection has no `.sync()` — you wrapped a `sqlite3` connection | select `storage.engine: libsql` and use the replica connection |
| `error` contains `401` / `Unauthorized` | token missing, expired, or signed with another key | mint a token with the primary's key; restart the scheduler |
| `age_s` climbs, `error` stays `None` | a sync is in flight or blocked on a lock | check for a second opener holding the file |
| `database is locked` / `PermissionError` on Windows | something else has the replica open | enforce the one-owner rule; close the other handle |
| Primary restarts, replicas keep serving stale reads | replicas only refresh on `sync()` | they catch up on the next interval; `sync_now()` to force |

## What this document does not cover

Seeding a primary from an existing `state.db` is **not** automated in this cut.
The supported direction today is empty-replica-from-populated-primary:
populate the primary first (its own import path), then open replicas against it.
Copying `state.db` into `/var/lib/sqld` does not work — `sqld` keeps its own
namespace layout, and the file you dropped in is not the database it serves.
