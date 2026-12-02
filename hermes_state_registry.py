"""Compatibility module for outside plugins that still import ``hermes_state_registry``; removed in v0.27.0.

Each bare ``SessionDB()`` mints its own writer connection, lock, close-time WAL checkpoint
and token writer thread, and one connection's close-time checkpoint can race another's
growth (lost/reordered-page-write corruption). This module owns that boundary: one shared
``SessionDB`` per resolved path per process, refcounted, with generation-aware retirement
when the file is replaced (snapshot restore, recovery swap).

Lifecycle rules:
- ``acquire(path)`` returns the current generation for *path* and bumps its refcount.
- ``close()`` on a shared instance RELEASES one refcount instead of tearing the
  connection down: the registry owns the physical lifecycle and only closes on the
  final release, so legacy call sites return their reference instead of leaking it.
- ``release(db)`` decrements the generation *db was acquired from* (object-keyed, so an
  inode replacement cannot strand a still-owned generation); the final release of a
  retired generation tears it down.
- On inode change the old generation is RETIRED (never lent again) but stays alive until
  its holders release. If the replacement open fails the registry keeps NO path entry.
- All teardown happens OUTSIDE the registry lock: a final release's WAL checkpoint must
  never stall acquisition for every state.db.
- A final close/checkpoint is serialized with the next open for the same path; no new
  generation is published while the previous generation is still tearing down.
- A path can have SEVERAL closes admitted at once (the current generation's final release
  plus a retired generation's drain). The path barrier COUNTS them and is lifted only by
  the last one to settle, so neither ``acquire`` nor ``close_all`` / ``close_all_under``
  can escape while any handle for that path is still inside checkpoint/WAL-unlink.
- Maintenance callers borrow handles with a temporary registry reference instead of
  iterating an unpinned snapshot.

Phase 10 (execution-integrity directive) audit — why the remaining bare ``SessionDB()`` sites are
NOT routed through this registry, recorded deliberately rather than left as an omission
(``tests/hermes_state/test_session_db_construction_audit.py`` executes the counts):

* The constructor cannot be the adoption point. ``acquire()`` *constructs* through
  ``SessionDB(db_path=path)`` (see ``_open_session_db``), so routing ``__init__`` through the
  registry would recurse. A ``__new__`` trick could return a live shared instance, but Python then
  runs ``__init__`` on it again — re-opening the connection and resetting the read pool/token
  writer under every holder — and would silently ignore the arguments the caller passed. Above all
  ``acquire()`` always opens a WRITER, so a caller that asked for ``read_only=True`` would receive
  one that writes: a contract break, not an optimisation.
* 18 of the 21 construction sites in this tree (18 modules) are exactly that: ``read_only=True``
  readers — ``gateway/wake.py``, ``hermes_cli/{status,main,main_agent_cmds,main_tui_launch,
  cli_info_mixin,sessions_cmd,sessions_repair_profiles,terminal_breadcrumbs,update_cmd_maint,
  web_server_sessions,console_engine}.py``, the achievements dashboard, and ``tools/*``. The
  read/write split in ``hermes_state`` exists so those never add a writer beside a live gateway.
* The 3 writer sites are one-shot CLI/recovery flows that close inside the function that opened
  them (``sessions_cmd``'s post-repair count, ``session_recovery._fresh_destination``'s schema
  bootstrap, ``console_engine``'s mutating commands). A single-threaded CLI holding one handle has
  one writer either way, so ``acquire()`` would only add refcount/generation bookkeeping to code
  that can never observe a second writer.
* Every long-lived in-process writer already acquires here (gateway, tui_gateway, cron scheduler,
  agent turn, kanban dispatch, goals/loops) — that is why 30 modules import this registry.
"""

import warnings as _warnings

import hermes_state as _hermes_state


def acquire(db_path=None):
    """A ``hermes_state.SessionDB`` on the store of ``db_path`` (a ``state.db``), or of the current profile."""
    first_warning = getattr(_hermes_state, "_first_warning", None)
    if first_warning is None:
        return _hermes_state.SessionDB(db_path)
    if first_warning():
        _warnings.warn(
            f"hermes_state_registry.acquire is deprecated and is removed in {_hermes_state._REMOVAL_RELEASE}; use "
            f"persistence_assembly.open_persistence(profile_scope()) instead ({_hermes_state._MIGRATION_GUIDE}).",
            DeprecationWarning, stacklevel=2)
    return _hermes_state._SessionDB(db_path)


def release(db) -> bool:
    """Close ``db``: ``True``, as for any ``SessionDB`` ``acquire`` lent, and ``False`` for None."""
    if db is None:
        return False
    db.close()
    return True


def release_or_close(db) -> None:
    """Close ``db``."""
    release(db)
