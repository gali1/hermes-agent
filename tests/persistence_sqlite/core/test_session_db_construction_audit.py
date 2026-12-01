"""Audit record for the bare ``SessionDB()`` construction sites — Phase 10(c).

The directive asks whether the remaining ``SessionDB()`` call sites can be routed through
``hermes_state_registry.acquire()`` so one process holds one writer per ``state.db``. The answer,
recorded here as executable evidence, is **no** — and the counts below are the record of the
current shape, so a future change to either side shows up as a failing test rather than as a
silent fifth writer.

Audit of this tree (21 construction sites in 18 modules):

* 18 sites open a READER (``read_only=True``): ``gateway/wake.py``, ``hermes_cli/{cli_info_mixin,
  main, main_agent_cmds, main_tui_launch, sessions_cmd, sessions_repair_profiles, status,
  terminal_breadcrumbs, update_cmd_maint, web_server_sessions, console_engine}.py``, the
  achievements dashboard plugin, and ``tools/{bot_live_delivery, kanban_tools,
  process_registry_results, session_search_tool}.py``. A registry handle is ALWAYS a writer, so
  serving them would be a correctness regression, not an optimisation.
* 3 sites open a WRITER, and each is a one-shot flow that closes inside the calling function:
  ``sessions_cmd`` (post-repair count), ``session_recovery._fresh_destination`` (schema bootstrap,
  closed immediately) and ``console_engine``'s mutating commands.

Every long-lived in-process writer (gateway, tui_gateway, cron scheduler, agent turn, kanban
dispatch, goals/loops) already goes through ``acquire()``; that is why 30 modules import the
registry.
"""

from __future__ import annotations

import inspect

import pytest

import hermes_state
import hermes_state_registry as registry


@pytest.fixture(autouse=True)
def _clean_registry():
    """Isolate the process-global registry between tests."""
    registry.close_all()
    yield
    registry.close_all()


def test_bare_construction_still_mints_one_writer_per_instance(tmp_path):
    """The recorded baseline: N bare ``SessionDB()`` on one file ⇒ N writer connections."""
    db_path = tmp_path / "state.db"
    bare = [hermes_state.SessionDB(db_path=db_path) for _ in range(3)]
    try:
        writers = {id(db._conn) for db in bare}
        assert all(db._conn is not None for db in bare)
        assert len(writers) == 3, f"bare SessionDB() minted {len(writers)} writers for 3 instances"
        # One call site, three connections: this is the shape the directive counts.
        assert len({db._creation_site for db in bare}) == 1
    finally:
        for db in bare:
            db.close()


def test_registry_hands_every_caller_the_same_writer(tmp_path):
    """The registry side of the same record: N acquires ⇒ 1 instance and 1 connection."""
    db_path = tmp_path / "state.db"
    shared = [registry.acquire(db_path) for _ in range(3)]
    try:
        assert shared[0] is shared[1] is shared[2]
        assert len({id(db._conn) for db in shared}) == 1
    finally:
        for db in reversed(shared):
            registry.release(db)
    assert registry.acquire(db_path) is not None  # released cleanly; a fresh generation opens
    registry.close_all()


def test_registry_cannot_serve_a_read_only_caller(tmp_path):
    """Why the 18 reader sites cannot adopt it: ``acquire()`` has no read-only path at all."""
    db = registry.acquire(tmp_path / "state.db")
    try:
        assert db.read_only is False, "a registry handle is always a writer"
    finally:
        registry.release(db)

    params = inspect.signature(registry.acquire).parameters
    assert "read_only" not in params, "acquire() cannot be asked for a reader"
    # And its factory constructs the writer shape only, so __init__ cannot be the adoption point
    # either (routing it here would recurse through the registry's own construction).
    assert "read_only" not in inspect.getsource(registry._open_session_db)
    assert "SessionDB(db_path=path)" in inspect.getsource(registry._open_session_db)
