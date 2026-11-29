"""Persistence across sessions and restarts (16.7, 16.13)."""

from __future__ import annotations

from pathlib import Path

from agent.adaptive_skills import controller, store as store_mod

from .conftest import write_config, write_skill
from .test_controller import _cfg


def test_state_and_ledger_survive_a_restart(adaptive_home):
    write_skill("plex-ops", description="plex esxi datastore vm operations")
    cfg = _cfg(mode="auto", shadow_tasks=0)

    first_store = store_mod.AdaptiveStore(Path(adaptive_home) / "skills" / ".adaptive.db")
    first_store.set_override("plex-ops", "pin")
    session = controller.AdaptiveSession("restart-session", cfg=cfg, store=first_store)
    result = session.begin_turn("plex esxi datastore vm operations")
    assert result.injected_names == ["plex-ops"]
    level_before = session.controller.state("plex-ops").level
    first_store.close()

    # New process-like objects: new store instance, same file, same session id.
    second_store = store_mod.AdaptiveStore(Path(adaptive_home) / "skills" / ".adaptive.db")
    try:
        assert second_store.activation_count("plex-ops", injected_only=True) == 1
        assert second_store.overrides()["plex-ops"]["action"] == "pin"
        resumed = controller.AdaptiveSession("restart-session", cfg=cfg, store=second_store)
        assert resumed.controller.state("plex-ops").level == level_before
        # Already injected in this session before the restart -> never injected twice.
        again = resumed.begin_turn("plex esxi datastore vm operations")
        assert again.injection_text == "" and again.injected_names == []
        assert "dedupe" in again.plan.decision("plex-ops").reason
    finally:
        second_store.close()


def test_database_schema_and_privacy(adaptive_home):
    write_skill("plex-ops", description="plex esxi datastore vm operations")
    cfg = _cfg(mode="auto", shadow_tasks=0)
    secret = "sk-ant-SECRETTOKEN1234567890"
    store = store_mod.AdaptiveStore(Path(adaptive_home) / "skills" / ".adaptive.db")
    try:
        store.set_override("plex-ops", "pin")
        session = controller.AdaptiveSession("privacy-session", cfg=cfg, store=store)
        session.begin_turn(f"use {secret} to fix the plex esxi datastore vm operations")
        store.drain()
        raw = (Path(adaptive_home) / "skills" / ".adaptive.db").read_bytes()
        assert secret.encode() not in raw
        assert b"use " not in raw  # no conversation text of any kind
        rows = store.query("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row["name"] for row in rows}
        assert {"mode_state", "activations", "outcomes", "coactivation_edges",
                "promotions", "overrides", "metrics"} <= tables
    finally:
        store.close()


def test_migration_runs_once_per_file(tmp_path, monkeypatch):
    path = tmp_path / "adaptive.db"
    store = store_mod.AdaptiveStore(path)
    store.close()
    store_mod._MIGRATED.discard(str(path.resolve()))
    calls = {"n": 0}
    original = store_mod.AdaptiveStore._connect

    def _counting(self):
        calls["n"] += 1
        return original(self)

    monkeypatch.setattr(store_mod.AdaptiveStore, "_connect", _counting)
    one = store_mod.AdaptiveStore(path)
    first = calls["n"]
    one.close()
    two = store_mod.AdaptiveStore(path)
    two.close()
    # Second open of the same file in the same process does not re-migrate.
    assert calls["n"] - first <= 2
    assert str(path.resolve()) in store_mod._MIGRATED
