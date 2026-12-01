"""Ledger lookup by published decision id, and raise-only tier overrides."""

from __future__ import annotations

import pytest

from agent.integrity import _apply_tier_override, evaluate_call, evaluate_command
from agent.integrity.authorization import reset_scope, set_turn_scope
from agent.integrity.classifier import Classification
from agent.integrity.ledger import Ledger
from agent.integrity.observations import STORE as OBS

INC = "ssh root@esxi \"sed -i '/featMask.vm.cpuid/d' /vmfs/volumes/ds1/plex/plex.vmx\""


@pytest.fixture(autouse=True)
def _clean():
    reset_scope()
    OBS.clear()
    yield
    reset_scope()
    OBS.clear()


def test_decision_id_is_persisted_and_resolvable(tmp_path):
    """The hex id printed in a deny message must be what `explain` accepts."""
    ledger = Ledger(tmp_path / "ledger.db")
    assert ledger.available
    ledger.record_decision({
        "allowed": False, "effect": "write_remote", "risk": "high",
        "reason": "precondition_failed", "decision_id": "abc123def456",
        "target": {"host": "esxi"}, "spec": {}, "origin": {}, "recalled": [],
    }, synchronous=True)
    row = ledger.get_decision("abc123def456")
    assert row is not None
    assert row["decision_id"] == "abc123def456"
    assert row["reason"] == "precondition_failed"


def test_numeric_row_id_still_resolves(tmp_path):
    ledger = Ledger(tmp_path / "ledger.db")
    ledger.record_decision({"allowed": True, "decision_id": "zzz", "reason": "read-only"},
                           synchronous=True)
    assert ledger.get_decision("1") is not None


def test_unknown_decision_id_returns_none(tmp_path):
    ledger = Ledger(tmp_path / "ledger.db")
    assert ledger.get_decision("doesnotexist") is None


def test_tier_override_may_only_raise():
    cls = Classification("service", "moderate")
    _apply_tier_override(cls, {"tiers": {"service": "critical"}})
    assert cls.risk == "critical"

    lowered = Classification("service", "high")
    _apply_tier_override(lowered, {"tiers": {"service": "low"}})
    assert lowered.risk == "high", "a config value must never lower a tier"


def test_tier_override_accepts_bare_effect_names():
    cls = Classification("power", "high")
    _apply_tier_override(cls, {"tiers": {"power": "critical"}})
    assert cls.risk == "critical"


def test_raised_tier_changes_the_decision(monkeypatch):
    """A raise turns a deferrable moderate change into a deny."""
    import agent.integrity as integrity

    base = integrity._load_config()
    monkeypatch.setattr(integrity, "_load_config",
                        lambda: {**base, "tiers": {"service": "critical"}})
    set_turn_scope("read the cluster inventory")
    OBS.record({"unit": "nginx", "kind": "unit"}, "ActiveState=active\nLoadState=loaded")
    verdict = evaluate_command("systemctl restart nginx")
    assert verdict is not None and verdict["approved"] is False


def test_v1_ledger_upgrades_in_place(tmp_path):
    """A v1 file (no decision_id, index absent) must upgrade, not fail closed.

    Regression: the decision_id index was created by the schema script before the
    ALTER ran, so opening an existing v1 file raised and the guard locked down.
    """
    import sqlite3

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE decisions (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,"
        " created REAL NOT NULL, allowed INTEGER NOT NULL, effect TEXT, risk TEXT, reason TEXT,"
        " reason_json TEXT, target_json TEXT, spec_json TEXT, origin_json TEXT,"
        " recalled_json TEXT, lockdown INTEGER DEFAULT 0);"
        "INSERT INTO decisions (ts, created, allowed, reason) VALUES ('t', 0, 0, 'old');"
    )
    conn.execute("PRAGMA user_version=1")
    conn.commit()
    conn.close()

    ledger = Ledger(path)
    assert ledger.available, "an existing v1 ledger must remain usable"
    ledger.record_decision({"allowed": False, "decision_id": "abc999", "reason": "x"},
                           synchronous=True)
    assert ledger.get_decision("abc999") is not None
    check = sqlite3.connect(path)
    assert check.execute("PRAGMA user_version").fetchone()[0] == 2
