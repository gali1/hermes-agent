"""A shipped procedure card that fails to load must fail the self-test, not just log.

The card carries the scope and preconditions that authorize a consequential action: losing one
silently widens what the guard allows. Before this test existed the registry recorded the failure
and ``self_test()`` still answered ``ok: true`` with ``cards: 0``.
"""

from __future__ import annotations

import pytest

from agent.integrity import clear_lockdown, in_lockdown, self_test
from agent.integrity import procedures


@pytest.fixture(autouse=True)
def _clean():
    clear_lockdown()
    yield
    clear_lockdown()
    procedures.REGISTRY.load()  # restore the real registry for later tests


def test_self_test_loads_the_shipped_cards():
    result = self_test()
    assert result["ok"] is True
    assert result["cards"] >= 5
    assert result["card_failures"] == []


def test_a_rejected_shipped_card_fails_the_self_test():
    # Simulate what a corrupt card (or a missing parser) leaves behind: no cards, one failure
    # recorded against a path inside CARD_DIR.
    broken = procedures.ProcedureRegistry()
    broken.failed.append({"path": str(procedures.CARD_DIR / "vmware.vmx.strip_featmask.yaml"),
                          "error": "missing required field 'id'"})
    procedures.REGISTRY = broken

    result = self_test()

    assert result["cards"] == 0
    assert result["ok"] is False
    assert result["card_failures"], "the failure must be reported, not just counted"
    assert in_lockdown() is True


def test_a_corrupt_shipped_card_on_disk_fails_the_self_test(tmp_path, monkeypatch):
    # The real failure mode: a shipped YAML that no longer parses. Exercises the loader, the
    # registry cache and the self-test together, not a hand-built failure list.
    import shutil

    dst = tmp_path / "procedures"
    shutil.copytree(procedures.CARD_DIR, dst)
    (dst / "vmware.vmx.strip_featmask.yaml").write_text("id: broken\n", encoding="utf-8")
    monkeypatch.setattr(procedures, "CARD_DIR", dst)

    procedures.REGISTRY = procedures.ProcedureRegistry().load([dst])
    result = self_test()

    assert result["ok"] is False
    assert result["card_failures"]
    assert in_lockdown() is True


def test_a_local_card_failure_does_not_lock_down_the_guard(tmp_path):
    # A broken card the user wrote themselves is their problem, not a shipped-guard hole:
    # lockdown is reserved for cards that ship with the install.
    local = procedures.ProcedureRegistry()
    local.failed.append({"path": str(tmp_path / "my-card.yaml"), "error": "bad predicate"})
    local._cards = {card.id: card for card in procedures.registry().all()}
    procedures.REGISTRY = local

    result = self_test()

    assert result["ok"] is True
    assert in_lockdown() is False
