"""Transactions: read-back, verified rollback, poisoned triples, TOCTOU."""

from __future__ import annotations

import pytest

from agent.integrity import healing, transactions
from agent.integrity.procedures import ProcedureCard


def _card(**overrides):
    base = dict(
        id="test.vmx.set_key", title="test", applies_to={"target_kind": "vmx"},
        preconditions=[], apply="apply", postconditions=["vm.vpmc.enable == FALSE"],
    )
    base.update(overrides)
    return ProcedureCard(**base)


class FakeHost:
    """A tiny in-memory host: one file whose content the runner reads and writes."""

    def __init__(self, content: str, *, break_apply: bool = False) -> None:
        self.content = content
        self.calls = []
        self.break_apply = break_apply

    def run(self, command: str):
        self.calls.append(command)
        if command.startswith("read"):
            return 0, self.content
        if command.startswith("apply"):
            if self.break_apply:
                self.content = 'vpmc.enable = "TRUE"\nunrelated = "changed"\n'
            else:
                self.content = 'vpmc.enable = "FALSE"\n'
            return 0, "ok"
        if command.startswith("rollback"):
            self.content = 'vpmc.enable = "TRUE"\n'
            return 0, "restored"
        return 1, "unknown"


@pytest.fixture(autouse=True)
def _reset():
    transactions.clear_poison()
    healing.reset()
    yield
    transactions.clear_poison()
    healing.reset()


def test_successful_change_is_verified_by_read_back():
    host = FakeHost('vpmc.enable = "TRUE"\n')
    tx = transactions.Transaction(_card(), {"path": "/vmfs/x.vmx", "kind": "vmx"},
                                  {"op": "set_key", "key": "vpmc.enable"}, runner=host.run)
    result = tx.run(read_command="read", apply_command="apply", verify_command="read")
    assert result.ok and result.status == "verified"
    assert result.postchecks[0]["value"] is True


def test_postcondition_failure_rolls_back_and_verifies():
    host = FakeHost('vpmc.enable = "TRUE"\n', break_apply=True)
    tx = transactions.Transaction(_card(), {"path": "/vmfs/x.vmx", "kind": "vmx"},
                                  {"op": "set_key"}, runner=host.run)
    result = tx.run(read_command="read", apply_command="apply", verify_command="read",
                    rollback_command="rollback")
    assert not result.ok
    assert result.rolled_back and result.rollback_verified
    assert result.status == "rolled_back"


def test_poisoned_triple_is_refused_on_repeat():
    host = FakeHost('vpmc.enable = "TRUE"\n')
    target = {"path": "/vmfs/x.vmx", "kind": "vmx"}
    change = {"op": "set_key", "key": "vpmc.enable"}

    card = _card(postconditions=["vm.vpmc.enable == FALSE"])
    first = transactions.Transaction(card, target, change, runner=host.run)
    first.run(read_command="read", apply_command="apply", verify_command="read")
    transactions.mark_poisoned(card.id, target, change)

    second = transactions.Transaction(card, target, change, runner=host.run)
    result = second.run(read_command="read", apply_command="apply", verify_command="read")
    assert not result.ok and result.status == "poisoned"


def test_toctou_aborts_when_target_changed_under_us():
    class RacingHost(FakeHost):
        def run(self, command: str):
            if command.startswith("read") and self.calls:
                self.content = 'vpmc.enable = "TRUE"\nchanged = "externally"\n'
            return super().run(command)

    host = RacingHost('vpmc.enable = "TRUE"\n')
    tx = transactions.Transaction(_card(), {"path": "/vmfs/x.vmx", "kind": "vmx"},
                                  {"op": "set_key"}, runner=host.run)
    result = tx.run(read_command="read", apply_command="apply", verify_command="read")
    assert not result.ok
    assert result.status == "toctou_abort"


def test_recovery_budget_is_bounded():
    target = {"path": "/vmfs/x.vmx"}
    assert healing.recovery_attempts(target) == 0
    backoff = healing.begin_recovery(target)
    assert backoff >= 1.0
    healing.begin_recovery(target)
    assert healing.recovery_attempts(target) == 2


def test_breaker_opens_after_repeated_failures():
    target = {"path": "/vmfs/y.vmx"}
    for _ in range(healing.BREAKER_THRESHOLD):
        healing.record_incident("postcondition_failed", target, "boom")
    assert healing.is_frozen(target)
