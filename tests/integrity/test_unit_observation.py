"""A systemd unit is an observable target.

Regression: `record_result` only stored observations whose target carried a `path`
or a `host`, so a `service` action (risk high whenever the command names the
gateway) could never satisfy the "fresh observation" gate — `hermes gateway
restart` was permanently denied from inside the agent.
"""

from __future__ import annotations

import pytest

from agent.integrity import evaluate_command, observations, record_result
from agent.integrity.authorization import reset_scope, set_turn_scope
from agent.integrity.classifier import classify_command

UNIT = "hermes-gateway.service"
READ = f"systemctl show {UNIT} -p LoadState -p ActiveState -p MainPID"
RESTART = f"sudo systemctl restart {UNIT}"
USER_TURN = f"Restart the {UNIT} so the new build is loaded"


@pytest.mark.parametrize("cmd", [
    READ,
    f"systemctl status --no-pager {UNIT}",
    f"systemctl is-active {UNIT}",
    f"systemctl cat {UNIT}",
])
def test_reads_name_the_unit(cmd):
    cls = classify_command(cmd)
    assert cls.effect == "read"
    assert cls.target.get("unit") == UNIT, cls.target


@pytest.mark.parametrize("cmd", [
    RESTART,
    f"systemctl restart --no-block {UNIT}",
    f"systemctl stop {UNIT}",
])
def test_service_commands_name_the_unit(cmd):
    cls = classify_command(cmd)
    assert cls.effect == "service"
    assert cls.target.get("unit") == UNIT, cls.target


def test_flags_are_not_mistaken_for_a_unit():
    # the old local regex captured "--no-block" as the unit name
    cls = classify_command(f"systemctl restart --no-block {UNIT}")
    assert cls.target.get("unit") == UNIT


def test_read_observation_is_recorded_for_a_unit():
    observations.STORE.clear()
    record_result("terminal", {"command": READ}, "LoadState=loaded\nActiveState=active\nMainPID=12599")
    assert observations.STORE.latest({"unit": UNIT}) is not None


def test_read_observation_authorises_the_restart():
    observations.STORE.clear()
    reset_scope()
    before = evaluate_command(RESTART)
    assert before is not None, "unobserved, out-of-scope restart must stay blocked"
    assert "[integrity: DENIED]" in before["message"], before

    # the user's own turn authorises the effect; the read authorises the preconditions
    set_turn_scope(USER_TURN)
    record_result("terminal", {"command": READ}, "LoadState=loaded\nActiveState=active\nMainPID=12599")
    after = evaluate_command(RESTART)
    assert after is None, f"restart still blocked after a read: {after}"
    reset_scope()


def test_observation_survives_a_dict_wrapped_tool_result():
    """Live tool results arrive as a dict repr, where newlines are escaped as '\\n'.

    A line-anchored parse of LoadState= silently failed there, so the gate kept
    reporting unit.exists unknown even though the observation existed.
    """
    observations.STORE.clear()
    reset_scope()
    set_turn_scope(USER_TURN)
    wrapped = {"output": "MainPID=12599\nLoadState=loaded\nActiveState=active", "exit_code": 0}
    record_result("terminal", {"command": READ}, wrapped)
    facts = observations.STORE.facts({"unit": UNIT})
    assert facts.get("unit.exists") is True, facts
    after = evaluate_command(RESTART)
    assert after is None, f"restart blocked with a dict-wrapped result: {after}"
    reset_scope()
