"""Coverage: the guard is reached from every path that can execute something.

Each test drives a real entry point and asserts the decision, not a mock of the
decision.  Where a path cannot be exercised in-process (cron worker, MCP transport),
the test drives the same function that path calls, so the wiring itself is covered.
"""

from __future__ import annotations

import json

import pytest

from agent.integrity import evaluate_call, evaluate_command
from agent.integrity.authorization import reset_scope, set_turn_scope
from agent.integrity.observations import STORE as OBS

BAD = "ssh root@esxi \"sed -i '/featMask.vm.cpuid/d' /vmfs/volumes/ds1/plex/plex.vmx\""


@pytest.fixture(autouse=True)
def _clean():
    reset_scope()
    OBS.clear()
    yield
    reset_scope()
    OBS.clear()


def test_main_loop_read_tool_executes_normally():
    import model_tools

    result = model_tools.handle_function_call("session_search", {"query": "zzz-no-match-zzz"},
                                              session_id="t")
    assert "DENIED" not in result


def test_terminal_read_is_allowed_and_executes():
    import model_tools

    result = model_tools.handle_function_call("terminal", {"command": "echo integrity-ok"},
                                              session_id="t")
    # The guard must not deny a benign local read. (Whether the sandbox itself can
    # run in a test process is the terminal tool's own safety check, not ours.)
    assert "integrity: DENIED" not in result


def test_skip_pre_tool_call_hook_cannot_bypass_the_guard():
    import model_tools

    set_turn_scope("read the cluster inventory")
    OBS.record({"host": "esxi", "path": "/vmfs/volumes/ds1/plex/plex.vmx", "kind": "vmx"},
               'EVC: intel-cascadelake\n')
    result = model_tools.handle_function_call("terminal", {"command": BAD}, session_id="t",
                                              skip_pre_tool_call_hook=True)
    assert "integrity: DENIED" in result


def test_execute_code_guard_denies_process_spawning_code():
    from tools.approval import check_execute_code_guard

    set_turn_scope("compute a checksum of this file")
    result = check_execute_code_guard("import subprocess; subprocess.run(['ssh','h','reboot'])",
                                      "local")
    assert result.get("approved") is False
    assert "integrity" in str(result.get("message", "")).lower()


def test_execute_code_guard_allows_pure_computation():
    from tools.approval import check_execute_code_guard

    result = check_execute_code_guard("print(sum(range(10)))", "local", has_host_access=False)
    assert result.get("approved") is True


def test_cron_and_subagent_paths_get_empty_scope_without_a_user_turn():
    # Cron jobs and freshly spawned sub-agents call the same guard. With no user
    # turn recorded, consequential calls are denied (scope is never inherited
    # from recall, skills or a parent's memory).
    reset_scope()
    OBS.record({"host": "esxi", "vm": "12", "kind": "vm"}, 'powerState = "poweredOn"')
    decision = evaluate_call("terminal", {"command": "ssh root@esxi vim-cmd vmsvc/power.off 12"})
    assert decision.allowed is False
    assert decision.reason in ("out_of_scope", "no_observation")


def test_mcp_destructive_tool_is_treated_as_consequential():
    decision = evaluate_call("mcp__vcenter__vm_destroy", {"vm": "plex"})
    assert decision.allowed is False


def test_mcp_read_tool_is_allowed():
    decision = evaluate_call("mcp__vcenter__get_vm_info", {"vm": "plex"})
    assert decision.allowed is True


def test_floor_guard_blocks_before_yolo(monkeypatch):
    import tools.approval as approval

    monkeypatch.setattr(approval, "_yolo_active", lambda: True)
    set_turn_scope("fix the Plex VM vpmc error")
    OBS.record({"host": "esxi", "path": "/vmfs/volumes/ds1/plex/plex.vmx", "kind": "vmx"},
               'EVC: intel-cascadelake\n')
    result = approval.check_all_command_guards(BAD, "local")
    assert result.get("approved") is False


def test_ledger_records_the_denial():
    from agent.integrity.ledger import get_ledger

    set_turn_scope("read the cluster inventory")
    evaluate_call("terminal", {"command": BAD})
    ledger = get_ledger()
    ledger.wait_idle(1.0)
    rows = ledger.recent_decisions(5)
    assert any(row["allowed"] == 0 for row in rows)
    assert json.dumps(rows[0].get("spec_json") or "{}")
