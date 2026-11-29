"""``hermes approvals test`` must report infrastructure mutations as ask-approval.

The dry-run verdict has to agree with the runtime guard, or the diagnostic tells an operator
"allow" for a command the agent will actually stop and ask about (and blocks unattended).
"""

import pytest

import tools.approval as approval
import tools.approval_context as approval_context
from hermes_cli.approvals_test import evaluate_command

VMX_CMD = """ssh root@esxi "sed -i '/featMask.vm.cpuid/d' /vmfs/volumes/ds1/plex/plex.vmx" """


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False, raising=False)
    monkeypatch.setattr(approval, "is_current_session_yolo_enabled", lambda: False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")


def test_vmx_edit_is_ask_approval():
    verdict = evaluate_command(VMX_CMD)
    assert verdict["verdict"] == "ask-approval"
    assert verdict["rule"] == "edit of a VMware .vmx file"


def test_infra_verdict_survives_yolo_and_mode_off(monkeypatch):
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", True, raising=False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")
    assert evaluate_command(VMX_CMD)["verdict"] == "ask-approval"


def test_read_only_forms_stay_allow():
    assert evaluate_command("ssh root@esxi 'vim-cmd vmsvc/get.config 12'")["verdict"] == "allow"
    assert evaluate_command("git status")["verdict"] == "allow"
