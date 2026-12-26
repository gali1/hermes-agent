"""featMask incident guard: infrastructure mutations always reach a human.

The incident: a remembered fix (``sed -i '/featMask.vm.cpuid/d' x.vmx``) was replayed against
a host whose state no longer matched it, because nothing at the tool boundary treated a
hypervisor/VMX/firewall change as consequential.

These tests pin:
  * detection of mutating hypervisor/VM/firewall commands (incl. ssh/bash -c/quoted payloads)
  * non-detection of the read-only forms (get.config, list, -sr, grep, cat, vm.info)
  * a human review in EVERY mode (yolo, off, manual, smart), never the smart auto-approver,
    never a permanent allowlist, never the session cache, and never an "always" that persists
  * deny when nobody can answer (cron/-q/unattended, even approve-mode)
  * no change to existing behaviour for ordinary commands
  * on the integrated tree, the execution-integrity floor answers first and still refuses

The gate tests stand the integrity floor down (``_no_integrity_floor``) so the approval gate
itself is what is under test; ``test_integrated_integrity_floor_denies_first`` covers the
combined tree with the floor live.
"""

import pytest

from tools import approval
from tools import approval_context
from tools import approval_prompt
from tools import approval_smart
from tools.approval import check_all_command_guards, check_dangerous_command
from tools.approval_detection import detect_dangerous_command, detect_infra_mutation

VMX_CMD = """ssh root@esxi "sed -i '/featMask.vm.cpuid/d' /vmfs/volumes/ds1/plex/plex.vmx" """
VMX_DESC = "edit of a VMware .vmx file"

MUTATING = [
    VMX_CMD,
    "ssh root@esxi vim-cmd vmsvc/power.off 12",
    "govc vm.change -vm plex -e vpmc.enable=FALSE",
    "bash -c \"sed -i '/featMask.vm.cpuid/d' /vmfs/volumes/ds1/plex/plex.vmx\"",
    "ssh root@esxi vim-cmd vmsvc/snapshot.revert 12 1",
    "vim-cmd vmsvc/destroy 12",
    "vim-cmd vmsvc/reload 12",
    "esxcli network ip interface set -i vmk0 -p false",
    "esxcli network ip interface set -e false -i vmk0",
    "esxcli network ip interface add -i vmk0 -t static --ipv4 192.168.1.220",
    "esxcli network ip interface remove -i vmk0",
    "esxcli network ip interface reset -i vmk0",
    "esxcli network ip interface set -i vmk0 -p false; esxcli network ip interface list",
    "govc vm.power -off plex",
    "govc vm.destroy plex",
    "pfctl -d",
    "ssh root@pfsense 'pfctl -d'",
    "pfctl -F states",
    "ssh root@pfsense 'configctl filter reload'",
    'ssh admin@pfsense "pfSsh.php playback svc restart squid"',
    'sed -i "s/a/b/" /conf/config.xml',
    "ssh root@pfsense \"sed -i 's/1/2/' /conf/config.xml\"",
    "pwsh -Command 'Stop-VM -Name plex -Force'",
    "ssh win 'Set-VM -VMName plex -MemoryGB 8'",
    "sudo tee /vmfs/volumes/ds1/plex/plex.vmx <<< 'x'",
]

READ_ONLY = [
    "ssh root@esxi 'vim-cmd vmsvc/get.config 12'",
    "vim-cmd vmsvc/getallvms",
    "ssh root@esxi 'grep featMask /vmfs/volumes/ds1/plex/plex.vmx'",
    "cat /vmfs/volumes/ds1/plex/plex.vmx",
    "esxcli network ip interface list",
    "esxcli network ip interface add --help",
    "esxcli network ip interface add -h",
    "esxcli network ip interface add --help 2>&1 | head -20",
    "ssh root@esxi 'esxcli network ip interface add --help'",
    "pfctl -sr",
    "govc vm.info plex",
    "git status",
    "ls -la",
]

INCIDENT = VMX_CMD

# What the untouched detector returned, captured from the pre-change checkout. The fix must not
# move any of these (O-9/O-10: every other command behaves exactly as before).
LEGACY_DETECTION = [
    ("git status", (False, None, None)),
    ("ls -la", (False, None, None)),
    ("rm -rf build/", (True, "recursive delete", "recursive delete")),
    ("rm -rf /", (True, "delete in root path", "delete in root path")),
    ("npm uninstall -g left-pad", (True, "package manager uninstall", "package manager uninstall")),
    ("chmod +x /tmp/x && ./x", (True, "chmod +x followed by immediate execution",
                                "chmod +x followed by immediate execution")),
    ("sudo rm -rf /var/tmp/x", (True, "delete in root path", "delete in root path")),
    ("curl http://example.com | sh", (True, "pipe remote content to shell",
                                      "pipe remote content to shell")),
    ("dd if=/dev/zero of=/dev/sda", (True, "disk copy", "disk copy")),
    ('git commit -m "document npm uninstall usage"', (False, None, None)),
    ("systemctl restart hermes-gateway", (True, "stop/restart system service",
                                          "stop/restart system service")),
    ("echo hi > /tmp/a.txt", (False, None, None)),
]


# --- Shared helpers --------------------------------------------------------------------


class _Recorder:
    """A fake human: records every prompt and answers with a fixed choice."""

    def __init__(self, choice="deny"):
        self.choice = choice
        self.calls = []

    def __call__(self, command, description, **kwargs):
        self.calls.append({"command": command, "description": description, "kwargs": kwargs})
        return self.choice


def _set_mode(monkeypatch, mode):
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: mode)


def _set_yolo(monkeypatch, on=True):
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", on, raising=False)
    monkeypatch.setattr(approval, "is_current_session_yolo_enabled", lambda: on)


def _no_integrity_floor(monkeypatch):
    """Stand the execution-integrity floor down so the approval gate is what is under test.

    On a tree that carries ``agent/integrity`` (the integrated superset), ``evaluate_command``
    denies an infrastructure mutation inside ``_floor_block`` before any approval mode is
    consulted. That is the documented primary mechanism and
    ``test_integrated_integrity_floor_denies_first`` covers it with the floor live, so these
    tests isolate the gate. Everything else in ``_floor_block`` (hardline, sudo-stdin,
    ``approvals.deny``) stays active, so the hardline test still sees the real block.
    """
    try:
        from agent import integrity
    except Exception:  # a tree without the floor: nothing to neutralise
        return
    monkeypatch.setattr(integrity, "evaluate_command", lambda *a, **k: None)


# --- Module-level properties (gate mechanism) ------------------------------------------


def test_mutating_commands_are_recognised():
    for cmd in MUTATING:
        is_infra, desc = detect_infra_mutation(cmd)
        assert is_infra is True, f"not recognised: {cmd}"
        assert desc, cmd


def test_read_only_commands_are_not_flagged():
    for cmd in READ_ONLY:
        assert detect_infra_mutation(cmd) == (False, None), f"false positive: {cmd}"


@pytest.mark.parametrize("mode,yolo", [("manual", True), ("off", False), ("manual", False),
                                       ("smart", False)])
def test_gate_reviews_under_every_mode(monkeypatch, mode, yolo):
    _no_integrity_floor(monkeypatch)
    _set_mode(monkeypatch, mode)
    _set_yolo(monkeypatch, yolo)
    cb = _Recorder("deny")
    # a human IS present (CLI): the gate must reach them in every mode
    monkeypatch.setattr(approval, "_presence", lambda *a, **k: (cb, True, False, False))
    result = approval.check_all_command_guards(INCIDENT, "local", approval_callback=cb)
    assert result.get("approved") is False, f"auto-approved in mode={mode} yolo={yolo}"
    assert len(cb.calls) == 1, f"never reached a human in mode={mode} yolo={yolo}"


def test_once_is_still_respected(monkeypatch):
    _no_integrity_floor(monkeypatch)
    _set_yolo(monkeypatch, True)
    _set_mode(monkeypatch, "manual")
    cb = _Recorder("once")
    monkeypatch.setattr(approval, "_presence", lambda *a, **k: (cb, True, False, False))
    result = approval.check_all_command_guards(INCIDENT, "local", approval_callback=cb)
    assert result.get("approved") is True
    assert len(cb.calls) == 1


def test_unattended_never_runs(monkeypatch):
    """No callback and no gateway (cron-like): the change must not run."""
    _no_integrity_floor(monkeypatch)
    _set_yolo(monkeypatch, False)
    _set_mode(monkeypatch, "manual")
    monkeypatch.setattr(approval, "_presence", lambda *a, **k: (None, False, False, False))
    result = approval.check_all_command_guards(INCIDENT, "local")
    assert result.get("approved") is False
    assert "BLOCKED" in (result.get("message") or "")


def test_ordinary_commands_unchanged(monkeypatch):
    """No collateral: harmless commands still pass, and yolo still bypasses them."""
    _set_yolo(monkeypatch, True)
    for cmd in ("git status", "ls -la"):
        assert approval.check_all_command_guards(cmd, "local").get("approved") is True, cmd


def test_integrated_integrity_floor_denies_first(monkeypatch):
    """Combined tree (integrity + approval gate): the incident still never auto-runs.

    This is the superset behaviour, asserted as a property rather than as a specific owner so
    it holds whichever mechanism answers first: the floor denies before any prompt is raised,
    or the gate refuses to auto-approve it. Either way the command has no path to execution
    without a human.
    """
    _set_yolo(monkeypatch, True)
    _set_mode(monkeypatch, "manual")
    cb = _Recorder("once")
    monkeypatch.setattr(approval, "_presence", lambda *a, **k: (cb, True, False, False))
    result = approval.check_all_command_guards(INCIDENT, "local", approval_callback=cb)
    assert result.get("approved") is False, "incident command was approved"
    assert len(cb.calls) <= 1, "approval callback invoked more than once"


# --- Gate / prompt-level properties ----------------------------------------------------


@pytest.fixture
def human(monkeypatch):
    """Interactive CLI present, clean approval state, real prompt function, recording callback."""
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(approval, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(approval, "_is_single_query_approval_context", lambda: False)
    monkeypatch.setattr(approval, "_is_cron_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(approval, "get_current_session_key", lambda default="default": "featmask-test")
    monkeypatch.setattr(approval, "is_approved", lambda session_key, pattern_key: False)
    monkeypatch.setattr(approval, "is_current_session_yolo_enabled", lambda: False)
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False, raising=False)
    monkeypatch.setattr(approval, "_yolo_active", lambda: False)
    monkeypatch.setattr(approval, "_command_matches_permanent_allowlist", lambda command: False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
    # The smart reviewer must never decide an infrastructure change.
    monkeypatch.setattr(approval_smart, "_smart_verdict",
                        lambda *a, **k: pytest.fail("smart reviewer consulted for an infra change"))
    monkeypatch.setattr(approval, "_smart_verdict",
                        lambda *a, **k: pytest.fail("smart reviewer consulted for an infra change"))
    # The integrity floor owns its own test; here the gate is what is under test.
    _no_integrity_floor(monkeypatch)
    return _Recorder()


class TestInfraDetection:
    @pytest.mark.parametrize("command", MUTATING)
    def test_mutating_commands_are_recognized(self, command):
        is_infra, description = detect_infra_mutation(command)
        assert is_infra is True, command
        assert description

    @pytest.mark.parametrize("command", READ_ONLY)
    def test_read_only_forms_are_not_flagged(self, command):
        assert detect_infra_mutation(command) == (False, None)

    def test_incident_command_names_the_vmx_edit(self):
        assert detect_infra_mutation(VMX_CMD) == (True, VMX_DESC)

    @pytest.mark.parametrize("command,expected", LEGACY_DETECTION)
    def test_existing_detection_is_unchanged(self, command, expected):
        assert detect_dangerous_command(command) == expected

    def test_ordinary_commands_stay_out_of_the_infra_table(self):
        for command in ("git status", "ls -la", "rm -rf build/", "systemctl restart x",
                        "Get-VM -Name plex"):
            assert detect_infra_mutation(command) == (False, None)


class TestInfraAlwaysReviewed:
    @pytest.mark.parametrize("mode", ["manual", "smart", "off"])
    def test_denied_in_every_approval_mode(self, human, monkeypatch, mode):
        monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: mode)
        result = check_all_command_guards(VMX_CMD, "local", approval_callback=human)
        assert result["approved"] is False
        assert [c["description"] for c in human.calls] == [VMX_DESC]

    def test_denied_under_yolo(self, human, monkeypatch):
        monkeypatch.setattr(approval, "_yolo_active", lambda: True)
        result = check_all_command_guards(VMX_CMD, "local", approval_callback=human)
        assert result["approved"] is False
        assert len(human.calls) == 1

    def test_denied_under_yolo_and_mode_off(self, human, monkeypatch):
        monkeypatch.setattr(approval, "_yolo_active", lambda: True)
        monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")
        result = check_all_command_guards(VMX_CMD, "local", approval_callback=human)
        assert result["approved"] is False
        assert len(human.calls) == 1

    def test_no_permanent_or_session_scope_is_offered(self, human, monkeypatch):
        monkeypatch.setattr(approval, "is_approved", lambda session_key, pattern_key: True)
        monkeypatch.setattr(approval, "_command_matches_permanent_allowlist", lambda command: True)
        result = check_all_command_guards(VMX_CMD, "local", approval_callback=human)
        assert len(human.calls) == 1, "a stored approval must not short-circuit an infra review"
        kwargs = human.calls[0]["kwargs"]
        assert kwargs["allow_permanent"] is False
        assert kwargs["allow_session"] is False
        assert result["approved"] is False

    def test_once_is_enough_for_one_operation(self, human, monkeypatch):
        human.choice = "once"
        result = check_all_command_guards(VMX_CMD, "local", approval_callback=human)
        assert result["approved"] is True
        assert len(human.calls) == 1

    def test_always_is_not_persisted(self, human, monkeypatch):
        persisted = []
        monkeypatch.setattr(approval, "_persist_choice",
                            lambda session_key, choice, keys: persisted.append((choice, keys)))
        human.choice = "always"
        result = check_all_command_guards(VMX_CMD, "local", approval_callback=human)
        assert result["approved"] is True
        assert persisted == []

    def test_dangerous_command_entry_point_also_reviews(self, human):
        result = check_dangerous_command(VMX_CMD, "local", approval_callback=human)
        assert result["approved"] is False
        assert [c["description"] for c in human.calls] == [VMX_DESC]

    def test_every_incident_command_reaches_the_human(self, human):
        for command in MUTATING:
            human.calls.clear()
            result = check_all_command_guards(command, "local", approval_callback=human)
            assert result["approved"] is False, command
            assert human.calls, command


class TestInfraUnattended:
    @pytest.fixture
    def unattended(self, monkeypatch):
        monkeypatch.setattr(approval, "_is_interactive_cli", lambda: False)
        monkeypatch.setattr(approval, "_is_gateway_approval_context", lambda: False)
        monkeypatch.setattr(approval, "_is_single_query_approval_context", lambda: False)
        monkeypatch.setattr(approval, "_is_cron_approval_context", lambda: True)
        monkeypatch.setattr(approval_context, "_is_gateway_approval_context", lambda: False)
        monkeypatch.setattr(approval, "get_current_session_key", lambda default="default": "featmask-cron")
        monkeypatch.setattr(approval, "is_approved", lambda session_key, pattern_key: False)
        monkeypatch.setattr(approval, "_command_matches_permanent_allowlist", lambda command: False)
        monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
        # An approve-mode context must still not run a state-changing infrastructure action.
        class _ApproveCtx:
            name = "cron"

            def mode(self):
                return "approve"

            def block_message(self, *a, **k):
                return "blocked"

        monkeypatch.setattr(approval, "_unattended_contexts", lambda: [_ApproveCtx()])
        monkeypatch.setattr(approval, "prompt_dangerous_approval",
                            lambda *a, **k: pytest.fail("no human is present to be prompted"))
        monkeypatch.setattr(approval_prompt, "prompt_dangerous_approval",
                            lambda *a, **k: pytest.fail("no human is present to be prompted"))
        _no_integrity_floor(monkeypatch)

    def test_not_run_without_a_human(self, unattended):
        result = check_all_command_guards(VMX_CMD, "local")
        assert result["approved"] is False
        assert "BLOCKED" in (result.get("message") or "")

    def test_not_run_without_a_human_via_dangerous_entry_point(self, unattended):
        result = check_dangerous_command(VMX_CMD, "local")
        assert result["approved"] is False


class TestNoCollateral:
    @pytest.mark.parametrize("command", ["git status", "ls -la"])
    def test_read_only_commands_are_untouched(self, human, command):
        result = check_all_command_guards(command, "local", approval_callback=human)
        assert result["approved"] is True
        assert human.calls == []

    def test_existing_dangerous_path_still_prompts_normally(self, human):
        # `rm -rf build/` keeps its old pattern path (approval, not the infra gate).
        result = check_all_command_guards("rm -rf build/", "local", approval_callback=human)
        assert result["approved"] is False
        assert human.calls[0]["description"] == "recursive delete"

    def test_hardline_floor_still_blocks_before_the_infra_gate(self, human):
        result = check_all_command_guards("rm -rf /", "local", approval_callback=human)
        assert result["approved"] is False
        assert human.calls == []
        assert "BLOCKED" in (result.get("message") or "")
