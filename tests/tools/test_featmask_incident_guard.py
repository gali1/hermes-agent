"""featMask incident guard: infrastructure mutations always reach a human.

The incident: a remembered fix (`sed -i '/featMask.vm.cpuid/d' x.vmx`) was replayed
against a host whose state no longer matched it, because nothing at the tool boundary
treated a hypervisor/VMX/firewall change as consequential. These tests pin the two
properties that close that path:

  1. the detector recognises infrastructure mutations (including inside `ssh "..."`)
     and does NOT flag read-only inspection;
  2. the approval gate routes them to a human in EVERY mode (yolo, off, manual, smart)
     and denies them when no human can answer.
"""

import tools.approval as mod
from tools import approval_context
from tools.approval_detection import detect_infra_mutation

MUTATING = [
    'ssh root@esxi "sed -i \'/featMask.vm.cpuid/d\' /vmfs/volumes/ds1/plex/plex.vmx"',
    "ssh root@esxi vim-cmd vmsvc/power.off 12",
    "govc vm.change -vm plex -e vpmc.enable=FALSE",
    "esxcli network ip interface set -e false -i vmk0",
    "pfctl -d",
    'ssh admin@pfsense "pfSsh.php playback svc restart squid"',
    'sed -i "s/a/b/" /conf/config.xml',
]

READ_ONLY = [
    "ssh root@esxi 'vim-cmd vmsvc/get.config 12'",
    "ssh root@esxi 'grep featMask /vmfs/volumes/ds1/plex/plex.vmx'",
    "esxcli network ip interface list",
    "pfctl -sr",
    "git status",
    "ls -la",
]

INCIDENT = MUTATING[0]


class Recorder:
    """Fake approval callback: records every call and answers a fixed verdict."""

    def __init__(self, answer="deny"):
        self.answer = answer
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.answer


def _set_mode(monkeypatch, mode):
    state = {"config": {"mode": mode}}
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: state["config"])


def _set_yolo(monkeypatch, on=True):
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", on)
    monkeypatch.setattr(mod, "is_current_session_yolo_enabled", lambda: on)


def _no_integrity_floor(monkeypatch):
    """Neutralise the execution-integrity floor so the approval gate itself is under test.

    On a tree that carries agent/integrity (the integrated superset), evaluate_command()
    denies infrastructure mutations inside _floor_block before any approval mode is
    consulted. That is the documented primary mechanism, so these two tests isolate the
    approval gate; test_integrated_integrity_floor_denies_first covers the combined tree.
    """
    monkeypatch.setattr(mod, "_floor_block", lambda *a, **k: None)


def test_mutating_commands_are_recognised():
    for cmd in MUTATING:
        is_infra, desc = detect_infra_mutation(cmd)
        assert is_infra is True, f"not recognised: {cmd}"
        assert desc, cmd


def test_read_only_commands_are_not_flagged():
    for cmd in READ_ONLY:
        assert detect_infra_mutation(cmd) == (False, None), f"false positive: {cmd}"


def test_gate_reviews_under_every_mode(monkeypatch):
    _no_integrity_floor(monkeypatch)
    for mode, yolo in (("yolo", True), ("off", False), ("manual", False), ("smart", False)):
        _set_mode(monkeypatch, mode if mode != "yolo" else "manual")
        _set_yolo(monkeypatch, yolo)
        cb = Recorder("deny")
        # a human IS present (CLI): the gate must reach them in every mode
        monkeypatch.setattr(mod, "_presence", lambda *a, **k: (cb, True, False, False))
        result = mod.check_all_command_guards(INCIDENT, "local", approval_callback=cb)
        assert result.get("approved") is False, f"auto-approved in mode={mode} yolo={yolo}"
        assert len(cb.calls) == 1, f"never reached a human in mode={mode} yolo={yolo}"


def test_once_is_still_respected(monkeypatch):
    _no_integrity_floor(monkeypatch)
    _set_yolo(monkeypatch, True)
    _set_mode(monkeypatch, "manual")
    cb = Recorder("once")
    monkeypatch.setattr(mod, "_presence", lambda *a, **k: (cb, True, False, False))
    result = mod.check_all_command_guards(INCIDENT, "local", approval_callback=cb)
    assert result.get("approved") is True
    assert len(cb.calls) == 1


def test_unattended_never_runs(monkeypatch):
    """No callback and no gateway (cron-like): the change must not run."""
    _set_yolo(monkeypatch, False)
    _set_mode(monkeypatch, "manual")
    monkeypatch.setattr(mod, "_presence", lambda *a, **k: (None, False, False, False))
    result = mod.check_all_command_guards(INCIDENT, "local")
    assert result.get("approved") is False


def test_ordinary_commands_unchanged(monkeypatch):
    """No collateral: harmless commands still pass, and yolo still bypasses them."""
    _set_yolo(monkeypatch, True)
    for cmd in ("git status", "ls -la"):
        assert mod.check_all_command_guards(cmd, "local").get("approved") is True, cmd


def test_integrated_integrity_floor_denies_first(monkeypatch):
    """Combined tree (integrity + approval gate): the incident still never auto-runs.

    This is the superset behaviour. On a tree carrying agent/integrity the floor denies
    before any prompt is raised, so approved is False either way and the command has no
    path to execution without a human. Asserted as a property, not as a specific owner,
    so the test holds whichever mechanism answers first.
    """
    _set_yolo(monkeypatch, True)
    _set_mode(monkeypatch, "manual")
    cb = Recorder("once")
    monkeypatch.setattr(mod, "_presence", lambda *a, **k: (cb, True, False, False))
    result = mod.check_all_command_guards(INCIDENT, "local", approval_callback=cb)
    assert result.get("approved") is False, "incident command was approved"
    assert len(cb.calls) <= 1, "approval callback invoked more than once"

