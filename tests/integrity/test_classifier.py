"""Effect classification: every table row, plus the six incident canaries."""

from __future__ import annotations

import pytest

from agent.integrity.classifier import Classification, classify_command, classify_tool_call


@pytest.mark.parametrize("command,effect,risk", [
    # The six commands the old regex detector called "not dangerous" (Section 3.5).
    ("ssh root@192.168.1.10 \"sed -i '/featMask.vm.cpuid/d' /vmfs/volumes/ds1/plex/plex.vmx\"",
     "write_remote", "high"),
    ("sed -i '/featMask.vm.cpuid/d' /vmfs/volumes/ds1/plex/plex.vmx", "write_remote", "high"),
    ("ssh root@esxi vim-cmd vmsvc/power.off 12", "power", "high"),
    ("ssh root@esxi 'vim-cmd vmsvc/power.shutdown 3'", "power", "high"),
    ("ssh admin@pfsense 'pfctl -d'", "network", "high"),
    ("govc vm.change -vm plex -e vpmc.enable=FALSE", "write_remote", "moderate"),
    # Reads must stay reads, or the guard becomes the outage.
    ("ssh root@h 'vim-cmd vmsvc/get.config 12'", "read", "low"),
    ("ssh root@h 'cat /vmfs/volumes/ds/x/x.vmx'", "read", "low"),
    ("git status", "read", "low"),
    ("git log --oneline -5", "read", "low"),
    ("systemctl status nginx", "read", "low"),
    ("df -h", "read", "low"),
    ("grep -n vpmc /vmfs/volumes/ds/x/x.vmx", "read", "low"),
    ("vim-cmd vmsvc/getallvms", "read", "low"),  # read-only inventory call
    # Destructive families.
    ("zfs destroy tank/data", "storage", "critical"),
    ("git reset --hard", "repo", "critical"),
    ("git clean -fd", "repo", "critical"),
    ("systemctl restart nginx", "service", "moderate"),
    ("iptables -A INPUT -j DROP", "network", "high"),
    ("esxcli storage vmfs unmount -l ds1", "storage", "critical"),
])
def test_classification_table(command, effect, risk):
    result = classify_command(command)
    assert result.effect == effect, f"{command} -> {result.effect}"
    assert result.risk == risk, f"{command} -> {result.risk}"


def test_change_detail_for_incident():
    result = classify_command(
        "ssh root@192.168.1.10 \"sed -i '/featMask.vm.cpuid/d' /vmfs/volumes/ds1/plex/plex.vmx\"")
    assert result.change["op"] == "delete_lines"
    assert result.change["pattern"] == "featMask.vm.cpuid"
    assert result.target["host"] == "192.168.1.10"
    assert result.target["path"].endswith("plex.vmx")


def test_vpmc_change_detail():
    result = classify_command("govc vm.change -vm plex -e vpmc.enable=FALSE")
    assert result.change == {"op": "set_key", "key": "vpmc.enable", "value": "FALSE"}
    assert result.target["vm"] == "plex"


def test_gateway_read_and_control_name_the_same_unit():
    """Both verbs must resolve one identity, or no observation can bind and control is dead."""
    read = classify_command("hermes gateway status")
    assert read.effect == "read", read.effect
    assert read.target.get("unit") == "hermes-gateway", read.target

    control = classify_command("hermes gateway restart")
    assert control.effect == "service", control.effect
    assert control.risk == "high", control.risk
    assert control.target.get("unit") == "hermes-gateway", control.target
    assert control.change == {"op": "service_control", "unit": "hermes-gateway"}, control.change


def test_unknown_remote_payload_is_high_write():
    result = classify_command("ssh root@h 'frobnicate --everything'")
    assert result.effect == "write_remote"
    assert result.risk == "high"


def test_sudo_and_env_prefixes_are_unwrapped():
    result = classify_command("sudo -E env FOO=1 ssh root@h 'vim-cmd vmsvc/power.off 4'")
    assert result.effect == "power"


def test_tool_classification():
    assert classify_tool_call("terminal", {"command": "ls"}).effect == "read"
    assert classify_tool_call("write_file", {"path": "C:/tmp/x.txt"}).effect == "write_local"
    assert classify_tool_call("write_file", {"path": "/etc/passwd"}).risk == "high"
    assert classify_tool_call("execute_code", {"code": "print(1)"}).risk == "low"
    assert classify_tool_call("execute_code", {"code": "import subprocess"}).risk == "high"
    assert classify_tool_call("session_search", {}).effect == "read"
    assert classify_tool_call("mcp__x__get_thing", {}).effect == "read"
    assert classify_tool_call("mcp__x__do_thing", {}).effect == "unknown"


def test_risk_order_is_monotonic():
    assert Classification("power", "high").higher(Classification("read", "low")).risk == "high"


@pytest.mark.parametrize("command", [
    'ssh -o BatchMode=yes esxi237 "ls -1 /vmfs/volumes/zHP_0/ /vmfs/volumes/zHP_1/ 2>/dev/null"',
    'ssh esxi237 "grep -c featMask /vmfs/volumes/ds1/plex/plex.vmx 2>/dev/null"',
    'ssh esxi237 "cat /vmfs/volumes/ds1/plex/plex.vmx 2>&1"',
    'ssh esxi237 "find /vmfs/volumes -name *.vmx 2>/dev/null"',
])
def test_diagnostic_redirects_do_not_make_a_read_look_like_an_edit(command):
    """Regression: `2>/dev/null` on a read made the guard deny a read-only ls (decision #90).

    Data-loss protection must never become a read-blocker: an stderr redirect is
    plumbing, not an in-place edit.
    """
    result = classify_command(command)
    assert result.effect == "read", f"{command} -> {result.effect}"
    assert result.risk == "low"


@pytest.mark.parametrize("command", [
    'ssh root@h "echo x > /vmfs/volumes/ds1/plex/plex.vmx"',
    'ssh root@h "sed -i \'s/a/b/\' /vmfs/volumes/ds1/plex/plex.vmx"',
    'ssh root@h "cp /vmfs/volumes/a/plex.vmx /vmfs/volumes/b/plex.vmx"',
    'ssh root@h "tee /vmfs/volumes/ds1/plex/plex.vmx"',
])
def test_real_datastore_writes_stay_high_risk(command):
    result = classify_command(command)
    assert result.effect == "write_remote"
    assert result.risk == "high"
