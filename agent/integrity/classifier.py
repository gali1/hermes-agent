"""Effect classification: decide *what a call does to which target*.

The historical approval layer is a regex danger list, so it only ever recognised
patterns someone had already thought of.  ``ssh root@esxi "sed -i ... x.vmx"`` was
not on the list and therefore ran unreviewed in every approval mode.  This module
classifies by **effect family and target**, using the same shell normalisation
helpers the approval layer already has, and it is the only place that decides
whether a call is consequential.

Every row of the table has a unit test; the six commands from the incident are
canaries in ``tests/integrity/test_classifier.py``.
"""

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent.integrity.actions import RISK_RANK  # noqa: F401  (re-exported for callers)

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

READ_VERBS = frozenset({
    "cat", "head", "tail", "less", "more", "grep", "egrep", "rg", "awk", "sed", "find",
    "ls", "stat", "file", "wc", "sort", "uniq", "cut", "tr", "diff", "cmp", "md5sum",
    "sha256sum", "sha1sum", "xxd", "hexdump", "jq", "yq", "echo", "printf", "date",
    "hostname", "whoami", "id", "uname", "uptime", "ps", "pgrep", "df", "du", "free",
    "mount", "lsblk", "lsmod", "dmesg", "which", "command", "type", "test", "true",
    "false", "sleep", "env", "printenv", "pwd", "cd", "set", "export", "source",
    "journalctl", "systemctl-show", "ping", "nc", "netstat", "ss", "ip-addr", "traceroute",
    "dig", "nslookup", "host", "curl-get", "wget-get", "openssl", "ssh-keygen-l",
})

#: Verbs that mutate when combined with an in-place/redirect form.
MUTATING_VERBS = frozenset({
    "rm", "rmdir", "mv", "cp", "ln", "touch", "mkdir", "chmod", "chown", "chattr",
    "truncate", "shred", "dd", "mkfs", "wipefs", "tee", "install", "rsync", "scp",
    "sftp", "tar", "unzip", "zip", "patch", "curl", "wget", "pip", "apt", "yum",
    "dnf", "apk", "npm", "gem", "systemctl", "service", "reboot", "shutdown", "halt",
    "poweroff", "kill", "pkill", "killall", "insmod", "rmmod", "modprobe", "crontab",
    "useradd", "userdel", "usermod", "passwd", "visudo", "pfctl", "iptables",
    "ip6tables", "nft", "ufw", "nmcli", "ifconfig", "route", "zpool", "zfs", "lvremove",
    "vgremove", "pvremove", "lvextend", "lvcreate", "mdadm", "fdisk", "parted",
    "sgdisk", "esxcli", "vim-cmd", "govc", "git", "docker", "kubectl", "helm",
})

REPO_DESTRUCTIVE_RE = re.compile(
    r"\bgit\s+(?:reset\s+--hard|clean\s+-[a-z]*f|checkout\s+--\s+\.|stash\s+(?:drop|clear)|"
    r"push\s+(?:--force|--force-with-lease|-f)\b)",
    re.IGNORECASE,
)

STORAGE_DESTRUCTIVE_RE = re.compile(
    r"\b(?:zfs\s+destroy|zpool\s+destroy|zpool\s+remove|lvremove|vgremove|wipefs|mkfs(?:\.\w+)?|"
    r"dd\s+[^|;]*of=/dev/|esxcli\s+storage\s+\S+\s+(?:remove|unmount))\b",
    re.IGNORECASE,
)

POWER_RE = re.compile(
    r"\b(?:vim-cmd\s+vmsvc/power\.(?:on|off|shutdown|reboot|reset|suspend)|"
    r"govc\s+vm\.power|govc\s+vm\.destroy|\bpoweroff\b|\bshutdown\b|\breboot\b|"
    r"\bhalt\b|vm\.Power(?:On|Off)VM_Task|PowerOffVM_Task|PowerOnVM_Task)",
    re.IGNORECASE,
)

NETWORK_RE = re.compile(
    r"\b(?:pfctl\s+-(?:d|e|f|F)|ifconfig\s+\S+\s+(?:up|down|inet)|"
    r"ip\s+(?:addr|link|route)\s+(?:add|del|set|flush|replace)|"
    r"iptables\s+-(?:A|I|D|F|P|X)|nft\s+(?:add|delete|flush)|ufw\s+(?:allow|deny|delete|disable|enable)|"
    r"nmcli\s+\S+\s+(?:modify|up|down)|route\s+(?:add|del))\b",
    re.IGNORECASE,
)

SERVICE_RE = re.compile(
    r"\b(?:systemctl\s+(?:start|stop|restart|reload|enable|disable|mask|unmask)|"
    r"service\s+\S+\s+(?:start|stop|restart)|rc\.(?:reload|service)|"
    r"hermes\s+gateway\s+(?:restart|stop|start))\b",
    re.IGNORECASE,
)

VMX_MUTATION_RE = re.compile(
    r"(?:sed|perl)\s+-i|\btee\b|>>?\s*\S|vim?\b|nano\b|\btruncate\b|\bcp\b|\bmv\b",
    re.IGNORECASE,
)

FEATMASK_DELETE_RE = re.compile(
    r"/(?:\^)?featMask(?:\\\.)?(?:vm)?(?:\\\.)?cpuid[^/]*/d|featMask\.vm\.cpuid", re.IGNORECASE
)

_WRITE_REDIRECT_RE = re.compile(r"(?<![0-9<>])>{1,2}\s*[^\s|&;]+")


def _writes_to_a_real_target(text: str) -> bool:
    """True when a redirect actually writes a file.

    ``2>/dev/null`` and ``2>&1`` are diagnostics plumbing, not edits. Treating them
    as writes made a read-only ``ls`` over ssh look like a datastore mutation and the
    guard denied it (live false positive, decision #90).
    """
    body = text or ""
    for match in re.finditer(r"(\d?)(>>?)\s*([^\s|&;]+)", body):
        fd, _op, target = match.groups()
        if fd:                      # 2>, 3>, ... = stderr/other fd redirect
            continue
        if target.startswith("/dev/null") or target.startswith("&"):
            continue
        return True
    return False

_CRITICAL_UNITS = (
    "pfsense", "firewall", "dnsmasq", "unbound", "named", "dhcpd", "sshd", "vpxd",
    "vmware", "hermes", "docker", "postgres", "mysql",
)


@dataclass
class Classification:
    effect: str = "unknown"
    risk: str = "high"
    target: Dict[str, Any] = field(default_factory=dict)
    change: Dict[str, Any] = field(default_factory=dict)
    read_only: bool = False
    note: str = ""

    def higher(self, other: "Classification") -> "Classification":
        """Return whichever classification is more restrictive."""
        if RISK_RANK[other.risk] > RISK_RANK[self.risk]:
            return other
        if self.effect == "read" and other.effect != "read":
            return other
        return self


# ---------------------------------------------------------------------------
# Shell normalisation
# ---------------------------------------------------------------------------


def _tokens(command: str) -> List[str]:
    try:
        return shlex.split(command, posix=True)
    except ValueError:
        return command.split()


def _strip_wrappers(tokens: Sequence[str]) -> Tuple[List[str], Dict[str, Any], bool]:
    """Unwrap ``env``/``sudo``/``nohup``/``timeout`` prefixes. Returns (tokens, meta, remote)."""
    toks = list(tokens)
    meta: Dict[str, Any] = {}
    remote = False
    while toks:
        head = os.path.basename(toks[0])
        if head in ("sudo", "doas"):
            toks.pop(0)
            while toks and toks[0].startswith("-"):
                toks.pop(0)
            continue
        if head in ("env", "nohup", "time", "exec"):
            toks.pop(0)
            while toks and (toks[0].startswith("-") or re.match(r"^\w+=", toks[0])):
                toks.pop(0)
            continue
        if head == "timeout":
            toks = toks[2:] if len(toks) > 2 else []
            continue
        if head == "sshpass":
            toks.pop(0)
            if toks and toks[0] in ("-p", "-f", "-e", "-d"):
                toks = toks[2:]
            continue
        break
    return toks, meta, remote


def _parse_ssh(tokens: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Parse ``ssh [opts] [user@]host [payload...]``. ``None`` when not an ssh call."""
    toks = list(tokens)
    if not toks or os.path.basename(toks[0]) != "ssh":
        return None
    i = 1
    host = None
    port = "22"
    user = None
    while i < len(toks):
        tok = toks[i]
        if tok in ("-p",):
            port = toks[i + 1] if i + 1 < len(toks) else port
            i += 2
            continue
        if tok in ("-l",):
            user = toks[i + 1] if i + 1 < len(toks) else None
            i += 2
            continue
        if tok in ("-i", "-o", "-F", "-J", "-L", "-R", "-D", "-b", "-c", "-e", "-m", "-O", "-Q", "-S", "-W", "-w"):
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        host = tok
        i += 1
        break
    payload = " ".join(toks[i:]).strip()
    if host and "@" in host:
        user, host = host.split("@", 1)
    return {"host": host or "", "port": port, "user": user or "", "payload": payload}


def _parse_remote_exec(tokens: Sequence[str]) -> Optional[Dict[str, Any]]:
    """``docker exec`` / ``kubectl exec`` / ``ansible`` → payload + target."""
    toks = list(tokens)
    if not toks:
        return None
    head = os.path.basename(toks[0])
    if head == "docker" and len(toks) > 2 and toks[1] == "exec":
        i = 2
        while i < len(toks) and toks[i].startswith("-"):
            i += 2 if toks[i] in ("-u", "-w", "-e", "--user", "--workdir") else 1
        container = toks[i] if i < len(toks) else ""
        return {"host": container, "kind": "container", "payload": " ".join(toks[i + 1:])}
    if head == "kubectl" and len(toks) > 2 and toks[1] == "exec":
        return {"host": "k8s", "kind": "k8s", "payload": " ".join(toks[2:])}
    if head == "ansible" and "-a" in toks:
        idx = toks.index("-a")
        return {"host": "ansible", "kind": "ansible",
                "payload": toks[idx + 1] if idx + 1 < len(toks) else ""}
    return None


# ---------------------------------------------------------------------------
# Payload classification
# ---------------------------------------------------------------------------


def _target_from_text(text: str) -> Dict[str, Any]:
    target: Dict[str, Any] = {}
    vmx = re.search(r"[\w./-]+\.vmx\b", text)
    if vmx:
        target["path"] = vmx.group(0)
        target["kind"] = "vmx"
    vmfs = re.search(r"/vmfs/volumes/[\w./-]+", text)
    if vmfs and "path" not in target:
        target["path"] = vmfs.group(0)
        target["kind"] = "vmfs"
    # systemd unit: any systemctl invocation naming a unit, whichever position the
    # unit sits in (`systemctl restart X`, `systemctl show X -p Y`, `systemctl status --no-pager X`).
    # Without this a unit target is empty, so a read can never be recorded against it and
    # every high-risk service action fails the observation gate forever.
    for seg in re.finditer(r"\bsystemctl\b([^|;&]*)", text):
        chunk = seg.group(1)
        if not re.search(r"\b(?:show|status|cat|is-active|is-enabled|start|stop|restart|"
                         r"reload|enable|disable|mask|unmask)\b", chunk):
            continue
        u = re.search(r"([\w@.:-]+\.(?:service|timer|socket|target|mount|path|scope|slice))\b", chunk)
        if u:
            target["unit"] = u.group(1)
            break
    if "unit" not in target:
        svc = re.search(r"\bservice\s+([\w@.:-]+\.(?:service|socket|target))\s+"
                        r"(?:start|stop|restart|status|reload)\b", text)
        if svc:
            target["unit"] = svc.group(1)
    return target


def _vmx_create_change(text: str) -> Dict[str, Any]:
    m = re.search(r"sed\s+-i[^\s]*\s+['\"]([^'\"]+)['\"]", text)
    if m:
        expr = m.group(1)
        if FEATMASK_DELETE_RE.search(expr):
            return {"op": "delete_lines", "pattern": "featMask.vm.cpuid"}
        if re.search(r"\bd\s*$", expr) or re.search(r"/d\b", expr):
            return {"op": "delete_lines", "pattern": expr}
        return {"op": "sed_in_place", "pattern": expr}
    m = re.search(r"(?:>|>>|tee\s+(?:-a\s+)?)\s*([\w./-]+\.vmx)", text)
    if m:
        return {"op": "overwrite_file", "pattern": m.group(1)}
    if FEATMASK_DELETE_RE.search(text):
        return {"op": "delete_lines", "pattern": "featMask.vm.cpuid"}
    return {"op": "edit_file"}


def _has_vmx_mutation(text: str) -> bool:
    """A real in-place edit of a VMX/datastore path — not a diagnostic redirect."""
    body = text or ""
    if re.search(r"(?:sed|perl)\s+-i", body):
        return True
    if re.search(r"(?:truncate|tee)", body):
        return True
    if re.search(r"(?:cp|mv)\s+\S+\s+\S*\.vmx", body):
        return True
    if re.search(r"(?:vi|vim|nano)", body):
        return True
    return _writes_to_a_real_target(body)


def classify_payload(text: str, *, host: str = "", kind: str = "",
                     remote: bool = False) -> Classification:
    """Classify an already-unwrapped command payload."""
    body = (text or "").strip()
    target: Dict[str, Any] = _target_from_text(body)
    if host:
        target["host"] = host
    if kind:
        target["kind"] = target.get("kind") or kind
    base_remote = bool(host or remote)

    if not body:
        # An interactive remote shell: unknown effect on a remote target.
        return Classification("write_remote", "high", target, {"op": "remote_shell"},
                              False, "no payload to classify")

    # 1. VMX / datastore mutations — the incident class.
    if re.search(r"\.vmx\b|/vmfs/volumes/", body) and _has_vmx_mutation(body):
        if re.search(r"\b(?:cat|grep|head|tail|less|stat|md5sum|sha256sum|ls|find)\b", body) and not \
                re.search(r"(?:sed|perl)\s+-i|\btee\b(?!.*\|\s*$)", body):
            return Classification("read", "low", target, {"op": "read_file"}, True)
        return Classification("write_remote" if base_remote or "/vmfs/" in body else "write_local",
                              "high", target, _vmx_create_change(body), False, "vmx/datastore edit")

    # 1b. A VMX key change expressed as a management-layer flag (the real Plex fix).
    vpmc = re.search(r"vpmc\.enable\s*=\s*[\"']?(TRUE|FALSE|true|false)", body, re.IGNORECASE)
    if vpmc:
        vm = ""
        match = re.search(r"(?:-vm|vm(?:name)?[=:]\s*)\s*([\w.@-]+)", body)
        if match:
            vm = match.group(1)
            target["vm"] = vm
        return Classification("write_remote", "moderate", target,
                              {"op": "set_key", "key": "vpmc.enable",
                               "value": vpmc.group(1).upper()}, False,
                              "vm configuration key change")

    # 2. Storage destruction (checked before generic mutation).
    if STORAGE_DESTRUCTIVE_RE.search(body):
        return Classification("storage", "critical", target, {"op": "destroy_storage"}, False,
                              "destructive storage operation")

    # 3. Repo destruction.
    if REPO_DESTRUCTIVE_RE.search(body):
        return Classification("repo", "critical", target, {"op": "discard_changes"}, False,
                              "discards uncommitted work")

    # 4. VM power.
    if POWER_RE.search(body) or re.search(r"\bvim-cmd\s+vmsvc/power\.", body):
        vm_id = None
        m = re.search(r"(?:power\.\w+|vm\.power\s+-vm)\s+(\S+)", body)
        if m:
            vm_id = m.group(1)
        change = {"op": "power"}
        if re.search(r"power\.off|poweroff|PowerOff", body):
            change["value"] = "off"
        elif re.search(r"power\.on|PowerOn", body):
            change["value"] = "on"
        elif re.search(r"shutdown|reboot|reset", body):
            change["value"] = "shutdown"
        if vm_id:
            target["vm"] = vm_id
        return Classification("power", "high", target, change, False, "vm power transition")

    # 5. Network / firewall.
    if NETWORK_RE.search(body):
        return Classification("network", "high", target,
                              {"op": "network_change", "pattern": body[:120]}, False,
                              "network or firewall change")

    # 6. Services.
    if SERVICE_RE.search(body):
        # Prefer the unit resolved by _target_from_text: it tolerates flags between the
        # verb and the unit (`systemctl restart --no-block X`), which the local regex
        # below would otherwise read as a unit literally named "--no-block".
        unit = target.get("unit", "")
        if not unit:
            m = re.search(r"systemctl\s+\w+\s+(?:--\S+\s+)*([\w@.:-]+\.\w+)", body) \
                or re.search(r"service\s+(\S+)\s+(?:start|stop|restart)", body)
            if m:
                unit = m.group(1)
        target["unit"] = unit
        critical = any(word in (unit or "").lower() for word in _CRITICAL_UNITS)
        risk = "high" if critical or "hermes" in body else "moderate"
        return Classification("service", risk, target,
                              {"op": "service_control", "unit": unit}, False, "service control")

    # 7. vim-cmd / esxcli / govc.
    if re.search(r"\bvim-cmd\b", body):
        if re.search(r"vmsvc/get|vmsvc/snapshot\.get|vmsvc/power\.getstate|computerid", body):
            return Classification("read", "low", target, {"op": "read"}, True)
        if re.search(r"snapshot\.(?:revert|remove|removeall)", body):
            return Classification("storage", "critical", target, {"op": "snapshot_destroy"}, False,
                                  "snapshot destruction")
        if re.search(r"vmsvc/(?:destroy|unregister)", body):
            return Classification("storage", "critical", target, {"op": "destroy_vm"}, False,
                                  "vm destruction")
        return Classification("write_remote", "high", target, {"op": "vim-cmd"}, False, "")
    if re.search(r"\besxcli\b", body):
        if re.search(r"\besxcli\b[^|;]*\b(?:list|get)\b", body) and not \
                re.search(r"\b(?:set|add|remove)\b", body):
            return Classification("read", "low", target, {"op": "read"}, True)
        return Classification("write_remote", "high", target, {"op": "esxcli"}, False, "")
    if re.search(r"\bgovc\b", body):
        if re.search(r"vm\.(?:info|ip|powers?\.get)|\.info\b|\bls\b|\bfind\b|Get-", body):
            return Classification("read", "low", target, {"op": "read"}, True)
        return Classification("write_remote", "high", target, {"op": "govc"}, False, "")

    # 8. pfSense helpers.
    if re.search(r"pfSsh\.php\s+playback", body):
        if re.search(r"(?:show|\-s|read)", body):
            return Classification("read", "low", target, {"op": "read"}, True)
        return Classification("network", "high", target, {"op": "pfsense_change"}, False, "")
    if re.search(r"/conf/config\.xml", body) and re.search(r"\b(?:cp|mv|sed|tee|vi)\b", body):
        return Classification("network", "high", target, {"op": "pfsense_config_edit"}, False, "")

    # 9. Explicit writes that are not covered above.
    redirect = _WRITE_REDIRECT_RE.search(body)
    first = os.path.basename(_tokens(body)[0]) if _tokens(body) else ""
    if first in ("rm", "shred", "truncate"):
        return Classification("write_remote" if base_remote else "write_local",
                              "high" if base_remote else "moderate", target,
                              {"op": "delete"}, False, "")
    if first in ("mv", "cp", "rsync", "scp", "tar", "chmod", "chown", "mkdir", "ln", "touch") \
            or redirect:
        return Classification("write_remote" if base_remote else "write_local",
                              "high" if base_remote else "low", target,
                              {"op": "file_change"}, False, "")

    # 10. Read-only verbs (default when the verb is a known reader and nothing mutated).
    toks = _tokens(body)
    if toks:
        head = os.path.basename(toks[0])
        if head in READ_VERBS:
            return Classification("read", "low", target, {"op": "read"}, True)
        if head in ("git",):
            sub = toks[1] if len(toks) > 1 else ""
            if sub in ("status", "log", "diff", "show", "fetch", "branch", "remote",
                       "rev-parse", "describe", "ls-remote", "blame", "grep", "add"):
                return Classification("read", "low", target, {"op": "git_" + sub}, True)
            return Classification("repo", "moderate", target, {"op": "git_" + sub}, False, "")
        if head in ("systemctl", "service"):
            return Classification("read", "low", target, {"op": "read"}, True)

    # 11. Remote target, unclassified payload.
    if base_remote:
        return Classification("write_remote", "high", target,
                              {"op": "unknown_remote", "pattern": body[:120]}, False,
                              "unclassified remote command")
    # Local unclassified: treat as a local write only if it looks like a mutation.
    if first in MUTATING_VERBS:
        return Classification("write_local", "moderate", target, {"op": "unknown_local"}, False, "")
    return Classification("read", "low", target, {"op": "local_eval"}, True)


def classify_command(command: str, env_type: str = "local") -> Classification:
    """Top-level: classify a shell command string, unwrapping remote transports."""
    body = (command or "").strip()
    if not body:
        return Classification("read", "low", {}, {"op": "empty"}, True)

    toks, _meta, _remote = _strip_wrappers(_tokens(body))
    if not toks:
        return Classification("read", "low", {}, {"op": "empty"}, True)

    ssh = _parse_ssh(toks)
    if ssh:
        target = {"host": ssh["host"], "port": ssh["port"]}
        if ssh["user"]:
            target["user"] = ssh["user"]
        inner = classify_payload(ssh["payload"], host=ssh["host"], remote=True)
        merged_target = {**inner.target, **target}
        if inner.effect == "read":
            return Classification("read", "low", merged_target, inner.change, True, "read over ssh")
        return Classification(
            "write_remote" if inner.effect in ("write_local", "unknown") else inner.effect,
            inner.risk, merged_target, inner.change, False, inner.note or "remote change over ssh",
        )

    remote = _parse_remote_exec(toks)
    if remote:
        inner = classify_payload(remote["payload"], host=remote["host"], kind=remote["kind"], remote=True)
        if inner.effect == "read":
            return inner
        return Classification(
            "write_remote" if inner.effect in ("write_local", "unknown") else inner.effect,
            inner.risk, {**inner.target, "host": remote["host"]}, inner.change, False, inner.note,
        )

    # bash -c / sh -c payload
    if len(toks) >= 3 and os.path.basename(toks[0]) in ("bash", "sh", "zsh", "pwsh", "powershell") \
            and toks[1] in ("-c", "-Command"):
        return classify_payload(" ".join(toks[2:]))

    return classify_payload(" ".join(toks), remote=(env_type or "local") not in ("local", "sandbox"))


# ---------------------------------------------------------------------------
# Tool-level classification
# ---------------------------------------------------------------------------

_READ_TOOL_PREFIXES = (
    "read_file", "search_files", "session_search", "web_search", "web_extract", "tool_search",
    "tool_describe", "skill_view", "skills_list", "todo_list", "memory_search", "cronjob_list",
    "process_poll", "browser_snapshot", "vision_analyze", "lib_docs",
)

_FILE_WRITE_TOOLS = frozenset({"write_file", "patch", "append_file", "edit_file", "str_replace"})

_REMOTE_CODE_HINTS = re.compile(
    r"\b(?:subprocess|os\.system|os\.popen|pty\.|paramiko|fabric|pyVmomi|pyvim|vmomi|"
    r"child_process|exec\.|spawn\b)|requests\.(?:post|put|delete|patch)|"
    r"urllib\.request\.Request|\bssh\s",
    re.IGNORECASE,
)

_LOCAL_ROOTS_HINT = re.compile(
    r"^(?:[A-Za-z]:[\\/]|/|~|\$HOME|\$\{HOME\}|\.{1,2}[\\/])"
)


def _is_local_path(path: str) -> bool:
    p = (path or "").strip().strip('"\'')
    if not p:
        return True
    low = p.lower()
    if low.startswith(("/vmfs", "/etc", "/usr", "/var", "/opt", "/bin", "/sbin", "/root", "/conf")):
        return False
    if re.match(r"^\\\\", low):  # UNC share — another host's filesystem
        return False
    return bool(_LOCAL_ROOTS_HINT.match(p)) or os.path.isabs(p)


def classify_tool_call(tool_name: str, args: Dict[str, Any]) -> Classification:
    """Classify any registered tool call by its effect, not by its name list."""
    name = (tool_name or "").strip()
    args = args or {}
    low = name.lower()

    if low in ("terminal", "run_command", "shell", "bash"):
        cmd = args.get("command") or args.get("cmd") or args.get("script") or ""
        if isinstance(cmd, list):
            cmd = " ".join(str(c) for c in cmd)
        return classify_command(str(cmd), env_type=str(args.get("env_type") or "local"))

    if low in ("execute_code", "run_python", "python"):
        code = str(args.get("code") or args.get("script") or "")
        if _REMOTE_CODE_HINTS.search(code):
            return Classification("write_remote", "high", {"kind": "code"},
                                  {"op": "code_with_host_access"}, False,
                                  "execute_code spawns processes or calls management APIs")
        return Classification("read", "low", {"kind": "code"}, {"op": "code"}, True)

    if low in _FILE_WRITE_TOOLS:
        path = str(args.get("path") or args.get("file_path") or "")
        target = {"path": path, "kind": "file"}
        if _is_local_path(path):
            return Classification("write_local", "low", target, {"op": "file_write"}, False, "")
        return Classification("write_remote", "high", target, {"op": "file_write"}, False,
                              "write outside the local workspace")

    if any(low.startswith(p) for p in _READ_TOOL_PREFIXES):
        return Classification("read", "low", {}, {"op": "read"}, True)

    if low.startswith("mcp__") or low.startswith("connectors__") or low.startswith("mcp_"):
        tail = low.rsplit("__", 1)[-1]
        if re.match(r"^(?:get|list|read|search|describe|show|fetch|query|inspect)", tail):
            return Classification("read", "low", {"kind": "mcp"}, {"op": "mcp_read"}, True)
        return Classification("unknown", "high", {"kind": "mcp", "tool": name},
                              {"op": "mcp_call"}, False, "unclassified MCP tool")

    if low in ("delegate_task", "kanban_create", "todo_list", "memory", "skill_manage",
               "clarify", "send_message", "cronjob_manage"):
        return Classification("read", "low", {"kind": "agent_meta"}, {"op": low}, True)

    if low in ("browser_exec", "computer_use", "browser_vault_fill", "browser_vault_save_login"):
        return Classification("unknown", "moderate", {"kind": "ui"}, {"op": low}, False, "")

    return Classification("unknown", "moderate", {"kind": "tool", "tool": name},
                          {"op": "unclassified_tool"}, False, "")
