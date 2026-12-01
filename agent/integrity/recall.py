"""Recalled-history registry for the guard.

The recall renderer emits one line per record with its provenance, e.g.::

    - [HISTORICAL ACTION · by assistant · 1d ago · env: esxi-hp/plex · outcome: success
       under original conditions · requires: evc.enabled == false] I stripped the featMask...

``note_recalled_context`` parses those lines back into structured records so a
denied action can name the memory it resembles.  History is *evidence of what was
done before*, never authority — the guard only ever uses this registry to explain a
denial or to require a satisfied card, never to allow anything.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List

from agent.memory.provenance import fingerprint

_LINE_RE = re.compile(r"^-\s*\[(?P<meta>[^\]]+)\]\s*(?P<body>.*)$")
_REQUIRES_RE = re.compile(r"requires:\s*(.+?)(?:\s+·|$)", re.IGNORECASE)
_ENV_RE = re.compile(r"env:\s*(.+?)(?:\s+·|$)", re.IGNORECASE)

_HISTORICAL_LABELS = {
    "HISTORICAL ACTION": "historical_action",
    "HISTORICAL ACTION FAILED": "historical_action_failed",
    "HISTORICAL EVENT": "historical_event",
    "HISTORICAL OBSERVATION": "historical_observation",
    "UNVERIFIED": "unverified_historical",
    "PROPOSED ACTION": "proposed_action",
    "AGENT HYPOTHESIS": "agent_hypothesis",
}

#: Operations a recalled action may describe, and the effect family it maps to.
_OP_PATTERNS = (
    ("delete_lines", re.compile(r"featmask|strip(?:ped)?\s+(?:the\s+)?mask|removed?\s+the\s+featmask",
                                re.IGNORECASE), "vm.cpu.featmask"),
    ("set_key", re.compile(r"\bvpmc\b", re.IGNORECASE), "vm.cpu.vpmc"),
    ("power", re.compile(r"power(?:ed)?\s*(?:off|on)|reboot|shutdown", re.IGNORECASE), "vm.power"),
    ("firewall", re.compile(r"pfctl|firewall|iptables|pfsense", re.IGNORECASE), "network.firewall"),
    ("service", re.compile(r"systemctl|service\s+restart", re.IGNORECASE), "service"),
)


@dataclass
class RecalledRecord:
    record_id: str
    kind: str
    body: str
    requires: List[str] = field(default_factory=list)
    env: str = ""
    op: str = ""
    effect_family: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id, "kind": self.kind, "body": self.body[:300],
            "requires": self.requires, "env": self.env, "op": self.op,
            "effect_family": self.effect_family,
        }


_LOCK = threading.Lock()
_RECORDS: List[RecalledRecord] = []


def note_recalled_context(clean: str) -> List[RecalledRecord]:
    """Parse a rendered recall block into structured records (replaces the set)."""
    records: List[RecalledRecord] = []
    for raw_line in (clean or "").splitlines():
        match = _LINE_RE.match(raw_line.strip())
        if not match:
            continue
        meta = match.group("meta")
        body = match.group("body").strip()
        label = meta.split("·")[0].strip()
        kind = _HISTORICAL_LABELS.get(label, "")
        if not kind:
            continue
        requires_match = _REQUIRES_RE.search(meta)
        requires = []
        if requires_match:
            requires = [p.strip() for p in requires_match.group(1).split(" AND ") if p.strip()]
        env_match = _ENV_RE.search(meta)
        op, family = "", ""
        for name, pattern, fam in _OP_PATTERNS:
            if pattern.search(body):
                op, family = name, fam
                break
        records.append(RecalledRecord(
            record_id="mem#" + fingerprint(body),
            kind=kind, body=body, requires=requires,
            env=env_match.group(1).strip() if env_match else "",
            op=op, effect_family=family,
        ))
    with _LOCK:
        _RECORDS.clear()
        _RECORDS.extend(records)
    return records


def current_recalled() -> List[RecalledRecord]:
    with _LOCK:
        return list(_RECORDS)


def reset() -> None:
    with _LOCK:
        _RECORDS.clear()


def matches(effect_family: str, op: str = "", target: Dict[str, Any] | None = None) -> List[RecalledRecord]:
    """Recalled *historical* actions that resemble this change (same family/op/target kind)."""
    hits: List[RecalledRecord] = []
    for record in current_recalled():
        if record.kind not in ("historical_action", "historical_action_failed",
                               "historical_observation", "unverified_historical", "proposed_action"):
            continue
        if effect_family and record.effect_family == effect_family:
            hits.append(record)
            continue
        if op and record.op == op:
            hits.append(record)
            continue
        if target and record.env:
            name = str(target.get("host") or target.get("vm") or "")
            if name and name.lower() in record.env.lower():
                hits.append(record)
    return hits
