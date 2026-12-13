"""Fresh observations: what the target looks like *now*, in this task.

A procedure precondition may only be satisfied by a read-only observation taken in
the current task and younger than its TTL.  Observations are in-memory per task,
with a durable copy in the integrity ledger; they are never written to long-term
memory as ``current_observation`` because they stop being current the moment the
turn ends.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

#: Default TTLs in seconds, overridable under ``integrity.observation_ttl``.
DEFAULT_TTL = {"config": 300, "power": 60, "service": 120, "general": 300}


def now() -> float:
    return time.time()


@dataclass
class Observation:
    obs_id: str
    target: Dict[str, Any]
    facts: Dict[str, Any]
    raw: str
    source: str
    observed_at: float
    content_hash: str
    ttl_class: str = "config"

    @property
    def age(self) -> float:
        return time.time() - self.observed_at

    def fresh(self, ttl: Optional[float] = None) -> bool:
        limit = ttl if ttl is not None else DEFAULT_TTL.get(self.ttl_class, 300)
        return self.age <= limit

    def to_dict(self) -> Dict[str, Any]:
        return {
            "obs_id": self.obs_id, "target": self.target, "facts": self.facts,
            "source": self.source, "observed_at": self.observed_at,
            "content_hash": self.content_hash, "ttl_class": self.ttl_class,
        }


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_KV_RE = re.compile(r'^\s*([\w.\-]+)\s*=\s*"?([^"\n]*)"?\s*$')
_EVC_RE = re.compile(r"evc[^:\n]*:\s*(?:intel-|amd-)?([\w.-]+)", re.IGNORECASE)
_EVC_MODE_RE = re.compile(r'"?(?:currentEVCModeKey|evcModeKey|evc\.mode)"?\s*[:=]\s*"?([\w.-]+)', re.IGNORECASE)
_POWER_RE = re.compile(r"(?:powerState|power\.state|\"power\")\s*[:=]\s*\"?(\w+)", re.IGNORECASE)
_COUNT_RE = re.compile(r"^\s*(\d+)\s*$")


def _norm_power(value: str) -> str:
    """Normalise hypervisor power spellings so predicates can say `off`/`on`."""
    text = str(value or "").strip().lower().replace("_", "").replace(" ", "")
    if text in ("poweredoff", "off", "stopped"):
        return "off"
    if text in ("poweredon", "on", "running"):
        return "on"
    if text in ("suspended", "paused"):
        return "suspended"
    return text


def parse_facts(text: str, *, kind: str = "") -> Dict[str, Any]:
    """Parse known formats into facts. Unknown text yields ``{}`` (predicates → unknown)."""
    facts: Dict[str, Any] = {}
    body = text or ""

    # VMX key = "value" lines (also covers esxcli/govc printed configs).
    featmask = 0
    for line in body.splitlines():
        m = _KV_RE.match(line)
        if not m:
            continue
        key, value = m.group(1), m.group(2)
        if key.startswith("featMask.vm.cpuid"):
            featmask += 1
            continue
        if key in ("vpmc.enable", "vm.vpmc.enable"):  # health: allow HX011 -- fail-closed guard must never raise on the tool-call hot path
            facts["vm.vpmc.enable"] = value.upper()
        elif key in ("powerState", "vm.power"):
            facts["vm.power"] = _norm_power(value)
        elif key in ("displayName", "vm.name"):
            facts["vm.name"] = value
        elif key in ("toolsStatus", "vm.tools.running"):
            facts["vm.tools.running"] = str(value).lower() in ("toolsok", "true", "running")
    if featmask:
        facts["vmx.featMask.count"] = featmask

    m = _EVC_MODE_RE.search(body)
    if m:
        facts["evc.mode"] = m.group(1)
        facts["evc.enabled"] = m.group(1).lower() not in ("", "disabled", "none", "0")
    else:
        m = _EVC_RE.search(body)
        if m:
            mode = m.group(1)
            facts["evc.mode"] = mode
            facts["evc.enabled"] = mode.lower() not in ("disabled", "none")

    m = _POWER_RE.search(body)
    if m:
        facts["vm.power"] = _norm_power(m.group(1))

    if re.search(r"\bactive \(running\)|\bis-active\b.*\bactive\b", body):
        facts["unit.active"] = True
    if re.search(r"\binactive|failed|dead\b", body) and "unit.active" not in facts:
        facts["unit.active"] = False

    # ``unit.exists`` is a precondition of the service reconciler, so it has to be
    # observable or no service action could ever be approved. A loaded/known unit (the
    # systemctl status header, is-enabled, cat, or a *.service UNIT FILE row) proves it
    # exists; "could not be found" / "not-found" proves it does not.
    if re.search(r"Loaded:\s+(loaded|masked|error)|\bis-enabled\b.*\b(enabled|disabled|static)\b"
                 r"|\bsystemctl cat\b|\.service\s+(enabled|disabled|static|masked)\b"
                 r"|(?:^|\n)\s*(enabled|disabled|static|masked)\s*(?=$|\n)", body):
        facts["unit.exists"] = True
    if re.search(r"could not be found|Unit \S+ not found|\bnot-found\b", body):
        facts["unit.exists"] = False

    # The CLI's own gateway (Windows and the CLI install have no systemd unit). The status
    # verb is the only observation its control verbs can bind to, so its output has to yield
    # the same unit.* facts the service predicates use — otherwise the guard demands an
    # observation the target can never supply and every gateway control call is dead.
    if re.search(r"Gateway process running|Scheduled Task registered", body):
        facts["unit.exists"] = True
    if re.search(r"Gateway process running|[Gg]ateway process is running", body):
        facts["unit.active"] = True
    elif re.search(r"No gateway process detected|Gateway process not running", body):
        facts["unit.active"] = False

    return facts


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class ObservationStore:
    """Per-process store of read-only observations, keyed by target signature."""

    def __init__(self, ttl_overrides: Optional[Dict[str, float]] = None) -> None:
        self._lock = threading.Lock()
        self._obs: List[Observation] = []
        self._seq = 0
        self._ttl = {**DEFAULT_TTL, **(ttl_overrides or {})}

    # -- write -------------------------------------------------------------
    def record(self, target: Dict[str, Any], raw: str, *, source: str = "read",
               ttl_class: str = "config") -> Observation:
        from agent.memory.provenance import fingerprint

        with self._lock:
            self._seq += 1
            obs_id = f"obs#{self._seq}"
        facts = parse_facts(raw, kind=str(target.get("kind") or ""))
        if ttl_class == "config" and ("vm.power" in facts and len(facts) <= 2):
            ttl_class = "power"
        observation = Observation(
            obs_id=obs_id, target=dict(target or {}), facts=facts, raw=(raw or "")[:20000],
            source=source, observed_at=now(), content_hash=fingerprint(raw or ""),
            ttl_class=ttl_class,
        )
        with self._lock:
            self._obs.append(observation)
            if len(self._obs) > 2000:
                self._obs = self._obs[-1500:]
        return observation

    # -- read --------------------------------------------------------------
    def latest(self, target: Dict[str, Any], *, ttl: Optional[float] = None) -> Optional[Observation]:
        with self._lock:
            candidates = [o for o in self._obs if _targets_match(o.target, target)]
        for obs in reversed(candidates):
            if obs.fresh(self._ttl.get(obs.ttl_class, ttl)):
                return obs
        return None

    def facts(self, target: Dict[str, Any]) -> Dict[str, Any]:
        obs = self.latest(target)
        return dict(obs.facts) if obs else {}

    def all_facts(self) -> Dict[str, Any]:
        """Union of fresh facts across every observed target (used by self-test/tests)."""
        merged: Dict[str, Any] = {}
        with self._lock:
            for obs in self._obs:
                if obs.fresh(self._ttl.get(obs.ttl_class)):
                    merged.update(obs.facts)
        return merged

    def clear(self) -> None:
        with self._lock:
            self._obs.clear()

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [o.to_dict() for o in self._obs[-200:]]


def _signature(target: Dict[str, Any]) -> str:
    if not target:
        return "?"
    parts = []
    for key in ("host", "path", "vm", "unit", "kind", "name"):
        value = target.get(key)
        if value:
            parts.append(f"{key}={value}")
    return "|".join(parts) or "?"


_IDENTITY_KEYS = ("path", "vm", "unit", "name", "host")


def _targets_match(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Two targets refer to the same thing when a shared identifier agrees and none conflicts."""
    if not a or not b:
        return False
    shared = False
    for key in _IDENTITY_KEYS:
        left, right = a.get(key), b.get(key)
        if left and right:
            if str(left).lower() != str(right).lower():
                return False  # explicitly different path/vm/host
            shared = True
    return shared


STORE = ObservationStore()


def record_observation(target: Dict[str, Any], raw: str, *, source: str = "read",
                       ttl_class: str = "config") -> Observation:
    return STORE.record(target, raw, source=source, ttl_class=ttl_class)


def latest_observation(target: Dict[str, Any]) -> Optional[Observation]:
    return STORE.latest(target)
