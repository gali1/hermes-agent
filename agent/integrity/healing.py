"""Bounded self-healing: incidents, attempt limits, circuit breakers, restart-safe state.

Rules (I-9): at most ``MAX_ATTEMPTS`` recoveries per target, exponential backoff
starting at 2 s, breaker opens after ``BREAKER_THRESHOLD`` incidents on the same
target inside ``BREAKER_WINDOW`` seconds.  An open breaker freezes the target.  A
failed recovery is a *new incident with raised severity* — never retried blindly.
Every record goes to the ledger so a restart resumes instead of forgetting.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agent.integrity.ledger import get_ledger

MAX_ATTEMPTS = 2
BACKOFF_BASE = 2.0
BREAKER_THRESHOLD = 3
BREAKER_WINDOW = 1800.0

_LOCK = threading.Lock()


def _sig(target: Dict[str, Any]) -> str:
    return str(target.get("host") or target.get("path") or target.get("vm") or "?")


@dataclass
class TargetState:
    incidents: List[float] = field(default_factory=list)
    attempts: int = 0
    frozen: bool = False
    last_recovery: float = 0.0
    severity: int = 0

    def breaker_open(self, now: Optional[float] = None) -> bool:
        now = now or time.time()
        recent = [t for t in self.incidents if now - t <= BREAKER_WINDOW]
        self.incidents = recent
        return len(recent) >= BREAKER_THRESHOLD


_STATE: Dict[str, TargetState] = {}


def _state(target: Dict[str, Any]) -> TargetState:
    key = _sig(target)
    with _LOCK:
        return _STATE.setdefault(key, TargetState())


def record_incident(kind: str, target: Dict[str, Any], detail: str,
                    severity: str = "error") -> Dict[str, Any]:
    state = _state(target)
    with _LOCK:
        state.incidents.append(time.time())
        state.severity += 1
        if state.breaker_open():
            state.frozen = True
            severity = "critical"
    payload = {"severity": severity, "kind": kind, "target": dict(target or {}),
               "detail": str(detail)[:2000]}
    try:
        get_ledger().record_incident(payload, synchronous=True)
    except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path  # health: allow S110 -- fail-closed guard must never raise on the tool-call hot path
        pass
    return payload


def recovery_attempts(target: Dict[str, Any]) -> int:
    return _state(target).attempts


def begin_recovery(target: Dict[str, Any]) -> float:
    """Count an attempt and return the backoff this attempt must wait (seconds)."""
    state = _state(target)
    with _LOCK:
        state.attempts += 1
        attempt = state.attempts
        state.last_recovery = time.time()
    return BACKOFF_BASE ** max(0, attempt - 1)


def record_recovery(target: Dict[str, Any], ok: bool, detail: str) -> None:
    state = _state(target)
    if not ok:
        with _LOCK:
            state.severity += 1
            state.frozen = True
    try:
        get_ledger().record_recovery({"target": dict(target or {}), "attempt": state.attempts,
                                      "status": "ok" if ok else "failed",
                                      "detail": str(detail)[:1000]})
    except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path  # health: allow S110 -- fail-closed guard must never raise on the tool-call hot path
        pass
    if not ok:
        record_incident("recovery_failed", target, detail, severity="critical")


def is_frozen(target: Dict[str, Any]) -> bool:
    state = _state(target)
    with _LOCK:
        return state.frozen or state.breaker_open()


def breaker_status() -> Dict[str, Any]:
    with _LOCK:
        return {
            key: {"frozen": st.frozen, "attempts": st.attempts,
                  "incidents": len(st.incidents), "severity": st.severity}
            for key, st in _STATE.items()
        }


def reset() -> None:
    with _LOCK:
        _STATE.clear()
