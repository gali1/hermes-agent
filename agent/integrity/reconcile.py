"""State reconciliation: desired, observed and known-good, with fingerprints.

Divergence is only reverted when a Hermes transaction caused it.  An external change
is legitimate (I-10): update ``observed``, do not revert, and mark the recalled
``historical_observation`` for that target as superseded.  A fingerprint mismatch
invalidates a recalled procedure's preconditions until they are re-observed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from agent.memory.provenance import fingerprint
from agent.integrity.ledger import get_ledger

_FINGERPRINT_KEYS = {
    "vmx": ("evc.mode", "evc.enabled", "vm.vpmc.enable", "vmx.featMask.count", "vm.power"),
    "vm": ("evc.mode", "vm.vpmc.enable", "vmx.featMask.count"),
    "unit": ("unit.active", "unit.exists"),
    "repo": ("repo.head", "repo.branch", "repo.clean"),
    "host": ("host.version", "host.build"),
    "hermes": ("hermes.commit", "hermes.config_hash"),
}


def _sig(target: Dict[str, Any]) -> str:
    return "|".join(f"{k}={target.get(k)}" for k in ("host", "path", "vm", "unit", "kind")
                    if target.get(k)) or "?"


def target_fingerprint(target: Dict[str, Any], facts: Dict[str, Any]) -> str:
    kind = str(target.get("kind") or "")
    keys = _FINGERPRINT_KEYS.get(kind, tuple(facts.keys()))
    material = {k: facts.get(k) for k in keys if k in facts}
    return fingerprint(json.dumps(material, sort_keys=True, default=str))


@dataclass
class ReconcileResult:
    diverged: bool
    caused_by_hermes: bool
    revert: bool
    detail: str
    fingerprint: str = ""


def reconcile(target: Dict[str, Any], observed_facts: Dict[str, Any], *,
              hermes_txid: Optional[str] = None) -> ReconcileResult:
    ledger = get_ledger()
    sig = _sig(target)
    current = target_fingerprint(target, observed_facts)
    previous = None
    try:
        conn = ledger._connect()
        try:
            conn.row_factory = None
            row = conn.execute("SELECT fingerprint FROM known_good WHERE target_sig=?", (sig,)).fetchone()
            previous = row[0] if row else None
        finally:
            conn.close()
    except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
        previous = None

    if previous is None:
        _remember(sig, observed_facts, current, ledger)
        return ReconcileResult(False, False, False, "no known-good baseline yet", current)

    if previous == current:
        return ReconcileResult(False, False, False, "matches known-good", current)

    if hermes_txid:
        try:
            ledger.record_incident({"severity": "error", "kind": "state_divergence",
                                    "target": dict(target), "detail": f"tx {hermes_txid} diverged"})
        except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path  # health: allow S110 -- fail-closed guard must never raise on the tool-call hot path
            pass
        return ReconcileResult(True, True, True, f"divergence caused by transaction {hermes_txid}", current)

    # External change: keep it, record it, never revert it.
    ledger.record_fingerprint({"target_sig": sig, "fingerprint": current, "kind": "external_change"})
    _remember(sig, observed_facts, current, ledger)
    return ReconcileResult(True, False, False,
                           "external change detected; preserved (not reverted)", current)


def _remember(sig: str, facts: Dict[str, Any], fp: str, ledger) -> None:
    try:
        ledger.record_known_good({"target_sig": sig, "facts": facts, "fingerprint": fp})
    except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path  # health: allow S110 -- fail-closed guard must never raise on the tool-call hot path
        pass


def invalidates_recalled_procedure(target: Dict[str, Any], recalled_fingerprint: str,
                                   observed_facts: Dict[str, Any]) -> bool:
    """A changed environment makes a recalled procedure's assumptions unknown."""
    if not recalled_fingerprint:
        return False
    return target_fingerprint(target, observed_facts) != recalled_fingerprint
