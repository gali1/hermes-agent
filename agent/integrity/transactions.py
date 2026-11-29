"""Transactions: capture, apply, read back, verify, roll back.

"Exit code 0" is not success (I-7).  A change is only complete when the target has
been read back and its postconditions hold.  If they do not, the pre-state is
restored, the restore is itself read back and verified (I-8), and the
``(card, target, change)`` triple is poisoned for the rest of the task so it cannot
be retried blindly (I-9).
"""

from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from agent.memory.provenance import fingerprint
from agent.integrity import healing, observations, procedures
from agent.integrity.ledger import get_ledger

logger = logging.getLogger(__name__)

CommandRunner = Callable[[str], "tuple[int, str]"]

_POISONED: set[str] = set()


def _triple_key(card_id: str, target: Dict[str, Any], change: Dict[str, Any]) -> str:
    return "|".join([
        card_id or "-",
        str(target.get("host") or target.get("path") or target.get("vm") or "-"),
        str(change.get("op") or "-") + ":" + str(change.get("key") or change.get("pattern") or "-"),
    ])


def is_poisoned(card_id: str, target: Dict[str, Any], change: Dict[str, Any]) -> bool:
    return _triple_key(card_id, target, change) in _POISONED


def mark_poisoned(card_id: str, target: Dict[str, Any], change: Dict[str, Any]) -> str:
    key = _triple_key(card_id, target, change)
    _POISONED.add(key)
    return key


def clear_poison() -> None:
    _POISONED.clear()


def default_runner(command: str, timeout: float = 60.0) -> "tuple[int, str]":
    """Local shell runner. Tests inject their own; remote work uses the fake shim."""
    try:
        completed = subprocess.run(command, shell=True, capture_output=True, text=True, encoding="utf-8-sig", errors="replace",
                                   timeout=timeout)
        return completed.returncode, (completed.stdout or "") + (completed.stderr or "")
    except Exception as exc:  # never let a runner failure look like success  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
        return 127, str(exc)


@dataclass
class TransactionResult:
    ok: bool
    txid: str
    card_id: str
    status: str
    pre_hash: str = ""
    post_hash: str = ""
    detail: str = ""
    rolled_back: bool = False
    rollback_verified: bool = False
    postchecks: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok, "txid": self.txid, "card_id": self.card_id,
            "status": self.status, "pre_hash": self.pre_hash, "post_hash": self.post_hash,
            "detail": self.detail, "rolled_back": self.rolled_back,
            "rollback_verified": self.rollback_verified, "postchecks": self.postchecks,
        }


class Transaction:
    """One guarded change against one target."""

    def __init__(self, card: procedures.ProcedureCard, target: Dict[str, Any],
                 change: Dict[str, Any], runner: Optional[CommandRunner] = None) -> None:
        self.card = card
        self.target = dict(target or {})
        self.change = dict(change or {})
        self.runner = runner or default_runner
        self.txid = "tx-" + fingerprint(f"{card.id}|{time.time()}|{self.target}")
        self.pre_text = ""
        self.pre_hash = ""

    # -- steps -------------------------------------------------------------
    def capture(self, read_command: str) -> "tuple[int, str]":
        rc, out = self.runner(read_command)
        if rc != 0 or not out.strip():
            raise RuntimeError(f"pre-state capture failed (rc={rc})")
        self.pre_text = out
        self.pre_hash = fingerprint(out)
        observations.STORE.record(self.target, out, source="transaction:capture")
        return rc, out

    def toctou_check(self, read_command: str) -> bool:
        """The target must not have changed between the decision and the apply."""
        rc, out = self.runner(read_command)
        if rc != 0:
            return False
        return fingerprint(out) == self.pre_hash

    def apply(self, command: str) -> "tuple[int, str]":
        return self.runner(command)

    def verify(self, read_command: str) -> "tuple[int, str]":
        rc, out = self.runner(read_command)
        observations.STORE.record(self.target, out, source="transaction:verify")
        return rc, out

    def evaluate_postconditions(self, text: str) -> "tuple[bool, List[Dict[str, Any]]]":
        facts = observations.parse_facts(text)
        results = []
        ok = True
        for expression in self.card.postconditions:
            result = procedures.evaluate_predicate(expression, facts)
            ok = ok and result.value is True
            results.append({"expression": expression, "value": result.value,
                            "detail": result.detail})
        return ok, results

    # -- orchestration -----------------------------------------------------
    def run(self, *, read_command: str, apply_command: str, verify_command: str,
            rollback_command: str = "", skip_toctou: bool = False) -> TransactionResult:
        ledger = get_ledger()
        if is_poisoned(self.card.id, self.target, self.change):
            return TransactionResult(False, self.txid, self.card.id, "poisoned",
                                     detail="this change already failed its postconditions")

        try:
            self.capture(read_command)
        except Exception as exc:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
            ledger.record_transaction({"txid": self.txid, "card": self.card.id,
                                       "target": self.target, "status": "capture_failed",
                                       "detail": str(exc)})
            return TransactionResult(False, self.txid, self.card.id, "capture_failed",
                                     detail=str(exc))

        if not skip_toctou and not self.toctou_check(read_command):
            ledger.record_transaction({"txid": self.txid, "card": self.card.id,
                                       "target": self.target, "pre_hash": self.pre_hash,
                                       "status": "toctou_abort",
                                       "detail": "target changed between check and use"})
            return TransactionResult(False, self.txid, self.card.id, "toctou_abort",
                                     pre_hash=self.pre_hash,
                                     detail="target changed between check and use")

        rc, out = self.apply(apply_command)
        if rc != 0:
            detail = f"apply failed rc={rc}: {out.strip()[:400]}"
            ledger.record_transaction({"txid": self.txid, "card": self.card.id,
                                       "target": self.target, "pre_hash": self.pre_hash,
                                       "status": "apply_failed", "detail": detail})
            return TransactionResult(False, self.txid, self.card.id, "apply_failed",
                                     pre_hash=self.pre_hash, detail=detail)

        _vrc, verify_out = self.verify(verify_command)
        ok, postchecks = self.evaluate_postconditions(verify_out)
        post_hash = fingerprint(verify_out)

        if ok:
            ledger.record_transaction({"txid": self.txid, "card": self.card.id,
                                       "target": self.target, "pre_hash": self.pre_hash,
                                       "post_hash": post_hash, "status": "verified",
                                       "detail": "postconditions satisfied"})
            return TransactionResult(True, self.txid, self.card.id, "verified",
                                     pre_hash=self.pre_hash, post_hash=post_hash,
                                     postchecks=postchecks)

        # Postcondition failure → contain, roll back, verify the rollback.
        key = mark_poisoned(self.card.id, self.target, self.change)
        healing.record_incident("postcondition_failed", self.target,
                                f"{self.card.id}: {postchecks}")
        rolled_back = False
        rollback_verified = False
        if rollback_command:
            attempts = healing.recovery_attempts(self.target)
            if attempts < healing.MAX_ATTEMPTS:
                healing.begin_recovery(self.target)
                rrc, rout = self.runner(rollback_command)
                rolled_back = rrc == 0
                if rolled_back:
                    _rrc, rollback_text = self.verify(read_command)
                    rollback_verified = fingerprint(rollback_text) == self.pre_hash
                healing.record_recovery(self.target, rolled_back and rollback_verified,
                                        f"rc={rrc} {rout.strip()[:200]}")
            else:
                healing.record_recovery(self.target, False, "attempt budget exhausted")

        status = "rolled_back" if rollback_verified else "postcondition_failed"
        ledger.record_transaction({"txid": self.txid, "card": self.card.id,
                                   "target": self.target, "pre_hash": self.pre_hash,
                                   "post_hash": post_hash, "status": status,
                                   "detail": f"postconditions failed; poisoned={key}"})
        return TransactionResult(False, self.txid, self.card.id, status,
                                 pre_hash=self.pre_hash, post_hash=post_hash,
                                 detail="postconditions not satisfied",
                                 rolled_back=rolled_back, rollback_verified=rollback_verified,
                                 postchecks=postchecks)
