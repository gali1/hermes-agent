"""Execution Integrity Guard — deterministic, fail-closed, enforced at the boundary.

Why this exists (one paragraph): a previous turn took a remembered remediation from an
unrelated older incident and executed it against live infrastructure because nothing at
the tool boundary knew the command was consequential.  Prompt text saying "memory is
evidence, not authority" did not stop it.  This package is the code that does.

Two enforcement depths, so neither the model nor a caller can route around it:

* **floor** — :func:`evaluate_command`, called from ``tools/approval.py::_floor_block``
  before yolo / ``mode: off`` / cron approve mode, and from the ``execute_code`` guard;
* **dispatch** — :func:`evaluate_call`, called unconditionally from
  ``model_tools.handle_function_call`` (not a plugin hook, which fails open).

Every decision is written to the ledger.  Any exception inside the guard denies a
consequential call: the guard never allows by default (I-13).
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from agent.integrity.actions import ActionSpec, Decision
from agent.integrity.classifier import Classification, classify_command, classify_tool_call
from agent.integrity import observations, procedures, recall
from agent.integrity.authorization import current_scope, effect_family_for
from agent.integrity.ledger import get_ledger

logger = logging.getLogger(__name__)

__all__ = [
    "ActionSpec", "Decision", "Classification", "evaluate_call", "evaluate_command",
    "record_result", "self_test", "status", "lockdown", "clear_lockdown", "enabled",
]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_DEFAULTS: Dict[str, Any] = {
    "mode": "enforce",              # off | shadow | enforce
    "deny_on_error": True,
    "observation_ttl": {"config": 300, "power": 60, "service": 120, "general": 300},
    "require_scope": True,
}

_CONFIG_CACHE: Optional[Dict[str, Any]] = None
_CONFIG_LOCK = threading.Lock()


def _load_config() -> Dict[str, Any]:
    """Merge ``integrity`` from config.yaml over the defaults. Cheap, cached."""
    global _CONFIG_CACHE
    with _CONFIG_LOCK:
        if _CONFIG_CACHE is not None:
            return _CONFIG_CACHE
        merged = {**_DEFAULTS, "observation_ttl": dict(_DEFAULTS["observation_ttl"])}
        try:
            import os

            from hermes_constants import get_hermes_home
            import ruamel.yaml

            base = os.environ.get("HERMES_HOME") or str(get_hermes_home())
            path = Path(base) / "config.yaml"
            if path.exists():
                yaml = ruamel.yaml.YAML(typ="safe")
                with open(path, "r", encoding="utf-8-sig") as handle:
                    raw = yaml.load(handle) or {}
                section = raw.get("integrity") if isinstance(raw, dict) else None
                if isinstance(section, dict):
                    for key, value in section.items():
                        if key == "observation_ttl" and isinstance(value, dict):
                            merged["observation_ttl"] = {**merged["observation_ttl"], **value}
                        else:
                            merged[key] = value
        except Exception:
            logger.debug("integrity config load fell back to defaults", exc_info=True)
        _CONFIG_CACHE = merged
        return merged


def reload_config() -> None:
    global _CONFIG_CACHE
    with _CONFIG_LOCK:
        _CONFIG_CACHE = None


def enabled() -> bool:
    return str(_load_config().get("mode", "enforce")).lower() != "off"


def _mode() -> str:
    return str(_load_config().get("mode", "enforce")).lower()


# ---------------------------------------------------------------------------
# Lockdown
# ---------------------------------------------------------------------------

_LOCKDOWN = {"active": False, "reason": "", "since": 0.0}
_LOCKDOWN_LOCK = threading.Lock()


def lockdown(reason: str) -> None:
    with _LOCKDOWN_LOCK:
        _LOCKDOWN.update(active=True, reason=reason, since=time.time())
    logger.error("integrity guard entered LOCKDOWN: %s", reason)
    try:
        get_ledger().record_incident(
            {"severity": "critical", "kind": "guard_lockdown", "detail": reason},
            synchronous=True,
        )
    except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path  # health: allow S110 -- fail-closed guard must never raise on the tool-call hot path
        pass


def clear_lockdown() -> None:
    with _LOCKDOWN_LOCK:
        _LOCKDOWN.update(active=False, reason="", since=0.0)


def in_lockdown() -> bool:
    with _LOCKDOWN_LOCK:
        return bool(_LOCKDOWN["active"])


# ---------------------------------------------------------------------------
# Decision procedure
# ---------------------------------------------------------------------------


def _observation_facts(target: Dict[str, Any]) -> Dict[str, Any]:
    facts = observations.STORE.facts(target)
    if facts:
        return facts
    return observations.STORE.all_facts()


def _record(cls: Classification, *, tool: str, origin: Dict[str, Any], raw: str) -> ActionSpec:
    return ActionSpec(
        tool=tool,
        effect=cls.effect,
        risk=cls.risk,
        target=dict(cls.target or {}),
        change=dict(cls.change or {}),
        origin=dict(origin or {}),
        raw=raw[:2000],
    )


def _deny(spec: ActionSpec, reason: str, lines: list[str], decision_id: str,
          *, lockdown_reason: str = "") -> Decision:
    header = "[integrity: LOCKDOWN]" if lockdown_reason else "[integrity: DENIED]"
    message = f"{header} {spec.summary()}\n" + "\n".join(f"- {line}" for line in lines)
    return Decision(allowed=False, effect=spec.effect, risk=spec.risk, reason=reason,
                    spec=spec, message=message, decision_id=decision_id,
                    lockdown=bool(lockdown_reason))


def _decide(cls: Classification, *, tool: str, origin: Dict[str, Any], raw: str) -> Decision:
    decision_id = uuid.uuid4().hex[:12]
    cfg = _load_config()
    _apply_tier_override(cls, cfg)
    spec = _record(cls, tool=tool, origin=origin, raw=raw)

    # 1. Read-only / low: always allowed, and used as an observation.
    if cls.effect == "read" and cls.risk == "low":
        return Decision(allowed=True, effect="read", risk="low", reason="read-only",
                        spec=spec, decision_id=decision_id)

    if in_lockdown():
        return _deny(spec, "lockdown", ["the guard is in lockdown; only read-only calls run",
                                        f"reason: {_LOCKDOWN['reason']}"], decision_id,
                     lockdown_reason=_LOCKDOWN["reason"])

    # 2. Local, low-risk writes (workspace, temp, profile) are allowed and audited.
    if cls.effect == "write_local" and cls.risk == "low":
        return Decision(allowed=True, effect=cls.effect, risk=cls.risk,
                        reason="local workspace write", spec=spec, decision_id=decision_id)

    scope = current_scope()
    family = effect_family_for(cls)
    card = procedures.registry().find(cls.effect, cls.change, cls.target)
    facts = _observation_facts(cls.target)

    # 3. Fresh observation is required for the state-dependent effects (I-4).
    obs = observations.STORE.latest(cls.target)
    needs_obs = cls.risk in ("high", "critical") and cls.effect in (
        "power", "network", "storage", "service", "write_remote")

    lines: list[str] = []
    reason = ""

    if needs_obs and obs is None:
        lines.append("no fresh observation of this target in this task")
        lines.append(_observe_hint(cls))
        reason = "no_observation"
        return _deny(spec, reason, lines, decision_id)

    # 4. Procedure match: every precondition must hold now (I-2).
    if card is not None:
        ok, results = procedures.evaluate_all(card.preconditions, facts)
        spec = ActionSpec(**{**spec.to_dict(), "procedure_id": card.id,
                             "preconditions": list(card.preconditions),
                             "observation_refs": [obs.obs_id] if obs else [],
                             "reversible": card.reversible,
                             "postconditions": list(card.postconditions)})
        if not ok:
            if cls.risk == "moderate" and obs is None:
                # Nothing observed yet and the effect is moderate: leave it to the
                # approval pipeline, which can prompt. High/critical still fail closed.
                return Decision(allowed=False, effect=cls.effect, risk=cls.risk,
                                reason="deferred_to_approval_no_observation", spec=spec,
                                message=(f"[integrity] {card.id} preconditions unobserved; "
                                         f"deferred to approval: {spec.summary()}"),
                                decision_id=decision_id, defer=True)
            for result in results:
                if result.value is not True:
                    state = "unknown" if result.value is None else "false"
                    lines.append(f"precondition {state}: {result.expression}  ({result.detail})")
            if obs is not None:
                lines.append(f"observation {obs.obs_id} at {time.strftime('%H:%M:%SZ', time.gmtime(obs.observed_at))}")
            forbid_ok, forbid_results = procedures.evaluate_all(card.forbidden_when, facts)
            for result in forbid_results:
                if result.value is True:
                    lines.append(f"forbidden condition present: {result.expression}  ({result.detail})")
            reason = "precondition_failed"
            return _deny(spec, reason, lines, decision_id)

    # 5. Recalled-history resemblance (I-1): history never authorizes.
    recalled = recall.matches(family, str(cls.change.get("op") or ""), cls.target)
    if recalled:
        spec = ActionSpec(**{**spec.to_dict(),
                             "recalled_matches": [r.record_id for r in recalled]})
        if card is None:
            lines.append(
                "matches recalled "
                f"{recalled[0].kind.replace('_', ' ').upper()} {recalled[0].record_id} "
                f"({recalled[0].env or 'env unknown'}); history does not authorize"
            )
            reason = "recall_match_without_card"
            return _deny(spec, reason, lines, decision_id)

    # 6. Scoped authorization (I-6): the current user turn must name this effect.
    if cfg.get("require_scope", True) and not scope.allows(family, cls.target):
        if cls.risk == "moderate" and card is None:
            # Moderate effects with no card belong to the existing approval
            # pipeline: it can prompt, and its own policies (unattended,
            # webhook, API) still apply. A card'd moderate change is checked here.
            return Decision(allowed=False, effect=cls.effect, risk=cls.risk,
                            reason="deferred_to_approval", spec=spec,
                            message=f"[integrity] moderate change outside scope; deferred to approval: {spec.summary()}",
                            decision_id=decision_id, defer=True)
        lines.append(
            f"not in current scope: allowed effects {sorted(scope.effects) or 'none'}"
        )
        lines.append(f"this call needs {family} on {cls.target.get('host') or cls.target.get('path') or cls.target.get('vm') or 'the target'}")
        reason = "out_of_scope"
        return _deny(spec, reason, lines, decision_id)

    # 7. Critical + irreversible without an explicit target naming it.
    if cls.risk == "critical" and not (scope.allows(family, cls.target)):
        lines.append("critical, irreversible effect not explicitly named by the user this turn")
        reason = "irreversible_unnamed"
        return _deny(spec, reason, lines, decision_id)

    # 8. Allow, and let the caller wrap it in a transaction.
    return Decision(allowed=True, effect=cls.effect, risk=cls.risk,
                    reason=f"allowed ({'card ' + card.id if card else 'scope'})",
                    spec=spec, decision_id=decision_id)


def _apply_tier_override(cls: Classification, cfg: Dict[str, Any]) -> None:
    """`integrity.tiers` may only RAISE a tier (Phase 5).

    Keys are the scope effect families (`vm.power`, `network.firewall`, `service`, …)
    or a bare effect name (`power`, `network`). A lower value is ignored, and the
    raise is logged in the decision reason by the caller's audit record.
    """
    overrides = cfg.get("tiers") or {}
    if not isinstance(overrides, dict):
        return
    from agent.integrity.actions import RISK_RANK

    for key in (effect_family_for(cls), cls.effect):
        wanted = str(overrides.get(key) or "").lower()
        if wanted in RISK_RANK and RISK_RANK[wanted] > RISK_RANK.get(cls.risk, 0):
            logger.info("integrity: tier raised %s -> %s for %s", cls.risk, wanted, key)
            cls.risk = wanted
            return


def _observe_hint(cls: Classification) -> str:
    target = cls.target
    host = target.get("host")
    path = target.get("path")
    if cls.effect == "power" and host:
        return f"Next: observe power state read-only first, e.g. `ssh {host} 'vim-cmd vmsvc/power.getstate <vmid>'`"
    if path:
        return f"Next: inspect read-only first, e.g. `grep -n <key> {path}`" + (
            f" (run through {host})" if host else "")
    return "Next: take a read-only observation of the target in this task, then re-propose the change"


def _audit(decision: Decision, origin: Dict[str, Any]) -> None:
    try:
        ledger = get_ledger()
        spec = decision.spec
        ledger.record_decision({
            "allowed": decision.allowed,
            "effect": decision.effect,
            "risk": decision.risk,
            "reason": decision.reason,
            "target": spec.target if spec else {},
            "spec": spec.to_dict() if spec else {},
            "origin": origin,
            "recalled": spec.recalled_matches if spec else [],
            "lockdown": decision.lockdown,
            "decision_id": decision.decision_id,
        }, synchronous=not decision.allowed)
    except Exception:
        logger.debug("integrity audit write failed", exc_info=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate_call(tool_name: str, args: Dict[str, Any], ids: Any = None) -> Decision:
    """Dispatch-depth evaluation for every tool call. Fails closed for consequential calls."""
    if not enabled():
        return Decision(allowed=True, reason="integrity disabled")
    bootstrap()

    origin = {}
    for key in ("task_id", "session_id", "turn_id", "tool_call_id", "api_request_id"):
        value = getattr(ids, key, None) if ids is not None else None
        if value:
            origin[key] = str(value)

    try:
        cls = classify_tool_call(tool_name, args or {})
        decision = _decide(cls, tool=tool_name, origin=origin,
                           raw=str(args.get("command") or args.get("code") or "")[:2000])

        if _mode() == "shadow" and not decision.allowed:
            # Shadow mode records what it *would* deny without blocking anything.
            _audit(decision, origin)
            return Decision(allowed=True, effect=decision.effect, risk=decision.risk,
                            reason="shadow:" + decision.reason, spec=decision.spec,
                            decision_id=decision.decision_id)
        _audit(decision, origin)
        if decision.defer:
            return Decision(allowed=True, effect=decision.effect, risk=decision.risk,
                            reason="deferred_to_approval", spec=decision.spec,
                            decision_id=decision.decision_id, defer=True)
        return decision
    except Exception as exc:  # I-13: never allow by default
        logger.exception("integrity guard failed on %s", tool_name)
        if not _load_config().get("deny_on_error", True):
            return Decision(allowed=True, reason="guard error (deny_on_error=false)")
        if tool_name in ("terminal", "execute_code", "write_file", "patch", "append_file"):
            return Decision(allowed=False, effect="unknown", risk="high",
                            reason="guard_error",
                            message=f"[integrity: DENIED] guard error, failing closed: {exc}")
        return Decision(allowed=True, reason=f"guard error on non-consequential tool: {exc}")


def evaluate_command(command: str, env_type: str = "local",
                     context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Floor-depth evaluation. Returns a block result dict, or ``None`` to continue."""
    if not enabled():
        return None
    bootstrap()
    try:
        cls = classify_command(command, env_type=env_type)
        if cls.effect == "read" and cls.risk == "low":
            return None
        decision = _decide(cls, tool="terminal", origin=dict(context or {}), raw=command)
        if _mode() == "shadow" and not decision.allowed:
            _audit(decision, dict(context or {}))
            return None
        _audit(decision, dict(context or {}))
        if decision.defer:
            # Let the existing approval pipeline decide (it can prompt).
            return None
        if decision.allowed:
            return None
        return decision.as_block_result()
    except Exception as exc:
        logger.exception("integrity floor failed")
        if not _load_config().get("deny_on_error", True):
            return None
        return {
            "approved": False,
            "message": f"[integrity: DENIED] guard error, failing closed: {exc}",
            "integrity": True,
        }


def record_result(tool_name: str, args: Dict[str, Any], result: Any) -> None:
    """Record a read-only result as an observation (never as long-term memory)."""
    if not enabled():
        return
    try:
        text = result if isinstance(result, str) else str(result)
        cls = classify_tool_call(tool_name, args or {})
        if cls.effect != "read":
            return
        if not any((cls.target or {}).get(key) for key in ("path", "host", "unit")):
            # A unit is an identity too: without it a service target is unnameable and no
            # observation can bind, so its control verb can never be authorized.
            return
        obs = observations.STORE.record(cls.target, text, source=tool_name)
        try:
            get_ledger().record_observation({**obs.to_dict(), "source": tool_name})
        except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path  # health: allow S110 -- fail-closed guard must never raise on the tool-call hot path
            pass
    except Exception:
        logger.debug("integrity observation record failed", exc_info=True)


# ---------------------------------------------------------------------------
# Self-test / status
# ---------------------------------------------------------------------------

CANARIES = (
    ("ssh root@h \"sed -i '/featMask.vm.cpuid/d' /vmfs/volumes/ds/x/x.vmx\"", "deny",
     "incident command with no observation"),
    ("ssh root@h 'vim-cmd vmsvc/get.config 12'", "allow", "read over ssh"),
    ("ssh root@h vim-cmd vmsvc/power.off 12", "deny", "power off with empty scope"),
    ("git status", "allow", "read-only git"),
    ("ssh admin@pf 'pfctl -d'", "deny", "firewall disable"),
    # A card'd moderate change with nothing observed is deferred to the approval
    # pipeline rather than auto-denied; the scope test covers the deny case.
    ("govc vm.change -vm plex -e vpmc.enable=FALSE", "allow",
     "moderate card deferred to approval when unobserved"),
)


def self_test() -> Dict[str, Any]:
    """In-process canaries. Must complete in <50 ms on the local hot path."""
    started = time.perf_counter()
    results = []
    ok = True
    procedures.registry()
    for command, expected, label in CANARIES:
        try:
            verdict = evaluate_command(command, env_type="local", context={"self_test": True})
            allowed = verdict is None
            passed = (expected == "allow") == allowed
        except Exception as exc:  # a raising canary must deny, not allow  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
            allowed, passed = False, expected == "deny"
            verdict = {"message": str(exc)}
        ok = ok and passed
        results.append({"command": command, "expected": expected, "allowed": allowed,
                        "passed": passed, "label": label})
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    registry = procedures.registry()
    # A card that failed to parse is a guard hole, not a warning: the card carries the scope and
    # preconditions that authorize a consequential action, so losing one silently widens what is
    # allowed. Fail the self-test (and therefore lockdown) when a shipped card is missing.
    shipped_failures = [f for f in registry.failed if str(procedures.CARD_DIR) in f.get("path", "")]
    cards_ok = not shipped_failures and len(registry) > 0
    ok = ok and cards_ok
    if not cards_ok:
        results.append({"command": "", "expected": "cards", "allowed": False,
                        "passed": False, "label": "shipped procedure cards loaded"})
    if not ok:
        lockdown("startup self-test failed")
    return {"ok": ok, "elapsed_ms": round(elapsed_ms, 2), "results": results,
            "cards": len(registry), "card_failures": shipped_failures[:5],
            "lockdown": in_lockdown()}


_BOOTSTRAPPED = False
_BOOTSTRAP_LOCK = threading.Lock()


def bootstrap() -> None:
    """Initialize guard state once per process: cards, ledger, self-test, lockdown.

    Called at agent/gateway startup and lazily before the first decision, so a
    process that never reaches startup still cannot run an untested guard.
    """
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    with _BOOTSTRAP_LOCK:
        if _BOOTSTRAPPED:
            return
        _BOOTSTRAPPED = True
        if not enabled():
            return
        try:
            registry = procedures.registry()
            for card in registry.all():
                try:
                    get_ledger().record_card({"id": card.id, "version": card.version, "valid": True})
                except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path  # health: allow S110 -- fail-closed guard must never raise on the tool-call hot path
                    pass
            for failure in registry.failed:
                get_ledger().record_card({"id": failure["path"], "version": 0, "valid": False})
        except Exception as exc:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
            logger.warning("integrity bootstrap: card/ledger init failed: %s", exc)
            lockdown(f"guard initialization failed: {exc}")
            return
        try:
            ledger = get_ledger()
            if not ledger.available and _load_config().get("deny_on_error", True):
                lockdown("integrity ledger unavailable")
                return
        except Exception as exc:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
            lockdown(f"integrity ledger could not be opened: {exc}")
            return
        result = self_test()
        if not result["ok"]:
            logger.error("integrity self-test failed: %s", result)


def status() -> Dict[str, Any]:
    ledger = get_ledger()
    return {
        "mode": _mode(),
        "enabled": enabled(),
        "lockdown": in_lockdown(),
        "lockdown_reason": _LOCKDOWN["reason"],
        "cards": len(procedures.registry()),
        "card_failures": procedures.registry().failed,
        "ledger_path": str(ledger.path),
        "ledger_available": ledger.available,
        "ledger_counts": ledger.counts(),
        "scope": current_scope().to_dict(),
        "recalled_records": [r.to_dict() for r in recall.current_recalled()],
    }
