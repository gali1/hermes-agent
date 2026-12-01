"""``hermes integrity`` subcommand parser and handlers.

The execution-integrity guard (``agent/integrity``) decides every consequential
tool call at the tool boundary.  This module is its read-only CLI surface: the
parser follows ``hermes_cli/subcommands/security.py`` (builder here, handler
dependency-injected by ``main``), and the handlers stay dependency-light by
importing ``agent.integrity`` lazily inside each command.

Output is plain ASCII text by default (readable in any terminal, deterministic
across platforms); ``--json`` emits the same data as a sorted JSON object.
Neither form prints credential-bearing fields: values whose key looks like a
secret are replaced with ``<redacted>`` before rendering.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any, Callable, Dict, List, Optional

from hermes_cli.subcommands._shared import add_json_flag

#: Reasons the decision procedure can return, explained for a human reader.
REASON_HELP: Dict[str, str] = {
    "read-only": "read-only call: always allowed, also usable as an observation",
    "local workspace write": "low-risk local write (workspace, temp, profile): allowed and audited",
    "no_observation": "consequential effect with no fresh read-only observation of this target "
                      "in this task; observe first, then re-propose the change",
    "precondition_failed": "a procedure card matched but not every precondition is true now "
                           "(an unknown fact counts as not true), or a forbidden condition holds",
    "recall_match_without_card": "the call resembles a recalled incident/success but no procedure "
                                 "card covers it; recalled history never authorizes",
    "out_of_scope": "the current user turn did not name this effect on this target",
    "irreversible_unnamed": "critical, irreversible effect that the user did not name this turn",
    "lockdown": "the guard is in lockdown: only read-only calls run until the process restarts",
    "guard_error": "the guard itself raised; consequential calls fail closed",
}

_SECRET_KEY_RE = re.compile(
    r"(token|secret|password|passwd|api[_-]?key|apikey|authorization|cookie|credential|private[_-]?key)",
    re.IGNORECASE,
)
_SECRET_TEXT_RE = re.compile(
    r"(?i)\b(pass(?:word|wd)?|token|secret|api[_-]?key|authorization)(\s*[=:]\s*)(\S+)"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+\S+")


def build_integrity_parser(subparsers, *, cmd_integrity: Callable) -> None:
    """Attach the ``integrity`` subcommand to ``subparsers``."""
    integrity_parser = subparsers.add_parser(
        "integrity",
        help="Inspect the execution-integrity guard: status, self-test, ledger, cards",
        description="Read-only view of the execution-integrity guard that screens consequential "
                    "tool calls (remote writes, power, network, storage, service, identity, repo) "
                    "at the tool boundary. Shows the effective mode, the procedure cards, the "
                    "decision ledger, and why a specific decision was allowed or denied.")
    integrity_subparsers = integrity_parser.add_subparsers(
        dest="integrity_command", metavar="<subcommand>")

    status_parser = integrity_subparsers.add_parser(
        "status", help="Show guard mode, lockdown, cards, and ledger counts",
        description="Effective mode, whether the guard is in lockdown, how many procedure "
                    "cards loaded (and which failed), where the ledger lives, and the rows in it.")
    add_json_flag(status_parser, "Emit machine-readable JSON instead of text")
    status_parser.set_defaults(func=cmd_integrity)

    self_test_parser = integrity_subparsers.add_parser(
        "self-test", help="Run the in-process canaries the guard uses at startup",
        description="Evaluate a fixed set of canary commands through the floor path and report "
                    "whether each was allowed or denied as expected. A failure puts the guard "
                    "into lockdown and exits non-zero.")
    add_json_flag(self_test_parser, "Emit machine-readable JSON instead of text")
    self_test_parser.set_defaults(func=cmd_integrity)

    ledger_parser = integrity_subparsers.add_parser(
        "ledger", help="Show recent integrity decisions (newest first)",
        description="One line per recorded decision: ledger row id, timestamp, verdict, "
                    "effect/risk, reason, and target.")
    ledger_parser.add_argument(
        "--last", type=int, default=20, metavar="N",
        help="Number of decisions to show, newest first (default: 20)")
    add_json_flag(ledger_parser, "Emit machine-readable JSON instead of text")
    ledger_parser.set_defaults(func=cmd_integrity)

    explain_parser = integrity_subparsers.add_parser(
        "explain", help="Explain one recorded decision in full",
        description="Show the recorded decision, its target, origin, recalled matches, and the "
                    "matched procedure card (if any), plus what its reason code means.")
    explain_parser.add_argument(
        "decision_id", metavar="<decision-id>",
        help="Ledger row id shown by `hermes integrity ledger`, or a 12-hex decision id")
    add_json_flag(explain_parser, "Emit machine-readable JSON instead of text")
    explain_parser.set_defaults(func=cmd_integrity)

    cards_parser = integrity_subparsers.add_parser(
        "cards", help="List loaded procedure cards",
        description="Every card the guard can use to authorize a consequential procedure: id, "
                    "risk tier, reversibility, source (shipped vs local override), and title.")
    cards_parser.add_argument(
        "--id", default=None, metavar="CARD_ID",
        help="Show the full body of one card (preconditions, apply, verify, rollback)")
    add_json_flag(cards_parser, "Emit machine-readable JSON instead of text")
    cards_parser.set_defaults(func=cmd_integrity)

    integrity_parser.set_defaults(func=cmd_integrity)


# ---------------------------------------------------------------------------
# Redaction helpers
# ---------------------------------------------------------------------------


def _redact(value: Any) -> Any:
    """Recursively replace secret-looking values so output is safe to paste."""
    if isinstance(value, dict):
        return {
            str(key): ("<redacted>" if _SECRET_KEY_RE.search(str(key)) else _redact(item))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        return _scrub_text(value)
    return value


def _scrub_text(text: str) -> str:
    out = _SECRET_TEXT_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<redacted>", text or "")
    return _BEARER_RE.sub(lambda m: f"{m.group(1)} <redacted>", out)


def _load_json(raw: Any, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _clip(value: Any, width: int) -> str:
    text = " ".join(str(value if value is not None else "").split())
    return text if len(text) <= width else text[: max(0, width - 1)] + "~"


def _target_label(target: Dict[str, Any]) -> str:
    target = target or {}
    for key in ("path", "host", "unit", "name", "vm", "kind"):
        value = target.get(key)
        if value:
            return f"{key}={value}"
    return "-"


def _emit_json(payload: Any) -> int:
    print(json.dumps(_redact(payload), indent=2, sort_keys=True, default=str))
    return 0


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def _cmd_status(args) -> int:
    from agent.integrity import status

    info = status()
    if getattr(args, "json", False):
        return _emit_json(info)

    counts = info.get("ledger_counts") or {}
    scope = info.get("scope") or {}
    recalled = info.get("recalled_records") or []
    print("Integrity guard")
    print(f"  mode          : {info.get('mode')} "
          f"({'enabled' if info.get('enabled') else 'disabled'})")
    print(f"  lockdown      : {'yes' if info.get('lockdown') else 'no'}")
    if info.get("lockdown_reason"):
        print(f"  lockdown why  : {_scrub_text(str(info['lockdown_reason']))}")
    failures = info.get("card_failures") or []
    print(f"  procedure cards: {info.get('cards', 0)} loaded, {len(failures)} failed")
    print(f"  ledger        : {info.get('ledger_path')} "
          f"({'available' if info.get('ledger_available') else 'unavailable (JSONL fallback)'})")
    if counts:
        print("  ledger rows   : " + ", ".join(f"{k}={counts[k]}" for k in sorted(counts)))
    else:
        print("  ledger rows   : (none)")
    effects = scope.get("effects") or []
    print(f"  scope effects : {', '.join(effects) if effects else '(none)'}")
    print(f"  scope targets : {', '.join(scope.get('targets') or []) or '(none)'}")
    print(f"  recalled now  : {len(recalled)} record(s)")
    return 0


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------


def _cmd_self_test(args) -> int:
    from agent.integrity import self_test

    result = self_test()
    if getattr(args, "json", False):
        _emit_json(result)
        return 0 if result.get("ok") else 1

    verdict = "PASS" if result.get("ok") else "FAIL"
    print(f"Integrity self-test: {verdict} ({result.get('elapsed_ms')} ms, "
          f"{result.get('cards', 0)} cards)")
    for item in result.get("results") or []:
        mark = "ok  " if item.get("passed") else "FAIL"
        got = "allow" if item.get("allowed") else "deny"
        print(f"  {mark} expected {item.get('expected'):<5} got {got:<5} "
              f"{_clip(item.get('label'), 44)}  {_scrub_text(_clip(item.get('command'), 60))}")
    if result.get("lockdown"):
        print("  guard is now in LOCKDOWN: only read-only calls run until the process restarts")
    return 0 if result.get("ok") else 1


# ---------------------------------------------------------------------------
# ledger / explain
# ---------------------------------------------------------------------------


def _recent(limit: int) -> List[Dict[str, Any]]:
    from agent.integrity.ledger import get_ledger

    ledger = get_ledger()
    ledger.wait_idle(timeout=1.0)
    return ledger.recent_decisions(limit)


def _cmd_ledger(args) -> int:
    limit = max(1, int(getattr(args, "last", 20) or 20))
    rows = _recent(limit)
    if getattr(args, "json", False):
        return _emit_json({"decisions": rows, "limit": limit})

    from agent.integrity.ledger import get_ledger

    print(f"Integrity ledger: {get_ledger().path}")
    if not rows:
        print("  no decisions recorded yet")
        return 0
    print(f"  {'id':>6}  {'when (UTC)':<19}  {'verdict':<5}  {'effect/risk':<22}  "
          f"{'reason':<28}  target")
    for row in reversed(rows):  # newest last: reads top-to-bottom in time order
        verdict = "ALLOW" if row.get("allowed") else "DENY"
        when = str(row.get("ts") or "")[:19].replace("T", " ")
        effect = f"{row.get('effect')}/{row.get('risk')}"
        reason = str(row.get("reason") or "")
        target = _target_label(_load_json(row.get("target_json"), {}))
        print(f"  {row.get('id'):>6}  {when:<19}  {verdict:<5}  {_clip(effect, 22):<22}  "
              f"{_clip(reason, 28):<28}  {_clip(target, 36)}")
    return 0


def _find_decision(token: str) -> Optional[Dict[str, Any]]:
    """Resolve a ledger row id or a 12-hex decision id to a decision row."""
    from agent.integrity.ledger import get_ledger

    ledger = get_ledger()
    ledger.wait_idle(timeout=1.0)
    # get_decision() accepts the numeric row id or the hex decision id that a deny
    # message quotes, so both forms resolve here.
    row = ledger.get_decision(token)
    if row:
        return row
    needle = token.strip().lower()
    if not needle:
        return None
    for row in ledger.recent_decisions(1000):
        haystack = " ".join(str(row.get(k) or "") for k in
                            ("spec_json", "origin_json", "reason", "target_json")).lower()
        if needle in haystack:
            return row
    return None


def _cmd_explain(args) -> int:
    token = str(getattr(args, "decision_id", "") or "").strip()
    row = _find_decision(token)
    if row is None:
        print(f"no decision matching {token!r} in the ledger")
        if not token.isdigit():
            print("  pass either the ledger row id (first column of `hermes integrity ledger`) "
                  "or the 12-hex decision id quoted in a deny message")
        return 2

    spec = _load_json(row.get("spec_json"), {}) or {}
    target = _load_json(row.get("target_json"), {}) or {}
    origin = _load_json(row.get("origin_json"), {}) or {}
    recalled = _load_json(row.get("recalled_json"), []) or []
    reason = str(row.get("reason") or "")

    if getattr(args, "json", False):
        return _emit_json({"decision": row, "spec": spec, "target": target,
                           "origin": origin, "recalled": recalled})

    print(f"Decision #{row.get('id')} at {str(row.get('ts') or '')} (UTC)")
    print(f"  verdict       : {'ALLOW' if row.get('allowed') else 'DENY'}")
    print(f"  effect/risk   : {row.get('effect')}/{row.get('risk')}")
    print(f"  reason        : {reason}")
    print(f"  why           : {REASON_HELP.get(reason.split(':')[-1], 'see reason code')}")
    print(f"  lockdown      : {'yes' if row.get('lockdown') else 'no'}")
    print(f"  target        : {_target_label(target)}")
    if spec:
        print(f"  tool          : {spec.get('tool') or '-'}")
        if spec.get("procedure_id"):
            print(f"  card          : {spec['procedure_id']} "
                  f"(reversible: {'yes' if spec.get('reversible') else 'no'})")
        else:
            print("  card          : (none matched)")
        observations = spec.get("observation_refs") or []
        print(f"  observations  : {', '.join(observations) if observations else '(none)'}")
        preconditions = spec.get("preconditions") or []
        if preconditions:
            print("  preconditions :")
            for expr in preconditions:
                print(f"    - {_scrub_text(_clip(expr, 100))}")
        if spec.get("raw"):
            print(f"  call          : {_scrub_text(_clip(spec.get('raw'), 160))}")
    if recalled:
        print("  recalled      : " + ", ".join(str(item) for item in recalled))
    if origin:
        pairs = ", ".join(f"{k}={origin[k]}" for k in sorted(origin))
        print(f"  origin        : {pairs}")
    return 0


# ---------------------------------------------------------------------------
# cards
# ---------------------------------------------------------------------------


def _cmd_cards(args) -> int:
    from agent.integrity import procedures

    registry = procedures.registry()
    failures = list(getattr(registry, "failed", []) or [])
    card_id = getattr(args, "id", None)

    if card_id:
        card = registry.get(str(card_id))
        if card is None:
            print(f"no procedure card with id {card_id!r} "
                  f"({len(registry)} loaded; see `hermes integrity cards`)")
            return 2
        data = card.to_dict()
        if getattr(args, "json", False):
            return _emit_json({"card": data, "failures": failures})
        print(f"{card.id}  (version {card.version}, risk {card.risk}, "
              f"reversible {'yes' if card.reversible else 'no'}, source {card.source})")
        print(f"  title        : {card.title}")
        applies = card.applies_to or {}
        if applies:
            print("  applies_to   : " + ", ".join(f"{k}={applies[k]}" for k in sorted(applies)))
        if card.requires_power_state:
            print(f"  power state  : {card.requires_power_state}")
        for label, values in (("preconditions", card.preconditions),
                              ("justification", card.justification),
                              ("forbidden_when", card.forbidden_when),
                              ("postconditions", card.postconditions)):
            if values:
                print(f"  {label:<13}:")
                for expr in values:
                    print(f"    - {_clip(expr, 120)}")
        if card.apply:
            print(f"  apply        : {_clip(_scrub_text(card.apply), 160)}")
        if card.rollback:
            print(f"  rollback     : {_clip(_scrub_text(card.rollback), 160)}")
        return 0

    cards = sorted(registry.all(), key=lambda card: card.id)
    if getattr(args, "json", False):
        return _emit_json({"cards": [card.to_dict() for card in cards],
                           "failures": failures})

    print(f"Procedure cards: {len(cards)} loaded, {len(failures)} failed")
    for card in cards:
        reversible = "yes" if card.reversible else "no"
        print(f"  {card.id:<38} {card.risk:<8} rev={reversible:<3} "
              f"{card.source:<7}  {_clip(card.title, 60)}")
    for failure in failures:
        print(f"  FAILED {failure.get('path')}: {_clip(failure.get('error'), 100)}")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def run_integrity_command(args) -> int:
    """Run ``hermes integrity <subcommand>``; returns a process exit code."""
    sub = getattr(args, "integrity_command", None)
    handlers = {
        "status": _cmd_status,
        "self-test": _cmd_self_test,
        "ledger": _cmd_ledger,
        "explain": _cmd_explain,
        "cards": _cmd_cards,
    }
    if sub is None:
        sub = "status"  # bare `hermes integrity` behaves like `status`
    handler = handlers.get(str(sub))
    if handler is None:
        print(f"unknown integrity subcommand: {sub}", file=sys.stderr)
        return 2
    return int(handler(args) or 0)
