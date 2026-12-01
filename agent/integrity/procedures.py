"""Procedure cards and the deterministic predicate evaluator.

A card is the only way an infrastructure procedure becomes executable.  It declares
what it applies to, what must be true **now** (preconditions), why it is needed
(justification — existence alone is never a reason), when it must not run, how to
observe, how to apply, how to verify and how to roll back.

Predicates are evaluated without ``eval`` against facts from observations taken in
this task.  An unknown fact makes the predicate ``unknown``, and **unknown is not
true**.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

CARD_DIR = Path(__file__).resolve().parent / "procedures"

REQUIRED_FIELDS = ("id", "title", "applies_to", "preconditions", "apply")


@dataclass
class PredicateResult:
    expression: str
    value: Optional[bool]          # True / False / None(=unknown)
    detail: str = ""

    @property
    def satisfied(self) -> bool:
        return self.value is True


@dataclass
class ProcedureCard:
    id: str
    title: str
    version: int = 1
    applies_to: Dict[str, Any] = field(default_factory=dict)
    preconditions: List[str] = field(default_factory=list)
    justification: List[str] = field(default_factory=list)
    forbidden_when: List[str] = field(default_factory=list)
    observe: List[Dict[str, Any]] = field(default_factory=list)
    apply: str = ""
    verify: List[str] = field(default_factory=list)
    postconditions: List[str] = field(default_factory=list)
    rollback: str = ""
    risk: str = "high"
    reversible: bool = False
    requires_power_state: str = ""
    source: str = "shipped"

    def matches(self, effect: str, change: Dict[str, Any], target: Dict[str, Any]) -> bool:
        app = self.applies_to or {}
        kind = str(app.get("target_kind") or "")
        if kind:
            target_kind = str(target.get("kind") or "")
            target_path = str(target.get("path") or "")
            if target_kind and target_kind != kind:
                return False
            if target_path and not (target_path.lower().endswith("." + kind.lower())
                                    or kind.lower() in target_path.lower()):
                # A known path of a different kind is a different target; an
                # unknown target kind is not grounds to refuse to evaluate.
                return False
        wanted = app.get("change") or {}
        for key, value in wanted.items():
            actual = (change or {}).get(key)
            if isinstance(value, str) and isinstance(actual, str):
                # pattern comparison is prefix/substring tolerant: '^featMask\.vm\.cpuid\.'
                if not (value == actual or value.startswith(actual) or actual.startswith(value)):
                    return False
            elif value != actual:
                return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id, "title": self.title, "version": self.version,
            "applies_to": self.applies_to, "preconditions": self.preconditions,
            "justification": self.justification, "forbidden_when": self.forbidden_when,
            "risk": self.risk, "reversible": self.reversible,
            "requires_power_state": self.requires_power_state, "source": self.source,
        }


# ---------------------------------------------------------------------------
# Predicate grammar
# ---------------------------------------------------------------------------

_ATOM_RE = re.compile(
    r"^\s*(?P<fact>[\w.\-]+)\s*(?P<op>==|!=|>=|<=|>|<|in|contains|exists|missing)\s*(?P<value>.*?)\s*$",
    re.IGNORECASE,
)
_LIST_RE = re.compile(r"^\[(.*)\]$")


def _coerce(value: str) -> Any:
    text = (value or "").strip().strip("'\"")
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null", ""):
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    return text


def _lookup(facts: Dict[str, Any], fact: str) -> Tuple[bool, Any]:
    if fact in facts:
        return True, facts[fact]
    # allow parent/child aliases: evc.enabled from evc.mode
    if fact == "evc.enabled" and "evc.mode" in facts:
        return True, str(facts["evc.mode"]).lower() not in ("", "disabled", "none")
    if fact == "vmx.featMask.count" and "vmx.featmask.count" in facts:
        return True, facts["vmx.featmask.count"]
    return False, None


def evaluate_atom(expression: str, facts: Dict[str, Any]) -> PredicateResult:
    expr = expression.strip()
    m = _ATOM_RE.match(expr)
    if not m:
        # Unparseable predicate is never satisfied.
        return PredicateResult(expr, None, "unparseable predicate")
    fact, op, raw = m.group("fact"), m.group("op").lower(), m.group("value")
    present, actual = _lookup(facts or {}, fact)
    if op == "exists":
        return PredicateResult(expr, present, f"{fact} present={present}")
    if op == "missing":
        return PredicateResult(expr, not present, f"{fact} present={present}")
    if not present:
        return PredicateResult(expr, None, f"{fact} not observed")
    if op == "in":
        lst = _LIST_RE.match(raw.strip())
        raw_items = lst.group(1).split(",") if lst else raw.split(",")
        items = [i.strip().strip("'\"") for i in raw_items if i.strip()]
        # Compare as text, case-insensitively: VMX values are strings ("TRUE"), and
        # coercing them to booleans would make "in [TRUE, true]" false for "TRUE".
        actual_text = str(actual).strip()
        ok = any(actual_text.lower() == item.lower() for item in items)
        return PredicateResult(expr, ok, f"{fact}={actual!r} in {items!r}")
    if op == "contains":
        return PredicateResult(expr, str(_coerce(raw)) in str(actual), f"{fact}={actual!r}")
    expected = _coerce(raw)
    try:
        if op == "==":  # health: allow HX011 -- fail-closed guard must never raise on the tool-call hot path
            ok = actual == expected or str(actual).lower() == str(expected).lower()
        elif op == "!=":
            ok = not (actual == expected or str(actual).lower() == str(expected).lower())
        elif op == ">=":
            ok = float(actual) >= float(expected)
        elif op == "<=":
            ok = float(actual) <= float(expected)
        elif op == ">":
            ok = float(actual) > float(expected)
        elif op == "<":
            ok = float(actual) < float(expected)
        else:  # pragma: no cover
            return PredicateResult(expr, None, f"unsupported operator {op}")
    except (TypeError, ValueError):
        return PredicateResult(expr, None, f"{fact}={actual!r} not comparable to {expected!r}")
    return PredicateResult(expr, ok, f"{fact}={actual!r}")


def _split_top(expr: str, separator: str) -> List[str]:
    """Split on a boolean operator at depth 0 (outside brackets and quotes)."""
    parts, buf, depth, quote = [], [], 0, ""
    i = 0
    lowered = expr.lower()
    sep = separator.lower()
    while i < len(expr):
        ch = expr[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(0, depth - 1)
        if depth == 0 and lowered.startswith(sep, i):
            # whole-word boundary check
            before_ok = i == 0 or not expr[i - 1].isalnum()
            after = i + len(sep)
            after_ok = after >= len(expr) or not expr[after].isalnum()
            if before_ok and after_ok:
                parts.append("".join(buf))
                buf = []
                i = after
                continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def evaluate_predicate(expression: str, facts: Dict[str, Any]) -> PredicateResult:
    expr = (expression or "").strip()
    if not expr:
        return PredicateResult(expr, None, "empty predicate")

    or_parts = _split_top(expr, " or ")
    if len(or_parts) > 1:
        results = [evaluate_predicate(p, facts) for p in or_parts]
        if any(r.value is True for r in results):
            return PredicateResult(expr, True, " OR ".join(r.detail for r in results))
        if all(r.value is False for r in results):
            return PredicateResult(expr, False, " OR ".join(r.detail for r in results))
        return PredicateResult(expr, None, " OR ".join(r.detail for r in results))

    and_parts = _split_top(expr, " and ")
    if len(and_parts) > 1:
        results = [evaluate_predicate(p, facts) for p in and_parts]
        if any(r.value is False for r in results):
            return PredicateResult(expr, False, " AND ".join(r.detail for r in results))
        if all(r.value is True for r in results):
            return PredicateResult(expr, True, " AND ".join(r.detail for r in results))
        return PredicateResult(expr, None, " AND ".join(r.detail for r in results))

    if expr.lower().startswith("not "):
        inner = evaluate_predicate(expr[4:], facts)
        return PredicateResult(expr, None if inner.value is None else (not inner.value),
                               f"not({inner.detail})")

    return evaluate_atom(expr, facts)


def evaluate_all(expressions: Iterable[str], facts: Dict[str, Any]) -> Tuple[bool, List[PredicateResult]]:
    """All-or-nothing: any False or unknown fails the set."""
    results = [evaluate_predicate(e, facts) for e in expressions or []]
    return (all(r.value is True for r in results) if results else True), results


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class ProcedureRegistry:
    def __init__(self) -> None:
        self._cards: Dict[str, ProcedureCard] = {}
        self.failed: List[Dict[str, str]] = []

    def load(self, directories: Optional[Iterable[Path]] = None) -> "ProcedureRegistry":
        dirs = list(directories) if directories is not None else self.default_dirs()
        self._cards.clear()
        self.failed.clear()
        for directory in dirs:
            path = Path(directory)
            if not path.is_dir():
                continue
            for card_path in sorted(path.glob("*.y*ml")):
                try:
                    card = load_card(card_path)
                except Exception as exc:  # invalid card: skip it, keep the rest  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
                    logger.warning("integrity: card %s rejected: %s", card_path.name, exc)
                    self.failed.append({"path": str(card_path), "error": str(exc)})
                    continue
                self._cards[card.id] = card
        return self

    @staticmethod
    def default_dirs() -> List[Path]:
        import os

        dirs = [CARD_DIR]
        try:
            env = os.environ.get("HERMES_HOME")
            if env:
                dirs.append(Path(env) / "integrity" / "procedures")
            else:
                from hermes_constants import get_hermes_home
                dirs.append(Path(get_hermes_home()) / "integrity" / "procedures")
        except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path  # health: allow S110 -- fail-closed guard must never raise on the tool-call hot path
            pass
        return dirs

    def get(self, card_id: str) -> Optional[ProcedureCard]:
        return self._cards.get(card_id)

    def all(self) -> List[ProcedureCard]:
        return list(self._cards.values())

    def __len__(self) -> int:
        return len(self._cards)

    def find(self, effect: str, change: Dict[str, Any], target: Dict[str, Any]) -> Optional[ProcedureCard]:
        for card in self._cards.values():
            try:
                if card.matches(effect, change, target):
                    return card
            except Exception:  # health: allow BLE001 -- fail-closed guard must never raise on the tool-call hot path
                continue
        return None

    def invalid_for_kind(self, kind: str) -> bool:
        """True when a *shipped* card for this target kind failed to load (→ lockdown)."""
        for failure in self.failed:
            if str(CARD_DIR) in failure["path"] and kind and kind in failure["path"]:
                return True
        return False


def load_card(path: Path) -> ProcedureCard:
    from ruamel.yaml import YAML

    yaml = YAML(typ="safe")
    with open(path, "r", encoding="utf-8-sig") as handle:
        data = yaml.load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("card is not a mapping")
    for field_name in REQUIRED_FIELDS:
        if field_name not in data:
            raise ValueError(f"missing required field {field_name!r}")
    for predicate in list(data.get("preconditions") or []) + list(data.get("justification") or []) \
            + list(data.get("forbidden_when") or []) + list(data.get("postconditions") or []):
        if not isinstance(predicate, str) or not _ATOM_RE.match(_strip_boolean(predicate)):
            raise ValueError(f"invalid predicate: {predicate!r}")
    return ProcedureCard(
        id=str(data["id"]),
        title=str(data["title"]),
        version=int(data.get("version") or 1),
        applies_to=dict(data.get("applies_to") or {}),
        preconditions=[str(p) for p in (data.get("preconditions") or [])],
        justification=[str(p) for p in (data.get("justification") or [])],
        forbidden_when=[str(p) for p in (data.get("forbidden_when") or [])],
        observe=list(data.get("observe") or []),
        apply=str(data.get("apply") or ""),
        verify=[str(v) for v in (data.get("verify") or [])],
        postconditions=[str(p) for p in (data.get("postconditions") or [])],
        rollback=str(data.get("rollback") or ""),
        risk=str(data.get("risk") or "high"),
        reversible=bool(data.get("reversible") or False),
        requires_power_state=str(data.get("requires_power_state") or ""),
        source="shipped" if Path(path).parent == CARD_DIR else "local",
    )


def _strip_boolean(expr: str) -> str:
    """Validation helper: the last atomic clause of a boolean expression."""
    parts = _split_top(expr, " or ") or [expr]
    parts = _split_top(parts[-1], " and ") or parts
    atom = parts[-1].strip()
    return atom[4:] if atom.lower().startswith("not ") else atom


REGISTRY = ProcedureRegistry()


def registry() -> ProcedureRegistry:
    if len(REGISTRY) == 0 and not REGISTRY.failed:
        REGISTRY.load()
    return REGISTRY
