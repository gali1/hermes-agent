"""Dynamic reasoning: the resolver behind ``agent.reasoning_dynamic``.

``agent.reasoning_dynamic`` is ``"manual"`` (today's behaviour, the default) or ``"auto"``.
Manual mode never touches an effort level. Auto mode lets the model own its effort: each turn
seeds a starting level from cheap signals (a short confirmation lowers it, a long multi-step
request or a previous tool error raises it) and the ``set_reasoning_effort`` tool lets the model
move it again mid-turn. Every result is bounded by the route's published levels
(:func:`agent.reasoning_effort.route_supported_efforts`), the wire clamp
(:func:`agent.reasoning_effort.clamp_effort`) and the user's ceiling
(``agent.reasoning_dynamic_clamp``), so dynamic mode can never spend more than the user allowed.

The resolver (:func:`resolve_effort`) is pure — no config, agent or I/O — so it is unit-tested
directly; :func:`apply_turn_effort` and :func:`apply_model_effort` are the thin runtime wrappers.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional, Sequence

from agent.reasoning_effort import EFFORT_LADDER, clamp_effort, route_supported_efforts

DYNAMIC_MODES: tuple[str, ...] = ("auto", "manual")
DEFAULT_DYNAMIC_MODE = "manual"
#: Canonical storage. ``model_routing.dynamic_reason`` is the mirror some configs write instead.
CONFIG_KEY = "agent.reasoning_dynamic"
MIRROR_KEY = "model_routing.dynamic_reason"
#: Optional user ceiling for auto mode ("high" = auto may escalate to high, never above).
CLAMP_KEY = "agent.reasoning_dynamic_clamp"
#: Agent-callable tool that moves the session effort (registered only while auto is active).
TOOL_NAME = "set_reasoning_effort"

_MODE_ALIASES: dict[str, str] = {
    "auto": "auto", "automatic": "auto", "dynamic": "auto", "enable": "auto", "enabled": "auto",
    "on": "auto", "true": "auto", "yes": "auto", "1": "auto",
    "manual": "manual", "fixed": "manual", "static": "manual", "disable": "manual",
    "disabled": "manual", "off": "manual", "false": "manual", "no": "manual", "0": "manual",
}

# Short acknowledgements that mean "carry on" — no new demand for depth.
_CONFIRMATIONS = frozenset({
    "y", "ye", "yes", "yeah", "yep", "ok", "okay", "k", "sure", "go", "go ahead", "go on",
    "continue", "proceed", "do it", "next", "fine", "correct", "right", "agreed", "yes please",
    "ok go", "okay go", "sounds good", "perfect", "great", "thanks", "thank you", "sure thing",
})
_MULTISTEP_CUES = re.compile(
    r"\b(then|after that|afterwards|finally|first|second|third|next step|step \d+|lastly)\b", re.IGNORECASE)
_LIST_LINE = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*])\s+\S")


def normalize_dynamic_mode(value: Any) -> Optional[str]:
    """``"auto"``/``"manual"`` for any accepted spelling (bool, on/off, enable/disable), else None."""
    if isinstance(value, bool):
        return "auto" if value else "manual"
    if value is None:
        return None
    return _MODE_ALIASES.get(str(value).strip().lower())


def _dig(config: Any, dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def resolve_dynamic_mode(config: Any) -> str:
    """Effective mode from config: canonical ``agent.reasoning_dynamic`` first, then its mirror."""
    for key in (CONFIG_KEY, MIRROR_KEY):
        mode = normalize_dynamic_mode(_dig(config, key))
        if mode is not None:
            return mode
    return DEFAULT_DYNAMIC_MODE


def resolve_dynamic_clamp(config: Any) -> Optional[str]:
    """The user's ceiling for auto mode (a ladder level), or None when unset/nonsense."""
    raw = str(_dig(config, CLAMP_KEY) or "").strip().lower()
    return raw if raw in EFFORT_LADDER and raw != "none" else None


def _message_text(message: Any) -> str:
    """Plain text of a user message (str or OpenAI parts list)."""
    if isinstance(message, str):
        return message
    if isinstance(message, (list, tuple)):
        return " ".join(
            str(part.get("text") or "") if isinstance(part, dict) else str(part)
            for part in message)
    return "" if message is None else str(message)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return " ".join(
            str(part.get("text") or "") if isinstance(part, dict) else str(part)
            for part in content)
    return "" if content is None else str(content)


def last_tool_error(messages: Any) -> bool:
    """True when the most recent tool result in *messages* reports an error.

    Only the newest ``role == "tool"`` row matters: a long-since-recovered error must not keep
    every later turn expensive, and the turn immediately after a failure is the one that benefits
    from more thinking. Malformed/empty rows are treated as "no signal".
    """
    for msg in reversed(list(messages or ())):
        if not isinstance(msg, dict) or str(msg.get("role") or "") != "tool":
            continue
        text = _content_text(msg.get("content")).strip()
        if not text:
            return False
        try:
            payload = json.loads(text)
        except ValueError:
            return bool(re.match(r"\s*(error|exception|traceback)\b", text, re.IGNORECASE)) or '"error"' in text[:400]
        if not isinstance(payload, dict):
            return False
        return bool(payload.get("error") or payload.get("is_error") or payload.get("success") is False)
    return False


def is_short_confirmation(text: Any) -> bool:
    """True for a bare "ok"/"yes"/"continue"-style message: no new depth is being asked for."""
    normalized = " ".join(_message_text(text).lower().split()).strip(" .!?,;:")
    return bool(normalized) and normalized in _CONFIRMATIONS


def is_multistep_request(text: Any) -> bool:
    """True for a long, numbered or multi-stage request that rewards more deliberation."""
    body = _message_text(text)
    if len(body) >= 400:
        return True
    if len(body) >= 60 and len(_LIST_LINE.findall(body)) >= 2:
        return True
    return len(body) >= 40 and len(_MULTISTEP_CUES.findall(body)) >= 2


def _step(effort: str, delta: int) -> str:
    """Move one rung on the ladder; an enabled ask never lands on ``none`` (that disables it)."""
    enabled = [level for level in EFFORT_LADDER if level != "none"]
    if effort not in enabled:
        effort = "medium"
    index = max(0, min(len(enabled) - 1, enabled.index(effort) + delta))
    return enabled[index]


def resolve_effort(
    mode: Any,
    base_config: Optional[dict],
    *,
    user_message: Any = "",
    tool_error: bool = False,
    supported: Optional[Sequence[str]] = None,
    clamp: Optional[str] = None,
) -> Optional[dict]:
    """The effort config for this turn.

    ``manual`` (and anything that is not ``auto``) returns *base_config* itself, unchanged — the
    caller can rely on identity to prove today's behaviour is byte-identical. ``auto`` returns a
    copy with the seeded level: one rung down for a short confirmation, one rung up for a previous
    tool error or a long multi-step request, then capped by *clamp* (the user's ceiling) and
    clamped onto *supported* (the route's levels) via :func:`clamp_effort`. A disabled config is
    never re-enabled, and an effort outside the supported set is never returned.
    """
    if normalize_dynamic_mode(mode) != "auto":
        return base_config
    if base_config is None:
        # Auto mode with no configured level: seed from the ladder's midpoint, which the
        # per-turn signals then move. (Manual keeps `None` = the provider's own default.)
        base_config = {"effort": "medium"}
    if not isinstance(base_config, dict):
        return base_config
    if base_config.get("enabled") is False:
        return base_config
    base_effort = str(base_config.get("effort") or "medium").strip().lower()
    delta = 1 if (tool_error or is_multistep_request(user_message)) else (
        -1 if is_short_confirmation(user_message) else 0)
    target = _step(base_effort, delta)
    ceiling = clamp if clamp in EFFORT_LADDER and clamp != "none" else None
    if ceiling and EFFORT_LADDER.index(target) > EFFORT_LADDER.index(ceiling):
        target = ceiling
    final = clamp_effort(target, supported)
    if supported and final not in tuple(supported):
        # clamp_effort only leaves the set for a custom vocabulary it cannot map; send no
        # unsupported level — keep the base effort instead.
        return base_config
    if not isinstance(final, str) or final not in EFFORT_LADDER:
        return base_config
    if final == base_effort:
        return base_config
    return {**base_config, "effort": final}


# --------------------------------------------------------------------------- runtime wrappers


def dynamic_mode_for_agent(agent: Any, config: Any = None) -> str:
    """The agent's mode: an explicit ``agent.reasoning_dynamic`` (session scope) wins over config."""
    override = normalize_dynamic_mode(getattr(agent, "reasoning_dynamic", None))
    if override is not None:
        return override
    if config is None:
        try:
            from hermes_cli.config import load_config_readonly
            config = load_config_readonly()
        except Exception:  # health: allow BLE001 -- a config read must not break a turn
            return DEFAULT_DYNAMIC_MODE
    return resolve_dynamic_mode(config)


def apply_turn_effort(agent: Any, user_message: Any = "", conversation_history: Any = None,
                      config: Any = None) -> bool:
    """Seed this turn's effort when the mode is auto; True when the level changed."""
    if dynamic_mode_for_agent(agent, config) != "auto":
        return False
    if config is None:
        try:
            from hermes_cli.config import load_config_readonly
            config = load_config_readonly()
        except Exception:  # health: allow BLE001
            config = {}
    base = getattr(agent, "reasoning_config", None)
    resolved = resolve_effort(
        "auto", base,
        user_message=user_message,
        tool_error=last_tool_error(conversation_history),
        supported=route_supported_efforts(
            getattr(agent, "provider", None), getattr(agent, "model", None),
            getattr(agent, "api_mode", None), getattr(agent, "base_url", None)),
        clamp=resolve_dynamic_clamp(config),
    )
    if resolved is None or resolved is base or resolved == base:
        return False
    agent.reasoning_config = dict(resolved)
    return True


def apply_model_effort(agent: Any, effort: Any, reason: str = "", config: Any = None) -> str:
    """The ``set_reasoning_effort`` tool's work: set this session's effort, bounded by route+clamp."""
    requested = str(effort or "").strip().lower()
    if requested not in EFFORT_LADDER:
        return json.dumps({
            "error": f"Unknown effort {requested or '(empty)'!r}.",
            "valid_efforts": list(EFFORT_LADDER),
        }, ensure_ascii=False)
    if config is None:
        try:
            from hermes_cli.config import load_config_readonly
            config = load_config_readonly()
        except Exception:  # health: allow BLE001
            config = {}
    supported = route_supported_efforts(
        getattr(agent, "provider", None), getattr(agent, "model", None),
        getattr(agent, "api_mode", None), getattr(agent, "base_url", None))
    ceiling = resolve_dynamic_clamp(config)
    target, notes = requested, []
    if ceiling and EFFORT_LADDER.index(target) > EFFORT_LADDER.index(ceiling):
        target = ceiling
        notes.append(f"capped at the user's clamp ({ceiling})")
    applied = clamp_effort(target, supported)
    if applied != target:
        notes.append(f"{target} is not on this route; sending {applied}")
    if not isinstance(applied, str) or applied not in EFFORT_LADDER:
        applied = target
    base = getattr(agent, "reasoning_config", None)
    base = dict(base) if isinstance(base, dict) else {}
    if applied == "none":
        agent.reasoning_config = {**base, "enabled": False, "effort": "none"}
    else:
        agent.reasoning_config = {**base, "enabled": True, "effort": applied}
    agent.reasoning_dynamic = "auto"
    agent._reasoning_dynamic_last_set = {"requested": requested, "applied": applied, "reason": reason}
    return json.dumps({
        "ok": True, "requested": requested, "applied": applied,
        "route_supported": list(supported), "notes": notes,
        "detail": "Effort applies to the next model request in this session.",
    }, ensure_ascii=False)
