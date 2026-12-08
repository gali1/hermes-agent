"""``set_reasoning_effort`` — the model's own effort knob while dynamic reasoning is on.

Registered in the core bundle but gated by :func:`dynamic_reasoning_enabled`, so a session whose
mode is ``manual`` (the default) never sees the schema: the tool exists for the model only when
the user opted into ``agent.reasoning_dynamic: auto``. The executor needs the live agent (it
writes ``agent.reasoning_config``), so ``agent/inline_tool_executors.py`` routes it; the plain
registry handler answers with an error for any non-session caller.
"""

from __future__ import annotations

import json

from agent.reasoning_effort import EFFORT_LADDER
from agent.reasoning_dynamic import TOOL_NAME, apply_model_effort
from tools.registry import no_cache_check_fn, registry, tool_error

SET_REASONING_EFFORT_SCHEMA = {
    "name": TOOL_NAME,
    "description": (
        "Set this session's reasoning effort for subsequent requests. Use it when the task's "
        "difficulty changes mid-conversation: raise the effort for hard debugging, multi-step "
        "planning or after a confusing failure; lower it for simple lookups or short chatter. "
        "Only available when the user enabled dynamic reasoning; the request is clamped to the "
        "levels this route accepts and can never exceed the user's configured ceiling."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "effort": {
                "type": "string",
                "enum": list(EFFORT_LADDER),
                "description": "New effort level for the next model request (none disables reasoning).",
            },
            "reason": {
                "type": "string",
                "description": "One short sentence on why the effort is changing (shown in logs).",
            },
        },
        "required": ["effort"],
    },
}


def dynamic_reasoning_enabled() -> bool:
    """True only while ``agent.reasoning_dynamic`` resolves to ``auto`` (config-backed)."""
    try:
        from hermes_cli.config import load_config_readonly
        from agent.reasoning_dynamic import resolve_dynamic_mode

        return resolve_dynamic_mode(load_config_readonly()) == "auto"
    except Exception:  # health: allow BLE001 -- availability must never break tool discovery
        return False


dynamic_reasoning_enabled = no_cache_check_fn(dynamic_reasoning_enabled)


def set_reasoning_effort(effort: str = "", reason: str = "", agent=None) -> str:
    """Set the live session's effort (inline executor passes ``agent``; registry callers cannot)."""
    if agent is None:
        return tool_error("set_reasoning_effort needs the live session; call it from the agent loop.")
    return apply_model_effort(agent, effort, reason=reason)


registry.register(
    name=TOOL_NAME,
    toolset="reasoning",
    schema=SET_REASONING_EFFORT_SCHEMA,
    handler=lambda args, **kw: set_reasoning_effort(
        effort=args.get("effort", ""), reason=args.get("reason", ""), agent=kw.get("agent")),
    check_fn=dynamic_reasoning_enabled,
    emoji="🧠",
    description="Model-selected reasoning effort (dynamic reasoning mode)",
)


__all__ = ["SET_REASONING_EFFORT_SCHEMA", "dynamic_reasoning_enabled", "set_reasoning_effort"]
