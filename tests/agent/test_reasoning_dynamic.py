"""Dynamic reasoning (`agent.reasoning_dynamic`): the pure resolver and its runtime bounds.

The acceptance contract: manual mode is today's behaviour byte-for-byte (the same dict object
comes back), auto mode seeds effort from cheap signals, and no path may return a level outside
the route's supported set or above the user's clamp.
"""

from __future__ import annotations

import json
import types

from agent.reasoning_dynamic import (
    apply_model_effort,
    apply_turn_effort,
    is_multistep_request,
    is_short_confirmation,
    last_tool_error,
    normalize_dynamic_mode,
    resolve_dynamic_clamp,
    resolve_dynamic_mode,
    resolve_effort,
)
from agent.reasoning_effort import EFFORT_LADDER, OPENAI_COMPAT_WIRE_EFFORTS

BASE = {"effort": "medium"}


def _agent(**attrs):
    defaults = {"provider": "openrouter", "model": "anthropic/claude-sonnet-4.6",
                "api_mode": "chat_completions", "base_url": "https://openrouter.ai/api/v1",
                "reasoning_config": dict(BASE), "reasoning_dynamic": "auto"}
    defaults.update(attrs)
    return types.SimpleNamespace(**defaults)


# --------------------------------------------------------------------------- mode resolution

def test_default_is_manual_and_mirror_key_is_read():
    assert resolve_dynamic_mode({}) == "manual"
    assert resolve_dynamic_mode({"agent": {"reasoning_dynamic": "auto"}}) == "auto"
    assert resolve_dynamic_mode({"model_routing": {"dynamic_reason": True}}) == "auto"
    assert resolve_dynamic_mode({"model_routing": {"dynamic_reason": False}}) == "manual"
    assert resolve_dynamic_mode({"model_routing": {"dynamic_reason": "manual"}}) == "manual"


def test_canonical_key_wins_over_the_mirror():
    config = {"agent": {"reasoning_dynamic": "manual"},
              "model_routing": {"dynamic_reason": True}}
    assert resolve_dynamic_mode(config) == "manual"


def test_normalize_accepts_enable_disable_and_bools():
    assert normalize_dynamic_mode("enable") == "auto"
    assert normalize_dynamic_mode("disable") == "manual"
    assert normalize_dynamic_mode(True) == "auto"
    assert normalize_dynamic_mode(False) == "manual"
    assert normalize_dynamic_mode("nonsense") is None


def test_clamp_reads_only_real_ladder_levels():
    assert resolve_dynamic_clamp({"agent": {"reasoning_dynamic_clamp": "high"}}) == "high"
    assert resolve_dynamic_clamp({"agent": {"reasoning_dynamic_clamp": "none"}}) is None
    assert resolve_dynamic_clamp({"agent": {"reasoning_dynamic_clamp": ""}}) is None


# --------------------------------------------------------------------------- signals

def test_short_confirmation_and_multistep_detection():
    assert is_short_confirmation("ok")
    assert is_short_confirmation("  Yes. ")
    assert not is_short_confirmation("ok now migrate the whole library and report")
    long_steps = "1. scan the drives\n2. dedupe the episodes\n3. then rebuild the library"
    assert is_multistep_request(long_steps)


def test_last_tool_error_reads_only_the_newest_tool_row():
    ok_then_error = [{"role": "user", "content": "go"},
                     {"role": "tool", "content": json.dumps({"ok": True})},
                     {"role": "tool", "content": json.dumps({"error": "boom"})}]
    assert last_tool_error(ok_then_error) is True
    recovered = ok_then_error + [{"role": "tool", "content": json.dumps({"result": "fine"})}]
    assert last_tool_error(recovered) is False
    assert last_tool_error([{"role": "user", "content": "hi"}]) is False
    assert last_tool_error([{"role": "tool", "content": "Error: ENOENT while reading /tmp/x"}]) is True


# --------------------------------------------------------------------------- the resolver

def test_manual_returns_the_base_config_unchanged():
    for message in ("ok", "please refactor the whole module", ""):
        for tool_error in (False, True):
            out = resolve_effort("manual", BASE, user_message=message, tool_error=tool_error,
                                 supported=OPENAI_COMPAT_WIRE_EFFORTS, clamp="high")
            assert out is BASE  # identity: today's behaviour is untouched


def test_auto_escalates_on_a_previous_tool_error():
    assert resolve_effort("auto", BASE, tool_error=True,
                          supported=OPENAI_COMPAT_WIRE_EFFORTS)["effort"] == "high"


def test_auto_escalates_on_a_long_multistep_request():
    request = "1. audit the tv library\n2. then dedupe episodes\n3. finally rescan plex"
    assert resolve_effort("auto", BASE, user_message=request,
                          supported=OPENAI_COMPAT_WIRE_EFFORTS)["effort"] == "high"


def test_auto_de_escalates_on_ok():
    assert resolve_effort("auto", BASE, user_message="ok",
                          supported=OPENAI_COMPAT_WIRE_EFFORTS)["effort"] == "low"


def test_auto_keeps_the_base_level_without_a_signal():
    assert resolve_effort("auto", BASE, user_message="what time is it",
                          supported=OPENAI_COMPAT_WIRE_EFFORTS) is BASE


def test_auto_never_returns_a_level_outside_the_supported_set():
    route = ("low", "high")
    up = resolve_effort("auto", {"effort": "medium"}, tool_error=True, supported=route)
    down = resolve_effort("auto", {"effort": "medium"}, user_message="ok", supported=route)
    assert up["effort"] in route
    assert down["effort"] in route
    # A route without the ladder's top never gets an unsupported "xhigh"/"ultra".
    for base in EFFORT_LADDER:
        for delta in (True, False):
            out = resolve_effort("auto", {"effort": base}, user_message="ok" if delta else "",
                                 tool_error=not delta, supported=("low", "medium", "high"))
            assert out["effort"] in ("low", "medium", "high"), (base, delta, out)


def test_auto_seeds_from_the_midpoint_when_no_level_is_configured():
    assert resolve_effort("auto", None, user_message="ok",
                          supported=OPENAI_COMPAT_WIRE_EFFORTS) == {"effort": "low"}
    assert resolve_effort("manual", None, user_message="ok",
                          supported=OPENAI_COMPAT_WIRE_EFFORTS) is None


def test_clamp_is_respected():
    clamped = resolve_effort("auto", {"effort": "medium"}, tool_error=True,
                             supported=OPENAI_COMPAT_WIRE_EFFORTS, clamp="medium")
    assert clamped["effort"] == "medium"
    also = resolve_effort("auto", {"effort": "high"}, user_message="ok",
                          supported=OPENAI_COMPAT_WIRE_EFFORTS, clamp="low")
    assert also["effort"] == "low"


def test_disabled_reasoning_is_never_re_enabled_by_auto():
    disabled = {"enabled": False, "effort": "none"}
    assert resolve_effort("auto", disabled, user_message="ok",
                          supported=OPENAI_COMPAT_WIRE_EFFORTS) is disabled
    assert resolve_effort("auto", disabled, tool_error=True,
                          supported=OPENAI_COMPAT_WIRE_EFFORTS, clamp="high") is disabled


# --------------------------------------------------------------------------- runtime wrappers

def test_apply_turn_effort_noops_in_manual_mode():
    agent = _agent(reasoning_dynamic="manual")
    before = dict(agent.reasoning_config)
    assert apply_turn_effort(agent, "please do a huge multi-step job", [], config={}) is False
    assert agent.reasoning_config == before


def test_apply_turn_effort_seeds_in_auto_mode():
    agent = _agent()
    assert apply_turn_effort(agent, "ok", [{"role": "tool", "content": '{"ok": true}'}], config={}) is True
    assert agent.reasoning_config["effort"] == "low"


def test_apply_model_effort_sets_the_live_config_and_honours_the_clamp():
    agent = _agent()
    result = json.loads(apply_model_effort(agent, "high", reason="hard debugging",
                                           config={"agent": {"reasoning_dynamic_clamp": "medium"}}))
    assert result["ok"] is True
    assert result["applied"] == "medium"
    assert agent.reasoning_config == {"enabled": True, "effort": "medium"}

    reaching = json.loads(apply_model_effort(agent, "high", config={}))
    assert reaching["applied"] == "high"
    assert agent.reasoning_config["effort"] == "high"


def test_apply_model_effort_rejects_unknown_levels():
    agent = _agent()
    result = json.loads(apply_model_effort(agent, "turbo", config={}))
    assert "error" in result
    assert agent.reasoning_config["effort"] == "medium"  # untouched


def test_apply_model_effort_clamps_to_the_route():
    agent = _agent(provider="openai-codex", model="gpt-5.5", api_mode="codex_responses",
                   base_url="https://chatgpt.com/backend-api/codex")
    result = json.loads(apply_model_effort(agent, "max", config={}))
    assert result["applied"] in result["route_supported"]
    assert result["applied"] != "max"  # legacy Codex tops out below max
