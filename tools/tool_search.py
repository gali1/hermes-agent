"""Progressive tool disclosure ("tool search"): MCP/plugin tools and a curated set of
event-triggered core tools are replaced in the model-visible array by three bridge tools —
tool_search / tool_describe / tool_call. Invariants: core tools (``toolsets._HERMES_CORE_TOOLS``)
and session-gated GUI toolsets never defer unless named in ``defer``; ANY deferrable tool
activates the bridge (the listing scales with budget, not activation); the catalog is
stateless — rebuilt from the live tool-defs every assembly (a session-keyed one drifts and
silently drops tools); bridge calls route through ``model_tools.handle_function_call``."""

from __future__ import annotations

import functools
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from hermes_cli.config_defaults import DEFAULT_CONFIG
from tools.registry import tool_error
from toolsets import CLIENT_SURFACE_TOOLSETS, TOOLSET_SESSION_PLATFORMS
from tools.tool_search_catalog import (
    BRIDGE_TOOL_NAMES, CHARS_PER_TOKEN, TOOL_CALL_NAME, TOOL_DESCRIBE_NAME, TOOL_SEARCH_NAME,
    CatalogEntry, _corpus_stats, _fn, _listing_group_label, _registry_entry, _registry_toolset,
    build_catalog, build_catalog_listing_with_form, load_tool_reliability, search_catalog)
from tools.tool_search_validation import (
    local_batch_error, normalize_tool_call_entries, not_deferrable_error, session_unavailable_error,
    unavailable_in_session_reason, validate_deferred_call_args)
from tools.connectors import CONNECTOR_BATCH_SENTINEL, is_connector_name
from tools.connectors.search import (
    connections_in_scope, connector_entries_by_group, connectors_unavailable, remote_schemas_for)

logger = logging.getLogger("tools.tool_search")
# Bound the work one bridge call requests. Search is capped at the gateway's
# own limit: the connector search route answers 7 use_cases per request and
# returns HTTP 502 for 8 or more (measured 2026-09-09), and one local call
# maps to one gateway request. Describe has no such remote limit.
_MAX_QUERIES_PER_CALL = 7
_MAX_DESCRIBE_NAMES_PER_CALL = 10
# Zero-match model passes per tool_search call. A batch of empty queries must not
# multiply the fallback latency (each pass has its own wall-clock cap).
_MAX_ZERO_MATCH_PASSES = 3

# Canonical name of the reliability-ranking flag, plus the pre-rename key kept as a
# deprecated alias. Config drift here is silent by nature (a misspelled opt-in just does
# nothing), so every non-canonical shape is logged instead of being swallowed.
RELIABILITY_FLAG = "reliability_rerank"
RELIABILITY_FLAG_LEGACY = "reliability"
_RELIABILITY_TRUTHY = frozenset({"1", "true", "yes", "on"})
# Every key from_raw actually honours. Anything else under tools.tool_search is a typo or a
# key from another release; it is reported (once, naming it) because a setting the user
# believes is active but is not is worse than a warning.
_KNOWN_TOOL_SEARCH_KEYS = frozenset({
    "enabled", "threshold_pct", "search_default_limit", "max_search_limit", "listing",
    "listing_max_tokens", "defer", "zero_match_llm", "zero_match_llm_timeout",
    RELIABILITY_FLAG, RELIABILITY_FLAG_LEGACY,
})


def _flag_truthy(value: Any) -> bool:
    """Bool-ish parsing shared by the flag keys (accepts YAML true/on/1/yes)."""
    return str(value).strip().lower() in _RELIABILITY_TRUTHY


def _reliability_flag(raw: Dict[str, Any]) -> bool:
    """Resolve ``reliability_rerank`` with ``reliability`` as a deprecated alias.

    Presence, not validity, decides which key speaks: a canonical key set to garbage means
    False rather than silently falling back to a stale alias. Absent everywhere means False.
    """
    has_canonical = RELIABILITY_FLAG in raw
    has_legacy = RELIABILITY_FLAG_LEGACY in raw
    if has_canonical and has_legacy:
        logger.warning(
            "tools.tool_search sets both %r and its deprecated alias %r - both were read, "
            "%r decides.", RELIABILITY_FLAG, RELIABILITY_FLAG_LEGACY, RELIABILITY_FLAG)
    elif has_legacy:
        logger.warning(
            "tools.tool_search.%s is a deprecated alias - use tools.tool_search.%s instead.",
            RELIABILITY_FLAG_LEGACY, RELIABILITY_FLAG)
    if has_canonical:
        return _flag_truthy(raw[RELIABILITY_FLAG])
    if has_legacy:
        return _flag_truthy(raw[RELIABILITY_FLAG_LEGACY])
    return False


def _warn_unknown_keys(raw: Dict[str, Any]) -> None:
    """Warn once (naming every offender) about keys tool_search does not implement."""
    unknown = sorted(str(k) for k in raw if k not in _KNOWN_TOOL_SEARCH_KEYS)
    if not unknown:
        return
    logger.warning(
        "tools.tool_search has unknown key(s) %s - NOT in effect (no such setting; known "
        "keys: %s).", ", ".join(repr(k) for k in unknown),
        ", ".join(sorted(_KNOWN_TOOL_SEARCH_KEYS)))


@dataclass(frozen=True)
class ToolSearchConfig:
    """Resolved, validated tool-search configuration for a single assembly."""
    enabled: str  # "auto" | "on" | "off" — "auto" is an alias of "on" today
    # Listing budget as % of context; does NOT gate activation, only bounds how much
    # the embedded manifest may consume before it degrades (full -> names -> bare).
    threshold_pct: float  # 0..100
    search_default_limit: int
    max_search_limit: int
    listing: str = "auto"  # "auto"/"on" = embed the manifest when it fits; "off" = bare bridge
    listing_max_tokens: int = 4000  # budget = min(this, threshold_pct% of context)
    # None = curated default; an explicit list replaces it wholesale ([] = defer no core tools).
    defer_tools: Optional[frozenset] = None
    # Opt-in: re-order already-admitted hits by recorded tool success (see
    # load_tool_reliability / tools.tool_search_reliability). Off by default — ranking stays
    # purely lexical until asked for, and because the factor is applied after the admission
    # gate it can never hide a hit. Canonical key is ``reliability_rerank``; ``reliability``
    # is a deprecated alias resolved by _reliability_flag (canonical wins, alias warns).
    reliability_rerank: bool = True
    # Opt-in: on a zero-match query, make ONE bounded model call over the catalog listing to
    # recover candidates whose names are recognisable but whose descriptions did not match.
    # Off by default; steady-state cost is unchanged because it only fires when lexical
    # search returns nothing (see the AnyTool gap analysis, item 2).
    zero_match_llm: bool = False
    # Wall-clock cap for that single pass (seconds); the call runs on a worker thread that is
    # abandoned, not extended, when it expires.
    zero_match_llm_timeout: float = 4.0

    @property
    def reliability(self) -> bool:
        """``reliability_rerank`` under its pre-rename name — both lines' callers read it."""
        return self.reliability_rerank

    @property
    def effective_defer_tools(self) -> frozenset:
        return _DEFAULT_DEFERRED_TOOLS if self.defer_tools is None else self.defer_tools

    @classmethod
    def from_raw(cls, raw: Any) -> ToolSearchConfig:
        """Build from a raw dict / legacy bool / None; every field is clamped and unknown
        values fall back to safe defaults — a config typo must not break the agent."""
        if not isinstance(raw, dict):  # legacy bool / None
            raw = {"enabled": "off" if raw is False else "auto"}
        _warn_unknown_keys(raw)
        max_search_limit = _clamped_int(raw.get("max_search_limit"), 25, 1, 50)
        defer_raw = raw.get("defer")
        if defer_raw is not None and not isinstance(defer_raw, (list, tuple, set)):
            # Loud, then the curated default: a scalar here means the user tried to shrink the
            # tool surface and got nothing — never silently ignore it (#116404).
            logger.warning(
                "tools.tool_search.defer is %r, expected a YAML list of tool names "
                "(e.g. [todo_list, computer_use]; [] keeps every tool eager) - "
                "using the curated default set.", defer_raw)
            defer_raw = None
        return cls(
            enabled=_tri_state(raw.get("enabled", "auto")),
            threshold_pct=max(0.0, min(100.0, _safe_float(raw.get("threshold_pct"), 5.0))),
            search_default_limit=_clamped_int(
                raw.get("search_default_limit"), 5, 1, max_search_limit),
            max_search_limit=max_search_limit,
            listing=_tri_state(raw.get("listing", "auto")),
            listing_max_tokens=_clamped_int(raw.get("listing_max_tokens"), 4000, 200, 60000),
            defer_tools=(frozenset(str(n).strip() for n in defer_raw if str(n).strip())
                         if isinstance(defer_raw, (list, tuple, set)) else None),
            reliability_rerank=_reliability_flag(raw),
            zero_match_llm=_flag(raw.get("zero_match_llm")),
            zero_match_llm_timeout=_clamped_float(
                raw.get("zero_match_llm_timeout"), 4.0, 0.05, 15.0))


_TRI_STATE_ALIASES = {"true": "on", "1": "on", "yes": "on", "false": "off", "0": "off", "no": "off"}


def _tri_state(value: Any) -> str:
    """Normalize an ``auto``/``on``/``off`` setting (bool-ish aliases accepted)."""
    text = str(value).strip().lower()
    return _TRI_STATE_ALIASES.get(text, text if text in ("auto", "on", "off") else "auto")


def _clamped_int(value: Any, fallback: int, lo: int, hi: int) -> int:
    """``int(value)`` (or ``fallback`` when unparseable) clamped to ``[lo, hi]``."""
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = fallback
    return max(lo, min(hi, value))


def _safe_float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _clamped_float(value: Any, fallback: float, lo: float, hi: float) -> float:
    """``float(value)`` (or ``fallback`` when unparseable) clamped to ``[lo, hi]``."""
    return max(lo, min(hi, _safe_float(value, fallback)))


_FLAG_TRUE = frozenset({"1", "true", "on", "yes", "y", "enabled"})


def _flag(value: Any) -> bool:
    """Strict opt-in boolean: only an explicit true-ish value enables a feature.

    ``None``/absent/unknown -> ``False``, so a config typo can never turn on a
    behaviour that reads a store or spends a model call.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    return str(value).strip().lower() in _FLAG_TRUE


def _config_from_loader(loader_name: str) -> ToolSearchConfig:
    """Tool-search config via ``hermes_cli.config.<loader_name>`` (defaults on any failure)."""
    try:
        import hermes_cli.config as _cfg_mod
        tools_cfg = (getattr(_cfg_mod, loader_name)() or {}).get("tools")
        tools_cfg = tools_cfg if isinstance(tools_cfg, dict) else {}
        return ToolSearchConfig.from_raw(tools_cfg.get("tool_search"))
    except Exception as e:
        logger.debug("Failed to load tool-search config: %s", e)
        return ToolSearchConfig.from_raw(None)


load_config = functools.partial(_config_from_loader, "load_config")
load_config_readonly = functools.partial(_config_from_loader, "load_config_readonly")  # no copy


def _core_tool_names() -> frozenset[str]:
    """Names that never defer by default (lazy: ``toolsets`` imports ``tools.registry``)."""
    try:
        from toolsets import _HERMES_CORE_TOOLS
        return frozenset(_HERMES_CORE_TOOLS)
    except Exception:
        return frozenset()


# Session-gated GUI toolsets: off ``_HERMES_CORE_TOOLS`` so non-GUI clients never pay
# their schema; once enabled they stay direct unless the deferral list names them.
_DIRECT_SURFACE_TOOLSETS = CLIENT_SURFACE_TOOLSETS | TOOLSET_SESSION_PLATFORMS.keys()

# Event-triggered tools deferred BY DEFAULT (a catalog stub suffices). Keep the curated
# list in DEFAULT_CONFIG so config discovery and runtime behavior cannot drift. An explicit
# ``defer`` list replaces this wholesale ([] = everything eager). ``clarify`` is deliberately
# absent: A/B showed deferring it collapsed structured-clarify usage (18/18 -> 7/18) — the
# ask-the-user affordance must be ambient, a stub is not enough. ``manage_connections`` is
# deferred only because its catalog line names both of its jobs: with the old first sentence a
# weak model installed MCP servers through the terminal (18/20 -> 10/20); with the line naming
# MCP installs it matched eager (18/20, evals/tts_connections_deferral). Keep that sentence.
_DEFAULT_DEFERRED_TOOLS = frozenset(DEFAULT_CONFIG["tools"]["tool_search"]["defer"])


def _ambient_toolset(name: str) -> bool:
    """True when a tool's toolset is registered ambient on the host registry (fail-closed)."""
    try:
        from tools.registry import registry as _registry
        toolset = _registry_toolset(name)
        return bool(toolset) and _registry.is_ambient_toolset(toolset)
    except Exception:
        return False


def is_deferrable_tool_name(name: str, defer_tools: Optional[frozenset] = None) -> bool:
    """True if a tool is *eligible* for deferral: named in ``defer_tools`` (curated set or
    user override), OR an MCP tool, OR neither core nor a session-gated GUI surface (i.e. a
    plugin tool). Bridge names never defer."""
    if name in BRIDGE_TOOL_NAMES:
        return False
    # An ambient toolset is the plugin's declaration that its tools must be reachable in
    # EVERY session (toolaria's rescuer_fetch redeems handles its hook created everywhere).
    # A tool_search stub is not reachability: the tool must stay on the direct surface, for
    # the same reason ``clarify`` does.
    if _ambient_toolset(name):
        return False
    if defer_tools is not None and name in defer_tools:
        return True
    if name in _core_tool_names():
        return False
    toolset = _registry_toolset(name)  # None (unregistered/malformed) never defers
    return toolset is not None and (
        toolset.startswith("mcp-") or toolset not in _DIRECT_SURFACE_TOOLSETS)


def _tool_def_names(tool_defs: Iterable[dict[str, Any]]) -> Iterable[str]:
    """Function names of a tool-defs list (``""`` for a nameless def)."""
    return (_fn(td).get("name", "") for td in tool_defs)


def session_tool_names(tool_defs: Iterable[dict[str, Any]]) -> frozenset[str]:
    """Every tool name in the session's ``tool_defs`` — what this session can actually
    reach. Public wrapper over the private name extractor so callers outside this module
    (the ``model_tools`` dispatcher) can scope error messages to the real session."""
    return frozenset(n for n in _tool_def_names(tool_defs) if n)


def classify_tools(tool_defs: list[dict[str, Any]], defer_tools: Optional[frozenset] = None,
                   ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a tool-defs list into (visible, deferrable); bridge tools are dropped (re-added
    after classification)."""
    visible: list[dict[str, Any]] = []
    deferrable: list[dict[str, Any]] = []
    for td, name in zip(tool_defs, _tool_def_names(tool_defs)):
        if name not in BRIDGE_TOOL_NAMES:
            (deferrable if is_deferrable_tool_name(name, defer_tools) else visible).append(td)
    return visible, deferrable


def _deferrable_in(tool_defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deferrable subset of pre-assembly ``tool_defs`` under the read-only user config."""
    return classify_tools(tool_defs, load_config_readonly().effective_defer_tools)[1]


def estimate_tokens_from_schemas(tool_defs: Iterable[dict[str, Any]]) -> int:
    """Token cost via the chars/4 rule (order-of-magnitude precision suffices)."""
    def _chars(td: dict[str, Any]) -> int:
        try:
            return len(json.dumps(td, ensure_ascii=False, separators=(",", ":")))
        except (TypeError, ValueError):
            return len(str(td))
    return math.ceil(sum(map(_chars, tool_defs)) / CHARS_PER_TOKEN)


def should_activate(config: ToolSearchConfig, deferrable_tokens: int,
                    context_length: Optional[int], *, connections_granted: bool = False) -> bool:
    """``"off"`` never activates; ``"on"``/``"auto"`` activate whenever any deferrable tool
    exists ("auto" is reserved for a future budget-gated mode — do not distinguish them
    without that design). ``context_length`` is kept for caller compatibility."""
    if config.enabled == "off":
        return False
    if deferrable_tokens > 0:
        return True
    return connections_granted


def listing_token_budget(config: ToolSearchConfig, context_length: Optional[int]) -> int:
    """``min(listing_max_tokens, threshold_pct% of context)``; unknown context uses a 10K
    percentage leg (5% of a typical 200K window)."""
    pct_leg = (int(context_length * (config.threshold_pct / 100.0))
               if context_length and context_length > 0 else 10_000)
    return max(0, min(config.listing_max_tokens, pct_leg))


def _bridge_schema(name: str, description: str, properties: dict[str, Any],
                   required: list[str]) -> dict[str, Any]:
    """One OpenAI-style function schema (key order is part of the frozen bytes)."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


_CONNECTIONS_HINT = (
    " Searches also cover the user's connected app accounts, whose tools are hosted and so "
    "never listed here (results named `connectors__<app>__<tool>`); `manage_connections` checks "
    "or connects an account and installs MCP servers.")


def _search_description(deferred_count: int, listing: Optional[str], listing_form: str,
                        connections_granted: bool = False) -> str:
    """tool_search bridge description with the listing embedded (framing per ``listing_form``).
    ``connections_granted`` adds the one sentence that ties ``connectors__`` names to
    ``manage_connections``; without that tool in the session the sentence would name a tool
    the model cannot call."""
    desc = (
        (f"Search {deferred_count} additional tools that are loaded on demand. "
         if deferred_count else "Search remote connector tools (email, calendars, issue trackers, and more). ")
        + "Send one keyword query per capability you need; returns matching tool names "
        f"and descriptions. Then `{TOOL_DESCRIBE_NAME}` loads schemas and `{TOOL_CALL_NAME}` "
        "invokes. Tools already in your tool list need no search."
        + (_CONNECTIONS_HINT if connections_granted else ""))
    if not listing:
        return desc
    if listing_form == "groups":
        return desc + (
            "\n\nThe servers below are connected and their tools ARE available "
            "through this bridge. For any request in these domains, search "
            "here FIRST — do not claim the capability is unavailable and do "
            "not substitute a generic tool (terminal/browser) without "
            "searching.\n\n" + listing)
    desc += (
        "\n\nEvery tool listed below exists: never call it unavailable, and go straight to "
        f"`{TOOL_DESCRIBE_NAME}` when you see the exact name.")
    if listing_form == "mixed":
        desc += (
            " For servers marked 'names not listed', the tools exist "
            f"too — find them with `{TOOL_SEARCH_NAME}` before "
            "concluding anything is missing.")
    return desc + "\n\n" + listing


def bridge_tool_schemas(deferred_count: int, listing: Optional[str] = None,
                        listing_form: str = "", connections_granted: bool = False) -> list[dict[str, Any]]:
    """Bridge tool schemas injected in place of deferred tools; kept short — every byte is paid
    every turn. ``listing`` is embedded in the tool_search description; per-tool forms say
    "skip search when you see the exact name", "groups" says search is mandatory."""
    return [
        _bridge_schema(
            TOOL_SEARCH_NAME,
            _search_description(deferred_count, listing, listing_form, connections_granted),
            {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One query per capability: service + action + object keywords (e.g. ['gmail send email', 'github create issue']), never a question; every word must match tool text. Searched in parallel.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max matches per query (default 5).",
                },
            },
            ["queries"],
        ),
        _bridge_schema(
            TOOL_DESCRIBE_NAME,
            f"Load the full JSON schemas for tools returned by `{TOOL_SEARCH_NAME}`. "
            f"Required before `{TOOL_CALL_NAME}` if a tool's parameters are unknown. "
            "Batch every schema you need into one call.",
            {
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Exact tool names (as returned by tool_search). A single string is accepted and treated as one name.",
                },
            },
            ["names"],
        ),
        _bridge_schema(
            TOOL_CALL_NAME,
            "Invoke deferred tools: `calls` is an array of {name, arguments}, one entry per "
            "invocation (batch independent calls; results come back in order). Arguments match "
            f"the schema from `{TOOL_DESCRIBE_NAME}`; approvals and hooks apply as usual.",
            {
                "calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Exact tool name to invoke."},
                            "arguments": {"type": "object", "description": "Arguments matching the tool schema."},
                        },
                        "required": ["name", "arguments"],
                    },
                    "description": "One or more independent deferred tool invocations.",
                },
            },
            ["calls"],
        ),
    ]


@dataclass
class AssemblyResult:
    """Outcome of one assembly (tests and observability)."""
    tool_defs: list[dict[str, Any]]
    activated: bool
    deferred_count: int = 0
    deferred_tokens: int = 0
    threshold_tokens: int = 0
    # 0 = passthrough; 1 = bridge + per-tool listing; 2 = bare bridge / server summary only.
    tier: int = 0
    listing_form: str = "none"  # "full" | "names" | "mixed" | "groups" | "none"


def assemble_tool_defs(tool_defs: list[dict[str, Any]], *, context_length: Optional[int] = None,
                       config: Optional[ToolSearchConfig] = None) -> AssemblyResult:
    """Tool-defs the model should see: passthrough when inactive, else deferrable tools
    replaced by the three bridge tools. Idempotent — existing bridge tools are stripped first."""
    config = config or load_config()
    incoming = [td for td, name in zip(tool_defs, _tool_def_names(tool_defs))
                if name not in BRIDGE_TOOL_NAMES]
    visible, deferrable = classify_tools(incoming, config.effective_defer_tools)
    connections_granted = connections_in_scope(incoming)
    if not deferrable:
        if should_activate(config, 0, context_length, connections_granted=connections_granted):
            return AssemblyResult(tool_defs=incoming + bridge_tool_schemas(0, connections_granted=connections_granted),
                                  activated=True, tier=2)
        return AssemblyResult(tool_defs=incoming, activated=False)
    deferrable_tokens = estimate_tokens_from_schemas(deferrable)
    if not should_activate(config, deferrable_tokens, context_length):
        return AssemblyResult(
            tool_defs=incoming, activated=False, deferred_count=len(deferrable),
            deferred_tokens=deferrable_tokens,
            threshold_tokens=int((context_length or 0) * (config.threshold_pct / 100.0)), tier=0)
    listing, listing_form = None, "none"
    listing_budget = listing_token_budget(config, context_length)
    if config.listing != "off":
        listing, listing_form = build_catalog_listing_with_form(
            deferrable, max_tokens=listing_budget)
    bridge = bridge_tool_schemas(len(deferrable), listing=listing, listing_form=listing_form,
                                 connections_granted=connections_granted)
    tier = 1 if listing_form in ("full", "names", "mixed") else 2
    logger.info(
        "tool_search activated (tier %d): %d core/visible tools kept, %d deferred "
        "(~%d tokens), listing %s (budget ~%d tokens)",
        tier, len(visible), len(deferrable), deferrable_tokens, listing_form, listing_budget)
    return AssemblyResult(
        tool_defs=visible + bridge, activated=True, deferred_count=len(deferrable),
        deferred_tokens=deferrable_tokens, threshold_tokens=listing_budget,
        tier=tier, listing_form=listing_form)


def is_bridge_tool(name: str) -> bool:
    return name in BRIDGE_TOOL_NAMES


def _clip_description(text: str, cap: int = 500) -> str:
    """Cap a record description, marking the cut so it reads as deliberate.

    A bare slice ends mid-word ("apply exponential bac") and looks like
    corruption; the ellipsis says "there is more — tool_describe has it".
    500 keeps 9 in 10 vendor connector descriptions whole and every first
    sentence (measured p90 575, first-sentence max 329 over 353 tools).
    """
    return text if len(text) <= cap else text[:cap] + "…"


def _shared_tool_record(entry: CatalogEntry) -> dict[str, Any]:
    """One record for the shared ``tools`` map (per-query groups carry names only);
    ``required`` lets the model attempt a trivial call without a ``tool_describe`` round-trip."""
    try:
        required = entry.schema["function"]["parameters"]["required"]
    except (TypeError, KeyError, AttributeError):
        required = []
    return {"source": entry.source, "source_name": entry.source_name,
            "description": _clip_description(entry.description or ""),
            "required": [r[:64] for r in (required if isinstance(required, list) else [])
                         if isinstance(r, str)][:32]}


def _available_source_summary(catalog: list[CatalogEntry]) -> list[dict[str, Any]]:
    """Deterministic summaries of connected and declared unavailable sources."""
    from tools.tool_search_catalog import hidden_declared_sources

    counts = Counter(_listing_group_label(entry.source_name) for entry in catalog)
    rows = [{"name": name, "tool_count": counts[name]} for name in sorted(counts)]
    return sorted(rows + hidden_declared_sources(), key=lambda row: row["name"])


def _string_list_arg(args: dict[str, Any], key: str, *, dedupe: bool, max_items: int,
                     retry_hint: str) -> tuple[Optional[list[str]], Optional[str]]:
    """Read a list-of-strings bridge argument -> ``(items, error_json)``. A bare string (a
    common model slip) is a one-item list; rejects non-lists, all-blank lists, > ``max_items``."""
    raw = args.get(key)
    raw = [raw] if isinstance(raw, str) else raw
    if not isinstance(raw, list):
        return None, tool_error(f"{key} is required and must be an array of strings")
    out: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text and (not dedupe or text not in out):
            out.append(text)
    if not out:
        return None, tool_error(f"{key} is required and must contain at least one non-empty string")
    if len(out) > max_items:
        return None, tool_error(f"too many {key}: {len(out)} > max {max_items}. {retry_hint}")
    return out, None


def load_reliability_multipliers(*, db_path: Optional[Any] = None,
                                 now: Optional[float] = None) -> Dict[str, float]:
    """Outcome-derived multipliers from ``tools.tool_search_reliability`` (fail-open).

    The import happens at CALL time so tests — and a host that ships without the module —
    can swap or stub it. Any failure returns ``{}``: no history means no change to the
    ranking, which is the only safe direction for this to fail.
    """
    try:
        from tools.tool_search_reliability import load_reliability_multipliers as _load
        return _load(db_path=db_path, now=now) or {}
    except Exception as exc:  # noqa: BLE001 - ranking must never fail a search
        logger.debug("tool_search reliability re-rank unavailable: %s", exc)
        return {}


def _reliability_multipliers(config: ToolSearchConfig) -> Optional[Dict[str, float]]:
    """Per-tool re-rank multipliers from the recent outcome window, or None.

    Strict no-op when the key is off: nothing is imported, nothing is read.
    Both recorders of the same window are consulted once per dispatch — the
    ``tools.tool_search_reliability`` counts and the catalog's
    ``load_tool_reliability`` (which additionally penalises a run of consecutive
    failures) — and merged by taking the STRONGER demotion per tool, so a tool either
    recorder considers unreliable stays demoted. The flag is off by default, so this
    costs nothing in the steady state.
    Fail-open on any error (missing DB, old schema, junk row) — None means the
    ranking is exactly the pre-rerank ranking.
    """
    if not config.reliability_rerank:
        return None
    merged: Dict[str, float] = {}
    for loader in (load_reliability_multipliers, load_tool_reliability):
        try:
            mapping = loader() or {}
        except Exception as exc:  # noqa: BLE001 - ranking must never fail a search
            logger.debug("tool_search reliability re-rank unavailable (%s): %s", loader, exc)
            continue
        if not isinstance(mapping, dict):
            continue
        for name, value in mapping.items():
            try:
                multiplier = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(multiplier):
                continue
            key = str(name)
            merged[key] = min(merged.get(key, 1.0), multiplier)
    return merged or None


def _zero_match_hits(query: str, catalog: List[CatalogEntry], corpus: List[CatalogEntry],
                     limit: int, config: ToolSearchConfig,
                     proposer: Optional[Any] = None) -> List[CatalogEntry]:
    """One bounded LLM proposal pass for a query the lexical arm could not answer.

    Returns [] on any failure (model error, timeout, unparsable answer, nothing
    real proposed), which leaves the caller's empty result exactly as it was.
    Proposals are filtered against ``corpus`` first, so a hallucinated name is
    dropped rather than returned.
    """
    if not catalog:
        return []
    try:
        from tools.tool_search_zero_match import propose_entries
        return propose_entries(
            query, catalog, corpus, call=proposer,
            timeout=config.zero_match_llm_timeout, limit=limit)
    except Exception as exc:  # noqa: BLE001 - degrade silently to the empty result
        logger.debug("tool_search zero-match fallback failed (%s: %s); returning the "
                     "empty lexical result", type(exc).__name__, exc)
        return []


def _zero_match_recovery(query: str, catalog: List[CatalogEntry], corpus: List[CatalogEntry],
                         limit: int, config: ToolSearchConfig, *,
                         proposer: Optional[Any] = None,
                         selector: Optional[Callable[[str, str], Sequence[str]]] = None,
                         ) -> Tuple[List[CatalogEntry], Optional[str]]:
    """One bounded model pass for a query the lexical arm could not answer.

    Two injection shapes reach this, one per caller: ``zero_match_proposer``
    (``(messages, timeout) -> response``, the ``tools.tool_search_zero_match`` contract)
    and ``llm_select`` (``(query, listing) -> names``, the selector ``model_tools``
    builds). Whichever the caller supplied runs, and both filter proposals against the
    real corpus, so a hallucinated name can never leak into a result. Returns
    ``(entries, match_mode)``; ``([], None)`` on any failure — this is a recovery path,
    never a reason for a search to raise.
    """
    if proposer is not None:
        return _zero_match_hits(query, catalog, corpus, limit, config, proposer=proposer), None
    if selector is not None:
        names = _zero_match_candidates(corpus, query, selector, limit)
        if not names:
            return [], None
        by_name = {entry.name: entry for entry in corpus}
        return [by_name[name] for name in names if name in by_name], "llm_name_pass"
    return [], None


def dispatch_tool_search(args: dict[str, Any], *, current_tool_defs: list[dict[str, Any]],
                         config: Optional[ToolSearchConfig] = None,
                         connector_search: Optional[Any] = None,
                         call: Optional[Any] = None,
                         llm_select: Optional[Callable[[str, str], Sequence[str]]] = None,
                         zero_match_proposer: Optional[Any] = None) -> str:
    config = config or load_config()
    queries, err = _string_list_arg(args, "queries", dedupe=False, max_items=_MAX_QUERIES_PER_CALL,
                                    retry_hint="Retry with fewer, more targeted queries.")
    if err:
        _record_search_metric(current_tool_defs, hits=0, outcome="error")
        return err
    raw_limit = args.get("limit")
    limit = (config.search_default_limit if raw_limit is None
             else _clamped_int(raw_limit, config.search_default_limit, 1, config.max_search_limit))
    catalog = build_catalog(_deferrable_in(current_tool_defs))
    remote_entries: list[list[CatalogEntry]] = [[] for _ in queries]
    hosted_failure: Optional[str] = None
    if connections_in_scope(current_tool_defs):
        remote_entries, hosted_failure = connector_entries_by_group(
            queries, connector_search=connector_search, call=call)
    results: list[dict[str, Any]] = []
    tools_map: dict[str, dict[str, Any]] = {}
    available_sources = _available_source_summary(catalog)
    # BM25 corpus statistics depend only on the catalog, not on the query. Remote entries are
    # per-query, so the base stats are reused whenever a query contributed none (the common
    # case) instead of recomputing document lengths and frequencies for every query in a batch.
    base_stats = _corpus_stats(catalog) if catalog else None
    # Loaded once per dispatch, never inside the loop; None keeps ranking purely lexical.
    multipliers = _reliability_multipliers(config)
    fallback_passes = 0
    for position, query in enumerate(queries):
        corpus = catalog + remote_entries[position]
        stats = base_stats if not remote_entries[position] else None
        hits = search_catalog(corpus, query, limit=limit, corpus_stats=stats,
                              multipliers=multipliers)
        for h in hits:
            tools_map.setdefault(h.name, _shared_tool_record(h))
        matches = [h.name for h in hits]
        group: dict[str, Any] = {"query": query, "matches": matches}
        if (not matches and corpus and config.zero_match_llm
                and fallback_passes < _MAX_ZERO_MATCH_PASSES
                and (zero_match_proposer is not None or llm_select is not None)):
            fallback_passes += 1
            recovered, match_mode = _zero_match_recovery(
                query, catalog, corpus, limit, config,
                proposer=zero_match_proposer, selector=llm_select)
            if recovered:
                for h in recovered:
                    tools_map.setdefault(h.name, _shared_tool_record(h))
                matches = [h.name for h in recovered]
                group["matches"] = matches
                if match_mode:
                    group["match_mode"] = match_mode
        if not matches and available_sources:
            group["available_sources"] = available_sources
            group["hint"] = (
                "This query returned no lexical matches, but the sources above "
                "are connected and their tools remain available. Retry "
                "tool_search with the service name plus a concrete action or "
                "object before concluding the capability is unavailable.")
        results.append(group)
    remote_count = sum(1 for name in tools_map if is_connector_name(name))
    payload: dict[str, Any] = {"queries": queries, "total_available": len(catalog) + remote_count,
                               "results": results, "tools": tools_map}
    if hosted_failure:
        payload["connectors"] = connectors_unavailable(hosted_failure, verb="searched")
    _record_search_metric(current_tool_defs, catalog=catalog, hits=len(tools_map),
                          outcome="connector_unavailable" if hosted_failure else "hits" if tools_map else "no_hits")
    return json.dumps(payload, ensure_ascii=False)


def _record_search_metric(current_tool_defs: list[dict[str, Any]], *, hits: int, outcome: str,
                          catalog: Optional[list[CatalogEntry]] = None) -> None:
    """One ``hermes.tool_search.count`` row: which corpora the search read, never the query."""
    from hermes_cli.observability.shared_metrics_events import record_tool_search

    local = bool(catalog if catalog is not None else _deferrable_in(current_tool_defs))
    hosted = connections_in_scope(current_tool_defs)
    scope = "both" if local and hosted else "connector" if hosted else "local"
    record_tool_search(scope=scope, hits=hits, outcome=outcome)


def dispatch_tool_describe(args: dict[str, Any], *, current_tool_defs: list[dict[str, Any]],
                           config: Optional[ToolSearchConfig] = None,
                           connector_describe: Optional[Any] = None, call: Optional[Any] = None) -> str:
    config = config or load_config_readonly()
    names, err = _string_list_arg(
        args, "names", dedupe=True, max_items=_MAX_DESCRIBE_NAMES_PER_CALL,
        retry_hint="Retry with fewer names per call.")
    if err:
        return err
    deferrable = _deferrable_in(current_tool_defs)
    by_name = {name: _fn(td) for td, name in zip(deferrable, _tool_def_names(deferrable)) if name}
    remote_schemas, hosted_failure = remote_schemas_for(names, current_tool_defs, connector_describe, call=call)

    tools: dict[str, dict[str, Any]] = {}
    not_found: list[str] = []
    undescribed: list[str] = []
    errors: dict[str, str] = {}
    session_names = session_tool_names(current_tool_defs)
    for name in names:
        fn = by_name.get(name)
        remote_fn = remote_schemas.get(name)
        if fn is not None:
            tools[name] = {"description": fn.get("description", ""),
                           "parameters": fn.get("parameters", {})}
        elif isinstance(remote_fn, dict):
            tools[name] = {"description": str(remote_fn.get("description", "")),
                           "parameters": remote_fn.get("parameters", {})}
        elif is_connector_name(name):
            (undescribed if hosted_failure else not_found).append(name)
        elif unavailable := session_unavailable_error(name, session_names):
            # A core tool absent here, deferred or not: tool_search cannot surface it.
            errors[name] = unavailable
        elif _registry_entry(name) is not None and not is_deferrable_tool_name(
            name, load_config_readonly().effective_defer_tools):
            # Registered but bridge/core/GUI-surface: a real name, wrong door.
            errors[name] = not_deferrable_error(name, session_names)
        else:
            not_found.append(name)
    result: dict[str, Any] = {"tools": tools}
    if not_found:
        result["not_found"] = not_found
        result["hint"] = "Names in not_found are not currently available. Re-run tool_search to refresh."
    if errors:
        result["errors"] = errors
    if hosted_failure:
        result["connectors"] = connectors_unavailable(hosted_failure, verb="described", names=undescribed)
    return json.dumps(result, ensure_ascii=False)


def scoped_deferrable_names(tool_defs: list[dict[str, Any]]) -> frozenset[str]:
    """Deferrable names in the *pre-assembly* ``tool_defs`` of the session scope — the
    universe ``tool_call`` may reach. Gates bridge dispatch AND the executor unwrap so a
    restricted session cannot invoke an out-of-scope tool via the bridge."""
    defer_tools = load_config_readonly().effective_defer_tools
    return frozenset(n for n in _tool_def_names(tool_defs)
                     if n and is_deferrable_tool_name(n, defer_tools))


def out_of_scope_reason(name: str) -> Optional[str]:
    """Fail-fast reason for a registered session-gated GUI tool outside this session's
    scope (#120413). The generic scope block ("not available ... Use tool_search") sends
    the model on a round-trip tool_search can never satisfy — the tool is not in this
    session's catalog at all. Name the missing surface instead. None for anything else
    (the generic message still applies). Fail-open: never raises."""
    try:
        if _registry_toolset(name) in _DIRECT_SURFACE_TOOLSETS:
            return (f"'{name}' needs a desktop-app session with a GUI surface (preview/terminal panes). "
                    "This session has none: use it only from the Hermes desktop app, not via tool_search.")
    except Exception:
        pass
    return None


def scope_block_reason(name: str) -> str:
    """Block message for a ``tool_call`` naming a tool outside the session's scope. A core tool
    (deferred by ``defer:`` or not) names its real reason, since tool_search cannot surface it
    here; anything else keeps the search hint."""
    return (out_of_scope_reason(name)
            or (unavailable_in_session_reason(name)
                if name in _core_tool_names() and _registry_entry(name) is not None else None)
            or f"'{name}' is not available in this session. Use tool_search to find tools you can call.")


def resolve_underlying_call(args: dict[str, Any], session_tool_names: Optional[Iterable[str]] = None,
                            ) -> tuple[Optional[str], dict[str, Any], Optional[str]]:
    """Parse a ``tool_call`` invocation into (underlying_name, args, error_msg).

    Used by:
    * the dispatcher in ``model_tools.handle_function_call``,
    * the display layer (so the activity feed shows the underlying tool),
    * the trajectory recorder.

    A connector-only batch resolves
    to ``(CONNECTOR_BATCH_SENTINEL, {"calls": [...]}, None)``: the batch is
    one dispatch unit owned by the ``model_tools`` bridge branch, and the
    sentinel is what planners/display layers see. A single local entry keeps
    the historical single-tool contract unchanged.

    ``session_tool_names`` is the session's own tool list, when the caller has it. Passed
    through so a core tool this session cannot reach reports *unavailable* rather than
    "call it directly" — the static core list cannot tell the two apart.

    On parse error, returns ``(None, {}, error_message)``.
    """
    entries, err = normalize_tool_call_entries(args)
    if err:
        return None, {}, err

    if len(entries) > 1 and any(not is_connector_name(e["name"]) for e in entries):
        return None, {}, local_batch_error(entries)
    if is_connector_name(entries[0]["name"]):
        return CONNECTOR_BATCH_SENTINEL, {"calls": entries}, None

    name = entries[0]["name"]
    raw_args = entries[0]["arguments"]
    unavailable = session_unavailable_error(name, session_tool_names)
    if unavailable:
        return None, {}, unavailable
    if not is_deferrable_tool_name(name, load_config_readonly().effective_defer_tools):
        return None, {}, not_deferrable_error(name, session_tool_names)
    return name, raw_args, None


__all__ = [
    "BRIDGE_TOOL_NAMES",
    "CONNECTOR_BATCH_SENTINEL",
    "TOOL_CALL_NAME",
    "TOOL_DESCRIBE_NAME",
    "TOOL_SEARCH_NAME",
    "AssemblyResult",
    "CatalogEntry",
    "ToolSearchConfig",
    "assemble_tool_defs",
    "bridge_tool_schemas",
    "build_catalog",
    "build_catalog_listing_with_form",
    "classify_tools",
    "dispatch_tool_describe",
    "dispatch_tool_search",
    "estimate_tokens_from_schemas",
    "is_bridge_tool",
    "is_connector_name",
    "is_deferrable_tool_name",
    "listing_token_budget",
    "load_config",
    "normalize_tool_call_entries",
    "out_of_scope_reason",
    "resolve_underlying_call",
    "scope_block_reason",
    "scoped_deferrable_names",
    "search_catalog",
    "should_activate",
    "validate_deferred_call_args",
]


def _zero_match_candidates(corpus: List["CatalogEntry"], query: str,
                           llm_select: Callable[[str, str], Sequence[str]],
                           limit: int) -> List[str]:
    """One bounded model pass over the catalog listing, used only when lexical search failed.

    The selector receives ``(query, listing)`` and returns candidate tool names. Anything it
    returns is filtered against the real corpus, so a hallucinated name can never leak into a
    result, and the output is capped at ``limit``. Any failure returns ``[]`` — this is a
    recovery path, never a reason for a search to raise.
    """
    try:
        deferrable = [e.schema for e in corpus]
        listing, form = build_catalog_listing_with_form(deferrable)
        if not listing:
            return []
        names = {e.name for e in corpus}
        proposed = llm_select(query, listing) or ()
        out: List[str] = []
        for name in proposed:
            name = str(name).strip()
            if name in names and name not in out:
                out.append(name)
            if len(out) >= limit:
                break
        return out
    except Exception:
        logger.debug("zero-match LLM pass failed", exc_info=True)
        return []


_ZERO_MATCH_PROMPT = (
    "You are choosing tools for a search that returned no lexical matches.\n"
    "Pick at most {n} tool names from the catalog below that could plausibly serve the "
    "request. Reply with ONLY a JSON array of exact tool names, e.g. [\"a\",\"b\"]. "
    "If none apply, reply [].\n\nRequest: {query}\n\nCatalog:\n{listing}"
)


def _response_text(response: Any) -> str:
    """Pull text out of whatever the provider client returned. Never raises."""
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    try:
        if isinstance(response, dict):
            choices = response.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                return str(msg.get("content") or "")
            return str(response.get("content") or response.get("text") or "")
        choices = getattr(response, "choices", None)
        if choices:
            msg = getattr(choices[0], "message", None)
            if msg is not None:
                return str(getattr(msg, "content", "") or "")
            return str(getattr(choices[0], "text", "") or "")
        return str(getattr(response, "content", "") or getattr(response, "text", "") or "")
    except Exception:
        return ""


def _parse_name_list(text: str) -> List[str]:
    """Parse a JSON array of names, falling back to identifier-like tokens."""
    text = (text or "").strip()
    if not text:
        return []
    try:
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end > start:
            parsed = json.loads(text[start:end + 1])
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, TypeError):
        pass
    # Fallback: bare identifiers, which the caller filters against the real corpus anyway.
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text)


def build_llm_selector(*, task: Optional[str] = None, max_tokens: int = 200,
                       timeout: float = 20.0, max_listing_chars: int = 6000,
                       max_names: int = 5) -> Callable[[str, str], List[str]]:
    """Build the zero-match selector backed by the existing auxiliary LLM client.

    Injected rather than imported at module scope: tool dispatch must not depend on a provider
    client being importable, and tests need to swap it. The import is lazy so importing
    ``tools.tool_search`` stays cheap and side-effect free.
    """
    def _select(query: str, listing: str) -> List[str]:
        from agent.auxiliary_client import call_llm
        prompt = _ZERO_MATCH_PROMPT.format(
            n=max_names, query=query, listing=(listing or "")[:max_listing_chars])
        response = call_llm(
            task=task,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        return _parse_name_list(_response_text(response))

    return _select
