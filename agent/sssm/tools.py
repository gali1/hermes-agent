"""Tool surface for SSSM selective reading.

Three exports matter:

* :data:`TOOL_SCHEMAS` — JSON schemas for ``sssm_read``, ``sssm_search``
  and ``sssm_state`` (Hermes tool-registration shape: ``name`` /
  ``description`` / ``parameters``).
* :func:`get_tool_schemas` — the registration entry point the context engine
  calls: ``get_tool_schemas(config=None) -> list[dict]``.  Always a fresh list
  of dicts so a caller (``agent_init`` dedupes by name) cannot mutate this
  module's constants.
* :func:`handle_tool_call` — ``(name, args, *, hermes_home=None) -> str``
  dispatch.  Reads are refused for any path outside the retriever's allowed
  roots, and no reply ever exceeds :data:`agent.sssm.evidence.HARD_CAP_CHARS`
  characters.

Stdlib only.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping, Optional

try:  # normal package import
    from .evidence import (
        DEFAULT_WINDOW_CHARS,
        HARD_CAP_CHARS,
        PathNotAllowed,
        default_hermes_home,
    )
    from .retrieval import EvidenceRetriever, ExpansionStep, Hit
except ImportError:  # pragma: no cover - direct-path import (smoke scripts)
    from evidence import (  # type: ignore[no-redef]
        DEFAULT_WINDOW_CHARS,
        HARD_CAP_CHARS,
        PathNotAllowed,
        default_hermes_home,
    )
    from retrieval import EvidenceRetriever, ExpansionStep, Hit  # type: ignore[no-redef]

TOOL_NAMES = ("sssm_read", "sssm_search", "sssm_state")

TOOL_SCHEMAS = [
    {
        "name": "sssm_read",
        "description": (
            "Read a BOUNDED window of a file or transcript — the selective-reading "
            "primitive. Never returns more than 8000 characters (default 6000). "
            "The first line is a provenance header that names the NEXT window "
            "(--start/--chars for character windows, --lines A:B for line windows); "
            "pass it back to keep walking a large source instead of loading it whole. "
            "Use 'around' with a line number from sssm_search to land directly on a hit. "
            "Paths outside the allowed roots are refused."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File to read (absolute, or relative to HERMES_HOME).",
                },
                "lines": {
                    "type": "string",
                    "description": "1-based line range, inclusive, e.g. '120:180' or '120-180'.",
                },
                "around": {
                    "type": "integer",
                    "description": "1-based line to centre a window on (wins over 'lines' and 'start').",
                    "minimum": 1,
                },
                "start": {
                    "type": "integer",
                    "description": "Character offset for a character window (used unless 'lines' is set).",
                    "minimum": 0,
                },
                "chars": {
                    "type": "integer",
                    "description": f"Window size in characters (default {DEFAULT_WINDOW_CHARS}, hard cap {HARD_CAP_CHARS}).",
                    "minimum": 1,
                    "maximum": HARD_CAP_CHARS,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sssm_search",
        "description": (
            "Search indexed files and transcript messages. An exact identifier or phrase "
            "present verbatim outranks keyword overlap; every source keeps its own hit, so "
            "contradicting or superseded versions are all returned with path:line, an "
            "occurrence count and the source hash. Returns ranked hits as "
            "'path:line score snippet'. With expand=true it runs bounded iterative "
            "expansion: search, read the top window, follow the identifiers found there, "
            "search again — so one call can chase a lead across sources."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords or a short phrase. Prefer distinctive terms.",
                    "minLength": 1,
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum hits to return (default 10, max 50).",
                    "minimum": 1,
                    "maximum": 50,
                },
                "kind": {
                    "type": "string",
                    "description": "Restrict the corpus: 'file', 'transcript' or 'all' (default).",
                    "enum": ["all", "file", "transcript"],
                },
                "expand": {
                    "type": "boolean",
                    "description": "Run iterative expansion (search -> read -> follow) instead of one flat search.",
                },
                "rounds": {
                    "type": "integer",
                    "description": "Expansion rounds when expand=true (default 3, max 6).",
                    "minimum": 1,
                    "maximum": 6,
                },
                "chars": {
                    "type": "integer",
                    "description": "Window size used while expanding (max 8000).",
                    "minimum": 1,
                    "maximum": HARD_CAP_CHARS,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sssm_state",
        "description": (
            "Report the retrieval index: Hermes home, allowed roots, indexed file and "
            "message counts, transcript databases, window limits and session counters. "
            "Use it when a search returns nothing to confirm what is actually indexed."
        ),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]

TOOL_SCHEMAS_BY_NAME = {schema["name"]: schema for schema in TOOL_SCHEMAS}

_DEFAULT_RETRIEVER: Optional[EvidenceRetriever] = None
_RETRIEVERS_BY_HOME: dict = {}


# --------------------------------------------------------------------------- #
# registration
# --------------------------------------------------------------------------- #
def _config_window(config: Any) -> Optional[int]:
    """Best-effort ``selective_read_window_chars`` from a config of any shape."""
    if config is None:
        return None
    value: Any = None
    if isinstance(config, Mapping):
        value = config.get("selective_read_window_chars")
        if value is None:
            memory = config.get("memory")
            sssm = memory.get("sssm") if isinstance(memory, Mapping) else None
            if isinstance(sssm, Mapping):
                value = sssm.get("selective_read_window_chars")
    else:
        value = getattr(config, "selective_read_window_chars", None)
    if value is None or isinstance(value, bool):
        return None
    try:
        window = int(value)
    except (TypeError, ValueError):
        return None
    return max(1, min(window, HARD_CAP_CHARS)) if window else None


def get_tool_schemas(config: Any = None) -> list[dict]:
    """The three SSSM tool schemas, as fresh copies.

    ``config`` is accepted so the host can pass whatever it holds
    (``memory.sssm`` section, an ``SssmConfig`` or ``None``); only the window
    default in the ``sssm_read`` description depends on it, and an unusable
    value falls back to :data:`DEFAULT_WINDOW_CHARS` rather than raising —
    registration must never be the thing that breaks agent start-up.
    """
    schemas = copy.deepcopy(TOOL_SCHEMAS)
    window = _config_window(config)
    if window:
        for schema in schemas:
            if schema["name"] != "sssm_read":
                continue
            props = schema["parameters"]["properties"]
            props["chars"]["description"] = (
                f"Window size in characters (default {window}, hard cap {HARD_CAP_CHARS})."
            )
    return schemas


# --------------------------------------------------------------------------- #
# retriever configuration
# --------------------------------------------------------------------------- #
def _index_transcripts_best_effort(retriever: EvidenceRetriever) -> EvidenceRetriever:
    try:  # transcripts are useful even before files are indexed
        retriever.index_transcripts(limit=300)
    except Exception:  # noqa: BLE001 - retrieval must not fail to construct
        pass
    return retriever


def default_retriever() -> EvidenceRetriever:
    """Process-wide retriever for :func:`handle_tool_call` (lazily built)."""
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = _index_transcripts_best_effort(EvidenceRetriever(default_hermes_home()))
    return _DEFAULT_RETRIEVER


def retriever_for_home(hermes_home: Any) -> EvidenceRetriever:
    """A cached retriever rooted at *hermes_home* (one per resolved home)."""
    key = str(Path(hermes_home).expanduser().resolve())
    cached = _RETRIEVERS_BY_HOME.get(key)
    if cached is None:
        cached = _index_transcripts_best_effort(EvidenceRetriever(hermes_home))
        _RETRIEVERS_BY_HOME[key] = cached
    return cached


def configure_retriever(retriever: Optional[EvidenceRetriever] = None, *, hermes_home: Any = None) -> Optional[EvidenceRetriever]:
    """Replace (or reset with ``None``) the default retriever."""
    global _DEFAULT_RETRIEVER
    _RETRIEVERS_BY_HOME.clear()
    if retriever is not None:
        _DEFAULT_RETRIEVER = retriever
    elif hermes_home is not None:
        _DEFAULT_RETRIEVER = EvidenceRetriever(hermes_home)
    else:
        _DEFAULT_RETRIEVER = None
    return _DEFAULT_RETRIEVER


def reset_default_retriever() -> None:
    global _DEFAULT_RETRIEVER
    _DEFAULT_RETRIEVER = None
    _RETRIEVERS_BY_HOME.clear()


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #
def handle_tool_call(
    name: str,
    args: Optional[dict] = None,
    retriever: Optional[EvidenceRetriever] = None,
    *,
    hermes_home: Any = None,
) -> str:
    """Dispatch one SSSM tool call. Always returns a bounded string.

    ``hermes_home`` is the engine's call-site hook: it pins the retriever to
    the agent's own home instead of the process default, so two agents in one
    gateway do not share an index.
    """
    if not isinstance(name, str) or not name.strip():
        return "ERROR: tool name is required"
    tool = name.strip().lower()
    if not isinstance(args, Mapping):
        args = {}
    if retriever is None:
        if _DEFAULT_RETRIEVER is not None:
            retriever = _DEFAULT_RETRIEVER
        elif hermes_home:
            retriever = retriever_for_home(hermes_home)
        else:
            retriever = default_retriever()
    handlers = {
        "sssm_read": _handle_read,
        "sssm_search": _handle_search,
        "sssm_state": _handle_state,
    }
    handler = handlers.get(tool)
    if handler is None:
        return f"ERROR: unknown SSSM tool {name!r}; expected one of {', '.join(TOOL_NAMES)}"
    try:
        return _cap(handler(retriever, args))
    except PathNotAllowed as exc:
        return _cap(f"REFUSED: {exc}")
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError) as exc:
        return _cap(f"ERROR: {exc}")
    except (ValueError, OSError) as exc:
        return _cap(f"ERROR: {type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 - never leak a traceback into the tool channel
        return _cap(f"ERROR: unexpected {type(exc).__name__}: {exc}")


def _handle_read(retriever: EvidenceRetriever, args: dict) -> str:
    path = args.get("path") or args.get("file")
    if not path:
        return "ERROR: sssm_read requires 'path'"
    lines = args.get("lines")
    if lines is None and isinstance(args.get("line"), (int, str)):
        lines = args.get("line")
    start = args.get("start")
    chars = args.get("chars")
    if chars is not None:
        try:
            chars = max(1, min(int(chars), HARD_CAP_CHARS))
        except (TypeError, ValueError):
            return f"ERROR: 'chars' must be an integer, got {chars!r}"
    around = args.get("around")
    if around is not None:
        try:
            line = max(1, int(around))
        except (TypeError, ValueError):
            return f"ERROR: 'around' must be an integer, got {around!r}"
        return retriever.read_around(path, line, chars).text
    return retriever.selective_read(path, lines=lines, start=start, chars=chars)


def _handle_search(retriever: EvidenceRetriever, args: dict) -> str:
    query = args.get("query") or args.get("q")
    if not query or not str(query).strip():
        return "ERROR: sssm_search requires a non-empty 'query'"
    query = str(query)
    limit = _clamp_int(args.get("limit"), 10, 1, 50)
    kind = str(args.get("kind") or "all").strip().lower()
    if kind in ("all", "any", ""):
        kind = None
    elif kind in ("message", "messages", "session_message", "tool_output"):
        kind = "transcript"
    elif kind not in ("file", "transcript"):
        return f"ERROR: 'kind' must be file|transcript|all, got {kind!r}"

    chars = args.get("chars")
    if _truthy(args.get("expand")):
        rounds = _clamp_int(args.get("rounds"), 3, 1, 6)
        steps = retriever.iterative_search(query, rounds=rounds, limit=limit, chars=chars)
        return _format_steps(query, steps)

    hits = retriever.search(query, limit=limit, kind=kind)
    return _format_hits(retriever, query, hits)


def _handle_state(retriever: EvidenceRetriever, args: dict) -> str:
    state = retriever.state()
    lines = ["[sssm state]"]
    lines.append(f"hermes_home: {state['home']}")
    lines.append("allowed_roots:")
    lines.extend(f"  - {root}" for root in state["allowed_roots"])
    lines.append(f"indexed_files: {state['indexed_files']}")
    lines.append(f"indexed_messages: {state['indexed_messages']}")
    dbs = state["transcript_dbs"]
    lines.append(f"transcript_dbs: {', '.join(dbs) if dbs else '(none)'}")
    lines.append(
        f"window: default {state['window']['default_chars']} chars, "
        f"hard cap {state['window']['hard_cap']} chars, effective {state['window']['max_window']}"
    )
    stats = ", ".join(f"{key}={value}" for key, value in state["stats"].items())
    lines.append(f"stats: {stats}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #
def _format_hits(retriever: EvidenceRetriever, query: str, hits: list) -> str:
    lines = [f"[sssm search | query={query!r} | hits={len(hits)}]"]
    if not hits:
        if not retriever.has_index:
            lines.append(
                "(nothing is indexed yet — sssm_state shows the index; "
                "index files/transcripts before searching)"
            )
        else:
            lines.append("(no matches; try fewer or more distinctive keywords)")
        return "\n".join(lines)
    for index, hit in enumerate(hits, 1):
        head = f"{index}. {hit.path}:{hit.line}  score={hit.score:.2f}  kind={hit.kind}"
        if getattr(hit, "exact", False):
            head += "  exact"
        count = int(getattr(hit, "occurrences", 0) or 0)
        if count > 1:
            head += f"  x{count}"
        digest = str(getattr(hit, "sha256", "") or "")
        if digest:
            head += f"  sha256:{digest[:12]}"
        lines.append(head)
        if hit.snippet:
            lines.append(f"   {hit.snippet}")
    return "\n".join(lines)


def _format_steps(query: str, steps: list) -> str:
    lines = [f"[sssm expansion | query={query!r} | rounds={len(steps)}]"]
    if not steps:
        lines.append("(no rounds ran)")
        return "\n".join(lines)
    for step in steps:
        head = f"round {step.round}: query={step.query!r} hits={len(step.hits)}"
        if step.source:
            head += f" read={step.source} ({step.read_chars} chars)"
        lines.append(head)
        if step.hits:
            top = step.hits[0]
            lines.append(f"  top: {top.path}:{top.line}  score={top.score:.2f}")
            if top.snippet:
                lines.append(f"       {top.snippet}")
        if step.followed:
            lines.append("  followed: " + ", ".join(step.followed))
        if step.note:
            lines.append(f"  note: {step.note}")
    return "\n".join(lines)


def _cap(text: Any, limit: int = HARD_CAP_CHARS) -> str:
    """Never hand a caller more than *limit* characters."""
    text = str(text)
    if len(text) <= limit:
        return text
    marker = "\n[sssm output truncated]"
    return text[: max(0, limit - len(marker))] + marker


def _clamp_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "on")


__all__ = [
    "TOOL_SCHEMAS",
    "TOOL_SCHEMAS_BY_NAME",
    "TOOL_NAMES",
    "get_tool_schemas",
    "handle_tool_call",
    "default_retriever",
    "retriever_for_home",
    "configure_retriever",
    "reset_default_retriever",
]
