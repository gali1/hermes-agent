"""Tool surface for SSSM selective reading.

Two exports matter:

* :data:`TOOL_SCHEMAS` — JSON schemas for ``sssm_read``, ``sssm_search``
  and ``sssm_state`` (Hermes tool-registration shape: ``name`` /
  ``description`` / ``parameters``).
* :func:`handle_tool_call` — ``(name, args) -> str`` dispatch.  Reads are
  refused for any path outside the retriever's allowed roots, and no reply
  ever exceeds :data:`agent.sssm.evidence.HARD_CAP_CHARS` characters.

Stdlib only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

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
            "Keyword search over indexed files and transcript messages. Returns ranked "
            "hits as 'path:line score snippet'. With expand=true it runs bounded "
            "iterative expansion: search, read the top window, follow the identifiers "
            "found there, search again — so one call can chase a lead across sources."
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


# --------------------------------------------------------------------------- #
# retriever configuration
# --------------------------------------------------------------------------- #
def default_retriever() -> EvidenceRetriever:
    """Process-wide retriever for :func:`handle_tool_call` (lazily built)."""
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        retriever = EvidenceRetriever(default_hermes_home())
        try:  # best-effort: transcripts are useful even before files are indexed
            retriever.index_transcripts(limit=300)
        except Exception:  # noqa: BLE001 - retrieval must not fail to construct
            pass
        _DEFAULT_RETRIEVER = retriever
    return _DEFAULT_RETRIEVER


def configure_retriever(retriever: Optional[EvidenceRetriever] = None, *, hermes_home: Any = None) -> Optional[EvidenceRetriever]:
    """Replace (or reset with ``None``) the default retriever."""
    global _DEFAULT_RETRIEVER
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


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #
def handle_tool_call(name: str, args: Optional[dict] = None, retriever: Optional[EvidenceRetriever] = None) -> str:
    """Dispatch one SSSM tool call. Always returns a bounded string."""
    if not isinstance(name, str) or not name.strip():
        return "ERROR: tool name is required"
    tool = name.strip().lower()
    if not isinstance(args, dict):
        args = {}
    retriever = retriever or default_retriever()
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
        lines.append(f"{index}. {hit.path}:{hit.line}  score={hit.score:.2f}  kind={hit.kind}")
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
    "handle_tool_call",
    "default_retriever",
    "configure_retriever",
    "reset_default_retriever",
]
