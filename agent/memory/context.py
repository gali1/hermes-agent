"""Budgeted recall selection and plain-text recall block formatting.

Ported from the OpenCode/MemPalace Hindsight primitives.  Stdlib only and
side-effect free.  `format_recall_block` returns plain text without any XML
fence; the caller wraps it.
"""

from __future__ import annotations

from datetime import datetime, timezone

from agent.memory.dedup import normalize_content


def _value(item, key, default=None):
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _content(item) -> str:
    value = _value(item, "content", "")
    return value if isinstance(value, str) else ""


def _score(item) -> float:
    try:
        return float(_value(item, "score", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def select_with_budget(results, max_items=8, max_chars=2400) -> list:
    """Sort by score, deduplicate by normalized content, and fit the budget."""
    if not results or max_items <= 0 or max_chars <= 0:
        return []

    ordered = sorted(results, key=_score, reverse=True)
    selected = []
    seen = set()
    used = 0
    for item in ordered:
        content = _content(item)
        normalized = normalize_content(content)
        if not normalized or normalized in seen:
            continue
        if used + len(content) > max_chars:
            continue
        seen.add(normalized)
        selected.append(item)
        used += len(content)
        if len(selected) >= max_items:
            break
    return selected


def _parse_datetime(value):
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _relative_time(value, now=None) -> str:
    """Render a timestamp as just now / Nm ago / Nh ago / Nd ago / %d %b[ %Y]."""
    moment = _parse_datetime(value)
    if moment is None:
        return ""
    current = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    delta = max(0.0, (current - moment).total_seconds())
    if delta < 60:
        return "just now"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    if delta < 86400:
        return f"{int(delta // 3600)}h ago"
    if delta < 30 * 86400:
        return f"{int(delta // 86400)}d ago"
    if moment.year == current.year:
        return moment.strftime("%d %b")
    return moment.strftime("%d %b %Y")


def _origin_role(item):
    """The author role stored as ``source.role`` (dict or bare string) or an ``origin:<role>`` tag.

    Search results carry ``source`` as a provenance KIND ("engine"), not a role: only an
    actual role word is taken here, everything else falls through to tags.
    """
    source = _value(item, "source") or {}
    role = None
    if isinstance(source, dict):
        role = source.get("role")
    elif isinstance(source, str) and source in ("assistant", "user", "system"):
        role = source
    if not role:
        for tag in (_value(item, "tags") or []):
            if isinstance(tag, str) and tag.startswith("origin:"):
                role = tag.split(":", 1)[1]
                break
    return role


def _provenance_label(item) -> str:
    """Who authored this memory: a past assistant action, a user statement, or unknown.

    The role is stored in ``source.role`` (dict) or as an ``origin:<role>`` tag.
    Rendering it keeps a past action from reading like a current fact.
    """
    role = _origin_role(item)
    if role == "assistant":
        return "HISTORICAL ACTION/CLAIM by assistant"
    if role == "user":
        return "PAST USER STATEMENT"
    return "PAST RECORD (origin unknown)"


def _fallback_provenance(item):
    """Minimal provenance for a record that carries a role but no stored Provenance.

    Records written before provenance existed store the author as ``source.role`` or an
    ``origin:<role>`` tag.  Mapping that onto the provenance model keeps their label —
    a past assistant action must never render as a neutral fact — while the richer
    stored provenance (kind/outcome/requires/confidence) wins whenever it is present.
    """
    role = _origin_role(item)
    if role == "assistant":
        return {"kind": "historical_action", "author_role": "assistant"}
    if role == "user":
        return {"kind": "historical_event", "author_role": "user"}
    if role == "system":
        return {"kind": "historical_event", "author_role": "system"}
    return None


def format_recall_block(results, max_items=8, max_chars=2400) -> str:
    """Format selected memories as a plain-text block; empty input returns "".

    Every line carries its provenance (what kind of statement this is, who said it,
    where and when it applied, whether it worked, and what must be true before it
    may be repeated).  A record without provenance renders as ``UNVERIFIED`` — never
    as a neutral fact.
    """
    selected = select_with_budget(results, max_items=max_items, max_chars=max_chars)
    if not selected:
        return ""

    from agent.memory.provenance import RECALL_HEADER, render_recall_line

    lines = [RECALL_HEADER]
    for item in selected:
        memory_type = _value(item, "memory_type", "fact") or "fact"
        content = _content(item)
        age = _relative_time(_value(item, "updated_at") or _value(item, "created_at"))
        metadata = _value(item, "metadata") or {}
        provenance = metadata.get("provenance") if isinstance(metadata, dict) else None
        if not provenance:
            provenance = _fallback_provenance(item)
        lines.append(render_recall_line(memory_type, content, age, provenance))
    return "\n".join(lines)
