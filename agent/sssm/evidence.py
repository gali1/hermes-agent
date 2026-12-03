"""Bounded evidence resolution for SSSM.

An :class:`agent.sssm.schema.EvidenceRef` names its target through ``kind`` +
``locator`` (``file:<path>``, ``session:<sid>#<row>``, ``tool:<call_id>``,
``commit:<sha>``, ...) and may carry structured hints (``path``,
``line_start``/``line_end``, ``session_id``, ``message_row_id``,
``tool_call_id``, ``sha256``).

:func:`resolve_ref` turns one of those into a :class:`ResolvedEvidence`:
a *bounded* window of the real source, never more than
:data:`HARD_CAP_CHARS` (8000) characters **including** the provenance
header.  The header always names the next window, so a caller can walk a
200 KB file 8 KB at a time without ever loading it whole into context.

Anything that cannot be resolved honestly comes back as a
:class:`BrokenReference` (missing file, stale sha256, commit that needs git
history, URL that needs the network) — never as invented text.

Stdlib only: os, pathlib, hashlib, re, sqlite3.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

try:  # normal package import
    from .schema import EvidenceRef
except ImportError:  # pragma: no cover - direct-path import (smoke scripts)
    from schema import EvidenceRef  # type: ignore[no-redef]

#: What ``doc-read`` returns when the caller does not ask for a size.
DEFAULT_WINDOW_CHARS = 6000
#: Absolute ceiling, header included.  Nothing in this module exceeds it.
HARD_CAP_CHARS = 8000
#: A single ``--lines A:B`` request is clamped to this many lines.
MAX_LINE_SPAN = 2000
#: Refuse to slurp absurd files into memory; index or stream them instead.
MAX_SOURCE_BYTES = 256 * 1024 * 1024
#: Labels are identifier, not prose; keep them from eating the window.
MAX_LABEL_CHARS = 160

_TRANSCRIPT_KINDS = ("session_message", "tool_output")
_FILE_KINDS = ("file", "document", "repo_change")
_LOCATOR_SCHEMES = ("file", "session", "tool", "commit", "url", "test", "repo")


class PathNotAllowed(PermissionError):
    """Raised when a path falls outside every configured allowed root."""


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _field(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first populated attribute/key among *names* (tolerant)."""
    if obj is None:
        return default
    for name in names:
        if isinstance(obj, dict):
            value = obj.get(name)
        else:
            value = getattr(obj, name, None)
        if value is not None and value != "":
            return value
    return default


def _as_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default


def _clip(text: str, limit: int) -> str:
    text = str(text or "")
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


def sha256_text(text: str) -> str:
    """Lowercase hex sha256 of *text* encoded as UTF-8."""
    return hashlib.sha256((text or "").encode("utf-8", "surrogatepass")).hexdigest()


def default_hermes_home() -> Path:
    """``$HERMES_HOME`` else the platform default (mirrors sssm.config)."""
    raw = os.environ.get("HERMES_HOME", "").strip()
    if raw:
        return Path(os.path.expanduser(os.path.expandvars(raw)))
    local_appdata = os.environ.get("LOCALAPPDATA")
    if os.name == "nt" and local_appdata:
        return Path(local_appdata) / "hermes"
    return Path.home() / ".hermes"


def resolve_path(raw: Any, hermes_home: Any = None) -> Path:
    """Expand ``~``/``$VARS``; anchor relative paths at *hermes_home*."""
    text = os.path.expanduser(os.path.expandvars(str(raw)))
    path = Path(text)
    if not path.is_absolute():
        path = Path(hermes_home or default_hermes_home()) / path
    return path


def line_number_at(text: str, offset: int) -> int:
    """1-based line number of a character *offset*."""
    return text.count("\n", 0, max(0, int(offset))) + 1


def _offset_of_line(text: str, line: int) -> int:
    """Character offset where 1-based *line* begins (clamped to EOF)."""
    line = max(1, int(line))
    index = 0
    for _ in range(line - 1):
        newline = text.find("\n", index)
        if newline == -1:
            return len(text)
        index = newline + 1
    return index


def _file_label(path: Path, home: Path) -> str:
    try:
        rel = path.resolve().relative_to(Path(home).resolve())
    except (ValueError, OSError):
        rel = None
    name = rel.as_posix() if rel is not None else path.as_posix()
    return "file:" + _clip(name, MAX_LABEL_CHARS - 6)


def _split_locator(locator: str) -> Tuple[str, str]:
    """Split ``scheme:rest`` only for the schemes SSSM actually emits."""
    locator = str(locator or "").strip()
    if not locator or ":" not in locator:
        return "", locator
    head, tail = locator.split(":", 1)
    head = head.strip().lower()
    if head in _LOCATOR_SCHEMES:
        return head, tail.strip()
    return "", locator


def _parse_session_locator(rest: str) -> Tuple[str, Optional[int]]:
    """``<sid>#<row>`` -> (sid, row); row only when it is numeric."""
    rest = str(rest or "").strip()
    if "#" not in rest:
        return rest, None
    sid, _, tail = rest.rpartition("#")
    row = _as_int(tail)
    return sid.strip(), row


# --------------------------------------------------------------------------- #
# windows
# --------------------------------------------------------------------------- #
@dataclass
class Window:
    """One framed slice of a larger source; ``len(window) <= cap``."""

    text: str
    body: str
    start: int
    end: int
    total_chars: int
    line_start: Optional[int]
    line_end: Optional[int]
    next_start: Optional[int]
    next_lines: Optional[Tuple[int, int]]
    truncated: bool

    def __len__(self) -> int:
        return len(self.text)


def _char_header(label: str, start: int, end: int, total: int, want: int) -> str:
    if total <= 0:
        return f"[sssm {label} | empty source]"
    if end >= total:
        nxt = "end of source"
    else:
        nxt = f"next: --start {end} --chars {want}"
    return f"[sssm {label} | chars {start}-{end} of {total} | {nxt}]"


def _line_header(
    label: str,
    a: int,
    b: int,
    total_lines: int,
    char_start: int,
    char_end: int,
    total_chars: int,
    next_hint: str,
) -> str:
    return (
        f"[sssm {label} | lines {a}-{b} of {total_lines} | "
        f"chars {char_start}-{char_end} of {total_chars} | {next_hint}]"
    )


def _normalise_cap(cap: Any) -> int:
    value = _as_int(cap, HARD_CAP_CHARS) or HARD_CAP_CHARS
    return max(1, min(int(value), HARD_CAP_CHARS))


def window_chars(
    text: str,
    start: int = 0,
    chars: Optional[int] = None,
    *,
    label: str = "text",
    cap: int = HARD_CAP_CHARS,
) -> Window:
    """Character window: header + at most ``cap`` total characters."""
    text = text or ""
    total = len(text)
    label = _clip(str(label or "text"), MAX_LABEL_CHARS)
    cap = _normalise_cap(cap)
    if total == 0:
        return Window(
            text=f"[sssm {label} | empty source]",
            body="",
            start=0,
            end=0,
            total_chars=0,
            line_start=None,
            line_end=None,
            next_start=None,
            next_lines=None,
            truncated=False,
        )
    start = max(0, min(_as_int(start, 0) or 0, total))
    want = _as_int(chars, DEFAULT_WINDOW_CHARS) or DEFAULT_WINDOW_CHARS
    want = max(1, min(int(want), cap))
    budget = max(0, cap - len(_char_header(label, start, start, total, want)) - 2)
    body = text[start : start + budget]
    end = start + len(body)
    header = _char_header(label, start, end, total, want)
    overflow = len(header) + 1 + len(body) - cap
    while overflow > 0 and body:
        body = body[: len(body) - min(overflow, len(body))]
        end = start + len(body)
        header = _char_header(label, start, end, total, want)
        overflow = len(header) + 1 + len(body) - cap
    return Window(
        text=header + "\n" + body,
        body=body,
        start=start,
        end=end,
        total_chars=total,
        line_start=line_number_at(text, start),
        line_end=line_number_at(text, max(start, end - 1)) if body else line_number_at(text, start),
        next_start=end if end < total else None,
        next_lines=None,
        truncated=end < total,
    )


def window_lines(
    text: str,
    line_start: int = 1,
    line_end: Optional[int] = None,
    *,
    label: str = "text",
    cap: int = HARD_CAP_CHARS,
) -> Window:
    """Line window (1-based, inclusive), shrinking by whole lines to fit."""
    text = text or ""
    label = _clip(str(label or "text"), MAX_LABEL_CHARS)
    cap = _normalise_cap(cap)
    if not text:
        return Window(
            text=f"[sssm {label} | empty source]",
            body="",
            start=0,
            end=0,
            total_chars=0,
            line_start=None,
            line_end=None,
            next_start=None,
            next_lines=None,
            truncated=False,
        )
    lines = text.splitlines(keepends=True)
    total_lines = len(lines)
    offsets = [0] * (total_lines + 1)
    for index, line in enumerate(lines):
        offsets[index + 1] = offsets[index] + len(line)
    total_chars = offsets[-1]

    a = max(1, _as_int(line_start, 1) or 1)
    if a > total_lines:
        a = total_lines
    b = total_lines if line_end is None else (_as_int(line_end, a) or a)
    b = max(a, min(b, total_lines))
    span = b - a + 1
    if span > MAX_LINE_SPAN:
        span = MAX_LINE_SPAN
        b = min(total_lines, a + span - 1)

    body = text[offsets[a - 1] : offsets[b]]
    header = _line_header(
        label, a, b, total_lines, offsets[a - 1], offsets[b], total_chars,
        f"next: --lines {b + 1}:{min(total_lines, b + span)}" if b < total_lines else "end of source",
    )
    while len(header) + 1 + len(body) > cap and b > a:
        b -= 1
        body = text[offsets[a - 1] : offsets[b]]
        header = _line_header(
            label, a, b, total_lines, offsets[a - 1], offsets[b], total_chars,
            f"next: --lines {b + 1}:{min(total_lines, b + span)}" if b < total_lines else "end of source",
        )
    if len(header) + 1 + len(body) > cap:
        # A single line longer than the cap: trim the body, then let the
        # header point at the next *character*, not the next line.
        body = body[: max(0, cap - len(header) - 1)]
        header = _line_header(
            label, a, b, total_lines, offsets[a - 1], offsets[a - 1] + len(body), total_chars,
            f"next: --start {offsets[a - 1] + len(body)} --chars {cap}",
        )
        while len(header) + 1 + len(body) > cap and body:
            body = body[:-1]
            header = _line_header(
                label, a, b, total_lines, offsets[a - 1], offsets[a - 1] + len(body), total_chars,
                f"next: --start {offsets[a - 1] + len(body)} --chars {cap}",
            )
    end_offset = offsets[a - 1] + len(body)
    return Window(
        text=header + "\n" + body,
        body=body,
        start=offsets[a - 1],
        end=end_offset,
        total_chars=total_chars,
        line_start=a,
        line_end=b,
        next_start=end_offset if end_offset < total_chars else None,
        next_lines=(b + 1, min(total_lines, b + span)) if b < total_lines else None,
        truncated=b < total_lines,
    )


def excerpt(
    text: str,
    start: int = 0,
    chars: Optional[int] = None,
    *,
    label: str = "text",
    cap: int = HARD_CAP_CHARS,
) -> str:
    """Bounded character excerpt with a header naming the next window.

    Never returns more than :data:`HARD_CAP_CHARS` (8000) characters, even
    when ``chars`` asks for more.
    """
    return window_chars(text, start, chars, label=label, cap=cap).text


def excerpt_lines(
    text: str,
    line_start: int = 1,
    line_end: Optional[int] = None,
    *,
    label: str = "text",
    cap: int = HARD_CAP_CHARS,
) -> str:
    """Bounded line excerpt (``--lines A:B``); same 8000-char ceiling."""
    return window_lines(text, line_start, line_end, label=label, cap=cap).text


# --------------------------------------------------------------------------- #
# resolved / broken records
# --------------------------------------------------------------------------- #
@dataclass
class ResolvedEvidence:
    """A ref successfully resolved to a bounded window of real text."""

    ref: Any
    kind: str
    locator: str
    source: str
    text: str
    body: str
    start: int
    end: int
    total_chars: int
    sha256: str
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    message_row_id: Optional[int] = None
    session_id: Optional[str] = None
    expected_sha256: str = ""
    verified: Optional[bool] = None
    quote_present: Optional[bool] = None
    truncated: bool = False
    next_start: Optional[int] = None
    next_lines: Optional[Tuple[int, int]] = None

    @property
    def ok(self) -> bool:
        return True

    def to_dict(self) -> dict:
        return {
            "ok": True,
            "kind": self.kind,
            "locator": self.locator,
            "source": self.source,
            "start": self.start,
            "end": self.end,
            "total_chars": self.total_chars,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "message_row_id": self.message_row_id,
            "session_id": self.session_id,
            "sha256": self.sha256,
            "verified": self.verified,
            "quote_present": self.quote_present,
            "truncated": self.truncated,
            "next_start": self.next_start,
            "next_lines": self.next_lines,
        }

    def __str__(self) -> str:
        return self.text

    def __len__(self) -> int:
        return len(self.text)


@dataclass
class BrokenReference:
    """A ref that cannot be resolved honestly, with the reason why."""

    ref: Any
    reason: str
    locator: str = ""
    path: str = ""
    detail: str = ""

    @property
    def ok(self) -> bool:
        return False

    def to_dict(self) -> dict:
        return {
            "ok": False,
            "reason": self.reason,
            "locator": self.locator,
            "path": self.path,
            "detail": self.detail,
        }

    def __str__(self) -> str:
        tail = f" | {self.path or self.locator}" if (self.path or self.locator) else ""
        detail = f" | {self.detail}" if self.detail else ""
        return f"[sssm broken reference | {self.reason}{tail}{detail}]"


# --------------------------------------------------------------------------- #
# sqlite transcript access (read-only)
# --------------------------------------------------------------------------- #
def open_readonly(db_path: Any) -> sqlite3.Connection:
    """Open a SQLite file read-only (URI mode), falling back to plain open."""
    path = Path(db_path)
    try:
        return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2.0)
    except (sqlite3.Error, ValueError):
        return sqlite3.connect(str(path), timeout=2.0)


def _candidate_dbs(home: Path) -> list:
    root = Path(home)
    found = []
    for name in ("state.db", "sessions.db", "hermes.db"):
        candidate = root / name
        if candidate.is_file():
            found.append(candidate)
    profiles = root / "profiles"
    if profiles.is_dir():
        try:
            found.extend(sorted(p for p in profiles.glob("*/state.db") if p.is_file()))
        except OSError:
            pass
    return found


def _table_columns(conn: sqlite3.Connection) -> set:
    try:
        return {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
    except sqlite3.Error:
        return set()


def _fetch_message(
    db_path: Path,
    *,
    row: Optional[int] = None,
    tool_call_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Optional[Tuple[str, str, str, str]]:
    """Return ``(content, session_id, message_key, role)`` for one message."""
    try:
        conn = open_readonly(db_path)
    except sqlite3.Error:
        return None
    try:
        columns = _table_columns(conn)
        if not columns or "content" not in columns:
            return None
        content_expr = "COALESCE(NULLIF(content, ''), NULLIF(api_content, ''), '')" if "api_content" in columns else "COALESCE(content, '')"

        predicates = []
        params: list = []
        if tool_call_id and "tool_call_id" in columns:
            predicates.append("tool_call_id = ?")
            params.append(str(tool_call_id))
        if row is not None and "id" in columns:
            # Only fall back to the row id when the tool-call lookup is absent.
            if not predicates:
                predicates.append("id = ?")
                params.append(int(row))
        if not predicates:
            return None
        if session_id and "session_id" in columns:
            predicates.append("session_id = ?")
            params.append(str(session_id))

        session_expr = "session_id" if "session_id" in columns else "''"
        if "message_uid" in columns:
            key_expr = "COALESCE(message_uid, CAST(id AS TEXT))" if "id" in columns else "message_uid"
        elif "id" in columns:
            key_expr = "CAST(id AS TEXT)"
        else:
            key_expr = "''"
        role_expr = "role" if "role" in columns else "''"
        order = " ORDER BY id DESC" if "id" in columns else ""
        sql = (
            f"SELECT {content_expr}, {session_expr}, {key_expr}, {role_expr} "
            f"FROM messages WHERE {' AND '.join(predicates)}{order} LIMIT 1"
        )
        record = conn.execute(sql, params).fetchone()
        if not record:
            return None
        return (
            str(record[0] or ""),
            str(record[1] or ""),
            str(record[2] or ""),
            str(record[3] or ""),
        )
    except sqlite3.Error:
        return None
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# resolvers
# --------------------------------------------------------------------------- #
def resolve_ref(
    ref: Any,
    hermes_home: Any = None,
    *,
    chars: Optional[int] = None,
    cap: int = HARD_CAP_CHARS,
    db_path: Any = None,
) -> Any:
    """Resolve *ref* to :class:`ResolvedEvidence` or :class:`BrokenReference`."""
    home = Path(hermes_home or default_hermes_home())
    kind = str(_field(ref, "kind", default="") or "").strip().lower()
    locator = str(_field(ref, "locator", default="") or "").strip()
    scheme, rest = _split_locator(locator)
    path_text = str(_field(ref, "path", default="") or "").strip()
    if not path_text and scheme == "file":
        path_text = rest

    if _field(ref, "missing", default=False):
        return BrokenReference(ref, "ref is marked missing", locator=locator, path=path_text)

    if path_text:
        return _resolve_file(ref, home, path_text, locator=locator, chars=chars, cap=cap)

    if kind in _TRANSCRIPT_KINDS or scheme in ("session", "tool"):
        resolved = _resolve_transcript(ref, home, scheme=scheme, rest=rest, locator=locator,
                                       chars=chars, cap=cap, db_path=db_path)
        if resolved is not None:
            return resolved

    if scheme == "url" or kind == "url":
        return BrokenReference(
            ref, "url evidence needs the network; not resolvable offline",
            locator=locator or path_text,
        )
    if scheme == "commit" or kind == "repo_change":
        return BrokenReference(
            ref, "commit/repo_change evidence needs repository history, not a file window",
            locator=locator,
        )
    if kind == "test_run" or scheme == "test":
        return BrokenReference(
            ref, "test_run evidence carries no message row; resolve its output_evidence instead",
            locator=locator,
        )
    if not path_text and locator and not scheme:
        # A bare locator that looks like a path (ArtifactRef-style input).
        return _resolve_file(ref, home, locator, locator=locator, chars=chars, cap=cap)

    return BrokenReference(
        ref, "ref has no resolvable locator", locator=locator, path=path_text,
        detail=f"kind={kind!r}",
    )


def _resolve_file(
    ref: Any,
    home: Path,
    raw_path: str,
    *,
    locator: str,
    chars: Optional[int],
    cap: int,
) -> Any:
    path = resolve_path(raw_path, home)
    try:
        path = path.resolve()
    except OSError:
        path = path.absolute()
    label = _file_label(path, home)
    if not path.exists():
        return BrokenReference(ref, "file not found", locator=locator, path=str(path))
    if path.is_dir():
        return BrokenReference(ref, "path is a directory, not a file", locator=locator, path=str(path))
    try:
        size = path.stat().st_size
    except OSError as exc:
        return BrokenReference(ref, "file is not stat-able", locator=locator, path=str(path), detail=str(exc))
    if size > MAX_SOURCE_BYTES:
        return BrokenReference(
            ref, f"file too large to resolve directly ({size} bytes > {MAX_SOURCE_BYTES})",
            locator=locator, path=str(path),
            detail="index a directory or stream it instead",
        )
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return BrokenReference(ref, "file is unreadable", locator=locator, path=str(path), detail=str(exc))

    line_start = _as_int(_field(ref, "line_start"))
    line_end = _as_int(_field(ref, "line_end"))
    if line_start is not None and line_end is not None:
        window = window_lines(text, line_start, line_end, label=label, cap=cap)
    elif line_start is not None:
        window = window_chars(text, _offset_of_line(text, line_start), chars, label=label, cap=cap)
    else:
        window = window_chars(text, 0, chars, label=label, cap=cap)

    actual = sha256_text(text)
    expected = str(_field(ref, "sha256", default="") or "").strip().lower()
    quote = str(_field(ref, "quote", default="") or "")
    return ResolvedEvidence(
        ref=ref,
        kind="file",
        locator=locator or f"file:{path}",
        source=str(path),
        text=window.text,
        body=window.body,
        start=window.start,
        end=window.end,
        total_chars=window.total_chars,
        sha256=actual,
        line_start=window.line_start,
        line_end=window.line_end,
        expected_sha256=expected,
        verified=(actual == expected) if expected else None,
        quote_present=(quote in window.text) if quote else None,
        truncated=window.truncated,
        next_start=window.next_start,
        next_lines=window.next_lines,
    )


def _resolve_transcript(
    ref: Any,
    home: Path,
    *,
    scheme: str,
    rest: str,
    locator: str,
    chars: Optional[int],
    cap: int,
    db_path: Any = None,
) -> Optional[Any]:
    session_id = str(_field(ref, "session_id", default="") or "").strip()
    row = _as_int(_field(ref, "message_row_id"))
    tool_call_id = str(_field(ref, "tool_call_id", default="") or "").strip()

    if scheme == "session":
        loc_sid, loc_row = _parse_session_locator(rest)
        session_id = session_id or loc_sid
        if row is None:
            row = loc_row
    elif scheme == "tool" and not tool_call_id:
        tool_call_id = rest

    if row is None and not tool_call_id:
        return None  # let the caller fall through to a clearer BrokenReference

    databases = [Path(db_path)] if db_path else _candidate_dbs(home)
    if not databases:
        return BrokenReference(
            ref, "no transcript database found", locator=locator,
            detail=f"looked for state.db under {home}",
        )
    searched = []
    for database in databases:
        searched.append(str(database))
        if not Path(database).is_file():
            continue
        record = _fetch_message(
            Path(database), row=row, tool_call_id=tool_call_id or None, session_id=session_id or None,
        )
        if record is None:
            continue
        content, sid, key, _role = record
        if not content:
            return BrokenReference(
                ref, "transcript message has no textual content",
                locator=locator, detail=f"{database}#{key}",
            )
        label = f"session:{sid or session_id or '?'}#{key or row}"
        window = window_chars(content, 0, chars, label=label, cap=cap)
        actual = sha256_text(content)
        expected = str(_field(ref, "sha256", default="") or "").strip().lower()
        quote = str(_field(ref, "quote", default="") or "")
        return ResolvedEvidence(
            ref=ref,
            kind="tool_output" if tool_call_id else "session_message",
            locator=locator or f"session:{sid}#{key}",
            source=f"{database}#{key}",
            text=window.text,
            body=window.body,
            start=window.start,
            end=window.end,
            total_chars=window.total_chars,
            sha256=actual,
            message_row_id=_as_int(key, row),
            session_id=sid or session_id,
            expected_sha256=expected,
            verified=(actual == expected) if expected else None,
            quote_present=(quote in window.text) if quote else None,
            truncated=window.truncated,
            next_start=window.next_start,
            next_lines=window.next_lines,
        )
    return BrokenReference(
        ref, "transcript message not found", locator=locator,
        detail=f"searched: {'; '.join(searched)}",
    )


__all__ = [
    "DEFAULT_WINDOW_CHARS",
    "HARD_CAP_CHARS",
    "MAX_LINE_SPAN",
    "MAX_SOURCE_BYTES",
    "PathNotAllowed",
    "Window",
    "ResolvedEvidence",
    "BrokenReference",
    "sha256_text",
    "default_hermes_home",
    "resolve_path",
    "line_number_at",
    "window_chars",
    "window_lines",
    "excerpt",
    "excerpt_lines",
    "resolve_ref",
    "open_readonly",
]
