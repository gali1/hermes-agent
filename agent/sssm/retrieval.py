"""Selective, bounded retrieval over indexed files and Hermes transcripts.

Three things live here:

* :class:`EvidenceRetriever` — an in-memory keyword index over local files
  and transcript messages, with :meth:`search` for ranked hits.
* :meth:`EvidenceRetriever.selective_read` — the ``doc-read`` primitive: a
  window of at most :data:`agent.sssm.evidence.HARD_CAP_CHARS` (8000)
  characters, with a header naming the next window.
* :meth:`EvidenceRetriever.iterative_search` — search -> read a window ->
  follow names/identifiers found there -> search again, bounded by rounds.

Every read is confined to ``allowed_roots``; paths outside them raise
:class:`agent.sssm.evidence.PathNotAllowed` (tools turn that into a refusal).

Stdlib only: os, re, sqlite3, hashlib (plus pathlib/dataclasses/typing).
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

try:  # normal package import
    from .evidence import (
        DEFAULT_WINDOW_CHARS,
        HARD_CAP_CHARS,
        MAX_SOURCE_BYTES,
        BrokenReference,
        EvidenceRef,
        PathNotAllowed,
        ResolvedEvidence,
        Window,
        default_hermes_home,
        line_number_at,
        open_readonly,
        resolve_path,
        resolve_ref,
        sha256_text,
        window_chars,
        window_lines,
    )
except ImportError:  # pragma: no cover - direct-path import (smoke scripts)
    from evidence import (  # type: ignore[no-redef]
        DEFAULT_WINDOW_CHARS,
        HARD_CAP_CHARS,
        MAX_SOURCE_BYTES,
        BrokenReference,
        EvidenceRef,
        PathNotAllowed,
        ResolvedEvidence,
        Window,
        default_hermes_home,
        line_number_at,
        open_readonly,
        resolve_path,
        resolve_ref,
        sha256_text,
        window_chars,
        window_lines,
    )

#: Text-bearing file suffixes indexed by :meth:`EvidenceRetriever.index_dir`.
TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".cfg", ".ini",
    ".sh", ".ps1", ".sql", ".csv", ".log", ".rst", ".js", ".ts", ".tsx",
    ".jsx", ".html", ".css", ".xml",
}
SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", ".next",
    ".turbo", ".idea", ".vs",
}
#: Cap on transcript content kept in memory per message (search still works).
MAX_INDEX_CONTENT = 20000
#: Cap on how many messages a single index pass loads per database.
DEFAULT_MESSAGE_LIMIT = 2000

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "was", "were",
    "are", "but", "not", "you", "all", "any", "can", "has", "have", "its",
    "our", "out", "per", "via", "when", "where", "which", "while", "will",
    "would", "there", "their", "then", "than", "them", "these", "those",
    "been", "being", "both", "each", "more", "most", "other", "some", "such",
    "only", "over", "under", "about", "after", "before", "between", "during",
    "within", "without", "also", "just", "like", "make", "made", "many",
    "much", "very", "what", "who", "why", "how", "use", "used", "using",
    "does", "did", "done", "get", "got", "one", "two", "may", "might",
}

_FOLLOW_PATTERNS = (
    r"`([^`\n]{4,80})`",
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){1,5})\b",
    r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+){1,5})\b",
    r"\b([A-Za-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]{2,})\b",
    r"\b([A-Za-z0-9_./-]+\.(?:py|md|json|toml|yaml|yml|txt|sql|sh|ps1|js|ts))\b",
)


# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #
@dataclass
class IndexedFile:
    path: Path
    text: str
    sha256: str
    size: int
    mtime_ns: int = 0

    @property
    def line_count(self) -> int:
        return self.text.count("\n") + (1 if self.text and not self.text.endswith("\n") else 0)


@dataclass
class IndexedTranscript:
    db: str
    message_row_id: Optional[int]
    message_uid: str
    session_id: str
    role: str
    content: str
    timestamp: float = 0.0
    sha256: str = ""
    truncated: bool = False

    @property
    def message_id(self) -> str:
        return self.message_uid or (str(self.message_row_id) if self.message_row_id is not None else "")


@dataclass
class Hit:
    """One ranked search result, convertible back to an EvidenceRef."""

    kind: str                       # "file" | "transcript"
    path: str
    line: int
    score: float
    snippet: str
    message_row_id: Optional[int] = None
    session_id: Optional[str] = None
    message_uid: str = ""
    # Provenance: content hash of the indexed source at index time, the raw
    # identifier/phrase matched verbatim, and how many times it occurs.  A
    # caller can hand ``ref()`` to evidence.resolve_ref and get ``verified``
    # back without trusting the index.
    sha256: str = ""
    exact: bool = False
    occurrences: int = 0

    @property
    def evidence_id(self) -> str:
        seed = f"{self.kind}:{self.path}:{self.line}:{self.message_row_id or self.message_uid}"
        return "ev_" + hashlib.sha256(seed.encode("utf-8", "replace")).hexdigest()[:12]

    def ref(self) -> Any:
        """Build the schema-correct :class:`EvidenceRef` for this hit."""
        if self.kind == "transcript":
            key = self.message_uid or (str(self.message_row_id) if self.message_row_id is not None else "?")
            return EvidenceRef(
                id=self.evidence_id,
                kind="session_message",
                locator=f"session:{self.session_id or ''}#{key}",
                session_id=self.session_id or "",
                message_row_id=self.message_row_id,
                sha256=self.sha256 or self.sha256_of_snippet(),
                resolver_hint="messages row",
            )
        return EvidenceRef(
            id=self.evidence_id,
            kind="file",
            locator=f"file:{self.path}",
            path=self.path,
            line_start=self.line,
            line_end=self.line,
            sha256=self.sha256,
        )

    def sha256_of_snippet(self) -> str:
        # Not the whole message hash (the index may have truncated content);
        # resolve_ref recomputes the authoritative hash from the real row.
        return ""

    def format(self) -> str:
        head = f"{self.path}:{self.line}  score={self.score:.2f}  kind={self.kind}"
        return head + (f"\n   {self.snippet}" if self.snippet else "")


@dataclass
class ExpansionStep:
    """One round of iterative search: query -> hits -> window -> followed terms."""

    round: int
    query: str
    hits: list = field(default_factory=list)
    source: Optional[str] = None
    read_chars: int = 0
    followed: list = field(default_factory=list)
    note: str = ""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _unique_resolved(paths: Iterable[Any]) -> tuple:
    seen = []
    for raw in paths:
        try:
            candidate = Path(raw).expanduser().resolve()
        except OSError:
            candidate = Path(raw).absolute()
        if candidate not in seen:
            seen.append(candidate)
    return tuple(seen)


def _terms(query: str) -> list:
    """Lowercased keyword terms, order preserved, stopwords dropped."""
    raw = re.findall(r"[A-Za-z0-9_]+", str(query or "").lower())
    out = []
    for term in raw:
        if len(term) < 2 or term in _STOPWORDS:
            continue
        if term not in out:
            out.append(term)
    return out


def _snippet(text: str, position: int, width: int = 220) -> str:
    if not text:
        return ""
    start = text.rfind("\n", 0, max(0, position)) + 1
    end = text.find("\n", max(0, position))
    if end == -1:
        end = len(text)
    line = text[start:end].strip()
    if len(line) <= width:
        return line
    cut = max(0, min(position - start, len(line) - width))
    piece = line[cut : cut + width].strip()
    return ("…" if cut > 0 else "") + piece + "…"


def parse_lines(value: Any) -> tuple:
    """Parse ``--lines`` input into ``(start, end_or_None)`` (1-based)."""
    if value is None:
        return (1, None)
    if isinstance(value, dict):
        return parse_lines(value.get("lines", value))
    if isinstance(value, (list, tuple)):
        numbers: list = []
        for item in value:
            number = _as_positive(item)
            if number is not None:
                numbers.append(number)
        if len(numbers) >= 2:
            return (numbers[0], max(numbers[0], numbers[1]))
        if len(numbers) == 1:
            return (numbers[0], numbers[0])
        return (1, None)
    if isinstance(value, bool):
        return (1, None)
    if isinstance(value, int):
        n = max(1, value)
        return (n, n)
    text = str(value).strip().strip("[]()")
    if not text:
        return (1, None)
    match = re.match(r"^(\d+)\s*(?:[:,\-–]\s*(\d+))?$", text)
    if not match:
        raise ValueError(f"invalid line range {value!r}; expected 'A:B' or 'A-B'")
    start = max(1, int(match.group(1)))
    if match.group(2) is None:
        return (start, None)
    return (start, max(start, int(match.group(2))))


def _as_positive(value: Any) -> Optional[int]:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 1 else None


# --------------------------------------------------------------------------- #
# retriever
# --------------------------------------------------------------------------- #
class EvidenceRetriever:
    """Keyword index + bounded selective reads over one Hermes home."""

    def __init__(
        self,
        hermes_home: Any = None,
        allowed_roots: Optional[Sequence[Any]] = None,
        *,
        max_window: int = HARD_CAP_CHARS,
    ) -> None:
        self.hermes_home = Path(hermes_home or default_hermes_home()).expanduser()
        roots = [self.hermes_home]
        if allowed_roots:
            roots.extend(allowed_roots)
        else:
            roots.append(Path.cwd())
        self.allowed_roots = _unique_resolved(roots)
        self.max_window = max(1, min(int(max_window or HARD_CAP_CHARS), HARD_CAP_CHARS))
        self._files: dict = {}
        self._messages: dict = {}
        self._transcript_dbs: list = []
        self.stats = {"searches": 0, "reads": 0, "refused": 0, "indexed_files": 0, "indexed_messages": 0}

    # -- index state ----------------------------------------------------- #
    @property
    def indexed_files(self) -> int:
        return len(self._files)

    @property
    def indexed_messages(self) -> int:
        return len(self._messages)

    @property
    def has_index(self) -> bool:
        return bool(self._files or self._messages)

    def state(self) -> dict:
        return {
            "home": str(self.hermes_home),
            "allowed_roots": [str(root) for root in self.allowed_roots],
            "indexed_files": self.indexed_files,
            "indexed_messages": self.indexed_messages,
            "transcript_dbs": list(self._transcript_dbs),
            "window": {"default_chars": DEFAULT_WINDOW_CHARS, "hard_cap": HARD_CAP_CHARS,
                       "max_window": self.max_window},
            "stats": dict(self.stats),
        }

    # -- path safety ----------------------------------------------------- #
    def is_allowed(self, path: Any) -> bool:
        try:
            candidate = resolve_path(path, self.hermes_home).resolve()
        except OSError:
            return False
        for root in self.allowed_roots:
            try:
                candidate.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def _checked(self, path: Any) -> Path:
        candidate = resolve_path(path, self.hermes_home)
        try:
            candidate = candidate.resolve()
        except OSError:
            candidate = candidate.absolute()
        if not any(_is_within(candidate, root) for root in self.allowed_roots):
            self.stats["refused"] += 1
            roots = ", ".join(str(root) for root in self.allowed_roots)
            raise PathNotAllowed(f"path {candidate} is outside allowed roots ({roots})")
        return candidate

    # -- indexing -------------------------------------------------------- #
    def index_file(self, path: Any, *, max_bytes: int = MAX_SOURCE_BYTES) -> IndexedFile:
        resolved = self._checked(path)
        if resolved.is_dir():
            self.index_dir(resolved)
            return IndexedFile(path=resolved, text="", sha256="", size=0)
        if not resolved.is_file():
            raise FileNotFoundError(str(resolved))
        size = resolved.stat().st_size
        if size > max_bytes:
            raise ValueError(f"file too large to index ({size} bytes > {max_bytes}): {resolved}")
        text = resolved.read_text(encoding="utf-8", errors="replace")
        entry = IndexedFile(
            path=resolved,
            text=text,
            sha256=sha256_text(text),
            size=size,
            mtime_ns=resolved.stat().st_mtime_ns,
        )
        self._files[str(resolved)] = entry
        self.stats["indexed_files"] = len(self._files)
        return entry

    def index_paths(self, paths: Iterable[Any]) -> int:
        added = 0
        for path in paths:
            try:
                self.index_file(path)
                added += 1
            except (OSError, ValueError, PathNotAllowed):
                continue
        return added

    def index_dir(
        self,
        path: Any,
        *,
        suffixes: Optional[Iterable[str]] = None,
        max_files: int = 2000,
        max_depth: int = 10,
    ) -> int:
        root = self._checked(path)
        if not root.is_dir():
            raise NotADirectoryError(str(root))
        wanted = {s.lower() for s in (suffixes or TEXT_SUFFIXES)}
        added = 0
        for dirpath, dirnames, filenames in os.walk(root):
            depth = len(Path(dirpath).relative_to(root).parts)
            if depth >= max_depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
            for name in filenames:
                if added >= max_files:
                    return added
                if Path(name).suffix.lower() not in wanted:
                    continue
                try:
                    self.index_file(Path(dirpath) / name)
                    added += 1
                except (OSError, ValueError, PathNotAllowed):
                    continue
        return added

    def index_transcripts(
        self,
        db_path: Any = None,
        *,
        session_id: Optional[str] = None,
        limit: int = DEFAULT_MESSAGE_LIMIT,
    ) -> int:
        """Index recent messages (bounded) from state.db / profiles."""
        databases = [Path(db_path)] if db_path else _discover_dbs(self.hermes_home)
        added = 0
        for database in databases:
            if not Path(database).is_file():
                continue
            rows = _load_messages(Path(database), session_id=session_id, limit=limit)
            text_db = str(database)
            if text_db not in self._transcript_dbs:
                self._transcript_dbs.append(text_db)
            for row in rows:
                key = f"{text_db}#{row['message_row_id'] or row['message_uid']}"
                if key in self._messages:
                    continue
                content = row["content"]
                self._messages[key] = IndexedTranscript(
                    db=text_db,
                    message_row_id=row["message_row_id"],
                    message_uid=row["message_uid"],
                    session_id=row["session_id"],
                    role=row["role"],
                    content=content[:MAX_INDEX_CONTENT],
                    timestamp=row["timestamp"],
                    sha256=sha256_text(content),
                    truncated=len(content) > MAX_INDEX_CONTENT,
                )
                added += 1
        self.stats["indexed_messages"] = len(self._messages)
        return added

    # -- reading --------------------------------------------------------- #
    def _label(self, path: Path) -> str:
        try:
            rel = path.relative_to(self.hermes_home)
        except ValueError:
            rel = None
        name = rel.as_posix() if rel is not None else path.as_posix()
        return "file:" + (name if len(name) <= 154 else "…" + name[-153:])

    def _file_text(self, path: Path) -> str:
        key = str(path)
        entry = self._files.get(key)
        if entry is None:
            size = path.stat().st_size
            if size > MAX_SOURCE_BYTES:
                raise ValueError(f"file too large to read directly ({size} bytes): {path}")
            entry = IndexedFile(
                path=path,
                text=path.read_text(encoding="utf-8", errors="replace"),
                sha256="",
                size=size,
            )
            entry.sha256 = sha256_text(entry.text)
            self._files[key] = entry
            self.stats["indexed_files"] = len(self._files)
        return entry.text

    def selective_read(
        self,
        path: Any,
        lines: Any = None,
        start: Any = None,
        chars: Any = None,
    ) -> str:
        """Return <= 8000 characters of *path*, framed with a next-window hint.

        ``lines`` accepts ``'A:B'``/``'A-B'``/int/``[a, b]``; otherwise
        ``start`` (char offset) and ``chars`` (window size) define the window.
        Raises :class:`PathNotAllowed` outside the allowed roots.
        """
        resolved = self._checked(path)
        if not resolved.is_file():
            raise FileNotFoundError(str(resolved))
        text = self._file_text(resolved)
        self.stats["reads"] += 1
        label = self._label(resolved)
        cap = self.max_window
        if lines is not None:
            first, last = parse_lines(lines)
            window = window_lines(text, first, last, label=label, cap=cap)
        else:
            offset = 0 if start is None else max(0, int(start))
            window = window_chars(text, offset, chars, label=label, cap=cap)
        # Belt and braces: the window builders already cap, but the contract
        # is absolute, so never hand back more than the cap.
        return window.text if len(window.text) <= HARD_CAP_CHARS else window.text[:HARD_CAP_CHARS]

    def read_window(
        self,
        path: Any,
        lines: Any = None,
        start: Any = None,
        chars: Any = None,
    ) -> Window:
        """Same as :meth:`selective_read` but returns the :class:`Window`."""
        resolved = self._checked(path)
        if not resolved.is_file():
            raise FileNotFoundError(str(resolved))
        text = self._file_text(resolved)
        self.stats["reads"] += 1
        if lines is not None:
            first, last = parse_lines(lines)
            return window_lines(text, first, last, label=self._label(resolved), cap=self.max_window)
        offset = 0 if start is None else max(0, int(start))
        return window_chars(text, offset, chars, label=self._label(resolved), cap=self.max_window)

    def read_around(self, path: Any, line: int = 1, chars: Any = None) -> Window:
        """Read a window that contains *line*, with some lead-in context."""
        resolved = self._checked(path)
        if not resolved.is_file():
            raise FileNotFoundError(str(resolved))
        text = self._file_text(resolved)
        self.stats["reads"] += 1
        want = min(int(chars or DEFAULT_WINDOW_CHARS), self.max_window)
        line = max(1, int(line))
        offset = 0
        for _ in range(line - 1):
            newline = text.find("\n", offset)
            if newline == -1:
                offset = len(text)
                break
            offset = newline + 1
        start = max(0, offset - want // 4)
        if len(text) > want:
            start = min(start, len(text) - want)
        return window_chars(text, start, want, label=self._label(resolved), cap=self.max_window)

    def read_ref(self, ref: Any) -> Any:
        """Resolve an EvidenceRef through :func:`agent.sssm.evidence.resolve_ref`."""
        return resolve_ref(ref, self.hermes_home, cap=self.max_window)

    # -- search ---------------------------------------------------------- #
    def search(self, query: str, limit: int = 20, kind: Optional[str] = None) -> list:
        """Rank indexed files/messages by keyword overlap with *query*.

        An exact identifier or phrase (``DEADBEEFCAFE1234``, ``MAX_POOL_SIZE``,
        ``sssm-read-tool``) is matched verbatim first: keyword splitting would
        otherwise lose hyphenated, dotted or camel-case identifiers, so a query
        that is literally present always outranks mere keyword overlap.  Each
        source keeps its own hit — nothing is collapsed by content — so both
        sides of a contradiction, and every version of a versioned fact, remain
        retrievable.
        """
        self.stats["searches"] += 1
        terms = _terms(query)
        needle = " ".join(str(query or "").strip().split()).lower()
        if not terms and len(needle) < 3:
            return []
        phrase = " ".join(str(query or "").lower().split())
        wanted = (kind or "").strip().lower()
        if wanted in ("all", "any", ""):
            wanted = ""
        if wanted in ("message", "messages"):
            wanted = "transcript"
        hits = []
        if wanted in ("", "file"):
            for entry in self._files.values():
                hit = _score(
                    entry.text, terms, phrase, str(entry.path), "file",
                    message_row_id=None, session_id=None, message_uid="",
                    path_bonus=entry.path.name.lower(), needle=needle,
                    source_sha=entry.sha256,
                )
                if hit is not None:
                    hits.append(hit)
        if wanted in ("", "transcript", "session_message", "tool_output"):
            for message in self._messages.values():
                hit = _score(
                    message.content, terms, phrase,
                    f"{message.db}#{message.message_id}", "transcript",
                    message_row_id=message.message_row_id,
                    session_id=message.session_id,
                    message_uid=message.message_uid,
                    needle=needle, source_sha=message.sha256,
                )
                if hit is not None:
                    hits.append(hit)
        hits.sort(key=lambda h: (not h.exact, -h.score, h.path, h.line))
        return hits[: max(1, int(limit or 20))]

    # -- iterative expansion --------------------------------------------- #
    def follow_terms(self, text: str, exclude: Iterable[str] = ()) -> list:
        """Names/identifiers worth searching next (bounded, deduped)."""
        text = str(text or "")
        seen = {str(item).strip().lower() for item in exclude}
        found: list = []
        for pattern in _FOLLOW_PATTERNS:
            for match in re.finditer(pattern, text):
                term = match.group(1).strip().strip("`'\".,;:()[]{}<>")
                low = term.lower()
                if len(term) < 4 or low in seen or low in _STOPWORDS:
                    continue
                if low.isdigit():
                    continue
                seen.add(low)
                found.append(term)
                if len(found) >= 12:
                    return found
        return found

    def iterative_search(
        self,
        query: str,
        *,
        rounds: int = 3,
        limit: int = 5,
        chars: Optional[int] = None,
        follow: int = 2,
    ) -> list:
        """search -> read window -> follow terms -> search, bounded by *rounds*."""
        steps: list = []
        frontier = [str(query)]
        seen_queries = {" ".join(str(query).lower().split())}
        read_sources: set = set()
        for index in range(1, max(1, int(rounds)) + 1):
            if not frontier:
                break
            current = frontier.pop(0)
            hits = self.search(current, limit=limit)
            step = ExpansionStep(round=index, query=current, hits=hits)
            if hits:
                best = hits[0]
                step.source = f"{best.path}:{best.line}" if best.kind == "file" else f"{best.path}#{best.message_uid or best.message_row_id}"
                try:
                    if best.kind == "transcript":
                        resolved = self.read_ref(best.ref())
                        if isinstance(resolved, ResolvedEvidence):
                            window_text = resolved.text
                        else:
                            window_text = ""
                            step.note = getattr(resolved, "reason", "unresolved")
                    else:
                        window = self.read_around(best.path, best.line, chars)
                        window_text = window.text
                    step.read_chars = len(window_text)
                    key = (step.source, step.read_chars)
                    if window_text and key not in read_sources:
                        read_sources.add(key)
                        step.followed = self.follow_terms(window_text, exclude=_terms(current))[: max(0, int(follow))]
                        for term in step.followed:
                            low = " ".join(term.lower().split())
                            if low not in seen_queries:
                                seen_queries.add(low)
                                frontier.append(term)
                except (PathNotAllowed, OSError, ValueError) as exc:
                    step.note = f"{type(exc).__name__}: {exc}"
            steps.append(step)
        return steps


# --------------------------------------------------------------------------- #
# module helpers
# --------------------------------------------------------------------------- #
def _is_within(candidate: Path, root: Path) -> bool:
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False


def _discover_dbs(home: Path) -> list:
    found = []
    for name in ("state.db", "sessions.db", "hermes.db"):
        candidate = Path(home) / name
        if candidate.is_file():
            found.append(candidate)
    profiles = Path(home) / "profiles"
    if profiles.is_dir():
        try:
            found.extend(sorted(p for p in profiles.glob("*/state.db") if p.is_file()))
        except OSError:
            pass
    return found


def _load_messages(db: Path, *, session_id: Optional[str] = None, limit: int = DEFAULT_MESSAGE_LIMIT) -> list:
    """Recent transcript rows as dicts; [] when the table is absent/broken."""
    try:
        conn = open_readonly(db)
    except sqlite3.Error:
        return []
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
        if not columns or "content" not in columns:
            return []
        content_expr = (
            "COALESCE(NULLIF(content, ''), NULLIF(api_content, ''), '')"
            if "api_content" in columns else "COALESCE(content, '')"
        )
        row_expr = "id" if "id" in columns else "NULL"
        uid_expr = "COALESCE(message_uid, '')" if "message_uid" in columns else "''"
        session_expr = "COALESCE(session_id, '')" if "session_id" in columns else "''"
        role_expr = "COALESCE(role, '')" if "role" in columns else "''"
        time_expr = "COALESCE(timestamp, 0)" if "timestamp" in columns else "0"
        where = ["COALESCE(content, '') != ''"] if "content" in columns else []
        params: list = []
        if session_id and "session_id" in columns:
            where.append("session_id = ?")
            params.append(str(session_id))
        order = " ORDER BY id DESC" if "id" in columns else ""
        sql = (
            f"SELECT {row_expr}, {uid_expr}, {session_expr}, {role_expr}, "
            f"{content_expr}, {time_expr} FROM messages"
            + (f" WHERE {' AND '.join(where)}" if where else "")
            + order
            + " LIMIT ?"
        )
        params.append(max(1, int(limit)))
        out = []
        for row in conn.execute(sql, params):
            out.append({
                "message_row_id": int(row[0]) if isinstance(row[0], int) else None,
                "message_uid": str(row[1] or ""),
                "session_id": str(row[2] or ""),
                "role": str(row[3] or ""),
                "content": str(row[4] or ""),
                "timestamp": float(row[5] or 0.0),
            })
        return out
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def _score(
    text: str,
    terms: Sequence[str],
    phrase: str,
    path: str,
    kind: str,
    *,
    message_row_id: Optional[int],
    session_id: Optional[str],
    message_uid: str,
    path_bonus: str = "",
    needle: str = "",
    source_sha: str = "",
) -> Optional[Hit]:
    lower = text.lower()
    first = None
    score = 0.0
    for term in terms:
        count = lower.count(term)
        if not count:
            continue
        score += count * (1.0 + min(len(term), 12) / 10.0)
        position = lower.find(term)
        if first is None or position < first:
            first = position
    if phrase and len(terms) > 1:
        count = lower.count(phrase)
        if count:
            score += 5.0 * count
            position = lower.find(phrase)
            if first is None or position < first:
                first = position
    exact = False
    occurrences = 0
    if needle and len(needle) >= 3:
        count = lower.count(needle)
        if count:
            # Verbatim presence beats any amount of keyword overlap, and the
            # verbatim occurrence is the anchor the window must be built on —
            # an earlier partial keyword match ("head" in "# head log") must
            # not decide the reported line.
            exact = True
            occurrences = count
            score += 20.0 + 5.0 * count
            first = lower.find(needle)
    if score <= 0 or first is None:
        return None
    if path_bonus:
        score += sum(2.0 for term in terms if term in path_bonus)
    if not occurrences:
        occurrences = max((lower.count(term) for term in terms), default=1) or 1
    return Hit(
        kind=kind,
        path=path,
        line=line_number_at(text, first),
        score=round(score, 3),
        snippet=_snippet(text, first),
        message_row_id=message_row_id,
        session_id=session_id,
        message_uid=message_uid,
        sha256=source_sha,
        exact=exact,
        occurrences=occurrences,
    )


__all__ = [
    "EvidenceRetriever",
    "Hit",
    "IndexedFile",
    "IndexedTranscript",
    "ExpansionStep",
    "parse_lines",
    "TEXT_SUFFIXES",
]
