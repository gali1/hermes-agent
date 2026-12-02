"""Prompt history for the CLI: this session first, then the rest of the user's history.

The CLI once shared one ``~/.hermes_history`` across every session, so up-arrow cycled
prompts from unrelated conversations. Keying the file by session id fixed that, but it
also hid everything the user had ever typed: a fresh session started against an empty
file with thousands of earlier prompts sitting unread in the shared one.

This history keeps both properties. It stores this session's prompts in its own file and
serves them first, newest first, then continues into the shared file so nothing the user
has typed is unreachable from the keyboard. Resuming a session keeps that session's own
entries at the front, where they belong.
"""

from __future__ import annotations

from pathlib import Path

from prompt_toolkit.history import FileHistory, History


class SessionFirstHistory(History):
    """Session-scoped history with the shared history behind it.

    ``load_history_strings`` yields the current session's prompts first (prompt_toolkit
    walks the iterator when the user presses up), then any older prompt from the shared
    file that this session has not already produced. Duplicates are suppressed by value
    so a repeated command is not shown twice in a row.
    """

    def __init__(self, session_path: str | Path, fallback_path: str | Path | None = None) -> None:
        super().__init__()
        self.session_path = Path(str(session_path))
        self._session = FileHistory(str(self.session_path))
        self.fallback_path: Path | None = None
        self._fallback: FileHistory | None = None
        if fallback_path is not None:
            candidate = Path(str(fallback_path))
            if candidate != self.session_path:
                self.fallback_path = candidate
                self._fallback = FileHistory(str(candidate))

    def load_history_strings(self):
        seen: set[str] = set()
        for entry in self._session.load_history_strings():
            seen.add(entry)
            yield entry
        if self._fallback is not None:
            for entry in self._fallback.load_history_strings():
                if entry in seen:
                    continue
                yield entry

    def store_string(self, string: str) -> None:
        self._session.store_string(string)


def build_history(session_path: str | Path, fallback_path: str | Path | None = None) -> History:
    """History for the composer: session-first, shared-file fallback, plain file if alone."""
    if fallback_path is None or Path(str(fallback_path)) == Path(str(session_path)):
        return FileHistory(str(session_path))
    return SessionFirstHistory(session_path, fallback_path)
