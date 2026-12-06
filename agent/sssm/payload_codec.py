"""Transparent compression for SSSM version payloads.

A version payload is the whole state document: objective, claims, evidence and
the full action log.  Once a session accumulates a few hundred tool calls that
document reaches 200-350 KB, and ``commit_granularity = per_action`` writes two
versions per tool call -- measured on a live host that was 186 MB of
``sssm_versions`` after less than an hour of work.

The fix lives here so every reader keeps working unchanged: payloads are stored
zlib-compressed with a magic prefix and decoded on read.  Rows written before
this codec existed are plain text and are still read correctly, so no migration
is required and the hash chain is untouched (``payload_hash`` is always computed
over the canonical *plain* JSON, never over the stored bytes).
"""

from __future__ import annotations

import json
import zlib
from typing import Any

#: Distinguishes a compressed blob from a legacy plain-text payload.  SQLite
#: stores it as a BLOB even though the column is declared TEXT, and Python
#: returns ``bytes`` for it, so legacy rows (``str``) need no marker.
MAGIC = b"\x00sssm-zlib\x00"

#: Below this size compression costs more than it saves.
MIN_BYTES = 512

_LEVEL = 6


def encode(text: str) -> bytes | str:
    """Return ``text`` compressed, or verbatim when compression does not pay."""
    raw = str(text).encode("utf-8", "replace")
    if len(raw) < MIN_BYTES:
        return text
    packed = zlib.compress(raw, _LEVEL)
    if len(packed) + len(MAGIC) >= len(raw):
        return text
    return MAGIC + packed


def decode(value: Any) -> str:
    """Return the plain-text payload for a stored value.

    Accepts ``bytes``/``memoryview`` (compressed or plain) and legacy ``str``.
    Never raises for an unknown shape: a corrupt blob raises ``ValueError`` so
    callers report corruption instead of silently returning empty state.
    """
    if value is None:
        return ""
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, (bytes, bytearray)):
        blob = bytes(value)
        if blob.startswith(MAGIC):
            try:
                return zlib.decompress(blob[len(MAGIC) :]).decode("utf-8")
            except zlib.error as exc:  # pragma: no cover - corrupt store
                raise ValueError(f"corrupt compressed payload: {exc}") from exc
        return blob.decode("utf-8", "replace")
    return str(value)


def loads(value: Any) -> Any:
    """``json.loads`` over :func:`decode`."""
    return json.loads(decode(value))


def bytes_saved(before: int, after: Any) -> int:
    """Convenience for maintenance reports."""
    size = len(after) if isinstance(after, (bytes, bytearray)) else len(str(after))
    return max(0, int(before) - size)
