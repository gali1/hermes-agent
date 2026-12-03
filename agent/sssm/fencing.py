"""Fence helpers that cannot be closed by the content they wrap.

A block whose body contains a triple backtick used to terminate early, leaving the
rest of the text outside the fence where a model can read it as instructions
(red-team RT-05). The fence length is now derived from the body: always longer
than the longest run of backticks inside it.
"""

from __future__ import annotations

import re

__all__ = ["fence_for", "wrap", "unwrap", "escape_fence_lines"]


def fence_for(text: str) -> str:
    longest = 0
    for match in re.finditer(r"`+", text or ""):
        longest = max(longest, len(match.group(0)))
    return "`" * max(3, longest + 1)


def wrap(text: str, *, label: str = "") -> str:
    body = (text or "").strip("\n")
    fence = fence_for(body)
    head = f"{fence}text"
    if label:
        head = f"{head}\n{label}"
    return f"{head}\n{body}\n{fence}"


def unwrap(text: str) -> str:
    """Remove one outer fence of three or more backticks, if present."""
    match = re.match(r"^(`{3,})text\s*\n?(.*)\n\1\s*$", text or "", re.S)
    return match.group(2) if match else (text or "")


def escape_fence_lines(text: str) -> str:
    """Break any backtick run at the start of a line so it cannot open a fence."""
    return re.sub(r"(?m)^(`{3,})", lambda m: "\u200b" + m.group(1), text or "")
