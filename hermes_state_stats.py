"""F7 telemetry over the group-commit log: read the JSONL and summarise latency and errors.

``GroupCommitWriter`` appends one JSON object per committed batch. This module turns that
file into the handful of numbers an operator needs — batch count, p50/p95/max latency in
milliseconds, total statements committed, and how many batches failed — and formats them as
a short block for the CLI or a log line.

The reader is deliberately tolerant of key spelling (``ms`` / ``duration_ms`` /
``elapsed_ms`` / ``latency_ms``, ``statements`` / ``n_statements`` / ``stmt_count``, and
``error`` / ``ok``) so a slightly different writer version still produces a useful summary,
and of a truncated trailing line (counted as malformed, not fatal).

Import-safe and never raises for a missing, unreadable or malformed file: a missing log is
simply zero batches. Percentiles use nearest-rank over the sorted batch latencies, so p50 of
``[10, 20, 30, 40, 50]`` is 30.0 and p95 is 50.0.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

__all__ = ["read_group_commit_log", "format_stats", "empty_summary"]

_MS_KEYS = ("ms", "duration_ms", "elapsed_ms", "latency_ms", "took_ms", "commit_ms")
_SECONDS_KEYS = ("seconds", "duration_s", "elapsed_s", "took_s")
_STATEMENT_KEYS = ("statements", "n_statements", "statement_count", "stmt_count", "stmts")


def empty_summary() -> dict[str, Any]:
    """The zero summary returned when there is nothing to read."""
    return {
        "count": 0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "max_ms": 0.0,
        "total_statements": 0,
        "errors": 0,
        "malformed": 0,
    }


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    if number is None:
        return None
    return int(number)


def _latency_ms(record: dict[str, Any]) -> float | None:
    for key in _MS_KEYS:
        if key in record:
            value = _as_float(record[key])
            if value is not None:
                return max(0.0, value)
    for key in _SECONDS_KEYS:
        if key in record:
            value = _as_float(record[key])
            if value is not None:
                return max(0.0, value * 1000.0)
    return None


def _statements(record: dict[str, Any]) -> int:
    for key in _STATEMENT_KEYS:
        if key in record:
            value = _as_int(record[key])
            if value is not None:
                return max(0, value)
            break
    # A line is one committed batch, so at least one statement when the writer omits a count.
    return 1


def _failed(record: dict[str, Any]) -> bool:
    error = record.get("error")
    if error:
        return True
    if record.get("ok") is False:
        return True
    errors = record.get("errors")
    if isinstance(errors, (int, float)) and not isinstance(errors, bool):
        return errors > 0
    return False


def _percentile(sorted_values: list[float], percentile: float) -> float:
    """Nearest-rank percentile over an ascending list (so p95 of five values is the fifth)."""
    if not sorted_values:
        return 0.0
    rank = max(1, math.ceil(percentile / 100.0 * len(sorted_values)))
    return sorted_values[min(rank, len(sorted_values)) - 1]


def read_group_commit_log(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Summarise a ``GroupCommitWriter`` JSONL log; zeros when the file is missing or unreadable."""
    summary = empty_summary()
    try:
        handle = open(path, "r", encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return summary

    latencies: list[float] = []
    try:
        with handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    summary["malformed"] += 1
                    continue
                if not isinstance(record, dict):
                    summary["malformed"] += 1
                    continue
                latency = _latency_ms(record)
                if latency is not None:
                    latencies.append(latency)
                summary["total_statements"] += _statements(record)
                if _failed(record):
                    summary["errors"] += 1
                summary["count"] += 1
    except OSError:
        return summary

    latencies.sort()
    summary["p50_ms"] = _percentile(latencies, 50)
    summary["p95_ms"] = _percentile(latencies, 95)
    summary["max_ms"] = latencies[-1] if latencies else 0.0
    return summary


def format_stats(summary: dict[str, Any] | None) -> str:
    """A two-line block: batch/statement/error totals over p50/p95/max latency in ms."""
    if not summary or not summary.get("count"):
        return "group-commit: no batches recorded"

    count = int(summary.get("count") or 0)
    statements = int(summary.get("total_statements") or 0)
    errors = int(summary.get("errors") or 0)
    malformed = int(summary.get("malformed") or 0)

    header = (
        f"group-commit: {count} batch{'es' if count != 1 else ''}, "
        f"{statements} statement{'s' if statements != 1 else ''}, "
        f"{errors} error{'s' if errors != 1 else ''}"
    )
    if malformed:
        header += f", {malformed} malformed line{'s' if malformed != 1 else ''}"
    latency = (
        f"latency ms: p50 {float(summary.get('p50_ms') or 0.0):.1f} | "
        f"p95 {float(summary.get('p95_ms') or 0.0):.1f} | "
        f"max {float(summary.get('max_ms') or 0.0):.1f}"
    )
    return f"{header}\n{latency}"
