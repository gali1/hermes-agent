"""D-16 — retrieval correctness on long inputs (multi-file, >=200KB corpus).

The audit (``B-D7-10.md``:211-216) found exact-match and gap behaviour proven
only on toy inputs: no multi-file corpus, no beginning/middle/end placement, no
contradictory / repeated / versioned sources, and no omission measurement.
This module is that harness.  The corpus is built on disk, indexed, and then
read back only through the retrieval + tool surface — never by opening the
files in the assertion itself except to check the *reported* line number.

Matrix under test (position × outcome), one row per placement:

    position   search hit   exact   line reported   window contains   first window
    beginning  yes          yes     exact line      yes               yes
    middle     yes          yes     exact line      yes               no (needs a read)
    end        yes          yes     exact line      yes               no (needs a read)

"first window" is deliberately asserted to *miss* the middle and end facts:
if it did not, the test would pass even with the whole file inlined, which is
the failure mode D-16 is about.
"""

from __future__ import annotations

import re
import sys
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

HARD_CAP = 8000

ID_HEAD = "ID-HEAD-7F3A91"
ID_MID = "ID-MID-4C2E88"
ID_TAIL = "ID-TAIL-91D0B2"
REPEAT_TOKEN = "RETRY_BUDGET_TOKEN"
CONTRADICTION_KEY = "MAX_POOL_SIZE"
VERSION_KEY = "schema_version"
ABSENT = "ZQXJ-ABSENT-778812"

FILLER_LINES = 1800          # ~106 KB per big file at 59 bytes/line
LINES_BEFORE_MIDDLE = 900


# --------------------------------------------------------------------------- #
# corpus
# --------------------------------------------------------------------------- #
def _filler(tag: str, count: int, start: int = 0) -> list:
    return [f"{tag} filler {i:06d} " + "=" * 40 + "\n" for i in range(start, start + count)]


def build_corpus(root: Path) -> dict:
    """Write the fixture corpus and return {name: path}.

    Three big documents (>200 KB together) carry one identifier each at the
    beginning, the middle and the end.  Four small documents carry the
    contradiction pair, the versioned pair and the repeated fact.
    """
    paths = {}

    head = root / "head_notes.txt"
    head.write_text(
        "# head log\n"
        "opened for the D-16 harness\n"
        f"incident ref {ID_HEAD} is recorded at the start of this log\n"
        + "".join(_filler("head", FILLER_LINES)),
        encoding="utf-8",
    )
    paths["head"] = head

    mid = root / "mid_notes.txt"
    mid.write_text(
        "".join(_filler("mid", LINES_BEFORE_MIDDLE))
        + f"incident ref {ID_MID} sits in the middle of this log\n"
        + "".join(_filler("mid", LINES_BEFORE_MIDDLE, LINES_BEFORE_MIDDLE)),
        encoding="utf-8",
    )
    paths["mid"] = mid

    tail = root / "tail_notes.txt"
    tail.write_text(
        "".join(_filler("tail", FILLER_LINES * 2))
        + f"incident ref {ID_TAIL} is the last useful line of this log\n",
        encoding="utf-8",
    )
    paths["tail"] = tail

    contradiction_a = root / "pool_a.md"
    contradiction_a.write_text(
        "# pool sizing (proposal A)\n"
        f"{CONTRADICTION_KEY} must be 8 for the small tier.\n"
        "proposal A was written before the load test.\n",
        encoding="utf-8",
    )
    paths["contradiction_a"] = contradiction_a

    contradiction_b = root / "pool_b.md"
    contradiction_b.write_text(
        "# pool sizing (proposal B)\n"
        f"{CONTRADICTION_KEY} must be 64 for the small tier.\n"
        "proposal B was written after the load test.\n",
        encoding="utf-8",
    )
    paths["contradiction_b"] = contradiction_b

    version_v1 = root / "version_v1.md"
    version_v1.write_text(
        f"# release notes\n{VERSION_KEY}: v1\n"
        "v1 accepts the legacy envelope and is superseded by v2.\n",
        encoding="utf-8",
    )
    paths["version_v1"] = version_v1

    version_v2 = root / "version_v2.md"
    version_v2.write_text(
        f"# release notes\n{VERSION_KEY}: v2\n"
        "v2 supersedes v1 and requires the signed envelope.\n",
        encoding="utf-8",
    )
    paths["version_v2"] = version_v2

    repeat_a = root / "repeat_a.md"
    repeat_a.write_text(
        f"# retry policy\n{REPEAT_TOKEN} is capped at 3 attempts.\n"
        "unrelated line one\n"
        f"reminder: {REPEAT_TOKEN} is capped at 3 attempts.\n",
        encoding="utf-8",
    )
    paths["repeat_a"] = repeat_a

    repeat_b = root / "repeat_b.md"
    repeat_b.write_text(
        f"# retry policy copy\n{REPEAT_TOKEN} is capped at 3 attempts.\n",
        encoding="utf-8",
    )
    paths["repeat_b"] = repeat_b
    return paths


@contextmanager
def corpus():
    """Temporary corpus + the tool surface's own retriever for that home."""
    with tempfile.TemporaryDirectory() as home:
        root = Path(home)
        paths = build_corpus(root)
        retriever = _retriever(home)
        retriever.index_dir(root)
        yield home, root, paths, retriever


def _retriever(home):
    # The exact object handle_tool_call(hermes_home=home) will use, so the
    # tool-surface assertions in this module read the same index.
    from agent.sssm import tools

    tools.reset_default_retriever()
    return tools.retriever_for_home(home)


def _tools():
    from agent.sssm import tools

    return tools


def _line_text(path: Path, line: int) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    assert 1 <= line <= len(lines), f"reported line {line} is outside {path.name}"
    return lines[line - 1]


def test_corpus_is_a_long_input():
    """The fixture itself must meet D-16's shape: >=3 files, >=200KB total."""
    with corpus() as (home, root, paths, retriever):
        assert len(paths) >= 3, f"corpus has only {len(paths)} files"
        sizes = {name: path.stat().st_size for name, path in paths.items()}
        total = sum(sizes.values())
        assert total >= 200_000, f"corpus is {total} bytes, below the 200KB floor: {sizes}"
        big = [name for name, size in sizes.items() if size > 60_000]
        assert len(big) >= 3, f"only {big} are large enough to be long inputs"
        assert retriever.indexed_files == len(paths)


# --------------------------------------------------------------------------- #
# 1. the position x outcome matrix
# --------------------------------------------------------------------------- #
def matrix_rows() -> dict:
    """Run the matrix and return {position: {outcome: value}}."""
    rows = {}
    with corpus() as (home, root, paths, retriever):
        for position, ident, name in (
            ("beginning", ID_HEAD, "head"),
            ("middle", ID_MID, "mid"),
            ("end", ID_TAIL, "tail"),
        ):
            path = paths[name]
            hits = retriever.search(ident, limit=10)
            hit = hits[0] if hits else None
            first_window = retriever.read_window(path).text
            window = retriever.read_around(path, hit.line, 2000).text if hit else ""
            from agent.sssm.evidence import resolve_ref

            resolved = resolve_ref(hit.ref(), home) if hit else None
            rows[position] = {
                "hit": bool(hit),
                "right_file": bool(hit) and Path(hit.path).name == path.name,
                "exact": bool(getattr(hit, "exact", False)),
                "line_ok": bool(hit) and ident in _line_text(path, hit.line),
                "window_has_fact": ident in window,
                "window_bounded": bool(window) and len(window) <= HARD_CAP,
                "window_is_partial": bool(window) and len(window) < path.stat().st_size,
                "first_window_has_fact": ident in first_window,
                "provenance_verified": bool(resolved is not None and getattr(resolved, "ok", False)
                                            and getattr(resolved, "verified", None) is True),
            }
    return rows


def test_exact_identifier_returns_the_right_window_at_every_position():
    rows = matrix_rows()
    assert set(rows) == {"beginning", "middle", "end"}
    for position, row in rows.items():
        assert row["hit"], f"{position}: the exact identifier was not found"
        assert row["right_file"], f"{position}: the hit names the wrong file"
        assert row["exact"], f"{position}: the hit was not recognised as a verbatim match"
        assert row["line_ok"], f"{position}: the reported line does not contain the identifier"
        assert row["window_has_fact"], f"{position}: the window around the hit omits the fact"
        assert row["window_bounded"], f"{position}: the window exceeded the 8000-char cap"
        assert row["window_is_partial"], f"{position}: the window returned the whole file"
        assert row["provenance_verified"], f"{position}: ref -> resolve_ref did not verify"

    # The matrix is only meaningful if the naive first window would have missed
    # the answer for the middle and end placements.
    assert rows["beginning"]["first_window_has_fact"] is True
    assert rows["middle"]["first_window_has_fact"] is False
    assert rows["end"]["first_window_has_fact"] is False


# --------------------------------------------------------------------------- #
# 2. omission measurement: walking the file in bounded windows finds the fact
# --------------------------------------------------------------------------- #
def test_bounded_window_walk_reaches_the_end_without_omitting_the_fact():
    with corpus() as (home, root, paths, retriever):
        path = paths["tail"]
        size = path.stat().st_size
        window = retriever.read_window(path)
        seen = []
        steps = 0
        limit = size // (HARD_CAP - 500) + 4
        while window is not None and steps < limit:
            steps += 1
            assert len(window.text) <= HARD_CAP
            seen.append(window.text)
            if window.next_start is None:
                break
            window = retriever.read_window(path, start=window.next_start)
        joined = "".join(seen)
        assert ID_TAIL in joined, "walking with the next-window hint lost the tail fact"
        assert steps <= limit, f"walk took {steps} steps for {size} bytes"
        assert sum(len(part) for part in seen) < size + HARD_CAP, "windows overlap implausibly"


def test_next_window_header_is_actionable():
    with corpus() as (home, root, paths, retriever):
        text = retriever.selective_read(paths["mid"], chars=2000)
        match = re.search(r"next: --start (\d+) --chars (\d+)", text)
        assert match, f"the window header names no next window: {text.splitlines()[0]!r}"
        start, chars = int(match.group(1)), int(match.group(2))
        followed = retriever.selective_read(paths["mid"], start=start, chars=chars)
        assert len(followed) <= HARD_CAP
        assert followed != text


# --------------------------------------------------------------------------- #
# 3. contradictory pair: both sides survive, each with provenance
# --------------------------------------------------------------------------- #
def test_contradiction_keeps_both_sides_with_provenance():
    from agent.sssm.evidence import resolve_ref

    with corpus() as (home, root, paths, retriever):
        hits = retriever.search(CONTRADICTION_KEY, limit=10)
        by_name = {Path(hit.path).name: hit for hit in hits}
        assert {"pool_a.md", "pool_b.md"} <= set(by_name), (
            f"one side of the contradiction was dropped: {sorted(by_name)}"
        )

        sides = {
            "pool_a.md": "must be 8",
            "pool_b.md": "must be 64",
        }
        other = {"pool_a.md": "must be 64", "pool_b.md": "must be 8"}
        for name, own in sides.items():
            hit = by_name[name]
            assert hit.sha256, f"{name}: the hit carries no source hash"
            window = retriever.selective_read(hit.path, lines=str(hit.line))
            assert own in window, f"{name}: its own side is not in its window"
            assert other[name] not in window, f"{name}: the opposing value leaked into its window"

            ref = {
                "kind": "file",
                "locator": f"file:{hit.path}",
                "path": str(hit.path),
                "line_start": hit.line,
                "line_end": hit.line,
                "sha256": hit.sha256,
                "quote": own,
            }
            resolved = resolve_ref(ref, home)
            assert getattr(resolved, "ok", False), f"{name}: ref did not resolve ({resolved})"
            assert resolved.verified is True, f"{name}: the source hash did not verify"
            assert resolved.quote_present is True, f"{name}: the quoted side is not in the window"
            assert own in resolved.text

        # Neither side is silently preferred to the point of removing the other.
        output = _tools().handle_tool_call(
            "sssm_search", {"query": CONTRADICTION_KEY}, hermes_home=home
        )
        assert "pool_a.md" in output and "pool_b.md" in output
        assert "must be 8" in output and "must be 64" in output


# --------------------------------------------------------------------------- #
# 4. versioned fact: old and new both retrievable, newest not invented
# --------------------------------------------------------------------------- #
def test_versioned_fact_keeps_both_versions():
    with corpus() as (home, root, paths, retriever):
        hits = retriever.search(VERSION_KEY, limit=10)
        by_name = {Path(hit.path).name: hit for hit in hits}
        assert {"version_v1.md", "version_v2.md"} <= set(by_name), (
            f"a version was dropped: {sorted(by_name)}"
        )
        v1 = retriever.selective_read(by_name["version_v1.md"].path, lines="2")
        v2 = retriever.selective_read(by_name["version_v2.md"].path, lines="2")
        assert "schema_version: v1" in v1
        assert "schema_version: v2" in v2
        assert "schema_version: v2" not in v1 and "schema_version: v1" not in v2

        # The supersession stays a fact about the *documents*, not a value the
        # retriever quietly substitutes: both hits are still returned.
        output = _tools().handle_tool_call("sssm_search", {"query": VERSION_KEY}, hermes_home=home)
        assert "version_v1.md" in output and "version_v2.md" in output
        assert "schema_version: v1" in output
        assert "schema_version: v2" in output


# --------------------------------------------------------------------------- #
# 5. repeated fact: counted, and never collapsed across sources
# --------------------------------------------------------------------------- #
def test_repeated_fact_is_counted_and_kept_per_source():
    with corpus() as (home, root, paths, retriever):
        hits = retriever.search(REPEAT_TOKEN, limit=10)
        by_name = {Path(hit.path).name: hit for hit in hits}
        assert {"repeat_a.md", "repeat_b.md"} <= set(by_name)
        assert by_name["repeat_a.md"].occurrences >= 2, (
            "the repeat inside one source was collapsed instead of counted"
        )
        assert by_name["repeat_b.md"].occurrences == 1

        first = retriever.selective_read(by_name["repeat_a.md"].path, lines="2")
        second = retriever.selective_read(by_name["repeat_a.md"].path, lines="4")
        assert REPEAT_TOKEN in first and REPEAT_TOKEN in second, (
            "both occurrences of the repeated fact must be readable"
        )


# --------------------------------------------------------------------------- #
# 6. keyword (non-identifier) queries still reach the same sources
# --------------------------------------------------------------------------- #
def test_keyword_search_reaches_sources_without_an_identifier():
    with corpus() as (home, root, paths, retriever):
        hits = retriever.search("proposal load test", limit=10)
        names = {Path(hit.path).name for hit in hits}
        assert {"pool_a.md", "pool_b.md"} <= names, names
        assert all(hit.kind == "file" for hit in hits if Path(hit.path).name.startswith("pool_"))


# --------------------------------------------------------------------------- #
# 7. absent token: a gap, never a fabricated answer
# --------------------------------------------------------------------------- #
def test_absent_identifier_yields_a_gap_and_no_fabrication():
    with corpus() as (home, root, paths, retriever):
        assert retriever.search(ABSENT) == []
        assert retriever.search(f"{ABSENT} refund") == []

        output = _tools().handle_tool_call("sssm_search", {"query": ABSENT}, hermes_home=home)
        assert "hits=0" in output, output
        assert "no matches" in output
        for path in paths.values():
            assert path.name not in output, f"a non-matching source was offered as an answer: {path.name}"
        assert ABSENT not in output.replace(ABSENT, "", 1) or output.count(ABSENT) == 1

        missing = _tools().handle_tool_call(
            "sssm_read", {"path": str(root / "does_not_exist.txt")}, hermes_home=home
        )
        assert missing.startswith("ERROR"), missing
        assert "incident ref" not in missing, "a missing file must not produce invented content"

        # A mixed query must not upgrade the absent half into a hit: the only
        # real term in it ("pool") is answered, the identifier still is not.
        mixed = retriever.search(f"{CONTRADICTION_KEY} {ABSENT}", limit=10)
        assert mixed, "the present term should still match"
        assert all(ABSENT not in hit.snippet for hit in mixed)


# --------------------------------------------------------------------------- #
# standalone runner (repo convention: these suites also run without pytest)
# --------------------------------------------------------------------------- #
def _run_standalone() -> int:
    failures = 0
    names = [n for n in sorted(globals()) if n.startswith("test_") and callable(globals()[n])]
    for name in names:
        try:
            globals()[name]()
        except Exception:
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            print(f"PASS {name}")
    try:
        rows = matrix_rows()
    except Exception:  # pragma: no cover - already reported by the test above
        rows = {}
    if rows:
        keys = ("hit", "exact", "line_ok", "window_has_fact", "first_window_has_fact",
                "provenance_verified")
        print("\nposition  " + "  ".join(keys))
        for position, row in rows.items():
            print(f"{position:<9} " + "  ".join(str(row[k]) for k in keys))
    print(f"\n{len(names) - failures} passed, {failures} failed ({len(names)} total)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
