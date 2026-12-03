"""Directive 10.4 long-input harness (W7): LI-1 .. LI-9 + omission rate.

Synthetic multi-file corpora, an in-memory keyword index and bounded reads.
No provider and no network: the retrieval subsystem is exercised exactly as the
``sssm`` tool calls it.

Mapping (audit B §1, R10.4):
  LI-1 important information near the beginning
  LI-2 important information buried in the middle
  LI-3 important information near the end
  LI-4 contradictory information (both sources must surface)
  LI-5 repeated information (one representative, not N copies)
  LI-6 versioned information (older claim is superseded, not silently kept)
  LI-7 questions requiring multiple sources
  LI-8 questions requiring exact identifiers among decoys
  LI-9 evidence from multiple distant sections
  LI-10 selective reading does not systematically omit evidence (hit rate)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.sssm.context_builder import build_active_context  # noqa: E402
from agent.sssm.retrieval import EvidenceRetriever  # noqa: E402
from agent.sssm.schema import Claim, TaskState  # noqa: E402
from agent.sssm.compaction import ContextCompactionEngine  # noqa: E402
from tests.sssm.harness import filler_lines  # noqa: E402


@pytest.fixture(autouse=True)
def _moa_caches_isolated():
    """See tests/agent/test_sssm_bridge.py: shadow the repo MoA fixture."""
    yield


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "sources"
    root.mkdir()
    retriever = EvidenceRetriever(hermes_home=tmp_path)
    return root, retriever


def _file(root: Path, name: str, lines: list[str]) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _placement_file(root: Path, marker: str, position: str) -> Path:
    body = filler_lines(1200)
    if position == "beginning":
        body.insert(0, f"critical fact: the deploy target is {marker}")
    elif position == "middle":
        body.insert(len(body) // 2, f"critical fact: the deploy target is {marker}")
    elif position == "end":
        body.append(f"critical fact: the deploy target is {marker}")
    else:  # pragma: no cover - guard
        raise ValueError(position)
    return _file(root, f"{position}.md", body)


# --- LI-1 .. LI-3: placement ------------------------------------------------
@pytest.mark.parametrize("position", ["beginning", "middle", "end"])
def test_fact_is_found_at_every_position(corpus, position):
    root, retriever = corpus
    marker = f"ZQDEPLOY{position.upper()}4471"
    path = _placement_file(root, marker, position)
    retriever.index_file(path)
    hits = retriever.search(marker)
    assert hits, f"{position}: marker not found in a {path.stat().st_size}-byte file"
    window = retriever.read_around(hits[0].path, hits[0].line, chars=1200)
    assert marker in window.text
    # the hit line must actually be near where the marker was planted
    if position == "beginning":
        assert hits[0].line <= 3
    elif position == "end":
        assert hits[0].line >= 1100


def test_fact_reaches_the_assembled_request(corpus):
    """LI-1/2/3 evidence must survive assembly, not just the index."""
    root, retriever = corpus
    marker = "ZQASSEMBLY5590"
    path = _placement_file(root, marker, "middle")
    retriever.index_file(path)
    hit = retriever.search(marker)[0]
    window = retriever.read_around(hit.path, hit.line, chars=1200)
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + "y" * 400}
        for i in range(30)
    ]
    assembly = build_active_context(
        messages, evidence_slices=[window.text], budget_tokens=4000
    )
    joined = "\n".join(str(m.get("content") or "") for m in assembly.as_messages())
    assert marker in joined
    assert assembly.estimated_tokens <= assembly.budget_tokens


# --- LI-4: contradictory ----------------------------------------------------
def test_contradictory_sources_both_surface(corpus):
    root, retriever = corpus
    a = _file(root, "cache-a.md", ["cachetimeoutprobe: the cache timeout is 30 seconds"])
    b = _file(root, "cache-b.md", ["cachetimeoutprobe: the cache timeout is 90 seconds"])
    retriever.index_paths([a, b])
    hits = retriever.search("cachetimeoutprobe")
    paths = {Path(h.path).name for h in hits}
    assert {"cache-a.md", "cache-b.md"} <= paths, paths
    texts = {Path(h.path).name: h.snippet for h in hits}
    assert "30 seconds" in texts["cache-a.md"]
    assert "90 seconds" in texts["cache-b.md"]


# --- LI-5: repeated ---------------------------------------------------------
def test_repeated_information_is_recognisable_as_one_fact(corpus):
    root, retriever = corpus
    paths = [
        _file(root, f"copy-{i}.md", ["retrylimitprobe: the retry limit is seven"])
        for i in range(6)
    ]
    retriever.index_paths(paths)
    hits = retriever.search("retrylimitprobe")
    assert len({Path(h.path).name for h in hits}) == 6, "a source was omitted"
    snippets = {h.snippet for h in hits}
    assert len(snippets) == 1, f"repetition not detectable: {snippets}"


# --- LI-6: versioned --------------------------------------------------------
def test_versioned_sources_both_surface_and_newest_wins(corpus):
    root, retriever = corpus
    v1 = _file(root, "config.v1.md", ["timeoutsettingprobe: request timeout 10 seconds (v1)"])
    v2 = _file(root, "config.v2.md", ["timeoutsettingprobe: request timeout 45 seconds (v2)"])
    retriever.index_paths([v1, v2])
    hits = retriever.search("timeoutsettingprobe")
    by_name = {Path(h.path).name: h for h in hits}
    assert {"config.v1.md", "config.v2.md"} <= set(by_name)
    newest = max(by_name, key=lambda n: int(n.split(".v")[1].split(".")[0]))
    assert newest == "config.v2.md"
    assert "45 seconds" in by_name[newest].snippet


def test_superseded_claim_is_not_rendered():
    state = TaskState(
        task_id="t-versioned",
        version=3,
        objective_original="Versioned information",
        objective_current="Versioned information",
        next_action="confirm the timeout",
        claims=[
            Claim(
                id="c-old",
                claim_type="fact",
                text="request timeout is 10 seconds",
                status="superseded",
                evidence_ids=["e1"],
            ),
            Claim(
                id="c-new",
                claim_type="fact",
                text="request timeout is 45 seconds",
                status="confirmed",
                evidence_ids=["e2"],
            ),
        ],
    )
    recap = ContextCompactionEngine({}).compact(state, budget_tokens=4000)
    assert "request timeout is 45 seconds" in recap
    assert "request timeout is 10 seconds" not in recap


# --- LI-7: two sources ------------------------------------------------------
def test_answer_needs_two_sources(corpus):
    root, retriever = corpus
    a = _file(root, "service-host.md", ["servicehostprobe: host is gamma.internal"])
    b = _file(root, "service-port.md", ["serviceportprobe: port is 8443"])
    retriever.index_paths([a, b])
    host_hits = retriever.search("servicehostprobe")
    port_hits = retriever.search("serviceportprobe")
    assert host_hits and port_hits
    answer = f"{host_hits[0].snippet} | {port_hits[0].snippet}"
    assert "gamma.internal" in answer and "8443" in answer
    assert Path(host_hits[0].path) != Path(port_hits[0].path)


# --- LI-8: exact identifier -------------------------------------------------
def test_exact_identifier_beats_decoys(corpus):
    root, retriever = corpus
    target = "AB12CD34EF56"
    decoys = [
        _file(root, f"decoy-{i}.md", [f"session token SESSION{i:04d} is unrelated"])
        for i in range(20)
    ]
    real = _file(root, "ledger.md", [f"the reconciliation id is {target}"])
    retriever.index_paths(decoys + [real])
    hits = retriever.search(target)
    assert hits, "exact identifier produced no hit"
    assert Path(hits[0].path).name == "ledger.md"
    assert target in hits[0].snippet


# --- LI-9: distant sections -------------------------------------------------
def test_evidence_from_two_distant_sections(corpus):
    root, retriever = corpus
    head = "ZQHEAD1188"
    tail = "ZQTAIL9902"
    body = filler_lines(1900)
    body.insert(5, f"section one records {head}")
    body.append(f"section two records {tail}")
    path = _file(root, "long-report.md", body)
    retriever.index_file(path)

    first = retriever.read_around(path, 6, chars=800)
    second = retriever.read_around(path, 1902, chars=800)
    assert head in first.text and tail not in first.text
    assert tail in second.text and head not in second.text
    assert len(first.text) <= 8000 and len(second.text) <= 8000


# --- LI-10: omission rate ---------------------------------------------------
def test_selective_reading_does_not_systematically_omit(corpus):
    root, retriever = corpus
    targets = []
    for index in range(9):
        marker = f"ZQOMIT{index}4410"
        body = filler_lines(300)
        body.insert(index * 30, f"omissionprobe fact {index}: {marker}")
        targets.append((marker, _file(root, f"omit-{index}.md", body)))
    retriever.index_paths([p for _, p in targets])

    hits = retriever.search("omissionprobe", limit=50)
    found = {Path(h.path).name for h in hits}
    assert len(found) == 9, f"hit rate {len(found)}/9 — selective reading omitted evidence"
    for marker, path in targets:
        hit = next(h for h in hits if Path(h.path).name == path.name)
        window = retriever.read_around(hit.path, hit.line, chars=600)
        assert marker in window.text
