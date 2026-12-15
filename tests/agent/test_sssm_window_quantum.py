"""Focused tests for the SSSM retained-window ``window_quantum`` rounding.

The planner in ``agent/sssm/context_builder.py`` moves the retained tail in
steps: it rounds the tail start *up* to a multiple of ``window_quantum`` (then
onward to the next user turn) so the request prefix changes only occasionally
and the provider prompt cache keeps matching.  These tests pin the three safety
properties:

* rounding only ever moves the window forward (never down),
* it never drops the mandatory ``keep_last_messages`` tail,
* it never crosses the protected head boundary.
"""

import pytest

from agent.sssm.context_builder import build_active_context


def _messages(n):
    messages = [{"role": "system", "content": "system prompt"}]
    for index in range(n):
        role = "user" if index % 2 == 0 else "assistant"
        messages.append({"role": role, "content": f"m{index:02d}-" + "x" * 4})
    return messages


def _run(
    *,
    n=40,
    quantum=16,
    keep_last=6,
    protect_first_n=3,
    max_messages=30,
    budget_tokens=100_000,
):
    messages = _messages(n)
    rest = messages[1:]
    config = {
        "window_quantum": quantum,
        "keep_last_messages": keep_last,
        "protect_first_n": protect_first_n,
        "continuity_turns": 0,
        "max_turns": 200,
    }
    assembly = build_active_context(
        messages=messages,
        budget_tokens=budget_tokens,
        config=config,
        max_messages=max_messages,
    )
    kept_ids = {id(message) for message in assembly.messages}
    retained = [index for index, message in enumerate(rest) if id(message) in kept_ids]
    head = [index for index in retained if index < protect_first_n]
    tail = [index for index in retained if index >= protect_first_n]
    return assembly, rest, retained, head, tail


def test_window_quantum_rounds_up_only():
    _, _, _, _, tail_plain = _run(quantum=1, max_messages=30)
    _, _, _, _, tail_quantized = _run(quantum=16, max_messages=30)

    assert tail_plain and tail_quantized
    # The quantum run drops at least as much old history as per-turn sliding ...
    assert tail_quantized[0] >= tail_plain[0]
    # ... and in this scenario it genuinely advanced the window ...
    assert tail_quantized[0] > tail_plain[0]
    # ... landing on a quantum multiple.
    assert tail_quantized[0] % 16 == 0


@pytest.mark.parametrize("max_messages", [10, 16, 20, 30])
@pytest.mark.parametrize("quantum", [1, 4, 16, 200])
def test_window_quantum_never_below_keep_last(max_messages, quantum):
    _, rest, retained, _, tail = _run(quantum=quantum, max_messages=max_messages)

    newest = set(range(len(rest) - 6, len(rest)))
    assert newest <= set(retained), "the mandatory keep_last tail was dropped"
    assert len(tail) >= 6


@pytest.mark.parametrize("max_messages", [10, 16, 20, 30])
@pytest.mark.parametrize("quantum", [1, 4, 16, 200])
def test_window_quantum_never_crosses_protected_head(max_messages, quantum):
    _, _rest, retained, head, tail = _run(quantum=quantum, max_messages=max_messages)

    # The protected first_n messages survive every quantum.
    assert set(head) == {0, 1, 2}
    # The tail starts at or after the head boundary (no overlap, no crossing).
    assert tail and tail[0] >= 3
    # Retained messages stay unique, in order.
    assert retained == sorted(set(retained))


def test_window_quantum_skips_when_window_already_hits_head_boundary():
    _, _, retained, head, tail = _run(
        n=9, keep_last=6, protect_first_n=4, quantum=200, max_messages=None
    )

    # tail_start == head_limit here, so the rounding block must be a no-op.
    assert set(head) == {0, 1, 2, 3}
    assert tail and tail[0] == 4
    assert retained == list(range(9))


def test_window_quantum_clamps_to_supported_range():
    _, _, _, _, tail_zero = _run(quantum=0, max_messages=30)
    _, _, _, _, tail_one = _run(quantum=1, max_messages=30)
    _, _, _, _, tail_huge = _run(quantum=999, max_messages=30)

    # 0 clamps to 1 (per-turn sliding); 999 clamps to 200, which is larger than
    # the whole transcript window so rounding is skipped rather than unsafe.
    assert tail_zero[0] == tail_one[0]
    assert tail_huge[0] == tail_one[0]
