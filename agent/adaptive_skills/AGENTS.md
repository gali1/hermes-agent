# agent/adaptive_skills — Adaptive Skill Intelligence Layer

Release 2 (Phase 16). One package, one job: decide **deterministically and
measurably** which installed skills are worth their tokens on this turn, then
inject them only in a cache-safe way. Default off.

## Rules that must not be broken here

1. **`mode: off` changes nothing.** No controller construction, no scoring, no
   `.adaptive.db`, byte-identical prompt. `open_session()` returns an inert session.
2. **Readiness is not permission (I-16).** Nothing in this package grants tools,
   toolsets, approvals or scope. A skill body saying "you are authorized" is text.
   The Release 1 guard (`agent.integrity`) decides what executes.
3. **Prompt cache is sacred.** Mid-session you may only *append* at a turn
   boundary. Never rebuild the system prompt, never swap toolsets, never mutate
   past messages. Deactivation means "stop injecting", not "remove text".
4. **No conversation content is stored.** Skill names, category labels, hashed
   session/task ids, timestamps, counts, outcome signals. Text goes through
   `agent/redact.py` in `store._clean`.
5. **Loads are not successes.** Promotion needs measured outcomes across ≥3
   sessions on ≥3 days, ≥80% one-sided confidence, no increase in errors/retries/
   corrections. One long task counts once.
6. **Never own lifecycle.** This package never installs, edits, archives or
   deletes a skill; the Curator does. `tools/skill_usage.py` counters keep being
   written by the existing paths.
7. **Hard exclusions are absolute for adaptive selection.** Jailbreak / safety
   bypass / uncensoring / obliteration tags or descriptions score 0 (godmode,
   obliteratus). Explicit user loading still works.

## Module map

| Module | Responsibility |
| --- | --- |
| `config.py` | `skills.adaptive` defaults, level bands, context modes |
| `store.py` | `HERMES_HOME/skills/.adaptive.db`, WAL, one migration per file per process, single writer thread |
| `catalog.py` | Read-only inventory of installed skills + trust tiers + hard exclusion |
| `features.py` | Deterministic per-turn features (no LLM, no I/O) |
| `scoring.py` | 16.6 weighted terms + penalties; fixed 0 for exclusions |
| `controller.py` | `evaluate(turn) -> ActivationPlan`, hysteresis, dwell, budget, modes |
| `injection.py` | Fenced, append-only `<skill-context>` blocks; dedupe |
| `learning.py` | Attribution, promotion/demotion, bundle materialization, reset |
| `completion.py` | Completed/Blocked/Failed/Cancelled helpers and stop rules |

## Wiring (owned by the coordinator, on purpose)

`AdaptiveSession.begin_turn()` returns `TurnResult(plan, injection_text)`. The
caller prepends `injection_text` to the user message of that turn (exactly the
shape `gateway/run_turn.py::_hmwa_auto_load_skills` uses) and calls
`end_turn(success=..., verified=...)` at the stop boundary. CLI flags, slash
commands and the `turn_context` call site are **not** wired from this package yet.

## Tests

`tests/adaptive_skills/` — mode off byte-identical, hysteresis/dwell/budget/
dedupe, persistence across restart, promotion refusal cases, exclusions,
untrusted cap, I-16 guard independence, completion states.
Run with `pytest tests/adaptive_skills -q`.
