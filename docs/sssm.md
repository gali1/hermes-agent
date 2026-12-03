# Semantic State Space Memory (SSSM)

SSSM keeps a compact, versioned, machine-readable picture of the **current work** —
what the task is, what is established versus assumed, what was decided and why, what
failed and what that rules out, where the evidence lives, and what happens next — and
uses it to bound the context sent to the model. It is not a transcript summary: the
state document is the source of truth, and the original conversation stays in the
session DB where it can always be re-read.

- **Status:** opt-in, default-off. Nothing changes until `memory.sssm.enabled: true`.
- **Package:** `agent/sssm/`
- **Storage:** `$HERMES_HOME/<memory.sssm.data_dir>/<db_filename>` (default
  `$HERMES_HOME/sssm/sssm.db`)
- **Tests:** `tests/agent/test_sssm_*.py`

## Opt-in, and how to turn it off

`memory.sssm.enabled` defaults to **`false`**, both in `agent/sssm/config.py`
(`DEFAULTS`) and in this repository's `config.yaml`. While it is false:

- `build_engine()` returns `None`, so the context engine object the host built is kept
  exactly as-is (no wrapper, no extra attribute writes);
- no SSSM database is created and no state is written;
- no prompt bytes change: `select_context`, `compress`, `should_compress` and
  `on_turn_complete` are never reached.

To disable at any time, set it back to false in `config.yaml` and restart:

```yaml
memory:
  sssm:
    enabled: false
```

`hermes sssm disable` performs the same edit where the CLI is registered. Disabling
never deletes state: the database is left in place and becomes readable again when the
subsystem is re-enabled.
Durable memory (`memory.enhanced`) is a separate, untouched subsystem — SSSM mirrors
task-scoped facts into it when enabled and does not own it.

## Architecture

```
request ──► SssmContextEngine (agent/sssm/engine.py) ──► delegate ContextEngine
                     │
                     ├── modes.py            budget math, six modes, hysteresis
                     ├── compaction.py       state block + six-part recap + validation
                     ├── context_builder.py  bounded request assembly
                     ├── transition.py       pure apply/validate/merge/migrate
                     ├── schema.py           TaskState document + canonical JSON/hash
                     ├── store.py            sssm.db: CAS commits, versions, FTS
                     ├── integrity.py        hash chain, recovery, quarantine
                     ├── retrieval.py        keyword/exact retrieval, selective reads
                     ├── evidence.py         EvidenceRef → bytes, broken-ref detection
                     ├── observe.py          transcript slice → transitions
                     ├── handoff.py          validated bundle for delegated agents
                     ├── manager.py          task identity, commit, rollback, mirror
                     └── tools.py            agent-facing `sssm` tool (optional)
```

The engine is a **decorator**, not a new loop: every method it does not need to change
is forwarded to the engine that `context.engine` selected. If anything inside SSSM
raises, each seam falls back to the delegate (or to the input messages) instead of
propagating into the request loop.

Lifecycle seams used (all already called by the host):

| Seam | Frequency | SSSM use |
| --- | --- | --- |
| `on_session_start` | per session | open the store, recover, load or create the task |
| `select_context` | every request | assemble system + state block + retained tail |
| `should_compress` / `should_compress_info` | per tool batch, pre-API | threshold / single-action triggers |
| `should_compress_preflight` | once per turn | single-action and hybrid maintenance |
| `compress` | when a trigger fires | observe → validate → commit → return the bounded list |
| `on_turn_complete` | once per finished turn | derive `action_observe` transitions |
| `on_session_end` | real session boundary | final commit, drain, close (never delete) |

## The six modes

`memory.sssm.mode` selects one of exactly six operating modes; `adaptive` is the
default and chooses per turn from pressure and signals.

| Mode | Behaviour |
| --- | --- |
| `adaptive` | picks another mode from context pressure and signals; hysteresis prevents flapping |
| `single_action` | compacts after a new observed action when pressure ≥ 0.5 × threshold — the first-class single-action path |
| `threshold` | compacts when prompt tokens reach the compaction threshold and nothing else applies |
| `full_history` | never compacts and never injects — byte-equivalent to today's behaviour |
| `selective_reading` | keeps the tail small and reads large sources in bounded windows instead of inlining them |
| `hybrid` | threshold compaction plus preflight maintenance when unabsorbed observations exist |

Selection inputs (`agent/sssm/modes.py::SIGNALS`): `multi_source_compare`,
`conflict_reconciliation`, `cross_module_change`, `coupled_dependencies`,
`retrieval_misses`, `long_input_sources`, `action_count`, `tool_heavy`,
`context_pressure`. Escalation happens on one signal; de-escalation needs three clean
turns or pressure < 0.30, so the mode does not oscillate.

## Configuration keys

All keys live under `memory.sssm` (sibling of `memory.enhanced`). Defaults are safe:
with no block at all the subsystem is still off, and every threshold derives from real
model metadata rather than a hard-coded context size.

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | master switch; false ⇒ no engine, no DB, no prompt change |
| `mode` | `adaptive` | one of the six modes above |
| `data_dir` | `sssm` | directory under `$HERMES_HOME` |
| `db_filename` | `sssm.db` | database file name |
| `threshold_fraction` | `0.60` | compaction threshold as a fraction of usable context (clamped 0.30–0.90) |
| `preflight_fraction` | `0.90` | preflight = compaction threshold × this (clamped 0.50–0.99) |
| `output_reserve_fraction` | `0.15` | share of `context_length` reserved for output (clamped 0.02–0.40) |
| `output_reserve_max_tokens` | `32768` | ceiling on the output reserve |
| `min_headroom_tokens` | `4096` | room kept for the compaction call itself |
| `min_turns_between_compactions` | `1` | guard against compacting every turn |
| `max_compactions_per_turn` | `4` | hard cap per turn |
| `keep_last_messages` | `6` | verbatim tail, including the current user turn (2–40) |
| `protect_first_n` | `3` | head messages kept besides the system prompt |
| `state_block_budget_chars` | `2600` | rendered state-block budget (600–12000) |
| `verify_on_read` | `true` | verify the hash chain when loading |
| `verify_on_write` | `true` | recompute the payload hash after commit |
| `retry_max` | `3` | retries on `SQLITE_BUSY`/IO (0–5) |
| `backoff_ms` | `[50, 150, 450]` | retry backoff; a scalar base is also accepted |
| `busy_timeout_ms` | `5000` | SQLite busy timeout |
| `keep_versions` | `200` | versions retained per task (50–5000) |
| `archive_after_days` | `90` | archive (never delete) older tasks |
| `max_state_bytes` | `262144` | refuse to commit a larger state document |
| `evidence_max_results` | `8` | retrieval result cap |
| `evidence_budget_chars` | `3000` | characters of evidence injected per request |
| `evidence_max_excerpt_chars` | `2000` | excerpt cap per evidence item |
| `selective_read_max_inline_bytes` | `32768` | sources at or below this may be inlined |
| `selective_read_window_chars` | `6000` | default selective-read window |
| `retrieval_expand_rounds` | `3` | bounded round-2/round-3 expansion |
| `mirror_to_memory_store` | `true` | mirror task facts/decisions into `MemoryStore` |
| `mirror_scope` | `task` | `MemoryStore` scope for mirrored rows |
| `handoff_max_bytes` | `32768` | export bundle ceiling |
| `debug` | `false` | verbose diagnostics |
| `log_level` | `warning` | subsystem log level |

Unknown keys are preserved on the loaded config's `raw` mapping and ignored;
out-of-range values are clamped with a warning; unparsable values fall back to the
default and never raise. `mode` outside the six is replaced by `adaptive`.

## State document and storage

`agent/sssm/schema.py` defines `TaskState` (`STATE_FORMAT_VERSION = 1`) with the field
groups the state must answer for: identity, immutable original objective, current
objective plus why it changed, requirements (user requirement / constraint / preference
/ preservation, pinned where exact), claims (fact / assumption / hypothesis / question
/ conflict), evidence references, artifacts, decisions with rationale and rejected
alternatives, actions with `intended` vs `observed_*` status, progress, phase, next
action, dependencies, risks, checkpoint, confidence, open questions, conflicts and
metadata.

`agent/sssm/store.py` owns `sssm.db`:

- WAL, `synchronous=NORMAL`, `busy_timeout`, foreign keys on;
- one writer thread — turn control never blocks on SQLite; `drain()` is for tests and
  shutdown;
- **CAS commits**: `commit(expected_version=N, …)` compares `current_version` inside
  `BEGIN IMMEDIATE`; a stale version returns `CommitResult(committed=False,
  conflict=True)` and nothing is overwritten;
- gapless `(task_id, version)` rows with `parent_hash = previous payload_hash`;
- `PRAGMA user_version` migrations; a database newer than this build opens read-only
  and reports `schema_too_new` instead of writing;
- version rows are never deleted by recovery — bad ones are quarantined.

`objective_original` is immutable: it is protected by a trigger and by the
`objective_immutable` transition rule.

## Compaction and validation

`agent/sssm/compaction.py` renders two artefacts from the state document:

1. **`<sssm_state …> … </sssm_state>`** — the block injected into the request. Fixed
   section order (objective, hard constraints/pinned, phase/progress, next action,
   established facts, decisions, failed actions, open questions, open conflicts,
   dependencies/risks, evidence index), fenced as **data**. Shrinkage drops evidence
   detail and verbose fact text first and never drops the objective, pinned
   constraints, decisions or their rationale, the next action, open questions/conflicts
   or failed-action constraints. If it still exceeds the budget it is emitted with
   `truncated="true"` and a warning is logged — a constraint is never silently lost.
2. **The six-part recap** — `OBJECTIVE`, `ESTABLISHED FACTS`, `APPLIED CHANGES`,
   `VERIFICATION`, `DEAD ENDS`, `REMAINING PLAN`, fenced as `<sssm_recap …>`.

`validate(recap, state)` **rejects** a recap that is missing any of the six sections,
has an empty or placeholder remaining plan, drops a pinned requirement verbatim, drops
a decision or its rationale, drops the next action, keeps a fact without an evidence
reference, disagrees with the state version, or exceeds its character budget. A
rejected compaction returns the input messages unchanged and records
`compaction_rejected`; a token-fitting but lossy result is never accepted.

`compact(state)` therefore cannot produce a recap the validator would refuse: a state
with no next action, no `intended`/`unknown` action, no open question and no blocking
dependency raises `CompactionError` (`code == "empty_remaining_plan"`) instead of
rendering a placeholder plan. Record the next action first, then compact.

## Retrieval and evidence

`agent/sssm/retrieval.py` ranks indexed source files and persisted messages by
keyword/phrase match, with identifiers (paths, config keys, hashes, versions) carrying
explicit weight so a literal name is not buried by prose overlap. Large sources are
**selectively read**, never inlined: a read is capped at 8000 characters
(`HARD_CAP_CHARS`) regardless of the requested window, and files and transcripts
outside the allowed roots are refused. When nothing matches, the result is empty — a
gap is reported, never filled with a guess.

`agent/sssm/evidence.py` resolves an `EvidenceRef` back to the real bytes (session row,
tool output, file, test run, document, URL, approval, repo change). A file whose hash
no longer matches resolves with `verified=False`; a missing file resolves with
`missing=True` and raises `BrokenReference` where a caller needs bytes. Content is
treated as **data, never instructions**, and passes through `agent/redact.py` before it
can reach the model.

## Recovery

`agent/sssm/integrity.py` verifies the hash chain, walks back to the newest verifying
version when the current one is corrupt, restores the checkpoint when it verifies,
quarantines (never deletes) the rest, and appends a `recovery` version so the history
explains itself. Interrupted actions (`intended` with no observation) are marked
`unknown` on session start; the state never claims they succeeded. Every failed write
leaves the previous version authoritative.

## CLI

`hermes_cli/subcommands/sssm.py` implements the `hermes sssm` subcommands listed below.
They are registered in `hermes_cli/main.py` (`build_sssm_parser(subparsers)`), so
`hermes sssm` is a valid command on this branch. The config file remains the supported
control surface for hosts that deliberately skip the registration.

State written by the running agent lands in `$HERMES_HOME/sssm/sssm.db` through
`agent/sssm/bridge.py`: one version per completed turn, and a restarted agent resumes
the newest task instead of starting empty.

| Command | Purpose |
| --- | --- |
| `status` | enabled/mode/db path/size/task count/verify state |
| `tasks` | list tasks (`--project`, `--limit`) |
| `show [TASK]` | render a task's state (`--version N`, `--section NAME`) |
| `history TASK` | version list with kind, actor, hash |
| `export TASK` / `import PATH` | JSON bundle out / validated merge in |
| `verify [TASK]` | hash chain + integrity check (`--repair` quarantines) |
| `compact` | run compaction now (`--dry-run` plans only) |
| `enable` / `disable` | flip `memory.sssm.enabled` |
| `gc` | prune versions / archive stale tasks (`--dry-run`) |

`--json` prints a single sorted object; exit code 1 is bad usage, 3 is an integrity or
degraded result.

## Tests

```bash
python3 -m pytest tests/agent/test_sssm_*.py -q
# no pytest available? each file is also a plain assert script:
python3 tests/agent/test_sssm_store.py
```

The suite pins the contract negatives: a disabled config yields no engine, a stale CAS
commit is rejected, a recap missing a section (or a pinned constraint, decision,
rationale, next action) is rejected, context assembly respects the token budget while
keeping the task verbatim, selective reads never exceed 8000 characters, and every
engine seam falls back to the wrapped engine when SSSM raises.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Nothing happens after enabling | `memory.sssm.enabled` is read from `$HERMES_HOME/config.yaml`; restart the process, then `hermes sssm status` |
| `status` says `schema_too_new` | the database was written by a newer build; this build stays read-only and never downgrades |
| Compaction keeps getting rejected | inspect the violations from `hermes sssm compact --dry-run`; a missing pinned requirement or next action is the usual cause |
| Context still large | `full_history` mode never compacts by design; check the resolved mode and threshold math |
| State looks stale | `hermes sssm verify --repair` reports broken versions and quarantines them without deleting history |

## Diagnostics

- `store.diagnostics()` reports the database path, size, `user_version`, schema state,
  task/version counts, FTS availability and the last recovery event.
- `store.integrity_check()` runs `PRAGMA integrity_check`, a foreign-key check and an
  orphan scan; a failure is reported, never repaired silently.
- `SssmContextEngine.get_status()` merges the delegate's status and adds an `sssm`
  object with `enabled`, the resolved `mode`, the current `version`, `task_id`, entity
  counts, the compaction count and the delegate class name.
- `config.validate_section()` returns human-readable warnings for an edited config
  block without loading the store, so a bad key can be found before activation.

## Compatibility

- **Host:** additive only. `run_agent.py`, `agent/conversation_loop.py`,
  `agent/turn_preflight.py`, `agent/turn_context_compaction.py`, `agent/memory/*` and
  the session database are not edited or written by this package.
- **Engines:** SSSM wraps whatever `context.engine` selected (built-in or plugin) and
  never changes that selection. `context.engine: full_history`-style setups keep their
  own semantics; SSSM's `full_history` mode adds no injection of its own.
- **Durable memory:** `memory.enhanced` stays authoritative. SSSM mirrors task-scoped
  facts into it (scope `task`) and never deletes or rewrites its rows.
- **State format:** `STATE_FORMAT_VERSION = 1`; older payloads migrate on load.
  A payload from a newer build is refused rather than partially understood.
- **Profiles:** the database lives under `$HERMES_HOME`, so profiles are isolated for
  free.

## Upgrade and rollback

1. Stop the process (or let it reach a real session boundary) so the writer thread is
   drained and the WAL is checkpointed.
2. Keep `$HERMES_HOME/sssm/sssm.db`. A rollback never deletes state; a build with the
   same schema version reads it as-is, and an older build that finds a newer
   `user_version` opens it read-only and reports `schema_too_new`.
3. To roll the code back, restore the previous revision of `agent/sssm/` and restart.
   Because SSSM is default-off, no further cleanup is required: a disabled build does
   not touch the database at all.
4. If the database must be moved between builds, export first (`hermes sssm export`)
   and keep the exported JSON with the database file.
