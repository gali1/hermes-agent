# Changelog

All notable changes to this project are documented here. Entries follow
GitHub release-note style: feature, change, test, documentation and
installation categories with a compare link per release.

## 2026-12-26 — An esxcli help lookup is not an infrastructure change

`esxcli network ip interface add --help` matched the ESXi esxcli configuration-change rule and
went to the always-human infrastructure review: a read-only help lookup prompted for approval.
`--help` / `-h` in the same command segment now keeps the esxcli rule read-only, alongside
`list` / `get` / `show`; mutating verbs (`set`, `add`, `remove`, `reset`) without a read-only
marker still take the full infrastructure review in every approval mode.

### 🐛 Fixed

- **`tools/approval_detection.py`** — `INFRA_MUTATION_PATTERNS` esxcli rule ignores `--help` / `-h` in the same segment.
- **`tests/tools/test_featmask_incident_guard.py`** — read-only `--help` / `-h` cases plus add / remove / reset mutation cases.

## 2026-12-08 — Wider titles in `hermes sessions list`

The title column was cut at 26 characters (with a workspace) and 30 (without), which truncated
titles that are stored in full (up to `MAX_TITLE_LENGTH` = 100). Doubled to 52 and 60, with the
header and rule widths widened to match. No other surface changed: the status-bar badge, the TUI
picker and `sessions show` keep their existing limits.

## 2026-12-08 — Background review interval

The automatic post-turn memory/skill review can now run on a schedule instead of after every
turn: `post_turn` (today's behaviour), `interval` (every N completed turns) or `session_end`.

### ✨ Added

- **`auxiliary.background_review.trigger`** = `post_turn` | `interval` | `session_end` (default
  `interval`), **`interval`** (5–30, default 10) and **`min_turns`** (1..interval, default 5).
  `enabled` stays the master switch: `false` means no trigger mode runs.
- A review is due only on a **completed turn** — one user request and the response that answers
  it, however many tool calls it made. Tool results, shell commands and intermediate messages
  never advance the counter.
- `interval` mode reviews only the turns since the last **successful** review: the checkpoint
  advances on success, and a failed or preempted review leaves it where it was so the next
  attempt covers the missed turns. The reviewer is told earlier turns were already reviewed, so
  it does not duplicate memory or skill writes.
- `hermes config set` refuses invalid values before writing, leaving the config untouched:
  `interval` outside 5–30, an unknown `trigger`, or `min_turns` above `interval`. An invalid
  `trigger` already in a config file falls back to `interval` at load time with a warning.

### 🧪 Test

- `tests/agent/test_background_review_interval.py`: per-trigger spawn counts, a 20-tool-call turn
  counting as exactly one turn, checkpoint retention after a failed review, `enabled: false`, and
  the load-time fallback for an unknown trigger.

## 2026-12-08 — Dynamic reasoning

Reasoning effort was a single fixed level chosen by the user and applied to every turn. It can now
be decided per turn — by the model itself and by the shape of the request — and switched mid-
conversation, without touching a provider's wire format by hand.

### ✨ Added

- **`agent.reasoning_dynamic` = `auto` | `manual`** (default `manual`). `manual` returns the
  configured reasoning config unchanged, so existing behaviour is byte-identical. The mirror key
  `model_routing.dynamic_reason` accepts `true`/`false` or `auto`/`manual`, so the setting is
  reachable from model routing as well; `agent.reasoning_dynamic_clamp` caps the ceiling.
- **`/reasoning-dynamic [enable|disable|status] [--global]`** — `enable` is Automatic, `disable`
  returns to Manual. Registered once and dispatched in the CLI and the gateway, so messaging
  platforms get it with `/reasoning`.
- **`hermes --reasoning-dynamic enable|disable|status`** applies and persists before the session
  is built, then continues; the value is read back from the live session, not just the config file.
- **`set_reasoning_effort`** — an agent-callable tool exposed only while `auto` is active, so the
  model can raise or lower its own effort mid-conversation. It is bounded by the route's supported
  efforts and the user's clamp; a request above the clamp is capped and says so.
- Per-turn seeding from cheap signals: a short confirmation steps down, a previous tool error or a
  long multi-step request steps up — always inside `route_supported_efforts()` and `clamp_effort()`.

### 🔧 Changed

- The redundant `model_routing` alias is gone from the `/model-routing` command definition. Command
  lookup already folds `_` onto `-`, so `/model_routing` still resolves while the registry carries
  one name.

## 2026-12-08 — Busy input: steer by default, every correction labelled

### Fixed

- **An interruption could be read as a new task.** `redirect()` labelled only later
  corrections; the first one was injected bare, so the model read it as the newest task and
  abandoned the work in progress. The first correction is now prefixed with
  `[Correction to the task already in progress] Apply this change and then CONTINUE the
  original objective`, so a steer can never be taken for a new task.
- **Default busy mode is `steer`.** `display.busy_input_mode` is `steer` (was `interrupt`),
  and the framework fallback for non-TUI surfaces in `session_busy_mode()` changed from
  `interrupt` to `steer`, so a profile without the key cannot reintroduce the
  cancel-and-new-turn behaviour (the TUI keeps `queue`).

## 2026-12-07 — Runtime latency: incremental SSSM recovery, native accelerators, greeting fast path

### Fixed

- **A 33-second first turn was an SSSM full-chain walk, not model latency.** `integrity.recover()`
  called `verify_chain(..., full=True)` on every session open; on the live store (4,723 versions)
  that walked and decoded every payload before routing or the API call. Recovery now uses the
  sidecar-aware incremental walk and re-verifies only the newest 8 rows before trusting the cached
  head. A missing/stale/rewritten sidecar still forces the full walk, a tampered newest payload is
  still caught, and the daily maintenance pass plus explicit `verify_task()` remain full-depth.
- **Greeting/ack turns paid for work they do not need.** For exact trivial prompts the turn now
  skips `pre_llm_call` plugin context, turn-start compaction, auto-title/session-row creation, and
  SSSM state-block injection. `on_turn_complete` still observes and commits the turn, so the next
  substantive turn sees the updated state.
- **Stale-but-valid SSSM sidecar looked like corruption.** `sssmctl verify` and
  `hermes-state-check` now report an older sidecar over a fully verified chain as a `stale` warning
  (exit 0); same-version mismatch, newer-than-head, or a broken chain still fail. `--strict` restores
  hard failure. `sssmctl sidecar-refresh` adds an atomic, dry-run-by-default repair with a timestamped
  backup, and the live sidecar was refreshed (v4722 → v4723).
- **`/model-routing configure … --json` never wrote.** Only `--dry-run` skips the write now; JSON
  reports the saved block (`dry_run: false`) and a write failure is reported without corrupting the
  file. The human output path is unchanged.
- **Free-model fallback could target a free alias as "paid".** `big-pickle` and config-declared
  free-list/routing rows are excluded from `_primary_paid_name`; the paid default path is unchanged.
- **`libsql` fallback spam.** `storage.engine` is set to `sqlite3` on this host (the binding is not
  installed); the probe no longer logs every five seconds.

### Added

- **Native `hermes_native` 0.3.0** (PyO3/abi3): `encode`, `decode`, `loads`, `bytes_saved`,
  `blake2b_hex`, `payload_hash`, `verify_chain`, `canonical_json`, `estimate_tokens`,
  `elision_marker`, `content_text`, `estimate_message_tokens`.
  Wired with guarded fallback in `payload_codec`, `cache_stability.fingerprint`,
  `sssm.integrity` (`payload_hash` fast path only when it matches the stored hash), and
  `sssm.context_builder` (token/marker/message helpers; the window planner stays in Python).
  Rollback: `HERMES_NATIVE=0`.
- **`sssmctl`** — offline-safe `verify`, `recompress`, `prune`, and `sidecar-refresh` against a copy
  of the store; dry-run by default, atomic writes with backup, `--strict` sidecar semantics.
- **`hermes-state-check`** — read-only DB/sidecar/config checks with JSON output and clear exits.
- `window_quantum` documented in `cli-config.yaml.example` (default 16, clamp 1..200) and covered by
  boundary tests; parity scripts now honor `HERMES_NATIVE=1`/`0` for payload, integrity and context.
  Rust `target/` directories are git-ignored per crate.
- Token-reduction setup for this checkout: `.claudeignore`, `CLAUDE.md`, `.claude/` rules/lessons;
  RTK 0.49.0 installed and `@RTK.md` wired into the global Claude instructions.

### Tests

- 332 focused tests pass (SSSM, cache, free-model guard, routing, native integration).
- Native parity: 112 payload + 26 integrity + 55 context checks, each under `HERMES_NATIVE=1` and `0`.
- 25 delegate batch/lifecycle tests pass; the remaining `tests/pm` and `test_subagent_worktree`
  errors are host/environment failures (missing executables/worktree support), not these changes.
- Live read-only check: sidecar `fresh`, 4/4 tasks, both Rust verifiers exit 0; no new watchdog event.

## 2026-12-02 — SSSM remediation: export safety, archived-only deletion, inventory and docs

Follow-up to the SSSM release below, from the remediation audit. Additive; the subsystem
stays **default-off** (`memory.sssm.enabled: false`) and the enablement change is staged
behind one constant (`agent.sssm.config.SSSM_ENABLED_STAGED_DEFAULT`) for the later
verification pass.

### 🔒 Fixed

- **Export redacted nothing** (`hermes_cli/subcommands/sssm.py`, D-20). `export` built the
  bundle and wrote/printed it verbatim unless `--json` was used. Every bundle is now
  redacted before it is printed or written: secret-shaped keys become `<redacted>`, free
  text goes through `agent.redact.redact_sensitive_text(force=True)` plus a local
  assignment pattern, and a bundle that actually changed is marked `"redacted": true`
  with its payload hashes dropped (they describe the unredacted bytes).
- **Export could write inside the source tree** (D-20). `--out` now refuses any path at or
  under this checkout (exit 2) before creating a directory or file.
- **Import accepted any JSON** (D-20). `import` validates `bundle_version` (newer than the
  build is refused), the state `schema_version` against `STATE_FORMAT_VERSION`, task
  identity and a strictly increasing `versions` list, and refuses a redacted bundle unless
  `--accept-redacted` is given. An invalid file never reaches the store, so it cannot
  replace the last-known-good state.
- **No way to remove a task** (D-21). `hermes sssm archive TASK` marks a task archived and
  `hermes sssm delete TASK --yes` deletes only archived tasks, appending a JSON record to
  `$HERMES_HOME/sssm/deletions.jsonl` (task id, versions, per-table row counts, actor).
  A live task is refused with exit 3.
- **`gc` ignored the retention config** (D-21). It used the module constants
  (`keep=200`, `days=90`) and never archived. `gc` now reads `memory.sssm.keep_versions`
  and `memory.sssm.archive_after_days` (flags are explicit overrides), archives stale
  tasks as part of the same policy, and is exposed as `run_gc()` so a scheduler can call
  it without a command line. An explicit config value still applies while SSSM is
  disabled, so turning the subsystem off does not quietly reset retention.

### 🧪 Tests

- `tests/agent/test_sssm_cli_surface.py` — 15 tests: redaction in JSON/text/`--out`,
  repository-tree refusal (root and nested path), import refusal for a newer bundle
  version, a newer state schema, a non-increasing version list and a redacted bundle
  (with the stored version and row count proven unchanged), archived-only deletion plus
  its audit log, `gc` reading retention from `config.yaml`, stale-task archiving, and the
  new subcommands on the parser.

### 🧰 Tooling

- `scripts/capability_inventory.py` — new `sssm` section (config keys from
  `agent.sssm.config.DEFAULTS`, `hermes sssm` subcommands from the real parser, and the
  `sssm` tool from `TOOL_SCHEMA`); `config_keys` also flattens `memory.sssm`; new
  `--merge` mode unions into the existing baseline instead of dropping sections this host
  cannot measure (missing `ruamel`). `scripts/capability_inventory_baseline.json`
  regenerated with `--merge`: the new `sssm` section lists 113 items (34 `memory.sssm`
  config keys, 14 `hermes sssm …` command paths, 58 option strings, and the `sssm` tool
  with its 6 parameters); `config_keys` grew by the same 34 keys; no item was lost, and
  the item sets are byte-identical across two runs.

### 📚 Documentation

- `docs/sssm.md` corrected to match the code: `on_session_start` loads state but runs no
  recovery (recovery is `hermes sssm verify --repair`), `on_session_end` commits but never
  drains or closes the store, interrupted `intended` actions are not downgraded to
  `unknown` at session start, and evidence does not pass through `agent/redact.py` (only
  the CLI redacts). The architecture diagram is now labelled as the package inventory
  rather than the live request path, and keys that are parsed but not consumed are listed
  as such.
- `docs/sssm.md` — new "`hermes update` on a non-default branch" section: the three-way
  parked-branch guard (dirty → skip + exit 1; clean merged → switch; clean unmerged →
  parked switch by default, `update_in_place` merges and never moves) and the safe
  upgrade procedure for a host parked on `2026-10-05-fastembed`.
- `docs/sssm-integration-note.md` — subcommand list, exit codes and export/import safety
  updated.

## 2026-12-02 — Semantic State Space Memory (SSSM): versioned task state as a context-engine decorator

`agent/sssm/` adds an operational state document for the current task — objective,
requirements, claims, evidence pointers, decisions, intended/observed actions, risks
and next action — persisted in its own SQLite database and used to bound the context
sent to the model. It is **additive and default-off**: with
`memory.sssm.enabled: false` (the default) `build_engine()` returns `None`, the host
keeps the exact context engine it built, no database file is created, and no prompt
byte changes. Existing memory, sessions, tools and the agent loop are untouched; no
file outside `agent/sssm/`, the new CLI subcommand, the tests, the docs and the
`config.yaml` block was modified.

### ✨ Added

- **Config surface** (`agent/sssm/config.py`): `memory.sssm` defaults and clamps
  (`enabled` false, `mode: adaptive`, `data_dir: sssm`, `db_filename: sssm.db`,
  threshold/preflight/output-reserve fractions, `keep_last_messages`,
  `state_block_budget_chars`, integrity/retention/retrieval limits, mirror and handoff
  settings), cached `config.yaml` discovery, `validate_section()` that never raises,
  and process-local runtime overrides. Invalid values are clamped or defaulted with a
  warning; unknown keys are preserved on `raw` and ignored.
- **State schema** (`agent/sssm/schema.py`): `STATE_FORMAT_VERSION = 1`, `TaskState`
  with every Appendix-C field group, the `Requirement` / `Claim` / `EvidenceRef` /
  `ArtifactRef` / `Decision` / `ActionRecord` / `Conflict` / `Dependency` / `Risk` /
  `Checkpoint` / `Transition` records, canonical JSON and `payload_hash`. Unknown
  future schema versions are refused rather than partially loaded.
- **Store** (`agent/sssm/store.py`): `sssm.db` with WAL, one writer thread, CAS
  commits inside `BEGIN IMMEDIATE` (a stale version returns
  `CommitResult(conflict=True)` and nothing is overwritten), gapless versions with a
  `parent_hash` chain, `PRAGMA user_version` migrations, normalized entity tables,
  FTS indexes, checkpointing, non-destructive pruning/archiving, and read-only
  handling of a database newer than this build.
- **Integrity** (`agent/sssm/integrity.py`): chain verification, recovery ordering
  (current → checkpoint → newest verifying version), quarantine instead of deletion,
  and a `RecoveryReport` that names the version it restored.
- **Transitions** (`agent/sssm/transition.py`): pure `apply()` that never mutates its
  input, the documented validation codes (`objective_immutable`,
  `fact_requires_evidence`, `assumption_not_fact`, `action_needs_observation`,
  `pinned_never_removed`, `version_monotonic`, `conflict_needs_two`,
  `question_stays_open`, `next_action_explicit`), conflict detection, a keep-both
  merge, and schema migration.
- **Compaction** (`agent/sssm/compaction.py`): the fenced `<sssm_state>` block with a
  fixed section order and a shrinkage order that never drops the objective, pinned
  constraints, decisions/rationale, next action, open questions/conflicts or
  failed-action constraints; the six-part `<sssm_recap>` (objective, established
  facts, applied changes, verification, dead ends, remaining plan); and
  `validate()`, which **rejects** a recap missing a section, a pinned requirement, a
  decision or its rationale, the next action, a fact's evidence reference, or the
  character budget. `compact()` never returns such a recap: a state with no pending
  plan raises `CompactionError` (`empty_remaining_plan`) instead of rendering a
  placeholder the validator would refuse.
- **Bounded assembly** (`agent/sssm/context_builder.py`): `build_active_context()`
  returns `ContextAssembly` (system + state block + protected head + elision marker +
  verbatim tail), measures the result against the budget, keeps the task text
  verbatim, never rewrites a retained message, and returns the input untouched in
  `full_history`.
- **Modes** (`agent/sssm/modes.py`): budget math from model metadata and all six modes
  (`adaptive`, `single_action`, `threshold`, `full_history`, `selective_reading`,
  `hybrid`) with hysteresis so the mode cannot oscillate.
- **Retrieval and evidence** (`agent/sssm/retrieval.py`, `agent/sssm/evidence.py`):
  keyword/exact retrieval over indexed files and persisted messages, iterative
  expansion bounded by `retrieval_expand_rounds`, selective reads hard-capped at 8000
  characters, path-root enforcement, gap reporting instead of guessing, and
  `EvidenceRef` resolution with hash verification, `verified=False` on mismatch and
  `BrokenReference` for missing sources.
- **Observation** (`agent/sssm/observe.py`): tool calls become `action_intend`; a
  matching result becomes `action_observe` with `observed_success` /
  `observed_failure`; no result stays `unknown`.
- **Handoff and tool surface** (`agent/sssm/handoff.py`, `agent/sssm/tools.py`):
  validated JSON bundles that keep pinned constraints, decisions, next action and
  evidence locators, and an optional `sssm` agent tool.
- **Engine** (`agent/sssm/engine.py`): `SssmContextEngine`, a `ContextEngine`
  decorator that proxies token state and unexplored methods to the wrapped engine,
  returns `None` from `select_context` in `full_history`, and falls back to the
  delegate (or the input messages) whenever SSSM raises; `build_engine()` returns
  `None` when disabled or on any construction error.
- **CLI** (`hermes_cli/subcommands/sssm.py`): `hermes sssm status|tasks|show|history|
  export|import|verify|compact|enable|disable|gc` with `--json`.
- **Configuration**: a `memory.sssm` block in this install's `config.yaml`, all keys
  at their documented defaults with `enabled: false`.

### 🔌 Integration (applied, not proposed)

- **`agent/sssm/bridge.py`** — joins the engine's live state to the versioned store.
  Without it the engine worked but nothing was persisted: `hermes sssm status` stayed
  empty and every restart lost the task. The bridge now commits one version per
  completed turn through `SemanticStateManager`, forces the store's `task_id` (the
  engine derives its own from the session, and a mismatch made every commit after the
  first look like a CAS conflict against a task that did not exist), mirrors the
  committed version back into the engine so the two counters stay in lockstep, and
  projects the newest committed state back in on start-up so a restarted agent resumes
  objective, requirements, actions and next action. Any failure degrades to in-memory
  operation and is counted, never raised.
- **`agent/agent_init.py::_build_context_engine`** — wraps the engine that was just
  built in `build_engine(...)`, guarded by `try/except` on both the import and the
  call. With `enabled: false` (or the package absent, or any failure) the host keeps
  the exact object it built, so behaviour is byte-identical.
- **`hermes_cli/main.py`** — registers `build_sssm_parser`, making
  `hermes sssm …` reachable from the real CLI.

### 🧪 Tests

- `tests/agent/test_sssm_config.py` — opt-in default, the six modes, every documented
  default, clamps, unknown keys, garbage YAML, `config.yaml` discovery, runtime
  overrides.
- `tests/agent/test_sssm_schema.py` — closed vocabularies, canonical JSON, stable
  hashing, lossless `TaskState` round-trip, future-version rejection.
- `tests/agent/test_sssm_store.py` — stale CAS rejected with the previous version
  intact, gapless hash-chained versions, failed write does not advance, persistence
  across reopen, entity search, checkpointing, diagnostics.
- `tests/agent/test_sssm_transition.py` — each validation code, pure `apply`, typed
  `ValidationError.code`, keep-both merge.
- `tests/agent/test_sssm_compaction.py` — recap missing a section / pinned constraint /
  rationale / budget is rejected, facts without evidence are rejected, the state block
  keeps the objective and constraints verbatim.
- `tests/agent/test_sssm_context_builder.py` — token budget respected, task text
  verbatim under pressure, system message untouched, inputs never mutated,
  `full_history` byte-identical.
- `tests/agent/test_sssm_retrieval.py` — selective read never exceeds 8000 characters,
  oversized windows clamped, exact identifier found, absent token returns a gap, paths
  outside the allowed roots refused.
- `tests/agent/test_sssm_engine.py` — disabled config yields no engine and no DB,
  delegation is exact, and every seam falls back to the wrapped engine when SSSM
  raises.
- `tests/agent/test_sssm_bridge.py` — one version per turn, engine and store agree on
  `task_id` and version, the hash chain stays intact across bridge writes, a restart
  resumes objective/actions/version, `objective_original` is immutable, and a broken
  manager degrades to an error dict instead of raising.

Each file is also a plain `assert` script (`python3 tests/agent/test_sssm_store.py`)
for environments without pytest. Two end-to-end proofs sit outside pytest collection:

- `tests/e2e/sssm_e2e.py` — disabled→enabled build, a real SQLite database, three
  real turns, hash-chain verification, state block + validated recap, export/import
  round trip, and both failure seams (delegate raise, SSSM injection raise).
- `tests/e2e/sssm_cli_smoke.py` — every `sssm` subcommand against a synthetic
  `sssm.db`, including tamper detection and `enable`/`disable` YAML edits.

### 📚 Documentation

- `docs/sssm.md` — opt-in model, the six modes, every config key and default, storage
  and CAS semantics, compaction/validation, retrieval caps, recovery, CLI, tests and
  troubleshooting.

### ⚙️ Installation

- Nothing to install. SSSM is inert until `memory.sssm.enabled: true`; enabling it
  creates `$HERMES_HOME/sssm/sssm.db` on first session start. Disabling leaves the
  database in place and changes no prompt bytes.

## 2026-11-29 — Execution integrity guard, memory provenance, and `hermes integrity`

Consequential tool calls are now screened at the tool boundary by a deterministic,
fail-closed guard (`agent/integrity/`) instead of by prompt instruction. A remembered
remediation from an unrelated incident can no longer be replayed against live
infrastructure merely because it once worked.

### ✨ Added

- **Execution integrity guard** (`agent/integrity/`): every tool call is classified into an
  effect (`read`, `write_local`, `write_remote`, `power`, `network`, `storage`, `service`,
  `identity`, `repo`, `unknown`) and a risk tier, then decided deterministically. It runs at
  two depths — the floor (`evaluate_command`, called from `tools/approval.py` before yolo /
  `approvals.mode: off` / cron auto-approve, plus the `execute_code` gate) and dispatch
  (`evaluate_call`, called unconditionally from `model_tools.handle_function_call`) — because
  a plugin hook fails open and can be routed around. A guard exception denies consequential
  calls rather than allowing them.
- **Procedure cards** (`agent/integrity/procedures/*.yaml`): a card declares what a
  procedure applies to, its preconditions, justification, forbidden conditions, observe /
  apply / verify / rollback steps. Preconditions are evaluated without `eval` against fresh
  observations; an unknown fact is not true. Shipped cards cover VMX feature-mask stripping,
  vPMC disable, graceful VM shutdown, systemd unit restart and repo discard, and a local card
  in `$HERMES_HOME/integrity/procedures/` overrides a shipped card with the same `id`.
- **Fresh observations and scoped authorization**: state-dependent effects at moderate risk
  or above need a read-only observation of the same target taken in the current task and
  younger than its TTL (`integrity.observation_ttl`); `integrity.require_scope` additionally
  requires the user's own turn to name the effect, derived after recall/skill spans are
  stripped so recalled text cannot widen scope.
- **Memory provenance**: recalled historical actions are parsed into structured records
  (kind, environment, outcome, requirements) and used only to explain a denial or demand a
  satisfied card — history never authorizes. Observations stay in-memory per task with a TTL
  and are never promoted to long-term memory; each decision records the records it recalled.
- **Decision ledger** (`$HERMES_HOME/integrity/ledger.db`, its own SQLite file, not
  `state.db`): denials are written synchronously before the block returns, allows are queued
  to a single writer thread, and an unwritable database falls back to JSONL without lifting
  the denial.
- **`hermes integrity`** (`hermes_cli/subcommands/integrity.py`): read-only inspection with
  `status`, `self-test`, `ledger [--last N]`, `explain <decision-id>`, `cards [--id CARD]`,
  and `--json` on each. `hermes integrity` alone behaves like `status`. Text output is plain,
  deterministic and secret-redacted.
- **Config** (`hermes_cli/config_defaults.py`): new `integrity` section —
  `mode: enforce`, `deny_on_error: true`, `require_scope: true`,
  `observation_ttl: {config: 300, power: 60, service: 120, general: 300}`, `tiers: {}`.
  Purely additive; no existing key or default changed.
- **Docs** (`website/docs/guides/execution-integrity.md`): the guard's model, why hooks are
  not the enforcement point, the two depths, cards, tiers (including how to lower a tier for
  one card via a local override), config keys, lockdown, and the ledger.

### 🧪 Tests

- `tests/hermes_cli/ -k 'parser or subcommand'` passes; `hermes integrity` is registered
  alongside every existing subcommand (superset preserved) and `hermes integrity status`
  runs against an isolated `HERMES_HOME`.

## 2026-11-12 — Two runtime warnings fixed at their cause: the teardown-race RPC rejection and the 12.1s dashboard loop stall

Both warnings were false alarms *about* a real event, so neither is silenced:
each is now reported truthfully, and the stall's cause is fixed.

### 🐛 Fixed

- **`session-scoped RPC rejected … client should resume the stored session`**
  (`tui_gateway/server.py`, `tui_gateway/session_lifecycle.py`). The one
  occurrence on this host (`16:48:24,928`, `method=process.list`,
  `session_id='37e80163'`) was not a stuck client: the same client's
  `session.new` closed that runtime 91ms earlier (`agent_close` at
  `16:48:24,837`) and built `20261112_164824_32bca3` at `16:48:25,160`. The
  desktop status stack polls `process.list` every 5s while a background row is
  on screen, so the poll was simply in flight across its own teardown, and the
  client's 4001 latch moved it on. The teardown claim now records the runtime
  ids it reaps (bounded, 10s — over two poll intervals), and `_sess_nowait`
  answers such a poll at INFO ("raced its own teardown") instead of WARNING.
  The 4001 code and the actionable warning are unchanged for a runtime the
  gateway does *not* remember reaping — that one really is a client parked on a
  dead id.
- **`event loop stalled 12.1s (GIL pressure suspected)`**
  (`hermes_cli/web_server_dashboard.py`). Cause found and measured: memory-wiki's
  `GET /api/plugins/memory-wiki/overview` is `async def` but never awaits, so
  `build_memory_overview()` ran **on** the dashboard event loop — a full scan of
  a 348MB `state.db` (measured 10.657s for `subject_limit=50, day_limit=30`;
  5.809s for `/subjects`), with the time inside
  `_extract_from_text` → `_TITLE_CASE_PHRASE_RE.findall` over every message.
  The plugin mount point now re-registers plugin API routes that are coroutine
  functions containing no await / async-for / async-with opcode as plain `def`
  handlers, so Starlette runs them in its threadpool. A handler that really
  awaits, or that takes a loop-owned `Request`/`Response`/`BackgroundTasks`,
  is left exactly as it was. Applies to every plugin API route, so the same
  shape in tool-slimmer's `async def` handlers is covered too.

### 🔍 Diagnostics

- The loop heartbeat (`hermes_cli/web_server.py`) now samples the loop thread's
  stack from a daemon watcher while the loop is still stuck, and prints it in
  the stall warning. Previously the drift was reported after the loop resumed,
  when the blocking frame was gone, so the log could only say "GIL pressure
  suspected". The captured stack is what identified memory-wiki.

### 🧪 Tests

- `tests/tui_gateway/test_reaped_runtime_rpc_race.py`: teardown race stays
  quiet and still answers 4001, an unknown id still warns with the actionable
  text, an expired reap entry warns again, and the reap map stays bounded.
- `tests/hermes_cli/test_plugin_api_loop_offload.py`: the detector
  (await / async-with / async-for / plain `def` / `Request`-taking are all
  left alone), plus a control that measures the stall before the rewrite and
  its absence after, on the same handler.

### ✅ Verified on DESKTOP-DEV (Windows, dashboard :9119)

- Repro of the real handler under uvicorn with the dashboard's own heartbeat:
  as-mounted → request 11.2s, loop ticked 1×, `event loop stalled 10.3s` with
  the blocking stack named; offload applied → same 11.5s handler, loop ticked
  6×, **no stall warning**.
- Deployed gateway code re-checked in-process: teardown race → 4001, no
  WARNING, INFO line present; unknown id → WARNING preserved.

## 2026-10-15 — Rebased onto `main`: upstream catch-up, content compression, messaging restore (`2026-10-05-fastembed`)

The branch is rebased onto `main` (`c060d225`) so it carries the full upstream
history and every fork commit instead of sitting five weeks behind on a
2026-10-05 base. The vector memory work is preserved as the three carried
commits on top.

[Compare `0e2c33ec1...8f632a266f`](https://github.com/gali1/hermes-agent/compare/0e2c33ec1...8f632a266f)

### ✨ Now inherited from `main` (previously absent on this branch)

- **Content-aware tool-output compression** (`agent/content_compression/`,
  `compression.content_aware.*`): lossless folds and lossless per-type renders
  (JSON, CSV, config) that are round-trip-verified, lossy elision gated on the
  original being persistable and retrievable, and `read_lifecycle` for stale or
  superseded `read_file` results.
- **Agent-callable `send_message`** (`tools/send_message_tool.py`) plus the
  restored `messaging` / `connections` toolsets and the saved
  `platform_toolsets` migration — this branch's older code could not resolve
  those toolsets at all.
- **Reboot continuation** (`agent/session_continuation.py`,
  `$HERMES_HOME/session_continuation.json`) and the shutdown/reboot
  ask-approval tier. The branch's own port of this feature is dropped as
  redundant with main's adapted version.
- **~5 weeks of upstream work**: newer CLI/TUI/gateway internals, config schema
  v51, plugin catalog updates, and security pin bumps.
- Opt-in source builds restored (`HERMES_ALLOW_WHEEL_BUILD=1`).

### 🔧 Changed

- Rebased onto `main`; the branch's 2026-10-05 duplicates of the enhanced
  memory layer, Rekal plugin, reinstall docs and changelog entry are dropped in
  favour of the rebased upstream equivalents already on `main`.
- Dropped the accidental `build/` commit — 876 tracked build artifacts plus a
  pasted README fragment committed as the subject line. `build/` is untracked,
  as on `main`.
- Vector defaults re-homed to `hermes_cli/config_defaults.py`, the single live
  source of `DEFAULT_CONFIG`; `hermes_cli/config.py` only re-exports it, so the
  keys added there by the branch were dead code.
- `pyproject.toml`: the `fastembed` extra re-added on top of main's newer pins
  (`messaging`/`slack`/`matrix` keep main's versions, not the branch's older
  ones); the stale `hindsight` extra is dropped, matching `main`.
- `hermes_cli/config_defaults.py`: added `vector_backend`, `vector_model`,
  `vector_weight`, `vector_max_share`, `vector_index_batch` and `vector_remote`
  to `memory.enhanced`.
- README: the vector-retrieval section is re-homed under Memory and Context and
  now documents the uv and venv/pip install paths, the enable steps, and the
  eval harness.

### 🧪 Tests

- 377 tests pass: the memory matrix (vector, eval, ranking, store, backend,
  enhanced tool surface), session continuation, the hardline blocklist, and
  project metadata.
- End-to-end vector smoke against a throwaway store: 4/4 embeddings indexed,
  `missing: 0`, correct top-1 on all three semantic queries.

## 2026-10-05 — Retrieval calibration: query-aware boosts + lexical anchor (`2026-10-05-fastembed` branch)

Follow-up to the branch's vector work, measured with `scripts/memory_eval.py`
on 400 real session messages (200 memories, 732 queries).

### ✨ Features

- `infer_strategy_boosts()` (`agent/memory/ranking.py`): rule-based query
  classification feeds the existing rank-space boosts — natural-language
  questions lean on the vector/graph arms, identifiers/quoted spans/filenames/
  versions/short keyword bags lean on FTS. Boosts are filtered to arms that
  actually produced candidates, and a question classification with no semantic
  arm degrades to plain RRF instead of damping FTS.
- **Lexical anchoring**: for lookup-shaped queries the strongest BM25 candidate
  is pinned at rank 1 when it is a strong match or a clear leader, so graph or
  vector arms cannot displace exact matches. Exposed as `retrieval.anchored`
  and a per-result `anchored` flag. Question-like queries are never anchored.
- `DEFAULT_RRF_K` 60 → 20: sharpens rank differences for the handful of short
  arms a memory store fuses.

### 🔧 Changed

- Deterministic candidate iteration in `MemoryStore._search_inner` (ordered
  list instead of a set): set order varied with `PYTHONHASHSEED` across
  processes, so identical searches could return different orderings run to run.
- `MemoryStore.search(..., track_access=False)` added; the eval harness uses it
  so benchmarking does not mutate access counts mid-run.

### 📊 Eval (before → after)

- hybrid overall: R@1 `0.30 → 0.54`, R@5 `0.75 → 0.79`, MRR `0.45 → 0.64`
- exact lookups: R@1 `0.22 → 0.75–0.82`, R@5 `0.91 → 0.99`
- keywords: R@1 `0.52 → 0.64–0.80`
- concept: R@1 `0.23 → 0.32–0.38`; entity R@5 `0.51 → 0.55`

### 🧪 Tests

- 248 targeted tests pass; new tests cover the classifier, the anchor, the
  effective-boost filtering, and the ordered candidate iteration.

## 2026-10-05 — Experimental FastEmbed vector backend (`2026-10-05-fastembed` branch)

Experimental branch for trying the vector path. Not intended to merge into
`main` as-is.

### ✨ Features

- **Feature-flagged vector ladder** behind `memory.enhanced.vector_backend`:
  `none` (default), `fastembed` (local ONNX, no PyTorch), `remote`
  (OpenAI-compatible `/embeddings`), `mempalace` adapter.
- **Async embedding indexer**: a daemon worker batches backfill of missing
  embeddings (`vector_index_batch`), so store/search never block on embedding;
  graceful degradation to FTS5-only when the provider is absent.
- **Bounded influence**: `w_vec` is hard-capped at `0.4`, and vector-only
  entries are capped at `vector_max_share` of fused results — the vector arm
  can never dominate lexical retrieval.
- **Recall@k eval harness** (`agent/memory/eval.py` + `scripts/memory_eval.py`):
  mines durable candidates from a real `$HERMES_HOME/state.db`, derives
  exact/keyword/entity/concept queries per memory, and reports recall@1,
  recall@k and MRR for `fts`, `hybrid`, `vector` and `hybrid+vector` without
  printing memory contents.

### 🔧 Changed

- `agent/memory/store.py`: `memory_embeddings` table (FK cascade), embedding
  lifecycle methods, vector-id resolution into the hybrid candidate set,
  `set_vector_weight` / `set_vector_max_share`, vector-only share cap in RRF,
  embedding counts in `health()`.
- `agent/memory/backend.py`: vector support lifecycle in `initialize`/`shutdown`,
  enqueue on store/write/remember, `embedding` block in `health()`.
- `hermes_cli/config.py`: `vector_backend`, `vector_model`, `vector_weight`,
  `vector_max_share`, `vector_index_batch`, `vector_remote` defaults.
- `pyproject.toml`: optional extra `fastembed = ["fastembed>=0.4,<1"]` (not in
  `[all]`). `uv.lock` is not regenerated on this experimental branch (no `uv`
  in the environment) — run `uv lock` before any merge.

### 🧪 Tests

- 17 new tests: `tests/agent/test_memory_vector.py` (12) and
  `tests/agent/test_memory_eval.py` (5); 243 pass across the targeted memory
  matrix.

### 📊 Baseline (real session data, lexical/hybrid only)

- 400 messages → 200 memories → 732 queries: overall R@5 `0.430` (fts) →
  `0.757` (hybrid RRF); concept-query R@5 `0.025` → `0.555`; entity-query R@5
  `0.023` → `0.508`. Vector columns require `pip install '.[fastembed]'` and a
  one-time model download.

## 2026-10-05 — Enhanced memory layer, upstream Rekal plugin & install docs

**Full Changelog**:
[`4d7f8ade3...98ac7de2b`](https://github.com/gali1/hermes-agent/compare/4d7f8ade3...98ac7de2b)

Strictly additive: every existing memory capability (curated `MEMORY.md` /
`USER.md`, the `memory` tool add/replace/remove/batch, external memory
providers, prefetch/sync/session-end/pre-compress lifecycle, profile
isolation, prompt-cache layering, context-engine sanitization, skill
scaffolding stripping) is preserved and behaves identically unless the new
layer is explicitly enabled.

### ✨ Features

- **Additive enhanced memory layer** (`agent/memory/`, opt-in via
  `memory.enhanced.enabled`, data in the profile-scoped
  `$HERMES_HOME/<memory.enhanced.data_dir>/`):
  - Typed records: `MemoryRecord`, `MemoryQuery`, `MemoryResult`,
    `MemoryScope`, `MemorySource`, `MemoryEvidence`, `MemoryLink`,
    `MemoryConflict`, plus extensible type/scope/source constants.
  - Retrieval intelligence: Reciprocal Rank Fusion, rank-space strategy
    boosts, bounded multiplicative scoring, linear/exponential recency decay,
    coarse-date handling, `proof_norm`.
  - Temporal reasoning: rule-based query analysis (14 patterns), lexical
    rewrite that preserves the original query, temporal proximity/coverage.
  - Graph: bounded spreading activation with relation boosts, cycle
    protection, budget and activation threshold.
  - Quality: trigram/normalized dedup, degenerate filtering,
    negation/polarity contradiction detection, bounded evidence confidence,
    rule-based entity extraction, turn mining with secret/`<private>`/
    transient filtering, budgeted recall formatting.
  - Storage: stdlib SQLite + FTS5 with typed lifecycle
    (store/update/supersede/delete/link/unlink/reinforce), idempotent
    migrations, FTS self-heal, `proof_count`/`last_reinforced_at` evidence,
    automatic contradiction links, hybrid retrieval (BM25 + optional vector
    arm + RRF + graph + temporal), per-project weights,
    scope/project/session filters, superseded-row exclusion, full failure
    containment.
  - `EnhancedMemoryBackend` facade with auto-recall, per-turn observation,
    session-end and pre-compression mining, curated-write mirroring,
    diagnostics and graceful degradation to built-in memory.
- **Enhanced `memory` tool actions**: `search`, `recall`, `conflicts`,
  `timeline`, `topics`, `health`, `reinforce` with optional
  `query`/`limit`/`memory_type`/`graph_expand`/`temporal`/`memory_id`
  parameters; clear configuration hint when the layer is disabled.
- **Upstream Rekal plugin** (`plugins/memory/rekal/`): engine and Hindsight
  primitives replaced with the current OpenCode implementations, provider
  rewritten as the Hermes host of the single `mempalace` tool (31
  operations, upstream result formatting and protocol text), auto-recall,
  per-turn/session-end/pre-compression capture, and graceful degradation
  when the optional `mempalace` pip package is absent.

### 🔧 Changed

- `agent/memory_manager.py`: accepts `enhanced_config`; fans prefetch, sync,
  session-end, pre-compress, session-switch, memory-write and shutdown out
  to the backend only when enabled; new `enhanced_requested`,
  `enhanced_enabled`, `enhanced_backend` properties. Provider dispatch is
  untouched.
- `agent/agent_init.py`: creates the memory manager for enhanced-only
  configurations (previously it existed only with an external provider).
- `agent/system_prompt.py`: static memory protocol/trust block added to the
  stable prompt tier only when the layer is active (cache-safe).
- `hermes_cli/config.py`: `memory.enhanced` defaults (`enabled: false`,
  `data_dir: memory_engine`, `auto_recall`, `auto_capture`, `max_recall`,
  `recall_budget_chars`).
- `tools/memory_tool.py` and both dispatch paths
  (`agent/tool_executor.py`, `agent/agent_runtime_helpers.py`): enhanced
  actions wired through without changing add/replace/remove/batch semantics,
  budget checks, approval gate or error shapes.
- Rekal plugin legacy data migrates in place (`source_id`/`target_id` links,
  project-less config, 1–10 importance, missing project/wing/room columns,
  legacy supersede state); old `rekal_engine.py` removed.

### 🧪 Tests

- **347 tests pass** — 72 new core/tool tests plus the existing
  memory-provider, memory-tool and adjacent suites, and 45 plugin tests.
- New suites: `test_memory_ranking`, `test_memory_temporal`,
  `test_memory_graph`, `test_memory_dedup`, `test_memory_contradiction`,
  `test_memory_evidence`, `test_memory_mining`, `test_memory_entities`,
  `test_memory_context`, `test_memory_store`, `test_memory_backend`,
  `test_memory_manager_enhanced`, `test_memory_tool_enhanced`, plus ported
  `tests/plugins/memory/test_rekal_*`.
- Schema-contract tests pin that every parameter the handlers read is
  declared and that existing action enums/batch behavior are unchanged.

### 📚 Documentation

- **README**: reinstall-over-existing guidance (`pip install .` performs a
  code-only replace in the active environment; caveats for managed copies,
  PEP 668, running gateway, unsupported pip/PyPI policy) and system-wide
  installs (`/opt/hermes/venv` + `/usr/local/bin` symlink with per-user
  `HERMES_HOME`, plus Docker / pipx / uv tool / NixOS options).
- **CHANGELOG**: this GitHub-styled release-note entry.

### 📦 Install

- Verified `pip install .` from source in a clean venv: the wheel builds,
  ships `agent/memory/` (28 files) and the updated plugin, imports from
  site-packages, and reinstalls cleanly over an existing `hermes-agent`.

### 🚫 Not included (optional phases)

- Default vector/embedding backend (the optional vector hook exists and
  degrades to FTS5-only retrieval).
- Automatic indexing of existing `MEMORY.md`/`USER.md` into the structured
  store.
- MemPalace pip-package-dependent knowledge-graph/diary/fact-check
  operations (available through the optional plugin when `mempalace` is
  installed).
## 2026-10-15 — Rebased onto `main`: upstream catch-up, content compression, messaging restore (`2026-10-05-fastembed`)

The branch is rebased onto `main` (`c060d225`) so it carries the full upstream
history and every fork commit instead of sitting five weeks behind on a
2026-10-05 base. The vector memory work is preserved as the three carried
commits on top.

[Compare `0e2c33ec1...8f632a266f`](https://github.com/gali1/hermes-agent/compare/0e2c33ec1...8f632a266f)

### ✨ Now inherited from `main` (previously absent on this branch)

- **Content-aware tool-output compression** (`agent/content_compression/`,
  `compression.content_aware.*`): lossless folds and lossless per-type renders
  (JSON, CSV, config) that are round-trip-verified, lossy elision gated on the
  original being persistable and retrievable, and `read_lifecycle` for stale or
  superseded `read_file` results.
- **Agent-callable `send_message`** (`tools/send_message_tool.py`) plus the
  restored `messaging` / `connections` toolsets and the saved
  `platform_toolsets` migration — this branch's older code could not resolve
  those toolsets at all.
- **Reboot continuation** (`agent/session_continuation.py`,
  `$HERMES_HOME/session_continuation.json`) and the shutdown/reboot
  ask-approval tier. The branch's own port of this feature is dropped as
  redundant with main's adapted version.
- **~5 weeks of upstream work**: newer CLI/TUI/gateway internals, config schema
  v51, plugin catalog updates, and security pin bumps.
- Opt-in source builds restored (`HERMES_ALLOW_WHEEL_BUILD=1`).

### 🔧 Changed

- Rebased onto `main`; the branch's 2026-10-05 duplicates of the enhanced
  memory layer, Rekal plugin, reinstall docs and changelog entry are dropped in
  favour of the rebased upstream equivalents already on `main`.
- Dropped the accidental `build/` commit — 876 tracked build artifacts plus a
  pasted README fragment committed as the subject line. `build/` is untracked,
  as on `main`.
- Vector defaults re-homed to `hermes_cli/config_defaults.py`, the single live
  source of `DEFAULT_CONFIG`; `hermes_cli/config.py` only re-exports it, so the
  keys added there by the branch were dead code.
- `pyproject.toml`: the `fastembed` extra re-added on top of main's newer pins
  (`messaging`/`slack`/`matrix` keep main's versions, not the branch's older
  ones); the stale `hindsight` extra is dropped, matching `main`.
- `hermes_cli/config_defaults.py`: added `vector_backend`, `vector_model`,
  `vector_weight`, `vector_max_share`, `vector_index_batch` and `vector_remote`
  to `memory.enhanced`.
- README: the vector-retrieval section is re-homed under Memory and Context and
  now documents the uv and venv/pip install paths, the enable steps, and the
  eval harness.

### 🧪 Tests

- 377 tests pass: the memory matrix (vector, eval, ranking, store, backend,
  enhanced tool surface), session continuation, the hardline blocklist, and
  project metadata.
- End-to-end vector smoke against a throwaway store: 4/4 embeddings indexed,
  `missing: 0`, correct top-1 on all three semantic queries.

## 2026-10-05 — Retrieval calibration: query-aware boosts + lexical anchor (`2026-10-05-fastembed` branch)

Follow-up to the branch's vector work, measured with `scripts/memory_eval.py`
on 400 real session messages (200 memories, 732 queries).

### ✨ Features

- `infer_strategy_boosts()` (`agent/memory/ranking.py`): rule-based query
  classification feeds the existing rank-space boosts — natural-language
  questions lean on the vector/graph arms, identifiers/quoted spans/filenames/
  versions/short keyword bags lean on FTS. Boosts are filtered to arms that
  actually produced candidates, and a question classification with no semantic
  arm degrades to plain RRF instead of damping FTS.
- **Lexical anchoring**: for lookup-shaped queries the strongest BM25 candidate
  is pinned at rank 1 when it is a strong match or a clear leader, so graph or
  vector arms cannot displace exact matches. Exposed as `retrieval.anchored`
  and a per-result `anchored` flag. Question-like queries are never anchored.
- `DEFAULT_RRF_K` 60 → 20: sharpens rank differences for the handful of short
  arms a memory store fuses.

### 🔧 Changed

- Deterministic candidate iteration in `MemoryStore._search_inner` (ordered
  list instead of a set): set order varied with `PYTHONHASHSEED` across
  processes, so identical searches could return different orderings run to run.
- `MemoryStore.search(..., track_access=False)` added; the eval harness uses it
  so benchmarking does not mutate access counts mid-run.

### 📊 Eval (before → after)

- hybrid overall: R@1 `0.30 → 0.54`, R@5 `0.75 → 0.79`, MRR `0.45 → 0.64`
- exact lookups: R@1 `0.22 → 0.75–0.82`, R@5 `0.91 → 0.99`
- keywords: R@1 `0.52 → 0.64–0.80`
- concept: R@1 `0.23 → 0.32–0.38`; entity R@5 `0.51 → 0.55`

### 🧪 Tests

- 248 targeted tests pass; new tests cover the classifier, the anchor, the
  effective-boost filtering, and the ordered candidate iteration.

## 2026-10-05 — Experimental FastEmbed vector backend (`2026-10-05-fastembed` branch)

Experimental branch for trying the vector path. Not intended to merge into
`main` as-is.

### ✨ Features

- **Feature-flagged vector ladder** behind `memory.enhanced.vector_backend`:
  `none` (default), `fastembed` (local ONNX, no PyTorch), `remote`
  (OpenAI-compatible `/embeddings`), `mempalace` adapter.
- **Async embedding indexer**: a daemon worker batches backfill of missing
  embeddings (`vector_index_batch`), so store/search never block on embedding;
  graceful degradation to FTS5-only when the provider is absent.
- **Bounded influence**: `w_vec` is hard-capped at `0.4`, and vector-only
  entries are capped at `vector_max_share` of fused results — the vector arm
  can never dominate lexical retrieval.
- **Recall@k eval harness** (`agent/memory/eval.py` + `scripts/memory_eval.py`):
  mines durable candidates from a real `$HERMES_HOME/state.db`, derives
  exact/keyword/entity/concept queries per memory, and reports recall@1,
  recall@k and MRR for `fts`, `hybrid`, `vector` and `hybrid+vector` without
  printing memory contents.

### 🔧 Changed

- `agent/memory/store.py`: `memory_embeddings` table (FK cascade), embedding
  lifecycle methods, vector-id resolution into the hybrid candidate set,
  `set_vector_weight` / `set_vector_max_share`, vector-only share cap in RRF,
  embedding counts in `health()`.
- `agent/memory/backend.py`: vector support lifecycle in `initialize`/`shutdown`,
  enqueue on store/write/remember, `embedding` block in `health()`.
- `hermes_cli/config.py`: `vector_backend`, `vector_model`, `vector_weight`,
  `vector_max_share`, `vector_index_batch`, `vector_remote` defaults.
- `pyproject.toml`: optional extra `fastembed = ["fastembed>=0.4,<1"]` (not in
  `[all]`). `uv.lock` is not regenerated on this experimental branch (no `uv`
  in the environment) — run `uv lock` before any merge.

### 🧪 Tests

- 17 new tests: `tests/agent/test_memory_vector.py` (12) and
  `tests/agent/test_memory_eval.py` (5); 243 pass across the targeted memory
  matrix.

### 📊 Baseline (real session data, lexical/hybrid only)

- 400 messages → 200 memories → 732 queries: overall R@5 `0.430` (fts) →
  `0.757` (hybrid RRF); concept-query R@5 `0.025` → `0.555`; entity-query R@5
  `0.023` → `0.508`. Vector columns require `pip install '.[fastembed]'` and a
  one-time model download.

## 2026-10-05 — Enhanced memory layer, upstream Rekal plugin & install docs

**Full Changelog**:
[`4d7f8ade3...98ac7de2b`](https://github.com/gali1/hermes-agent/compare/4d7f8ade3...98ac7de2b)

Strictly additive: every existing memory capability (curated `MEMORY.md` /
`USER.md`, the `memory` tool add/replace/remove/batch, external memory
providers, prefetch/sync/session-end/pre-compress lifecycle, profile
isolation, prompt-cache layering, context-engine sanitization, skill
scaffolding stripping) is preserved and behaves identically unless the new
layer is explicitly enabled.

### ✨ Features

- **Additive enhanced memory layer** (`agent/memory/`, opt-in via
  `memory.enhanced.enabled`, data in the profile-scoped
  `$HERMES_HOME/<memory.enhanced.data_dir>/`):
  - Typed records: `MemoryRecord`, `MemoryQuery`, `MemoryResult`,
    `MemoryScope`, `MemorySource`, `MemoryEvidence`, `MemoryLink`,
    `MemoryConflict`, plus extensible type/scope/source constants.
  - Retrieval intelligence: Reciprocal Rank Fusion, rank-space strategy
    boosts, bounded multiplicative scoring, linear/exponential recency decay,
    coarse-date handling, `proof_norm`.
  - Temporal reasoning: rule-based query analysis (14 patterns), lexical
    rewrite that preserves the original query, temporal proximity/coverage.
  - Graph: bounded spreading activation with relation boosts, cycle
    protection, budget and activation threshold.
  - Quality: trigram/normalized dedup, degenerate filtering,
    negation/polarity contradiction detection, bounded evidence confidence,
    rule-based entity extraction, turn mining with secret/`<private>`/
    transient filtering, budgeted recall formatting.
  - Storage: stdlib SQLite + FTS5 with typed lifecycle
    (store/update/supersede/delete/link/unlink/reinforce), idempotent
    migrations, FTS self-heal, `proof_count`/`last_reinforced_at` evidence,
    automatic contradiction links, hybrid retrieval (BM25 + optional vector
    arm + RRF + graph + temporal), per-project weights,
    scope/project/session filters, superseded-row exclusion, full failure
    containment.
  - `EnhancedMemoryBackend` facade with auto-recall, per-turn observation,
    session-end and pre-compression mining, curated-write mirroring,
    diagnostics and graceful degradation to built-in memory.
- **Enhanced `memory` tool actions**: `search`, `recall`, `conflicts`,
  `timeline`, `topics`, `health`, `reinforce` with optional
  `query`/`limit`/`memory_type`/`graph_expand`/`temporal`/`memory_id`
  parameters; clear configuration hint when the layer is disabled.
- **Upstream Rekal plugin** (`plugins/memory/rekal/`): engine and Hindsight
  primitives replaced with the current OpenCode implementations, provider
  rewritten as the Hermes host of the single `mempalace` tool (31
  operations, upstream result formatting and protocol text), auto-recall,
  per-turn/session-end/pre-compression capture, and graceful degradation
  when the optional `mempalace` pip package is absent.

### 🔧 Changed

- `agent/memory_manager.py`: accepts `enhanced_config`; fans prefetch, sync,
  session-end, pre-compress, session-switch, memory-write and shutdown out
  to the backend only when enabled; new `enhanced_requested`,
  `enhanced_enabled`, `enhanced_backend` properties. Provider dispatch is
  untouched.
- `agent/agent_init.py`: creates the memory manager for enhanced-only
  configurations (previously it existed only with an external provider).
- `agent/system_prompt.py`: static memory protocol/trust block added to the
  stable prompt tier only when the layer is active (cache-safe).
- `hermes_cli/config.py`: `memory.enhanced` defaults (`enabled: false`,
  `data_dir: memory_engine`, `auto_recall`, `auto_capture`, `max_recall`,
  `recall_budget_chars`).
- `tools/memory_tool.py` and both dispatch paths
  (`agent/tool_executor.py`, `agent/agent_runtime_helpers.py`): enhanced
  actions wired through without changing add/replace/remove/batch semantics,
  budget checks, approval gate or error shapes.
- Rekal plugin legacy data migrates in place (`source_id`/`target_id` links,
  project-less config, 1–10 importance, missing project/wing/room columns,
  legacy supersede state); old `rekal_engine.py` removed.

### 🧪 Tests

- **347 tests pass** — 72 new core/tool tests plus the existing
  memory-provider, memory-tool and adjacent suites, and 45 plugin tests.
- New suites: `test_memory_ranking`, `test_memory_temporal`,
  `test_memory_graph`, `test_memory_dedup`, `test_memory_contradiction`,
  `test_memory_evidence`, `test_memory_mining`, `test_memory_entities`,
  `test_memory_context`, `test_memory_store`, `test_memory_backend`,
  `test_memory_manager_enhanced`, `test_memory_tool_enhanced`, plus ported
  `tests/plugins/memory/test_rekal_*`.
- Schema-contract tests pin that every parameter the handlers read is
  declared and that existing action enums/batch behavior are unchanged.

### 📚 Documentation

- **README**: reinstall-over-existing guidance (`pip install .` performs a
  code-only replace in the active environment; caveats for managed copies,
  PEP 668, running gateway, unsupported pip/PyPI policy) and system-wide
  installs (`/opt/hermes/venv` + `/usr/local/bin` symlink with per-user
  `HERMES_HOME`, plus Docker / pipx / uv tool / NixOS options).
- **CHANGELOG**: this GitHub-styled release-note entry.

### 📦 Install

- Verified `pip install .` from source in a clean venv: the wheel builds,
  ships `agent/memory/` (28 files) and the updated plugin, imports from
  site-packages, and reinstalls cleanly over an existing `hermes-agent`.

### 🚫 Not included (optional phases)

- Default vector/embedding backend (the optional vector hook exists and
  degrades to FTS5-only retrieval).
- Automatic indexing of existing `MEMORY.md`/`USER.md` into the structured
  store.
- MemPalace pip-package-dependent knowledge-graph/diary/fact-check
  operations (available through the optional plugin when `mempalace` is
  installed).
# Changelog

All notable changes to this project are documented here. Entries follow
GitHub release-note style: feature, change, test, documentation and
installation categories with a compare link per release.

## Unreleased

### Added

- Automatic session-end cleanup of skill-generated files (`skills.session_cleanup`, off by default).
  Skills get a per-session workspace (`${HERMES_SKILL_OUTPUT_DIR}`); files Hermes creates while a skill
  is active are tracked in a per-session manifest and moved to a recoverable trash when the session
  truly ends (`on_session_finalize` / `on_session_reset`), with an orphan sweep after crashes.
  Pre-existing, modified, delivered, kept, git-tracked and protected files are never touched.
- `hermes skills cleanup status|run|restore|purge-trash`, `/keep-artifacts`, `--keep-skill-artifacts`,
  and a skills section in `hermes doctor`.

## 2026-10-15 — Rebased onto `main`: upstream catch-up, content compression, messaging restore (`2026-10-05-fastembed`)

The branch is rebased onto `main` (`c060d225`) so it carries the full upstream
history and every fork commit instead of sitting five weeks behind on a
2026-10-05 base. The vector memory work is preserved as the three carried
commits on top.

[Compare `0e2c33ec1...8f632a266f`](https://github.com/gali1/hermes-agent/compare/0e2c33ec1...8f632a266f)

### ✨ Now inherited from `main` (previously absent on this branch)

- **Content-aware tool-output compression** (`agent/content_compression/`,
  `compression.content_aware.*`): lossless folds and lossless per-type renders
  (JSON, CSV, config) that are round-trip-verified, lossy elision gated on the
  original being persistable and retrievable, and `read_lifecycle` for stale or
  superseded `read_file` results.
- **Agent-callable `send_message`** (`tools/send_message_tool.py`) plus the
  restored `messaging` / `connections` toolsets and the saved
  `platform_toolsets` migration — this branch's older code could not resolve
  those toolsets at all.
- **Reboot continuation** (`agent/session_continuation.py`,
  `$HERMES_HOME/session_continuation.json`) and the shutdown/reboot
  ask-approval tier. The branch's own port of this feature is dropped as
  redundant with main's adapted version.
- **~5 weeks of upstream work**: newer CLI/TUI/gateway internals, config schema
  v51, plugin catalog updates, and security pin bumps.
- Opt-in source builds restored (`HERMES_ALLOW_WHEEL_BUILD=1`).

### 🔧 Changed

- Rebased onto `main`; the branch's 2026-10-05 duplicates of the enhanced
  memory layer, Rekal plugin, reinstall docs and changelog entry are dropped in
  favour of the rebased upstream equivalents already on `main`.
- Dropped the accidental `build/` commit — 876 tracked build artifacts plus a
  pasted README fragment committed as the subject line. `build/` is untracked,
  as on `main`.
- Vector defaults re-homed to `hermes_cli/config_defaults.py`, the single live
  source of `DEFAULT_CONFIG`; `hermes_cli/config.py` only re-exports it, so the
  keys added there by the branch were dead code.
- `pyproject.toml`: the `fastembed` extra re-added on top of main's newer pins
  (`messaging`/`slack`/`matrix` keep main's versions, not the branch's older
  ones); the stale `hindsight` extra is dropped, matching `main`.
- `hermes_cli/config_defaults.py`: added `vector_backend`, `vector_model`,
  `vector_weight`, `vector_max_share`, `vector_index_batch` and `vector_remote`
  to `memory.enhanced`.
- README: the vector-retrieval section is re-homed under Memory and Context and
  now documents the uv and venv/pip install paths, the enable steps, and the
  eval harness.

### 🧪 Tests

- 377 tests pass: the memory matrix (vector, eval, ranking, store, backend,
  enhanced tool surface), session continuation, the hardline blocklist, and
  project metadata.
- End-to-end vector smoke against a throwaway store: 4/4 embeddings indexed,
  `missing: 0`, correct top-1 on all three semantic queries.

## 2026-10-05 — Retrieval calibration: query-aware boosts + lexical anchor (`2026-10-05-fastembed` branch)

Follow-up to the branch's vector work, measured with `scripts/memory_eval.py`
on 400 real session messages (200 memories, 732 queries).

### ✨ Features

- `infer_strategy_boosts()` (`agent/memory/ranking.py`): rule-based query
  classification feeds the existing rank-space boosts — natural-language
  questions lean on the vector/graph arms, identifiers/quoted spans/filenames/
  versions/short keyword bags lean on FTS. Boosts are filtered to arms that
  actually produced candidates, and a question classification with no semantic
  arm degrades to plain RRF instead of damping FTS.
- **Lexical anchoring**: for lookup-shaped queries the strongest BM25 candidate
  is pinned at rank 1 when it is a strong match or a clear leader, so graph or
  vector arms cannot displace exact matches. Exposed as `retrieval.anchored`
  and a per-result `anchored` flag. Question-like queries are never anchored.
- `DEFAULT_RRF_K` 60 → 20: sharpens rank differences for the handful of short
  arms a memory store fuses.

### 🔧 Changed

- Deterministic candidate iteration in `MemoryStore._search_inner` (ordered
  list instead of a set): set order varied with `PYTHONHASHSEED` across
  processes, so identical searches could return different orderings run to run.
- `MemoryStore.search(..., track_access=False)` added; the eval harness uses it
  so benchmarking does not mutate access counts mid-run.

### 📊 Eval (before → after)

- hybrid overall: R@1 `0.30 → 0.54`, R@5 `0.75 → 0.79`, MRR `0.45 → 0.64`
- exact lookups: R@1 `0.22 → 0.75–0.82`, R@5 `0.91 → 0.99`
- keywords: R@1 `0.52 → 0.64–0.80`
- concept: R@1 `0.23 → 0.32–0.38`; entity R@5 `0.51 → 0.55`

### 🧪 Tests

- 248 targeted tests pass; new tests cover the classifier, the anchor, the
  effective-boost filtering, and the ordered candidate iteration.

## 2026-10-05 — Experimental FastEmbed vector backend (`2026-10-05-fastembed` branch)

Experimental branch for trying the vector path. Not intended to merge into
`main` as-is.

### ✨ Features

- **Feature-flagged vector ladder** behind `memory.enhanced.vector_backend`:
  `none` (default), `fastembed` (local ONNX, no PyTorch), `remote`
  (OpenAI-compatible `/embeddings`), `mempalace` adapter.
- **Async embedding indexer**: a daemon worker batches backfill of missing
  embeddings (`vector_index_batch`), so store/search never block on embedding;
  graceful degradation to FTS5-only when the provider is absent.
- **Bounded influence**: `w_vec` is hard-capped at `0.4`, and vector-only
  entries are capped at `vector_max_share` of fused results — the vector arm
  can never dominate lexical retrieval.
- **Recall@k eval harness** (`agent/memory/eval.py` + `scripts/memory_eval.py`):
  mines durable candidates from a real `$HERMES_HOME/state.db`, derives
  exact/keyword/entity/concept queries per memory, and reports recall@1,
  recall@k and MRR for `fts`, `hybrid`, `vector` and `hybrid+vector` without
  printing memory contents.

### 🔧 Changed

- `agent/memory/store.py`: `memory_embeddings` table (FK cascade), embedding
  lifecycle methods, vector-id resolution into the hybrid candidate set,
  `set_vector_weight` / `set_vector_max_share`, vector-only share cap in RRF,
  embedding counts in `health()`.
- `agent/memory/backend.py`: vector support lifecycle in `initialize`/`shutdown`,
  enqueue on store/write/remember, `embedding` block in `health()`.
- `hermes_cli/config.py`: `vector_backend`, `vector_model`, `vector_weight`,
  `vector_max_share`, `vector_index_batch`, `vector_remote` defaults.
- `pyproject.toml`: optional extra `fastembed = ["fastembed>=0.4,<1"]` (not in
  `[all]`). `uv.lock` is not regenerated on this experimental branch (no `uv`
  in the environment) — run `uv lock` before any merge.

### 🧪 Tests

- 17 new tests: `tests/agent/test_memory_vector.py` (12) and
  `tests/agent/test_memory_eval.py` (5); 243 pass across the targeted memory
  matrix.

### 📊 Baseline (real session data, lexical/hybrid only)

- 400 messages → 200 memories → 732 queries: overall R@5 `0.430` (fts) →
  `0.757` (hybrid RRF); concept-query R@5 `0.025` → `0.555`; entity-query R@5
  `0.023` → `0.508`. Vector columns require `pip install '.[fastembed]'` and a
  one-time model download.

## 2026-10-05 — Enhanced memory layer, upstream Rekal plugin & install docs

**Full Changelog**:
[`4d7f8ade3...98ac7de2b`](https://github.com/gali1/hermes-agent/compare/4d7f8ade3...98ac7de2b)

Strictly additive: every existing memory capability (curated `MEMORY.md` /
`USER.md`, the `memory` tool add/replace/remove/batch, external memory
providers, prefetch/sync/session-end/pre-compress lifecycle, profile
isolation, prompt-cache layering, context-engine sanitization, skill
scaffolding stripping) is preserved and behaves identically unless the new
layer is explicitly enabled.

### ✨ Features

- **Additive enhanced memory layer** (`agent/memory/`, opt-in via
  `memory.enhanced.enabled`, data in the profile-scoped
  `$HERMES_HOME/<memory.enhanced.data_dir>/`):
  - Typed records: `MemoryRecord`, `MemoryQuery`, `MemoryResult`,
    `MemoryScope`, `MemorySource`, `MemoryEvidence`, `MemoryLink`,
    `MemoryConflict`, plus extensible type/scope/source constants.
  - Retrieval intelligence: Reciprocal Rank Fusion, rank-space strategy
    boosts, bounded multiplicative scoring, linear/exponential recency decay,
    coarse-date handling, `proof_norm`.
  - Temporal reasoning: rule-based query analysis (14 patterns), lexical
    rewrite that preserves the original query, temporal proximity/coverage.
  - Graph: bounded spreading activation with relation boosts, cycle
    protection, budget and activation threshold.
  - Quality: trigram/normalized dedup, degenerate filtering,
    negation/polarity contradiction detection, bounded evidence confidence,
    rule-based entity extraction, turn mining with secret/`<private>`/
    transient filtering, budgeted recall formatting.
  - Storage: stdlib SQLite + FTS5 with typed lifecycle
    (store/update/supersede/delete/link/unlink/reinforce), idempotent
    migrations, FTS self-heal, `proof_count`/`last_reinforced_at` evidence,
    automatic contradiction links, hybrid retrieval (BM25 + optional vector
    arm + RRF + graph + temporal), per-project weights,
    scope/project/session filters, superseded-row exclusion, full failure
    containment.
  - `EnhancedMemoryBackend` facade with auto-recall, per-turn observation,
    session-end and pre-compression mining, curated-write mirroring,
    diagnostics and graceful degradation to built-in memory.
- **Enhanced `memory` tool actions**: `search`, `recall`, `conflicts`,
  `timeline`, `topics`, `health`, `reinforce` with optional
  `query`/`limit`/`memory_type`/`graph_expand`/`temporal`/`memory_id`
  parameters; clear configuration hint when the layer is disabled.
- **Upstream Rekal plugin** (`plugins/memory/rekal/`): engine and Hindsight
  primitives replaced with the current OpenCode implementations, provider
  rewritten as the Hermes host of the single `mempalace` tool (31
  operations, upstream result formatting and protocol text), auto-recall,
  per-turn/session-end/pre-compression capture, and graceful degradation
  when the optional `mempalace` pip package is absent.

### 🔧 Changed

- `agent/memory_manager.py`: accepts `enhanced_config`; fans prefetch, sync,
  session-end, pre-compress, session-switch, memory-write and shutdown out
  to the backend only when enabled; new `enhanced_requested`,
  `enhanced_enabled`, `enhanced_backend` properties. Provider dispatch is
  untouched.
- `agent/agent_init.py`: creates the memory manager for enhanced-only
  configurations (previously it existed only with an external provider).
- `agent/system_prompt.py`: static memory protocol/trust block added to the
  stable prompt tier only when the layer is active (cache-safe).
- `hermes_cli/config.py`: `memory.enhanced` defaults (`enabled: false`,
  `data_dir: memory_engine`, `auto_recall`, `auto_capture`, `max_recall`,
  `recall_budget_chars`).
- `tools/memory_tool.py` and both dispatch paths
  (`agent/tool_executor.py`, `agent/agent_runtime_helpers.py`): enhanced
  actions wired through without changing add/replace/remove/batch semantics,
  budget checks, approval gate or error shapes.
- Rekal plugin legacy data migrates in place (`source_id`/`target_id` links,
  project-less config, 1–10 importance, missing project/wing/room columns,
  legacy supersede state); old `rekal_engine.py` removed.

### 🧪 Tests

- **347 tests pass** — 72 new core/tool tests plus the existing
  memory-provider, memory-tool and adjacent suites, and 45 plugin tests.
- New suites: `test_memory_ranking`, `test_memory_temporal`,
  `test_memory_graph`, `test_memory_dedup`, `test_memory_contradiction`,
  `test_memory_evidence`, `test_memory_mining`, `test_memory_entities`,
  `test_memory_context`, `test_memory_store`, `test_memory_backend`,
  `test_memory_manager_enhanced`, `test_memory_tool_enhanced`, plus ported
  `tests/plugins/memory/test_rekal_*`.
- Schema-contract tests pin that every parameter the handlers read is
  declared and that existing action enums/batch behavior are unchanged.

### 📚 Documentation

- **README**: reinstall-over-existing guidance (`pip install .` performs a
  code-only replace in the active environment; caveats for managed copies,
  PEP 668, running gateway, unsupported pip/PyPI policy) and system-wide
  installs (`/opt/hermes/venv` + `/usr/local/bin` symlink with per-user
  `HERMES_HOME`, plus Docker / pipx / uv tool / NixOS options).
- **CHANGELOG**: this GitHub-styled release-note entry.

### 📦 Install

- Verified `pip install .` from source in a clean venv: the wheel builds,
  ships `agent/memory/` (28 files) and the updated plugin, imports from
  site-packages, and reinstalls cleanly over an existing `hermes-agent`.

### 🚫 Not included (optional phases)

- Default vector/embedding backend (the optional vector hook exists and
  degrades to FTS5-only retrieval).
- Automatic indexing of existing `MEMORY.md`/`USER.md` into the structured
  store.
- MemPalace pip-package-dependent knowledge-graph/diary/fact-check
  operations (available through the optional plugin when `mempalace` is
  installed).
