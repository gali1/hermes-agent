# SSSM → `agent/agent_init.py` integration note

Status: **applied** on branch `hermes-agent-lab` (this worktree). The one host edit
SSSM needs is in place; it is repeated below exactly as committed so it can be
reviewed or reversed. The new files it depends on are `agent/sssm/engine.py` and
`hermes_cli/subcommands/sssm.py` (sibling `agent/sssm/*` modules are owned by their
own change).

Why one patch: `agent/agent_init.py::_build_context_engine` already assigns
`agent.context_compressor` in both branches (plugin engine at ~L1799, built-in
`ContextCompressor` at ~L1827). SSSM is a decorator, so the only thing missing is
one wrap at the end of that function. Nothing else in the host changes.

---

## 1. The applied patch (`git diff agent/agent_init.py`)

```diff
@@ -1839,6 +1839,20 @@ def _build_context_engine(agent, _agent_cfg, cs, _custom_providers, _effective_c
             min_tail_user_messages=cs.min_tail_users, tail_mode=cs.tail_mode,
             custom_providers=_custom_providers,
         )
+    # SSSM (opt-in, memory.sssm.enabled) decorates the engine that was just built.
+    # Any failure here leaves the host with the exact engine it had before.
+    try:
+        from agent.sssm.engine import build_engine as _sssm_build_engine
+    except Exception:
+        _sssm_build_engine = None
+    if _sssm_build_engine is not None:
+        try:
+            agent.context_compressor = (
+                _sssm_build_engine(agent.context_compressor, agent=agent, agent_cfg=_agent_cfg)
+                or agent.context_compressor
+            )
+        except Exception:
+            pass
     _bind_session_state = getattr(agent.context_compressor, "bind_session_state", None)
     if callable(_bind_session_state):
         from agent.conversation_compression import context_engine_persistence, context_engine_session_db
```

### What each line does

1. imports `build_engine` without importing `agent.sssm` at module load (agent
   startup pays nothing when SSSM is off), and without a top-level import that
   would break a tree where the package is absent;
2. makes an absent or broken package a no-op (`None`) instead of an
   `ImportError` in agent construction;
3. replaces `agent.context_compressor` **only** when `build_engine` returns an
   engine. `build_engine` returns `None` when `memory.sssm.enabled` is false,
   when the config is unreadable, on any construction error, or when the delegate
   is `None` — in all of those cases the assignment falls back to the object the
   host just built (`or agent.context_compressor`), so the host keeps the exact
   engine it already had.

Precedence inside `build_engine`: explicit `config` argument → `_agent_cfg["memory"]["sssm"]`
→ `agent.sssm.config.load_config()` (which owns validation, clamps and the cached
`$HERMES_HOME/config.yaml` read) → a local YAML-subset reader in `agent/sssm/engine.py`
→ built-in defaults. `hermes_home` comes from `agent.hermes_home` via
`build_engine`, so profile isolation is preserved.

One deliberate alignment: `agent/sssm/config.py` ships `memory.sssm.enabled: false`
(opt-in) even though spec §7.2 sketches `true`. The engine defers to
`agent.sssm.config` whenever it is importable, so `hermes sssm status` and
`build_engine` can never disagree about whether SSSM is on. Turn it on with
`hermes sssm enable` (that writes the config key; the patch itself never does).

Insertion point matters: the wrap sits **before** `_bind_session_state` is looked
up and before `_cc = agent.context_compressor`, so every later consumer
(`bind_session_state`, micro-compaction flags, checkpoint gating) sees the wrapper,
and the wrapper forwards attribute reads/writes to the delegate.

---

## 2. Rollback

Three independent, all-cheap levels:

1. **Kill switch (no code change, takes effect on restart):**

   ```bash
   hermes sssm disable     # sets memory.sssm.enabled: false in $HERMES_HOME/config.yaml
   ```

   `build_engine` returns `None`, the patch assigns the original object
   back, and every SSSM code path is inert: no DB file is created, no prompt bytes
   change. Re-enable with `hermes sssm enable`.

2. **Reverse the patch:**

   ```bash
   git checkout -- agent/agent_init.py     # only this file carries the host edit
   python3 -m py_compile agent/agent_init.py
   ```

   Or delete the `# SSSM (opt-in …)` block by hand — it is contiguous and has no
   other references.

3. **Remove the feature:** delete `agent/sssm/engine.py`,
   `hermes_cli/subcommands/sssm.py`, and the three `main.py` lines from §3. State
   files under `$HERMES_HOME/sssm/` are **not** deleted by any rollback path;
   remove them manually only if you intend to discard task state.

---

## 3. CLI registration (applied: 3 lines in `hermes_cli/main.py`)

`hermes sssm …` also works standalone, without the main parser:

```bash
python3 -m hermes_cli.subcommands.sssm --help
python3 -m hermes_cli.subcommands.sssm status --json
```

The applied registration in `hermes_cli/main.py::_build_cli_parser`, next to the
other subcommand builders:

```python
from hermes_cli.subcommands.sssm import build_sssm_parser
build_sssm_parser(subparsers)
```

`build_sssm_parser(subparsers)` defaults its handler to `run_sssm_command`; no
`cmd_sssm` shim was needed. Verified by building a parser over a bare
`argparse` subparsers group: `sssm` is registered with
`archive, compact, delete, disable, enable, export, gc, history, import, show, status,
tasks, verify`, and `sssm status --json` parses to
`{'command': 'sssm', 'sssm_command': 'status', 'func': run_sssm_command, 'json': True}`.

Exit codes: `0` ok, `1` task/version/file not found, `2` usage (including an export
`--out` inside this checkout), `3` integrity failure or a write the installed backend
cannot perform.

`export` redacts the bundle (secret-looking keys, then free text through
`agent/redact.py`) before printing or writing it, and refuses any path inside the source
tree. A bundle that was actually redacted says so and drops its payload hashes, so
`import` refuses it unless `--accept-redacted` is passed; `import` also validates the
bundle format and never replaces the stored state with an invalid file.

---

## 4. Known interaction (one line, worth knowing)

`isinstance(x, ContextCompressor)` is false for the wrapper, because a decorator
is a different type. Two host checks are affected:

* `_bind_session_state` — **unaffected**: the wrapper proxies `bind_session_state`
  to the delegate, so binding still happens on the real compressor.
* `if cs.prepare_ahead and isinstance(_cc, ContextCompressor)` — when SSSM is
  enabled, prepared (background) compaction is not attached to the built-in
  compressor. This is a latency optimisation, not a correctness path. If it
  matters, extend `SssmContextEngine` with a `prepared_compaction` passthrough (or
  run `context.engine: compressor` until then); do not weaken the `isinstance`
  branch in `agent_init.py`.

Micro-compaction flags (`_micro_compact_*`) are set through the wrapper and are
forwarded to the delegate because `__setattr__` writes through for attributes the
delegate already has.

---

## 5. Verification performed

```text
$ python -m pytest tests/agent/test_sssm_*.py -q
81 passed in 4.58s

$ python -m compileall -q agent/sssm hermes_cli/subcommands/sssm.py agent/agent_init.py
compiled-ok

$ python scratch/sssm_e2e.py            # real SQLite, real turns, disabled→enabled
16 passed, 0 failed
E2E OK

$ python scratch/sssm-cli-smoke.py      # every subcommand against a synthetic sssm.db
FAILURES: 0

$ python -c "…build_sssm_parser over bare argparse…"
sssm registered, 11 subcommands, 'sssm status --json' parses
```

Behavioural smoke checks (throwaway scripts outside the worktree) covered: disabled
config → `None`; enabled config → wrapper; delegate `select_context` failure →
`None`; SSSM exception → delegate's own result (list preserved, `None` preserved);
`intended` → `observed_success`/`observed_failure` with evidence ids and no status
regression; observation idempotent across repeated turns; `full_history` mode
byte-identical for `select_context` and `compress`; `clone_for_agent` distinct
engine sharing task state; CLI read-only path over a synthetic `sssm.db`
(status/tasks/show/history/export/verify, tampered payload → exit 3),
`enable`/`disable` config edits that preserve surrounding YAML, and a full
`hermes sssm compact` round trip against the real `SSSMStore` /
`SemanticStateManager` (state block rendered, new version committed, `verify` still
exit 0 afterwards). The read-only CLI path was exercised both with and without
`agent/sssm/store.py` present, so the fallback is not theoretical.

One contract fixed while proving it end to end: `ContextCompactionEngine.compact()`
used to render `(none recorded — unresolved)` into REMAINING PLAN for a state with
no pending work, and `validate()` then rejected that same recap
(`empty_remaining_plan`). `compact()` now raises `CompactionError` with that code
instead of returning an artefact the validator refuses; two tests pin the contract
(`test_compact_refuses_a_state_with_no_remaining_plan`,
`test_compact_then_validate_is_consistent_when_a_plan_exists`).
