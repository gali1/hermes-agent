# agent/integrity — area guide

**What this is.** A deterministic, fail-closed guard at the tool-execution boundary. Every
consequential call must pass it, whatever the model believes, whichever dispatch path it
came from, and whatever the approval mode is.

**Why it is not a plugin hook.** `agent/tool_executor.py::_pre_tool_block` is deliberately
fail-open: any exception in a `pre_tool_call` hook means the call proceeds. That is correct
for convenience plugins and fatal for a safety check. Do not build safety checks as plugin
hooks. This package is core code, called directly.

## Enforcement depths (both are required)

| Depth | Entry point | Why |
| --- | --- | --- |
| Floor | `tools/approval.py::_floor_block` → `evaluate_command()` | Runs before yolo, `mode: off`, cron approve mode and the smart guardian, so no session setting bypasses it |
| Dispatch | `model_tools.handle_function_call` → `evaluate_call()` | Called after alias/bridge resolution, before the registry call; cannot be skipped by `skip_pre_tool_call_hook` |
| `execute_code` | `tools/approval.py::check_execute_code_guard` → `evaluate_call("execute_code", …)` | Scripts spawn processes without passing through `terminal()` |

## Decision order (`evaluate_call` → `_decide`)

1. `read`/`low` → allow (and the result is recorded as an **observation**).
2. Local, low-risk writes → allow, ledger only.
3. Lockdown → deny everything consequential.
4. Fresh observation required for `power`/`network`/`storage`/`service`/`write_remote`
   (`integrity.observation_ttl`, default 300 s config / 60 s power).
5. Procedure card matched → **every** precondition must evaluate true against those
   observations. Unknown is not true.
6. Recalled-history resemblance with no matching card → deny and name the memory.
7. Scoped authorization: the current user turn must name the effect family and target.
8. Critical + irreversible without an explicit current-turn scope → deny.
9. Otherwise allow, and the caller may wrap it in a transaction.

Any exception inside the guard denies a consequential call (I-13).

## Procedure cards

`agent/integrity/procedures/*.yaml` (shipped) and `<hermes home>/integrity/procedures/`
(user-owned, loaded second). A card is the only way an infrastructure procedure becomes
executable. Required fields: `id`, `title`, `applies_to`, `preconditions`, `apply`.

A card that fails validation is skipped and reported; the rest still load. Removing a
precondition to make a card pass is never the fix — add the observation instead.

Predicate grammar: `fact OP value` with `==`, `!=`, `>`, `<`, `>=`, `<=`, `in [..]`,
`contains`, `exists`, `missing`, joined with `and` / `or` / `not`. No `eval`. Facts come
only from this task's observations.

## Adding a dispatch path

If a new caller reaches tools without going through `model_tools.handle_function_call`,
add an explicit `evaluate_call()` at its boundary and a test in `tests/integrity/`. A new
path without the guard is a regression, not a feature.

## Ledger

`<hermes home>/integrity/ledger.db` (WAL, `user_version` migration once per file per
process, single writer thread, deny records written synchronously, JSONL fallback if the
file cannot be written). **Never** add these tables to `state.db`.

## Debugging

```
hermes integrity status
hermes integrity self-test
hermes integrity ledger --last 20
hermes integrity explain <decision-id>
```

`mode: shadow` in `config.yaml` (`integrity.mode`) records what would be denied without
blocking — use it to measure false positives before enforcing. `mode: off` disables the
guard entirely; that is a deliberate operator choice and is recorded.
