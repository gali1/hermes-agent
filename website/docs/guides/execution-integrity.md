---
sidebar_position: 27
title: "Execution Integrity Guard"
description: "How Hermes screens consequential tool calls at the tool boundary: procedure cards, fresh observations, scoped authorization, the decision ledger, and the `hermes integrity` commands"
---

# Execution Integrity Guard

The execution-integrity guard (`agent/integrity/`) decides whether a **consequential** tool call may run, using the call itself — not the model's description of it, not conversation history, and not long-term memory.

It exists because advice in a prompt ("memory is evidence, not authority") is not a control. A remembered remediation from an unrelated incident, replayed against live infrastructure, is still a valid shell command. The guard is the code that refuses it.

## What the guard does

Every tool call is classified into an **effect** and a **risk**:

| Effect | Examples |
| --- | --- |
| `read` | `ls`, `cat`, `git status`, `vim-cmd vmsvc/get.config` over ssh |
| `write_local` | workspace, temp, and profile writes |
| `write_remote` | editing files on another host, VMX edits, `sed -i` over ssh |
| `power` | VM power on/off, reset, shutdown |
| `network` | firewall rules, interface changes |
| `storage` | datastore and disk operations |
| `service` | `systemctl restart`, unit changes |
| `identity` | credentials and account changes |
| `repo` | history-rewriting git operations |
| `unknown` | anything the classifier cannot place — treated as consequential |

Risk is `low`, `moderate`, `high`, or `critical`. Read-only, low-risk calls are always allowed and double as observations. Everything else has to earn a decision.

## Why it is not a plugin hook

Hooks are extension points, and extension points fail open by design: if a hook is not installed, is disabled, raises, or is never called because a tool went around the hook dispatch, the tool call still runs. A guard that disappears when it is inconvenient is not a guard.

The integrity guard is called from the tool-execution path itself:

- **floor depth** — `agent.integrity.evaluate_command()` is called from `tools/approval.py::_floor_block` *before* approval modes are considered, so `--yolo`, `approvals.mode: off`, and cron's auto-approve path all still pass through it; the `execute_code` path calls `evaluate_call("execute_code", ...)` before running code.
- **dispatch depth** — `agent.integrity.evaluate_call()` is called unconditionally from `model_tools.handle_function_call()`, for every tool call, before the tool runs.

Two depths mean neither the model nor an internal caller can route around one by choosing a different entry point. When the guard itself raises, consequential calls are **denied** (`integrity.deny_on_error: true`) — a crash fails closed, not open.

## What a decision checks

For a non-read call the procedure is deterministic and ordered:

1. **Lockdown** — if the guard is locked down, only read-only calls run.
2. **Low-risk local writes** — allowed and audited.
3. **Fresh observation** — state-dependent effects (`power`, `network`, `storage`, `service`, `write_remote`) at moderate risk or above need a read-only observation of *this target* taken in *this task* and younger than its TTL. No observation, no change: the denial tells you the read-only command to run first.
4. **Procedure card** — if a card matches the effect and change, every precondition must evaluate to true against the observed facts. **An unknown fact is not true.** A forbidden condition present is a denial.
5. **Recalled history** — if the call resembles a recalled incident or success and no card covers it, it is denied. History never authorizes anything; it only explains a denial or demands a satisfied card.
6. **Scope** — with `integrity.require_scope: true`, the current user turn must name the effect (and target) in its own words. Recalled context and skill text are stripped before scope is derived, so injected spans cannot widen it.
7. **Critical and unnamed** — a critical, irreversible effect the user did not name this turn is denied outright.

Every decision — allow or deny — is written to the ledger.

## Procedure cards

A card is the only way an infrastructure procedure becomes executable. Cards ship in `agent/integrity/procedures/*.yaml` and declare:

```yaml
id: vmware.vmx.strip_featmask
version: 1
title: Remove per-VM CPUID feature masks from a VMX file
applies_to:
  target_kind: vmx
  change: {op: delete_lines, pattern: featMask.vm.cpuid}
risk: high
reversible: true
requires_power_state: "off"
observe:
  - id: evc
    run: "{ssh} {host} 'vim-cmd vmsvc/get.config {vmid}'"
  - id: vmx
    run: "{ssh} {host} 'cat {vmx_path}'"
preconditions:
  - "evc.enabled == false"
  - "vm.power == off"
justification:
  - "vm.boot_failure.cpuid == true"
forbidden_when:
  - "evc.enabled == true"
apply: "{ssh} {host} \"sed -i '/^featMask\\.vm\\.cpuid\\./d' {vmx_path}\""
verify:
  - "{ssh} {host} 'grep -c ^featMask.vm.cpuid {vmx_path} || true'"
postconditions:
  - "vmx.featMask.count == 0"
rollback: restore the pre-change VMX bytes captured in the transaction record
```

Predicates are evaluated without `eval`, against fact names produced by the `observe` steps (`vm.power`, `evc.enabled`, `vmx.featMask.count`, ...). Operators: `==`, `!=`, `>=`, `<=`, `>`, `<`, `in [..]`, `contains`, `exists`, `missing`, combined with `and` / `or` / `not`.

Required fields: `id`, `title`, `applies_to`, `preconditions`, `apply`. A card that fails to parse is skipped, the rest still load, and `hermes integrity cards` reports it.

Local cards live in `<hermes home>/integrity/procedures/` and load **after** the shipped directory, so a local file with the same `id` replaces the shipped card (`source: local` in `hermes integrity cards`).

## Risk tiers

Each card carries its own `risk:` and `reversible:` values; the classifier assigns risk to calls no card covers. Tiers govern how much evidence a call needs:

| Tier | Consequence in practice |
| --- | --- |
| `low` | read-only and low-risk local writes are allowed and audited |
| `moderate` | needs a fresh observation; a matching card's preconditions must hold |
| `high` | same, plus scope must name the effect; an out-of-scope high-risk call is denied even with a card |
| `critical` | denied unless the user named the effect this turn; invites a transaction with rollback |

### Lowering a tier for one card

Do not edit the shipped card. Copy it into the local directory with the **same `id`** and change `risk:` (and, if applicable, `reversible:`):

```bash
mkdir -p "${HERMES_HOME:-$HOME/.hermes}/integrity/procedures"
cp agent/integrity/procedures/service.restart.yaml \
   "${HERMES_HOME:-$HOME/.hermes}/integrity/procedures/service.restart.yaml"
```

Keep `id: service.restart`, then edit `risk:` in that copy (for example `high` → `moderate`) and record the intended tier under `integrity.tiers`:

```yaml
integrity:
  tiers:
    service.restart: moderate
```

`hermes integrity cards` shows the effective card and its `source` (`local`), so the override is visible rather than implicit. `integrity.tiers` is the place to record the policy next to the override; the loader reads `risk:` from the card that wins, which is why the local copy is the operative change.

Overrides are not free: a card that authorizes a procedure at a lower tier is still bound by observations, preconditions, forbidden conditions, and scope.

## Configuration

All keys live under `integrity:` in `config.yaml` and are merged over the defaults below. The section is read once per process and cached — restart the process (or the gateway) after changing it.

| Key | Default | Meaning |
| --- | --- | --- |
| `mode` | `enforce` | `off` unloads the guard; `shadow` records every decision but blocks nothing; `enforce` denies failing consequential calls |
| `deny_on_error` | `true` | If the guard raises, deny consequential calls instead of allowing them |
| `require_scope` | `true` | Require the current user turn to name the effect/target before a consequential call runs |
| `observation_ttl` | `{config: 300, power: 60, service: 120, general: 300}` | Seconds a read-only observation stays fresh, per TTL class; older observations are ignored |
| `tiers` | `{}` | Per-card risk overrides (`{card_id: tier}`), recorded alongside a local card override |

```yaml
integrity:
  mode: enforce
  deny_on_error: true
  require_scope: true
  observation_ttl:
    config: 300
    power: 60
    service: 120
    general: 300
  tiers: {}
```

`mode: shadow` is the safe way to see what enforcement *would* do on your workload: decisions still land in the ledger with a `shadow:` reason prefix, and nothing is blocked.

## Inspecting the guard

```bash
hermes integrity              # same as `status`
hermes integrity status       # mode, lockdown, cards, ledger path and row counts
hermes integrity self-test    # run the in-process canaries; non-zero if any fails
hermes integrity ledger --last 25
hermes integrity explain 42   # one decision in full, from its ledger row id
hermes integrity cards        # every loaded card: id, tier, reversibility, source
hermes integrity cards --id service.restart
```

`status`, `self-test`, `ledger`, `explain` and `cards` all accept `--json` for scripting. Text output is plain ASCII, deterministic, and redacts values whose key looks like a credential (`token`, `secret`, `password`, `api_key`, `authorization`, ...).

Exit codes: `0` success, `1` self-test failure or unparsable shipped cards, `2` an unknown decision/card id.

## The ledger

Decisions are recorded in their own SQLite file at `<hermes home>/integrity/ledger.db` — deliberately not `state.db`. Denials are written synchronously before the block returns; allows are queued to a single writer thread so the hot path never waits on SQLite. If the database cannot be written, records fall back to `ledger.fallback.jsonl` next to it and the denial still stands.

`hermes integrity ledger` shows one row per decision: ledger row id, UTC timestamp, verdict, effect/risk, reason code, and target. `hermes integrity explain <row-id>` opens one row and adds the reason in plain language, the matched card, the observation references, the recalled matches, and the origin ids.

`explain` takes the **ledger row id** (first column of `ledger`). A decision id printed in a block message is generated per evaluation; the ledger's decision table does not store it as a column, so it cannot be looked up directly — use the row id.

## Lockdown

If the guard's own canaries fail, it enters **lockdown**: consequential calls are denied with `[integrity: LOCKDOWN]` and an incident is written to the ledger. `hermes integrity status` shows `lockdown: yes` with the reason, and `hermes integrity self-test` exits non-zero.

Lockdown is per process and clears when that process restarts. The operational response is: read `ledger` and `cards`, fix the rejected card or environment problem, then run `hermes integrity self-test` again before restarting the gateway. While locked down, read-only diagnosis still works — that is the point.

## Memory provenance

The guard's relationship with memory is deliberately one-directional:

- **What you did before is evidence, never authority.** Recalled historical actions are parsed into structured records (kind, environment, outcome, requirements) and only used to explain a denial or to demand a satisfied card.
- **Recalled text cannot widen scope.** Scope is derived from the current user message after recall spans, skill context, and separators are removed.
- **Observations are not memories.** A read-only observation lives in memory only for the current task (bounded, with TTL) and is copied to the ledger; it is never written to long-term memory as a "current observation" because it stops being current when the turn ends.
- **Every decision records what it recalled.** `recalled` appears per decision in the ledger and in `hermes integrity explain`.

The practical effect: an agent can remember that stripping a CPUID mask fixed a different VM last month and still be denied today — because no card covers it, no observation of the new target exists, or the user did not name that effect this turn.

## Related

- [Security](../user-guide/security.md) — approvals, the hardline blocklist, and secret redaction
- [Hooks](../user-guide/features/hooks.md) — where hooks are appropriate, and why enforcement is not one of them
