# Cache Stability Guard (C3)

Status: implemented — `agent/cache_stability/` + status-bar regime label (guard is
observe-only by design; the user-visible fix is the honest metric + lifetime ratio)
Scope: `deepseek-v4.1-flash` on `opencode-zen` (OpenAI chat-completions wire)
Reported: status line showed `cache_hit 20.5%` (was ~95–98%)
Directive: `/mnt/e/Downloads/hermes-prompt-cache-stability-directive.md` (H-1…H-15)

Implementation notes: the guard package (`config`, `fingerprint`, `affinity`, `metrics`,
`guard`, `integration`) is wired into `agent/chat_completion_helpers.py` and
`agent/turn_usage.py` (fail-open); the status bar now renders `20.5% (cold, Nt) · 97%
session`; `CACHE_BREAK_CAUSES` gained the four new causes; `hermes auth reset` also clears
the separate free-model guard (`agent/free_model_guard.reset_exhaustion`); and a free-tier
429 (`model_entitlement`) now auto-switches to the paid fallback via `_QUOTA_REASONS`.
The new tests are stdlib `unittest` (no pytest needed) and pass `ruff check`:
`bash scripts/test_cache_stability.sh` (or run the three files directly with `python3`).

## 1. Finding: the cache is healthy; the 20.5% is a display artefact

The persisted usage table (`~/.hermes/state.db` → `session_model_usage`) records the
real per-task cache ratio. For the affected model the **main conversation** is caching
at ~97%:

| session | task | calls | input (uncached) | cache_read | hit rate |
|---|---|---:|---:|---:|---:|
| `20261202_182601_c285fc` | `''` (main) | 188 | 954,988 | 35,084,508 | **97.4%** |
| `20261202_074740_6ec734` | `''` (main) | 184 | 703,650 | 26,453,632 | **97.4%** |
| `20261202_042721_ae0f5f` | `''` (main) | 141 | 224,949 | 18,708,864 | **98.8%** |
| `20261202_035559_89e34c` | `''` (main) | 120 | 842,976 | 20,620,460 | **96.1%** |
| `20261202_044541_54d107` | `''` (main) | 32 | 41,050 | 942,592 | **95.8%** |

Auxiliary tasks are small and cold, as expected: `approval` (0–9%), `title_generation`
(33–56%). They do not explain a sustained drop.

So the prompt cache is **not** regressing. The number in the status line is the
**baseline-delta** value, which is reset to zero on every **model switch** and every
**compression** (`hermes_cli/cli_status_bar_mixin.py`, `_get_status_bar_snapshot`
~L398–430; `_cache_hit_rate` prefers `cache_hit_pct` over the lifetime ratio ~L56–68):

```
pct = delta_read / delta_prompt
# _rebase(tokens=True) when model_name != base_model or compressions changed
```

Trying the free model (→ 429) and switching back to `deepseek-v4.1-flash` resets the
baseline. The window then contains only the cold post-switch turns, so it reports
~20% while the session-lifetime cache is ~97%. It climbs back to ~97% as the window
fills. This matches the symptom exactly ("was 95–98%, now 20.5%").

**Conclusion:** no prompt-prefix regression. The defect is that the windowed metric
is shown as if it were a regression, with no indication that it is a fresh cold window.

## 2. Why the metric reads low (mechanism)

1. `_cache_hit_rate` prefers the delta value and only falls back to the lifetime ratio
   when the delta is unavailable. A cold window therefore *hides* the healthy lifetime
   number.
2. The baseline resets on **model switch** (legitimate: a new model has a new cache)
   and on **compression**. Both reset to a cold state; the first turns score near 0%
   because the full prompt is re-prefilled.
3. Auxiliary calls (`approval`, `title_generation`) are folded into the same running
   `session_prompt_tokens` / `session_cache_read_tokens` via `agent/turn_usage.py`
   (`add_session_usage`). They are small but structurally cold and add noise.
4. There is no label distinguishing "cold window after a switch/compression" from
   "the provider stopped caching".
5. Zero-read windows stay `None` (segment hidden), so a genuinely broken cache and a
   no-data window are not distinguishable.

## 3. What is already correct (do not change)

- `agent/usage_pricing.py` `CanonicalUsage` / `normalize_usage`: `prompt_tokens =
  input + cache_read + cache_write`; for OpenAI/DeepSeek chat the cached buckets are
  subtracted out of the reported total, so there is **no double count**. DeepSeek's
  `prompt_cache_hit_tokens` is already read.
- `agent/system_prompt.py::build_system_prompt_parts`: three ordered cache tiers
  (`stable` → `context` → `volatile`), cached, "never re-rendered mid-session".
- `agent/conversation_loop.py::_restore_or_build_system_prompt`: continuing sessions
  replay the stored prompt bytes, pin `tools[]`, and rebuild only on
  compression/toolset/prompt-refresh (each calls `record_cache_break`).
- `agent/opencode_affinity.py`: rotation-stable `x-opencode-session`.
- SSSM is disabled in this home (`~/.hermes/config.yaml` has no `memory.sssm`), so its
  state block is not involved here.

## 4. Proposed mechanism: `agent/cache_stability/` (C3)

A cheap, observe-first package that makes the metric honest and catches real breaks.

```
agent/cache_stability/__init__.py
agent/cache_stability/fingerprint.py
agent/cache_stability/guard.py
agent/cache_stability/affinity.py
agent/cache_stability/metrics.py
agent/cache_stability/config.py
agent/cache_stability/integration.py
```

### metrics.py — fix the display

- Keep `delta_read / delta_prompt` (it is correct), but return a **regime** alongside it:
  `warm | cold_window | cache_off | no_data`.
  - `cold_window`: baseline was reset by a model switch or compression and the window
    has fewer than N turns / too few prompt tokens.
  - `cache_off`: `delta_read == 0` with `delta_prompt > 0` (render "cache off", not blank).
  - `no_data`: no prompt tokens in the window.
- Render **both**: `◎ 20.5% (cold, 2 turns) · 97% session`. The lifetime ratio is
  already computed (`cache_read / prompt_total`); surface it instead of hiding it.
- Exclude `approval` and `title_generation` from the cache denominator (they never
  share the main prefix); keep `background_review` (it does cache at ~98%).

### fingerprint.py — detect a real prefix change

Deterministic `blake2b` over: `stable` + `context` tier bytes, canonical `tools[]`
(order preserved), skills index, affinity key, `model/provider/api_mode`. Store per
session. `diff(prev, cur)` returns `none | system_prompt | tools | skills |
context_files | workspace | affinity | model | compression`.

### guard.py — classify, never guess

- Fingerprint changed → `record_cache_break(agent, cause)` with the exact component
  (extend `CACHE_BREAK_CAUSES` in
  `hermes_cli/observability/shared_metrics_contract.py`).
- Fingerprint unchanged **and** rolling hit rate collapsed → `provider_cache_regression`
  (not a hermes bug; label it, do not rewrite prompts).
- Baseline reset with no fingerprint change → `cold_window` (the current symptom).
- Fail-open: any error returns `none`.

### affinity.py

Persist the affinity key on first use; use `oneshot-<hex>` only for stateless auxiliary
calls; record `affinity_rotation` when the key changes across a restart.

### config.py

```yaml
cache:
  stability:
    enabled: true
    record_breaks: true
    warn_below: 0.5
    guard_mode: observe    # observe | enforce
```

### integration.py

- `agent/chat_completion_helpers.py` → `guard.before_request(agent, request)`.
- `agent/conversation_loop.py` (after usage normalization) →
  `guard.after_response(agent, usage)`.
- `hermes_cli/cli_status_bar_mixin.py` reads `snapshot["cache_stability"]` for the
  `warm | cold | cache-off | provider-miss` label.

## 5. Minimal fix that resolves the reported symptom

Ship only `metrics.py` first: render the **regime label + lifetime ratio** next to the
windowed percentage, and exclude `approval`/`title_generation` from the denominator.
That turns "20.5%" into "20.5% (cold, 2 turns) · 97% session" and removes the false
alarm immediately. The fingerprint/guard phases then catch genuine breaks.

## 6. Tests

- `metrics`: cold-window label after a simulated model switch; `cache_off` on
  `delta_read == 0`; lifetime fallback shown; auxiliary tasks excluded.
- `fingerprint`: identical turns → same hash; reordered `tools[]` → `tools` diff;
  affinity rotation → `affinity` diff.
- `guard`: unchanged fingerprint + `cache_read == 0` → `provider_cache_regression`.
- Integration: two-turn loop across a model switch reports `cold_window`, not a
  regression.

## 7. Mapping to the directive

| Hypothesis | Result |
|---|---|
| H-1…H-4 SSSM block volatility | Inactive here (SSSM disabled); guard covers when enabled |
| H-5…H-8 system-prompt volatility | Stable (tiered + persisted); fingerprint will assert it |
| H-9…H-11 tools/skills drift | Pinned today; fingerprint will assert it |
| H-12…H-15 metric/measurement | **This is the active cause**: baseline-delta window after model switch/compression |
| **C3 Cache Stability Guard** | `agent/cache_stability/*` above |

## 8. Files

- New: `agent/cache_stability/*` (above).
- Extend: `hermes_cli/observability/shared_metrics_contract.py` (`CACHE_BREAK_CAUSES`).
- Hook: `agent/chat_completion_helpers.py`, `agent/conversation_loop.py`,
  `hermes_cli/cli_status_bar_mixin.py`.
- Reuse (no behavior change): `agent/system_prompt.py`, `agent/opencode_affinity.py`,
  `agent/usage_pricing.py`.
