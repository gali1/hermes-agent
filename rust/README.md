# hermes_native — Rust acceleration for Hermes

This directory holds the Windows build/install/verify tooling for the optional
Rust accelerator used by Hermes. The native extension is `hermes_native`
**0.3.0**, a PyO3 module installed in both the bundled Python and the `.venv`.
Where it is wired (`payload_codec`, `fingerprint`, `integrity`, `context_builder`)
the native path is used by default; any import/runtime error or
`HERMES_NATIVE=0` falls back to Python.

## Architecture

```
agent/sssm/payload_codec.py ─┐
agent/cache_stability/       │
  fingerprint.py ────────────┤
agent/sssm/integrity.py ─────┤─ try: import hermes_native  (HERMES_NATIVE != 0)
agent/sssm/context_builder.py┘   except ImportError / any error: Python path
                               │
                               ▼
                    rust\hermes_native (PyO3 0.3.0, abi3-py310)
                    wired:     encode / decode / loads / bytes_saved / blake2b_hex
                               payload_hash / canonical_json
                               estimate_tokens / elision_marker / content_text /
                               estimate_message_tokens
                    not wired: verify_chain
```

- `rust\hermes_native` builds to a single abi3 wheel
  (`hermes_native-<version>-cp310-abi3-win_amd64.whl`).
- The wheel is installed into **both** interpreters:
  - bundled runtime Python `3.14.9`, and
  - the project `.venv` (`<repo>\.venv`, 3.14.7).
- Version **0.3.0**. Symbols exposed: `encode`, `decode`, `loads`,
  `bytes_saved`, `blake2b_hex`, `payload_hash`, `verify_chain`,
  `canonical_json`, `estimate_tokens`, `elision_marker`, `content_text`,
  `estimate_message_tokens`.
- Wiring detail:
  - `payload_codec.py` uses `encode`/`decode`/`bytes_saved`.
  - `fingerprint.py` uses `blake2b_hex`.
  - `integrity.py` `_row_hash` uses native `payload_hash` **only when it matches
    the stored hash**; Python remains authoritative.
  - `context_builder.py` uses `estimate_tokens`, `_content_text`,
    `_elision_marker_text`, `estimate_message_tokens`; the window planner
    remains Python.
  - Native `verify_chain` is **not** wired: its return shape cannot serve
    `_walk`/`_walk_from` (verifying-row list, seeded `prev_hash`, compressed
    payload input).
- `HERMES_NATIVE=0` forces the pure-Python implementations for all wired
  modules; no source edit or wheel removal is required for a rollback.
- The native module never changes the on-disk format: canonical JSON, payload
  magic/compression and blake2b digests stay byte-identical to Python.

Standalone binaries `rust\sssmctl` (0.1.0) and `rust\hermes_tools` (0.1.0)
build to `target\release\*.exe` but are not installed on `PATH` and are not
called by Hermes. They are copy-first, offline tools only.

Workers: `rust\hermes_native\**` (integrity core), `rust\sssmctl\**`,
`rust\hermes_tools\**` are owned by other workers. The files here are only the
build/install/verify scripts and docs.

## Prerequisites

- Windows PowerShell 5.1+ (run scripts in PowerShell, **not** cmd/WSL; the repo
  path contains spaces and WSL/CMD quoting breaks).
- Bundled Python:
  `C:\Users\Gadafi Ali\AppData\Local\hermes\tools\python-3.14.9+20261021-win32-x64\python.exe`
  with `maturin` installed.
- Rust toolchain: `C:\Users\Gadafi Ali\.cargo\bin\cargo.exe`.
- Project venv: `C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent\.venv`.

## Build

```powershell
cd "C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent\rust"
.\build_native.ps1
```

What it does:

1. Sets `PYO3_PYTHON` to the bundled Python 3.14.9.
2. Prepends `C:\Users\Gadafi Ali\.cargo\bin` to `PATH`.
3. Runs `python -m maturin build --release --out dist` inside
   `rust\hermes_native`.
4. Fails with a non-zero exit and a clear message if any prerequisite is
   missing or the build fails, then prints the newest wheel path.

Output wheel: `rust\hermes_native\dist\hermes_native-*.whl`.

## Install

```powershell
cd "C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent\rust"
.\install_native.ps1
```

- Picks the newest wheel in `rust\hermes_native\dist` (override with
  `-Wheel C:\path\to\hermes_native.whl`).
- Bundled Python: `pip install --force-reinstall --no-deps`.
- `.venv`: the venv has no pip, so the bundled pip is used with
  `--target <repo>\.venv\Lib\site-packages --force-reinstall --no-deps --upgrade`.
- Re-running is safe/idempotent; both installs are force-replaced.
- Finishes by importing `hermes_native` in both interpreters, checking the
  required symbols, the module path and that both report the same version.
- Use `-SkipBundled` / `-SkipVenv` only for targeted repair.

## Verify

```powershell
cd "C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent\rust"
.\verify_native.ps1
```

- Runs payload (`rust\parity_payload.py`), integrity
  (`rust\hermes_native\parity_integrity.py`) and context
  (`rust\hermes_native\parity_context.py`) parity with the `.venv` Python under
  `HERMES_NATIVE=1` and `HERMES_NATIVE=0`.
- Each harness prints its own `... PARITY OK (native=on|disabled): N checks`
  line (112 / 26 / 55); `native=disabled` is a valid reference run, while
  `native=on` is required for the `=1` pass.
- Exits `0` only when all six runs succeed; exits non-zero on any failure or
  mismatch. The caller's `HERMES_NATIVE` value is restored afterwards.

Integrity and context parity harnesses (run manually, each under both flags):

```powershell
cd "C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent"
$env:HERMES_NATIVE = "1"; .\.venv\Scripts\python.exe rust\hermes_native\parity_integrity.py
$env:HERMES_NATIVE = "0"; .\.venv\Scripts\python.exe rust\hermes_native\parity_integrity.py
$env:HERMES_NATIVE = "1"; .\.venv\Scripts\python.exe rust\hermes_native\parity_context.py
$env:HERMES_NATIVE = "0"; .\.venv\Scripts\python.exe rust\hermes_native\parity_context.py
Remove-Item Env:HERMES_NATIVE -ErrorAction SilentlyContinue
```

They must print `INTEGRITY PARITY OK: 26 checks` and
`CONTEXT PARITY OK: 55 checks` in both runs. `integrity.py` is now wired on the
fast path: `_row_hash` uses native `payload_hash` only when it matches the
stored hash, and Python remains authoritative.

Quick wired-module subset below (141 passed). The full focused suite used in
final verification is 322 passed across the SSSM/cache/free-guard/routing/native
tests; context suite 116 passed:

```powershell
cd "C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent"
.\.venv\Scripts\python.exe -m pytest -q tests\agent\test_sssm_payload_codec.py tests\agent\test_cache_stability.py tests\agent\test_cache_stability_hooks.py tests\agent\test_sssm_integrity_native.py tests\agent\test_context_native.py
```

## Rollback

Fast (recommended, no files changed):

```powershell
$env:HERMES_NATIVE = "0"   # current shell only
# or, machine/user scope:
[Environment]::SetEnvironmentVariable("HERMES_NATIVE", "0", "User")
```

This makes `payload_codec.py`, `fingerprint.py`, `integrity.py` and
`context_builder.py` use the pure-Python paths at import time; restart
Hermes/gateway for it to take effect.

Full removal (optional):

```powershell
$repo = "C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent"
$py   = "C:\Users\Gadafi Ali\AppData\Local\hermes\tools\python-3.14.9+20261021-win32-x64\python.exe"

& $py -m pip uninstall -y hermes-native
Remove-Item -Recurse -Force "$repo\.venv\Lib\site-packages\hermes_native"
Remove-Item -Recurse -Force "$repo\.venv\Lib\site-packages\hermes_native-*.dist-info"
```

Python continues to work with `HERMES_NATIVE=0` (and even with the flag unset,
because the import is guarded by `try/except ImportError`).

## Safety rules

- **Copy-first DB:** never point a new native/binary tool at the live
  `sssm.db` first. Work on a copy (`VACUUM INTO` or a filesystem copy) and keep
  `sssm.db.pre-rust` + the sidecar until verification passes.
- **No format changes:** canonical JSON, payload magic, hash/chain format,
  sidecar `version`/`hash` and foreign fields must match Python exactly.
- **Fallback always works:** every native call is behind a guarded import; an
  exception must log once and fall back to Python rather than fail a turn.
- **No live-service edits:** do not restart the gateway/service or edit the live
  DB from these scripts. Build/install/verify only.
- **No git writes:** these scripts do not commit, push, reset or stash.
- **Windows paths:** pass `C:\...` paths to Windows executables, never
  `/mnt/c/...`.

## Implementation status

Status values: **shipped** (with rollback), **partial**, **analysis-only**,
**blocked**. Verification is PowerShell from the repo root unless noted.

| Candidate | Status | Rollback | Verification |
|---|---|---|---|
| `agent/sssm/payload_codec.py` (`payload_codec`) | **shipped** | `HERMES_NATIVE=0` | `parity_payload.py` with `HERMES_NATIVE=1` and `0` (112 checks); `tests\agent\test_sssm_payload_codec.py` |
| `agent/cache_stability/fingerprint.py` (`fingerprint`) | **shipped** | `HERMES_NATIVE=0` | `tests\agent\test_cache_stability.py`, `tests\agent\test_cache_stability_hooks.py` |
| `agent/sssm/integrity.py` (integrity core) | **shipped (fast path)** | `HERMES_NATIVE=0` | `parity_integrity.py` (26 checks, both flags); `tests\agent\test_sssm_integrity_native.py`. `_row_hash` uses native `payload_hash` only when it matches the stored hash; Python remains authoritative; native `verify_chain` is not wired. |
| `agent/sssm/context_builder.py` (pure helpers) | **partial** | `HERMES_NATIVE=0` | `parity_context.py` (55 checks, both flags); `tests\agent\test_context_native.py`; context suite 116 passed. `estimate_tokens` / `_content_text` / `_elision_marker_text` / `estimate_message_tokens` shipped; window planner still Python. |
| `sssmctl` | **partial** | Not integrated; remove/do not add `sssmctl.exe` to `PATH` | `& ".\rust\sssmctl\target\release\sssmctl.exe" --help`; copy-first `verify`; `sidecar-refresh`. 24 tests; cross-checked against Python `verify_task`; not called by Hermes. |
| `hermes-state-check` | **partial** | Not integrated; remove/do not add the `.exe` to `PATH` | `& ".\rust\hermes_tools\target\release\hermes-state-check.exe" --help`; copy-first check. 4 tests; not called by Hermes. |
| `agent/error_classifier.py` | **analysis-only** | n/a (still Python) | none (no port; precedence-sensitive per-error classifier) |
| `agent/sssm/compaction.py` | **analysis-only** | n/a (still Python) | none (same coupling as context_builder) |
| `plexaudit` | **analysis-only** | n/a (still Python/PowerShell) | none (no crate; ffmpeg/7z orchestration not started) |
| `agent/sssm/engine.py` + `manager.py` | **analysis-only** | n/a (still Python) | none (store protocol/IPC not started) |
| `agent/subagents/batch.py` + `spawn.py` | **analysis-only** | n/a (still Python) | none (dispatcher refactor not started) |
| `agent/sssm/store.py` (`commit_state`/`read_state`) | **analysis-only** | n/a (still Python) | read-only verifier exists and is cross-checked (`sssmctl verify` / `sidecar-refresh`); no Rust commit path |
| `agent/cache_stability/guard.py` + `integration.py` | **analysis-only** | n/a (still Python) | none (fingerprint dependency shipped, guard not ported) |

`payload_codec`, `fingerprint`, `integrity` (fast path) and the
`context_builder` pure helpers are wired into Hermes today. The
`context_builder` window planner, `verify_chain`, the full store commit path and
everything else remain Python. `sssmctl` (0.1.0) and `hermes-state-check`
(0.1.0) build, pass their tests, and `sssmctl verify`/`sidecar-refresh` are
cross-checked against Python `verify_task`, but neither is deployed or invoked
by Hermes.

### Standalone binary checks (copy-first)

Never point these at the live `sssm.db`. Copy the DB and sidecar first:

```powershell
$src  = "C:\Users\Gadafi Ali\AppData\Local\hermes\sssm"
$copy = Join-Path $env:TEMP "sssm-copy"
New-Item -ItemType Directory -Force $copy | Out-Null
Copy-Item "$src\sssm.db" $copy -Force
Copy-Item "$src\sssm.db.chain.json" $copy -Force
& "C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent\rust\sssmctl\target\release\sssmctl.exe" verify --db "$copy\sssm.db" --sidecar "$copy\sssm.db.chain.json" --json
& "C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent\rust\hermes_tools\target\release\hermes-state-check.exe" --db "$copy\sssm.db" --sidecar "$copy\sssm.db.chain.json" --json

# Refresh a stale sidecar (dry-run by default; --apply writes atomically with backup).
& "C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent\rust\sssmctl\target\release\sssmctl.exe" sidecar-refresh --db "$copy\sssm.db" --sidecar "$copy\sssm.db.chain.json"
& "C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent\rust\sssmctl\target\release\sssmctl.exe" sidecar-refresh --db "$copy\sssm.db" --sidecar "$copy\sssm.db.chain.json" --apply
```

`verify` and `hermes-state-check` treat an older-but-valid sidecar as a
`stale` **warning** (exit 0); `--strict` turns that into a failure. A
same-version mismatch or a broken chain fails either way.

## Files

- `build_native.ps1` — build the release wheel.
- `install_native.ps1` — install into bundled Python and `.venv`, then self-check.
- `verify_native.ps1` — run payload, integrity and context parity under `HERMES_NATIVE=1` and `0`.
- `parity_payload.py` — payload/codec/fingerprint parity harness (run by `verify_native.ps1`).
- `hermes_native\parity_context.py` — context helper parity harness (`estimate_tokens`, `content_text`, `elision_marker`, `estimate_message_tokens`).
- `hermes_native\parity_integrity.py` — integrity primitives parity harness (run manually).
- `hermes_native\` — PyO3 crate 0.3.0 (`encode`, `decode`, `loads`, `bytes_saved`, `blake2b_hex`, `payload_hash`, `verify_chain`, `canonical_json`, `estimate_tokens`, `elision_marker`, `content_text`, `estimate_message_tokens`).
- `sssmctl\` — offline maintenance binary 0.1.0 (`verify`, `recompress`, `prune`, `sidecar-refresh`); build with `cargo build --release` there.
- `hermes_tools\` — `hermes-state-check` binary 0.1.0; build with `cargo build --release` there.
- `tests\agent\test_sssm_integrity_native.py`, `tests\agent\test_context_native.py` — native-wired regression tests.
- `COORDINATION.md` — shared worker status/ownership.
