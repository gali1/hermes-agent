# Rust Migration Coordination

Shared status for parallel workers. Read-only for workers unless your assignment says otherwise.

## Workspace
- Repo: `C:\Users\Gadafi Ali\AppData\Local\hermes\hermes-agent` (WSL: `/mnt/c/Users/Gadafi Ali/AppData/Local/hermes/hermes-agent`).
- App data: `C:\Users\Gadafi Ali\AppData\Local\hermes`.
- Runtime Python: `...\tools\python-3.14.9+20261021-win32-x64\python.exe` (3.14.9).
- Test venv Python: `<repo>\.venv\Scripts\python.exe` (3.14.7, project deps installed).
- Windows Rust: `C:\Users\Gadafi Ali\.cargo\bin\cargo.exe` / `rustc.exe` (1.97.1, MSVC 2019).
- Build with PowerShell, not cmd (WSL/CMD quoting is broken for spaces).

## Current state
- `rust/hermes_native` is **0.3.0** (PyO3 0.30, abi3-py310) and is installed in both the bundled Python 3.14.9 and the project `.venv` 3.14.7.
- Exposes: `encode`, `decode`, `loads`, `bytes_saved`, `blake2b_hex`, `payload_hash`, `verify_chain`, `canonical_json`, `estimate_tokens`, `elision_marker`, `content_text`, `estimate_message_tokens`.
- Python-wired with `HERMES_NATIVE` opt-out and fallback (native on by default when import succeeds):
  - `agent/sssm/payload_codec.py` (encode/decode/bytes_saved).
  - `agent/cache_stability/fingerprint.py` (blake2b).
  - `agent/sssm/integrity.py` (`_row_hash` uses native `payload_hash` only when it matches the stored hash; Python remains authoritative).
  - `agent/sssm/context_builder.py` (`estimate_tokens`, `_content_text`, `_elision_marker_text`, `estimate_message_tokens`; window planner stays Python).
- Native `verify_chain` is **not** wired into Python: its return shape cannot serve `_walk`/`_walk_from` (verifying-row list, seeded `prev_hash`, compressed payload input).
- Standalone crates: `rust/sssmctl` 0.1.0 (`verify`, `recompress`, `prune`, `sidecar-refresh`; 24 tests) and `rust/hermes_tools` 0.1.0 (`hermes-state-check`; 4 tests). Neither is installed on PATH or called by Hermes.
- Verified: 322 passed in the full focused suite (SSSM/cache/free-guard/routing/new native tests); context suite 116 passed; payload parity 112, integrity parity 26, context parity 55 checks — all under both `HERMES_NATIVE=1` and `0`.
- LIVE FIX DONE: stale sidecar refreshed with `sssmctl sidecar-refresh --apply` (v4722 -> v4723); backup `sssm.db.chain.json.bak-1796684732129`; live verify now exits 0.
- RTK 0.49.0 installed at `C:\Users\Gadafi Ali\.cargo\bin\rtk.exe`; `~/.claude/RTK.md` and `~/.claude/CLAUDE.md` (`@RTK.md`) created by `rtk init -g`; the settings hook was **not** installed (manual step documented).
- `.gitignore` files now ignore `/target/` for `rust/sssmctl` and `rust/hermes_tools`.

## File ownership (do not edit outside yours)
1. Rust integrity core -> `rust/hermes_native/**`
2. `sssmctl` binary -> `rust/sssmctl/**`
3. `hermes-state-check` binary -> `rust/hermes_tools/**`
4. Token-reduction setup -> `.claude/**`, `.claudeignore`, `CLAUDE.md`
5. QA audit -> read-only
6. error_classifier analysis -> read-only
7. context/compaction analysis -> read-only
8. Build/install docs -> `rust/*.ps1`, `rust/*.sh`, `rust/README.md`, `rust/parity_*.py`, `E:\Downloads\hermes-rust-candidates.md`

## Rules
- No `git` writes (no commit/push/reset/stash). Read-only `git status/diff` is fine for QA.
- No gateway/service restarts. No edits to live `sssm.db`.
- No pip/cargo installs except where assigned (RTK worker).
- Windows executables need Windows paths (`C:\...`), not `/mnt/c/...`.
- Report: files changed, commands run, results, blockers.
