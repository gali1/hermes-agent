"""Parity tests for the native SSSM integrity acceleration.

``agent/sssm/integrity.py`` may recompute per-row payload hashes through
``hermes_native.payload_hash``.  These tests prove the native path and the
``HERMES_NATIVE=0`` Python path return *identical* results for every chain shape
the verifier cares about.  All stores here are temp DBs; the live ``sssm.db`` is
never touched.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

TASK_ID = "task-native-integrity-0001"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _mod(name: str):
    import importlib

    return importlib.import_module(name)


def _config():
    return _mod("agent.sssm.config").load_config(section={"enabled": True})


def _db_path(tmp_path: Path) -> Path:
    return tmp_path / "sssm" / "sssm.db"


def _open_store(tmp_path: Path):
    store_mod = _mod("agent.sssm.store")
    store = store_mod.SSSMStore(str(_db_path(tmp_path)), config=_config())
    store.open()
    return store


def _seed(store) -> None:
    store.upsert_task(
        {
            "task_id": TASK_ID,
            "project": "hermes-agent",
            "origin_session_id": "s-native",
            "title": "native integrity parity",
            "objective_original": "native and python verification agree",
            "status": "active",
            "mode": "adaptive",
        }
    )
    store.drain()


def _build_chain(store, *, versions: int = 5, with_float: bool = False) -> None:
    _seed(store)
    for i in range(1, versions + 1):
        payload = {
            "progress": f"step-{i}",
            "items": [i, {"i": i, "ok": True}],
            "note": "héllo\r\nwörld",  # CRLF normalisation must line up
        }
        if with_float:
            payload["metric"] = 1e-7  # Python repr is 1e-07; Rust is 1e-7
        result = store.commit(
            task_id=TASK_ID, expected_version=i - 1, payload=payload, kind="progress"
        )
        assert result.committed, result.as_dict()
    store.drain()


def _native_fn():
    """The installed native payload_hash, or None if the accelerator is absent."""
    try:
        import hermes_native

        return getattr(hermes_native, "payload_hash", None)
    except Exception:  # pragma: no cover - accelerator not installed
        return None


def _clear_cache(integrity, store) -> None:
    integrity._CHAIN_CACHE.clear()
    integrity._SIDECAR_LAST.clear()
    sidecar = Path(str(store.db_path) + integrity._SIDECAR_SUFFIX)
    if sidecar.exists():
        sidecar.unlink()


def _verify(monkeypatch, integrity, store, *, native, full=True):
    monkeypatch.setattr(integrity, "_native_payload_hash", native)
    _clear_cache(integrity, store)
    return integrity.verify_chain(store, TASK_ID, full=full)


def _both(monkeypatch, store):
    """Run verify_chain with the Python path then native; require native present."""
    integrity = _mod("agent.sssm.integrity")
    native = _native_fn()
    if native is None:
        pytest.skip("hermes_native.payload_hash is not installed")
    py = _verify(monkeypatch, integrity, store, native=None)
    nat = _verify(monkeypatch, integrity, store, native=native)
    return py, nat


def _sql(tmp_path: Path, statement: str, params=()) -> None:
    conn = sqlite3.connect(str(_db_path(tmp_path)))
    try:
        conn.execute(statement, params)
        conn.commit()
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# import / opt-out
# --------------------------------------------------------------------------- #
def test_hermes_native_zero_forces_python_path():
    """``HERMES_NATIVE=0`` must leave the accelerator unbound at import time."""
    code = (
        "import agent.sssm.integrity as i; "
        "print('NONE' if i._native_payload_hash is None else 'NATIVE')"
    )
    env = dict(os.environ, HERMES_NATIVE="0")
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "NONE"


# --------------------------------------------------------------------------- #
# valid + tampered
# --------------------------------------------------------------------------- #
def test_valid_chain_parity(tmp_path, monkeypatch):
    store = _open_store(tmp_path)
    try:
        _build_chain(store)
        py, nat = _both(monkeypatch, store)
        assert py == (True, None)
        assert nat == py
    finally:
        store.close()


def test_valid_chain_with_float_parity(tmp_path, monkeypatch):
    """A payload containing ``1e-7`` exercises the native/Python float gap."""
    store = _open_store(tmp_path)
    try:
        _build_chain(store, with_float=True)
        py, nat = _both(monkeypatch, store)
        assert py == (True, None)
        assert nat == py
    finally:
        store.close()


def test_tampered_payload_parity(tmp_path, monkeypatch):
    store = _open_store(tmp_path)
    _build_chain(store)
    store.close()
    forged = json.dumps({"progress": "forged", "version": 3}, sort_keys=True)
    _sql(
        tmp_path,
        "UPDATE sssm_versions SET payload = ? WHERE task_id = ? AND version = 3",
        (forged, TASK_ID),
    )
    store = _open_store(tmp_path)
    try:
        py, nat = _both(monkeypatch, store)
        assert py == (False, 3)
        assert nat == py
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# quarantine
# --------------------------------------------------------------------------- #
def test_quarantined_tail_parity(tmp_path, monkeypatch):
    store = _open_store(tmp_path)
    try:
        _build_chain(store)
        assert store.quarantine_versions(TASK_ID, [5]) == 1
        py, nat = _both(monkeypatch, store)
        assert py == (True, None)
        assert nat == py
    finally:
        store.close()


def test_quarantined_middle_parity(tmp_path, monkeypatch):
    store = _open_store(tmp_path)
    try:
        _build_chain(store)
        assert store.quarantine_versions(TASK_ID, [3]) == 1
        py, nat = _both(monkeypatch, store)
        # v4's parent points at the now-skipped v3, so the first break is v4.
        assert py == (False, 4)
        assert nat == py
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# pruned prefix / genesis
# --------------------------------------------------------------------------- #
def test_pruned_prefix_parity(tmp_path, monkeypatch):
    store = _open_store(tmp_path)
    _build_chain(store)
    store.close()
    _sql(tmp_path, "DELETE FROM sssm_versions WHERE task_id = ? AND version <= 2", (TASK_ID,))
    store = _open_store(tmp_path)
    try:
        py, nat = _both(monkeypatch, store)
        assert py == (True, None)
        assert nat == py
    finally:
        store.close()


def test_v1_with_parent_parity(tmp_path, monkeypatch):
    store = _open_store(tmp_path)
    _build_chain(store)
    store.close()
    _sql(
        tmp_path,
        "UPDATE sssm_versions SET parent_hash = 'deadbeef' "
        "WHERE task_id = ? AND version = 1",
        (TASK_ID,),
    )
    store = _open_store(tmp_path)
    try:
        py, nat = _both(monkeypatch, store)
        assert py == (False, 1)
        assert nat == py
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# corrupt / legacy payloads
# --------------------------------------------------------------------------- #
def test_corrupt_compressed_payload_parity(tmp_path, monkeypatch):
    store = _open_store(tmp_path)
    _build_chain(store)
    store.close()
    # A blob with the codec magic but a non-zlib body: decode() raises.
    _sql(
        tmp_path,
        "UPDATE sssm_versions SET payload = ? WHERE task_id = ? AND version = 2",
        (b"\x00sssm-zlib\x00not-a-deflate-stream", TASK_ID),
    )
    store = _open_store(tmp_path)
    try:
        py, nat = _both(monkeypatch, store)
        assert py == (False, 2)
        assert nat == py
    finally:
        store.close()


def test_legacy_plaintext_payload_parity(tmp_path, monkeypatch):
    """A legacy uncompressed ``str`` payload with its true hash still verifies."""
    store = _open_store(tmp_path)
    _build_chain(store, versions=1)
    store.close()

    schema = _mod("agent.sssm.schema")
    document = {"version": 1, "schema_version": 1, "progress": "legacy", "note": "a\nb"}
    text = schema.canonical_json(document)
    digest = schema.payload_hash(json.loads(text))
    _sql(
        tmp_path,
        "UPDATE sssm_versions SET payload = ?, payload_hash = ? "
        "WHERE task_id = ? AND version = 1",
        (text, digest, TASK_ID),
    )
    store = _open_store(tmp_path)
    try:
        py, nat = _both(monkeypatch, store)
        assert py == (True, None)
        assert nat == py
    finally:
        store.close()


def test_corrupt_legacy_plaintext_parity(tmp_path, monkeypatch):
    store = _open_store(tmp_path)
    _build_chain(store, versions=1)
    store.close()
    _sql(
        tmp_path,
        "UPDATE sssm_versions SET payload = ? WHERE task_id = ? AND version = 1",
        ("{not valid json", TASK_ID),
    )
    store = _open_store(tmp_path)
    try:
        py, nat = _both(monkeypatch, store)
        assert py == (False, 1)
        assert nat == py
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# full verify_task surface
# --------------------------------------------------------------------------- #
def test_verify_task_parity(tmp_path, monkeypatch):
    store = _open_store(tmp_path)
    try:
        _build_chain(store)
        integrity = _mod("agent.sssm.integrity")
        native = _native_fn()
        if native is None:
            pytest.skip("hermes_native.payload_hash is not installed")

        monkeypatch.setattr(integrity, "_native_payload_hash", None)
        _clear_cache(integrity, store)
        py = integrity.verify_task(store, TASK_ID)

        monkeypatch.setattr(integrity, "_native_payload_hash", native)
        _clear_cache(integrity, store)
        nat = integrity.verify_task(store, TASK_ID)

        assert py["ok"] is True
        assert nat == py
    finally:
        store.close()
