"""Tests for the bundled preservation plugin at ``plugins/preservation/``.

Covers the store engine (capture of structure + file content versions), the
pre/post tool hooks, the opt-in gate (disabled unless listed in
``plugins.enabled``) and the ``hermes archive`` CLI registration.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

_PLUGIN_DIR = Path(__file__).resolve().parents[2] / "plugins" / "preservation"


@pytest.fixture
def pres_root(tmp_path, monkeypatch):
    root = tmp_path / "pres"
    root.mkdir()
    monkeypatch.setenv("HERMES_PRESERVATION_ROOT", str(root))
    return root


def _load_store():
    spec = importlib.util.spec_from_file_location("preservation_store_ut", _PLUGIN_DIR / "store.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_plugin():
    pkg = types.ModuleType("preservation_ut")
    pkg.__path__ = [str(_PLUGIN_DIR)]
    sys.modules["preservation_ut"] = pkg
    spec = importlib.util.spec_from_file_location(
        "preservation_ut.__init__", _PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(_PLUGIN_DIR)],
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "preservation_ut"
    sys.modules["preservation_ut.__init__"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_cli():
    pkg = types.ModuleType("preservation_cli_pkg")
    pkg.__path__ = [str(_PLUGIN_DIR)]
    sys.modules["preservation_cli_pkg"] = pkg
    spec = importlib.util.spec_from_file_location("preservation_cli_pkg.cli", _PLUGIN_DIR / "cli.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["preservation_cli_pkg.cli"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_capture_records_structure_and_versions(pres_root):
    store_mod = _load_store()
    s = store_mod.Store()
    work = pres_root / "work"
    work.mkdir()
    f = work / "demo.py"
    f.write_text("x = 1\n")

    r = s.capture([str(f)], phase="before", source="test")
    assert r["files"] == 1 and r["entries"] == 1

    f.write_text("x = 2\nprint(x)\n")
    r2 = s.capture([str(f)], phase="after", source="test")
    assert r2["files"] == 1

    with s.adb() as c:
        assert c.execute("SELECT COUNT(*) FROM file_versions").fetchone()[0] == 2
    with s.sdb() as c:
        assert c.execute("SELECT COUNT(*) FROM entries").fetchone()[0] >= 2


def test_restore_preview_never_touches_files(pres_root):
    store_mod = _load_store()
    cli = _load_cli()

    s = store_mod.Store()
    f = pres_root / "gone.txt"
    f.write_text("first")
    s.capture([str(f)], phase="before", source="test")
    f.unlink()

    plan, _report = cli.restore_structure(s, snap_id=1, prefixes=[str(f)], apply=False)
    assert not f.exists()          # preview only
    assert any(kind == "content" for kind, _p, _e in plan)


def test_hooks_capture_before_and_after(pres_root):
    plugin = _load_plugin()
    f = pres_root / "hooked.txt"
    f.write_text("a")
    assert plugin.before(tool_name="write_file", args={"path": str(f)}, tool_call_id="c1") is None
    f.write_text("b")
    assert plugin.after(tool_name="write_file", args={"path": str(f)}, result="{}",
                        tool_call_id="c1", status="ok") is None

    store_mod = _load_store()
    s = store_mod.Store()
    with s.adb() as c:
        assert c.execute("SELECT COUNT(*) FROM file_versions").fetchone()[0] == 2


def test_bundled_plugin_is_disabled_until_enabled_in_config():
    from hermes_cli.plugins_discovery import gate_manifest
    from hermes_cli.plugins_manifest import parse_manifest_file

    manifest = parse_manifest_file(_PLUGIN_DIR / "plugin.yaml", _PLUGIN_DIR, "bundled", "")
    assert manifest is not None and manifest.name == "preservation"
    gate = gate_manifest(manifest, set(), set())
    assert gate.action == "placeholder"
    assert "not enabled in config" in (gate.error or "")


def test_hermes_archive_cli_requires_plugin_enabled(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("plugins:\n  enabled: []\n")
    env = dict(os.environ, HERMES_HOME=str(home), HERMES_PRESERVATION_ROOT=str(tmp_path / "pres"))
    r = subprocess.run([sys.executable, "-m", "hermes_cli.main", "archive", "status"],
                       cwd=str(_PLUGIN_DIR.parents[1]), env=env, capture_output=True, text=True, timeout=180)
    assert r.returncode != 0
    assert "archive" in (r.stdout + r.stderr)


def test_prune_retention_age_rule_and_size_cap(pres_root):
    import time as _time

    store_mod = _load_store()
    s = store_mod.Store()
    work = pres_root / "work"
    work.mkdir()
    old_f = work / "old.py"
    old_f.write_text("print('old')\n" * 500)
    s.capture([str(old_f)], phase="before", source="test")

    old = _time.time() - 30 * 86400
    with s.sdb() as c:
        c.execute("UPDATE snapshots SET ts=?", (old,))
        c.execute("UPDATE changes SET ts=?", (old,))
        c.execute("UPDATE operations SET started=?", (old,))
    with s.adb() as c:
        c.execute("UPDATE file_versions SET ts=?", (old,))
        c.execute("UPDATE file_events SET ts=?", (old,))

    pre = s.prune_retention(apply=False)
    assert pre["structure_old"]["snapshots"] == 1
    assert pre["archive_old"]["versions"] == 1
    assert "applied" not in pre

    res = s.prune_retention(apply=True)
    assert res["applied"] is True
    with s.sdb() as c:
        assert c.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 0
    with s.adb() as c:
        assert c.execute("SELECT COUNT(*) FROM file_versions").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM file_blobs").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 0

    # a fresh row survives the 7-day rule, but an over-tight cap trims it anyway
    new_f = work / "new.py"
    new_f.write_text("print('new')\n")
    s.capture([str(new_f)], phase="before", source="test")
    assert s.prune_retention(days=7, max_mb=1024, apply=False)["archive_old"]["versions"] == 0
    res = s.prune_retention(days=7, max_mb=1024, apply=True)
    with s.adb() as c:
        assert c.execute("SELECT COUNT(*) FROM file_versions").fetchone()[0] == 1
        assert c.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 1
    res = s.prune_retention(days=7, max_mb=0.01, apply=True)
    assert res["applied"] is True
    with s.adb() as c:
        assert c.execute("SELECT COUNT(*) FROM file_versions").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM file_blobs").fetchone()[0] == 0
    with s.sdb() as c:
        assert c.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 0


def test_media_tree_is_excluded_from_archive(pres_root):
    store_mod = _load_store()
    s = store_mod.Store()
    assert s.excluded("/media/ext_prime_1/z_ext_prime_1/Movies/x.mkv")
    r = s.capture(["/media/ext_prime_1"], phase="before", source="test")
    assert r["files"] == 0 and r["entries"] == 0
    with s.sdb() as c:
        assert c.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 0


def test_large_file_is_never_content_archived(pres_root):
    store_mod = _load_store()
    s = store_mod.Store(cfg={"max_file_mb": 1})
    big = pres_root / "big.bin"
    big.write_bytes(b"x" * (2 << 20))
    r = s.capture([str(big)], phase="before", source="test")
    assert r["entries"] == 1
    with s.adb() as c:
        assert c.execute("SELECT COUNT(*) FROM file_versions").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM file_blobs").fetchone()[0] == 0
    with s.sdb() as c:
        note = c.execute("SELECT note FROM entries WHERE path=?", (str(big),)).fetchone()[0]
    assert note and "max_file_mb" in note


def test_pseudo_filesystems_are_excluded(pres_root):
    store_mod = _load_store()
    s = store_mod.Store()
    for p in ("/proc/self/status", "/sys/class/net", "/dev/shm/x", "/run/lock"):
        assert s.excluded(p), p
    r = s.capture(["/proc/self/status"], phase="before", source="test")
    assert r["entries"] == 0 and r["files"] == 0
    with s.sdb() as c:
        assert c.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 0


def test_stable_hash_refuses_file_whose_stat_size_lies(pres_root):
    store_mod = _load_store()
    s = store_mod.Store()
    liar = pres_root / "liar.bin"
    liar.write_bytes(b"x" * (2 << 20))          # 2 MiB, but the reported size is 0 (like /proc/pid/pagemap)
    st = os.stat(liar)
    fake = types.SimpleNamespace(st_size=0, st_mtime_ns=st.st_mtime_ns)
    with pytest.raises(OSError):
        s._stable_hash(str(liar), fake)


def test_catch_up_skips_excluded_pseudo_path(pres_root):
    store_mod = _load_store()
    s = store_mod.Store()
    f = pres_root / "a.txt"
    f.write_text("hi")
    s.capture([str(f)], phase="before", source="test")
    with s.sdb() as c:
        c.execute("UPDATE entries SET path='/proc/self/status', note='deferred: test' WHERE path=?", (str(f),))
    assert s.catch_up() == 0
    with s.sdb() as c:
        note = c.execute("SELECT note FROM entries WHERE path='/proc/self/status'").fetchone()[0]
    assert note == "skipped: excluded path"


def test_vanished_scope_records_deletes_with_indexed_lookup(pres_root):
    """A vanished subtree scope (want[sc] True) must return every former descendant.

    The lookup is the indexed path range (path>=? AND path<?) — the former LIKE-prefix
    query could not use the state PK index and scanned the whole table on every call.
    """
    store_mod = _load_store()
    s = store_mod.Store()
    d = pres_root / "gone_dir"
    (d / "sub").mkdir(parents=True)
    (d / "sub" / "x.txt").write_text("x")
    r = s.capture([str(d)], phase="before", source="test", recursive=True)
    assert r["entries"] >= 3 and r["changes"] >= 3
    import shutil
    shutil.rmtree(d)
    r2 = s.capture([str(d)], phase="after", source="test", recursive=True)
    assert r2["changes"] >= 3
    with s.sdb() as c:
        kinds = [x[0] for x in c.execute("SELECT kind FROM changes WHERE op_id=?", (r2["op"],))]
    assert kinds.count("delete") >= 3
