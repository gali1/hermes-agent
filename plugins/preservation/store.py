"""Shared capture engine: both databases, scanning, diffing, compression, descriptions.

Read-only toward watched files. No LLM, no network. Every connection is closed after use.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat as st_
import sys
import tempfile
import time
import uuid
from pathlib import Path

try:
    from compression import zstd as _zstd  # Python 3.14 stdlib
except ImportError:  # pragma: no cover
    import zstandard as _zstd  # type: ignore

CHUNK = 1 << 20
EXTERNAL_MIN = 1 << 20  # compressed payloads above this live on disk
LEVEL = 3
# Kernel pseudo-filesystems: never captured. Their files report st_size 0 while reading them
# can yield gigabytes (/proc/<pid>/pagemap), so an unbounded read is an OOM waiting to happen.
PSEUDO_ROOTS = ("/proc", "/sys", "/dev", "/run")
STRUCT_DB = "file-folder-structure-backup.db"
ARCHIVE_DB = "script-archive.db"
BLOB_DIR = "archive-blobs"

DEFAULTS = {
    "watch_roots": ["~/.hermes/scripts", "~/.hermes/plugins", "~/.hermes/skills",
                    "~/.hermes/memories", "~/.hermes/cron", "~/.hermes/scratch"],
    "exclude_names": ["node_modules", "__pycache__", ".venv", "venv", ".git"],
    "exclude_paths": ["~/.hermes/installs", "~/.hermes/cache/pruned", "~/.hermes/gc-quarantine",
                      "/media", "/mnt", "/run/media", "/proc", "/sys", "/dev", "/run"],
    # (kernel pseudo-filesystems are also hard-excluded in excluded())
    "hook_max_entries": 3000,
    "hook_busy_ms": 8000,
    "block_on_error": True,
    "min_free_mb": 50,
    "scan_budget_s": 10.0,
    "hook_max_file_mb": 0,  # hooks archive only explicit paths; everything else is deferred to the watcher
    "max_file_mb": 16,      # hard cap: files larger than this are never content-archived (any source)
    "reconcile_interval_s": 1800,
    "debounce_s": 0.5,
    "tools": ["terminal", "write_file", "patch", "execute_code"],
    "retention_days": 7,        # records older than this are deleted from both DBs
    "max_db_mb": 1024,          # size cap per store (structure DB; archive DB + blob dir)
    "prune_interval_s": 3600,   # watcher applies retention on this schedule
}

STRUCT_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS operations(id TEXT PRIMARY KEY, source TEXT, tool TEXT, call_id TEXT,
  command TEXT, profile TEXT, status TEXT, started REAL, ended REAL);
CREATE TABLE IF NOT EXISTS snapshots(id INTEGER PRIMARY KEY AUTOINCREMENT, op_id TEXT REFERENCES operations(id),
  phase TEXT, ts REAL, scope TEXT);
CREATE TABLE IF NOT EXISTS entries(id INTEGER PRIMARY KEY AUTOINCREMENT, snap_id INTEGER NOT NULL REFERENCES snapshots(id),
  path TEXT NOT NULL, name TEXT, parent TEXT, type TEXT, dev INTEGER, ino INTEGER, nlink INTEGER, mode INTEGER,
  uid INTEGER, gid INTEGER, atime_ns INTEGER, mtime_ns INTEGER, ctime_ns INTEGER, size INTEGER, target TEXT,
  xattrs TEXT, version_id TEXT, note TEXT);
CREATE INDEX IF NOT EXISTS entries_path ON entries(path, snap_id);
CREATE INDEX IF NOT EXISTS entries_snap ON entries(snap_id);
CREATE TABLE IF NOT EXISTS symlinks(snap_id INTEGER REFERENCES snapshots(id), path TEXT, target TEXT);
CREATE TABLE IF NOT EXISTS changes(id INTEGER PRIMARY KEY AUTOINCREMENT, op_id TEXT REFERENCES operations(id),
  snap_id INTEGER, kind TEXT, path TEXT, old_path TEXT, ts REAL);
CREATE INDEX IF NOT EXISTS changes_op ON changes(op_id);
CREATE INDEX IF NOT EXISTS changes_path ON changes(path);
CREATE TABLE IF NOT EXISTS state(path TEXT PRIMARY KEY, entry_id INTEGER, parent TEXT, type TEXT, dev INTEGER,
  ino INTEGER, mode INTEGER, uid INTEGER, gid INTEGER, mtime_ns INTEGER, size INTEGER, target TEXT);
CREATE INDEX IF NOT EXISTS state_parent ON state(parent);
CREATE INDEX IF NOT EXISTS state_ino ON state(dev, ino);
CREATE TABLE IF NOT EXISTS errors(ts REAL, msg TEXT);
"""

ARCHIVE_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS file_blobs(sha256 TEXT PRIMARY KEY, codec TEXT NOT NULL, size INTEGER, csize INTEGER,
  data BLOB, ext_path TEXT);
CREATE TABLE IF NOT EXISTS files(id TEXT PRIMARY KEY, orig_path TEXT, cur_path TEXT, filename TEXT, file_type TEXT,
  language TEXT, description TEXT, created REAL, dev INTEGER, ino INTEGER, deleted INTEGER DEFAULT 0, source_file TEXT);
CREATE INDEX IF NOT EXISTS files_cur ON files(cur_path);
CREATE INDEX IF NOT EXISTS files_ino ON files(dev, ino);
CREATE INDEX IF NOT EXISTS files_name ON files(filename);
CREATE TABLE IF NOT EXISTS file_versions(id TEXT PRIMARY KEY, file_id TEXT NOT NULL REFERENCES files(id),
  prev_id TEXT, sha256 TEXT NOT NULL REFERENCES file_blobs(sha256), size INTEGER, description TEXT, symbols TEXT,
  ts REAL, status TEXT DEFAULT 'unknown', op_id TEXT, path TEXT);
CREATE INDEX IF NOT EXISTS fv_file ON file_versions(file_id, ts);
CREATE INDEX IF NOT EXISTS fv_sha ON file_versions(sha256);
CREATE TABLE IF NOT EXISTS file_events(id INTEGER PRIMARY KEY AUTOINCREMENT, file_id TEXT, version_id TEXT,
  kind TEXT, op_id TEXT, task TEXT, details TEXT, ts REAL);
CREATE INDEX IF NOT EXISTS fe_file ON file_events(file_id, ts);
"""


def hermes_root() -> Path:
    """Shared root for every profile (profiles live in ~/.hermes/profiles/<n>).

    Windows Hermes homes live at %LOCALAPPDATA%\\hermes (hermes_constants default), not
    %USERPROFILE%\\.hermes — follow that so the DBs sit beside config.yaml.
    """
    explicit = os.environ.get("HERMES_PRESERVATION_ROOT")
    if explicit:
        return Path(explicit)
    if sys.platform == "win32":
        env_home = os.environ.get("HERMES_HOME", "").strip()
        if env_home:
            return Path(env_home).expanduser()
        base = os.environ.get("LOCALAPPDATA", "").strip()
        if base:
            return Path(base) / "hermes"
    return Path.home() / ".hermes"


def load_config(root: Path | None = None) -> dict:
    cfg = dict(DEFAULTS)
    p = (root or hermes_root()) / "config.yaml"
    with contextlib.suppress(Exception):
        txt = p.read_text()
        # Skip the heavy YAML import unless a top-level preservation block actually exists.
        if any(line.startswith("preservation:") for line in txt.splitlines()):
            import yaml
            data = yaml.safe_load(txt) or {}
            cfg.update(data.get("preservation") or {})
    return cfg


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _i64(v):
    """SQLite INTEGER is signed 64-bit; Windows st_dev / st_ino are unsigned and can exceed it."""
    if v is None:
        return None
    v = int(v) & ((1 << 64) - 1)
    return v - (1 << 64) if v >= (1 << 63) else v


def _nid() -> str:
    return uuid.uuid4().hex[:16]


_LIBC = None


def trim_memory():
    """Hand freed arenas back to the OS (glibc) so scan bursts do not leave RSS high."""
    global _LIBC
    try:
        if _LIBC is None:
            import ctypes
            _LIBC = ctypes.CDLL("libc.so.6")
        _LIBC.malloc_trim(0)
    except Exception:
        pass


class Store:
    def __init__(self, root: Path | None = None, cfg: dict | None = None, busy_ms: int = 30000):
        self.busy_ms = busy_ms
        self.root = Path(root) if root else hermes_root()
        self.cfg = {**DEFAULTS, **(cfg if cfg is not None else load_config(self.root))}
        self.struct_path = self.root / STRUCT_DB
        self.archive_path = self.root / ARCHIVE_DB
        self.blob_dir = self.root / BLOB_DIR
        self._ex_names = set(self.cfg["exclude_names"])
        self._own = {_psep(str(x) + s) for x in (self.struct_path, self.archive_path)
                     for s in ("", "-wal", "-shm", "-journal")}
        self._ex_paths = [_psep(os.path.expanduser(p)).rstrip("/") for p in self.cfg["exclude_paths"]]
        self.init()

    # ---------- databases ----------
    def init(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for path, schema in ((self.struct_path, STRUCT_SCHEMA), (self.archive_path, ARCHIVE_SCHEMA)):
            new = not path.exists()
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            os.close(fd)
            os.chmod(path, 0o600)
            with self.db(path) as c:
                if new:
                    c.execute("PRAGMA page_size=16384")  # before tables / WAL
                    c.execute("PRAGMA journal_mode=WAL")
                c.executescript(schema)
        self.blob_dir.mkdir(mode=0o700, exist_ok=True)
        self._migrate_legacy()

    @contextlib.contextmanager
    def db(self, path):
        c = sqlite3.connect(path, timeout=self.busy_ms / 1000, isolation_level=None)
        c.row_factory = sqlite3.Row
        try:
            c.execute(f"PRAGMA busy_timeout={self.busy_ms}")
            c.execute("PRAGMA cache_size=-512")  # 512 KB page cache per connection (default 2 MB) — the OS page cache does the caching
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA foreign_keys=ON")
            yield c
        finally:
            c.close()

    def sdb(self):
        return self.db(self.struct_path)

    def adb(self):
        return self.db(self.archive_path)

    @contextlib.contextmanager
    def txn(self, c, full_sync=False):
        if full_sync:
            c.execute("PRAGMA synchronous=FULL")
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def log_error(self, msg):
        with contextlib.suppress(Exception), self.sdb() as c:
            c.execute("INSERT INTO errors VALUES(?,?)", (time.time(), str(msg)[:2000]))

    def _migrate_legacy(self):
        """Fold rows of an older script-only archive (tables scripts/versions/...) into files/file_versions."""
        with self.adb() as c:
            if c.execute("SELECT v FROM meta WHERE k='legacy_migrated'").fetchone():
                return
            have = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"scripts", "versions"} <= have:
                return
            self.log_error("legacy tables found (scripts/versions): not auto-migrated; schema unknown")
            c.execute("INSERT OR REPLACE INTO meta VALUES('legacy_migrated','skipped')")

    # ---------- filters ----------
    def excluded(self, path: str) -> bool:
        n = _psep(path)
        if n in self._own or n == _psep(str(self.blob_dir)) or n.startswith(_psep(str(self.blob_dir)) + "/"):
            return True
        if any(n == p or n.startswith(p + "/") for p in PSEUDO_ROOTS):
            return True
        if self._ex_names and any(p in self._ex_names for p in n.split("/")):
            return True
        return any(n == e or n.startswith(e + "/") for e in self._ex_paths)

    # ---------- compression / blobs ----------
    def _free_ok(self, size):
        free = shutil.disk_usage(self.root).free
        if free < max(size * 2, int(self.cfg["min_free_mb"]) << 20):
            raise OSError(f"low disk space: {free >> 20} MB free, cannot save pre-change copy of {size} bytes")

    def _put_blob(self, ac, sha, src_path, size, raw: bytes | None):
        if ac.execute("SELECT 1 FROM file_blobs WHERE sha256=?", (sha,)).fetchone():
            return
        self._free_ok(size)
        if raw is not None:
            comp = _zstd.compress(raw, level=LEVEL)
            codec, payload = ("zstd", comp) if len(comp) < len(raw) else ("raw", raw)
            if len(payload) <= EXTERNAL_MIN:
                ac.execute("INSERT INTO file_blobs VALUES(?,?,?,?,?,NULL)", (sha, codec, size, len(payload), payload))
                return
        # large: stream into an external file, atomically
        ext = self.blob_dir / sha[:2] / sha
        ext.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=ext.parent)
        try:
            with os.fdopen(fd, "wb") as out, open(src_path, "rb") as f:
                comp = _zstd.ZstdCompressor(level=LEVEL)
                n = 0
                while chunk := f.read(CHUNK):
                    n += len(chunk)
                    out.write(comp.compress(chunk))
                out.write(comp.flush(_zstd.ZstdCompressor.FLUSH_FRAME))
                out.flush()
                os.fsync(out.fileno())
            codec = "zstd"
            if os.path.getsize(tmp) >= size:  # incompressible: store raw
                shutil.copyfile(src_path, tmp)
                codec = "raw"
            os.chmod(tmp, 0o600)
            os.replace(tmp, ext)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        ac.execute("INSERT INTO file_blobs VALUES(?,?,?,?,NULL,?)", (sha, codec, size, ext.stat().st_size, str(ext)))

    def read_blob(self, sha) -> bytes:
        with self.adb() as c:
            r = c.execute("SELECT codec,data,ext_path,size FROM file_blobs WHERE sha256=?", (sha,)).fetchone()
        if not r:
            raise KeyError(f"blob {sha} not found")
        data = r["data"] if r["data"] is not None else Path(r["ext_path"]).read_bytes()
        out = _zstd.decompress(data) if r["codec"] == "zstd" else bytes(data)
        if _sha_bytes(out) != sha:
            raise ValueError(f"hash mismatch for blob {sha}")
        return out

    # ---------- reading a consistent copy ----------
    def _stable_hash(self, path, st):
        """Return (sha, size, raw_or_None, src_path, cleanup, flagged). Re-reads if the file changes."""
        flagged = False
        src, cleanup = path, None
        with open(path, "rb") as f:
            head = f.read(16)
        if head.startswith(b"SQLite format 3\x00"):
            fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".snap-")
            os.close(fd)
            try:
                s = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
                d = sqlite3.connect(tmp)
                with d:
                    s.backup(d)
                s.close()
                d.close()
                src, cleanup = tmp, tmp
                st = os.stat(tmp)
            except Exception:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                src = path
                flagged = True
        for _ in range(3):
            h = hashlib.sha256()
            small = st.st_size <= EXTERNAL_MIN
            raw = bytearray() if small else None
            cap = st.st_size + CHUNK if small else None
            total = 0
            with open(src, "rb") as f:
                while chunk := f.read(CHUNK):
                    total += len(chunk)
                    if cap is not None and total > cap:
                        # st_size is a lie (sparse/pseudo file): never keep reading it into memory
                        raise OSError(f"{path}: stat says {st.st_size} B but more than {total} B read — refusing")
                    h.update(chunk)
                    if raw is not None:
                        raw += chunk
            st2 = os.stat(src)
            if (st2.st_size, st2.st_mtime_ns) == (st.st_size, st.st_mtime_ns):
                return h.hexdigest(), st2.st_size, (bytes(raw) if raw is not None else None), src, cleanup, flagged
            st = st2
        return h.hexdigest(), st2.st_size, (bytes(raw) if raw is not None else None), src, cleanup, True

    # ---------- descriptions ----------
    def describe(self, path, size, raw: bytes | None, task=None):
        ext = Path(path).suffix.lower()
        lang = {".py": "python", ".sh": "shell", ".bash": "shell", ".js": "javascript", ".ts": "typescript",
                ".rb": "ruby", ".go": "go", ".rs": "rust", ".c": "c", ".cpp": "cpp", ".java": "java",
                ".md": "markdown", ".yaml": "yaml", ".yml": "yaml", ".json": "json", ".toml": "toml",
                ".csv": "csv", ".sql": "sql", ".html": "html"}.get(ext, "")
        parts, symbols = [], []
        try:
            text = raw.decode("utf-8") if raw is not None and raw[:2048].count(b"\0") == 0 else None
            if text is not None and not lang and text.startswith("#!"):
                lang = "shell" if "sh" in text.split("\n", 1)[0] else ("python" if "python" in text.split("\n", 1)[0] else "")
            if text is None:
                parts.append(f"{Path(path).name} ({ext or 'no ext'}, {size} bytes)")
            elif lang == "python":
                try:
                    import ast
                    tree = ast.parse(text)
                    doc = ast.get_docstring(tree)
                    if doc:
                        parts.append(doc.strip().splitlines()[0][:200])
                    symbols = [n.name for n in ast.walk(tree)
                               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))][:60]
                    imps = sorted({(n.module or "").split(".")[0] if isinstance(n, ast.ImportFrom)
                                   else a.name.split(".")[0] for n in ast.walk(tree)
                                   if isinstance(n, (ast.Import, ast.ImportFrom)) for a in (getattr(n, "names", None) or [None])
                                   if (a or isinstance(n, ast.ImportFrom))})
                    if imps:
                        parts.append("imports: " + ", ".join(i for i in imps if i)[:200])
                    if any(isinstance(n, ast.If) and "__name__" in ast.dump(n.test) for n in tree.body):
                        parts.append("entry point: __main__")
                except SyntaxError:
                    pass
            elif lang in ("shell", "javascript", "typescript", "ruby", "go", "rust", "c", "cpp", "java", "sql"):
                cm = [ln.lstrip("#/ *-").strip() for ln in text.splitlines()[:12]
                      if ln.strip().startswith(("#", "//", "/*", "--", "*")) and not ln.startswith("#!")]
                if cm:
                    parts.append(" ".join(cm)[:200])
                symbols = re.findall(r"(?m)^\s*(?:function\s+(\w+)|(?:def|fn|func|class)\s+(\w+)|(\w+)\s*\(\)\s*\{)", text)
                symbols = [next(g for g in t if g) for t in symbols][:60]
                imps = re.findall(r"(?m)^\s*(?:import|require|source|use|#include)\s+[\"'<]?([\w./-]+)", text)[:15]
                if imps:
                    parts.append("imports: " + ", ".join(imps))
            elif lang == "markdown":
                heads = re.findall(r"(?m)^#{1,3}\s+(.+)$", text)[:6]
                parts.append("headings: " + "; ".join(heads) if heads else "")
            elif lang == "csv":
                parts.append("columns: " + text.splitlines()[0][:200] if text else "")
            elif lang == "json":
                with contextlib.suppress(Exception):
                    j = json.loads(text)
                    parts.append("json keys: " + ", ".join(list(j)[:15]) if isinstance(j, dict) else "json list")
        except Exception as e:  # description must never block archiving
            parts.append(f"(description parse failed: {type(e).__name__})")
        parts = [p for p in parts if p]
        if not parts:
            parts.append(f"{Path(path).name} ({ext or 'no ext'}, {size} bytes)")
        if task:
            parts.append(f"task: {str(task)[:200]}")
        return lang, " | ".join(parts), " ".join(symbols)

    # ---------- File Archive ----------
    def archive_file(self, path, st, op_id=None, task=None, force=False, durable=False):
        """Archive current contents of one regular file. Returns version id (existing or new)."""
        sha, size, raw, src, cleanup, flagged = self._stable_hash(path, st)
        dev, ino = _i64(st.st_dev), _i64(st.st_ino)
        try:
            with self.adb() as ac:
                with self.txn(ac, full_sync=durable):
                    self._put_blob(ac, sha, src, size, raw)
                    row = ac.execute("SELECT * FROM files WHERE cur_path=? AND deleted=0 ORDER BY created DESC LIMIT 1",
                                     (path,)).fetchone()
                    source_file = None
                    if row is None:  # rename / move / copy detection
                        cand = ac.execute("SELECT * FROM files WHERE dev=? AND ino=? AND cur_path!=? AND deleted=0",
                                          (dev, ino, path)).fetchall()
                        if not cand:
                            cand = ac.execute(
                                "SELECT f.* FROM files f JOIN file_versions v ON v.file_id=f.id WHERE v.sha256=? AND f.cur_path!=? "
                                "AND f.deleted=0 GROUP BY f.id", (sha, path)).fetchall()
                        moved = [c for c in cand if not os.path.lexists(c["cur_path"])]
                        if moved:
                            row = moved[0]
                            ac.execute("UPDATE files SET cur_path=?, filename=?, dev=?, ino=? WHERE id=?",
                                       (path, Path(path).name, dev, ino, row["id"]))
                            ac.execute("INSERT INTO file_events(file_id,kind,op_id,details,ts) VALUES(?,?,?,?,?)",
                                       (row["id"], "rename", op_id, json.dumps({"from": row["cur_path"], "to": path}), time.time()))
                        elif cand:
                            source_file = cand[0]["id"]
                    elif row["ino"] != ino or row["dev"] != dev:
                        ac.execute("UPDATE files SET dev=?, ino=? WHERE id=?", (dev, ino, row["id"]))
                    last = None
                    if row is not None:
                        last = ac.execute("SELECT id, sha256 FROM file_versions WHERE file_id=? ORDER BY ts DESC, rowid DESC LIMIT 1",
                                          (row["id"],)).fetchone()
                        if last and last["sha256"] == sha and not force:
                            ac.execute("UPDATE files SET deleted=0 WHERE id=?", (row["id"],))
                            return last["id"]
                    lang, desc, symbols = self.describe(path, size, raw if raw is not None else self._head(src), task)
                    now = time.time()
                    if row is None:
                        fid = _nid()
                        ac.execute("INSERT INTO files VALUES(?,?,?,?,?,?,?,?,?,?,0,?)",
                                   (fid, path, path, Path(path).name, Path(path).suffix.lower() or "", lang, desc, now,
                                    dev, ino, source_file))
                        ac.execute("INSERT INTO file_events(file_id,kind,op_id,details,ts) VALUES(?,?,?,?,?)",
                                   (fid, "archive", op_id, json.dumps({"copy_of": source_file} if source_file else {}), now))
                    else:
                        fid = row["id"]
                        ac.execute("UPDATE files SET description=?, language=?, deleted=0 WHERE id=?", (desc, lang, fid))
                    vid = _nid()
                    ac.execute("INSERT INTO file_versions VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                               (vid, fid, last["id"] if last else None, sha, size, desc, symbols, now, "unknown", op_id, path))
                    ac.execute("INSERT INTO file_events(file_id,version_id,kind,op_id,task,details,ts) VALUES(?,?,?,?,?,?,?)",
                               (fid, vid, "archive", op_id, task, json.dumps({"unsettled": True}) if flagged else None, now))
                    return vid
        finally:
            if cleanup:
                with contextlib.suppress(OSError):
                    os.unlink(cleanup)

    @staticmethod
    def _head(path, n=EXTERNAL_MIN):
        with open(path, "rb") as f:
            return f.read(n)

    def mark_deleted(self, path, op_id=None):
        with self.adb() as ac, self.txn(ac):
            for r in ac.execute("SELECT id FROM files WHERE cur_path=? AND deleted=0", (path,)).fetchall():
                ac.execute("UPDATE files SET deleted=1 WHERE id=?", (r["id"],))
                ac.execute("INSERT INTO file_events(file_id,kind,op_id,ts) VALUES(?,?,?,?)", (r["id"], "delete", op_id, time.time()))

    def record_result(self, path, status, details, op_id=None):
        """status: passed|failed|unknown, from a real execution/test outcome."""
        with self.adb() as ac, self.txn(ac):
            r = ac.execute("SELECT f.id fid, v.id vid FROM files f JOIN file_versions v ON v.file_id=f.id "
                           "WHERE f.cur_path=? ORDER BY v.ts DESC, v.rowid DESC LIMIT 1", (path,)).fetchone()
            if not r:
                return
            if status in ("passed", "failed"):
                ac.execute("UPDATE file_versions SET status=? WHERE id=?", (status, r["vid"]))
            ac.execute("INSERT INTO file_events(file_id,version_id,kind,op_id,details,ts) VALUES(?,?,?,?,?,?)",
                       (r["fid"], r["vid"], "test" if "test" in str(details) else "run", op_id,
                        json.dumps({"status": status, "details": str(details)[:500]}), time.time()))

    # ---------- Structure Backup ----------
    @staticmethod
    def _xattrs(path):
        try:
            return json.dumps({k: os.getxattr(path, k, follow_symlinks=False).hex()
                               for k in os.listxattr(path, follow_symlinks=False)}) or None
        except (OSError, AttributeError):  # Windows has no os.listxattr/os.getxattr
            return None

    def _entry(self, path, st, op_id):
        m = st.st_mode
        typ = ("symlink" if st_.S_ISLNK(m) else "dir" if st_.S_ISDIR(m) else "file" if st_.S_ISREG(m) else "special")
        target = os.readlink(path) if typ == "symlink" else None
        x = self._xattrs(path)
        return dict(path=path, name=os.path.basename(path), parent=os.path.dirname(path), type=typ, dev=_i64(st.st_dev),
                    ino=_i64(st.st_ino), nlink=st.st_nlink, mode=st_.S_IMODE(m), uid=st.st_uid, gid=st.st_gid,
                    atime_ns=st.st_atime_ns, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns,
                    size=st.st_size, target=target, xattrs=x, version_id=None, note=None)

    def _walk(self, path, recursive, deadline, cap=None):
        """Yield (path, lstat|None). Never follows symlinks; unreadable paths yield an 'unreadable' marker."""
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return
        except OSError:
            yield path, "unreadable"
            return
        yield path, st
        if not st_.S_ISDIR(st.st_mode):
            return
        stack = [path]
        while stack:
            d = stack.pop()
            if deadline and time.monotonic() > deadline:
                raise TimeoutError("scan budget exhausted")
            try:
                it = list(os.scandir(d))
            except OSError:
                yield d, "unreadable"
                continue
            for e in it:
                p = e.path
                if self.excluded(p):
                    continue
                try:
                    s = e.stat(follow_symlinks=False)
                except OSError:
                    yield p, "unreadable"
                    continue
                yield p, s
                if cap is not None:
                    cap -= 1
                    if cap < 0:
                        raise TimeoutError("entry cap exhausted")
                if recursive and st_.S_ISDIR(s.st_mode):
                    stack.append(p)
            if not recursive:
                break

    def capture(self, scopes, op_id=None, phase="before", recursive=True, deadline=None, task=None,
                source="hook", essential=None, hook_limit=None, max_entries=None):
        """Record state of scopes (paths) into both DBs. essential: paths whose failure raises.

        Returns dict(files=n, entries=n, changes=n, uncaptured=[paths]).
        """
        essential = set(essential or ())
        t0 = deadline
        want = {}
        for sc in scopes:  # a scope is a path, or (path, recursive)
            p, rec = (sc, recursive) if isinstance(sc, str) else sc
            p = os.path.abspath(p)
            if not self.excluded(p):
                # a vanished path must clear its whole subtree
                want[p] = want.get(p, False) or rec or not os.path.lexists(p)
        scopes = list(want)
        if not scopes:
            return dict(files=0, entries=0, changes=0, uncaptured=[])
        seen, uncaptured = {}, []
        timed_out = False
        for sc in scopes:
            try:
                for p, s in self._walk(sc, want[sc], t0, max_entries):
                    seen[p] = s
            except TimeoutError:
                timed_out = True
                self.log_error(f"scan budget exhausted under {sc}")
        with self.sdb() as c:
            known = {}
            for sc in scopes:
                q = ("SELECT * FROM state WHERE path=? OR (path>=? AND path<?)" if want[sc] else
                     "SELECT * FROM state WHERE path=? OR parent=?")
                arg = (sc, _lo(sc), _hi(sc)) if want[sc] else (sc, sc)
                for r in c.execute(q, arg):
                    known[r["path"]] = r
        new_entries = []
        for p, s in seen.items():
            k = known.get(p)
            if s == "unreadable":
                if k is None or k["type"] != "unreadable":
                    new_entries.append(dict(path=p, name=os.path.basename(p), parent=os.path.dirname(p), type="unreadable",
                                            dev=None, ino=None, nlink=None, mode=None, uid=None, gid=None, atime_ns=None,
                                            mtime_ns=None, ctime_ns=None, size=None, target=None, xattrs=None,
                                            version_id=None, note="unreadable"))
                continue
            e = None
            if k is not None and _same(k, s, p):
                continue
            try:
                e = self._entry(p, s, op_id)
            except OSError:
                new_entries.append(dict(path=p, name=os.path.basename(p), parent=os.path.dirname(p), type="unreadable",
                                        dev=None, ino=None, nlink=None, mode=None, uid=None, gid=None, atime_ns=None,
                                        mtime_ns=None, ctime_ns=None, size=None, target=None, xattrs=None,
                                        version_id=None, note="unreadable"))
                continue
            if e["type"] == "file":
                hard = int(self.cfg.get("max_file_mb") or 0) << 20
                if hard and s.st_size > hard:
                    e["note"] = f"contents not archived (size above max_file_mb={self.cfg['max_file_mb']})"
                elif p not in essential and hook_limit is not None and (
                        s.st_size > hook_limit or (t0 and time.monotonic() > t0)):
                    e["note"] = "deferred: contents archived later by the watcher"  # keep hooks fast (30 s bound)
                    new_entries.append(e)
                    continue
                else:
                    try:
                        e["version_id"] = self.archive_file(p, s, op_id, task, durable=(p in essential))
                    except FileNotFoundError:
                        continue  # vanished between scan and read; the next scan records the delete
                    except Exception as ex:
                        if p in essential:
                            raise
                        e["note"] = f"contents not captured: {type(ex).__name__}: {ex}"
                        uncaptured.append(p)
                        self.log_error(f"{p}: {e['note']}")
            elif e["type"] == "special":
                e["note"] = "metadata only (never read)"
            new_entries.append(e)
        gone = [p for p, k in known.items() if p not in seen and k["type"] not in ("deleted",) and not (timed_out)]
        # a path under a scope that vanished entirely, or a missing explicit path
        deleted = [(p, known[p]) for p in gone]
        if not new_entries and not deleted:
            return dict(files=0, entries=0, changes=0, uncaptured=uncaptured)
        # rename detection by (dev, ino) within the batch
        by_ino = {(k["dev"], k["ino"]): p for p, k in deleted if k["ino"] is not None}
        changes = []
        renamed_old = set()
        for e in new_entries:
            k = known.get(e["path"])
            old = by_ino.get((e["dev"], e["ino"])) if e["ino"] is not None and k is None else None
            if old and old not in renamed_old:
                renamed_old.add(old)
                changes.append(("rename", e["path"], old))
            else:
                changes.append(("create" if k is None else "modify", e["path"], None))
        for p, k in deleted:
            if p not in renamed_old:
                changes.append(("delete", p, None))
        now = time.time()
        with self.sdb() as c:
            with self.txn(c, full_sync=(phase == "before" and bool(essential))):
                if op_id and not c.execute("SELECT 1 FROM operations WHERE id=?", (op_id,)).fetchone():
                    c.execute("INSERT INTO operations(id,source,status,started) VALUES(?,?,?,?)",
                              (op_id, source, "open", now))
                if not op_id:
                    op_id = _nid()
                    c.execute("INSERT INTO operations(id,source,status,started) VALUES(?,?,?,?)", (op_id, source, "closed", now))
                sid = c.execute("INSERT INTO snapshots(op_id,phase,ts,scope) VALUES(?,?,?,?)",
                                (op_id, phase, now, json.dumps(scopes))).lastrowid
        cols = ("snap_id,path,name,parent,type,dev,ino,nlink,mode,uid,gid,atime_ns,mtime_ns,ctime_ns,size,"
                "target,xattrs,version_id,note")
        ins = f"INSERT INTO entries({cols}) VALUES({','.join('?' * 19)})"
        rows = [("e", e) for e in new_entries] + [("d", d) for d in deleted] + [("c", ch) for ch in changes]
        for i in range(0, len(rows), 500):  # short transactions: hooks must never wait long on the write lock
            with self.sdb() as c, self.txn(c):
                for kind, x in rows[i:i + 500]:
                    if kind == "e":
                        eid = c.execute(ins, [sid] + [x[k] for k in cols.split(",")[1:]]).lastrowid
                        c.execute("INSERT OR REPLACE INTO state VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                                  (x["path"], eid, x["parent"], x["type"], x["dev"], x["ino"], x["mode"], x["uid"],
                                   x["gid"], x["mtime_ns"], x["size"], x["target"]))
                        if x["type"] == "symlink":
                            c.execute("INSERT INTO symlinks VALUES(?,?,?)", (sid, x["path"], x["target"]))
                    elif kind == "d":
                        p, k = x
                        c.execute(ins, [sid, p, os.path.basename(p), os.path.dirname(p), "deleted", k["dev"], k["ino"], None,
                                        None, None, None, None, None, None, None, None, None, None, "deleted"])
                        c.execute("DELETE FROM state WHERE path=?", (p,))
                    else:
                        c.execute("INSERT INTO changes(op_id,snap_id,kind,path,old_path,ts) VALUES(?,?,?,?,?,?)",
                                  (op_id, sid, x[0], x[1], x[2], now))
        for p, k in deleted:
            if k["type"] == "file":
                self.mark_deleted(p, op_id)
        res = dict(files=sum(1 for e in new_entries if e["type"] == "file"), entries=len(new_entries),
                   changes=len(changes), uncaptured=uncaptured, snapshot=sid, op=op_id)
        trim_memory()
        return res

    def catch_up(self, max_files=200):
        """Archive contents of entries a hook deferred (size / time budget); returns files done."""
        with self.sdb() as c:
            rows = c.execute("SELECT e.id, e.path, e.snap_id FROM entries e JOIN state s ON s.entry_id=e.id "
                             "WHERE e.note LIKE 'deferred:%' LIMIT ?", (max_files,)).fetchall()
        hard = int(self.cfg.get("max_file_mb") or 0) << 20
        n = 0
        for r in rows:
            vid, note, st = None, None, None
            try:
                st = os.lstat(r["path"])
            except OSError:
                note = "skipped: excluded path" if self.excluded(r["path"]) else "deleted before catch-up"
            if st is not None:
                if not st_.S_ISREG(st.st_mode):
                    note = "skipped: not a regular file"
                elif self.excluded(r["path"]):
                    note = "skipped: excluded path"
                elif hard and st.st_size > hard:
                    note = f"contents not archived (size above max_file_mb={self.cfg['max_file_mb']})"
                else:
                    try:
                        vid = self.archive_file(r["path"], st)
                    except OSError as ex:
                        note = f"skipped: {type(ex).__name__}: {ex}"[:300]
                        self.log_error(f"catch_up {r['path']}: {ex}")
                    except Exception as ex:
                        self.log_error(f"catch_up {r['path']}: {ex}")
                        continue
            with self.sdb() as c:
                c.execute("UPDATE entries SET version_id=?, note=? WHERE id=?", (vid, note, r["id"]))
            n += vid is not None
        return n

    def baseline(self, roots=None, progress=None, batch_budget_s=60.0):
        """Resumable baseline: one root-child directory per batch; committed batches are not repeated."""
        done = 0
        for root in (roots or [os.path.expanduser(r) for r in self.cfg["watch_roots"]]):
            root = os.path.abspath(root)
            if not os.path.isdir(root):
                continue
            with self.sdb() as c:
                if c.execute("SELECT 1 FROM meta WHERE k=?", ("baseline:" + root,)).fetchone():
                    continue
            op = _nid()
            res = self.capture([root], op_id=op, phase="baseline", recursive=True,
                               deadline=time.monotonic() + 3600, source="baseline")
            with self.sdb() as c:
                c.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", ("baseline:" + root, str(time.time())))
                c.execute("UPDATE operations SET status='closed', ended=? WHERE id=?", (time.time(), op))
            done += 1
            if progress:
                progress(root, res)
        return done

    def close_op(self, op_id, status="closed"):
        with self.sdb() as c:
            c.execute("UPDATE operations SET status=?, ended=? WHERE id=?", (status, time.time(), op_id))

    def recover(self):
        """Close operations left open by a crash; re-capture their scopes so reality matches the journal."""
        with self.sdb() as c:
            ops = [r["id"] for r in c.execute("SELECT id FROM operations WHERE status='open' AND started<?", (time.time() - 600,))]
            scopes = set()
            marks = ",".join("?" * len(ops))
            for r in c.execute(f"SELECT scope FROM snapshots WHERE op_id IN ({marks})", ops) if ops else []:
                scopes.update(json.loads(r["scope"]))
        if scopes:
            self.capture(sorted(scopes), phase="recovery", source="recover", recursive=False)
        for o in ops:
            self.close_op(o, "recovered")
        return len(ops)

    # ---------- retention: age prune + size cap for both databases ----------
    def _db_bytes(self, path) -> int:
        with self.db(path) as c:
            return int(c.execute("PRAGMA page_count").fetchone()[0]) * int(c.execute("PRAGMA page_size").fetchone()[0])

    def _db_used_bytes(self, path) -> int:
        """Size the DB will have after VACUUM: allocated pages minus free pages."""
        with self.db(path) as c:
            pc = int(c.execute("PRAGMA page_count").fetchone()[0])
            fl = int(c.execute("PRAGMA freelist_count").fetchone()[0])
            ps = int(c.execute("PRAGMA page_size").fetchone()[0])
        return max(0, pc - fl) * ps

    def _blob_bytes(self) -> int:
        total = 0
        for dp, _, fns in os.walk(self.blob_dir):
            for f in fns:
                with contextlib.suppress(OSError):
                    total += os.path.getsize(os.path.join(dp, f))
        return total

    def _archive_bytes(self) -> int:
        return self._db_used_bytes(self.archive_path) + self._blob_bytes()

    def _drop_snapshots(self, c, ids):
        q = ",".join("?" * len(ids))
        c.execute(f"DELETE FROM entries WHERE snap_id IN ({q})", ids)
        c.execute(f"DELETE FROM symlinks WHERE snap_id IN ({q})", ids)
        c.execute(f"DELETE FROM snapshots WHERE id IN ({q})", ids)

    def _drop_orphan_blobs(self, c):
        rows = c.execute("SELECT sha256, ext_path FROM file_blobs b WHERE NOT EXISTS "
                         "(SELECT 1 FROM file_versions v WHERE v.sha256=b.sha256)").fetchall()
        for r in rows:
            if r["ext_path"]:
                with contextlib.suppress(OSError):
                    os.unlink(r["ext_path"])
        if rows:
            c.executemany("DELETE FROM file_blobs WHERE sha256=?", [(r["sha256"],) for r in rows])
        return len(rows)

    def prune_retention(self, days=None, max_mb=None, apply=True):
        """Enforce retention on BOTH databases.

        Age rule: every record older than ``days`` (default cfg retention_days=7) is
        deleted. Size rule: a store that is still larger than ``max_mb`` (default cfg
        max_db_mb=1024) is trimmed oldest-first until it fits; the archive budget
        counts script-archive.db plus archive-blobs/, the structure budget counts the
        structure DB alone. Orphan blobs are removed; both DBs are VACUUMed after a
        destructive pass. ``apply=False`` only reports what would be deleted.
        """
        days = self.cfg.get("retention_days", 7) if days is None else days
        max_mb = self.cfg.get("max_db_mb", 1024) if max_mb is None else max_mb
        cap = int(float(max_mb) * (1 << 20))
        cutoff = time.time() - float(days) * 86400
        res = {"days": days, "cap_mb": max_mb, "apply": bool(apply)}
        with self.sdb() as c:
            res["structure_old"] = {
                "snapshots": c.execute("SELECT COUNT(*) FROM snapshots WHERE ts<?", (cutoff,)).fetchone()[0],
                "changes": c.execute("SELECT COUNT(*) FROM changes WHERE ts<?", (cutoff,)).fetchone()[0],
            }
        with self.adb() as c:
            res["archive_old"] = {
                "versions": c.execute("SELECT COUNT(*) FROM file_versions WHERE ts<?", (cutoff,)).fetchone()[0],
                "events": c.execute("SELECT COUNT(*) FROM file_events WHERE ts<?", (cutoff,)).fetchone()[0],
            }
        res["size_before"] = {"structure_mb": round(self._db_bytes(self.struct_path) / (1 << 20), 1),
                              "archive_mb": round(self._archive_bytes() / (1 << 20), 1)}
        if not apply:
            return res

        # --- structure DB: age, then cap ------------------------------------
        with self.sdb() as c:
            n0 = c.total_changes
            while True:
                ids = [r[0] for r in c.execute("SELECT id FROM snapshots WHERE ts<? ORDER BY id LIMIT 500", (cutoff,))]
                if not ids:
                    break
                with self.txn(c):
                    self._drop_snapshots(c, ids)
            with self.txn(c):
                c.execute("DELETE FROM changes WHERE ts<?", (cutoff,))
                c.execute("DELETE FROM operations WHERE started<? AND id NOT IN (SELECT op_id FROM snapshots)", (cutoff,))
                c.execute("UPDATE state SET entry_id=NULL WHERE entry_id IS NOT NULL AND entry_id NOT IN (SELECT id FROM entries)")
            while self._db_used_bytes(self.struct_path) > cap:
                ids = [r[0] for r in c.execute("SELECT id FROM snapshots ORDER BY ts, id LIMIT 500")]
                if not ids:
                    break
                with self.txn(c):
                    self._drop_snapshots(c, ids)
                    c.execute("UPDATE state SET entry_id=NULL WHERE entry_id IS NOT NULL AND entry_id NOT IN (SELECT id FROM entries)")
            if c.total_changes != n0:
                c.execute("VACUUM")
                with contextlib.suppress(sqlite3.Error):
                    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")

        # --- content archive DB: age, orphan blobs, then cap -----------------
        with self.adb() as c:
            n0 = c.total_changes
            while True:
                ids = [r[0] for r in c.execute("SELECT id FROM file_versions WHERE ts<? ORDER BY ts, rowid LIMIT 500", (cutoff,))]
                if not ids:
                    break
                with self.txn(c):
                    c.executemany("DELETE FROM file_versions WHERE id=?", [(i,) for i in ids])
            with self.txn(c):
                c.execute("DELETE FROM file_events WHERE ts<?", (cutoff,))
                c.execute("DELETE FROM files WHERE id NOT IN (SELECT DISTINCT file_id FROM file_versions)")
            self._drop_orphan_blobs(c)
            while self._archive_bytes() > cap:
                ids = [r[0] for r in c.execute("SELECT id FROM file_versions ORDER BY ts, rowid LIMIT 500")]
                if not ids:
                    break
                with self.txn(c):
                    c.executemany("DELETE FROM file_versions WHERE id=?", [(i,) for i in ids])
                    self._drop_orphan_blobs(c)
            with self.txn(c):
                c.execute("DELETE FROM files WHERE id NOT IN (SELECT DISTINCT file_id FROM file_versions)")
            if c.total_changes != n0:
                c.execute("VACUUM")
                with contextlib.suppress(sqlite3.Error):
                    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        res["size_after"] = {"structure_mb": round(self._db_bytes(self.struct_path) / (1 << 20), 1),
                             "archive_mb": round(self._archive_bytes() / (1 << 20), 1)}
        res["applied"] = True
        trim_memory()
        return res


def _psep(p):
    """Comparison form of a path: Windows separators folded to '/' (prefix tables use '/')."""
    return p.replace("\\", "/") if os.sep == "\\" else p


def _like(p):
    esc = p.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return esc + ("\\\\%" if os.sep == "\\" else "/%")


def _lo(p):
    """Lower bound of the indexed range covering p's subtree (the LIKE prefix query scans the whole table)."""
    sep = "\\" if os.sep == "\\" else "/"
    return p if p.endswith(sep) else p + sep


def _hi(p):
    """Exclusive upper bound: every string starting with '<p><sep>' sorts below '<p><sep+1>'."""
    if p == "/":
        return "0"
    if os.sep == "\\":
        return p.removesuffix("\\") + "]"
    return p + "0"


def _same(k, s, path):
    return (k["type"] != "deleted" and k["ino"] == _i64(s.st_ino) and k["dev"] == _i64(s.st_dev)
            and k["size"] == s.st_size
            and k["mtime_ns"] == s.st_mtime_ns and k["mode"] == st_.S_IMODE(s.st_mode)
            and k["uid"] == s.st_uid and k["gid"] == s.st_gid
            and (k["type"] != "symlink" or k["target"] == _rl(path)))


def _rl(p):
    try:
        return os.readlink(p)
    except OSError:
        return None
