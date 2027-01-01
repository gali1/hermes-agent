"""hermes-archive: watcher, restore, search, maintenance. Usage: hermes-archive <command> ..."""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import ctypes.util
import gc
import json
import os
import select
import shutil
import stat as st_
import struct
import sys
import time
from pathlib import Path

try:
    from .store import Store, _like, _nid, _psep, trim_memory
except ImportError:
    from store import Store, _like, _nid, _psep, trim_memory  # type: ignore


def _depth(p):
    """Nesting depth of a path, both separator styles on Windows."""
    return _psep(p).count("/")

IN_MODIFY, IN_ATTRIB, IN_CLOSE_WRITE, IN_MOVED_FROM, IN_MOVED_TO = 0x2, 0x4, 0x8, 0x40, 0x80
IN_CREATE, IN_DELETE, IN_DELETE_SELF, IN_MOVE_SELF, IN_ISDIR = 0x100, 0x200, 0x400, 0x800, 0x40000000
MASK = IN_ATTRIB | IN_CLOSE_WRITE | IN_MOVED_FROM | IN_MOVED_TO | IN_CREATE | IN_DELETE | IN_DELETE_SELF | IN_MOVE_SELF


# ---------------- restore ----------------
def state_at(s: Store, snap_id, prefixes=None):
    """Delta snapshots: state at S = newest entry per path with snap_id <= S."""
    with s.sdb() as c:
        rows = c.execute("SELECT e.* FROM entries e JOIN (SELECT path, MAX(id) m FROM entries WHERE snap_id<=? GROUP BY path) x "
                         "ON e.id=x.m", (snap_id,)).fetchall()
    out = {r["path"]: dict(r) for r in rows if r["type"] != "deleted"}
    if prefixes:
        out = {p: e for p, e in out.items() if any(_psep(p) == _psep(x) or _psep(p).startswith(_psep(x).rstrip("/") + "/") for x in prefixes)}
    return out


def restore_structure(s: Store, snap_id, prefixes=None, apply=False, overwrite=False):
    """Plan (and with apply=True perform) a restore. Never overwrites, never deletes new entries."""
    target = state_at(s, snap_id, prefixes)
    plan, report = [], []
    moves, creates = [], []
    with s.sdb() as c:
        cur_state = {r["path"]: dict(r) for r in c.execute("SELECT * FROM state")}
    by_ino = {}
    for p, r in cur_state.items():
        if r["ino"] is not None:
            by_ino.setdefault((r["dev"], r["ino"]), []).append(p)
    for p in sorted(target, key=lambda x: _depth(x)):
        e = target[p]
        if e["type"] == "unreadable":
            report.append(("skip-unreadable", p))
            continue
        exists = os.path.lexists(p)
        if exists:
            try:
                cur = os.lstat(p)
            except OSError:
                continue
            ctype = "symlink" if st_.S_ISLNK(cur.st_mode) else "dir" if st_.S_ISDIR(cur.st_mode) else "file" if st_.S_ISREG(cur.st_mode) else "special"
            if ctype == "symlink" == e["type"] and os.readlink(p) != e["target"] and overwrite:
                creates.append(("relink", p, e))  # retargeting a link loses no contents; needs --overwrite
            elif ctype != e["type"] or (e["type"] == "symlink" and os.readlink(p) != e["target"]):
                report.append(("conflict-type (--overwrite retargets symlinks)", p))
            elif e["type"] == "file" and (cur.st_size, cur.st_mtime_ns) != (e["size"], e["mtime_ns"]):
                report.append(("conflict-content (use restore <version> --to)", p))
            continue
        src = next((q for q in by_ino.get((e["dev"], e["ino"]), []) if q != p and os.path.lexists(q)
                    and q not in target), None) if e["ino"] is not None else None
        if src:
            moves.append((src, p))
        elif e["type"] == "dir":
            creates.append(("mkdir", p, e))
        elif e["type"] == "symlink":
            creates.append(("symlink", p, e))
        elif e["type"] == "file" and e["version_id"]:
            creates.append(("content", p, e))
        else:
            report.append(("uncaptured-contents" if e["type"] == "file" else "skip-special", p))
    plan = [("move", a, b) for a, b in moves] + [(k, p, None) for k, p, _ in creates]
    if not apply:
        return plan, report
    op = _nid()
    with s.sdb() as c:
        c.execute("INSERT INTO operations(id,source,status,started) VALUES(?,?,?,?)", (op, "restore", "open", time.time()))
    touched = [p for _, p, _ in creates] + [x for m in moves for x in m]
    s.capture(touched, op_id=op, phase="before", recursive=False, source="restore")  # journal: undoable
    # two-phase moves so swaps / nested renames cannot collide
    stage = os.path.join(os.path.dirname(min((m[0] for m in moves), key=lambda x: _depth(x))), f".restore-{_nid()}") if moves else None
    if stage:
        os.mkdir(stage)
    staged = []
    for a, b in sorted(moves, key=lambda m: -_depth(m[0])):  # children out before their parents
        tmp = os.path.join(stage, str(len(staged)))
        os.rename(a, tmp)
        staged.append((tmp, b))
    for tmp, b in sorted(staged, key=lambda m: _depth(m[1])):  # parents in before their children
        os.makedirs(os.path.dirname(b), exist_ok=True)
        if os.path.lexists(b):
            report.append(("conflict-skipped-move (kept in " + stage + ")", b))
        else:
            os.rename(tmp, b)
    if stage and not os.listdir(stage):
        os.rmdir(stage)
    for kind, p, e in creates:
        parent = os.path.dirname(p)
        if not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        if kind == "relink":
            os.unlink(p)
        elif os.path.lexists(p):
            continue
        if kind == "mkdir":
            os.mkdir(p)
        elif kind in ("symlink", "relink"):
            os.symlink(e["target"], p)
        else:
            sha = _version_sha(s, e["version_id"])
            tmpf = f"{p}.restore-{_nid()}"
            with open(tmpf, "wb") as f:
                f.write(s.read_blob(sha))
            os.rename(tmpf, p)
    for p in sorted(target, key=lambda x: (-_depth(x))):  # deepest first: directories last
        e = target[p]
        if not os.path.lexists(p) or e["type"] == "unreadable":
            continue
        with contextlib.suppress(OSError, AttributeError):  # os.chown is absent on Windows
            os.chown(p, e["uid"], e["gid"], follow_symlinks=False)
        if e["uid"] != os.lstat(p).st_uid or e["gid"] != os.lstat(p).st_gid:
            report.append(("ownership-not-restored", p))
        if e["type"] != "symlink":
            with contextlib.suppress(OSError):
                os.chmod(p, e["mode"])
        with contextlib.suppress(OSError):
            os.utime(p, ns=(e["atime_ns"], e["mtime_ns"]), follow_symlinks=False)
        for k, v in (json.loads(e["xattrs"]) if e["xattrs"] else {}).items():
            with contextlib.suppress(OSError, AttributeError):  # os.setxattr is absent on Windows
                os.setxattr(p, k, bytes.fromhex(v), follow_symlinks=False)
    for p, e in target.items():  # verify
        if os.path.lexists(p) and e["type"] in ("file", "dir"):
            m = st_.S_IMODE(os.lstat(p).st_mode)
            if m != e["mode"]:
                report.append(("verify-mode-mismatch", p))
        elif not os.path.lexists(p) and e["type"] != "unreadable":
            report.append(("verify-missing", p))
    s.capture(touched, op_id=op, phase="after", recursive=False, source="restore")
    s.close_op(op, "restore")
    return plan, report + [("journal-op", op)]


def _version_sha(s, vid):
    with s.adb() as c:
        r = c.execute("SELECT sha256 FROM file_versions WHERE id=?", (vid,)).fetchone()
    if not r:
        raise KeyError(f"version {vid} not found")
    return r["sha256"]


def undo(s: Store, op_id, apply=False):  # undoing an operation authorizes retargeting its symlinks
    with s.sdb() as c:
        before = c.execute("SELECT MAX(id) m FROM snapshots WHERE op_id=? AND phase='before'", (op_id,)).fetchone()["m"]
        paths = [r[0] for r in c.execute("SELECT path FROM changes WHERE op_id=? UNION SELECT old_path FROM changes "
                                         "WHERE op_id=? AND old_path IS NOT NULL", (op_id, op_id))]
        # state *before* this operation = everything with snap_id < its first snapshot
        first = c.execute("SELECT MIN(id) m FROM snapshots WHERE op_id=?", (op_id,)).fetchone()["m"]
    if first is None:
        raise SystemExit(f"operation {op_id} not found")
    return restore_structure(s, before if before is not None else first - 1, paths, apply, overwrite=True)


def restore_version(s, vid, to, force=False):
    sha = _version_sha(s, vid)
    to = Path(to).expanduser()
    if to.exists() and not force:
        raise SystemExit(f"{to} exists; choose another path or pass --force")
    to.parent.mkdir(parents=True, exist_ok=True)
    tmp = to.with_name(to.name + f".restore-{_nid()}")
    tmp.write_bytes(s.read_blob(sha))
    os.replace(tmp, to)
    with s.adb() as c:
        r = c.execute("SELECT file_id FROM file_versions WHERE id=?", (vid,)).fetchone()
        c.execute("INSERT INTO file_events(file_id,version_id,kind,details,ts) VALUES(?,?,?,?,?)",
                  (r["file_id"], vid, "restore", json.dumps({"to": str(to)}), time.time()))
    print(f"restored {vid} -> {to}")


# ---------------- retrieval ----------------
def _rows(c, q, a=()):
    return [dict(r) for r in c.execute(q, a)]


def history(s, ref):
    with s.adb() as c:
        f = _rows(c, "SELECT * FROM files WHERE id=? OR cur_path=? OR orig_path=? OR filename=?", (ref, ref, ref, ref))
        for r in f:
            print(f"file {r['id']}  orig={r['orig_path']}  now={r['cur_path']}{'  [deleted]' if r['deleted'] else ''}")
            for e in _rows(c, "SELECT kind, details, ts FROM file_events WHERE file_id=? ORDER BY ts", (r["id"],)):
                if e["kind"] in ("rename", "delete", "restore"):
                    print(f"  {time.strftime('%F %T', time.localtime(e['ts']))} {e['kind']} {e['details'] or ''}")
            for v in _rows(c, "SELECT id,ts,size,status,description FROM file_versions WHERE file_id=? ORDER BY ts", (r["id"],)):
                print(f"  v {v['id']} {time.strftime('%F %T', time.localtime(v['ts']))} {v['size']}B {v['status']} {v['description'][:80]}")
    p = os.path.abspath(os.path.expanduser(ref))
    with s.sdb() as c:
        for r in c.execute("SELECT * FROM changes WHERE path=? OR old_path=? ORDER BY id", (p, p)):
            print(f"  change op={r['op_id']} {r['kind']} {r['old_path'] or ''} -> {r['path']}")


def search(s, text, content=False, status=None):
    like = f"%{text}%"
    with s.adb() as c:
        rows = _rows(c, "SELECT v.id, f.cur_path, f.language, v.status, v.description, v.sha256 FROM file_versions v JOIN files f ON f.id=v.file_id "
                        "WHERE (v.description LIKE ? OR f.filename LIKE ? OR v.symbols LIKE ? OR f.language LIKE ? OR f.file_type LIKE ?) "
                        "ORDER BY (v.status='passed') DESC, v.ts DESC LIMIT 200", (like,) * 5)
        if content:
            seen = {r["id"] for r in rows}
            for r in _rows(c, "SELECT v.id, f.cur_path, f.language, v.status, v.description, v.sha256 FROM file_versions v JOIN files f ON f.id=v.file_id "
                              "JOIN file_blobs b ON b.sha256=v.sha256 WHERE b.size<=1048576"):
                if r["id"] not in seen:
                    with contextlib.suppress(Exception):
                        if text.encode() in s.read_blob(r["sha256"]):
                            rows.append(r)
    for r in rows:
        if status and r["status"] != status:
            continue
        print(f"{r['id']} [{r['status']}] {r['cur_path']} :: {(r['description'] or '')[:90]}")


def diff_cmd(s, a, b):
    import difflib
    with s.adb() as c:
        va = c.execute("SELECT sha256 FROM file_versions WHERE id=?", (a,)).fetchone()
        vb = c.execute("SELECT sha256 FROM file_versions WHERE id=?", (b,)).fetchone()
    if va and vb:
        x, y = s.read_blob(va[0]), s.read_blob(vb[0])
        sys.stdout.writelines(difflib.unified_diff(x.decode("utf-8", "replace").splitlines(True),
                                                   y.decode("utf-8", "replace").splitlines(True), a, b))
        return
    sa, sb = state_at(s, int(a)), state_at(s, int(b))
    for p in sorted(set(sa) | set(sb)):
        if p not in sa:
            print("+", p)
        elif p not in sb:
            print("-", p)
        elif (sa[p]["version_id"], sa[p]["mode"], sa[p]["target"]) != (sb[p]["version_id"], sb[p]["mode"], sb[p]["target"]):
            print("~", p)


def status(s):
    with s.sdb() as c, s.adb() as a:
        hb = c.execute("SELECT v FROM meta WHERE k='heartbeat'").fetchone()
        print("structure:", s.struct_path, f"{s.struct_path.stat().st_size >> 10} KB;", "entries",
              c.execute("SELECT COUNT(*) FROM entries").fetchone()[0], "ops", c.execute("SELECT COUNT(*) FROM operations").fetchone()[0])
        print("archive:  ", s.archive_path, f"{s.archive_path.stat().st_size >> 10} KB;", "files",
              a.execute("SELECT COUNT(*) FROM files").fetchone()[0], "versions", a.execute("SELECT COUNT(*) FROM file_versions").fetchone()[0],
              "blobs", a.execute("SELECT COUNT(*) FROM file_blobs").fetchone()[0])
        print("baselined roots:", [r[0][9:] for r in c.execute("SELECT k FROM meta WHERE k LIKE 'baseline:%'")])
        print("watcher heartbeat:", f"{time.time() - float(hb[0]):.0f}s ago" if hb else "never (watcher not running)")
        print("open ops:", c.execute("SELECT COUNT(*) FROM operations WHERE status='open'").fetchone()[0])
        for r in c.execute("SELECT ts,msg FROM errors ORDER BY ts DESC LIMIT 5"):
            print("error:", time.strftime("%F %T", time.localtime(r[0])), r[1][:200])


def prune(s, days, yes, max_mb=None):
    """Age + size retention for BOTH databases (preview unless --yes)."""
    res = s.prune_retention(days=days, max_mb=max_mb, apply=bool(yes))
    print(json.dumps(res, indent=1))
    if not yes:
        print("preview only; pass --yes to delete")


# ---------------- watcher ----------------
class Watcher:
    def __init__(self, s: Store):
        self.s = s
        self.libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        self.fd = self.libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        self.wd = {}
        self.limit_hit = False

    def add_tree(self, root):
        for dp, dns, _ in os.walk(root, followlinks=False):
            dns[:] = [d for d in dns if not self.s.excluded(os.path.join(dp, d))]
            self.add(dp)

    def add(self, d):
        if self.s.excluded(d) or d in self.wd.values():
            return
        w = self.libc.inotify_add_watch(self.fd, os.fsencode(d), MASK)
        if w < 0:
            self.limit_hit = True
            return
        self.wd[w] = d

    def events(self, timeout):
        r, _, _ = select.select([self.fd], [], [], timeout)
        out = []
        if r:
            try:
                buf = os.read(self.fd, 65536)
            except BlockingIOError:
                return out
            i = 0
            while i < len(buf):
                w, mask, _, ln = struct.unpack_from("iIII", buf, i)
                name = buf[i + 16:i + 16 + ln].rstrip(b"\0").decode(errors="replace")
                i += 16 + ln
                d = self.wd.get(w)
                if d:
                    out.append((os.path.join(d, name) if name else d, mask))
        return out

    def reconcile(self):
        n = 0
        for r in self.s.cfg["watch_roots"]:
            r = os.path.abspath(os.path.expanduser(r))
            if os.path.isdir(r):
                res = self.s.capture([r], phase="reconcile", recursive=True, deadline=time.monotonic() + 3600, source="reconcile")
                n += res["changes"]
        return n

    def run(self):
        s = self.s
        s.recover()
        s.baseline(progress=lambda r, res: print(f"baseline {r}: {res['files']} files", flush=True))
        roots = [os.path.abspath(os.path.expanduser(r)) for r in s.cfg["watch_roots"]]
        for r in roots:
            if os.path.isdir(r):
                self.add_tree(r)
        self.reconcile()
        gc.collect()
        trim_memory()
        last_rec = last_hb = last_rec2 = time.monotonic()
        last_prune = 0.0
        pending: dict[str, float] = {}
        while True:
            for p, m in self.events(0.5):
                if m & IN_ISDIR and m & (IN_CREATE | IN_MOVED_TO):
                    self.add_tree(p)
                pending[p] = time.monotonic()
                if m & (IN_MOVED_FROM | IN_MOVED_TO | IN_DELETE):
                    pending[os.path.dirname(p)] = time.monotonic()
            now = time.monotonic()
            due = [p for p, t in pending.items() if now - t >= s.cfg["debounce_s"]]
            if due:
                dirs = {p for p in due if os.path.isdir(p) and not os.path.islink(p)}
                try:
                    s.capture(due, phase="watch", recursive=False, source="watcher")
                    s.capture(list(dirs), phase="watch", recursive=False, source="watcher")
                except Exception as e:
                    s.log_error(f"watcher: {e}")
                for p in due:
                    pending.pop(p, None)
            if now - last_rec > s.cfg["reconcile_interval_s"] or self.limit_hit:
                self.limit_hit = False
                with contextlib.suppress(Exception):
                    self.reconcile()
                gc.collect()
                trim_memory()
                last_rec = now
            if now - last_rec2 > 60:
                with contextlib.suppress(Exception):
                    s.catch_up()
                gc.collect()
                trim_memory()
                last_rec2 = now
            if now - last_hb > 30:
                with s.sdb() as c:
                    c.execute("INSERT OR REPLACE INTO meta VALUES('heartbeat',?)", (str(time.time()),))
                last_hb = now
            if now - last_prune > s.cfg.get("prune_interval_s", 3600):
                with contextlib.suppress(Exception):
                    s.prune_retention(apply=True)
                gc.collect()
                trim_memory()
                last_prune = now


def _add_subcommands(sub):
    for n, a in (("history", ["ref"]), ("undo", ["op"]), ("search", ["text"]), ("find", ["name"]), ("versions", ["file"]),
                 ("get", ["version"]), ("diff", ["a", "b"]), ("restore", ["id"]), ("watch", []), ("status", []), ("prune", []),
                 ("baseline", [])):
        p = sub.add_parser(n)
        for x in a:
            p.add_argument(x)
        if n in ("undo", "restore"):
            p.add_argument("--apply", action="store_true", help="perform (default: preview)")
        if n == "restore":
            p.add_argument("--path", action="append")
            p.add_argument("--to")
            p.add_argument("--force", action="store_true")
        if n == "search":
            p.add_argument("--content", action="store_true")
            p.add_argument("--status")
        if n == "prune":
            p.add_argument("--days", type=int, default=None,
                           help="delete records older than N days (default: preservation.retention_days, 7)")
            p.add_argument("--max-mb", type=float, default=None,
                           help="size cap per store in MB (default: preservation.max_db_mb, 1024)")
            p.add_argument("--yes", action="store_true")
        if n == "baseline":
            p.add_argument("roots", nargs="*")
    return sub


def run(a):
    s = Store()
    if a.cmd == "watch":
        Watcher(s).run()
    elif a.cmd == "baseline":
        s.baseline(a.roots or None, progress=lambda r, res: print(f"baseline {r}: {res['files']} files"))
    elif a.cmd == "status":
        status(s)
    elif a.cmd == "history":
        history(s, a.ref)
    elif a.cmd == "search":
        search(s, a.text, a.content, a.status)
    elif a.cmd == "find":
        search(s, a.name)
    elif a.cmd == "versions":
        history(s, a.file)
    elif a.cmd == "get":
        sys.stdout.buffer.write(s.read_blob(_version_sha(s, a.version)))
    elif a.cmd == "diff":
        diff_cmd(s, a.a, a.b)
    elif a.cmd == "prune":
        prune(s, a.days, a.yes, a.max_mb)
    elif a.cmd == "undo":
        plan, rep = undo(s, a.op, a.apply)
        print(*plan, *rep, sep="\n")
    elif a.cmd == "restore":
        if a.to:
            restore_version(s, a.id, a.to, a.force)
        else:
            plan, rep = restore_structure(s, int(a.id), a.path, a.apply, a.force)
            print(*plan, *rep, sep="\n")
            if not a.apply:
                print("(preview; pass --apply to execute)")


def register_cli(parser):
    """``hermes archive ...`` — plugin-registered CLI (requires the plugin in plugins.enabled)."""
    _add_subcommands(parser.add_subparsers(dest="cmd", required=True))
    parser.set_defaults(func=dispatch)


def dispatch(a):
    run(a)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hermes-archive")
    _add_subcommands(ap.add_subparsers(dest="cmd", required=True))
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
