import hashlib, json, os, sqlite3, subprocess, sys, tempfile
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])

def canon(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

def phash(payload):
    return hashlib.sha256(canon(payload).encode()).hexdigest()

home = Path(tempfile.mkdtemp())
(home / "config.yaml").write_text(
    "# user config\nmemory:\n  enhanced:\n    enabled: true\n  sssm:\n    enabled: true\n    mode: adaptive\n\nweb:\n  search: true\n",
    encoding="utf-8",
)
db_dir = home / "sssm"
db_dir.mkdir()
db = db_dir / "sssm.db"
conn = sqlite3.connect(db)
conn.executescript("""
CREATE TABLE sssm_tasks (
 task_id TEXT PRIMARY KEY, project TEXT NOT NULL DEFAULT '', origin_session_id TEXT NOT NULL DEFAULT '',
 title TEXT NOT NULL DEFAULT '', objective_original TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active',
 mode TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
 current_version INTEGER NOT NULL DEFAULT 0, checkpoint_version INTEGER NOT NULL DEFAULT 0,
 metadata TEXT NOT NULL DEFAULT '{}');
CREATE TABLE sssm_versions (
 task_id TEXT NOT NULL REFERENCES sssm_tasks(task_id) ON DELETE CASCADE, version INTEGER NOT NULL,
 parent_hash TEXT, payload TEXT NOT NULL, payload_hash TEXT NOT NULL, schema_version INTEGER NOT NULL,
 kind TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '', actor TEXT NOT NULL DEFAULT 'agent',
 quarantined INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, PRIMARY KEY (task_id, version));
""")
state = {
    "task_id": "a1b2c3d4e5f6", "version": 2, "schema_version": 1,
    "objective_original": "Implement SSSM engine", "objective_current": "Implement SSSM engine",
    "requirements": [{"id": "C1", "kind": "constraint", "text": "do not modify run_agent.py", "pinned": True, "status": "active"}],
    "claims": [{"id": "f1", "claim_type": "fact", "text": "pytest passes", "evidence_ids": ["e-1"]}],
    "decisions": [{"id": "d1", "text": "decorate the ContextEngine", "rationale": "no new loop"}],
    "actions": [{"id": "a1", "tool_name": "terminal", "status": "observed_success", "output_evidence_id": "tool:c1"}],
    "next_action": "write the CLI", "progress": "engine done", "evidence": [{"id": "e-1", "kind": "tool_output", "locator": "tool:c1"}],
}
p1 = dict(state); p1["version"] = 1; p1["decisions"] = []
p2 = dict(state)
h1 = phash(p1); h2 = phash(p2)
conn.execute("INSERT INTO sssm_tasks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
             ("a1b2c3d4e5f6", "hermes", "s-1", "SSSM", "Implement SSSM engine", "active", "adaptive",
              "2026-12-01T00:00:00Z", "2026-12-02T10:00:00Z", 2, 2, "{}"))
conn.execute("INSERT INTO sssm_versions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
             ("a1b2c3d4e5f6", 1, None, canon(p1), h1, 1, "create", "", "agent", 0, "2026-12-01T00:00:00Z"))
conn.execute("INSERT INTO sssm_versions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
             ("a1b2c3d4e5f6", 2, h1, canon(p2), h2, 1, "progress", "engine", "agent", 0, "2026-12-02T10:00:00Z"))
conn.commit(); conn.close()

env = dict(os.environ, HERMES_HOME=str(home), PYTHONPATH=REPO)

def run(*args):
    proc = subprocess.run([sys.executable, "-m", "hermes_cli.subcommands.sssm", *args],
                          cwd=REPO, env=env, capture_output=True, text=True)
    return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()

fails = 0
def check(label, cond, extra=""):
    global fails
    print(("PASS " if cond else "FAIL ") + label + ("" if cond else f"  >>> {extra}"))
    if not cond:
        fails += 1

code, out, err = run("status")
check("status 0", code == 0, err)
check("status shows enabled", "enabled" in out and "yes" in out, out)
check("status tasks 1", "tasks" in out and " 1" in out, out)

code, out, err = run("status", "--json")
data = json.loads(out) if code == 0 else {}
check("status json", code == 0 and data.get("tasks") == 1 and data.get("mode") == "adaptive", out or err)
check("status integrity ok", data.get("integrity") == "ok", data)

code, out, err = run("tasks")
check("tasks 0", code == 0 and "a1b2c3d4e5f6" in out, out + err)

code, out, err = run("tasks", "--json")
check("tasks json", code == 0 and json.loads(out)["count"] == 1, out + err)

code, out, err = run("show")
check("show latest", code == 0 and "OBJECTIVE" in out and "do not modify run_agent.py" in out, out + err)
check("show next", "write the CLI" in out, out)

code, out, err = run("show", "a1b2", "--section", "decisions")
check("show prefix+section", code == 0 and "decorate the ContextEngine" in out and "OBJECTIVE" not in out, out + err)

code, out, err = run("show", "nope")
check("show missing -> 1", code == 1, f"{code} {err}")

code, out, err = run("show", "a1b2c3d4e5f6", "--version", "9")
check("show bad version -> 1", code == 1, f"{code} {err}")

code, out, err = run("history", "--json")
hist = json.loads(out) if code == 0 else {}
check("history 2 versions", code == 0 and hist.get("count") == 2, out + err)

code, out, err = run("verify")
check("verify ok", code == 0 and "OK" in out, out + err)

# tamper one payload -> code 3
conn = sqlite3.connect(db)
conn.execute("UPDATE sssm_versions SET payload = ? WHERE version = 1", (canon({**p1, "next_action": "tampered"}),))
conn.commit(); conn.close()
code, out, err = run("verify", "--json")
check("verify tamper -> 3", code == 3 and json.loads(out)["ok"] is False, f"{code} {out} {err}")
conn = sqlite3.connect(db)
conn.execute("UPDATE sssm_versions SET payload = ? WHERE version = 1", (canon(p1),))
conn.commit(); conn.close()

code, out, err = run("export", "--json")
check("export json", code == 0 and json.loads(out)["task_id"] == "a1b2c3d4e5f6" and len(json.loads(out)["versions"]) == 2, out + err)

bundle = home / "bundle.json"
code, out, err = run("export", "a1b2c3d4e5f6", "--out", str(bundle))
check("export file", code == 0 and bundle.is_file(), out + err)
code, out, err = run("import", str(bundle), "--dry-run", "--json")
check("import dry-run", code == 0 and json.loads(out)["dry_run"] is True, out + err)
code, out, err = run("import", str(home / "missing.json"))
check("import missing -> 1", code == 1, f"{code} {err}")
bad = home / "bad.json"; bad.write_text("{not json")
code, out, err = run("import", str(bad))
check("import bad json -> 3", code == 3, f"{code} {err}")

code, out, err = run("compact", "--json")
data = json.loads(out) if code == 0 else {}
check("compact commits", code == 0 and data["compact"]["committed"] is True and data["compact"]["version"] == 3, out + err)
code, out, err = run("compact", "--dry-run", "--json")
dry = json.loads(out)["compact"] if code == 0 else {}
check("compact dry-run writes nothing", code == 0 and dry.get("dry_run") is True and "committed" not in dry, out + err)
code, out, err = run("verify")
check("verify after compaction", code == 0, out + err)

code, out, err = run("gc", "--dry-run", "--json")
check("gc dry-run 0", code == 0 and json.loads(out)["wrote"] is False, out + err)

code, out, err = run("nonsense")
check("unknown -> 2 (argparse)", code == 2, f"{code}")

# enable/disable round trip preserves the rest of the file
before = (home / "config.yaml").read_text(encoding="utf-8")
code, out, err = run("disable")
after = (home / "config.yaml").read_text(encoding="utf-8")
check("disable 0", code == 0, out + err)
check("disable wrote false", "enabled: false" in after, after)
check("disable removed true", "enabled: true\n    mode: adaptive" not in after, after)
check("disable kept other blocks", "enhanced:" in after and "web:" in after and "  search: true" in after, after)
code, out, err = run("enable")
final = (home / "config.yaml").read_text(encoding="utf-8")
check("enable restored", "enabled: true" in final, final)
check("enable stable", final == before, f"\n--- before ---\n{before}\n--- after ---\n{final}")

# blank config / missing sssm block
home2 = Path(tempfile.mkdtemp())
(home2 / "config.yaml").write_text("memory:\n  enhanced:\n    enabled: true\n", encoding="utf-8")
env2 = dict(env, HERMES_HOME=str(home2))
proc = subprocess.run([sys.executable, "-m", "hermes_cli.subcommands.sssm", "disable"], cwd=REPO, env=env2, capture_output=True, text=True)
text2 = (home2 / "config.yaml").read_text(encoding="utf-8")
check("insert sssm block", proc.returncode == 0 and "sssm:" in text2 and "enabled: false" in text2, text2 + proc.stderr)
check("insert kept enhanced", "enhanced:" in text2 and "enabled: true" in text2, text2)

# no config at all
home3 = Path(tempfile.mkdtemp())
env3 = dict(env, HERMES_HOME=str(home3))
proc = subprocess.run([sys.executable, "-m", "hermes_cli.subcommands.sssm", "enable"], cwd=REPO, env=env3, capture_output=True, text=True)
text3 = (home3 / "config.yaml").read_text(encoding="utf-8") if (home3 / "config.yaml").exists() else ""
check("create config", proc.returncode == 0 and "memory:" in text3 and "sssm:" in text3, text3 + proc.stderr)

# empty home: status runs, no DB created
home4 = Path(tempfile.mkdtemp())
env4 = dict(env, HERMES_HOME=str(home4))
proc = subprocess.run([sys.executable, "-m", "hermes_cli.subcommands.sssm", "status", "--json"], cwd=REPO, env=env4, capture_output=True, text=True)
payload = json.loads(proc.stdout)
check("empty status 0", proc.returncode == 0 and payload["db_exists"] is False and payload["tasks"] == 0, proc.stdout + proc.stderr)
check("empty status wrote nothing", not (home4 / "sssm").exists(), str(list(home4.rglob("*"))))

print("FAILURES:", fails)
sys.exit(1 if fails else 0)
