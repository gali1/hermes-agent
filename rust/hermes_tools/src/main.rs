use rusqlite::{types::ValueRef, Connection, OpenFlags};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const STABILITY_THRESHOLD: f64 = 0.005;
const EXPECTED_TIMEOUT: i64 = 86_400;

struct Args {
    db: Option<PathBuf>,
    sidecar: Option<PathBuf>,
    config: Option<PathBuf>,
    json: bool,
    strict: bool,
}

const USAGE: &str =
    "hermes-state-check [--db <path>] [--sidecar <path>] [--config <path>] [--strict] [--json]";

const HELP: &str = r#"hermes-state-check — read-only health check for Hermes state files

USAGE:
  hermes-state-check [--db <path>] [--sidecar <path>] [--config <path>]
                     [--strict] [--json]

FLAGS:
  --db <path>       SSSM SQLite database to inspect.
                    Default: %LOCALAPPDATA%\hermes\sssm\sssm.db
                    ($HERMES_HOME, or ~/.hermes on non-Windows, overrides).
  --sidecar <path>  Chain-cache sidecar to compare against the DB heads.
                    Default: <db>.chain.json next to the database.
                    The sidecar is a cache: an entry OLDER than the verified DB
                    head is reported as "stale" (a WARNING, exit 0) because the
                    full hash chain still verifies. Same-version hash mismatch,
                    a newer-than-head entry, or a broken chain is a failure.
  --config <path>   Hermes YAML config to sanity-check.
                    Default: %LOCALAPPDATA%\hermes\config.yaml
  --strict          Treat a stale sidecar as a failure (exit 1).
  --json            Print one machine-readable JSON report instead of text.
  -h, --help        Show this help and exit 0.

READ-ONLY GUARANTEE:
  This tool only opens the database with SQLITE_OPEN_READ_ONLY and never writes
  to the DB, sidecar, or config. It takes no locks beyond normal read access and
  is safe to run while Hermes is running.

EXIT CODES:
  0  All selected checks pass (or only warnings, including a stale sidecar
     unless --strict is set).
  1  A check failed (bad/missing explicit file, DB integrity error, same-version
     hash mismatch, newer-than-head sidecar, broken chain, config error, or a
     stale sidecar under --strict).
  2  Invalid command-line arguments.
"#;

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        db: None,
        sidecar: None,
        config: None,
        json: false,
        strict: false,
    };
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--db" => args.db = Some(PathBuf::from(it.next().ok_or("--db requires a path")?)),
            "--sidecar" => {
                args.sidecar = Some(PathBuf::from(it.next().ok_or("--sidecar requires a path")?))
            }
            "--config" => {
                args.config = Some(PathBuf::from(it.next().ok_or("--config requires a path")?))
            }
            "--json" => args.json = true,
            "--strict" => args.strict = true,
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(args)
}

fn hermes_home() -> PathBuf {
    if let Some(v) = env::var_os("HERMES_HOME") {
        return PathBuf::from(v);
    }
    if let Some(v) = env::var_os("LOCALAPPDATA") {
        return PathBuf::from(v).join("hermes");
    }
    if let Some(v) = env::var_os("HOME") {
        return PathBuf::from(v).join(".hermes");
    }
    PathBuf::from(".")
}

fn sidecar_name(db: &Path) -> PathBuf {
    let mut name = db.as_os_str().to_os_string();
    name.push(".chain.json");
    PathBuf::from(name)
}

fn value_ref_to_json(row: &rusqlite::Row<'_>, i: usize) -> rusqlite::Result<Value> {
    Ok(match row.get_ref(i)? {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(v) => json!(v),
        ValueRef::Real(v) => json!(v),
        ValueRef::Text(v) => Value::String(String::from_utf8_lossy(v).into_owned()),
        ValueRef::Blob(v) => Value::String(format!("<blob:{} bytes>", v.len())),
    })
}

fn row_to_json(row: &rusqlite::Row<'_>) -> rusqlite::Result<Value> {
    let n = row.as_ref().column_count();
    let mut map = Map::new();
    for i in 0..n {
        let name = row.as_ref().column_name(i)?.to_string();
        map.insert(name, value_ref_to_json(row, i)?);
    }
    Ok(Value::Object(map))
}

fn open_read_only(path: &Path) -> rusqlite::Result<Connection> {
    Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
    )
}

fn check_db(path: &Path) -> Value {
    let exists = path.exists();
    let mut integrity: Vec<String> = Vec::new();
    let mut foreign_keys: Vec<Value> = Vec::new();
    let mut error: Option<String> = None;
    let mut opened = false;

    if !exists {
        error = Some("database file does not exist".to_string());
    } else {
        match open_read_only(path) {
            Ok(conn) => {
                opened = true;
                match conn.prepare("PRAGMA integrity_check") {
                    Ok(mut stmt) => match stmt.query_map([], |r| r.get::<_, String>(0)) {
                        Ok(rows) => {
                            for row in rows {
                                match row {
                                    Ok(v) => integrity.push(v),
                                    Err(e) => {
                                        error = Some(format!("integrity_check read failed: {e}"))
                                    }
                                }
                            }
                        }
                        Err(e) => error = Some(format!("integrity_check failed: {e}")),
                    },
                    Err(e) => error = Some(format!("integrity_check prepare failed: {e}")),
                }
                if error.is_none() {
                    match conn.prepare("PRAGMA foreign_key_check") {
                        Ok(mut stmt) => match stmt.query_map([], row_to_json) {
                            Ok(rows) => {
                                for row in rows {
                                    match row {
                                        Ok(v) => foreign_keys.push(v),
                                        Err(e) => {
                                            error =
                                                Some(format!("foreign_key_check read failed: {e}"))
                                        }
                                    }
                                }
                            }
                            Err(e) => error = Some(format!("foreign_key_check failed: {e}")),
                        },
                        Err(e) => error = Some(format!("foreign_key_check prepare failed: {e}")),
                    }
                }
            }
            Err(e) => error = Some(format!("cannot open database read-only: {e}")),
        }
    }

    let integrity_ok = integrity == vec!["ok".to_string()];
    let ok = exists && opened && error.is_none() && integrity_ok && foreign_keys.is_empty();
    json!({
        "path": path.display().to_string(),
        "exists": exists,
        "opened": opened,
        "ok": ok,
        "integrity_check": integrity,
        "foreign_key_violations": foreign_keys,
        "error": error,
    })
}

fn check_sidecar(path: &Path, db_path: &Path, explicit: bool, strict: bool) -> Value {
    let exists = path.exists();
    if !exists {
        let mut v = json!({
            "path": path.display().to_string(),
            "exists": false,
            "ok": !explicit,
            "skipped": !explicit,
            "parse_ok": false,
            "tasks_checked": 0,
            "status": "skipped",
            "strict": strict,
            "mismatches": [],
            "warnings": [],
            "error": Value::Null,
        });
        if explicit {
            v["error"] = json!("sidecar file does not exist");
            v["ok"] = json!(false);
            v["skipped"] = json!(false);
            v["status"] = json!("mismatch");
        }
        return v;
    }

    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            return json!({
                "path": path.display().to_string(),
                "exists": true,
                "ok": false,
                "skipped": false,
                "parse_ok": false,
                "tasks_checked": 0,
                "status": "mismatch",
                "strict": strict,
                "mismatches": [],
                "warnings": [],
                "error": format!("cannot read sidecar: {e}"),
            })
        }
    };

    let parsed: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            return json!({
                "path": path.display().to_string(),
                "exists": true,
                "ok": false,
                "skipped": false,
                "parse_ok": false,
                "tasks_checked": 0,
                "status": "mismatch",
                "strict": strict,
                "mismatches": [],
                "warnings": [],
                "error": format!("invalid sidecar JSON: {e}"),
            })
        }
    };

    let empty = Map::new();
    let tasks: &Map<String, Value> = match parsed.get("tasks") {
        None => &empty,
        Some(Value::Object(m)) => m,
        Some(_) => {
            return json!({
                "path": path.display().to_string(),
                "exists": true,
                "ok": false,
                "skipped": false,
                "parse_ok": true,
                "tasks_checked": 0,
                "status": "mismatch",
                "strict": strict,
                "mismatches": [],
                "warnings": [],
                "error": "sidecar 'tasks' is not an object",
            })
        }
    };

    let conn = match open_read_only(db_path) {
        Ok(c) => c,
        Err(e) => {
            return json!({
                "path": path.display().to_string(),
                "exists": true,
                "ok": false,
                "skipped": false,
                "parse_ok": true,
                "tasks_checked": 0,
                "status": "mismatch",
                "strict": strict,
                "mismatches": [],
                "warnings": [],
                "error": format!("cannot open database read-only for sidecar check: {e}"),
            })
        }
    };

    let chains = match sssmctl::commands::verify_all_chains(&conn) {
        Ok(chains) => chains,
        Err(e) => {
            return json!({
                "path": path.display().to_string(),
                "exists": true,
                "ok": false,
                "skipped": false,
                "parse_ok": true,
                "tasks_checked": 0,
                "status": "mismatch",
                "strict": strict,
                "mismatches": [],
                "warnings": [],
                "error": format!("cannot verify hash chains: {e}"),
            })
        }
    };
    let by_id: HashMap<&str, &sssmctl::commands::ChainTask> =
        chains.iter().map(|chain| (chain.task_id.as_str(), chain)).collect();

    let mut mismatches: Vec<Value> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut any_stale = false;

    for (task_id, entry) in tasks {
        let entry = match entry {
            Value::Object(e) => e,
            _ => {
                mismatches.push(json!({
                    "task_id": task_id,
                    "reason": "entry is not an object",
                }));
                continue;
            }
        };
        let want_version = match entry.get("version").and_then(|v| v.as_i64()) {
            Some(v) => v,
            None => {
                mismatches.push(json!({
                    "task_id": task_id,
                    "reason": "missing or non-integer version",
                }));
                continue;
            }
        };
        let want_hash = match entry.get("hash") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => {
                mismatches.push(json!({
                    "task_id": task_id,
                    "reason": "non-string hash",
                }));
                continue;
            }
        };

        let Some(chain) = by_id.get(task_id.as_str()) else {
            mismatches.push(json!({
                "task_id": task_id,
                "reason": "recorded in sidecar but not present in database",
            }));
            continue;
        };

        if want_version < chain.head_version {
            if !chain.ok {
                mismatches.push(json!({
                    "task_id": task_id,
                    "reason": "sidecar is older than the database head but the hash chain does not verify",
                    "sidecar_version": want_version,
                    "db_version": chain.head_version,
                    "broken_at": chain.broken_at,
                }));
                continue;
            }
            if let Some(stale_hash) = &want_hash {
                if let Some(expected) = chain.hashes.get(&want_version) {
                    if expected != stale_hash {
                        mismatches.push(json!({
                            "task_id": task_id,
                            "reason": "sidecar hash for the older version does not match the database",
                            "sidecar_version": want_version,
                            "db_version": chain.head_version,
                        }));
                        continue;
                    }
                }
            }
            any_stale = true;
            warnings.push(format!(
                "{task_id}: sidecar is stale (v{want_version} < database head v{}); \
                 the chain verifies — run `sssmctl sidecar-refresh` to update it",
                chain.head_version
            ));
            continue;
        }

        if want_version != chain.head_version || want_hash != chain.head_hash {
            mismatches.push(json!({
                "task_id": task_id,
                "sidecar_version": want_version,
                "db_version": chain.head_version,
                "sidecar_hash": want_hash,
                "db_hash": chain.head_hash,
            }));
        }
    }

    let status = if !mismatches.is_empty() {
        "mismatch"
    } else if any_stale {
        "stale"
    } else {
        "fresh"
    };
    let ok = mismatches.is_empty() && !(strict && any_stale);
    json!({
        "path": path.display().to_string(),
        "exists": true,
        "ok": ok,
        "skipped": false,
        "parse_ok": true,
        "tasks_checked": tasks.len(),
        "status": status,
        "strict": strict,
        "mismatches": mismatches,
        "warnings": warnings,
        "error": Value::Null,
    })
}

fn lookup<'a>(root: &'a Value, path: &[&str]) -> Option<&'a Value> {
    let mut cur = root;
    for key in path {
        cur = cur.get(*key)?;
    }
    Some(cur)
}

fn check_config(path: &Path, explicit: bool) -> Value {
    let exists = path.exists();
    if !exists {
        let mut v = json!({
            "path": path.display().to_string(),
            "exists": false,
            "ok": !explicit,
            "skipped": !explicit,
            "warnings": [],
            "errors": [],
            "values": {},
        });
        if explicit {
            v["errors"] = json!(["config file does not exist"]);
            v["ok"] = json!(false);
        } else {
            v["warnings"] = json!(["config file does not exist; config checks skipped"]);
        }
        return v;
    }

    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            return json!({
                "path": path.display().to_string(),
                "exists": true,
                "ok": false,
                "skipped": false,
                "warnings": [],
                "errors": [format!("cannot read config: {e}")],
                "values": {},
            })
        }
    };

    let parsed: Value = match serde_yaml::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            return json!({
                "path": path.display().to_string(),
                "exists": true,
                "ok": false,
                "skipped": false,
                "warnings": [],
                "errors": [format!("invalid YAML: {e}")],
                "values": {},
            })
        }
    };

    let mut warnings: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut values = Map::new();

    let threshold = lookup(&parsed, &["smart_model_routing", "stability_threshold"]);
    match threshold {
        None => warnings.push(format!(
            "missing smart_model_routing.stability_threshold (expected {STABILITY_THRESHOLD})"
        )),
        Some(Value::Number(n)) => {
            let got = n.as_f64().unwrap_or(f64::NAN);
            values.insert("smart_model_routing.stability_threshold".into(), json!(got));
            if !((got - STABILITY_THRESHOLD).abs() < 1e-12) {
                warnings.push(format!(
                    "smart_model_routing.stability_threshold is {got}, expected {STABILITY_THRESHOLD}"
                ));
            }
        }
        Some(_) => errors.push(
            "smart_model_routing.stability_threshold is not a number (clearly wrong)".into(),
        ),
    }

    let review = lookup(&parsed, &["auxiliary", "background_review", "enabled"]);
    match review {
        None => warnings.push("missing auxiliary.background_review.enabled (expected false)".into()),
        Some(Value::Bool(b)) => {
            values.insert("auxiliary.background_review.enabled".into(), json!(b));
            if *b {
                warnings.push("auxiliary.background_review.enabled is true, expected false".into());
            }
        }
        Some(_) => errors.push(
            "auxiliary.background_review.enabled is not a boolean (clearly wrong)".into(),
        ),
    }

    let timeouts = [
        ("terminal.timeout", vec!["terminal", "timeout"]),
        (
            "terminal.max_foreground_timeout",
            vec!["terminal", "max_foreground_timeout"],
        ),
        (
            "delegation.child_timeout_seconds",
            vec!["delegation", "child_timeout_seconds"],
        ),
    ];
    for (label, key_path) in timeouts {
        match lookup(&parsed, &key_path) {
            None => warnings.push(format!(
                "missing {label} (expected {EXPECTED_TIMEOUT})"
            )),
            Some(Value::Number(n)) => {
                values.insert(label.to_string(), json!(n));
                match n.as_i64() {
                    Some(got) if got == EXPECTED_TIMEOUT => {}
                    Some(got) => warnings.push(format!(
                        "{label} is {got}, expected {EXPECTED_TIMEOUT}"
                    )),
                    None => errors.push(format!(
                        "{label} is not an integer (clearly wrong)"
                    )),
                }
            }
            Some(_) => {
                errors.push(format!("{label} is not a number (clearly wrong)"))
            }
        }
    }

    let ok = errors.is_empty();
    json!({
        "path": path.display().to_string(),
        "exists": true,
        "ok": ok,
        "skipped": false,
        "warnings": warnings,
        "errors": errors,
        "values": Value::Object(values),
    })
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            std::process::exit(2);
        }
    };

    let home = hermes_home();
    let db_path = args
        .db
        .clone()
        .unwrap_or_else(|| home.join("sssm").join("sssm.db"));
    let sidecar_explicit = args.sidecar.is_some();
    let sidecar_path = args.sidecar.clone().unwrap_or_else(|| sidecar_name(&db_path));
    let config_explicit = args.config.is_some();
    let config_path = args
        .config
        .clone()
        .unwrap_or_else(|| home.join("config.yaml"));

    let db = check_db(&db_path);
    let sidecar = check_sidecar(&sidecar_path, &db_path, sidecar_explicit, args.strict);
    let config = check_config(&config_path, config_explicit);

    let db_ok = db["ok"].as_bool().unwrap_or(false);
    let sidecar_ok = sidecar["ok"].as_bool().unwrap_or(false);
    let config_ok = config["ok"].as_bool().unwrap_or(false);
    let ok = db_ok && sidecar_ok && config_ok;

    let report = json!({
        "ok": ok,
        "db": db,
        "sidecar": sidecar,
        "config": config,
        "checks": {
            "db": db_ok,
            "sidecar": sidecar_ok,
            "config": config_ok,
        },
    });

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!("hermes-state-check: {}", if ok { "OK" } else { "FAILED" });
        println!(
            "  db      [{}] {}",
            if db_ok { "ok" } else { "FAIL" },
            db_path.display()
        );
        if let Some(err) = report["db"]["error"].as_str() {
            println!("           error: {err}");
        }
        for item in report["db"]["integrity_check"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>())
            .unwrap_or_default()
        {
            if item != "ok" {
                println!("           integrity: {item}");
            }
        }
        let sidecar_status = sidecar["status"].as_str().unwrap_or("unknown");
        println!(
            "  sidecar [{}] {} ({})",
            if sidecar["skipped"].as_bool().unwrap_or(false) {
                "skip"
            } else if sidecar_ok {
                "ok"
            } else {
                "FAIL"
            },
            sidecar_path.display(),
            sidecar_status
        );
        if let Some(err) = report["sidecar"]["error"].as_str() {
            println!("           error: {err}");
        }
        for item in report["sidecar"]["warnings"]
            .as_array()
            .cloned()
            .unwrap_or_default()
        {
            println!("           warning: {item}");
        }
        for item in report["sidecar"]["mismatches"]
            .as_array()
            .cloned()
            .unwrap_or_default()
        {
            println!("           mismatch: {item}");
        }
        println!(
            "  config  [{}] {}",
            if config["skipped"].as_bool().unwrap_or(false) {
                "skip"
            } else if config_ok {
                "ok"
            } else {
                "FAIL"
            },
            config_path.display()
        );
        for item in report["config"]["errors"]
            .as_array()
            .cloned()
            .unwrap_or_default()
        {
            println!("           error: {item}");
        }
        for item in report["config"]["warnings"]
            .as_array()
            .cloned()
            .unwrap_or_default()
        {
            println!("           warning: {item}");
        }
    }

    std::process::exit(if ok { 0 } else { 1 });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::params;
    use sssmctl::codec::{self, Encoded};

    fn create_db(path: &Path) -> Connection {
        let conn = Connection::open(path).unwrap();
        conn.execute_batch(
            "PRAGMA journal_mode = DELETE;
             CREATE TABLE sssm_tasks (
                 task_id TEXT PRIMARY KEY,
                 current_version INTEGER NOT NULL DEFAULT 0,
                 checkpoint_version INTEGER NOT NULL DEFAULT 0
             );
             CREATE TABLE sssm_versions (
                 task_id TEXT NOT NULL,
                 version INTEGER NOT NULL,
                 parent_hash TEXT,
                 payload BLOB NOT NULL,
                 payload_hash TEXT NOT NULL,
                 quarantined INTEGER NOT NULL DEFAULT 0,
                 kind TEXT NOT NULL DEFAULT 'turn',
                 PRIMARY KEY (task_id, version)
             );",
        )
        .unwrap();
        conn
    }

    fn insert_version(
        conn: &Connection,
        task_id: &str,
        version: i64,
        parent: Option<&str>,
        value: &Value,
    ) -> String {
        let text = serde_json::to_string(value).unwrap();
        let hash = sssmctl::canonical::payload_hash(value).unwrap();
        match codec::encode(&text) {
            Encoded::Text(text) => conn
                .execute(
                    "INSERT INTO sssm_versions (task_id, version, parent_hash, payload, payload_hash) \
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![task_id, version, parent, text, hash],
                )
                .unwrap(),
            Encoded::Blob(blob) => conn
                .execute(
                    "INSERT INTO sssm_versions (task_id, version, parent_hash, payload, payload_hash) \
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![task_id, version, parent, blob, hash],
                )
                .unwrap(),
        };
        hash
    }

    /// Two-version valid chain for `task-one`; returns the v1 hash.
    fn seed(path: &Path) -> String {
        let conn = create_db(path);
        conn.execute(
            "INSERT INTO sssm_tasks (task_id, current_version, checkpoint_version) VALUES ('task-one', 2, 0)",
            [],
        )
        .unwrap();
        let hash1 = insert_version(&conn, "task-one", 1, None, &json!({"version": 1, "objective": "t"}));
        insert_version(
            &conn,
            "task-one",
            2,
            Some(&hash1),
            &json!({"version": 2, "objective": "t", "claims": []}),
        );
        hash1
    }

    fn write_sidecar(path: &Path, value: Value) {
        fs::write(path, serde_json::to_string(&value).unwrap()).unwrap();
    }

    #[test]
    fn sidecar_fresh_head_passes() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        seed(&db);
        let conn = Connection::open(&db).unwrap();
        let (version, hash): (i64, String) = conn
            .query_row(
                "SELECT version, payload_hash FROM sssm_versions WHERE task_id='task-one' ORDER BY version DESC LIMIT 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        drop(conn);
        let sidecar = dir.path().join("sssm.db.chain.json");
        write_sidecar(&sidecar, json!({"tasks": {"task-one": {"version": version, "hash": hash}}}));

        let report = check_sidecar(&sidecar, &db, true, false);
        assert_eq!(report["ok"], json!(true));
        assert_eq!(report["status"], json!("fresh"));
    }

    #[test]
    fn sidecar_older_valid_chain_is_stale_warning() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        let hash1 = seed(&db);
        let sidecar = dir.path().join("sssm.db.chain.json");
        write_sidecar(&sidecar, json!({"tasks": {"task-one": {"version": 1, "hash": hash1}}}));

        let report = check_sidecar(&sidecar, &db, true, false);
        assert_eq!(report["ok"], json!(true), "{report}");
        assert_eq!(report["status"], json!("stale"));
        assert_eq!(report["warnings"].as_array().unwrap().len(), 1);

        let strict = check_sidecar(&sidecar, &db, true, true);
        assert_eq!(strict["ok"], json!(false));
        assert_eq!(strict["status"], json!("stale"));
    }

    #[test]
    fn sidecar_same_version_hash_mismatch_fails() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        seed(&db);
        let sidecar = dir.path().join("sssm.db.chain.json");
        write_sidecar(&sidecar, json!({"tasks": {"task-one": {"version": 2, "hash": "wrong"}}}));

        let report = check_sidecar(&sidecar, &db, true, false);
        assert_eq!(report["ok"], json!(false));
        assert_eq!(report["status"], json!("mismatch"));
    }

    #[test]
    fn sidecar_broken_chain_is_not_stale() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        let hash1 = seed(&db);
        let sidecar = dir.path().join("sssm.db.chain.json");
        write_sidecar(&sidecar, json!({"tasks": {"task-one": {"version": 1, "hash": hash1}}}));
        {
            let conn = Connection::open(&db).unwrap();
            conn.execute(
                "UPDATE sssm_versions SET payload = ?1 WHERE task_id='task-one' AND version=2",
                params!["{\"tampered\":true}"],
            )
            .unwrap();
        }

        let report = check_sidecar(&sidecar, &db, true, false);
        assert_eq!(report["ok"], json!(false));
        assert_eq!(report["status"], json!("mismatch"));
    }
}
