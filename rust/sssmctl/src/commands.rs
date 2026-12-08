//! Read-only verification and explicitly gated maintenance commands.

use crate::canonical;
use crate::codec::{self, Encoded, Stored};
use rusqlite::{params, Connection, OpenFlags};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const SCHEMA_VERSION: i64 = 2;
const DEFAULT_SIDECAR_SUFFIX: &str = ".chain.json";

#[derive(Debug, Clone)]
pub struct VerifyOptions {
    pub db: PathBuf,
    pub sidecar: Option<PathBuf>,
    pub json: bool,
    pub strict: bool,
}

#[derive(Debug, Clone)]
pub struct SidecarRefreshOptions {
    pub db: PathBuf,
    pub sidecar: PathBuf,
    pub apply: bool,
    pub json: bool,
}

/// Chain verdict for one task, exposed so `hermes-state-check` can decide
/// whether an older sidecar head is a safe (stale) warning or a failure.
#[derive(Debug, Clone)]
pub struct ChainTask {
    pub task_id: String,
    pub ok: bool,
    pub head_version: i64,
    pub head_hash: Option<String>,
    pub broken_at: Option<i64>,
    pub hashes: HashMap<i64, String>,
}

#[derive(Debug, Clone)]
pub struct RecompressOptions {
    pub db: PathBuf,
    pub apply: bool,
    pub json: bool,
}

#[derive(Debug, Clone)]
pub struct PruneOptions {
    pub db: PathBuf,
    pub keep: i64,
    pub apply: bool,
    pub json: bool,
}

#[derive(Debug, Default, Clone)]
pub struct RecompressStats {
    pub rows: u64,
    pub candidates: u64,
    pub rewritten: u64,
    pub bytes_before: u64,
    pub bytes_after: u64,
}

impl RecompressStats {
    pub fn bytes_saved(&self) -> u64 {
        self.bytes_before.saturating_sub(self.bytes_after)
    }
}

#[derive(Debug, Clone)]
pub struct PruneTask {
    pub task_id: String,
    pub current_version: i64,
    pub checkpoint_version: i64,
    pub threshold: Option<i64>,
    pub candidates: u64,
    pub deleted: u64,
}

#[derive(Debug, Default, Clone)]
pub struct PruneStats {
    pub keep: i64,
    pub tasks: Vec<PruneTask>,
}

impl PruneStats {
    pub fn candidates(&self) -> u64 {
        self.tasks.iter().map(|t| t.candidates).sum()
    }
    pub fn deleted(&self) -> u64 {
        self.tasks.iter().map(|t| t.deleted).sum()
    }
}

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

fn sqlite_err(context: &str, err: rusqlite::Error) -> String {
    format!("{context}: {err}")
}

fn open_read_only(db: &Path) -> Result<Connection, String> {
    if !db.exists() {
        return Err(format!("database not found: {}", db.display()));
    }
    Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| format!("open {} read-only: {e}", db.display()))
}

fn sibling(db: &Path, suffix: &str) -> PathBuf {
    let mut text = db.as_os_str().to_os_string();
    text.push(suffix);
    PathBuf::from(text)
}

/// Open read-write and take an exclusive lock immediately. Refuses when the
/// WAL/SHM side files exist or another connection holds the database.
fn open_exclusive(db: &Path) -> Result<Connection, String> {
    if !db.exists() {
        return Err(format!("database not found: {}", db.display()));
    }
    for suffix in ["-wal", "-shm"] {
        let side = sibling(db, suffix);
        if side.exists() {
            return Err(format!(
                "refusing to write: {} exists; the database may be in use. \
                 Stop Hermes/gateway and retry on a closed copy.",
                side.display()
            ));
        }
    }
    let conn = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_WRITE)
        .map_err(|e| format!("open {} read-write: {e}", db.display()))?;
    conn.busy_timeout(Duration::from_millis(0))
        .map_err(|e| format!("set busy timeout: {e}"))?;
    conn.execute_batch("BEGIN EXCLUSIVE").map_err(|e| {
        format!(
            "refusing to write: could not take an exclusive lock ({e}). \
             Close any process using {} and retry.",
            db.display()
        )
    })?;
    Ok(conn)
}

fn table_exists(conn: &Connection, table: &str) -> Result<bool, String> {
    let count: i64 = conn
        .query_row(
            "SELECT count(*) FROM sqlite_master WHERE type IN ('table','view') AND name = ?1",
            params![table],
            |row| row.get(0),
        )
        .map_err(|e| sqlite_err("inspect sqlite_master", e))?;
    Ok(count > 0)
}

fn require_schema(conn: &Connection) -> Result<(), String> {
    for table in ["sssm_tasks", "sssm_versions"] {
        if !table_exists(conn, table)? {
            return Err(format!(
                "not an SSSM database (missing table {table}) — expected schema v{SCHEMA_VERSION}"
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// verify
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct VersionRow {
    version: i64,
    parent_hash: Option<String>,
    payload: Stored,
    payload_hash: String,
    quarantined: i64,
}

#[derive(Debug, Clone)]
struct TaskReport {
    task_id: String,
    ok: bool,
    versions: usize,
    current_version: i64,
    max_version: i64,
    head_version: i64,
    head_hash: Option<String>,
    broken_at: Option<i64>,
    quarantined: Vec<i64>,
    issues: Vec<String>,
    notes: Vec<String>,
}

/// Verify database integrity + every task's hash chain. Returns `(ok, report)`.
pub fn verify(opts: &VerifyOptions) -> Result<(bool, Value), String> {
    let conn = open_read_only(&opts.db)?;
    require_schema(&conn)?;

    let integrity: Vec<String> = {
        let mut stmt = conn
            .prepare("PRAGMA integrity_check")
            .map_err(|e| sqlite_err("prepare PRAGMA integrity_check", e))?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(|e| sqlite_err("run PRAGMA integrity_check", e))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| sqlite_err("read PRAGMA integrity_check", e))?
    };
    let mut fk_violations: Vec<Value> = Vec::new();
    {
        let mut stmt = conn
            .prepare("PRAGMA foreign_key_check")
            .map_err(|e| sqlite_err("prepare PRAGMA foreign_key_check", e))?;
        let mut rows = stmt
            .query([])
            .map_err(|e| sqlite_err("run PRAGMA foreign_key_check", e))?;
        while let Some(row) = rows.next().map_err(|e| sqlite_err("read foreign_key_check", e))? {
            let table: String = row.get(0).unwrap_or_default();
            let rowid: Option<i64> = row.get(1).ok();
            let parent: String = row.get(2).unwrap_or_default();
            fk_violations.push(json!({"table": table, "rowid": rowid, "parent": parent}));
        }
    }
    let integrity_ok = integrity == vec!["ok".to_string()] && fk_violations.is_empty();

    let scans = scan_tasks(&conn)?;
    let heads: HashMap<String, (i64, Option<String>)> = scans
        .iter()
        .map(|scan| {
            (
                scan.report.task_id.clone(),
                (scan.report.head_version, scan.report.head_hash.clone()),
            )
        })
        .collect();
    let chain_ok: HashSet<String> = scans
        .iter()
        .filter(|scan| scan.report.ok)
        .map(|scan| scan.report.task_id.clone())
        .collect();
    let hashes: HashMap<String, HashMap<i64, String>> = scans
        .iter()
        .map(|scan| (scan.report.task_id.clone(), scan.hashes.clone()))
        .collect();
    let reports: Vec<TaskReport> = scans.into_iter().map(|scan| scan.report).collect();

    let mut sidecar_report = json!(null);
    let mut sidecar_ok = true;
    if let Some(path) = &opts.sidecar {
        match verify_sidecar(path, &heads, &chain_ok, &hashes, opts.strict) {
            Ok((ok, report)) => {
                sidecar_ok = ok;
                sidecar_report = report;
            }
            Err(err) => {
                sidecar_ok = false;
                sidecar_report = json!({
                    "path": path.display().to_string(),
                    "ok": false,
                    "status": "mismatch",
                    "mismatches": [],
                    "warnings": [],
                    "error": err,
                });
            }
        }
    }

    let tasks_ok = reports.iter().all(|report| report.ok);
    let ok = integrity_ok && tasks_ok && sidecar_ok;
    let report = json!({
        "ok": ok,
        "db": opts.db.display().to_string(),
        "schema_version": SCHEMA_VERSION,
        "sqlite_ok": integrity_ok,
        "integrity_check": integrity,
        "foreign_key_violations": fk_violations,
        "tasks": reports.iter().map(|report| json!({
            "task_id": report.task_id,
            "ok": report.ok,
            "versions": report.versions,
            "current_version": report.current_version,
            "max_version": report.max_version,
            "head_version": report.head_version,
            "head_hash": report.head_hash,
            "broken_at": report.broken_at,
            "quarantined": report.quarantined,
            "issues": report.issues,
            "notes": report.notes,
        })).collect::<Vec<_>>(),
        "sidecar": sidecar_report,
    });

    if opts.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_else(|_| report.to_string())
        );
    } else {
        println!("SSSM verify: {}", if ok { "OK" } else { "FAILED" });
        println!(
            "  sqlite integrity: {} ({} foreign-key violation(s))",
            if integrity_ok { "ok" } else { "FAILED" },
            fk_violations.len()
        );
        for report in &reports {
            println!(
                "  [{}] {} v{} ({} version(s)){}",
                if report.ok { "ok" } else { "FAIL" },
                report.task_id,
                report.current_version,
                report.versions,
                match report.broken_at {
                    Some(version) => format!(" broken_at=v{version}"),
                    None => String::new(),
                }
            );
            for issue in &report.issues {
                println!("       ! {issue}");
            }
            for note in &report.notes {
                println!("       - {note}");
            }
        }
        if opts.sidecar.is_some() {
            let status = sidecar_report
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or(if sidecar_ok { "fresh" } else { "mismatch" });
            println!(
                "  sidecar: {} ({status})",
                if sidecar_ok { "ok" } else { "MISMATCH" }
            );
            if let Some(warnings) = sidecar_report.get("warnings").and_then(Value::as_array) {
                for warning in warnings {
                    println!("       warning: {warning}");
                }
            }
            if let Some(mismatches) = sidecar_report.get("mismatches").and_then(Value::as_array) {
                for mismatch in mismatches {
                    println!("       ! {mismatch}");
                }
            }
            if let Some(error) = sidecar_report.get("error").and_then(Value::as_str) {
                println!("       ! {error}");
            }
        }
    }

    Ok((ok, report))
}

fn short_hash(hash: &str) -> String {
    hash.chars().take(12).collect()
}

fn value_as_hash(value: Option<&Value>) -> Option<String> {
    match value {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(other) => Some(other.to_string()),
    }
}

struct TaskScan {
    report: TaskReport,
    hashes: HashMap<i64, String>,
}

/// Walk every task's chain fully and return per-task reports plus the
/// `version -> payload_hash` map used to validate stale sidecar heads.
fn scan_tasks(conn: &Connection) -> Result<Vec<TaskScan>, String> {
    let mut stmt = conn
        .prepare("SELECT task_id, current_version, checkpoint_version FROM sssm_tasks ORDER BY task_id")
        .map_err(|e| sqlite_err("prepare task scan", e))?;
    let tasks: Vec<(String, i64, i64)> = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })
        .map_err(|e| sqlite_err("run task scan", e))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| sqlite_err("read task scan", e))?;
    drop(stmt);

    let mut scans: Vec<TaskScan> = Vec::new();
    for (task_id, current_version, _checkpoint) in &tasks {
        let rows = {
            let mut stmt = conn
                .prepare(
                    "SELECT version, parent_hash, payload, payload_hash, quarantined \
                     FROM sssm_versions WHERE task_id = ?1 ORDER BY version ASC",
                )
                .map_err(|e| sqlite_err("prepare version scan", e))?;
            let mapped = stmt
                .query_map(params![task_id], |row| {
                    Ok(VersionRow {
                        version: row.get(0)?,
                        parent_hash: row.get(1)?,
                        payload: Stored::from_value_ref(row.get_ref(2)?),
                        payload_hash: row.get(3)?,
                        quarantined: row.get(4)?,
                    })
                })
                .map_err(|e| sqlite_err("run version scan", e))?;
            mapped
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| sqlite_err("read version scan", e))?
        };

        let all_versions: Vec<i64> = rows.iter().map(|r| r.version).collect();
        let first_version = all_versions.first().copied();
        let max_version = all_versions.last().copied().unwrap_or(0);
        let gapless = match first_version {
            None => true,
            Some(first) => {
                all_versions.len() as i64 == max_version - first + 1
                    && all_versions
                        .iter()
                        .enumerate()
                        .all(|(index, version)| *version == first + index as i64)
            }
        };

        let mut issues = Vec::new();
        let mut notes = Vec::new();
        let mut quarantined = Vec::new();
        let mut hashes: HashMap<i64, String> = HashMap::new();
        let mut prev_hash: Option<String> = None;
        let mut broken_at: Option<i64> = None;
        let mut head_version = 0i64;
        let mut head_hash: Option<String> = None;

        for row in &rows {
            hashes.insert(row.version, row.payload_hash.clone());
            if row.quarantined != 0 {
                quarantined.push(row.version);
                continue;
            }
            let decoded = match row.payload.decode() {
                Ok(text) => text,
                Err(err) => {
                    issues.push(format!("v{}: payload does not decode ({err})", row.version));
                    broken_at.get_or_insert(row.version);
                    prev_hash = Some(row.payload_hash.clone());
                    head_version = row.version;
                    head_hash = Some(row.payload_hash.clone());
                    continue;
                }
            };
            let recomputed = serde_json::from_str::<Value>(&decoded)
                .map_err(|err| err.to_string())
                .and_then(|value| canonical::payload_hash(&value));
            match recomputed {
                Ok(hash) => {
                    if hash != row.payload_hash {
                        issues.push(format!(
                            "v{}: payload_hash mismatch (stored {})",
                            row.version,
                            short_hash(&row.payload_hash)
                        ));
                        broken_at.get_or_insert(row.version);
                    }
                }
                Err(err) => {
                    issues.push(format!("v{}: payload does not parse ({err})", row.version));
                    broken_at.get_or_insert(row.version);
                }
            }
            if row.version == 1 && row.parent_hash.as_deref().unwrap_or("").is_empty() == false {
                issues.push("v1: parent_hash must be empty".to_string());
                broken_at.get_or_insert(row.version);
            }
            if let Some(previous) = &prev_hash {
                if row.parent_hash.as_deref() != Some(previous.as_str()) {
                    issues.push(format!(
                        "v{}: parent_hash does not match v{}",
                        row.version,
                        row.version - 1
                    ));
                    broken_at.get_or_insert(row.version);
                }
            }
            prev_hash = Some(row.payload_hash.clone());
            head_version = row.version;
            head_hash = Some(row.payload_hash.clone());
        }

        if let Some(first) = first_version {
            if first > 1 && gapless {
                notes.push("pruned_prefix".to_string());
            }
        }
        if !gapless {
            issues.push("version gap inside surviving history".to_string());
        }
        if *current_version != max_version {
            issues.push(format!(
                "tasks.current_version={current_version} but newest version is {max_version}"
            ));
        }
        if !quarantined.is_empty() {
            notes.push(format!("quarantined={quarantined:?}"));
        }

        let ok = broken_at.is_none() && gapless && *current_version == max_version;
        scans.push(TaskScan {
            report: TaskReport {
                task_id: task_id.clone(),
                ok,
                versions: rows.len(),
                current_version: *current_version,
                max_version,
                head_version,
                head_hash,
                broken_at,
                quarantined,
                issues,
                notes,
            },
            hashes,
        });
    }
    Ok(scans)
}

/// Public chain scan used by `hermes-state-check` to decide whether an older
/// sidecar head is merely stale (safe) or untrustworthy.
pub fn verify_all_chains(conn: &Connection) -> Result<Vec<ChainTask>, String> {
    Ok(scan_tasks(conn)?
        .into_iter()
        .map(|scan| ChainTask {
            task_id: scan.report.task_id,
            ok: scan.report.ok,
            head_version: scan.report.head_version,
            head_hash: scan.report.head_hash,
            broken_at: scan.report.broken_at,
            hashes: scan.hashes,
        })
        .collect())
}

fn verify_sidecar(
    path: &Path,
    heads: &HashMap<String, (i64, Option<String>)>,
    chain_ok: &HashSet<String>,
    hashes: &HashMap<String, HashMap<i64, String>>,
    strict: bool,
) -> Result<(bool, Value), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let parsed: Value = serde_json::from_str(&text)
        .map_err(|e| format!("parse {}: {e}", path.display()))?;
    let tasks = parsed.get("tasks").and_then(Value::as_object);
    let Some(tasks) = tasks else {
        return Ok((
            false,
            json!({
                "path": path.display().to_string(),
                "ok": false,
                "status": "mismatch",
                "strict": strict,
                "error": "sidecar has no \"tasks\" object",
                "mismatches": [],
                "warnings": [],
            }),
        ));
    };

    let mut mismatches: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut task_reports: Vec<Value> = Vec::new();
    let mut any_stale = false;

    for (task_id, entry) in tasks {
        let Some((actual_version, actual_hash)) = heads.get(task_id) else {
            mismatches.push(format!("{task_id}: recorded in sidecar but not present in database"));
            task_reports.push(json!({
                "task_id": task_id,
                "status": "mismatch",
                "reason": "not in database",
            }));
            continue;
        };
        let recorded_version = entry
            .get("version")
            .and_then(Value::as_i64)
            .or_else(|| entry.get("version").and_then(Value::as_u64).map(|v| v as i64));
        let recorded_hash = value_as_hash(entry.get("hash"));
        let Some(recorded_version) = recorded_version else {
            mismatches.push(format!("{task_id}: missing or non-integer sidecar version"));
            task_reports.push(json!({
                "task_id": task_id,
                "status": "mismatch",
                "reason": "missing version",
            }));
            continue;
        };

        if recorded_version < *actual_version {
            if !chain_ok.contains(task_id) {
                mismatches.push(format!(
                    "{task_id}: sidecar version {recorded_version} is older than database head \
                     {actual_version}, but the hash chain does not verify"
                ));
                task_reports.push(json!({
                    "task_id": task_id,
                    "status": "mismatch",
                    "reason": "stale_unverified_chain",
                    "sidecar_version": recorded_version,
                    "db_version": actual_version,
                }));
                continue;
            }
            if let (Some(stale_hash), Some(version_hashes)) = (&recorded_hash, hashes.get(task_id)) {
                if let Some(expected) = version_hashes.get(&recorded_version) {
                    if expected != stale_hash {
                        mismatches.push(format!(
                            "{task_id}: sidecar hash for v{recorded_version} does not match the database"
                        ));
                        task_reports.push(json!({
                            "task_id": task_id,
                            "status": "mismatch",
                            "reason": "stale_hash_mismatch",
                            "sidecar_version": recorded_version,
                            "db_version": actual_version,
                        }));
                        continue;
                    }
                }
            }
            any_stale = true;
            warnings.push(format!(
                "{task_id}: sidecar is stale (v{recorded_version} < database head v{actual_version}); \
                 the chain verifies — run `sssmctl sidecar-refresh` to update it"
            ));
            task_reports.push(json!({
                "task_id": task_id,
                "status": "stale",
                "sidecar_version": recorded_version,
                "db_version": actual_version,
                "sidecar_hash": recorded_hash,
                "db_hash": actual_hash,
            }));
            continue;
        }

        let mut mismatch = false;
        if recorded_version != *actual_version {
            mismatches.push(format!(
                "{task_id}: sidecar version {recorded_version} is newer than database head {actual_version}"
            ));
            mismatch = true;
        }
        if recorded_hash.as_deref() != actual_hash.as_deref() {
            mismatches.push(format!(
                "{task_id}: sidecar hash {:?} != database head {:?}",
                recorded_hash, actual_hash
            ));
            mismatch = true;
        }
        task_reports.push(json!({
            "task_id": task_id,
            "status": if mismatch { "mismatch" } else { "fresh" },
            "sidecar_version": recorded_version,
            "db_version": actual_version,
        }));
    }

    let status = if !mismatches.is_empty() {
        "mismatch"
    } else if any_stale {
        "stale"
    } else {
        "fresh"
    };
    let ok = mismatches.is_empty() && !(strict && any_stale);
    Ok((
        ok,
        json!({
            "path": path.display().to_string(),
            "ok": ok,
            "status": status,
            "strict": strict,
            "mismatches": mismatches,
            "warnings": warnings,
            "tasks": task_reports,
        }),
    ))
}

// ---------------------------------------------------------------------------
// recompress
// ---------------------------------------------------------------------------

pub fn recompress(opts: &RecompressOptions) -> Result<RecompressStats, String> {
    let conn = if opts.apply {
        open_exclusive(&opts.db)?
    } else {
        open_read_only(&opts.db)?
    };
    require_schema(&conn)?;

    let keys: Vec<(String, i64)> = {
        let mut stmt = conn
            .prepare("SELECT task_id, version FROM sssm_versions ORDER BY task_id, version")
            .map_err(|e| sqlite_err("prepare payload scan", e))?;
        let rows = stmt
            .query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)))
            .map_err(|e| sqlite_err("run payload scan", e))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| sqlite_err("read payload scan", e))?
    };

    let mut stats = RecompressStats::default();
    for (task_id, version) in &keys {
        let stored: Stored = conn
            .query_row(
                "SELECT payload FROM sssm_versions WHERE task_id = ?1 AND version = ?2",
                params![task_id, version],
                |row| Ok(Stored::from_value_ref(row.get_ref(0)?)),
            )
            .map_err(|e| sqlite_err("read payload", e))?;
        let decoded = stored
            .decode()
            .map_err(|e| format!("{task_id} v{version}: {e}"))?;
        let encoded = codec::encode(&decoded);
        let before = stored.stat_len(&decoded) as u64;
        let after = encoded.stat_len() as u64;
        stats.rows += 1;
        stats.bytes_before += before;
        stats.bytes_after += after;
        if after < before {
            stats.candidates += 1;
            if opts.apply {
                let changed = match &encoded {
                    Encoded::Text(text) => conn.execute(
                        "UPDATE sssm_versions SET payload = ?1 WHERE task_id = ?2 AND version = ?3",
                        params![text, task_id, version],
                    ),
                    Encoded::Blob(blob) => conn.execute(
                        "UPDATE sssm_versions SET payload = ?1 WHERE task_id = ?2 AND version = ?3",
                        params![blob, task_id, version],
                    ),
                }
                .map_err(|e| sqlite_err("rewrite payload", e))?;
                stats.rewritten += changed as u64;
            }
        }
    }

    if opts.apply {
        conn.execute_batch("COMMIT")
            .map_err(|e| sqlite_err("commit recompression", e))?;
    }

    if opts.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "db": opts.db.display().to_string(),
                "apply": opts.apply,
                "rows": stats.rows,
                "candidates": stats.candidates,
                "rewritten": stats.rewritten,
                "bytes_before": stats.bytes_before,
                "bytes_after": stats.bytes_after,
                "bytes_saved": stats.bytes_saved(),
            }))
            .unwrap_or_default()
        );
    } else {
        println!(
            "recompress {}: {} row(s), {} candidate(s), {} bytes -> {} bytes ({} saved)",
            if opts.apply { "applied" } else { "dry-run" },
            stats.rows,
            stats.candidates,
            stats.bytes_before,
            stats.bytes_after,
            stats.bytes_saved()
        );
        if opts.apply {
            println!("  rewritten rows: {}", stats.rewritten);
        } else {
            println!("  no changes written; re-run with --apply on a closed copy");
        }
    }
    Ok(stats)
}

// ---------------------------------------------------------------------------
// prune
// ---------------------------------------------------------------------------

pub fn prune(opts: &PruneOptions) -> Result<PruneStats, String> {
    let keep = opts.keep.max(50);
    let conn = if opts.apply {
        open_exclusive(&opts.db)?
    } else {
        open_read_only(&opts.db)?
    };
    require_schema(&conn)?;

    let tasks: Vec<(String, i64, i64)> = {
        let mut stmt = conn
            .prepare("SELECT task_id, current_version, checkpoint_version FROM sssm_tasks ORDER BY task_id")
            .map_err(|e| sqlite_err("prepare task scan", e))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })
            .map_err(|e| sqlite_err("run task scan", e))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| sqlite_err("read task scan", e))?
    };

    let mut stats = PruneStats {
        keep,
        tasks: Vec::new(),
    };
    for (task_id, current, checkpoint) in &tasks {
        let threshold = current - keep;
        if threshold < 1 {
            stats.tasks.push(PruneTask {
                task_id: task_id.clone(),
                current_version: *current,
                checkpoint_version: *checkpoint,
                threshold: None,
                candidates: 0,
                deleted: 0,
            });
            continue;
        }
        let candidates: i64 = conn
            .query_row(
                "SELECT count(*) FROM sssm_versions \
                 WHERE task_id = ?1 AND version <= ?2 AND version <> ?3 AND version <> ?4 \
                   AND quarantined = 0",
                params![task_id, threshold, current, checkpoint],
                |row| row.get(0),
            )
            .map_err(|e| sqlite_err("count prunable versions", e))?;
        let mut deleted = 0i64;
        if opts.apply && candidates > 0 {
            deleted = conn
                .execute(
                    "DELETE FROM sssm_versions \
                     WHERE task_id = ?1 AND version <= ?2 AND version <> ?3 AND version <> ?4 \
                       AND quarantined = 0",
                    params![task_id, threshold, current, checkpoint],
                )
                .map_err(|e| sqlite_err("delete pruned versions", e))?
                as i64;
        }
        stats.tasks.push(PruneTask {
            task_id: task_id.clone(),
            current_version: *current,
            checkpoint_version: *checkpoint,
            threshold: Some(threshold),
            candidates: candidates as u64,
            deleted: deleted as u64,
        });
    }

    if opts.apply {
        conn.execute_batch("COMMIT")
            .map_err(|e| sqlite_err("commit prune", e))?;
    }

    if opts.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "db": opts.db.display().to_string(),
                "apply": opts.apply,
                "keep_requested": opts.keep,
                "keep_effective": stats.keep,
                "candidates": stats.candidates(),
                "deleted": stats.deleted(),
                "tasks": stats.tasks.iter().map(|task| json!({
                    "task_id": task.task_id,
                    "current_version": task.current_version,
                    "checkpoint_version": task.checkpoint_version,
                    "threshold": task.threshold,
                    "candidates": task.candidates,
                    "deleted": task.deleted,
                })).collect::<Vec<_>>(),
            }))
            .unwrap_or_default()
        );
    } else {
        println!(
            "prune {}: keep={} (effective {}), {} candidate(s), {} deleted",
            if opts.apply { "applied" } else { "dry-run" },
            opts.keep,
            stats.keep,
            stats.candidates(),
            stats.deleted()
        );
        for task in &stats.tasks {
            if task.candidates > 0 || task.threshold.is_none() {
                println!(
                    "  {} current=v{} checkpoint=v{} threshold={} candidates={} deleted={}",
                    task.task_id,
                    task.current_version,
                    task.checkpoint_version,
                    task.threshold
                        .map(|value| value.to_string())
                        .unwrap_or_else(|| "-".to_string()),
                    task.candidates,
                    task.deleted
                );
            }
        }
        if !opts.apply {
            println!("  no changes written; re-run with --apply on a closed copy");
        }
    }
    Ok(stats)
}

// ---------------------------------------------------------------------------
// sidecar-refresh
// ---------------------------------------------------------------------------

fn now_millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

fn now_nanos() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0)
}

/// Write `value` as JSON to `path` via a temp file in the same directory, then
/// flush + fsync + rename. Mirrors `integrity._sidecar_write`'s atomicity.
fn write_sidecar_atomic(path: &Path, value: &Value) -> Result<(), String> {
    use std::io::Write;
    let text = serde_json::to_string(value).map_err(|e| format!("serialize sidecar: {e}"))?;
    let directory = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("sidecar");
    let tmp = directory.join(format!(".{file_name}.{}.{}.tmp", std::process::id(), now_nanos()));
    {
        let mut file =
            fs::File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        file.write_all(text.as_bytes())
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        file.flush()
            .map_err(|e| format!("flush {}: {e}", tmp.display()))?;
        file.sync_all()
            .map_err(|e| format!("fsync {}: {e}", tmp.display()))?;
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "rename {} -> {}: {err}",
            tmp.display(),
            path.display()
        ));
    }
    Ok(())
}

/// Rebuild a sidecar from the verified database heads.
///
/// Dry-run by default. Every task's full chain is verified first; any broken
/// chain aborts before a write. `--apply` backs up the existing sidecar to
/// `<sidecar>.bak-<timestamp>`, then atomically rewrites it while preserving
/// top-level and per-task keys this tool does not own (`stamp`, etc.).
pub fn sidecar_refresh(opts: &SidecarRefreshOptions) -> Result<Value, String> {
    let conn = if opts.apply {
        open_exclusive(&opts.db)?
    } else {
        open_read_only(&opts.db)?
    };
    require_schema(&conn)?;

    let scans = scan_tasks(&conn)?;
    let broken: Vec<String> = scans
        .iter()
        .filter(|scan| !scan.report.ok)
        .map(|scan| match scan.report.broken_at {
            Some(version) => format!("{} (broken_at=v{version})", scan.report.task_id),
            None => format!("{} (inconsistent)", scan.report.task_id),
        })
        .collect();
    if !broken.is_empty() {
        return Err(format!(
            "refusing to refresh sidecar: full hash chain does not verify for {}",
            broken.join(", ")
        ));
    }

    let existing_exists = opts.sidecar.exists();
    let mut root: Map<String, Value> = if existing_exists {
        let text = fs::read_to_string(&opts.sidecar)
            .map_err(|e| format!("read {}: {e}", opts.sidecar.display()))?;
        let parsed: Value = serde_json::from_str(&text)
            .map_err(|e| format!("parse {}: {e}", opts.sidecar.display()))?;
        match parsed {
            Value::Object(map) => map,
            _ => {
                return Err(format!(
                    "refusing to refresh: {} is not a JSON object",
                    opts.sidecar.display()
                ))
            }
        }
    } else {
        Map::new()
    };

    let mut tasks = match root.remove("tasks") {
        Some(Value::Object(map)) => map,
        Some(_) => {
            return Err(format!(
                "refusing to refresh: {} has a non-object \"tasks\" field",
                opts.sidecar.display()
            ))
        }
        None => Map::new(),
    };

    let mut changes: Vec<Value> = Vec::new();
    for scan in &scans {
        let task_id = &scan.report.task_id;
        let mut entry = match tasks.get(task_id) {
            Some(Value::Object(map)) => map.clone(),
            _ => Map::new(),
        };
        let old_version = entry.get("version").and_then(Value::as_i64);
        let old_hash = value_as_hash(entry.get("hash"));
        entry.insert("version".to_string(), json!(scan.report.head_version));
        entry.insert(
            "hash".to_string(),
            match &scan.report.head_hash {
                Some(hash) => Value::String(hash.clone()),
                None => Value::Null,
            },
        );
        tasks.insert(task_id.clone(), Value::Object(entry));
        if old_version != Some(scan.report.head_version) || old_hash != scan.report.head_hash {
            changes.push(json!({
                "task_id": task_id,
                "old_version": old_version,
                "new_version": scan.report.head_version,
                "old_hash": old_hash,
                "new_hash": scan.report.head_hash,
            }));
        }
    }
    root.insert("tasks".to_string(), Value::Object(tasks));
    let new_value = Value::Object(root);

    let changed = !existing_exists || !changes.is_empty();
    let mut backup: Option<String> = None;

    if opts.apply && changed {
        if existing_exists {
            let backup_path = sibling(&opts.sidecar, &format!(".bak-{}", now_millis()));
            fs::copy(&opts.sidecar, &backup_path).map_err(|e| {
                format!(
                    "backup {} -> {}: {e}",
                    opts.sidecar.display(),
                    backup_path.display()
                )
            })?;
            backup = Some(backup_path.display().to_string());
        }
        write_sidecar_atomic(&opts.sidecar, &new_value)?;
    }

    let output = json!({
        "db": opts.db.display().to_string(),
        "sidecar": opts.sidecar.display().to_string(),
        "apply": opts.apply,
        "ok": true,
        "changed": changed,
        "written": opts.apply && changed,
        "backup": backup,
        "tasks": changes,
    });

    if opts.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&output).unwrap_or_else(|_| output.to_string())
        );
    } else if opts.apply {
        println!(
            "sidecar-refresh {}: {}",
            if changed { "applied" } else { "no-op" },
            opts.sidecar.display()
        );
        if let Some(path) = output.get("backup").and_then(Value::as_str) {
            println!("  backup: {path}");
        }
        for change in output.get("tasks").and_then(Value::as_array).into_iter().flatten() {
            println!(
                "  {} v{} -> v{}",
                change["task_id"], change["old_version"], change["new_version"]
            );
        }
    } else {
        println!("sidecar-refresh dry-run: {}", opts.sidecar.display());
        println!("  would change: {}", if changed { "yes" } else { "no" });
        for change in output.get("tasks").and_then(Value::as_array).into_iter().flatten() {
            println!(
                "  {} v{} -> v{}",
                change["task_id"], change["old_version"], change["new_version"]
            );
        }
        if changed {
            println!("  no changes written; re-run with --apply on a closed copy");
        }
    }
    Ok(output)
}

/// The conventional sidecar path next to a database (`<db>.chain.json`).
pub fn default_sidecar(db: &Path) -> PathBuf {
    sibling(db, DEFAULT_SIDECAR_SUFFIX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::MAGIC;
    use serde_json::json;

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
        quarantined: i64,
    ) -> String {
        let text = serde_json::to_string(value).unwrap();
        let hash = canonical::payload_hash(value).unwrap();
        let encoded = codec::encode(&text);
        match encoded {
            Encoded::Text(text) => conn
                .execute(
                    "INSERT INTO sssm_versions (task_id, version, parent_hash, payload, payload_hash, quarantined) \
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![task_id, version, parent, text, hash, quarantined],
                )
                .unwrap(),
            Encoded::Blob(blob) => conn
                .execute(
                    "INSERT INTO sssm_versions (task_id, version, parent_hash, payload, payload_hash, quarantined) \
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![task_id, version, parent, blob, hash, quarantined],
                )
                .unwrap(),
        };
        hash
    }

    fn seed_task(path: &Path) -> String {
        let conn = create_db(path);
        conn.execute(
            "INSERT INTO sssm_tasks (task_id, current_version, checkpoint_version) VALUES ('task-one', 2, 0)",
            [],
        )
        .unwrap();
        let hash1 = insert_version(&conn, "task-one", 1, None, &json!({"version": 1, "objective": "test"}), 0);
        insert_version(
            &conn,
            "task-one",
            2,
            Some(&hash1),
            &json!({"version": 2, "objective": "test", "claims": []}),
            0,
        );
        hash1
    }

    #[test]
    fn verify_accepts_valid_chain_and_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        seed_task(&db);
        let sidecar = default_sidecar(&db);
        let conn = Connection::open(&db).unwrap();
        let head: (i64, String) = conn
            .query_row(
                "SELECT version, payload_hash FROM sssm_versions WHERE task_id='task-one' ORDER BY version DESC LIMIT 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        drop(conn);
        fs::write(
            &sidecar,
            serde_json::to_string(&json!({"tasks": {"task-one": {"version": head.0, "hash": head.1}}})).unwrap(),
        )
        .unwrap();
        let (ok, report) = verify(&VerifyOptions {
            db,
            sidecar: Some(sidecar),
            json: false,
            strict: false,
        })
        .unwrap();
        assert!(ok, "{report}");
    }

    #[test]
    fn verify_detects_hash_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        seed_task(&db);
        let conn = Connection::open(&db).unwrap();
        conn.execute(
            "UPDATE sssm_versions SET payload = ?1 WHERE task_id='task-one' AND version=2",
            params!["{\"tampered\":true}"],
        )
        .unwrap();
        drop(conn);
        let (ok, report) = verify(&VerifyOptions {
            db,
            sidecar: None,
            json: false,
            strict: false,
        })
        .unwrap();
        assert!(!ok);
        assert_eq!(report["tasks"][0]["broken_at"], json!(2));
    }

    #[test]
    fn verify_detects_sidecar_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        seed_task(&db);
        let sidecar = default_sidecar(&db);
        fs::write(&sidecar, r#"{"tasks":{"task-one":{"version":1,"hash":"nope"}}}"#).unwrap();
        let (ok, report) = verify(&VerifyOptions {
            db,
            sidecar: Some(sidecar),
            json: false,
            strict: false,
        })
        .unwrap();
        assert!(!ok);
        assert_eq!(report["sidecar"]["ok"], json!(false));
    }

    #[test]
    fn recompress_is_dry_run_by_default_then_applies() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        let conn = create_db(&db);
        conn.execute(
            "INSERT INTO sssm_tasks (task_id, current_version, checkpoint_version) VALUES ('t', 1, 0)",
            [],
        )
        .unwrap();
        let text = format!("{{\"objective\":\"{}\"}}", "compress me ".repeat(1000));
        conn.execute(
            "INSERT INTO sssm_versions (task_id, version, parent_hash, payload, payload_hash) \
             VALUES ('t', 1, NULL, ?1, 'unused')",
            params![text],
        )
        .unwrap();
        drop(conn);

        let dry = recompress(&RecompressOptions {
            db: db.clone(),
            apply: false,
            json: false,
        })
        .unwrap();
        assert_eq!(dry.rows, 1);
        assert_eq!(dry.candidates, 1);
        assert_eq!(dry.rewritten, 0);
        assert!(dry.bytes_saved() > 0);
        {
            let conn = Connection::open(&db).unwrap();
            let kind: String = conn
                .query_row("SELECT typeof(payload) FROM sssm_versions WHERE task_id='t'", [], |row| row.get(0))
                .unwrap();
            assert_eq!(kind, "text");
        }

        let applied = recompress(&RecompressOptions {
            db: db.clone(),
            apply: true,
            json: false,
        })
        .unwrap();
        assert_eq!(applied.rewritten, 1);
        let conn = Connection::open(&db).unwrap();
        let blob: Vec<u8> = conn
            .query_row("SELECT payload FROM sssm_versions WHERE task_id='t'", [], |row| row.get(0))
            .unwrap();
        assert!(blob.starts_with(MAGIC));
        assert_eq!(Stored::Blob(blob).decode().unwrap(), text);
    }

    #[test]
    fn prune_matches_python_retention() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        let conn = create_db(&db);
        conn.execute(
            "INSERT INTO sssm_tasks (task_id, current_version, checkpoint_version) VALUES ('t', 60, 5)",
            [],
        )
        .unwrap();
        for version in 1..=60 {
            conn.execute(
                "INSERT INTO sssm_versions (task_id, version, parent_hash, payload, payload_hash, quarantined) \
                 VALUES ('t', ?1, NULL, '{}', 'h', ?2)",
                params![version, if version == 3 { 1 } else { 0 }],
            )
            .unwrap();
        }
        drop(conn);

        let dry = prune(&PruneOptions {
            db: db.clone(),
            keep: 10,
            apply: false,
            json: false,
        })
        .unwrap();
        assert_eq!(dry.keep, 50);
        // threshold 10; v3 quarantined and v5 checkpoint and v60 head are kept.
        assert_eq!(dry.candidates(), 8);
        assert_eq!(dry.deleted(), 0);

        let applied = prune(&PruneOptions {
            db: db.clone(),
            keep: 10,
            apply: true,
            json: false,
        })
        .unwrap();
        assert_eq!(applied.deleted(), 8);
        let conn = Connection::open(&db).unwrap();
        let versions: Vec<i64> = {
            let mut stmt = conn
                .prepare("SELECT version FROM sssm_versions WHERE task_id='t' ORDER BY version")
                .unwrap();
            let rows = stmt.query_map([], |row| row.get(0)).unwrap();
            rows.collect::<Result<Vec<_>, _>>().unwrap()
        };
        let expected: Vec<i64> = std::iter::once(3)
            .chain(std::iter::once(5))
            .chain(11..=60)
            .collect();
        assert_eq!(versions, expected);
    }

    #[test]
    fn apply_refuses_when_wal_exists() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        seed_task(&db);
        fs::write(sibling(&db, "-wal"), b"stale").unwrap();
        let err = recompress(&RecompressOptions {
            db,
            apply: true,
            json: false,
        })
        .unwrap_err();
        assert!(err.contains("may be in use"), "{err}");
    }

    // -- sidecar comparison + refresh -------------------------------------

    fn db_head(db: &Path) -> (i64, String) {
        let conn = Connection::open(db).unwrap();
        conn.query_row(
            "SELECT version, payload_hash FROM sssm_versions \
             WHERE task_id='task-one' ORDER BY version DESC LIMIT 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap()
    }

    fn write_sidecar(path: &Path, value: Value) {
        fs::write(path, serde_json::to_string(&value).unwrap()).unwrap();
    }

    #[test]
    fn verify_treats_older_valid_sidecar_as_stale() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        let v1_hash = seed_task(&db);
        let sidecar = default_sidecar(&db);
        write_sidecar(
            &sidecar,
            json!({"tasks": {"task-one": {"version": 1, "hash": v1_hash, "stamp": "keep-me"}}}),
        );

        let (ok, report) = verify(&VerifyOptions {
            db: db.clone(),
            sidecar: Some(sidecar.clone()),
            json: false,
            strict: false,
        })
        .unwrap();
        assert!(ok, "{report}");
        assert_eq!(report["sidecar"]["status"], json!("stale"));
        assert_eq!(report["sidecar"]["ok"], json!(true));
        assert_eq!(report["sidecar"]["warnings"].as_array().unwrap().len(), 1);

        let (strict_ok, strict_report) = verify(&VerifyOptions {
            db,
            sidecar: Some(sidecar),
            json: false,
            strict: true,
        })
        .unwrap();
        assert!(!strict_ok, "{strict_report}");
        assert_eq!(strict_report["sidecar"]["status"], json!("stale"));
    }

    #[test]
    fn verify_same_version_hash_mismatch_still_fails() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        seed_task(&db);
        let (version, _hash) = db_head(&db);
        let sidecar = default_sidecar(&db);
        write_sidecar(
            &sidecar,
            json!({"tasks": {"task-one": {"version": version, "hash": "not-the-head"}}}),
        );
        let (ok, report) = verify(&VerifyOptions {
            db,
            sidecar: Some(sidecar),
            json: false,
            strict: false,
        })
        .unwrap();
        assert!(!ok);
        assert_eq!(report["sidecar"]["status"], json!("mismatch"));
    }

    #[test]
    fn verify_newer_than_head_sidecar_fails() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        seed_task(&db);
        let sidecar = default_sidecar(&db);
        write_sidecar(
            &sidecar,
            json!({"tasks": {"task-one": {"version": 3, "hash": "future"}}}),
        );
        let (ok, report) = verify(&VerifyOptions {
            db,
            sidecar: Some(sidecar),
            json: false,
            strict: false,
        })
        .unwrap();
        assert!(!ok);
        assert_eq!(report["sidecar"]["status"], json!("mismatch"));
    }

    #[test]
    fn verify_broken_chain_fails_even_with_older_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        let v1_hash = seed_task(&db);
        let sidecar = default_sidecar(&db);
        write_sidecar(
            &sidecar,
            json!({"tasks": {"task-one": {"version": 1, "hash": v1_hash}}}),
        );
        {
            let conn = Connection::open(&db).unwrap();
            conn.execute(
                "UPDATE sssm_versions SET payload = ?1 WHERE task_id='task-one' AND version=2",
                params!["{\"tampered\":true}"],
            )
            .unwrap();
        }
        let (ok, report) = verify(&VerifyOptions {
            db,
            sidecar: Some(sidecar),
            json: false,
            strict: false,
        })
        .unwrap();
        assert!(!ok);
        assert_eq!(report["tasks"][0]["broken_at"], json!(2));
    }

    #[test]
    fn sidecar_refresh_dry_run_does_not_write() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        let v1_hash = seed_task(&db);
        let sidecar = default_sidecar(&db);
        let original = json!({"meta": {"keep": true}, "tasks": {"task-one": {"version": 1, "hash": v1_hash, "stamp": "keep-me"}}});
        write_sidecar(&sidecar, original.clone());
        let before = fs::read_to_string(&sidecar).unwrap();

        let report = sidecar_refresh(&SidecarRefreshOptions {
            db: db.clone(),
            sidecar: sidecar.clone(),
            apply: false,
            json: false,
        })
        .unwrap();
        assert_eq!(report["changed"], json!(true));
        assert_eq!(report["written"], json!(false));
        assert_eq!(report["backup"], Value::Null);
        assert_eq!(fs::read_to_string(&sidecar).unwrap(), before);
    }

    #[test]
    fn sidecar_refresh_apply_writes_atomically_and_backs_up() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        let v1_hash = seed_task(&db);
        let sidecar = default_sidecar(&db);
        let original = json!({"meta": {"keep": true}, "tasks": {"task-one": {"version": 1, "hash": v1_hash, "stamp": "keep-me"}}});
        write_sidecar(&sidecar, original.clone());
        let before = fs::read_to_string(&sidecar).unwrap();

        let report = sidecar_refresh(&SidecarRefreshOptions {
            db: db.clone(),
            sidecar: sidecar.clone(),
            apply: true,
            json: false,
        })
        .unwrap();
        assert_eq!(report["written"], json!(true));
        let backup = report["backup"].as_str().expect("backup path").to_string();
        assert_eq!(fs::read_to_string(&backup).unwrap(), before);

        let updated: Value =
            serde_json::from_str(&fs::read_to_string(&sidecar).unwrap()).unwrap();
        let (head_version, head_hash) = db_head(&db);
        assert_eq!(updated["tasks"]["task-one"]["version"], json!(head_version));
        assert_eq!(updated["tasks"]["task-one"]["hash"], json!(head_hash));
        assert_eq!(updated["tasks"]["task-one"]["stamp"], json!("keep-me"));
        assert_eq!(updated["meta"], json!({"keep": true}));

        let leftovers: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temporary file left behind");
    }

    #[test]
    fn sidecar_refresh_refuses_when_wal_exists() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        seed_task(&db);
        fs::write(sibling(&db, "-wal"), b"stale").unwrap();
        let err = sidecar_refresh(&SidecarRefreshOptions {
            db,
            sidecar: default_sidecar(&dir.path().join("sssm.db")),
            apply: true,
            json: false,
        })
        .unwrap_err();
        assert!(err.contains("may be in use"), "{err}");
    }

    #[test]
    fn sidecar_refresh_refuses_broken_chain() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("sssm.db");
        let v1_hash = seed_task(&db);
        let sidecar = default_sidecar(&db);
        let original = json!({"tasks": {"task-one": {"version": 1, "hash": v1_hash}}});
        write_sidecar(&sidecar, original.clone());
        let before = fs::read_to_string(&sidecar).unwrap();
        {
            let conn = Connection::open(&db).unwrap();
            conn.execute(
                "UPDATE sssm_versions SET payload = ?1 WHERE task_id='task-one' AND version=2",
                params!["{\"tampered\":true}"],
            )
            .unwrap();
        }
        let err = sidecar_refresh(&SidecarRefreshOptions {
            db,
            sidecar: sidecar.clone(),
            apply: true,
            json: false,
        })
        .unwrap_err();
        assert!(err.contains("does not verify"), "{err}");
        assert_eq!(fs::read_to_string(&sidecar).unwrap(), before);
    }
}
