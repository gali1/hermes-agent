use sssmctl::commands::{
    self, PruneOptions, RecompressOptions, SidecarRefreshOptions, VerifyOptions,
};
use std::path::PathBuf;

const USAGE: &str = r#"sssmctl — offline maintenance for a COPY of an SSSM SQLite DB

USAGE:
  sssmctl verify          --db <path> [--sidecar <path>] [--strict] [--json]
  sssmctl sidecar-refresh --db <path> --sidecar <path> [--apply] [--json]
  sssmctl recompress      --db <path> [--apply] [--json]
  sssmctl prune           --db <path> --keep <n> [--apply] [--json]
  sssmctl --help

COMMANDS:
  verify           Read-only. PRAGMA integrity_check + foreign_key_check, decode
                   every payload, recompute payload_hash and parent_hash links,
                   and compare a sidecar's recorded heads when --sidecar is given.
                   A sidecar OLDER than the verified DB head is reported as
                   "stale" (a warning, exit 0) because the full chain verified;
                   a same-version hash mismatch, a newer-than-head sidecar, or a
                   broken chain still exits 1. --strict turns stale into a
                   failure. Exit code 1 on any mismatch/corruption.
  sidecar-refresh  Dry-run by default: verify every task's full chain and report
                   the sidecar heads that would be updated. --apply first copies
                   the existing sidecar to <sidecar>.bak-<timestamp>, then writes
                   the new sidecar atomically (temp file in the same directory +
                   flush + rename), preserving non-head fields.
  recompress       Dry-run by default: report rows and bytes saved by zlib level
                   6 (512-byte minimum, \x00sssm-zlib\x00 magic). Only --apply writes.
  prune            Dry-run by default. Python retention semantics: keep is raised
                   to at least 50; deletes versions <= current-keep except the
                   current version, the checkpoint version and quarantined rows.

SAFETY:
  Only run mutating commands (--apply) against a closed copy. They refuse to
  write when <db>-wal or <db>-shm exists or the database cannot take an
  exclusive lock. Never point this at the live SSSM DB while Hermes is running.
"#;

fn usage_error(message: &str) -> i32 {
    eprintln!("sssmctl: {message}\n");
    eprint!("{USAGE}");
    2
}

struct Parsed {
    command: String,
    db: Option<PathBuf>,
    sidecar: Option<PathBuf>,
    keep: Option<i64>,
    apply: bool,
    json: bool,
    strict: bool,
    help: bool,
}

fn parse_args(args: &[String]) -> Result<Parsed, String> {
    let mut parsed = Parsed {
        command: String::new(),
        db: None,
        sidecar: None,
        keep: None,
        apply: false,
        json: false,
        strict: false,
        help: false,
    };
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if arg == "-h" || arg == "--help" {
            parsed.help = true;
            index += 1;
            continue;
        }
        if parsed.command.is_empty() && !arg.starts_with('-') {
            parsed.command = arg.clone();
            index += 1;
            continue;
        }
        let (name, inline_value) = match arg.split_once('=') {
            Some((name, value)) => (name, Some(value.to_string())),
            None => (arg.as_str(), None),
        };
        let mut take_value = |name: &str| -> Result<String, String> {
            if let Some(value) = inline_value.clone() {
                return Ok(value);
            }
            index += 1;
            args.get(index)
                .cloned()
                .ok_or_else(|| format!("{name} requires a value"))
        };
        match name {
            "--db" => parsed.db = Some(PathBuf::from(take_value("--db")?)),
            "--sidecar" => parsed.sidecar = Some(PathBuf::from(take_value("--sidecar")?)),
            "--keep" => {
                let value = take_value("--keep")?;
                parsed.keep = Some(
                    value
                        .parse::<i64>()
                        .map_err(|_| format!("--keep expects an integer, got {value:?}"))?,
                );
            }
            "--apply" => parsed.apply = true,
            "--json" => parsed.json = true,
            "--strict" => parsed.strict = true,
            other => return Err(format!("unknown argument {other:?}")),
        }
        index += 1;
    }
    Ok(parsed)
}

fn run() -> i32 {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprint!("{USAGE}");
        return 2;
    }
    let parsed = match parse_args(&args) {
        Ok(parsed) => parsed,
        Err(err) => return usage_error(&err),
    };
    if parsed.help {
        print!("{USAGE}");
        return 0;
    }

    match parsed.command.as_str() {
        "verify" => {
            let Some(db) = parsed.db else {
                return usage_error("verify requires --db <path>");
            };
            if parsed.apply || parsed.keep.is_some() {
                return usage_error("verify accepts only --db, --sidecar, --strict and --json");
            }
            match commands::verify(&VerifyOptions {
                db,
                sidecar: parsed.sidecar,
                json: parsed.json,
                strict: parsed.strict,
            }) {
                Ok((true, _)) => 0,
                Ok((false, _)) => 1,
                Err(err) => {
                    eprintln!("sssmctl verify: {err}");
                    1
                }
            }
        }
        "sidecar-refresh" => {
            let Some(db) = parsed.db else {
                return usage_error("sidecar-refresh requires --db <path>");
            };
            let Some(sidecar) = parsed.sidecar else {
                return usage_error("sidecar-refresh requires --sidecar <path>");
            };
            if parsed.keep.is_some() || parsed.strict {
                return usage_error("sidecar-refresh accepts only --db, --sidecar, --apply and --json");
            }
            match commands::sidecar_refresh(&SidecarRefreshOptions {
                db,
                sidecar,
                apply: parsed.apply,
                json: parsed.json,
            }) {
                Ok(_) => 0,
                Err(err) => {
                    eprintln!("sssmctl sidecar-refresh: {err}");
                    1
                }
            }
        }
        "recompress" => {
            let Some(db) = parsed.db else {
                return usage_error("recompress requires --db <path>");
            };
            if parsed.sidecar.is_some() || parsed.keep.is_some() || parsed.strict {
                return usage_error("recompress accepts only --db, --apply and --json");
            }
            match commands::recompress(&RecompressOptions {
                db,
                apply: parsed.apply,
                json: parsed.json,
            }) {
                Ok(_) => 0,
                Err(err) => {
                    eprintln!("sssmctl recompress: {err}");
                    1
                }
            }
        }
        "prune" => {
            let Some(db) = parsed.db else {
                return usage_error("prune requires --db <path>");
            };
            let Some(keep) = parsed.keep else {
                return usage_error("prune requires --keep <n>");
            };
            if parsed.sidecar.is_some() || parsed.strict {
                return usage_error("prune accepts only --db, --keep, --apply and --json");
            }
            match commands::prune(&PruneOptions {
                db,
                keep,
                apply: parsed.apply,
                json: parsed.json,
            }) {
                Ok(_) => 0,
                Err(err) => {
                    eprintln!("sssmctl prune: {err}");
                    1
                }
            }
        }
        "" => usage_error("missing command"),
        other => usage_error(&format!("unknown command {other:?}")),
    }
}

fn main() {
    std::process::exit(run());
}
