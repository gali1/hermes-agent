//! Pure-Rust SSSM hash-chain / integrity primitives.
//!
//! Mirrors the Python implementation in `agent/sssm/schema.py` and
//! `agent/sssm/integrity.py`:
//!
//! * `payload_hash(payload)` = `sha256(canonical_json(payload))`, lowercase hex.
//! * `canonical_json` = JSON with recursively normalised newlines (`\r\n` / lone
//!   `\r` -> `\n`), keys sorted, compact separators, raw UTF-8 (`ensure_ascii=False`).
//! * The chain stores `parent_hash` = the previous version's `payload_hash`. The
//!   version number is *inside* the payload document (`store._normalize_payload`
//!   writes `payload["version"] = expected + 1`), so there is no separate
//!   version-addressed chain hash in Python. Consequently no `chain_hash`
//!   function is provided here: inventing one would not match the Python chain.
//!   `verify_chain` below reproduces `integrity._walk` exactly instead.
//!
//! Exactness notes / known gaps:
//!
//! * `payload_hash` takes the payload as JSON *text* (the suggested PyO3
//!   signature), parses it, then canonicalises it. It is exact for the value
//!   shapes SSSM payloads use (strings, ints, bools, null, arrays, objects,
//!   ordinary floats).
//! * Integers outside the i64/u64 range and floats whose shortest round-trip
//!   representation differs between Rust `ryu` and Python `repr` (some large
//!   exponents, e.g. `1e+20`) are not guaranteed byte-identical. Canonical
//!   ordering of non-ASCII object keys is equivalent because UTF-8 byte order
//!   matches Unicode code-point order.
//! * `verify_chain` accepts plain-JSON `payload` text (or an inline JSON value).
//!   Compressed `payload_codec` blobs must be decoded by the caller first; the
//!   Python walk decodes them before hashing and no zlib is done here.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

fn normalize_string(value: String) -> String {
    if value.contains('\r') {
        value.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        value
    }
}

fn normalize_newlines(value: Value) -> Value {
    match value {
        Value::String(text) => Value::String(normalize_string(text)),
        Value::Array(items) => {
            Value::Array(items.into_iter().map(normalize_newlines).collect())
        }
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, item)| (key, normalize_newlines(item)))
                .collect(),
        ),
        other => other,
    }
}

fn canonicalize(value: &Value) -> Result<String, String> {
    let normalized = normalize_newlines(value.clone());
    serde_json::to_string(&normalized).map_err(|e| e.to_string())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn payload_hash_value(value: &Value) -> Result<String, String> {
    Ok(sha256_hex(canonicalize(value)?.as_bytes()))
}

/// Canonical JSON used by the SSSM payload hash.
#[pyfunction]
pub fn canonical_json(payload: &str) -> PyResult<String> {
    let value: Value = serde_json::from_str(payload)
        .map_err(|e| PyValueError::new_err(format!("invalid JSON payload: {e}")))?;
    canonicalize(&value).map_err(PyValueError::new_err)
}

/// `sha256(canonical_json(payload))` as lowercase hex, matching Python.
#[pyfunction]
pub fn payload_hash(payload: &str) -> PyResult<String> {
    let value: Value = serde_json::from_str(payload)
        .map_err(|e| PyValueError::new_err(format!("invalid JSON payload: {e}")))?;
    payload_hash_value(&value).map_err(PyValueError::new_err)
}

fn loose_i64(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_u64().map(|n| n as i64))
            .or_else(|| number.as_f64().map(|f| f as i64)),
        Value::String(text) => text.trim().parse::<i64>().ok(),
        Value::Bool(flag) => Some(i64::from(*flag)),
        Value::Null => Some(0),
        _ => None,
    }
}

fn parent_value(row: &serde_json::Map<String, Value>) -> Option<String> {
    match row.get("parent_hash") {
        Some(Value::String(text)) => Some(text.clone()),
        Some(Value::Null) | None => None,
        Some(other) => other.as_str().map(str::to_owned),
    }
}

fn broken(version: i64, reason: &str) -> String {
    format!("{{\"ok\":false,\"version\":{version},\"reason\":\"{reason}\"}}")
}

/// Walk version rows oldest->newest, recomputing `payload_hash` and parent links.
///
/// `rows_json` is a JSON array of objects with `version`, `parent_hash`,
/// `payload` (plain JSON text or inline value), `payload_hash` and optional
/// `quarantined`. Quarantined rows are skipped. Returns compact JSON:
/// `{"ok":true,"checked":N}` or `{"ok":false,"version":V,"reason":"..."}`.
#[pyfunction]
pub fn verify_chain(rows_json: &str) -> PyResult<String> {
    let parsed: Value = serde_json::from_str(rows_json)
        .map_err(|e| PyValueError::new_err(format!("invalid rows JSON: {e}")))?;
    let rows = parsed
        .as_array()
        .ok_or_else(|| PyTypeError::new_err("rows_json must be a JSON array"))?;

    let mut prev_hash: Option<String> = None;
    let mut checked: u64 = 0;

    for row in rows {
        let object = match row.as_object() {
            Some(object) => object,
            None => return Ok(broken(0, "invalid_row")),
        };
        let version = match object.get("version").and_then(loose_i64) {
            Some(version) => version,
            None => return Ok(broken(0, "invalid_row")),
        };
        let quarantined = object
            .get("quarantined")
            .and_then(loose_i64)
            .unwrap_or(0)
            != 0;
        if quarantined {
            continue;
        }

        let payload = match object.get("payload") {
            Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
                Ok(value) => value,
                Err(_) => return Ok(broken(version, "payload_unparseable")),
            },
            Some(value @ (Value::Object(_) | Value::Array(_))) => value.clone(),
            _ => return Ok(broken(version, "payload_unparseable")),
        };
        let recomputed = match payload_hash_value(&payload) {
            Ok(hash) => hash,
            Err(_) => return Ok(broken(version, "payload_unparseable")),
        };

        let stored_hash = match object.get("payload_hash").and_then(Value::as_str) {
            Some(hash) => hash,
            None => return Ok(broken(version, "payload_hash_mismatch")),
        };
        if recomputed != stored_hash {
            return Ok(broken(version, "payload_hash_mismatch"));
        }

        let parent = parent_value(object);
        let parent_present = parent.as_deref().map(|p| !p.is_empty()).unwrap_or(false);
        if version == 1 && parent_present {
            return Ok(broken(version, "genesis_parent_hash"));
        }
        if let Some(expected_parent) = &prev_hash {
            if parent.as_deref() != Some(expected_parent.as_str()) {
                return Ok(broken(version, "parent_hash_mismatch"));
            }
        }

        prev_hash = Some(stored_hash.to_owned());
        checked += 1;
    }

    Ok(format!("{{\"ok\":true,\"checked\":{checked}}}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn p(version: i64) -> String {
        format!("{{\"objective\":\"obj-{version}\",\"schema_version\":1,\"version\":{version}}}")
    }

    fn row(version: i64, parent: Value, payload: &str, hash: &str, quarantined: i64) -> Value {
        json!({
            "version": version,
            "parent_hash": parent,
            "payload": payload,
            "payload_hash": hash,
            "quarantined": quarantined,
        })
    }

    fn run(rows: &[Value]) -> String {
        verify_chain(&serde_json::to_string(rows).unwrap()).unwrap()
    }

    #[test]
    fn payload_hash_matches_python_vectors() {
        // (canonical/input JSON text, Python-computed sha256)
        let vectors = [
            (
                "{\"objective\":\"hello\",\"schema_version\":1,\"version\":1}",
                "c1e57c90bb48159b6c0213b920f686a3d77b663f5c6a4b7fe0cb276b071b8365",
            ),
            (
                "{\"a\":1,\"b\":2,\"nested\":{\"x\":[1,2,3],\"y\":null,\"z\":true}}",
                "6f6346e96fd271f98691018a52e0cf1d2b79b0bf452cb64901e4f093532fa31f",
            ),
            (
                "{\"emoji\":\"\u{1f600}\",\"text\":\"h\u{e9}llo \u{4e16}\u{754c} \u{1f680}\"}",
                "8ca074325916cb65835b3c485e554d7ad6eeacfda74f0b4a2a2dd1f21e632a4b",
            ),
            (
                "{\"text\":\"line1\\nline2\\nline3\\n\"}",
                "ce5c76bc0e0d8b665b573d130a454c9f6334cbc4ac8c7bd3daec1a8abd7ba813",
            ),
            (
                "{\"f\":1.5,\"g\":-2.25,\"h\":0.1}",
                "e530fa27452672a51b748b476dda94d47f114ef5ef94023e2ecb0be7dae7bf0d",
            ),
            (
                "{\"f\":false,\"n\":null,\"t\":true}",
                "22e00dc2f7b01420f940fbdbfbdf34fa0667cc6500186495023ba37722cbd05e",
            ),
            (
                "{}",
                "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            ),
            (
                "{\"A\":3,\"Z\":1,\"a\":2,\"z\":4}",
                "3f737a007d58b19fb55fdcf4e51c0685ffef615385330bb3f9aec17e8a068153",
            ),
            (
                "{\"s\":\"quote\\\" backslash\\\\ tab\\t newline\\n unicode\u{e9}\"}",
                "5a94b7503cbd6ce16e041287e25a52b47e02aa007d62b270562f5fad48fad83b",
            ),
            (
                "{\"mixed\":[1,\"two\",3.0,false,null,{\"k\":\"v\"}]}",
                "783367159aacdc04b16e0867dad548b72255e66b023cd202235f60ef1a1a2f63",
            ),
        ];
        for (input, expected) in vectors {
            assert_eq!(payload_hash(input).unwrap(), expected, "input={input}");
        }
    }

    #[test]
    fn payload_hash_normalizes_newlines_before_hashing() {
        let crlf = payload_hash(&json!({"text": "line1\r\nline2\rline3\n"}).to_string()).unwrap();
        assert_eq!(
            crlf,
            "ce5c76bc0e0d8b665b573d130a454c9f6334cbc4ac8c7bd3daec1a8abd7ba813"
        );
    }

    #[test]
    fn valid_chain() {
        let h1 = payload_hash(&p(1)).unwrap();
        let h2 = payload_hash(&p(2)).unwrap();
        let h3 = payload_hash(&p(3)).unwrap();
        let rows = [
            row(1, Value::Null, &p(1), &h1, 0),
            row(2, json!(h1), &p(2), &h2, 0),
            row(3, json!(h2), &p(3), &h3, 0),
        ];
        assert_eq!(run(&rows), "{\"ok\":true,\"checked\":3}");
    }

    #[test]
    fn broken_payload_hash() {
        let h1 = payload_hash(&p(1)).unwrap();
        let h2 = payload_hash(&p(2)).unwrap();
        let h3 = payload_hash(&p(3)).unwrap();
        let rows = [
            row(1, Value::Null, &p(1), &h1, 0),
            row(2, json!(h1), &p(2), &"0".repeat(64), 0),
            row(3, json!(h2), &p(3), &h3, 0),
        ];
        assert_eq!(
            run(&rows),
            "{\"ok\":false,\"version\":2,\"reason\":\"payload_hash_mismatch\"}"
        );
    }

    #[test]
    fn broken_parent_hash() {
        let h1 = payload_hash(&p(1)).unwrap();
        let h2 = payload_hash(&p(2)).unwrap();
        let h3 = payload_hash(&p(3)).unwrap();
        let rows = [
            row(1, Value::Null, &p(1), &h1, 0),
            row(2, json!(h1), &p(2), &h2, 0),
            row(3, json!("f".repeat(64)), &p(3), &h3, 0),
        ];
        assert_eq!(
            run(&rows),
            "{\"ok\":false,\"version\":3,\"reason\":\"parent_hash_mismatch\"}"
        );
    }

    #[test]
    fn genesis_must_not_have_parent() {
        let h1 = payload_hash(&p(1)).unwrap();
        let h2 = payload_hash(&p(2)).unwrap();
        let h3 = payload_hash(&p(3)).unwrap();
        let rows = [
            row(1, json!("a".repeat(64)), &p(1), &h1, 0),
            row(2, json!(h1), &p(2), &h2, 0),
            row(3, json!(h2), &p(3), &h3, 0),
        ];
        assert_eq!(
            run(&rows),
            "{\"ok\":false,\"version\":1,\"reason\":\"genesis_parent_hash\"}"
        );
    }

    #[test]
    fn quarantined_rows_are_skipped() {
        let h1 = payload_hash(&p(1)).unwrap();
        let h3 = payload_hash(&p(3)).unwrap();
        let rows = [
            row(1, Value::Null, &p(1), &h1, 0),
            row(2, json!(h1), &p(2), &"0".repeat(64), 1),
            row(3, json!(h1), &p(3), &h3, 0),
        ];
        assert_eq!(run(&rows), "{\"ok\":true,\"checked\":2}");
    }

    #[test]
    fn pruned_prefix_first_parent_is_unchecked() {
        let h5 = payload_hash(&p(5)).unwrap();
        let h6 = payload_hash(&p(6)).unwrap();
        let rows = [
            row(5, json!("deadbeef"), &p(5), &h5, 0),
            row(6, json!(h5), &p(6), &h6, 0),
        ];
        assert_eq!(run(&rows), "{\"ok\":true,\"checked\":2}");
    }
}
