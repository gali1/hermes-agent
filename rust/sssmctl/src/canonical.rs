//! Canonical JSON + payload hashing, matching `agent/sssm/schema.py`.
//!
//! Python's `canonical_json` is `json.dumps(..., sort_keys=True,
//! separators=(",", ":"), ensure_ascii=False, allow_nan=False)`. The number
//! formatting below mirrors CPython's `repr(float)` (shortest round-trip,
//! fixed notation for -4 <= exponent < 16, otherwise scientific with a signed
//! two-digit minimum exponent).

use serde_json::Value;
use sha2::{Digest, Sha256};

/// Return the canonical JSON text for `value`, or the same class of error
/// Python raises for non-finite numbers.
pub fn canonical_json(value: &Value) -> Result<String, String> {
    let mut out = String::new();
    write_value(value, &mut out)?;
    Ok(out)
}

/// `sha256(canonical_json(payload))`, lowercase hex.
pub fn payload_hash(value: &Value) -> Result<String, String> {
    let text = canonical_json(value)?;
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    Ok(hex::encode(hasher.finalize()))
}

fn write_value(value: &Value, out: &mut String) -> Result<(), String> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => out.push_str(&canonical_number(number)?),
        Value::String(text) => write_string(text, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_value(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (index, key) in keys.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_string(key, out);
                out.push(':');
                write_value(&map[*key], out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Python `json.dumps(..., ensure_ascii=False)` string escaping.
fn write_string(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn canonical_number(number: &serde_json::Number) -> Result<String, String> {
    // arbitrary_precision keeps the original token; it is the closest thing to
    // Python's int (exact) vs float (IEEE-754) split.
    let raw = number.to_string();
    let is_float = raw.contains('.') || raw.contains('e') || raw.contains('E');
    if is_float {
        let value: f64 = raw
            .parse()
            .map_err(|_| format!("invalid JSON number {raw}"))?;
        python_float_repr(value)
    } else if raw == "-0" {
        // Python parses -0 as the int 0 and dumps "0".
        Ok("0".to_string())
    } else {
        Ok(raw)
    }
}

fn python_float_repr(value: f64) -> Result<String, String> {
    if !value.is_finite() {
        return Err("Out of range float values are not JSON compliant".to_string());
    }
    if value == 0.0 {
        return Ok(if value.is_sign_negative() { "-0.0" } else { "0.0" }.to_string());
    }
    let negative = value.is_sign_negative();
    let abs = value.abs();
    let sci = format!("{abs:e}");
    let (mantissa, exp_text) = sci
        .split_once('e')
        .ok_or_else(|| format!("unexpected float formatting {sci}"))?;
    let exp: i32 = exp_text
        .parse()
        .map_err(|_| format!("unexpected float exponent {exp_text}"))?;
    let (int_part, frac_part) = match mantissa.split_once('.') {
        Some((i, f)) => (i, f),
        None => (mantissa, ""),
    };
    let raw_digits = format!("{int_part}{frac_part}");
    let leading = raw_digits.len() - raw_digits.trim_start_matches('0').len();
    let mut digits = raw_digits.trim_start_matches('0').to_string();
    if digits.is_empty() {
        return Ok(if negative { "-0.0" } else { "0.0" }.to_string());
    }
    let mut point = exp - frac_part.len() as i32 + leading as i32;
    while digits.ends_with('0') {
        digits.pop();
        point += 1;
    }
    let exp10 = point + digits.len() as i32 - 1;
    let body = if (-4..16).contains(&exp10) {
        if exp10 >= 0 {
            let head = exp10 as usize + 1;
            if digits.len() <= head {
                format!("{}{}.0", digits, "0".repeat(head - digits.len()))
            } else {
                format!("{}.{}", &digits[..head], &digits[head..])
            }
        } else {
            format!("0.{}{}", "0".repeat((-exp10 - 1) as usize), digits)
        }
    } else {
        let mantissa = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits.clone()
        };
        let sign = if exp10 < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exp10.abs())
    };
    Ok(if negative { format!("-{body}") } else { body })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn hash_of(value: Value) -> String {
        payload_hash(&value).unwrap()
    }

    #[test]
    fn canonical_string_sorts_and_keeps_utf8() {
        let value = json!({"b": 1, "a": "é"});
        assert_eq!(canonical_json(&value).unwrap(), r#"{"a":"é","b":1}"#);
        assert_eq!(
            hash_of(value),
            "aa58fba8483623bed37c1b02edfccbdd9a53123837c20bfa4cb4049993a2872e"
        );
    }

    #[test]
    fn canonical_numbers_match_python() {
        let value: Value = serde_json::from_str(
            r#"{"x":0.1,"y":1e20,"z":1e-5,"w":-0.0,"i":123456789012345678901234567890}"#,
        )
        .unwrap();
        assert_eq!(
            canonical_json(&value).unwrap(),
            r#"{"i":123456789012345678901234567890,"w":-0.0,"x":0.1,"y":1e+20,"z":1e-05}"#
        );
        assert_eq!(
            hash_of(value),
            "118bac10e1ebb94bf84dba257fe405de8d07d6fd3fe35e48763fa14e54c2f42e"
        );
    }

    #[test]
    fn escapes_match_python() {
        let value = json!({"text": "line\nquote\"back\\slash\ttab\u{1}"});
        assert_eq!(
            canonical_json(&value).unwrap(),
            r#"{"text":"line\nquote\"back\\slash\ttab\u0001"}"#
        );
        assert_eq!(
            hash_of(value),
            "52539022f40779e3b3ffb25be09251cf12ee0c98016cd4c687e27468b73e7bed"
        );
    }

    #[test]
    fn integer_minus_zero_is_normalized() {
        let value: Value = serde_json::from_str("-0").unwrap();
        assert_eq!(canonical_json(&value).unwrap(), "0");
    }

    #[test]
    fn floats_use_python_repr_shape() {
        for (input, expected) in [
            ("1.0", "1.0"),
            ("100", "100"),
            ("1e-4", "0.0001"),
            ("1e-5", "1e-05"),
            ("1e15", "1000000000000000.0"),
            ("1e16", "1e+16"),
        ] {
            let value: Value = serde_json::from_str(input).unwrap();
            assert_eq!(canonical_json(&value).unwrap(), expected, "input {input}");
        }
    }
}
