//! Pure context-measurement primitives mirrored from
//! `agent/sssm/context_builder.py`.
//!
//! Implemented here:
//!
//! * `estimate_tokens(text)` -- `0` for falsy text, else `ceil(code_points / 4)`.
//!   Python `len` on a `str` counts Unicode code points; `PyString::code_point_len`
//!   reproduces that exactly (including lone surrogates).
//! * `elision_marker(count, turns=0, evidence_ids=None)` -- the exact wording,
//!   pluralisation and first-8 evidence-id cap of `_elision_marker_text`.
//! * `content_text(content)` -- `_content_text` for `None`, `str`, `list`/`tuple`
//!   and `collections.abc.Mapping` parts.
//!
//! Orchestration (window planning, head/tail selection, budget accounting) stays
//! in Python; nothing here touches SSSM state or the store.

use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

const CHARS_PER_TOKEN: usize = 4;
const MESSAGE_OVERHEAD_TOKENS: usize = 4;
const ELISION_MARKER_PREFIX: &str = "[sssm:elided";
const ELISION_MARKER_TAIL: &str = "; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index";
const MAX_EVIDENCE_IDS: usize = 8;

/// Core token estimate from a Unicode code-point count.
fn estimate_tokens_from_len(char_len: usize) -> usize {
    if char_len == 0 {
        0
    } else {
        (char_len + CHARS_PER_TOKEN - 1) / CHARS_PER_TOKEN
    }
}

/// Core marker renderer. Takes already-stringified evidence ids.
fn elision_marker_text(count: i64, turns: i64, evidence_ids: &[String]) -> String {
    let mut out = format!(
        "{} {} earlier message{}",
        ELISION_MARKER_PREFIX,
        count,
        if count == 1 { "" } else { "s" }
    );
    if turns != 0 {
        out.push_str(&format!(
            " across {} turn{}",
            turns,
            if turns == 1 { "" } else { "s" }
        ));
    }
    out.push_str(ELISION_MARKER_TAIL);
    if !evidence_ids.is_empty() {
        let ids: Vec<&str> = evidence_ids
            .iter()
            .take(MAX_EVIDENCE_IDS)
            .map(String::as_str)
            .collect();
        out.push_str("; evidence: ");
        out.push_str(&ids.join(", "));
    }
    out.push(']');
    out
}

/// `_content_text` from `agent/sssm/context_builder.py`.
///
/// Returns a `UnicodeEncodeError` only for inputs containing lone surrogates,
/// which cannot be represented in a Rust `String`; all normal `str` values,
/// lists, tuples, mappings and other objects match Python.
fn content_text_value(py: Python<'_>, content: &Bound<'_, PyAny>) -> PyResult<String> {
    if content.is_none() {
        return Ok(String::new());
    }
    if let Ok(text) = content.cast::<PyString>() {
        return Ok(text.to_cow()?.into_owned());
    }
    if content.is_instance_of::<PyList>() || content.is_instance_of::<PyTuple>() {
        let mapping = py.import("collections.abc")?.getattr("Mapping")?;
        let mut parts: Vec<String> = Vec::new();
        for part in content.try_iter()? {
            let part = part?;
            if let Ok(text) = part.cast::<PyString>() {
                parts.push(text.to_cow()?.into_owned());
                continue;
            }
            if part.is_instance(&mapping)? {
                let text = part.call_method1("get", ("text",))?;
                if let Ok(text) = text.cast::<PyString>() {
                    parts.push(text.to_cow()?.into_owned());
                    continue;
                }
                let kind = part.call_method1("get", ("type",))?;
                if kind.eq("image")? {
                    parts.push("[image]".to_owned());
                }
            }
        }
        return Ok(parts.join("\n"));
    }
    Ok(content.str()?.to_string())
}

/// Rough token estimate: `ceil(chars / 4)`, and `0` for empty/falsy text.
///
/// `text` may be `None`; any other object is stringified first, matching
/// `estimate_tokens` in `agent/sssm/context_builder.py`.
#[pyfunction]
pub fn estimate_tokens(text: &Bound<'_, PyAny>) -> PyResult<usize> {
    if !text.is_truthy()? {
        return Ok(0);
    }
    let py_text = text.str()?;
    Ok(estimate_tokens_from_len(py_text.code_point_len()?))
}

/// Render the explicit elision marker for a dropped span.
///
/// Evidence ids are stringified with Python `str()` and capped at the first
/// eight, exactly like `_elision_marker_text`.
#[pyfunction(signature = (count, turns=0, evidence_ids=None))]
pub fn elision_marker(
    count: i64,
    turns: i64,
    evidence_ids: Option<&Bound<'_, PyAny>>,
) -> PyResult<String> {
    let mut ids: Vec<String> = Vec::new();
    if let Some(values) = evidence_ids {
        if !values.is_none() {
            for item in values.try_iter()? {
                if ids.len() >= MAX_EVIDENCE_IDS {
                    break;
                }
                ids.push(item?.str()?.to_string());
            }
        }
    }
    Ok(elision_marker_text(count, turns, &ids))
}

/// Extract the text content of a message payload, mirroring `_content_text`.
#[pyfunction]
pub fn content_text(py: Python<'_>, content: &Bound<'_, PyAny>) -> PyResult<String> {
    content_text_value(py, content)
}

/// Message-level token estimate over already-prepared strings.
///
/// Mirrors `estimate_message_tokens` in `agent/sssm/context_builder.py` after
/// the caller has produced `role`, `_content_text(content)` and
/// `json.dumps(tool_calls, ensure_ascii=False, default=str)`. An empty
/// `tool_calls_json` means there are no tool calls, matching the falsy check in
/// Python. Arbitrary Python objects are never serialized here.
fn estimate_message_tokens_from_parts(
    role: &str,
    content_text: &str,
    tool_calls_json: &str,
) -> usize {
    let mut total = MESSAGE_OVERHEAD_TOKENS;
    total += estimate_tokens_from_len(role.chars().count());
    total += estimate_tokens_from_len(content_text.chars().count());
    if !tool_calls_json.is_empty() {
        total += estimate_tokens_from_len(tool_calls_json.chars().count());
    }
    total
}

/// Estimate one message from prepared role, content and tool-call JSON strings.
#[pyfunction(signature = (role, content_text, tool_calls_json=""))]
pub fn estimate_message_tokens(
    role: &str,
    content_text: &str,
    tool_calls_json: &str,
) -> PyResult<usize> {
    Ok(estimate_message_tokens_from_parts(
        role,
        content_text,
        tool_calls_json,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_tokens_matches_python_vectors() {
        // (input, expected) generated with agent.sssm.context_builder.estimate_tokens
        let vectors = [
            ("", 0usize),
            ("a", 1),
            ("abc", 1),
            ("abcd", 1),
            ("abcde", 2),
            ("hello world", 3),
            ("h\u{e9}llo", 2),
            ("\u{4f60}\u{597d}\u{4e16}\u{754c}", 1),
            ("\u{1f642}", 1),
            ("\u{1f642}\u{1f642}\u{1f642}", 1),
            ("aaaaaaaaaaaaaaaaa", 5),
            ("line1\nline2\nline3\n", 5),
            ("  ", 1),
            (
                "\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30ad}\u{30b9}\u{30c8}\u{3067}\u{3059}",
                3,
            ),
            ("e\u{301}", 1),
            (
                "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}\u{200d}\u{1f466}",
                2,
            ),
        ];
        for (text, expected) in vectors {
            let chars = text.chars().count();
            assert_eq!(
                estimate_tokens_from_len(chars),
                expected,
                "text={text:?} chars={chars}"
            );
        }
        assert_eq!(estimate_tokens_from_len(0), 0);
        assert_eq!(estimate_tokens_from_len(1), 1);
        assert_eq!(estimate_tokens_from_len(4), 1);
        assert_eq!(estimate_tokens_from_len(5), 2);
    }

    #[test]
    fn elision_marker_matches_python_vectors() {
        // Generated with agent.sssm.context_builder._elision_marker_text
        let vectors: Vec<(i64, i64, Vec<String>, &str)> = vec![
            (1, 0, vec![], "[sssm:elided 1 earlier message; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index]"),
            (2, 0, vec![], "[sssm:elided 2 earlier messages; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index]"),
            (0, 1, vec![], "[sssm:elided 0 earlier messages across 1 turn; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index]"),
            (1, 1, vec![], "[sssm:elided 1 earlier message across 1 turn; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index]"),
            (2, 3, vec![], "[sssm:elided 2 earlier messages across 3 turns; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index]"),
            (5, 2, vec!["ev1".to_owned()], "[sssm:elided 5 earlier messages across 2 turns; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index; evidence: ev1]"),
            (5, 2, vec!["ev1".to_owned(), "ev2".to_owned()], "[sssm:elided 5 earlier messages across 2 turns; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index; evidence: ev1, ev2]"),
            (10, 4, (0..10).map(|i| format!("e{i}")).collect(), "[sssm:elided 10 earlier messages across 4 turns; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index; evidence: e0, e1, e2, e3, e4, e5, e6, e7]"),
            (3, 1, vec!["\u{65e5}\u{672c}".to_owned(), "x".to_owned()], "[sssm:elided 3 earlier messages across 1 turn; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index; evidence: \u{65e5}\u{672c}, x]"),
            (7, 0, vec!["a".repeat(50)], "[sssm:elided 7 earlier messages; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index; evidence: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa]"),
            (2, 2, vec![String::new(), "id2".to_owned()], "[sssm:elided 2 earlier messages across 2 turns; omitted from this request to stay within budget. The originals remain in the session store and are reachable through the evidence index; evidence: , id2]"),
        ];
        for (count, turns, ids, expected) in vectors {
            assert_eq!(
                elision_marker_text(count, turns, &ids),
                expected,
                "count={count} turns={turns} ids={ids:?}"
            );
        }
    }
    #[test]
    fn estimate_message_tokens_matches_python_vectors() {
        // Generated with agent.sssm.context_builder.estimate_message_tokens.
        let vectors: Vec<(&str, &str, &str, usize)> = vec![
            ("", "", "", 4),
            ("user", "hello", "", 7),
            ("assistant", "", "", 7),
            ("tool", "", "{\"id\": \"c1\"}", 8),
            (
                "user",
                "\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30ad}\u{30b9}\u{30c8}\u{3067}\u{3059}",
                "",
                8,
            ),
            (
                "user",
                "\u{1f642} emoji \u{1f642}",
                "{\"a\": {\"b\": [1, 2, 3]}}",
                14,
            ),
            ("system", "line1\nline2", "[]", 10),
            ("user", "abcd", "", 6),
            ("user", "abcde", "", 7),
            ("user", "", "[]", 6),
        ];
        for (role, content, tool_calls_json, expected) in vectors {
            assert_eq!(
                estimate_message_tokens_from_parts(role, content, tool_calls_json),
                expected,
                "role={role:?} content={content:?} tool_calls_json={tool_calls_json:?}"
            );
        }
    }
}
