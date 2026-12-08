use blake2::{digest::consts::U16, Blake2b, Digest};
use flate2::{read::ZlibDecoder, write::ZlibEncoder, Compression};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};
use std::io::{Read, Write};

mod context;
mod integrity;

const MAGIC: &[u8] = b"\x00sssm-zlib\x00";
const MIN_BYTES: usize = 512;

type Blake2b128 = Blake2b<U16>;

fn decompress(blob: &[u8]) -> PyResult<String> {
    if blob.starts_with(MAGIC) {
        let mut decoder = ZlibDecoder::new(&blob[MAGIC.len()..]);
        let mut raw = Vec::new();
        decoder
            .read_to_end(&mut raw)
            .map_err(|e| PyValueError::new_err(format!("corrupt compressed payload: {e}")))?;
        return String::from_utf8(raw)
            .map_err(|e| PyValueError::new_err(format!("corrupt compressed payload: {e}")));
    }
    Ok(String::from_utf8_lossy(blob).into_owned())
}

#[pyfunction]
fn encode(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
    let raw = text.as_bytes();
    if raw.len() < MIN_BYTES {
        return Ok(PyString::new(py, text).into_any().unbind());
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(6));
    encoder
        .write_all(raw)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let packed = encoder
        .finish()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    if packed.len() + MAGIC.len() >= raw.len() {
        return Ok(PyString::new(py, text).into_any().unbind());
    }
    let mut out = Vec::with_capacity(MAGIC.len() + packed.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&packed);
    Ok(PyBytes::new(py, &out).into_any().unbind())
}

#[pyfunction]
fn decode(value: &Bound<'_, PyAny>) -> PyResult<String> {
    if value.is_none() {
        return Ok(String::new());
    }
    if let Ok(text) = value.cast::<PyString>() {
        return Ok(text.to_string());
    }
    if let Ok(blob) = value.cast::<PyBytes>() {
        return decompress(blob.as_bytes());
    }
    if let Ok(blob) = value.extract::<Vec<u8>>() {
        return decompress(&blob);
    }
    Ok(value.str()?.to_string())
}

#[pyfunction]
fn loads(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let text = decode(value)?;
    let json = py.import("json")?;
    Ok(json.call_method1("loads", (text,))?.unbind())
}

#[pyfunction]
fn bytes_saved(before: i64, after: &Bound<'_, PyAny>) -> PyResult<i64> {
    let size = if let Ok(text) = after.cast::<PyString>() {
        text.to_string().chars().count() as i64
    } else if let Ok(blob) = after.extract::<Vec<u8>>() {
        blob.len() as i64
    } else {
        after.str()?.to_string().chars().count() as i64
    };
    Ok((before - size).max(0))
}

#[pyfunction]
fn blake2b_hex(text: &str) -> String {
    let mut hasher = Blake2b128::new();
    hasher.update(text.as_bytes());
    hex::encode(hasher.finalize())
}

#[pymodule]
fn hermes_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(loads, m)?)?;
    m.add_function(wrap_pyfunction!(bytes_saved, m)?)?;
    m.add_function(wrap_pyfunction!(blake2b_hex, m)?)?;
    m.add_function(wrap_pyfunction!(integrity::canonical_json, m)?)?;
    m.add_function(wrap_pyfunction!(integrity::payload_hash, m)?)?;
    m.add_function(wrap_pyfunction!(integrity::verify_chain, m)?)?;
    m.add_function(wrap_pyfunction!(context::estimate_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(context::elision_marker, m)?)?;
    m.add_function(wrap_pyfunction!(context::content_text, m)?)?;
    m.add_function(wrap_pyfunction!(context::estimate_message_tokens, m)?)?;
    Ok(())
}
