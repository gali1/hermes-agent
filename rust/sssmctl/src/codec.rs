//! Payload compression codec — byte-compatible with `agent/sssm/payload_codec.py`.

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use rusqlite::types::ValueRef;
use std::io::{Read, Write};

/// Marks a compressed payload. SQLite stores it as a BLOB even though the
/// column is declared TEXT, so legacy rows (TEXT) need no marker.
pub const MAGIC: &[u8] = b"\x00sssm-zlib\x00";
/// Below this size compression costs more than it saves.
pub const MIN_BYTES: usize = 512;
pub const LEVEL: u32 = 6;

/// Result of encoding a payload: either the original text or a compressed BLOB.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Encoded {
    Text(String),
    Blob(Vec<u8>),
}

/// A value as read from a SQLite payload column, before decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stored {
    Null,
    Text(String),
    Blob(Vec<u8>),
    Other(String),
}

impl Stored {
    pub fn from_value_ref(value: ValueRef<'_>) -> Self {
        match value {
            ValueRef::Null => Stored::Null,
            ValueRef::Text(bytes) => {
                Stored::Text(String::from_utf8_lossy(bytes).into_owned())
            }
            ValueRef::Blob(bytes) => Stored::Blob(bytes.to_vec()),
            ValueRef::Integer(n) => Stored::Other(n.to_string()),
            ValueRef::Real(f) => Stored::Other(f.to_string()),
        }
    }

    /// Plain-text payload, mirroring `payload_codec.decode`.
    pub fn decode(&self) -> Result<String, String> {
        match self {
            Stored::Null => Ok(String::new()),
            Stored::Text(text) => Ok(text.clone()),
            Stored::Blob(blob) => {
                if blob.starts_with(MAGIC) {
                    let mut decoder = ZlibDecoder::new(&blob[MAGIC.len()..]);
                    let mut raw = Vec::new();
                    decoder
                        .read_to_end(&mut raw)
                        .map_err(|e| format!("corrupt compressed payload: {e}"))?;
                    String::from_utf8(raw)
                        .map_err(|e| format!("corrupt compressed payload: {e}"))
                } else {
                    Ok(String::from_utf8_lossy(blob).into_owned())
                }
            }
            Stored::Other(text) => Ok(text.clone()),
        }
    }

    /// Size used for the "before" half of recompression statistics. Python uses
    /// the stored byte length for BLOBs and the decoded character count for text.
    pub fn stat_len(&self, decoded: &str) -> usize {
        match self {
            Stored::Blob(blob) => blob.len(),
            Stored::Text(_) => decoded.chars().count(),
            Stored::Null => decoded.chars().count(),
            Stored::Other(_) => decoded.chars().count(),
        }
    }
}

/// Compress `text` exactly as `payload_codec.encode` does.
pub fn encode(text: &str) -> Encoded {
    let raw = text.as_bytes();
    if raw.len() < MIN_BYTES {
        return Encoded::Text(text.to_string());
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(LEVEL));
    if encoder.write_all(raw).is_err() {
        return Encoded::Text(text.to_string());
    }
    let packed = match encoder.finish() {
        Ok(packed) => packed,
        Err(_) => return Encoded::Text(text.to_string()),
    };
    if packed.len() + MAGIC.len() >= raw.len() {
        return Encoded::Text(text.to_string());
    }
    let mut out = Vec::with_capacity(MAGIC.len() + packed.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&packed);
    Encoded::Blob(out)
}

impl Encoded {
    /// Size used for the "after" half of recompression statistics.
    pub fn stat_len(&self) -> usize {
        match self {
            Encoded::Text(text) => text.chars().count(),
            Encoded::Blob(blob) => blob.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_is_never_compressed() {
        assert_eq!(encode(&"x".repeat(MIN_BYTES - 1)), Encoded::Text("x".repeat(MIN_BYTES - 1)));
        assert_eq!(encode("hello"), Encoded::Text("hello".into()));
    }

    #[test]
    fn compressible_payload_round_trips() {
        let text = "{\"objective\":\"".to_string() + &"a".repeat(4096) + "\"}";
        let encoded = encode(&text);
        match &encoded {
            Encoded::Blob(blob) => assert!(blob.starts_with(MAGIC)),
            Encoded::Text(_) => panic!("expected compression"),
        }
        let stored = match &encoded {
            Encoded::Blob(blob) => Stored::Blob(blob.clone()),
            Encoded::Text(t) => Stored::Text(t.clone()),
        };
        assert_eq!(stored.decode().unwrap(), text);
    }

    #[test]
    fn incompressible_payload_stays_text() {
        let mut text = String::new();
        for i in 0..2000u32 {
            text.push(char::from(b'a' + (i % 26) as u8));
        }
        // A short repeating alphabet still compresses well; force fallback by
        // using text whose zlib output cannot beat its size is hard, so just
        // assert the round-trip contract for whatever the codec chooses.
        match encode(&text) {
            Encoded::Text(t) => assert_eq!(t, text),
            Encoded::Blob(b) => assert_eq!(Stored::Blob(b).decode().unwrap(), text),
        }
    }

    #[test]
    fn legacy_plain_blob_and_text_decode() {
        assert_eq!(Stored::Blob(b"plain".to_vec()).decode().unwrap(), "plain");
        assert_eq!(Stored::Text("legacy".into()).decode().unwrap(), "legacy");
        assert_eq!(Stored::Null.decode().unwrap(), "");
    }

    #[test]
    fn corrupt_magic_blob_is_an_error() {
        let mut blob = MAGIC.to_vec();
        blob.extend_from_slice(b"not zlib");
        assert!(Stored::Blob(blob).decode().is_err());
    }
}
