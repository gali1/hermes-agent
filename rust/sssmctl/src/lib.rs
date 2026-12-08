//! `sssmctl` — offline maintenance for a COPY of an SSSM SQLite database.
//!
//! The on-disk contract is taken verbatim from the Python implementation in
//! `agent/sssm/{payload_codec,schema,integrity,store}.py`:
//! * payloads are zlib (level 6) compressed behind `\x00sssm-zlib\x00`, only
//!   when the result is smaller and the input is at least 512 bytes;
//! * `payload_hash = sha256(canonical_json(payload))` (lowercase hex);
//! * `parent_hash` is the previous version's `payload_hash`;
//! * quarantine rows are excluded from the chain walk.

pub mod canonical;
pub mod codec;
pub mod commands;
