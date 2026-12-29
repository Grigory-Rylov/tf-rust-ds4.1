//! Strict checkpoint admission, ported from `load.zig`.

use std::fs;
use std::path::PathBuf;

use tf_engine_host::load::{self, LoadError};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf-load-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_safetensors(path: &PathBuf, json: &str, data_len: usize) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(json.len() as u64).to_le_bytes());
    bytes.extend_from_slice(json.as_bytes());
    bytes.resize(bytes.len() + data_len, 0);
    fs::write(path, bytes).unwrap();
}

#[test]
fn a_complete_pack_without_an_index_opens_strictly() {
    let dir = TempDir::new("plain");
    write_safetensors(
        &dir.0.join("model.safetensors"),
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        4,
    );
    let p = load::open(dir.0.to_str().unwrap()).unwrap();
    assert!(p.has("a"));
}

#[test]
fn an_index_matching_its_owner_shard_opens_strictly() {
    let dir = TempDir::new("ok-index");
    write_safetensors(
        &dir.0.join("one.safetensors"),
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        4,
    );
    fs::write(
        dir.0.join("model.safetensors.index.json"),
        "{\"weight_map\":{\"a\":\"one.safetensors\"}}",
    )
    .unwrap();
    let p = load::open(dir.0.to_str().unwrap()).unwrap();
    assert!(p.has("a"));
}

#[test]
fn a_missing_index_shard_is_refused() {
    let dir = TempDir::new("missing");
    fs::write(
        dir.0.join("model.safetensors.index.json"),
        "{\"weight_map\":{\"a\":\"missing.safetensors\"}}",
    )
    .unwrap();
    assert_eq!(
        load::open(dir.0.to_str().unwrap()).unwrap_err(),
        LoadError::CheckpointIndexMismatch
    );
}

#[test]
fn an_index_owner_pointing_at_another_shard_is_refused() {
    let dir = TempDir::new("owner");
    write_safetensors(
        &dir.0.join("one.safetensors"),
        "{\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        4,
    );
    fs::write(
        dir.0.join("model.safetensors.index.json"),
        "{\"weight_map\":{\"a\":\"one.safetensors\"}}",
    )
    .unwrap();
    assert_eq!(
        load::open(dir.0.to_str().unwrap()).unwrap_err(),
        LoadError::CheckpointIndexMismatch
    );
}
