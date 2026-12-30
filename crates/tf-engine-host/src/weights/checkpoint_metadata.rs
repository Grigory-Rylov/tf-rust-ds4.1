//! EXL3 metadata dialect admission; tensor shapes, scale storage and marker bytes remain loader responsibilities.
//! Mirrors `checkpoint_metadata.zig`.

use tf_json::Value;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointMetadataError {
    #[error("BadConfig")]
    BadConfig,
    #[error("MissingField")]
    MissingField,
    #[error("UnsupportedCheckpoint")]
    UnsupportedCheckpoint,
}

/// Legacy 1.x metadata keeps its existing admission; dsq-1 declares its codebook and output scale policy.
pub fn require(quant: &Value) -> Result<(), CheckpointMetadataError> {
    let obj = quant.as_object().ok_or(CheckpointMetadataError::BadConfig)?;
    let method = obj
        .get(b"quant_method")
        .ok_or(CheckpointMetadataError::MissingField)?;
    let version = obj
        .get(b"version")
        .ok_or(CheckpointMetadataError::MissingField)?;
    let Some(method) = method.as_str() else {
        return Err(CheckpointMetadataError::UnsupportedCheckpoint);
    };
    let Some(version) = version.as_str() else {
        return Err(CheckpointMetadataError::UnsupportedCheckpoint);
    };
    if method != b"exl3" {
        return Err(CheckpointMetadataError::UnsupportedCheckpoint);
    }
    if version == b"1" || version.starts_with(b"1.") {
        return Ok(());
    }
    if !dsq1(version) {
        return Err(CheckpointMetadataError::UnsupportedCheckpoint);
    }
    let codebook = obj
        .get(b"codebook")
        .ok_or(CheckpointMetadataError::MissingField)?;
    let scales = obj
        .get(b"out_scales")
        .ok_or(CheckpointMetadataError::MissingField)?;
    let (Some(codebook), Some(scales)) = (codebook.as_str(), scales.as_str()) else {
        return Err(CheckpointMetadataError::UnsupportedCheckpoint);
    };
    let supported = codebook == b"inst3" || codebook == b"mcg" || codebook == b"mul1";
    if !supported || scales != b"always" {
        return Err(CheckpointMetadataError::UnsupportedCheckpoint);
    }
    Ok(())
}

/// A format identifier, optionally followed by a parenthesized producer annotation; never a producer allowlist.
fn dsq1(version: &[u8]) -> bool {
    if version == b"dsq-1" {
        return true;
    }
    let prefix = b"dsq-1 (";
    if !version.starts_with(prefix) || !version.ends_with(b")") {
        return false;
    }
    let annotation = &version[prefix.len()..version.len() - 1];
    let trimmed: &[u8] = {
        let mut a = annotation;
        while let [first, rest @ ..] = a {
            if *first == b' ' {
                a = rest;
            } else {
                break;
            }
        }
        let mut b = a;
        while let [rest @ .., last] = b {
            if *last == b' ' {
                b = rest;
            } else {
                break;
            }
        }
        b
    };
    if trimmed.is_empty() {
        return false;
    }
    for &ch in annotation {
        if !(32..=126).contains(&ch) || ch == b'(' || ch == b')' {
            return false;
        }
    }
    true
}
