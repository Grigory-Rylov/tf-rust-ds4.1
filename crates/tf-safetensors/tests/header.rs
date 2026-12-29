//! Safetensors header-index tests ported from `core/safetensors_security_test.zig` and `checkpoint_weights_test.zig`.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use tf_safetensors::{
    header_size, parse_header, parse_header_options, parse_header_prefixes, DType, Metadata,
    ParseOptions, SafetensorsError, Unsupported, MAX_HEADER_BYTES,
};

#[test]
fn security_distinct_safetensors_cannot_alias_the_same_mutable_bytes() {
    let invalid = [
        r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
        r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[2,6]},"b":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
    ];
    for json in invalid {
        assert_eq!(
            parse_header(json.as_bytes(), 6),
            Err(SafetensorsError::OverlappingTensors)
        );
    }
}

#[test]
fn security_empty_tensors_and_unsorted_adjacent_safetensors_remain_readable() {
    let json = r#"{"b":{"dtype":"U8","shape":[2],"data_offsets":[2,4]},"empty":{"dtype":"U8","shape":[0],"data_offsets":[2,2]},"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;
    let parsed = parse_header(json.as_bytes(), 4).unwrap();
    assert_eq!(parsed.len(), 3);
    assert_eq!(parsed.get(b"empty").unwrap().rank, 1);
    assert_eq!(parsed.get(b"empty").unwrap().shape[0], 0);
}

#[test]
fn security_header_lengths_are_bounded_before_allocation_or_addition() {
    assert_eq!(header_size(2, 10).unwrap(), 2);
    assert_eq!(
        header_size(MAX_HEADER_BYTES, MAX_HEADER_BYTES + 8).unwrap(),
        MAX_HEADER_BYTES as usize
    );
    for (header_len, file_size) in [
        (0, 0),
        (0, 7),
        (3, 10),
        (u64::MAX, u64::MAX),
        (MAX_HEADER_BYTES + 1, MAX_HEADER_BYTES + 9),
    ] {
        assert_eq!(
            header_size(header_len, file_size),
            Err(SafetensorsError::BadSafetensors)
        );
    }
}

#[test]
fn multiple_text_namespaces_share_validation_while_unrelated_vision_layouts_are_skipped() {
    let json = r#"{"vision.x":{"shape":[1,1,1,1,1,1]},"lm_head.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"language_model.x":{"dtype":"U8","shape":[2],"data_offsets":[4,6]}}"#;
    let entries = parse_header_prefixes(json.as_bytes(), 6, &["language_model.", "lm_head."]).unwrap();
    assert_eq!(entries.len(), 2);
    assert!(entries.contains(b"language_model.x") && entries.contains(b"lm_head.weight"));
    assert_eq!(entries.get(b"lm_head.weight").unwrap().dtype, DType::Bf16);
    assert_eq!(entries.get(b"lm_head.weight").unwrap().shape[0], 2);
}

#[test]
fn unsupported_layouts_are_omitted_or_refused_by_option() {
    let json = r#"{"bad_dtype":{"dtype":"NOPE","shape":[1],"data_offsets":[0,1]},"bad_rank":{"dtype":"U8","shape":[1,1,1,1,1,1],"data_offsets":[1,2]}}"#;
    assert_eq!(
        parse_header(json.as_bytes(), 2),
        Err(SafetensorsError::UnsupportedDType)
    );
    let omit = ParseOptions {
        prefixes: &[],
        unsupported: Unsupported::Omit,
    };
    assert_eq!(parse_header_options(json.as_bytes(), 2, omit).unwrap().len(), 0);
}

#[test]
fn malformed_entries_are_refused() {
    let bad = [
        r#"{"a":{"dtype":"U8","shape":[9],"data_offsets":[0,9]}}"#,
        r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[4,0]}}"#,
        r#"{"a":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}"#,
        r#"{"a":{"dtype":"U8","shape":[18446744073709551616],"data_offsets":[0,1]}}"#,
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1,2]}}"#,
        r#"{"a":{"dtype":"U8","shape":[1]}}"#,
        r#"{"a":[]}"#,
    ];
    for json in bad {
        assert_eq!(
            parse_header(json.as_bytes(), 8),
            Err(SafetensorsError::BadSafetensors),
            "{json}"
        );
    }
    assert_eq!(
        parse_header(r#"{"a":{"dtype":"U8","shape":[1,1,1,1,1,1],"data_offsets":[0,1]}}"#.as_bytes(), 1),
        Err(SafetensorsError::RankTooHigh)
    );
    assert!(matches!(
        parse_header(b"{", 0),
        Err(SafetensorsError::Json(_))
    ));
}

fn temp_file(tag: &str, bytes: &[u8]) -> String {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("tf-st-{tag}-{}-{stamp}", std::process::id()));
    fs::write(&path, bytes).unwrap();
    path.to_string_lossy().into_owned()
}

fn image(header: &str, data_len: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.resize(8 + header.len() + data_len, 0);
    out
}

#[test]
fn metadata_read_reads_only_the_header_and_checks_the_ranges() {
    let header = r#"{"x":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"__metadata__":{"format":"pt"}}"#;
    let path = temp_file("ok", &image(header, 4));
    let m = Metadata::read(&path).unwrap();
    let _ = fs::remove_file(&path);
    assert_eq!(m.names.len(), 1);
    assert_eq!(m.data, 8 + header.len());
    assert_eq!(m.file_size, 8 + header.len() + 4);
    assert!(m.user_metadata.is_some());

    let short = temp_file("short", b"short");
    assert_eq!(
        Metadata::read(&short).unwrap_err(),
        SafetensorsError::BadSafetensors
    );
    let _ = fs::remove_file(&short);

    let too_long = temp_file("long", &(MAX_HEADER_BYTES + 1).to_le_bytes());
    assert_eq!(
        Metadata::read(&too_long).unwrap_err(),
        SafetensorsError::BadSafetensors
    );
    let _ = fs::remove_file(&too_long);

    let short_payload = temp_file(
        "payload",
        &image(r#"{"x":{"dtype":"U8","shape":[9],"data_offsets":[0,9]}}"#, 8),
    );
    assert_eq!(
        Metadata::read(&short_payload).unwrap_err(),
        SafetensorsError::BadSafetensors
    );
    let _ = fs::remove_file(&short_payload);

    let overlap = temp_file(
        "overlap",
        &image(
            r#"{"x":{"dtype":"U8","shape":[8],"data_offsets":[0,8]},"y":{"dtype":"U8","shape":[8],"data_offsets":[4,12]}}"#,
            12,
        ),
    );
    assert_eq!(
        Metadata::read(&overlap).unwrap_err(),
        SafetensorsError::OverlappingTensors
    );
    let _ = fs::remove_file(&overlap);
}
