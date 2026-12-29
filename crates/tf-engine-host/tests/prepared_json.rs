//! Prepared JSON bounds tests, ported from `prepared_json.zig`.

use tf_engine_host::prepared_json::{check, PreparedJsonError, DEPTH_LIMIT};

#[test]
fn prepared_json_bounds_depth_before_parsing_including_escaped_strings_and_exact_boundary() {
    let mut bytes = vec![0u8; 2 * (DEPTH_LIMIT + 1)];
    bytes[..DEPTH_LIMIT + 1].fill(b'[');
    bytes[DEPTH_LIMIT + 1..].fill(b']');
    assert_eq!(
        check(&bytes, bytes.len()),
        Err(PreparedJsonError::PreparedJsonTooDeep)
    );
    assert!(check(&bytes[1..bytes.len() - 1], bytes.len()).is_ok());
    assert!(check(br#"{"ignored":"[\"{\\"}"#, 100).is_ok());
    assert_eq!(
        check(b"{}", 1),
        Err(PreparedJsonError::PreparedJsonTooLarge)
    );
    assert_eq!(
        check(b"{]", 100),
        Err(PreparedJsonError::BadPreparedManifest)
    );
}
