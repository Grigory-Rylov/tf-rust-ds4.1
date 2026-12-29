use std::fs;

use sha2::{Digest, Sha256};
use tf_config::{Config, ConfigError};

const PUBLIC_CONFIG: &[u8] = include_bytes!("fixtures/flash1017-dsq-config.json");
const PUBLIC_VERSION: &str = "dsq-1 (exllamav3 1.5.4 quantize_exl3)";

fn refusal(expected: ConfigError, before: &str, after: &str) {
    let s = std::str::from_utf8(PUBLIC_CONFIG).unwrap();
    let changed = s.replace(before, after);
    assert_ne!(s, changed, "replacement {before:?} did not change config");
    assert_eq!(
        Config::parse(changed.as_bytes()).unwrap_err(),
        expected,
        "replace {before:?} with {after:?}"
    );
}

#[test]
fn dsq_admission_exact_public_config_passes_the_serving_config_read_path() {
    let digest = Sha256::digest(PUBLIC_CONFIG);
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        hex,
        "8716a12d34f798e991bcc8e6689b25c006dd8a9675de5653e685094503c5d864"
    );
    let dir = std::env::temp_dir().join(format!("tf-config-test-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), PUBLIC_CONFIG).unwrap();
    let admitted = Config::read(&dir).unwrap();
    fs::remove_dir_all(&dir).ok();
    let metadata = Config::parse_metadata(PUBLIC_CONFIG).unwrap();
    assert_eq!(admitted.hidden, 5120);
    assert_eq!(admitted.experts, 384);
    assert_eq!(metadata.engram_compressed_vocab, admitted.engram_compressed_vocab);
    assert_eq!(metadata.engram_rows, admitted.engram_rows);
    admitted.validate_release().unwrap();
}

#[test]
fn dsq_admission_format_identity_is_independent_of_producer_version_and_pack_annotations() {
    let s = std::str::from_utf8(PUBLIC_CONFIG).unwrap();
    for version in [
        "dsq-1",
        "dsq-1 (other-exporter 9.0)",
        "1",
        "1.4.2",
        "1.future",
    ] {
        let changed = s.replace(PUBLIC_VERSION, version);
        assert!(Config::parse(changed.as_bytes()).is_ok(), "version {version}");
    }
    for codebook in ["inst3", "mcg", "mul1"] {
        let field = format!("\"codebook\": \"{codebook}\"");
        let changed = s.replace("\"codebook\": \"mul1\"", &field);
        assert!(
            Config::parse(changed.as_bytes()).is_ok(),
            "codebook {codebook}"
        );
    }
}

#[test]
fn dsq_admission_unknown_or_malformed_metadata_and_release_geometry_remain_refused() {
    for version in ["dsq-2", "dsq-10", "dsq-1broken", "dsq-1 ()", "dsq-1 (producer", "2.0"] {
        refusal(ConfigError::UnsupportedCheckpoint, PUBLIC_VERSION, version);
    }
    refusal(
        ConfigError::UnsupportedCheckpoint,
        "\"quant_method\": \"exl3\"",
        "\"quant_method\": \"fp8\"",
    );
    refusal(
        ConfigError::UnsupportedCheckpoint,
        "\"quant_method\": \"exl3\"",
        "\"quant_method\": false",
    );
    refusal(
        ConfigError::MissingField,
        "\"quant_method\":",
        "\"missing_quant_method\":",
    );
    refusal(
        ConfigError::UnsupportedCheckpoint,
        &format!("\"version\": \"{PUBLIC_VERSION}\""),
        "\"version\": 1",
    );
    refusal(
        ConfigError::BadConfig,
        "\"quantization_config\": {",
        "\"quantization_config\": null, \"ignored_quant\": {",
    );
    refusal(ConfigError::MissingField, "\"version\":", "\"missing_version\":");
    refusal(ConfigError::MissingField, "\"codebook\":", "\"missing_codebook\":");
    refusal(
        ConfigError::UnsupportedCheckpoint,
        "\"codebook\": \"mul1\"",
        "\"codebook\": \"unknown\"",
    );
    refusal(
        ConfigError::UnsupportedCheckpoint,
        "\"out_scales\": \"always\"",
        "\"out_scales\": \"unknown\"",
    );
    refusal(
        ConfigError::MissingField,
        "\"out_scales\":",
        "\"missing_out_scales\":",
    );
    refusal(
        ConfigError::MissingField,
        "\"index_topk\":",
        "\"missing_index_topk\":",
    );
    refusal(
        ConfigError::UnsupportedArchitecture,
        "\"hidden_size\": 5120",
        "\"hidden_size\": 5248",
    );
    refusal(
        ConfigError::UnsupportedArchitecture,
        "\"num_key_value_heads\": 1",
        "\"num_key_value_heads\": 2",
    );
    refusal(
        ConfigError::UnsupportedCheckpoint,
        "\"model_type\": \"deepseek_v41\"",
        "\"model_type\": \"other\"",
    );
}

#[test]
fn dsq_admission_legacy_1x_optional_metadata_remains_backward_compatible() {
    let s = std::str::from_utf8(PUBLIC_CONFIG).unwrap();
    let legacy = s.replace(PUBLIC_VERSION, "1.4.2");
    let without_codebook = legacy.replace("\"codebook\":", "\"unused_codebook\":");
    let without_scales = without_codebook.replace("\"out_scales\":", "\"unused_out_scales\":");
    assert!(Config::parse(without_scales.as_bytes()).is_ok());
}
