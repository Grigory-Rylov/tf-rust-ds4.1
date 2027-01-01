//! Environment rule/refusal parity tests, ported from `env_validate_test.zig`.

use tf_engine_host::env_validate;
use tf_engine_host::environment::{self, Env, EnvError, Kind, Rule, Scope};
use tf_engine_host::rowtab;

struct Fixture {
    name: String,
    raw: Option<String>,
    canonical: Option<String>,
}

impl Env for Fixture {
    fn get(&self, key: &str) -> Option<String> {
        if key == "TENSORFOLD_TOOL_GRAMMAR" {
            return self.canonical.clone();
        }
        if key == self.name {
            self.raw.clone()
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Group {
    Switches,
    Integers,
    Reals,
    Structured,
}

fn group(r: &Rule) -> Group {
    if matches!(r.kind, Kind::Flag | Kind::Toggle) {
        Group::Switches
    } else if environment::is_real(r.kind) {
        Group::Reals
    } else if matches!(
        r.kind,
        Kind::Word | Kind::Range | Kind::Pair | Kind::WordSet | Kind::Path
    ) || !r.only.is_empty()
        || r.alias_of.is_some()
    {
        Group::Structured
    } else {
        Group::Integers
    }
}

fn escape_for_test(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\x7f' => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn check(name: &str, raw: &str, valid: bool) {
    if name == "TF_EXPERIMENTAL" {
        if valid {
            environment::parse(name, Some(raw)).unwrap();
        } else {
            assert_eq!(
                environment::parse(name, Some(raw)),
                Err(EnvError::InvalidEnvironment)
            );
        }
        return;
    }
    let fx = Fixture {
        name: name.to_string(),
        raw: Some(raw.to_string()),
        canonical: None,
    };
    let why = env_validate::refusal(&fx);
    if valid {
        env_validate::check(&fx).unwrap();
        assert!(why.is_none());
        return;
    }
    assert_eq!(
        env_validate::check(&fx),
        Err(EnvError::InvalidEnvironment),
        "expected refusal for {name}={raw:?}"
    );
    let why = why.unwrap_or_else(|| panic!("no refusal for {name}={raw:?}"));
    assert!(why.starts_with(name), "why {why:?}");
    let r = environment::rule(name);
    if r.kind != Kind::Path {
        let escaped = format!("\"{}\"", escape_for_test(raw));
        assert!(why.contains(&escaped), "why {why:?} missing {escaped:?}");
    } else if !raw.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n')).is_empty() {
        assert!(!why.contains(raw), "path echoed in {why:?}");
    }
    assert!(why.ends_with(r.forms), "why {why:?} missing forms");
}

#[test]
fn deepseek_strict_env_shared_table_holds_every_runtime_setting_in_its_family_scope() {
    let mut counts = [0usize; 4];
    for r in environment::rules() {
        if r.scope == Scope::Dsv41 {
            assert!(
                r.name.starts_with("TF_DSV41_")
                    || r.name == "TF_EXPERIMENTAL"
                    || r.name == "TF_TP_KERNEL_IMAGE"
                    || r.name == "TF_SESSIONS_DISK_URING"
            );
            counts[group(r) as usize] += 1;
        }
    }
    assert_eq!(counts, [134, 75, 45, 55]);
    assert_eq!(environment::rule("TF_DSV41_LAYER_HASH").kind, Kind::Path);
}

#[test]
fn deepseek_strict_env_unset_and_each_rules_permitted_blank_settings_read_as_default() {
    for r in environment::rules() {
        if r.scope != Scope::Dsv41 {
            continue;
        }
        for raw in [None, Some(""), Some(" "), Some("\t"), Some(" \t\r\n")] {
            if let Some(v) = raw {
                let valid_blank = r.blank_default && (!r.empty_default_only || v.is_empty());
                check(r.name, v, valid_blank);
                if !valid_blank {
                    continue;
                }
            }
            match group(r) {
                Group::Switches => {
                    for d in [false, true] {
                        assert_eq!(
                            environment::value_bool(r.name, raw, d).unwrap(),
                            d,
                            "{} {raw:?}",
                            r.name
                        );
                    }
                }
                Group::Reals => {
                    assert_eq!(
                        environment::value_f64(r.name, raw, 2.0).unwrap(),
                        2.0,
                        "{} {raw:?}",
                        r.name
                    );
                }
                _ => {
                    if r.kind == Kind::Range {
                        assert_eq!(environment::range(r.name, raw).unwrap(), None);
                    } else if r.kind == Kind::Pair {
                        assert_eq!(environment::pair(r.name, raw).unwrap(), None);
                    } else if r.kind == Kind::Path {
                        assert_eq!(environment::path(r.name, raw).unwrap(), None);
                    } else {
                        assert_eq!(environment::value_u64(r.name, raw, 2).unwrap(), 2);
                    }
                }
            }
        }
    }
}

#[test]
fn deepseek_strict_env_profiling_rows_preserve_legacy_whitespace_only_refusals() {
    for raw in ["\t", "\r", "\n", " \t "] {
        assert_eq!(
            env_validate::profiling_rows(Some(raw)),
            Err(EnvError::InvalidCharacter)
        );
    }
    for raw in ["", " ", "   "] {
        assert_eq!(env_validate::profiling_rows(Some(raw)), Ok(None));
    }
    assert_eq!(
        env_validate::profiling_rows(Some("1 4 8")),
        Ok(Some("1 4 8".to_string()))
    );
}

#[test]
fn deepseek_strict_env_trace_path_keeps_text_and_refuses_controls_by_name_without_echoing_it() {
    let name = "TF_DSV41_LAYER_HASH";
    for raw in ["relative/layer-hashes", " nan ", "mistyped value"] {
        check(name, raw, true);
        assert_eq!(
            environment::path(name, Some(raw)).unwrap(),
            Some(raw.to_string())
        );
    }
    for raw in ["private\npath", "private\0path", "private\x1bpath", "private\x7fpath"] {
        check(name, raw, false);
        assert_eq!(
            environment::path(name, Some(raw)),
            Err(EnvError::InvalidEnvironment)
        );
    }
}

#[test]
fn deepseek_strict_env_every_switch_refuses_garbage_and_keeps_word_forms() {
    for r in environment::rules() {
        if r.scope != Scope::Dsv41 || group(r) != Group::Switches {
            continue;
        }
        assert!(!environment::value_bool(r.name, Some("0"), true).unwrap());
        assert!(environment::value_bool(r.name, Some("1"), false).unwrap());
        for raw in ["bad", "2", "00", "0 trailing", "truee", "-1"] {
            check(r.name, raw, false);
        }
        for raw in ["true", "on", "yes", "TRUE", "On", "YES"] {
            let on = r.kind == Kind::Toggle && (r.yes_word || !raw.eq_ignore_ascii_case("yes"));
            check(r.name, raw, on);
            if on {
                assert!(environment::value_bool(r.name, Some(raw), false).unwrap());
            }
        }
        for raw in ["false", "off", "no", "FALSE", "Off", "NO"] {
            let off = r.kind == Kind::Toggle && (r.no_word || !raw.eq_ignore_ascii_case("no"));
            check(r.name, raw, off);
            if off {
                assert!(!environment::value_bool(r.name, Some(raw), true).unwrap());
            }
        }
    }
}

#[test]
fn deepseek_strict_env_word_forms_belong_to_exactly_the_switches_that_read_words_on_main() {
    let words = [
        "MHC_DEFER",
        "COEF_LATE",
        "LOOKUP",
        "LOOKUP_PLAN",
        "CODE_ACCEPT",
        "DRAFT_SKIP",
        "SAMPLED_CAL",
        "HYBRID_SPARK",
        "C1_CONCAVE_COPY",
        "COPY_LOGISTIC",
        "HYBRID_CONTAINS",
        "SPEC_DRAFT",
        "SPEC_NUCLEUS",
        "DRAFT_TEMP_ADAPT",
    ];
    let toggles = environment::rules()
        .iter()
        .filter(|r| r.scope == Scope::Dsv41 && r.kind == Kind::Toggle)
        .count();
    assert_eq!(toggles, words.len());
    for suffix in words {
        let name = format!("TF_DSV41_{suffix}");
        assert_eq!(environment::rule(&name).kind, Kind::Toggle);
    }
}

#[test]
fn deepseek_strict_env_every_numeric_refusal_is_named_not_defaulted_or_clamped() {
    for r in environment::rules() {
        if r.scope != Scope::Dsv41 {
            continue;
        }
        match group(r) {
            Group::Integers => {
                check(r.name, &r.min.max(1).to_string(), true);
                for raw in [
                    "nan",
                    "inf",
                    "-1",
                    "1.5",
                    "1x",
                    "18446744073709551616",
                    " bad ",
                ] {
                    check(r.name, raw, false);
                }
            }
            Group::Reals => {
                check(r.name, "1", true);
                for raw in ["nan", "-nan", "inf", "-inf", "1e999", "text", " bad "] {
                    check(r.name, raw, false);
                }
            }
            _ => {}
        }
    }
    check("TF_DSV41_ENGRAM_READERS", "32", true);
    check("TF_DSV41_ENGRAM_READERS", "33", false);
    check("TF_DSV41_GEN_STREAMS", "0", false);
    check("TF_DSV41_FLOOR_HARD_GIB", "0", false);
    check("TF_DSV41_PF_WS_FLOOR_GIB", "0", true);
    check("TF_DSV41_GRAPH_COST_MIB", "0", true);
    check("TF_DSV41_GRAPH_FLOOR_GIB", "3.25", true);
    check("TF_DSV41_PREFILL_SHARE", "1.1", false);
    check("TF_DSV41_EXPERT_TOPP", "-0.5", true);
    check("TF_DSV41_DRAFT_TEMP_SCALE", "0", true);
    check("TF_DSV41_DRAFT_TEMP_SCALE", "0.7", true);
    check("TF_DSV41_DRAFT_TEMP_SCALE", "-0.1", false);
    check("TF_DSV41_DRAFT_TEMP_ADAPT", "1", true);
    check("TF_DSV41_DRAFT_TEMP_ADAPT", "0", true);
    check("TF_DSV41_DRAFT_TEMP_ADAPT", "2", false);
}

#[test]
fn deepseek_strict_env_layer_ranges_row_buckets_and_image_modes_refuse_ignored_tails() {
    for raw in ["0-0", "0-24", "1-2"] {
        check("TF_DSV41_LAYERS", raw, true);
    }
    for raw in ["0", "0-1-tail", "0--1", "2-1", "a-b"] {
        check("TF_DSV41_LAYERS", raw, false);
    }
    for raw in [
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "16", "24", "32", "48", "64",
    ] {
        check("TF_DSV41_ROWS_CAP", raw, true);
    }
    for raw in ["0", "11", "13", "17", "25", "49", "65", "bad"] {
        check("TF_DSV41_ROWS_CAP", raw, false);
    }
    for raw in ["native", " native ", "0"] {
        check("TF_DSV41_IMAGES", raw, true);
    }
    for raw in ["nativee", "1"] {
        check("TF_DSV41_IMAGES", raw, false);
    }
}

#[test]
fn deepseek_strict_env_row_cap_list_is_exactly_the_batchs_buckets() {
    let only = environment::rule("TF_DSV41_ROWS_CAP").only;
    for n in 1..=64u32 {
        assert_eq!(
            rowtab::bucket_rows(n, 64) == Some(n),
            only.contains(&(n as u64))
        );
    }
}

#[test]
fn deepseek_strict_env_canonical_tool_grammar_masks_its_legacy_alias() {
    let fx = Fixture {
        name: "TF_DSV41_TOOL_GRAMMAR".to_string(),
        raw: Some("garbage".to_string()),
        canonical: Some("0".to_string()),
    };
    environment::check_scope(Scope::Dsv41, &fx).unwrap();
    assert!(environment::refusal_dsv41(&fx).is_none());
    let unmasked = Fixture {
        name: "TF_DSV41_TOOL_GRAMMAR".to_string(),
        raw: Some("garbage".to_string()),
        canonical: None,
    };
    assert_eq!(
        environment::check_scope(Scope::Dsv41, &unmasked),
        Err(EnvError::InvalidEnvironment)
    );
}

struct Pair {
    lookup: &'static str,
}

impl Env for Pair {
    fn get(&self, key: &str) -> Option<String> {
        match key {
            "TF_DSV41_COPY_DRAFTER" => Some("1".to_string()),
            "TF_DSV41_LOOKUP" => Some(self.lookup.to_string()),
            _ => None,
        }
    }
}

#[test]
fn deepseek_strict_env_copy_drafter_lookup_off_refusal_names_both_settings() {
    for off in ["0", "off", "false", "", " "] {
        let pair = Pair { lookup: off };
        assert_eq!(
            env_validate::check(&pair),
            Err(EnvError::InvalidEnvironment)
        );
        let why = env_validate::refusal(&pair).unwrap();
        assert!(why.contains("TF_DSV41_COPY_DRAFTER"));
        assert!(why.contains("TF_DSV41_LOOKUP"));
    }
    let pair = Pair { lookup: "1" };
    env_validate::check(&pair).unwrap();
    assert!(env_validate::refusal(&pair).is_none());
}

#[test]
fn deepseek_strict_env_split_registry_admits_lane_allocation_once_and_defaults_it_off() {
    let name = "TF_DSV41_LANE_ALLOC";
    let matches = environment::rules().iter().filter(|r| r.name == name).count();
    assert_eq!(matches, 1);
    assert!(!environment::value_bool(name, None, false).unwrap());
    assert!(!environment::value_bool(name, Some("0"), false).unwrap());
    assert!(environment::value_bool(name, Some("1"), false).unwrap());
    check(name, "2", false);
}

#[test]
fn deepseek_strict_env_exact_empty_readers_reject_nonempty_whitespace_but_retain_defaults() {
    for name in [
        "TF_DSV41_LOOKUP_MIN",
        "TF_DSV41_MAX_ROWS",
        "TF_DSV41_SESSION_DISK_GIB",
        "TF_DSV41_SESSION_DISK_MIN",
        "TF_DSV41_SESSION_RAM_MIB",
    ] {
        assert_eq!(environment::parse(name, None).unwrap(), None);
        check(name, "", true);
        for raw in [" ", "\t", " \t\r\n"] {
            check(name, raw, false);
        }
    }
}

#[test]
fn deepseek_strict_env_opening_engram_directory_rejects_present_blank_cache_count_only() {
    assert_eq!(env_validate::engram_cache(None), Ok(65536));
    assert_eq!(env_validate::engram_cache(Some("4096")), Ok(4096));
    for raw in ["", " ", "\t", " \t\r\n"] {
        assert_eq!(
            env_validate::engram_cache(Some(raw)),
            Err(EnvError::InvalidEnvironment)
        );
    }
    assert_eq!(
        environment::parse("TF_DSV41_ENGRAM_CACHE", Some("")),
        Ok(None)
    );
}

#[test]
fn deepseek_strict_env_prepared_only_is_opt_in_and_selector_accepts_complete_hex_key() {
    assert!(!environment::value_bool("TF_DSV41_PREPARED_ONLY", None, false).unwrap());
    assert!(!environment::value_bool("TF_DSV41_PREPARED_ONLY", Some("0"), false).unwrap());
    check("TF_DSV41_PREPARED_ONLY", "1", true);
    check("TF_DSV41_PREPARED_ONLY", "2", false);
    check(
        "TF_DSV41_PREPARED_KEY",
        "00000000000000000000000000000000aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        true,
    );
}
