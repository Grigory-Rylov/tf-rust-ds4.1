//! Named environment validation for DeepSeek-V4.1's `TF_DSV41_*` settings.
//!
//! Ports the parsing semantics of TensorFold `platform/environment.zig`,
//! `environment_words.zig`, and the generated `.dsv41` registry rows.

use crate::environment_rules::RULES;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvError {
    #[error("InvalidEnvironment")]
    InvalidEnvironment,
    #[error("InvalidCharacter")]
    InvalidCharacter,
    #[error("BadStallTimeout")]
    BadStallTimeout,
    #[error("ExperimentalDeepSeekRequired")]
    ExperimentalDeepSeekRequired,
}

pub type Result<T, E = EnvError> = std::result::Result<T, E>;

pub trait Env {
    fn get(&self, name: &str) -> Option<String>;
}

impl<F> Env for F
where
    F: Fn(&str) -> Option<String>,
{
    fn get(&self, name: &str) -> Option<String> {
        self(name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Common,
    Cuda,
    Hip,
    Metal,
    Xpu,
    Cpu,
    Slide,
    Hooks,
    Dsv41,
    Gemma4,
    Drama3,
    Glm,
    Flashnext,
    Nemotron,
    MinimaxM3,
    Chat,
    Hub,
    ModelSwitch,
    Stage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    U32,
    U64,
    Size,
    Percent,
    Positive,
    Device,
    Segments,
    Mib,
    BitWidth,
    Word,
    Prompt,
    Flag,
    Toggle,
    Real,
    PositiveReal,
    SignedReal,
    Range,
    Path,
    Parallel,
    Names,
    Pairs,
    WordSet,
    Pair,
    Peers,
    Layout,
}

pub fn is_real(kind: Kind) -> bool {
    matches!(kind, Kind::Real | Kind::PositiveReal | Kind::SignedReal)
}

#[derive(Clone, Copy, Debug)]
pub struct Rule {
    pub name: &'static str,
    pub scope: Scope,
    pub kind: Kind,
    pub forms: &'static str,
    pub trim: &'static str,
    pub blank_default: bool,
    pub empty_default_only: bool,
    pub min: u64,
    pub max: u64,
    pub only: &'static [u64],
    pub ignore_case: bool,
    pub words: &'static [&'static str],
    pub alias_of: Option<&'static str>,
    pub no_word: bool,
    pub yes_word: bool,
    pub fold: bool,
    pub word_values: &'static [u64],
    pub word_fallback: Option<u64>,
    pub split: &'static str,
    pub items: usize,
    pub set_switch: bool,
    pub pair_default: u32,
    pub zero_ok: bool,
    pub step: u64,
}

impl Rule {
    pub fn matches(&self, scope: Scope) -> bool {
        self.scope == scope
    }
}

pub fn rules() -> &'static [Rule] {
    RULES
}

pub fn rule(name: &str) -> &'static Rule {
    RULES
        .iter()
        .find(|r| r.name == name)
        .unwrap_or_else(|| panic!("unregistered strict environment parser: {name}"))
}

fn trim_chars<'a>(s: &'a str, set: &str) -> &'a str {
    s.trim_matches(|c| set.contains(c))
}

fn is_blank(s: &str) -> bool {
    s.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n')).is_empty()
}

fn words_equal(r: &Rule, a: &str, b: &str) -> bool {
    if r.fold || r.ignore_case {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

fn word_set(r: &Rule, text: &str) -> Result<u64> {
    if r.set_switch {
        if text == "0" {
            return Ok(0);
        }
        if text == "1" {
            return Ok((1u64 << r.words.len()) - 1);
        }
    }
    let mut bits: u64 = 0;
    let mut count = 0usize;
    for token in text.split(|c| r.split.contains(c)) {
        if token.is_empty() {
            continue;
        }
        let v = token.trim_matches(' ');
        let mut found = false;
        for (i, word) in r.words.iter().enumerate() {
            if words_equal(r, v, word) {
                bits |= 1u64 << i;
                found = true;
                break;
            }
        }
        if !found {
            return Err(EnvError::InvalidEnvironment);
        }
        count += 1;
    }
    if r.items != 0 && count != r.items {
        return Err(EnvError::InvalidEnvironment);
    }
    Ok(bits)
}

fn name_count(r: &Rule, text: &str) -> Result<u64> {
    if text.chars().any(|ch| (ch as u32) < 0x20 || ch == '\x7f') {
        return Err(EnvError::InvalidEnvironment);
    }
    let n = text
        .split(',')
        .filter(|w| !w.trim_matches(' ').is_empty())
        .count() as u64;
    if n == 0 || n > r.max {
        return Err(EnvError::InvalidEnvironment);
    }
    Ok(n)
}

fn pair_count(r: &Rule, text: &str) -> Result<u64> {
    if text.chars().any(|ch| (ch as u32) < 0x20 || ch == '\x7f') {
        return Err(EnvError::InvalidEnvironment);
    }
    let mut n: u64 = 0;
    for w in text.split(',') {
        n += 1;
        let Some(at) = w.find(':') else {
            return Err(EnvError::InvalidEnvironment);
        };
        if w[at + 1..].contains(':') {
            return Err(EnvError::InvalidEnvironment);
        }
        if w[..at].trim_matches(' ').is_empty() || w[at + 1..].trim_matches(' ').is_empty() {
            return Err(EnvError::InvalidEnvironment);
        }
    }
    if n > r.max {
        return Err(EnvError::InvalidEnvironment);
    }
    Ok(n)
}

fn listed(kind: Kind, text: &str) -> Result<u64> {
    if text
        .chars()
        .any(|c| (c as u32) < 0x20 || (c as u32) > 0x7e)
    {
        return Err(EnvError::InvalidEnvironment);
    }
    let mut n: u64 = 0;
    for entry in text.split(',') {
        let Some(colon) = entry.rfind(':') else {
            return Err(EnvError::InvalidEnvironment);
        };
        if n == 64 || colon == 0 {
            return Err(EnvError::InvalidEnvironment);
        }
        if kind == Kind::Peers {
            let port: u16 = entry[colon + 1..]
                .parse()
                .map_err(|_| EnvError::InvalidEnvironment)?;
            if port == 0 || entry.as_bytes().get(colon + 1) == Some(&b'+') {
                return Err(EnvError::InvalidEnvironment);
            }
        } else {
            for v in [&entry[..colon], &entry[colon + 1..]] {
                if v.is_empty() || !v.as_bytes()[0].is_ascii_digit() {
                    return Err(EnvError::InvalidEnvironment);
                }
                v.parse::<u32>()
                    .map_err(|_| EnvError::InvalidEnvironment)?;
            }
        }
        n += 1;
    }
    Ok(n)
}

fn toggle(r: &Rule, text: &str) -> Option<u64> {
    if !r.yes_word && text.eq_ignore_ascii_case("yes") {
        return None;
    }
    if !r.no_word && text.eq_ignore_ascii_case("no") {
        return None;
    }
    for (i, v) in ["0", "false", "off", "no", "1", "true", "on", "yes"]
        .into_iter()
        .enumerate()
    {
        if text.eq_ignore_ascii_case(v) {
            return Some((i / 4) as u64);
        }
    }
    None
}

fn real(r: &Rule, text: &str) -> Result<f64> {
    let x: f64 = text
        .parse()
        .map_err(|_| EnvError::InvalidEnvironment)?;
    let low = match r.kind {
        Kind::Real => x >= 0.0,
        Kind::PositiveReal => x > 0.0,
        _ => true,
    };
    if !x.is_finite() || !low {
        return Err(EnvError::InvalidEnvironment);
    }
    if r.min != 0 && x < r.min as f64 {
        return Err(EnvError::InvalidEnvironment);
    }
    if r.max != u64::MAX && x > r.max as f64 {
        return Err(EnvError::InvalidEnvironment);
    }
    Ok(x)
}

fn parse_number(r: &Rule, text: &str) -> Result<u64> {
    let base = 10u32;
    let n = u64::from_str_radix(text, base).map_err(|_| EnvError::InvalidEnvironment)?;
    let max: u64 = match r.kind {
        Kind::U32 | Kind::Positive | Kind::Device => u32::MAX as u64,
        Kind::Percent => 100,
        Kind::Size | Kind::Mib => usize::MAX as u64,
        Kind::Segments => 4,
        _ => u64::MAX,
    };
    if n > max
        || (n < r.min && !(r.zero_ok && n == 0))
        || n > r.max
        || (r.step != 0 && n % r.step != 0)
    {
        return Err(EnvError::InvalidEnvironment);
    }
    if !r.only.is_empty() && !r.only.contains(&n) {
        return Err(EnvError::InvalidEnvironment);
    }
    if matches!(r.kind, Kind::Positive | Kind::Segments | Kind::Mib) && n == 0 {
        return Err(EnvError::InvalidEnvironment);
    }
    if r.kind == Kind::Mib && n > (usize::MAX as u64) / (1 << 20) {
        return Err(EnvError::InvalidEnvironment);
    }
    if r.kind == Kind::Prompt && (n < 128 || n > 2048 || n % 16 != 0) {
        return Err(EnvError::InvalidEnvironment);
    }
    if r.name == "TF_PREFILL_CHUNK" && n % 16 != 0 {
        return Err(EnvError::InvalidEnvironment);
    }
    Ok(n)
}

/// Null means unset, or blank when the row preserves a legacy blank default, never malformed.
pub fn parse(name: &str, raw: Option<&str>) -> Result<Option<u64>> {
    let r = rule(name);
    let Some(raw_text) = raw else {
        return Ok(None);
    };
    if is_blank(raw_text) {
        if !r.blank_default || (r.empty_default_only && !raw_text.is_empty()) {
            return Err(EnvError::InvalidEnvironment);
        }
        return Ok(None);
    }
    let text = trim_chars(raw_text, r.trim);
    if r.kind == Kind::Word {
        for (i, v) in r.words.iter().enumerate() {
            if words_equal(r, text, v) {
                return Ok(Some(if r.word_values.is_empty() {
                    i as u64
                } else {
                    r.word_values[i]
                }));
            }
        }
        return r.word_fallback.ok_or(EnvError::InvalidEnvironment).map(Some);
    }
    if r.kind == Kind::WordSet {
        return word_set(r, text).map(Some);
    }
    if r.kind == Kind::Pair {
        let mut it = text.split(',');
        let id: u32 = it
            .next()
            .unwrap_or("")
            .trim_matches(' ')
            .parse()
            .map_err(|_| EnvError::InvalidEnvironment)?;
        let g: u32 = match it.next() {
            Some(v) => v
                .trim_matches(' ')
                .parse()
                .map_err(|_| EnvError::InvalidEnvironment)?,
            None => r.pair_default,
        };
        if it.next().is_some() || id as u64 > r.max || g < 1 || g > 1024 {
            return Err(EnvError::InvalidEnvironment);
        }
        return Ok(Some(((id as u64) << 32) | g as u64));
    }
    if r.kind == Kind::Parallel {
        if text.eq_ignore_ascii_case("auto") {
            return Ok(Some(0));
        }
        let n: u64 = text
            .parse()
            .map_err(|_| EnvError::InvalidEnvironment)?;
        if n < r.min || n > r.max {
            return Err(EnvError::InvalidEnvironment);
        }
        return Ok(Some(n));
    }
    if r.kind == Kind::Toggle {
        return toggle(r, text)
            .map(Some)
            .ok_or(EnvError::InvalidEnvironment);
    }
    if r.kind == Kind::Names {
        return name_count(r, text).map(Some);
    }
    if r.kind == Kind::Pairs {
        return pair_count(r, text).map(Some);
    }
    if r.kind == Kind::Path {
        if text
            .chars()
            .any(|c| (c as u32) < 0x20 || c == '\x7f')
        {
            return Err(EnvError::InvalidEnvironment);
        }
        return Ok(Some(0));
    }
    if r.kind == Kind::Peers || r.kind == Kind::Layout {
        return listed(r.kind, text).map(Some);
    }
    if is_real(r.kind) {
        return real(r, text).map(|x| Some(x.to_bits()));
    }
    if r.kind == Kind::Range {
        let mut it = text.split('-');
        let lo: u32 = it
            .next()
            .unwrap_or("")
            .parse()
            .map_err(|_| EnvError::InvalidEnvironment)?;
        let hi: u32 = it
            .next()
            .unwrap_or("")
            .parse()
            .map_err(|_| EnvError::InvalidEnvironment)?;
        if it.next().is_some() || hi < lo {
            return Err(EnvError::InvalidEnvironment);
        }
        return Ok(Some(((lo as u64) << 32) | hi as u64));
    }
    if r.kind == Kind::Flag || r.kind == Kind::BitWidth {
        let (a, b) = if r.kind == Kind::Flag {
            ("0", "1")
        } else {
            ("4", "8")
        };
        if text != a && text != b {
            return Err(EnvError::InvalidEnvironment);
        }
    }
    parse_number(r, text).map(Some)
}

fn checked(name: &str, raw: Option<&str>) -> Result<Option<u64>> {
    parse(name, raw)
}

pub fn check(name: &str, raw: Option<&str>) -> Result<()> {
    checked(name, raw).map(|_| ())
}

pub fn value_bool(name: &str, raw: Option<&str>, default: bool) -> Result<bool> {
    Ok(checked(name, raw)?.map(|n| n != 0).unwrap_or(default))
}

pub fn value_u64(name: &str, raw: Option<&str>, default: u64) -> Result<u64> {
    Ok(checked(name, raw)?.unwrap_or(default))
}

pub fn value_u32(name: &str, raw: Option<&str>, default: u32) -> Result<u32> {
    Ok(checked(name, raw)?.map(|n| n as u32).unwrap_or(default))
}

pub fn value_i64(name: &str, raw: Option<&str>, default: i64) -> Result<i64> {
    Ok(checked(name, raw)?.map(|n| n as i64).unwrap_or(default))
}

pub fn value_f64(name: &str, raw: Option<&str>, default: f64) -> Result<f64> {
    Ok(checked(name, raw)?
        .map(f64::from_bits)
        .unwrap_or(default))
}

/// A `.path` setting's text, or None when unset or blank.
pub fn path(name: &str, raw: Option<&str>) -> Result<Option<String>> {
    let r = rule(name);
    debug_assert_eq!(r.kind, Kind::Path);
    if checked(name, raw)?.is_none() {
        return Ok(None);
    }
    Ok(Some(trim_chars(raw.unwrap(), r.trim).to_string()))
}

/// A `.range` setting's lo and hi, or None when unset or blank.
pub fn range(name: &str, raw: Option<&str>) -> Result<Option<(u32, u32)>> {
    let r = rule(name);
    debug_assert_eq!(r.kind, Kind::Range);
    let Some(n) = checked(name, raw)? else {
        return Ok(None);
    };
    Ok(Some(((n >> 32) as u32, n as u32)))
}

pub fn pair(name: &str, raw: Option<&str>) -> Result<Option<(u32, u32)>> {
    let r = rule(name);
    debug_assert_eq!(r.kind, Kind::Pair);
    let Some(n) = checked(name, raw)? else {
        return Ok(None);
    };
    Ok(Some(((n >> 32) as u32, n as u32)))
}

fn masked<E: Env + ?Sized>(r: &Rule, env: &E) -> bool {
    match r.alias_of {
        Some(canonical) => env.get(canonical).is_some(),
        None => false,
    }
}

/// One scope's rules in table order; the first malformed value is refused.
pub fn check_scope<E: Env + ?Sized>(scope: Scope, env: &E) -> Result<()> {
    for r in RULES {
        if r.matches(scope) && !masked(r, env) {
            checked(r.name, env.get(r.name).as_deref())?;
        }
    }
    Ok(())
}

fn escape_fmt_string(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\x7f' => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// A `.path` setting's text is never shown: a key pasted into it by mistake would reach the log.
pub fn describe(name: &str, raw: &str) -> String {
    let r = rule(name);
    if r.kind == Kind::Path {
        format!("{name}: expected {}", r.forms)
    } else {
        format!("{name}=\"{}\": expected {}", escape_fmt_string(raw), r.forms)
    }
}

/// Refusal for the DeepSeek scope, naming the first malformed value (paths are not echoed).
pub fn refusal_dsv41<E: Env + ?Sized>(env: &E) -> Option<String> {
    for r in RULES {
        if masked(r, env) {
            continue;
        }
        let Some(raw) = env.get(r.name) else {
            continue;
        };
        if parse(r.name, Some(&raw)).is_err() {
            return Some(describe(r.name, &raw));
        }
    }
    None
}

pub struct ProcessEnv;

impl Env for ProcessEnv {
    fn get(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }
}

/// The engine's parsed settings seen through the `Env` trait the pure planners take (`model_plan::*`): each
/// knob reads back the value the config parsed from the environment.
impl Env for tf_config::EngineConfig {
    fn get(&self, name: &str) -> Option<String> {
        Some(match name {
            "TF_DS_WAVES" => {
                if self.waves {
                    "1".to_string()
                } else {
                    "0".to_string()
                }
            }
            "TF_DS_2D_GU" => {
                if self.parity_gu {
                    "parity".to_string()
                } else {
                    "even".to_string()
                }
            }
            "TF_DS_PAR_ONE" => {
                if self.par_one {
                    "1".to_string()
                } else {
                    "0".to_string()
                }
            }
            "TF_DS_CLOCK_RATIO" => self.clock_ratio.to_string(),
            _ => return None,
        })
    }
}
