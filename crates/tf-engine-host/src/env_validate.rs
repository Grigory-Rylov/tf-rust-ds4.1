//! Validate optional DeepSeek settings before opening resources.
//! Mirrors `env_validate.zig` (pure host part).

use crate::environment::{self, Env, EnvError, ProcessEnv, Result, Scope};
use crate::lookup;

/// TF_EXPERIMENTAL stays at the model/server admission gates; other DSV41 tools ignore it.
struct WithoutExperimental<'a, E: Env + ?Sized> {
    env: &'a E,
}

impl<E: Env + ?Sized> Env for WithoutExperimental<'_, E> {
    fn get(&self, name: &str) -> Option<String> {
        if name == "TF_EXPERIMENTAL" {
            return None;
        }
        self.env.get(name)
    }
}

/// Every `TF_DSV41_*` row and DeepSeek's cross-setting rules, parsed as each later reader parses it.
pub fn check<E: Env + ?Sized>(env: &E) -> Result<()> {
    environment::check_scope(Scope::Dsv41, &WithoutExperimental { env })?;
    lookup::check_copy_drafter(env)?;
    Ok(())
}

pub fn refusal<E: Env + ?Sized>(env: &E) -> Option<String> {
    if let Some(why) = environment::refusal_dsv41(&WithoutExperimental { env }) {
        return Some(why);
    }
    if lookup::check_copy_drafter(env).is_err() {
        return Some(lookup::COPY_DRAFTER_LOOKUP_REFUSAL.to_string());
    }
    None
}

pub fn startup() -> Result<()> {
    check(&ProcessEnv)
}

/// Model admission retains the experimental gate's exact public refusal.
pub fn model_admission() -> Result<()> {
    let raw = ProcessEnv.get("TF_EXPERIMENTAL");
    environment::parse("TF_EXPERIMENTAL", raw.as_deref())
        .map_err(|_| EnvError::ExperimentalDeepSeekRequired)?;
    if raw.as_deref() != Some("deepseek") {
        return Err(EnvError::ExperimentalDeepSeekRequired);
    }
    Ok(())
}

/// The model's stall setting retains its seconds-to-nanoseconds conversion and overflow refusal.
pub fn stall_timeout_ns() -> Result<u64> {
    let raw = ProcessEnv.get("TF_DSV41_STALL_EXIT_S");
    let seconds = environment::value_u64("TF_DSV41_STALL_EXIT_S", raw.as_deref(), 0)
        .map_err(|_| EnvError::BadStallTimeout)?;
    seconds
        .checked_mul(1_000_000_000)
        .ok_or(EnvError::BadStallTimeout)
}

/// Engram's present blank cache count is invalid; unset keeps 65536.
pub fn engram_cache(raw: Option<&str>) -> Result<u32> {
    if let Some(text) = raw {
        if text
            .trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'))
            .is_empty()
        {
            return Err(EnvError::InvalidEnvironment);
        }
    }
    environment::value_u32("TF_DSV41_ENGRAM_CACHE", raw, 65536)
}

/// Empty and spaces-only profiling rows stay no-ops; other whitespace-only text keeps the legacy refusal.
pub fn profiling_rows(raw: Option<&str>) -> Result<Option<String>> {
    if let Some(text) = raw {
        if !text.trim_matches(' ').is_empty()
            && text
                .trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'))
                .is_empty()
        {
            return Err(EnvError::InvalidCharacter);
        }
    }
    environment::path("TF_DSV41_DECODE_TP_PROF_ROWS", raw)
}

/// BIAS_VL has always selected the bias when nonempty, including 0.
pub fn image_bias_env() -> Result<bool> {
    let raw = ProcessEnv.get("TF_DSV41_BIAS_VL");
    environment::check("TF_DSV41_BIAS_VL", raw.as_deref())?;
    Ok(raw.as_deref().is_some_and(|text| {
        !text
            .trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'))
            .is_empty()
    }))
}
