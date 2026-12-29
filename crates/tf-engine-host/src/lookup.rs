//! DeepSeek copy-drafter/lookup startup contract (pure host part of `draft/lookup.zig`).

use crate::environment::{self, Env, EnvError, Result};

pub const COPY_DRAFTER_LOOKUP_REFUSAL: &str =
    "TF_DSV41_COPY_DRAFTER=1 requires TF_DSV41_LOOKUP to be enabled";

/// Whether `TF_DSV41_LOOKUP` is enabled (None defaults to true; blank turns lookup drafts off).
pub fn lookup_enabled(raw: Option<&str>) -> Result<bool> {
    let blank_off = raw.is_some_and(|r| r.trim_matches(|c| c == ' ' || c == '\t').is_empty());
    if blank_off {
        return Ok(false);
    }
    environment::value_bool("TF_DSV41_LOOKUP", raw, true)
}

/// Refuses `TF_DSV41_COPY_DRAFTER=1` when `TF_DSV41_LOOKUP` is off or blank.
pub fn check_copy_drafter<E: Env + ?Sized>(env: &E) -> Result<(bool, bool)> {
    let copy_drafter = environment::value_bool(
        "TF_DSV41_COPY_DRAFTER",
        env.get("TF_DSV41_COPY_DRAFTER").as_deref(),
        false,
    )?;
    let lookup = lookup_enabled(env.get("TF_DSV41_LOOKUP").as_deref())?;
    if copy_drafter && !lookup {
        return Err(EnvError::InvalidEnvironment);
    }
    Ok((copy_drafter, lookup))
}
