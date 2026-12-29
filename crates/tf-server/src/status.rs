//! Health helpers that do not need a live engine: the vision sidecar state.
//! Mirrors `status_routes.zig` visionState.

/// The vision state a health reply names: sidecar ready/down, else `off` for dsv41-cuda, else absent.
pub fn vision_state(name: &str, sidecar_ready: Option<bool>) -> Option<&'static str> {
    if let Some(ready) = sidecar_ready {
        return Some(if ready { "ok" } else { "down" });
    }
    if name == "dsv41-cuda" {
        Some("off")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_health_reports_off_down_and_recovery_independently_of_text() {
        assert_eq!(vision_state("other", None), None);
        assert_eq!(vision_state("dsv41-cuda", None), Some("off"));
        assert_eq!(vision_state("dsv41-cuda", Some(false)), Some("down"));
        assert_eq!(vision_state("dsv41-cuda", Some(true)), Some("ok"));
        assert_eq!(vision_state("other", Some(true)), Some("ok"));
    }
}
