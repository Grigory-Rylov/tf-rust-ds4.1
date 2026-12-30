//! What the open `/health` names besides the model: the release, the GPU backend and the GPU's own name.

/// Read once at startup; an empty field is left out of `/health`, and a test server given none names none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Identity {
    pub version: String,
    pub backend: String,
    pub device: String,
}

/// A binary's identity: its release always, its engine module's first backend, and the GPU `device` picks, if any.
pub fn of(version: &str, backends: &[&str], device: Option<&str>) -> Identity {
    Identity {
        version: version.to_string(),
        backend: backends.first().copied().unwrap_or("").to_string(),
        device: device.unwrap_or("").to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_takes_the_release_first_backend_and_device() {
        let id = of("1.0.0", &["cuda", "metal"], Some("GB10"));
        assert_eq!(
            id,
            Identity {
                version: "1.0.0".into(),
                backend: "cuda".into(),
                device: "GB10".into(),
            }
        );
        assert_eq!(of("1.0.0", &[], None), Identity {
            version: "1.0.0".into(),
            backend: "".into(),
            device: "".into(),
        });
    }
}
