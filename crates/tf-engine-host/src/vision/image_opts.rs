//! The prefill's image settings: pure functions of the forward's image settings and a segment's ids.
//! Mirrors the pure host parts of `image_opts.zig`.

use crate::environment::{self, Env, EnvError};

/// The first virtual id of an image position; text ids sit below it.
pub const VBASE: u32 = 1 << 24;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageOptions {
    pub images: bool,
    pub bias: bool,
}

/// Both ranks need the same image settings for checkpoint loading and prefill.
/// Mirrors `image_opts.zig`: `bias` is gated by `images` (`images and imageBiasEnv()`); the independent
/// BIAS_VL check remains available as `env_validate::image_bias_env`.
pub fn from_env<E: Env + ?Sized>(get: &E) -> Result<ImageOptions, EnvError> {
    let images_raw = get.get("TF_DSV41_IMAGES");
    let images = environment::parse("TF_DSV41_IMAGES", images_raw.as_deref())? == Some(1);
    let bias_raw = get.get("TF_DSV41_BIAS_VL");
    environment::check("TF_DSV41_BIAS_VL", bias_raw.as_deref())?;
    let bias = images
        && bias_raw.as_deref().is_some_and(|text| {
            !text
                .trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'))
                .is_empty()
        });
    Ok(ImageOptions { images, bias })
}

pub fn is_vid(t: u32) -> bool {
    t >= VBASE
}

/// Whether a window's ids hold an image position.
pub fn has_image(ids: &[u32]) -> bool {
    ids.iter().any(|&t| is_vid(t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_options_read_native_and_bias_from_the_environment() {
        let env = |images: Option<&str>, bias: Option<&str>| {
            let images = images.map(str::to_string);
            let bias = bias.map(str::to_string);
            move |name: &str| match name {
                "TF_DSV41_IMAGES" => images.clone(),
                "TF_DSV41_BIAS_VL" => bias.clone(),
                _ => None,
            }
        };
        assert_eq!(from_env(&env(None, None)).unwrap(), ImageOptions::default());
        assert_eq!(
            from_env(&env(Some("0"), Some("1"))).unwrap(),
            ImageOptions {
                images: false,
                bias: false
            }
        );
        assert_eq!(
            from_env(&env(Some("native"), Some("1"))).unwrap(),
            ImageOptions {
                images: true,
                bias: true
            }
        );
        assert_eq!(
            from_env(&env(Some("native"), None)).unwrap(),
            ImageOptions {
                images: true,
                bias: false
            }
        );
        assert!(from_env(&env(Some("2"), None)).is_err());
        assert!(!has_image(&[1, 2, VBASE - 1]));
        assert!(has_image(&[1, VBASE + 7]));
    }
}
