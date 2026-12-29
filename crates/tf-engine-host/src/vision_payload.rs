//! A prepared image's payload: its grid (six u32 little-endian: best_h, best_w, n_vit_h, n_vit_w, n_llm_h, n_llm_w)
//! then its patches (bf16, picture.patchify's order), the patches 16-byte aligned.
//!
//! Ported from the payload framing in `families/dsv41/vision.zig`.

use crate::picture;
use crate::vision_plan::{PayloadGrid, VisionPlanError, HEADER_BYTES};

/// A prepared image: its grid and its ViT patches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedImage {
    pub grid: PayloadGrid,
    pub patches: Vec<u16>,
}

impl PreparedImage {
    /// The payload bytes: the grid header, then each patch as little-endian u16.
    pub fn payload(&self) -> Vec<u8> {
        let header = self.grid.encode();
        let mut out = Vec::with_capacity(header.len() + self.patches.len() * 2);
        out.extend_from_slice(&header);
        for &p in &self.patches {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out
    }

    /// Read a payload back; validates the header, exact length and span limit first.
    pub fn decode(payload: &[u8], patch_in: usize) -> Result<Self, VisionPlanError> {
        let grid = PayloadGrid::validate_payload(payload, patch_in)?;
        let body = &payload[HEADER_BYTES..];
        let patches = body
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok(Self { grid, patches })
    }
}

/// load_image after its decode: the decoded RGB planned, padded and cut into the ViT's patches.
pub fn prepare(rgb: &picture::Rgb, cfg: picture::Config) -> PreparedImage {
    let pic = picture::from_rgb(rgb, cfg);
    let g = pic.grid;
    PreparedImage {
        grid: PayloadGrid {
            best_h: g.best_h,
            best_w: g.best_w,
            n_vit_h: g.n_vit_h,
            n_vit_w: g.n_vit_w,
            n_llm_h: g.n_llm_h,
            n_llm_w: g.n_llm_w,
        },
        patches: pic.patches,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision_plan::MAX_SPAN;

    fn tiny_rgb() -> picture::Rgb {
        picture::Rgb {
            w: 16,
            h: 16,
            px: (0..16 * 16 * 3).map(|i| (i % 251) as u8).collect(),
        }
    }

    #[test]
    fn prepare_small_rgb_and_payload_roundtrip() {
        let cfg = picture::Config {
            min_pixels: 0,
            ..picture::Config::default()
        };
        let rgb = tiny_rgb();
        let img = prepare(&rgb, cfg);
        assert_eq!(
            img.grid,
            PayloadGrid {
                best_h: 28,
                best_w: 28,
                n_vit_h: 2,
                n_vit_w: 2,
                n_llm_h: 1,
                n_llm_w: 1,
            }
        );
        assert_eq!(img.patches.len(), 4 * 3 * 14 * 14);
        assert_eq!(img.grid.span_tokens(), 4);
        assert!(img.grid.span_tokens() <= MAX_SPAN);

        let payload = img.payload();
        assert_eq!(payload.len(), img.grid.payload_len(crate::vit_plan::PATCH_IN));
        assert_eq!(payload.len(), HEADER_BYTES + img.patches.len() * 2);
        assert_eq!(&payload[..HEADER_BYTES], &img.grid.encode());
        assert_eq!(HEADER_BYTES % 16, 0);
        assert_eq!(
            u16::from_le_bytes(payload[HEADER_BYTES..HEADER_BYTES + 2].try_into().unwrap()),
            img.patches[0]
        );
        let decoded = PreparedImage::decode(&payload, crate::vit_plan::PATCH_IN).unwrap();
        assert_eq!(decoded, img);
    }

    #[test]
    fn decode_rejects_bad_lengths() {
        let cfg = picture::Config {
            min_pixels: 0,
            ..picture::Config::default()
        };
        let rgb = tiny_rgb();
        let img = prepare(&rgb, cfg);
        let payload = img.payload();
        assert_eq!(
            PreparedImage::decode(&payload[..HEADER_BYTES - 1], crate::vit_plan::PATCH_IN),
            Err(VisionPlanError::TooShort)
        );
        assert_eq!(
            PreparedImage::decode(&payload[..payload.len() - 1], crate::vit_plan::PATCH_IN),
            Err(VisionPlanError::BadLength)
        );
        let mut long = payload.clone();
        long.push(0);
        assert_eq!(
            PreparedImage::decode(&long, crate::vit_plan::PATCH_IN),
            Err(VisionPlanError::BadLength)
        );
    }
}
