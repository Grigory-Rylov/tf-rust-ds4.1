//! Images on rank 0 for the served lane's vision path: an image's bytes into its picture on the request's thread
//! (decoded, planned, padded and cut into the ViT's patches as the lane's `decode` makes them, `picture.rs`), and the
//! picture into its span's rows on the lane host's thread at the prompt pass (the tower's encode and span rows,
//! `vit.rs`), which the model then hands to the text model.
//!
//! Mirrors `families/dsv41/vision.zig`, with the model's pieces passed as [`VisionDeps`] instead of a pointer to the
//! Zig `Model`.

use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_memory::DeviceBuffer;
use crate::cuda_runtime::Stream;
use crate::exact::Exact;
use crate::cublas::Blas;
use crate::fmha;
use self::picture::{Config, Grid, Rgb};
use self::pil::{Decoded, Pil};
use self::vit::{Tower, VitError};

/// A prepared image's payload: its grid (six u32, little-endian: best_h, best_w, n_vit_h, n_vit_w, n_llm_h, n_llm_w)
/// then its patches (bf16, `picture::patchify`'s order).
pub const HEADER_BYTES: usize = 32;

/// The span a picture can take at most (the aligner rows, a newline each row, the delimiters).
pub const MAX_SPAN: usize = 4096;

/// The placeholder the template renders for each image.
pub const PLACEHOLDER: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";

/// What the tower opens on, the pieces of the model it uses.
pub struct VisionDeps<'a> {
    pub driver: &'a Driver,
    pub stream: &'a Stream<'a>,
    pub exact: &'a Exact<'a>,
    pub blas: &'a Blas,
    pub blas_workspace: u64,
    pub model_dir: &'a Path,
    pub kit_dir: &'a Path,
    /// The checkpoint reads images: `layers.0.ffn.gate.bias_vl` was loaded.
    pub has_vision_bias: bool,
    /// The config's image token id (the span's placeholder).
    pub image_token: u32,
}

#[derive(thiserror::Error, Debug)]
pub enum VisionError {
    #[error("this checkpoint reads images: its kit (TF_DS_KIT) needs vision/torch_fmha_sm120.cubin and vision/gate_bias_vl.safetensors")]
    NoVisionKit,
    #[error("{0}")]
    BadImage(String),
    #[error("bad image payload")]
    BadImagePayload,
    #[error("{0}")]
    Vit(#[from] VitError),
    #[error("CUDA error: {0:?}")]
    Cuda(#[from] CudaError),
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error)}/// A prepared picture: its span's token count and its payload (grid header, then patches).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub tokens: usize,
    pub payload: Vec<u8>,
}

pub struct Vision<'a> {
    driver: &'a Driver,
    stream: &'a Stream<'a>,
    cfg: Config,
    tower: Tower<'a>,
    span: DeviceBuffer<'a>,
    scratch: DeviceBuffer<'a>,
    pil: Arc<Mutex<Option<Pil>>>,
    token: u32,
}

/// The CPU half of the vision path (decode, plan, patchify): `prepare` runs on request threads while the engine
/// thread runs [`Vision::rows`] on the GPU tower, so the two never share a `&mut`; the Pillow child is behind a
/// mutex shared with the tower's `Vision`.
pub struct VisionCpu {
    cfg: Config,
    pil: Arc<Mutex<Option<Pil>>>,
}

impl VisionCpu {
    /// The image's bytes into its prepared payload (the picture decoded, planned, padded and patchified).
    pub fn prepare(&self, bytes: &[u8]) -> Result<Prepared, VisionError> {
        let rgb = self.decode(bytes)?;
        let pic = picture::from_rgb(&rgb, self.cfg);
        let g = pic.grid;
        let mut payload = vec![0u8; HEADER_BYTES + pic.patches.len() * 2];
        for (i, x) in [g.best_h, g.best_w, g.n_vit_h, g.n_vit_w, g.n_llm_h, g.n_llm_w]
            .into_iter()
            .enumerate()
        {
            payload[i * 4..i * 4 + 4].copy_from_slice(&(x as u32).to_le_bytes());
        }
        for (i, p) in pic.patches.iter().enumerate() {
            payload[HEADER_BYTES + i * 2..HEADER_BYTES + i * 2 + 2].copy_from_slice(&p.to_le_bytes());
        }
        Ok(Prepared {
            tokens: g.span_tokens(),
            payload,
        })
    }

    /// The image's RGB as the lane's Pillow decodes it: `picture.rs`'s PNG, else Pillow's own (the refusal in the
    /// lane's words on `BadImage`).
    fn decode(&self, bytes: &[u8]) -> Result<Rgb, VisionError> {
        match picture::decode_png(bytes) {
            Ok(rgb) => return Ok(rgb),
            Err(picture::Error::TooLarge) => {
                return Err(VisionError::BadImage(format!(
                    "Image size ({} pixels) exceeds limit of {} pixels, decompression bomb DOS attack.",
                    picture::pixels(bytes).unwrap_or(0),
                    picture::MAX_PIXELS
                )));
            }
            Err(_) => {} // not a PNG this decoder reads: Pillow's
        }
        let mut guard = self.pil.lock().unwrap_or_else(|e| e.into_inner());
        let p = guard.as_mut().ok_or_else(|| {
            VisionError::BadImage(
                "image input: cannot identify image file (no Pillow on this server for formats other than PNG)"
                    .to_string(),
            )
        })?;
        match p.decode(bytes) {
            Ok(Decoded::Rgb(rgb)) => Ok(rgb),
            Ok(Decoded::Refused(m)) => Err(VisionError::BadImage(m)),
            Err(e) => {
                eprintln!("{{\"vision\": \"Pillow's child failed ({e})\"}}");
                Err(VisionError::BadImage(
                    "image input: the image decoder failed".to_string(),
                ))
            }
        }
    }
}

impl<'a> Vision<'a> {
    /// The tower on the model's stream, its weights from the checkpoint, torch's attention cubin from the kit's
    /// `vision/`, and its workspace for the largest picture.
    pub fn open(deps: VisionDeps<'a>) -> Result<Vision<'a>, VisionError> {
        let cfg = Config::default();
        let cubin_path = deps.kit_dir.join("vision").join(fmha::CUBIN_FILE);
        let cubin = match std::fs::read(&cubin_path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(VisionError::NoVisionKit),
            Err(e) => return Err(VisionError::Io(e)),
        };
        if !deps.has_vision_bias {
            return Err(VisionError::NoVisionKit);
        }
        let mut tower = Tower::open(
            deps.driver,
            deps.stream,
            deps.model_dir,
            &cubin,
            tf_kernels::DSV41_OPS,
            deps.exact,
            deps.blas,
            deps.blas_workspace,
        )?;
        tower.reserve(cfg.max_tokens * cfg.ratio * cfg.ratio, cfg.max_tokens)?;
        let span = DeviceBuffer::alloc(deps.driver, MAX_SPAN * vit::model_dim * 2)?;
        let scratch = DeviceBuffer::alloc(deps.driver, MAX_SPAN * 8 + 4096)?;
        let pil = match Pil::start() {
            Ok(p) => {
                eprintln!(
                    "{{\"vision\": \"Pillow {} decodes the formats other than PNG\"}}",
                    p.version_text()
                );
                Some(p)
            }
            Err(e) => {
                eprintln!(
                    "{{\"vision\": \"no Pillow ({e}): images other than PNG are refused\"}}"
                );
                None
            }
        };
        Ok(Vision {
            driver: deps.driver,
            stream: deps.stream,
            cfg,
            tower,
            span,
            scratch,
            pil: Arc::new(Mutex::new(pil)),
            token: deps.image_token,
        })
    }

    /// The CPU half for the request threads (a share of this tower's config and Pillow child).
    pub fn cpu(&self) -> VisionCpu {
        VisionCpu {
            cfg: self.cfg,
            pil: Arc::clone(&self.pil),
        }
    }

    /// The config's image token id (the template's placeholder's id).
    pub fn token(&self) -> u32 {
        self.token
    }

    /// The template's image placeholder.
    pub fn placeholder(&self) -> &'static str {
        PLACEHOLDER
    }

    /// The image's bytes into its prepared payload (the picture decoded, planned, padded and patchified).
    pub fn prepare(&self, bytes: &[u8]) -> Result<Prepared, VisionError> {
        self.cpu().prepare(bytes)
    }

    /// A prepared picture's span rows bf16 [tokens, 5120] appended to `out` (the tower on the model's stream, then the
    /// rows to the host); its span's tokens.
    pub fn rows(&mut self, payload: &[u8], out: &mut Vec<u8>) -> Result<usize, VisionError> {
        if payload.len() < HEADER_BYTES {
            return Err(VisionError::BadImagePayload);
        }
        let mut x = [0usize; 6];
        for (i, f) in x.iter_mut().enumerate() {
            *f = u32::from_le_bytes(payload[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
        }
        let g = Grid {
            best_h: x[0],
            best_w: x[1],
            n_vit_h: x[2],
            n_vit_w: x[3],
            n_llm_h: x[4],
            n_llm_w: x[5],
        };
        let n = g.patches();
        if payload.len() != HEADER_BYTES + n * vit::patch_in * 2 || g.span_tokens() > MAX_SPAN {
            return Err(VisionError::BadImagePayload);
        }
        let mut patches = Vec::with_capacity(n);
        for chunk in payload[HEADER_BYTES..].chunks_exact(2) {
            patches.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        let at = self.tower.encode(g, &patches, None)?;
        self.tower
            .span_rows(g, at, self.span.ptr(), self.scratch.ptr())?;
        let t = g.span_tokens();
        let bytes = t * vit::model_dim * 2;
        self.stream.synchronize()?;
        let from = out.len();
        out.resize(from + bytes, 0);
        self.span.download(0, &mut out[from..])?;
        let _ = self.driver;
        Ok(t)
    }
}

/// The grid a payload's 32-byte header carries.
pub fn payload_grid(header: &[u8]) -> Option<Grid> {
    if header.len() < HEADER_BYTES {
        return None;
    }
    let u = |i: usize| u32::from_le_bytes(header[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
    Some(Grid {
        best_h: u(0),
        best_w: u(1),
        n_vit_h: u(2),
        n_vit_w: u(3),
        n_llm_h: u(4),
        n_llm_w: u(5),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_payload_s_grid_reads_back() {
        let mut buf = [0u8; HEADER_BYTES];
        for (i, x) in [462u32, 644, 33, 46, 11, 16].into_iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        let g = payload_grid(&buf).unwrap();
        assert_eq!(g.n_llm_w, 16);
        let want = Grid {
            best_h: 462,
            best_w: 644,
            n_vit_h: 33,
            n_vit_w: 46,
            n_llm_h: 11,
            n_llm_w: 16,
        };
        assert_eq!(g, want);
        assert_eq!(g.span_tokens(), 189);
        assert_eq!(g.patches(), 33 * 46);
        assert_eq!(PLACEHOLDER, "<\u{ff5c}deepseek_image\u{ff5c}>");
    }
}

// Domain submodules.
pub mod image_opts;
pub mod picture;
pub mod pil;
pub mod vision_payload;
pub mod vision_plan;
pub mod vit;
pub mod vit_plan;
