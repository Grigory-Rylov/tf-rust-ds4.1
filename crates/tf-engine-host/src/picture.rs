//! A picture for the vision tower, as DeepSeek's MIT reference (image_processor.py) and the served lane make it:
//! the image decoded to RGB as PIL's convert("RGB") gives it (PNG here: every colour type, bit depth and interlace),
//! its grid (plan_image_grid: the patch grid of the ViT and the token grid after the 3x3 aligner), ImageOps.pad to the
//! grid's pixel size (PIL's 8-bit BICUBIC resample of the image fitted inside, 127 grey around it), then each value
//! (v / 255 - 0.5) / 0.5 rounded to bf16, in patch order [patch][channel][row][column] (the ViT's linear patch embed
//! reads each patch flattened that way). Every step is integer or IEEE float math in the reference's order, so the
//! patches are the lane's byte for byte.
//!
//! Ported from `families/dsv41/picture.zig`.

/// The vision settings the grid depends on (config.json vision_config; DeepSeek-V4.1-Flash's values by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub patch: usize,
    pub ratio: usize,
    pub max_tokens: usize,
    pub min_pixels: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            patch: 14,
            ratio: 3,
            max_tokens: 1024,
            min_pixels: 544 * 544,
        }
    }
}

/// Packed RGB rows, w * h * 3 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

/// plan_image_grid's result: the padded pixel size (a whole number of patches each way), the ViT's patch grid and
/// the LLM's token grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Grid {
    pub best_h: usize,
    pub best_w: usize,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
}

impl Grid {
    /// num_image_tokens: [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END].
    pub fn span_tokens(&self) -> usize {
        self.n_llm_h * (self.n_llm_w + 1) + 2
    }

    pub fn patches(&self) -> usize {
        self.n_vit_h * self.n_vit_w
    }
}

/// The token types of an image span (image_token_types): IMAGE_START, then per row n_llm_w IMAGE and an
/// IMAGE_NEW_LINE, then IMAGE_END.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenType {
    Start = 0,
    Image = 1,
    Newline = 2,
    End = 3,
}

pub fn span_types(g: Grid, out: &mut [TokenType]) {
    assert_eq!(out.len(), g.span_tokens());
    let mut i = 0;
    out[i] = TokenType::Start;
    i += 1;
    for _ in 0..g.n_llm_h {
        for _ in 0..g.n_llm_w {
            out[i] = TokenType::Image;
            i += 1;
        }
        out[i] = TokenType::Newline;
        i += 1;
    }
    out[i] = TokenType::End;
}

/// Python's round() of a float: half to even.
pub fn py_round(x: f64) -> i64 {
    let f = x.floor();
    let d = x - f;
    let mut r = f;
    if d > 0.5 {
        r = f + 1.0;
    } else if d == 0.5 && f.rem_euclid(2.0) != 0.0 {
        r = f + 1.0;
    }
    r as i64
}

pub fn ceil_div(a: f64, b: f64) -> usize {
    (a / b).ceil() as usize
}

/// llm_grid: the token grid the aligner makes of a patch grid of this pixel size.
pub fn llm_grid(best_h: usize, best_w: usize, p: usize, r: usize) -> [usize; 2] {
    let fh = (best_h / p) as f64;
    let fw = (best_w / p) as f64;
    let fr = r as f64;
    [(fh / fr).ceil() as usize, (fw / fr).ceil() as usize]
}

pub fn span_of(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

/// solve_resize_ratio: the largest aspect-preserving pixel size whose token grid fits in max_tokens.
pub fn solve_resize_ratio(
    height: f64,
    width: f64,
    p: usize,
    r: usize,
    max_n: usize,
) -> [usize; 2] {
    let ratio = height / width;
    let max_w = (((max_n - 2) as f64) / ratio + 0.25).sqrt() - 0.5;
    let max_h = max_w * ratio;
    let cell = p * r;
    if max_w < 1.0 {
        return [(max_n - 2) / 2 * cell, cell];
    }
    if max_h < 1.0 {
        return [cell, (max_n - 3) * cell];
    }
    let fcell = cell as f64;
    let beta = (max_w.floor() * fcell / width).min(max_h.floor() * fcell / height);
    let fp = p as f64;
    [
        (height * beta / fp).floor() as usize * p,
        (width * beta / fp).floor() as usize * p,
    ]
}

/// plan_image_grid for an image of width x height pixels (max_wh_ratio unset, as this model's config has it).
pub fn plan(width0: usize, height0: usize, cfg: Config) -> Grid {
    let p = cfg.patch;
    let mut width = width0 as f64;
    let mut height = height0 as f64;
    let area = width0 * height0;
    if area > 0 && area < cfg.min_pixels {
        // ratio = (min_pixels / (width * height)) ** 0.5; width = int(width * ratio); height = int(height * ratio)
        let ratio = (cfg.min_pixels as f64 / area as f64).powf(0.5);
        width = (width * ratio).trunc();
        height = (height * ratio).trunc();
    }
    let fp = p as f64;
    let mut best_w = ceil_div(width, fp) * p;
    let mut best_h = ceil_div(height, fp) * p;
    let mut g = llm_grid(best_h, best_w, p, cfg.ratio);
    if span_of(g[0], g[1]) > cfg.max_tokens {
        let hw = solve_resize_ratio(height, width, p, cfg.ratio, cfg.max_tokens);
        best_h = hw[0];
        best_w = hw[1];
        g = llm_grid(best_h, best_w, p, cfg.ratio);
    }
    Grid {
        best_h,
        best_w,
        n_vit_h: best_h / p,
        n_vit_w: best_w / p,
        n_llm_h: g[0],
        n_llm_w: g[1],
    }
}

// ---------------------------------------------------------------------------------------------------- PNG

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotPng,
    BadPng,
    UnsupportedPng,
    TooLarge,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotPng => "not a PNG",
            Error::BadPng => "bad PNG",
            Error::UnsupportedPng => "unsupported PNG",
            Error::TooLarge => "PNG too large",
        })
    }
}

impl std::error::Error for Error {}

const SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

const CRC_TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

fn crc32(parts: &[&[u8]]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for part in parts {
        for &b in *part {
            c = CRC_TABLE[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
        }
    }
    !c
}

/// The pixel count the lane's PIL decodes at most before it refuses (DecompressionBombError past twice its
/// Image.MAX_IMAGE_PIXELS: 134,217,728 in the served lane).
pub const MAX_PIXELS: usize = 134_217_728;

/// The pixels an image's header declares (PNG's IHDR), or null.
pub fn pixels(data: &[u8]) -> Option<usize> {
    if data.len() < 24 || &data[0..8] != SIGNATURE {
        return None;
    }
    Some(be32(&data[16..20]) as usize * be32(&data[20..24]) as usize)
}

/// PNG bytes to RGB as PIL's open(...).convert("RGB") gives them: 8-bit samples as they are, 16-bit ones by their high
/// byte, grey of 1, 2 and 4 bits scaled to 0..255 (0 / 255, x 85, x 17), 16-bit grey clipped at 255 (PIL's I;16 to L),
/// palette indices through PLTE (missing entries black), alpha dropped. Chunk CRCs are checked, as PIL does.
pub fn decode_png(data: &[u8]) -> Result<Rgb, Error> {
    if data.len() < 8 || &data[0..8] != SIGNATURE {
        return Err(Error::NotPng);
    }
    let mut at = 8usize;
    let mut w = 0usize;
    let mut h = 0usize;
    let mut depth = 0u8;
    let mut ctype = 0u8;
    let mut interlace = 0u8;
    let mut palette = [[0u8; 3]; 256];
    let mut have_ihdr = false;
    let mut idat: Vec<u8> = Vec::new();
    loop {
        if at + 12 > data.len() {
            return Err(Error::BadPng);
        }
        let len = be32(&data[at..at + 4]) as usize;
        let kind = &data[at + 4..at + 8];
        if len > data.len() - at - 12 {
            return Err(Error::BadPng);
        }
        let body = &data[at + 8..at + 8 + len];
        let crc = be32(&data[at + 8 + len..at + 12 + len]);
        if crc32(&[kind, body]) != crc {
            return Err(Error::BadPng);
        }
        at += 12 + len;
        if kind == b"IHDR" {
            if len != 13 {
                return Err(Error::BadPng);
            }
            w = be32(&body[0..4]) as usize;
            h = be32(&body[4..8]) as usize;
            depth = body[8];
            ctype = body[9];
            if body[10] != 0 || body[11] != 0 || body[12] > 1 {
                return Err(Error::UnsupportedPng);
            }
            interlace = body[12];
            have_ihdr = true;
        } else if kind == b"PLTE" {
            if len % 3 != 0 || len > 768 {
                return Err(Error::BadPng);
            }
            for i in 0..len / 3 {
                palette[i] = [body[3 * i], body[3 * i + 1], body[3 * i + 2]];
            }
        } else if kind == b"IDAT" {
            idat.extend_from_slice(body);
        } else if kind == b"IEND" {
            break;
        }
    }
    if !have_ihdr || w == 0 || h == 0 {
        return Err(Error::BadPng);
    }
    if w * h > MAX_PIXELS {
        return Err(Error::TooLarge);
    }
    let channels: usize = match ctype {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err(Error::UnsupportedPng),
    };
    let ok_depth = match ctype {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        _ => matches!(depth, 8 | 16),
    };
    if !ok_depth {
        return Err(Error::UnsupportedPng);
    }
    let bits = channels * depth as usize;
    let bpp = (bits / 8).max(1);

    // the passes' filtered rows, inflated
    let zdata = miniz_oxide::inflate::decompress_to_vec_zlib(&idat).map_err(|_| Error::BadPng)?;

    // samples per pixel at full depth for the whole image: [h][w][channels] as u16
    let mut samples = vec![0u16; w * h * channels];
    const PASSES: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    const ONE: [(usize, usize, usize, usize); 1] = [(0, 0, 1, 1)];
    let list: &[(usize, usize, usize, usize)] = if interlace == 1 { &PASSES } else { &ONE };
    let mut off = 0usize;
    let mut prev: Vec<u8> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    for &(x0, y0, dx, dy) in list {
        if x0 >= w || y0 >= h {
            continue;
        }
        let pw = (w - x0 + dx - 1) / dx;
        let ph = (h - y0 + dy - 1) / dy;
        let stride = (pw * bits + 7) / 8;
        prev.resize(stride, 0);
        prev.fill(0);
        cur.resize(stride, 0);
        for row in 0..ph {
            if off + 1 + stride > zdata.len() {
                return Err(Error::BadPng);
            }
            let filter = zdata[off];
            let line = &zdata[off + 1..off + 1 + stride];
            off += 1 + stride;
            for i in 0..stride {
                let left = if i >= bpp { cur[i - bpp] } else { 0 };
                let up = prev[i];
                let ul = if i >= bpp { prev[i - bpp] } else { 0 };
                cur[i] = match filter {
                    0 => line[i],
                    1 => line[i].wrapping_add(left),
                    2 => line[i].wrapping_add(up),
                    3 => line[i].wrapping_add(((left as u16 + up as u16) / 2) as u8),
                    4 => line[i].wrapping_add(paeth(left, up, ul)),
                    _ => return Err(Error::BadPng),
                };
            }
            // samples of this row's pixels
            let y = y0 + row * dy;
            for col in 0..pw {
                let x = x0 + col * dx;
                for ch in 0..channels {
                    let k = col * channels + ch;
                    samples[(y * w + x) * channels + ch] = sample_at(&cur, k, depth);
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
    }

    let mut px = vec![0u8; w * h * 3];
    for i in 0..w * h {
        let s = &samples[i * channels..i * channels + channels];
        let rgb: [u8; 3] = match ctype {
            0 => {
                let v = grey(s[0], depth);
                [v, v, v]
            }
            2 | 6 => [hi(s[0], depth), hi(s[1], depth), hi(s[2], depth)],
            4 => {
                let v = hi(s[0], depth);
                [v, v, v]
            }
            3 => palette[(s[0] as usize).min(255)],
            _ => unreachable!(),
        };
        px[i * 3..i * 3 + 3].copy_from_slice(&rgb);
    }
    Ok(Rgb { w, h, px })
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i16 + b as i16 - c as i16;
    let pa = (p - a as i16).abs();
    let pb = (p - b as i16).abs();
    let pc = (p - c as i16).abs();
    if pa <= pb && pa <= pc {
        return a;
    }
    if pb <= pc {
        return b;
    }
    c
}

/// Sample k of a row at this bit depth (most significant bits first).
fn sample_at(row: &[u8], k: usize, depth: u8) -> u16 {
    match depth {
        16 => ((row[2 * k] as u16) << 8) | row[2 * k + 1] as u16,
        8 => row[k] as u16,
        _ => {
            let d = depth as usize;
            let per = 8 / d;
            let byte = row[k / per];
            let shift = 8 - d * (k % per + 1);
            let mask = ((1u16 << d) - 1) as u8;
            ((byte >> shift) & mask) as u16
        }
    }
}

/// A colour sample to 8 bits: the high byte of a 16-bit one.
fn hi(v: u16, depth: u8) -> u8 {
    if depth == 16 {
        (v >> 8) as u8
    } else {
        v as u8
    }
}

/// A grey sample to 8 bits as PIL's modes give it: "1" (0 / 255), "L;2" (x 85), "L;4" (x 17), "L", and "I;16" whose
/// conversion to L clips at 255.
fn grey(v: u16, depth: u8) -> u8 {
    match depth {
        1 => {
            if v != 0 {
                255
            } else {
                0
            }
        }
        2 => (v * 85) as u8,
        4 => (v * 17) as u8,
        8 => v as u8,
        _ => v.min(255) as u8,
    }
}

// ---------------------------------------------------------------------------------------------- PIL resample

const PRECISION_BITS: i64 = 32 - 8 - 2;

fn bicubic(x0: f64) -> f64 {
    let a = -0.5;
    let x = x0.abs();
    if x < 1.0 {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if x < 2.0 {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    }
    0.0
}

/// precompute_coeffs (Resample.c) with BICUBIC's support 2: each output pixel's first input pixel, its count and
/// fixed-point weights (normalize_coeffs_8bpc).
struct Coeffs {
    ksize: usize,
    bounds: Vec<usize>, // [out][2]: xmin, count
    k: Vec<i32>,        // [out][ksize]
}

impl Coeffs {
    fn init(in_size: usize, in0: f64, in1: f64, out_size: usize) -> Coeffs {
        let support0 = 2.0;
        let scale = (in1 - in0) / out_size as f64;
        let filterscale = scale.max(1.0);
        let support = support0 * filterscale;
        let ksize = (support.ceil() as usize) * 2 + 1;
        let mut bounds = vec![0usize; out_size * 2];
        let mut k = vec![0i32; out_size * ksize];
        let mut kk = vec![0f64; ksize];
        for xx in 0..out_size {
            let center = in0 + (xx as f64 + 0.5) * scale;
            let ss = 1.0 / filterscale;
            // (int)(center - support + 0.5), clamped: C truncation toward zero
            let mut xmin_i = (center - support + 0.5).trunc() as i64;
            if xmin_i < 0 {
                xmin_i = 0;
            }
            let mut xmax_i = (center + support + 0.5).trunc() as i64;
            if xmax_i > in_size as i64 {
                xmax_i = in_size as i64;
            }
            xmax_i -= xmin_i;
            let xmin = xmin_i as usize;
            let xmax = xmax_i.max(0) as usize;
            let mut ww = 0.0f64;
            for x in 0..xmax {
                let wv = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
                kk[x] = wv;
                ww += wv;
            }
            for x in 0..xmax {
                if ww != 0.0 {
                    kk[x] /= ww;
                }
            }
            for x in xmax..ksize {
                kk[x] = 0.0;
            }
            for x in 0..ksize {
                let v = kk[x] * ((1i64 << PRECISION_BITS) as f64);
                // (int)(-0.5 + v) for negatives, (int)(0.5 + v) otherwise: truncation toward zero
                k[xx * ksize + x] =
                    (if kk[x] < 0.0 { -0.5 + v } else { 0.5 + v }).trunc() as i32;
            }
            bounds[2 * xx] = xmin;
            bounds[2 * xx + 1] = xmax;
        }
        Coeffs { ksize, bounds, k }
    }
}

/// clip8: the sum's integer part (an arithmetic shift) clamped to 0..255.
fn clip8(ss: i64) -> u8 {
    let v = ss >> PRECISION_BITS;
    v.clamp(0, 255) as u8
}

/// One BICUBIC pass over RGB rows: horizontal (input rows y0.. of the source, out w_out x h_out) or vertical.
fn pass_h(src: &Rgb, y0: usize, out: &mut Rgb, c: &Coeffs) {
    for yy in 0..out.h {
        let row = &src.px[(yy + y0) * src.w * 3..];
        for xx in 0..out.w {
            let xmin = c.bounds[2 * xx];
            let xmax = c.bounds[2 * xx + 1];
            let k = &c.k[xx * c.ksize..];
            let mut s = [1i64 << (PRECISION_BITS - 1); 3];
            for x in 0..xmax {
                for ch in 0..3 {
                    s[ch] += row[(x + xmin) * 3 + ch] as i64 * k[x] as i64;
                }
            }
            for ch in 0..3 {
                out.px[(yy * out.w + xx) * 3 + ch] = clip8(s[ch]);
            }
        }
    }
}

fn pass_v(src: &Rgb, out: &mut Rgb, c: &Coeffs) {
    for yy in 0..out.h {
        let ymin = c.bounds[2 * yy];
        let ymax = c.bounds[2 * yy + 1];
        let k = &c.k[yy * c.ksize..];
        for xx in 0..out.w {
            let mut s = [1i64 << (PRECISION_BITS - 1); 3];
            for y in 0..ymax {
                for ch in 0..3 {
                    s[ch] += src.px[((y + ymin) * src.w + xx) * 3 + ch] as i64 * k[y] as i64;
                }
            }
            for ch in 0..3 {
                out.px[(yy * out.w + xx) * 3 + ch] = clip8(s[ch]);
            }
        }
    }
}

/// ImagingResampleInner with BICUBIC over the box (x0, y0, x1, y1) of the source: the horizontal pass first (on the
/// rows the vertical one reads), then the vertical one, each only when that side changes (Resample.c's need_horizontal
/// and need_vertical, compared as it compares them).
fn resample_box(src: &Rgb, xsize: usize, ysize: usize, box_: [f64; 4]) -> Rgb {
    let need_h = xsize != src.w || box_[0] != 0.0 || box_[2] != xsize as f64;
    let need_v = ysize != src.h || box_[1] != 0.0 || box_[3] != ysize as f64;
    let ch = Coeffs::init(src.w, box_[0], box_[2], xsize);
    let mut cv = Coeffs::init(src.h, box_[1], box_[3], ysize);
    let ybox_first = cv.bounds[0];
    let ybox_last = cv.bounds[ysize * 2 - 2] + cv.bounds[ysize * 2 - 1];
    let mut owned: Option<Rgb> = None;
    if need_h {
        for i in 0..ysize {
            cv.bounds[i * 2] -= ybox_first;
        }
        let th = ybox_last - ybox_first;
        let mut tmp = Rgb {
            w: xsize,
            h: th,
            px: vec![0u8; xsize * th * 3],
        };
        pass_h(src, ybox_first, &mut tmp, &ch);
        owned = Some(tmp);
    }
    if need_v {
        let cur: &Rgb = owned.as_ref().unwrap_or(src);
        let mut out = Rgb {
            w: cur.w,
            h: ysize,
            px: vec![0u8; cur.w * ysize * 3],
        };
        pass_v(cur, &mut out, &cv);
        return out;
    }
    if let Some(o) = owned {
        return o;
    }
    Rgb {
        w: src.w,
        h: src.h,
        px: src.px.clone(),
    }
}

/// Image.resize(size, BICUBIC) of an RGB image (the whole source as the box), with PIL's two steps for a source more
/// than 100 times taller than wide being shortened.
pub fn resize(src: &Rgb, w: usize, h: usize) -> Rgb {
    if w == src.w && h == src.h {
        return Rgb {
            w,
            h,
            px: src.px.clone(),
        };
    }
    let fw = src.w as f64;
    let fh = src.h as f64;
    if src.h > src.w * 100 && h < src.h {
        let tall = resample_box(src, src.w, h, [0.0, 0.0, fw, fh]);
        return resample_box(&tall, w, h, [0.0, 0.0, fw, h as f64]);
    }
    resample_box(src, w, h, [0.0, 0.0, fw, fh])
}

/// ImageOps.pad(image, (w, h), color=(127, 127, 127)): contain() (the aspect kept, Python's round of the scaled side),
/// then pasted centred (Python's round of half the gap) on a grey canvas.
pub fn pad(src: &Rgb, w: usize, h: usize) -> Rgb {
    let im_ratio = src.w as f64 / src.h as f64;
    let dest_ratio = w as f64 / h as f64;
    let mut cw = w;
    let mut chh = h;
    if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            let nh = py_round(src.h as f64 / src.w as f64 * w as f64) as usize;
            if nh != h {
                chh = nh;
            }
        } else {
            let nw = py_round(src.w as f64 / src.h as f64 * h as f64) as usize;
            if nw != w {
                cw = nw;
            }
        }
    }
    let fit = resize(src, cw, chh);
    if fit.w == w && fit.h == h {
        return fit;
    }
    let mut px = vec![127u8; w * h * 3];
    let mut x0 = 0usize;
    let mut y0 = 0usize;
    if fit.w != w {
        x0 = py_round((w - fit.w) as f64 * 0.5) as usize;
    } else {
        y0 = py_round((h - fit.h) as f64 * 0.5) as usize;
    }
    for y in 0..fit.h {
        px[((y + y0) * w + x0) * 3..][..fit.w * 3]
            .copy_from_slice(&fit.px[y * fit.w * 3..][..fit.w * 3]);
    }
    Rgb { w, h, px }
}

/// f32 to bf16, round to nearest even (torch's .to(torch.bfloat16)).
pub fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1) >> 16) as u16
}

/// The ViT's input of a padded image: n_vit_h * n_vit_w patches of [3][patch][patch] bf16, each value
/// (v / 255 - 0.5) / 0.5 in f32 (the reference's numpy / torch float32 steps).
pub fn patchify(img: &Rgb, p: usize) -> Vec<u16> {
    let nh = img.h / p;
    let nw = img.w / p;
    let mut out = vec![0u16; nh * nw * 3 * p * p];
    let mut lut = [0u16; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        let x: f32 = v as f32 / 255.0;
        *slot = bf16((x - 0.5) / 0.5);
    }
    for ph in 0..nh {
        for pw in 0..nw {
            let base = (ph * nw + pw) * 3 * p * p;
            for c in 0..3 {
                for py in 0..p {
                    for px in 0..p {
                        let y = ph * p + py;
                        let x = pw * p + px;
                        out[base + (c * p + py) * p + px] =
                            lut[img.px[(y * img.w + x) * 3 + c] as usize];
                    }
                }
            }
        }
    }
    out
}

/// A picture: its grid and its patches (owned).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub grid: Grid,
    pub patches: Vec<u16>,
}

/// decode (load_image): bytes to the ViT's patches and the grids.
pub fn picture(data: &[u8], cfg: Config) -> Result<Picture, Error> {
    let rgb = decode_png(data)?;
    Ok(from_rgb(&rgb, cfg))
}

/// load_image after its decode: the decoded RGB planned, padded and cut into the ViT's patches.
pub fn from_rgb(rgb: &Rgb, cfg: Config) -> Picture {
    let grid = plan(rgb.w, rgb.h, cfg);
    let padded = pad(rgb, grid.best_w, grid.best_h);
    Picture {
        grid,
        patches: patchify(&padded, cfg.patch),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_of_the_vision_gates_images_as_the_reference_plans_them() {
        let cfg = Config::default();
        // (w, h) -> best_w, best_h, n_vit_h, n_vit_w, n_llm_h, n_llm_w (py/vfix.py on the reference)
        const CASES: [[usize; 8]; 7] = [
            [560, 400, 644, 462, 33, 46, 11, 16],
            [420, 520, 490, 616, 44, 35, 15, 12],
            [400, 300, 630, 476, 34, 45, 12, 15],
            [120, 2000, 140, 2226, 159, 10, 53, 4],
            [640, 240, 896, 336, 24, 64, 8, 22],
            [16, 16, 546, 546, 39, 39, 13, 13],
            [3000, 90, 3150, 98, 7, 225, 3, 75],
        ];
        for c in CASES {
            let g = plan(c[0], c[1], cfg);
            assert_eq!(c[2], g.best_w);
            assert_eq!(c[3], g.best_h);
            assert_eq!(c[4], g.n_vit_h);
            assert_eq!(c[5], g.n_vit_w);
            assert_eq!(c[6], g.n_llm_h);
            assert_eq!(c[7], g.n_llm_w);
        }
    }

    #[test]
    fn pythons_round_half_to_even() {
        assert_eq!(2, py_round(2.5));
        assert_eq!(4, py_round(3.5));
        assert_eq!(3, py_round(2.6));
        assert_eq!(0, py_round(0.5));
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(0x3f80, bf16(1.0));
        assert_eq!(0xbf80, bf16(-1.0));
        assert_eq!(0x3f81, bf16(f32::from_bits(0x3f80c000))); // above half: up
        assert_eq!(0x3f80, bf16(f32::from_bits(0x3f808000))); // half, even: down
    }

    #[test]
    fn a_spans_token_types() {
        let g = Grid {
            best_h: 0,
            best_w: 0,
            n_vit_h: 0,
            n_vit_w: 0,
            n_llm_h: 2,
            n_llm_w: 3,
        };
        let mut t = [TokenType::Start; 10];
        span_types(g, &mut t);
        assert_eq!(
            [
                TokenType::Start,
                TokenType::Image,
                TokenType::Image,
                TokenType::Image,
                TokenType::Newline,
                TokenType::Image,
                TokenType::Image,
                TokenType::Image,
                TokenType::Newline,
                TokenType::End,
            ],
            t
        );
    }

    // A 2x2 RGB PNG (8-bit, non-interlaced): red, green / blue, grey 127.
    const PNG_2X2_RGB: [u8; 76] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfd,
        0xd4, 0x9a, 0x73, 0x00, 0x00, 0x00, 0x13, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8,
        0xcf, 0xc0, 0xc0, 0x00, 0xc2, 0x0c, 0xff, 0xeb, 0xeb, 0xeb, 0x01, 0x1c, 0xee, 0x04, 0x7b,
        0x96, 0x97, 0x54, 0xda, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60,
        0x82,
    ];

    #[test]
    fn decodes_a_small_png() {
        let rgb = decode_png(&PNG_2X2_RGB).unwrap();
        assert_eq!(2, rgb.w);
        assert_eq!(2, rgb.h);
        assert_eq!(
            vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 127, 127, 127],
            rgb.px
        );
        assert_eq!(Some(4), pixels(&PNG_2X2_RGB));
        assert_eq!(None, pixels(b"not a png"));
        assert_eq!(Err(Error::NotPng), decode_png(b"not a png"));
    }
}
