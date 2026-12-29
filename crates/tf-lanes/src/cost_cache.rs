//! Timed costs are measured once per engine build, chip and model shape, then read back by later loads.
use std::path::PathBuf;

const MAGIC: &[u8] = b"TFWC2\n";

/// What the costs depend on: the running executable's bytes (the layout that wrote them) and the caller's parts.
pub fn key(parts: &[&str]) -> std::io::Result<[u8; 32]> {
    let exe = std::env::current_exe()?;
    let bytes = std::fs::read(exe)?;
    Ok(build_key(&bytes, parts))
}

fn build_key(exe: &[u8], parts: &[&str]) -> [u8; 32] {
    let mut h = Sha256::new();
    hash_part(&mut h, exe);
    for p in parts {
        hash_part(&mut h, p.as_bytes());
    }
    h.finalize()
}

/// The same parts without the executable: the last table any build measured on this chip and model shape.
pub fn reference_key(parts: &[&str]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"window costs reference\n");
    for p in parts {
        hash_part(&mut h, p.as_bytes());
    }
    h.finalize()
}

/// CUDA's existing reference keys delimit parts with newlines; keep their bytes across shared-cache builds.
pub fn cuda_reference_key(parts: &[&str]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"window costs reference\n");
    for p in parts {
        h.update(p.as_bytes());
        h.update(b"\n");
    }
    h.finalize()
}

fn hash_part(h: &mut Sha256, part: &[u8]) {
    h.update(&(part.len() as u64).to_le_bytes());
    h.update(part);
}

fn hex(k: &[u8; 32]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in k {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 15) as usize] as char);
    }
    out
}

fn path(k: [u8; 32], suffix: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let mut p = PathBuf::from(home);
    p.push(".cache/tensorfold/window-costs");
    p.push(format!("{}{}", hex(&k), suffix));
    Some(p)
}

/// The value kept for `k`, or null when none is kept or the file is not one of ours.
pub fn load<T: Copy>(k: [u8; 32]) -> Option<T> {
    let p = path(k, ".bin")?;
    let bytes = std::fs::read(p).ok()?;
    if bytes.len() > (1 << 20) {
        return None;
    }
    parse::<T>(&bytes)
}

fn parse<T: Copy>(bytes: &[u8]) -> Option<T> {
    if bytes.len() != MAGIC.len() + std::mem::size_of::<T>() || !bytes.starts_with(MAGIC) {
        return None;
    }
    // Raw native-layout copy, as Zig's `@memcpy(std.mem.asBytes(&value), ...)`.
    Some(unsafe { std::ptr::read_unaligned(bytes[MAGIC.len()..].as_ptr() as *const T) })
}

/// Keep `value` for `k`, written whole and renamed into place; a failure only costs the next load a measurement.
pub fn save<T: Copy>(k: [u8; 32], value: T) {
    let Some(p) = path(k, ".bin") else { return };
    let Some(dir) = p.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let mut temp_os = p.as_os_str().to_os_string();
    temp_os.push(format!(".{}.tmp", std::process::id()));
    let temp = PathBuf::from(temp_os);
    let mut bytes = Vec::with_capacity(MAGIC.len() + std::mem::size_of::<T>());
    bytes.extend_from_slice(MAGIC);
    let raw = unsafe {
        std::slice::from_raw_parts(&value as *const T as *const u8, std::mem::size_of::<T>())
    };
    bytes.extend_from_slice(raw);
    if std::fs::write(&temp, &bytes).is_err() {
        return;
    }
    if std::fs::rename(&temp, &p).is_err() {
        let _ = std::fs::remove_file(&temp);
    }
}

/// Minimal SHA-256 (FIPS 180-4), matching Zig's `std.crypto.hash.sha2.Sha256`.
struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    len: usize,
    total: u64,
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            len: 0,
            total: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.len > 0 {
            let need = 64 - self.len;
            if data.len() < need {
                self.buf[self.len..self.len + data.len()].copy_from_slice(data);
                self.len += data.len();
                return;
            }
            self.buf[self.len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.compress(&block);
            self.len = 0;
            data = &data[need..];
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total.wrapping_mul(8);
        self.update(&[0x80]);
        while self.len != 56 {
            self.update(&[0]);
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct V {
        n: u32,
        ms: [f64; 3],
    }

    #[test]
    fn a_kept_value_reads_back_whole_and_any_other_length_or_tag_is_refused() {
        let mut v: V = unsafe { std::mem::zeroed() };
        v.n = 3;
        v.ms = [33.56, 34.1, 37.3];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        let raw = unsafe {
            std::slice::from_raw_parts(&v as *const V as *const u8, std::mem::size_of::<V>())
        };
        bytes.extend_from_slice(raw);
        assert_eq!(parse::<V>(&bytes), Some(v));
        assert_eq!(parse::<V>(&bytes[..bytes.len() - 1]), None);
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert_eq!(parse::<V>(&bad), None);
    }

    #[test]
    fn shared_build_identity_separates_executable_backend_chip_and_model_shape() {
        let parts = ["nemotron-cuda", "NVIDIA GB10", "sm121 cuda13000 23/2688/131072/128/16384 draft1 own"];
        let k = build_key(b"engine-bytes", &parts);
        assert_eq!(
            hex(&k),
            "7bde80f25c6c8b5bc0ebeb0076bfcd874bf7d7d7382b12599b42c91b25e4b23f"
        );
        assert_ne!(k, build_key(b"other-engine", &parts));
        for i in 0..parts.len() {
            let mut changed = parts;
            changed[i] = "another part";
            assert_ne!(k, build_key(b"engine-bytes", &changed));
        }
        assert_ne!(build_key(b"e", &["ab", "c"]), build_key(b"e", &["a", "bc"]));
    }

    #[test]
    fn cuda_reference_identity_retains_the_existing_newline_delimited_hash() {
        let parts = ["nemotron-cuda", "NVIDIA GB10", "sm121 cuda13000 23/2688/131072/128/16384 draft1 own"];
        let k = cuda_reference_key(&parts);
        assert_eq!(
            hex(&k),
            "05bf67c358f200cc54686bcaa5890a607f39f392c8059d84314fdc24608102ff"
        );
        assert_ne!(k, reference_key(&parts));
    }
}
