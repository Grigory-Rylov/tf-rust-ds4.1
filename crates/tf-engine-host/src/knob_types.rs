//! Option types the block and forward options carry: the fused dense prefill GEMM's choices,
//! the x3gm v2 mode, and the pfdense kernel-shape heuristic.
//! Mirrors `knob_types.zig` + `kernels_shapes.zig`'s `pfd` block.

use tf_json::Value;

use crate::environment;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnobError {
    #[error("BadTable")]
    BadTable,
    #[error("InvalidEnvironment")]
    InvalidEnvironment,
    #[error("Io")]
    Io,
}

pub type Result<T, E = KnobError> = std::result::Result<T, E>;

/// TF_DSV41_GM_V2 (gm2pf.zig): prefill's routed experts on x3gm v2; off: v1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GmMode {
    Off,
    One,
    Split,
}

/// The SMs the dense prefill heuristic prices waves on, on every GPU.
pub const PFD_SMS: usize = 48;

pub const PFD_K2S: [u32; 4] = [8, 10, 12, 16];

/// `DSV41_PFD_CFGS`: `(BM, WM, WN, KS, NST)` by id.
pub const PFD_CFGS: [[u32; 5]; 8] = [
    [128, 2, 4, 2, 3],
    [128, 2, 4, 2, 4],
    [128, 4, 2, 2, 3],
    [64, 2, 2, 2, 4],
    [64, 1, 4, 2, 4],
    [128, 2, 4, 2, 2],
    [32, 1, 4, 2, 4],
    [256, 4, 2, 2, 3],
];

/// `pfdense.heuristic` (no sweep table): largest BM that fills >= 1 wave of `sms`.
pub fn pfd_heuristic(k: usize, n: usize, k2: u32, m: usize, sms: usize) -> [usize; 2] {
    let nb = n / 128;
    let c128 = if k2 == 10 { 5 } else { 0 };
    if k % (16 * PFD_CFGS[c128][3] as usize) == 0 && ((m + 127) / 128) * nb >= sms {
        return [c128, 8];
    }
    if k % (16 * PFD_CFGS[4][3] as usize) == 0 && ((m + 63) / 64) * nb >= sms {
        return [4, 8];
    }
    if k % (16 * PFD_CFGS[6][3] as usize) == 0 {
        return [6, 8];
    }
    [c128, 8]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PfDenseEntry {
    pub k: u32,
    pub n: u32,
    pub cfg: u32,
    pub group: u32,
    pub small: Option<u32>,
    pub small_rows: u32,
}

/// The fused dense prefill GEMM's choices (pfdense.pick): an override, the JSON table, else the heuristic.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PfDense {
    pub entries: Vec<PfDenseEntry>,
    /// TF_DSV41_PF_DENSE_CFG: `(id, group)` for every shape.
    pub override_cfg: Option<[u32; 2]>,
}

impl PfDense {
    /// `pfdense.why_not`'s shape and width rules (the codebook is mul1 for every dense group).
    pub fn eligible(k: i64, n: i64, k2: u32, lanes: bool) -> bool {
        let widths: &[u32] = if lanes {
            &[8, 10, 12]
        } else {
            &[8, 10, 12, 16]
        };
        if !widths.contains(&k2) {
            return false;
        }
        k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0
    }

    /// `(cfg, group)` for an `[m, k] @ [k, n]` call: override, table, else heuristic.
    pub fn pick(&self, k: usize, n: usize, k2: u32, m: usize) -> [u32; 2] {
        let mut got = self.override_cfg;
        if got.is_none() {
            for e in &self.entries {
                if e.k as usize != k || e.n as usize != n {
                    continue;
                }
                let c = if e.small.is_some() && m <= e.small_rows as usize {
                    e.small.unwrap()
                } else {
                    e.cfg
                };
                got = Some([c, e.group]);
                break;
            }
        }
        if let Some(g) = got {
            if (g[0] as usize) < PFD_CFGS.len()
                && k % (16 * PFD_CFGS[g[0] as usize][3] as usize) == 0
            {
                return g;
            }
        }
        let h = pfd_heuristic(k, n, k2, m, PFD_SMS);
        [h[0] as u32, h[1] as u32]
    }

    fn field(o: &tf_json::Object, name: &str) -> Result<Option<u32>> {
        let Some(v) = o.get(name.as_bytes()) else {
            return Ok(None);
        };
        match v {
            Value::Int(bytes) => {
                let s = std::str::from_utf8(bytes).map_err(|_| KnobError::BadTable)?;
                s.parse::<u32>()
                    .map(Some)
                    .map_err(|_| KnobError::BadTable)
            }
            _ => Err(KnobError::BadTable),
        }
    }

    /// `pfdense._table_file`: `{"K,N": {"cfg": id, "group": g, "small": id, "small_rows": r}}`.
    pub fn parse_table(json: &[u8]) -> Result<Vec<PfDenseEntry>> {
        let parsed = tf_json::parse_text(json).map_err(|_| KnobError::BadTable)?;
        let object = parsed.as_object().ok_or(KnobError::BadTable)?;
        let mut out = Vec::with_capacity(object.len());
        for (key, value) in object.iter() {
            let key = std::str::from_utf8(key).map_err(|_| KnobError::BadTable)?;
            let mut ks = key.split(',');
            let k = ks
                .next()
                .ok_or(KnobError::BadTable)?
                .trim_matches(' ')
                .parse::<u32>()
                .map_err(|_| KnobError::BadTable)?;
            let n = ks
                .next()
                .ok_or(KnobError::BadTable)?
                .trim_matches(' ')
                .parse::<u32>()
                .map_err(|_| KnobError::BadTable)?;
            let o = value.as_object().ok_or(KnobError::BadTable)?;
            let cfg = Self::field(o, "cfg")?.ok_or(KnobError::BadTable)?;
            let group = Self::field(o, "group")?.unwrap_or(8);
            let small = Self::field(o, "small")?;
            let small_rows = Self::field(o, "small_rows")?.unwrap_or(0);
            out.push(PfDenseEntry {
                k,
                n,
                cfg,
                group,
                small,
                small_rows,
            });
        }
        Ok(out)
    }

    pub fn parse_override(raw: &str) -> Result<[u32; 2]> {
        debug_assert_eq!(
            environment::rule("TF_DSV41_PF_DENSE_CFG").max as usize + 1,
            PFD_CFGS.len()
        );
        let pair = environment::pair("TF_DSV41_PF_DENSE_CFG", Some(raw))
            .map_err(|_| KnobError::InvalidEnvironment)?
            .ok_or(KnobError::InvalidEnvironment)?;
        Ok([pair.0, pair.1])
    }
}
