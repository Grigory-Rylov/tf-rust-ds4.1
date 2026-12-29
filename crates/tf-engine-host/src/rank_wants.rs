//! The TP split as the tensors a rank loads, in the Python loader's order and with its keys.
//! Mirrors `families/dsv41/plan.zig` (Split, ExpertParts, Want, wants).

use tf_config::Config;

use crate::rank_cache::DType;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum WantError {
    #[error("UnsupportedDType")]
    UnsupportedDType,
    #[error("BadDraftLayers")]
    BadDraftLayers,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    pub rank: u32,
    pub world: u32,
    /// The 2D split's pair (node g = 2 p + r, `world` 2 inside the pair); None: plain TP over `world`.
    pub pair: Option<u32>,
    /// TF_DS_2D_DOWN: pair 0's blocks of the experts' down outputs (hidden / 128 of them; 20 is even).
    pub down0: usize,
    /// TF_DS_2D_GU=parity: each pair keeps half the rank's whole gate / up blocks of every expert.
    pub parity: bool,
}

impl Split {
    pub fn new(rank: u32, world: u32) -> Self {
        Self {
            rank,
            world,
            pair: None,
            down0: 20,
            parity: false,
        }
    }

    pub fn heads(self, c: &Config) -> usize {
        c.heads as usize / self.world as usize
    }

    pub fn groups(self, c: &Config) -> usize {
        c.o_groups as usize / self.world as usize
    }

    pub fn inter(self, c: &Config) -> usize {
        c.expert_width as usize / self.world as usize
    }

    pub fn vocab(self, c: &Config) -> usize {
        c.vocab as usize / self.world as usize
    }

    /// Engram wkv input rows a rank: its hash columns ((n-gram orders - 1) x heads over world) times the head width.
    pub fn engram_rows(self, c: &Config) -> usize {
        let ng = c.engram_max_ngram as usize;
        (ng - 1) * c.engram_heads as usize / self.world as usize * c.engram_head_dim as usize
    }

    pub fn range(self, per: usize) -> [usize; 2] {
        let r = self.rank as usize;
        [r * per, (r + 1) * per]
    }

    /// The pair's part of `r` in whole 128-column blocks: the first `first` (default the larger half) are pair 0's.
    pub fn cut(self, r: [usize; 2], first: Option<usize>) -> [usize; 2] {
        let n = (r[1] - r[0]) / 128;
        let mid = r[0] + first.unwrap_or((n + 1) / 2) * 128;
        if self.pair.expect("cut requires a pair") == 0 {
            [r[0], mid]
        } else {
            [mid, r[1]]
        }
    }

    /// The pair's part of `r` on a 2D split, else `r` (the plain TP slice).
    pub fn part(self, r: [usize; 2], first: Option<usize>) -> [usize; 2] {
        if self.pair.is_some() {
            self.cut(r, first)
        } else {
            r
        }
    }

    /// wq_b's output columns: the rank's heads (a 2D node: its pair's half of them).
    pub fn wq_b(self, c: &Config) -> [usize; 2] {
        self.part(self.range(self.heads(c) * c.head_dim as usize), None)
    }

    /// The heads here, (first, count): wq_b's columns in heads (the sinks' slice, the attention's heads).
    pub fn head_span(self, c: &Config) -> (usize, usize) {
        let q = self.wq_b(c);
        (q[0] / c.head_dim as usize, (q[1] - q[0]) / c.head_dim as usize)
    }

    /// wo_a's groups here, (first, count) (split2d.py wo_a_groups: a 2D node holds its pair's half of the rank's).
    pub fn wo_a_groups(self, c: &Config) -> (usize, usize) {
        let gl = self.groups(c);
        if let Some(p) = self.pair {
            (
                self.rank as usize * gl + p as usize * (gl / 2),
                gl / 2,
            )
        } else {
            (self.rank as usize * gl, gl)
        }
    }

    /// wo_b's output columns (None: all of them; its input rows are the rank's groups either way).
    pub fn wo_b_cols(self, c: &Config) -> Option<[usize; 2]> {
        if self.pair.is_some() {
            Some(self.cut([0, c.hidden as usize], None))
        } else {
            None
        }
    }

    /// The experts' parts: the rank's intermediate half, gate / up's columns of it here, down's output columns.
    pub fn expert_parts(self, c: &Config) -> ExpertParts {
        let half = self.range(self.inter(c));
        let dcols = if self.pair.is_some() {
            Some(self.cut([0, c.hidden as usize], Some(self.down0)))
        } else {
            None
        };
        if self.parity {
            if let Some(p) = self.pair {
                // split2d.py gate_up_main / gate_up_rest: half the blocks each, pair 0 first; the blocks after both
                let m = (half[1] - half[0]) / 128 / 2;
                let p = p as usize;
                let main = [half[0] + p * m * 128, half[0] + (p + 1) * m * 128];
                let rest = if half[0] + 2 * m * 128 < half[1] {
                    Some([half[0] + 2 * m * 128, half[1]])
                } else {
                    None
                };
                return ExpertParts {
                    half,
                    gu: main,
                    dcols,
                    rest,
                };
            }
        }
        ExpertParts {
            half,
            gu: self.part(half, None),
            dcols,
            rest: None,
        }
    }

    /// Engram wkv's output columns (None: all; its input rows are the rank's hash columns either way).
    pub fn engram_cols(self, c: &Config) -> Option<[usize; 2]> {
        if self.pair.is_some() {
            Some(self.cut([0, (c.hc_mult as usize + 1) * c.hidden as usize], None))
        } else {
            None
        }
    }

    /// The head's vocabulary columns here.
    pub fn head_cols(self, c: &Config) -> [usize; 2] {
        self.part(self.range(self.vocab(c)), None)
    }

    /// The same split at pair `p` (a 2D node's partner in its column pair: the same TP2 rank, the other pair).
    pub fn at_pair(self, p: u32) -> Self {
        Self {
            pair: Some(p),
            ..self
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertParts {
    pub half: [usize; 2],
    pub gu: [usize; 2],
    pub dcols: Option<[usize; 2]>,
    pub rest: Option<[usize; 2]>,
}

/// split2d.py rest_pair: the pair that computes expert e's rest columns on a parity split: routed experts by parity,
/// the shared expert (id n_routed) on pair 1.
pub fn rest_pair(e: usize, n_routed: usize) -> u32 {
    if e >= n_routed {
        1
    } else {
        (e % 2) as u32
    }
}

/// One tensor a rank loads: the loader's key, the dtype it is stored in (None: the checkpoint's own), and for an EXL3
/// trellis its K / 16 and N / 16 when the split fixes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Want {
    pub key: String,
    pub dtype: Option<DType>,
    pub k16: Option<usize>,
    pub n16: Option<usize>,
}

/// plain(name, dtype)'s key: f"{name}|{dtype}", the dtype as torch prints it.
pub fn plain_key(tensor: &str, dtype: Option<DType>) -> Result<String, WantError> {
    let t = match dtype {
        Some(DType::F32) => "torch.float32",
        Some(DType::F16) => "torch.float16",
        Some(_) => return Err(WantError::UnsupportedDType),
        None => "None",
    };
    Ok(format!("{tensor}|{t}"))
}

/// exl3_parts(prefix, cols, rows)'s key for one part ("tr", "suh" or "svh"); a range prints as Python's tuple.
pub fn part_key(
    prefix: &str,
    cols: Option<[usize; 2]>,
    rows: Option<[usize; 2]>,
    part: &str,
) -> String {
    let cs = match cols {
        Some(c) => format!("({}, {})", c[0], c[1]),
        None => "None".to_string(),
    };
    let rs = match rows {
        Some(r) => format!("({}, {})", r[0], r[1]),
        None => "None".to_string(),
    };
    format!("{prefix}|{cs}|{rs}|{part}")
}

struct Builder {
    out: Vec<Want>,
}

impl Builder {
    fn plain(&mut self, tensor: &str, dtype: Option<DType>) -> Result<(), WantError> {
        let key = plain_key(tensor, dtype)?;
        self.out.push(Want {
            key,
            dtype,
            k16: None,
            n16: None,
        });
        Ok(())
    }

    fn exl3(
        &mut self,
        prefix: &str,
        cols: Option<[usize; 2]>,
        rows: Option<[usize; 2]>,
        k: Option<usize>,
        n: Option<usize>,
    ) {
        let k16 = match rows {
            Some(r) => Some((r[1] - r[0]) / 16),
            None => k.map(|x| x / 16),
        };
        let n16 = match cols {
            Some(c) => Some((c[1] - c[0]) / 16),
            None => n.map(|x| x / 16),
        };
        for part in ["tr", "suh", "svh"] {
            let is_tr = part == "tr";
            self.out.push(Want {
                key: part_key(prefix, cols, rows, part),
                dtype: Some(if is_tr { DType::I16 } else { DType::F16 }),
                k16: if is_tr { k16 } else { None },
                n16: if is_tr { n16 } else { None },
            });
        }
    }
}

fn has_id(ids: &[u32], i: usize) -> bool {
    ids.contains(&(i as u32))
}

/// One block, a target layer (`layers.i`) or a DSpark stage (`mtp.j`, i = layers + j), as load_block takes it.
fn block(
    b: &mut Builder,
    c: &Config,
    s: Split,
    p: &str,
    i: usize,
    experts: usize,
) -> Result<(), WantError> {
    let d = c.hidden as usize;
    let gl = s.groups(c);
    for hc in ["hc_attn", "hc_ffn"] {
        for part in ["fn", "scale", "base"] {
            b.plain(&format!("{p}.{hc}_{part}"), Some(DType::F32))?;
        }
    }
    b.plain(&format!("{p}.attn_norm.weight"), None)?;
    b.plain(&format!("{p}.ffn_norm.weight"), None)?;
    b.exl3(
        &format!("{p}.attn.wq_a"),
        None,
        None,
        Some(d),
        Some(c.q_lora as usize),
    );
    b.plain(&format!("{p}.attn.q_norm.weight"), None)?;
    b.exl3(
        &format!("{p}.attn.wq_b"),
        Some(s.wq_b(c)),
        None,
        Some(c.q_lora as usize),
        None,
    );
    b.exl3(
        &format!("{p}.attn.wkv"),
        None,
        None,
        Some(d),
        Some(c.head_dim as usize),
    );
    b.plain(&format!("{p}.attn.kv_norm.weight"), None)?;
    b.plain(&format!("{p}.attn.attn_sink"), Some(DType::F32))?;
    // 2D: the pair's half of its rank's groups (split2d.py wo_a_groups)
    let ga = s.wo_a_groups(c);
    for g in ga.0..ga.0 + ga.1 {
        b.exl3(
            &format!("{p}.attn.wo_a.slice.{g}"),
            None,
            None,
            Some(c.heads as usize / c.o_groups as usize * c.head_dim as usize),
            Some(c.o_lora as usize),
        );
    }
    b.exl3(
        &format!("{p}.attn.wo_b"),
        s.wo_b_cols(c),
        Some(s.range(gl * c.o_lora as usize)),
        None,
        Some(d),
    );
    if has_id(&c.kv_sources, i) {
        b.exl3(
            &format!("{p}.attn.compressor.wkv"),
            None,
            None,
            Some(d),
            None,
        );
        b.plain(&format!("{p}.attn.compressor.norm.weight"), None)?;
        if c.compress_ratios.get(i).copied().unwrap_or(0) > 1 {
            b.exl3(
                &format!("{p}.attn.compressor.wgate"),
                None,
                None,
                Some(d),
                None,
            );
        }
    }
    if has_id(&c.index_sources, i) {
        b.exl3(
            &format!("{p}.attn.indexer.wq_b"),
            None,
            None,
            Some(c.q_lora as usize),
            None,
        );
        b.plain(&format!("{p}.attn.indexer.weights_proj.weight"), Some(DType::F32))?;
        if has_id(&c.kv_sources, i) {
            b.exl3(
                &format!("{p}.attn.indexer.wk"),
                None,
                None,
                Some(c.head_dim as usize),
                Some(c.index_dim as usize),
            );
            b.plain(&format!("{p}.attn.indexer.k_norm.weight"), None)?;
        }
    }
    b.plain(&format!("{p}.ffn.gate.weight"), Some(DType::F16))?;
    b.plain(&format!("{p}.ffn.gate.bias"), Some(DType::F32))?;
    // 2D: gate / up blocks 0-4 (pair 0) or 5-8 (pair 1) of the rank's 9 (TF_DS_2D_GU=first), down by output columns
    let xp = s.expert_parts(c);
    for e in 0..=experts {
        let ep = if e < experts {
            format!("{p}.ffn.experts.{e}")
        } else {
            format!("{p}.ffn.shared_experts")
        };
        b.exl3(&format!("{ep}.w1"), Some(xp.gu), None, Some(d), None);
        b.exl3(&format!("{ep}.w3"), Some(xp.gu), None, Some(d), None);
        b.exl3(
            &format!("{ep}.w2"),
            xp.dcols,
            Some(xp.half),
            None,
            Some(d),
        );
        if let Some(rc) = xp.rest {
            if rest_pair(e, experts) == s.pair.expect("rest requires a pair") {
                b.exl3(&format!("{ep}.w1"), Some(rc), None, Some(d), None);
                b.exl3(&format!("{ep}.w3"), Some(rc), None, Some(d), None);
            }
        }
    }
    if has_id(&c.engram_layers, i) {
        b.exl3(
            &format!("{p}.engram.wkv"),
            s.engram_cols(c),
            Some(s.range(s.engram_rows(c))),
            None,
            None,
        );
        b.plain(&format!("{p}.engram.q_weight"), Some(DType::F32))?;
        b.plain(&format!("{p}.engram.k_weight"), Some(DType::F32))?;
    }
    Ok(())
}

/// Every tensor rank `s` loads, in load order (`dspark`: the DSpark stages and heads too).
pub fn wants(c: &Config, s: Split, dspark: bool) -> Result<Vec<Want>, WantError> {
    let mut b = Builder { out: Vec::new() };
    b.plain("embed.weight", None)?;
    b.plain("norm.weight", None)?;
    b.exl3(
        "head",
        Some(s.head_cols(c)),
        None,
        Some(c.hidden as usize),
        None,
    );
    for i in 0..c.layers as usize {
        block(
            &mut b,
            c,
            s,
            &format!("layers.{i}"),
            i,
            c.experts as usize,
        )?;
    }
    if dspark && c.dspark_block > 0 {
        if c.mtp_layers == 0 {
            return Err(WantError::BadDraftLayers);
        }
        // DSpark stays TP2 inside the pair on a 2D split (weights.py _load_2d: load_block at world 2)
        let tp2 = Split::new(s.rank, s.world);
        for j in 0..c.mtp_layers as usize {
            block(
                &mut b,
                c,
                tp2,
                &format!("mtp.{j}"),
                c.layers as usize + j,
                c.dspark_experts as usize,
            )?;
        }
        let last = format!("mtp.{}", c.mtp_layers as usize - 1);
        b.exl3(
            "mtp.0.main_proj",
            None,
            None,
            Some(c.dspark_targets.len() * c.hidden as usize),
            Some(c.hidden as usize),
        );
        b.plain("mtp.0.main_norm.weight", None)?;
        b.plain(&format!("{last}.norm.weight"), None)?;
        b.plain(&format!("{last}.markov_head.embed.weight"), None)?;
        b.plain(&format!("{last}.markov_head.head.weight"), None)?;
        b.plain(&format!("{last}.confidence_head.proj.weight"), None)?;
    }
    Ok(b.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config::default()
    }

    #[test]
    fn a_ranks_tensors_in_load_order_and_python_keys() {
        let c = cfg();
        let w = wants(&c, Split::new(1, 2), true).unwrap();
        assert_eq!(w[0].key, "embed.weight|None");
        assert_eq!(w[2].key, "head|(64640, 129280)|None|tr");
        assert_eq!(w[2].n16, Some(4040));
        assert_eq!(w[5].key, "layers.0.hc_attn_fn|torch.float32");
        let mut seen_wq_b = false;
        let mut seen_down = false;
        let mut seen_engram = false;
        let mut wo_a = 0usize;
        for x in &w {
            if x.key == "layers.0.attn.wq_b|(16384, 32768)|None|tr" {
                seen_wq_b = x.n16 == Some(1024) && x.k16 == Some(80);
            }
            if x.key == "layers.3.ffn.experts.383.w2|None|(1152, 2304)|tr" {
                seen_down = x.k16 == Some(72) && x.n16 == Some(320);
            }
            if x.key == "layers.14.engram.wkv|None|(3072, 6144)|tr" {
                seen_engram = x.k16 == Some(192);
            }
            if x.key.starts_with("layers.0.attn.wo_a.slice.") && x.key.ends_with("|tr") {
                wo_a += 1;
            }
        }
        assert!(seen_wq_b && seen_down && seen_engram);
        assert_eq!(wo_a, 4);
        assert_eq!(w[w.len() - 1].key, "mtp.2.confidence_head.proj.weight|None");
    }

    #[test]
    fn each_split_tensors_ranges_tp2_and_a_2d_nodes_pair_parts() {
        let c = cfg();
        let t = Split::new(1, 2);
        assert_eq!(t.wq_b(&c), [16384, 32768]);
        assert_eq!(t.head_span(&c), (32, 32));
        assert_eq!(t.wo_a_groups(&c), (4, 4));
        assert_eq!(t.wo_b_cols(&c), None);
        assert_eq!(
            t.expert_parts(&c),
            ExpertParts {
                half: [1152, 2304],
                gu: [1152, 2304],
                dcols: None,
                rest: None
            }
        );
        assert_eq!(t.engram_cols(&c), None);
        assert_eq!(t.head_cols(&c), [64640, 129280]);

        let n3 = Split {
            pair: Some(1),
            ..Split::new(1, 2)
        };
        assert_eq!(n3.wq_b(&c), [24576, 32768]);
        assert_eq!(n3.head_span(&c), (48, 16));
        assert_eq!(n3.wo_a_groups(&c), (6, 2));
        assert_eq!(n3.wo_b_cols(&c), Some([2560, 5120]));
        assert_eq!(
            n3.expert_parts(&c),
            ExpertParts {
                half: [1152, 2304],
                gu: [1792, 2304],
                dcols: Some([2560, 5120]),
                rest: None
            }
        );
        assert_eq!(n3.engram_cols(&c), Some([12800, 25600]));
        assert_eq!(n3.head_cols(&c), [97024, 129280]);
        assert_eq!(
            n3.at_pair(0).expert_parts(&c),
            ExpertParts {
                half: [1152, 2304],
                gu: [1152, 1792],
                dcols: Some([0, 2560]),
                rest: None
            }
        );
        let n3p = Split {
            parity: true,
            ..n3
        };
        assert_eq!(
            n3p.expert_parts(&c),
            ExpertParts {
                half: [1152, 2304],
                gu: [1664, 2176],
                dcols: Some([2560, 5120]),
                rest: Some([2176, 2304])
            }
        );
        assert_eq!(
            n3p.at_pair(0).expert_parts(&c),
            ExpertParts {
                half: [1152, 2304],
                gu: [1152, 1664],
                dcols: Some([0, 2560]),
                rest: Some([2176, 2304])
            }
        );
        assert_eq!(rest_pair(10, 384), 0);
        assert_eq!(rest_pair(11, 384), 1);
        assert_eq!(rest_pair(384, 384), 1);
        assert_eq!(n3.at_pair(0).wo_a_groups(&c), (4, 2));
    }

    #[test]
    fn the_2d_split_node_2_keeps_pair_1s_blocks_and_dspark_stays_tp2() {
        let c = cfg();
        let w = wants(
            &c,
            Split {
                pair: Some(1),
                ..Split::new(0, 2)
            },
            true,
        )
        .unwrap();
        let tp2 = wants(&c, Split::new(0, 2), true).unwrap();
        assert_eq!(w.len(), tp2.len() - 2 * 3 * c.layers as usize);
        assert_eq!(w[2].key, "head|(32384, 64640)|None|tr");
        for k in [
            "layers.0.attn.wq_b|(8192, 16384)|None|tr",
            "layers.0.attn.wo_a.slice.2|None|None|tr",
            "layers.0.attn.wo_a.slice.3|None|None|tr",
            "layers.0.attn.wo_b|(2560, 5120)|(0, 4096)|tr",
            "layers.0.ffn.experts.0.w1|(640, 1152)|None|tr",
            "layers.0.ffn.experts.0.w2|(2560, 5120)|(0, 1152)|tr",
            "layers.1.engram.wkv|(12800, 25600)|(0, 3072)|tr",
            "mtp.0.attn.wq_b|(0, 16384)|None|tr",
            "mtp.0.attn.wo_a.slice.3|None|None|tr",
        ] {
            assert!(w.iter().any(|x| x.key == k), "missing {k}");
        }
        assert!(!w
            .iter()
            .any(|x| x.key == "layers.0.attn.wo_a.slice.1|None|None|tr"));
        let p0 = wants(
            &c,
            Split {
                pair: Some(0),
                ..Split::new(1, 2)
            },
            false,
        )
        .unwrap();
        assert!(p0.iter().any(|x| {
            x.key == "layers.5.ffn.shared_experts.w2|(0, 2560)|(1152, 2304)|tr"
        }));
    }
}
