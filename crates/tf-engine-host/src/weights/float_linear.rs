//! TF_DSV41_FLOAT_LINEAR: a projection a pack keeps as a float matrix alone, planned and run as that matrix.
//! Mirrors the pure parts of `float_linear.zig`.

use tf_config::Config;

use crate::block_widths::Widths;
use crate::serve_knobs;

/// The width table's names, under a block, of the projections `names.plainOf` covers.
pub const PROJECTIONS: [&str; 5] = ["wq_a", "comp_wkv", "comp_wgate", "ix_wk", "ix_wq_b"];

pub fn is_engram_wkv(w: &str) -> bool {
    w.ends_with(".engram.wkv")
}

/// Aligned FP8 Engram projection bytes: E4M3 codes rounded to 256 bytes, then per-row FP32 scales.
pub fn checked_engram_fp8_bytes(rows: usize, cols: usize) -> Option<usize> {
    let codes = rows.checked_mul(cols)?;
    let aligned = codes.checked_add(255)? & !255;
    aligned.checked_add(rows.checked_mul(4)?)
}

pub fn engram_fp8_bytes(rows: usize, cols: usize) -> usize {
    checked_engram_fp8_bytes(rows, cols).expect("engram fp8 byte size overflows usize")
}

/// `w` with every projection a backbone block may keep float at width 0, which `Widths::plain` reads.
pub fn float_widths(cfg: &Config, w: &Widths) -> Widths {
    let mut out = Widths {
        dense: w.dense.clone(),
        experts: w.experts.clone(),
        gm: w.gm.clone(),
        release: Default::default(),
    };
    for l in 0..cfg.layers {
        for proj in PROJECTIONS {
            if let Some(k2) = out.dense.get_mut(&format!("L{l}.attn.{proj}")) {
                *k2 = 0;
            }
        }
        if let Some(k2) = out.dense.get_mut(&format!("L{l}.engram.wkv")) {
            *k2 = 0;
        }
    }
    out
}

/// `aot-needs`: the width tables its programs are enumerated over, the second the setting's float projections.
pub fn tables<E: crate::environment::Env + ?Sized>(
    cfg: &Config,
    w: &Widths,
    get: &E,
) -> Result<Vec<Widths>, crate::knob_types::KnobError> {
    if !serve_knobs::float_linear(get)? {
        return Ok(vec![w.clone()]);
    }
    Ok(vec![w.clone(), float_widths(cfg, w)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engram_fp8_bytes_rounds_codes_and_adds_row_scales() {
        assert_eq!(engram_fp8_bytes(1, 1), 256 + 4);
        assert_eq!(engram_fp8_bytes(12800, 6144), (12800 * 6144) + 12800 * 4);
        assert!(is_engram_wkv("L1.engram.wkv"));
        assert!(!is_engram_wkv("L1.attn.wq_a"));
    }

    #[test]
    fn the_float_width_table_takes_a_backbone_blocks_five_projections_to_width_zero_only() {
        let cfg = Config::default();
        let mut w = Widths::default();
        for proj in PROJECTIONS {
            w.dense.insert(format!("L2.attn.{proj}"), 10);
            w.dense.insert(format!("L{}.attn.{proj}", cfg.layers), 10);
        }
        w.dense.insert("L2.attn.wkv".into(), 10);
        w.dense.insert("L2.engram.wkv".into(), 10);
        let f = float_widths(&cfg, &w);
        for proj in PROJECTIONS {
            assert!(f.plain(&format!("L2.attn.{proj}")));
            assert!(!f.plain(&format!("L{}.attn.{proj}", cfg.layers)));
            assert!(!w.plain(&format!("L2.attn.{proj}")));
        }
        assert!(f.plain("L2.engram.wkv"));
        assert!(!f.plain("L2.attn.wkv") && !f.plain("L2.attn.wq_b"));
    }

    #[test]
    fn aot_needs_enumerates_the_float_width_table_only_when_the_setting_is_set() {
        let cfg = Config::default();
        let mut w = Widths::default();
        w.dense.insert("L2.attn.wq_a".into(), 10);
        for (raw, count) in [(None, 1usize), (Some("0"), 1), (Some("1"), 2)] {
            let env = |name: &str| {
                (name == "TF_DSV41_FLOAT_LINEAR")
                    .then(|| raw.map(str::to_string))
                    .flatten()
            };
            let ts = tables(&cfg, &w, &env).unwrap();
            assert_eq!(ts.len(), count);
            assert!(!ts[0].plain("L2.attn.wq_a"));
            if count == 2 {
                assert!(ts[1].plain("L2.attn.wq_a"));
            }
        }
    }
}
