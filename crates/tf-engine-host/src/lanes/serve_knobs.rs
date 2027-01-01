//! The served engine knobs the Zig engine reads under their shared names; every rank reads the same environment.
//! Mirrors `serve_knobs.zig`.

use tf_config::{Config, Mode};

use crate::environment::{self, Env, EnvError};
use crate::knob_types::{KnobError, PfDense};
use crate::longpf;

pub type Result<T, E = KnobError> = std::result::Result<T, E>;

fn env<T>(r: std::result::Result<T, EnvError>) -> Result<T> {
    r.map_err(|_| KnobError::InvalidEnvironment)
}

fn raw<E: Env + ?Sized>(get: &E, name: &str) -> Option<String> {
    get.get(name)
}

/// TF_DSV41_PF_DENSE (off | fused; 0 / no / false = off): the fused path's settings, None when off.
pub fn pf_dense<E: Env + ?Sized>(get: &E) -> Result<Option<PfDense>> {
    if !env(environment::value_bool(
        "TF_DSV41_PF_DENSE",
        raw(get, "TF_DSV41_PF_DENSE").as_deref(),
        false,
    ))? {
        return Ok(None);
    }
    let override_cfg = match raw(get, "TF_DSV41_PF_DENSE_CFG") {
        Some(v) => Some(PfDense::parse_override(&v)?),
        None => None,
    };
    let mut p = PfDense {
        entries: Vec::new(),
        override_cfg: override_cfg,
    };
    if let Some(path) = env(environment::path(
        "TF_DSV41_PF_DENSE_TABLE",
        raw(get, "TF_DSV41_PF_DENSE_TABLE").as_deref(),
    ))? {
        let bytes = std::fs::read(&path).map_err(|_| KnobError::Io)?;
        p.entries = PfDense::parse_table(&bytes)?;
    }
    Ok(Some(p))
}

/// TF_DSV41_PF_DENSE_FP8 (0 or 1, default on): the fused dense GEMM's FP8 QMMA fast path.
pub fn pf_dense_fp8<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_PF_DENSE_FP8",
        raw(get, "TF_DSV41_PF_DENSE_FP8").as_deref(),
        true,
    ))
}

/// pf4k.TARGET: the only prefill segment above 2,048 rows.
pub const PF4K_ROWS: u32 = 4096;

/// TF_DSV41_PF_4K ("0" or "1"): 4,096-row prefill segments, refused without TF_DSV41_PF_4K_MEMORY_OK=1.
pub fn pf4k<E: Env + ?Sized>(get: &E) -> Result<bool> {
    if !env(environment::value_bool(
        "TF_DSV41_PF_4K",
        raw(get, "TF_DSV41_PF_4K").as_deref(),
        false,
    ))? {
        return Ok(false);
    }
    if !env(environment::value_bool(
        "TF_DSV41_PF_4K_MEMORY_OK",
        raw(get, "TF_DSV41_PF_4K_MEMORY_OK").as_deref(),
        false,
    ))? {
        return Err(KnobError::InvalidEnvironment);
    }
    Ok(true)
}

/// A prompt segment's rows: min(TF_DSV41_PREFILL_CHUNK, _ROWS) on the 16-row grid, 32-2,048; 4,096 under PF_4K.
pub fn prefill_rows<E: Env + ?Sized>(get: &E) -> Result<Option<u32>> {
    let big = pf4k(get)?;
    let mut rows: Option<u32> = None;
    for name in ["TF_DSV41_PREFILL_CHUNK", "TF_DSV41_PREFILL_ROWS"] {
        let v = match env(environment::parse(name, raw(get, name).as_deref()))? {
            Some(v) => v,
            None => continue,
        };
        if (big && v != PF4K_ROWS as u64)
            || v < 32
            || (v > 2048 && !big)
            || v % 16 != 0
        {
            return Err(KnobError::InvalidEnvironment);
        }
        rows = Some(match rows {
            Some(r) => r.min(v as u32),
            None => v as u32,
        });
    }
    Ok(if big { Some(PF4K_ROWS) } else { rows })
}

/// TF_DSV41_PF_OVERLAP (unset / 0 / 1: off): a prefill segment's two exchanges a layer in this many row pieces (2-8).
pub fn pf_overlap<E: Env + ?Sized>(get: &E) -> Result<i64> {
    let v = env(environment::value_i64(
        "TF_DSV41_PF_OVERLAP",
        raw(get, "TF_DSV41_PF_OVERLAP").as_deref(),
        0,
    ))?;
    Ok(if v < 2 { 0 } else { v })
}

/// TF_DSV41_MHC_SITE_ROWS (unset / 0 off, else 256-4,096, a multiple of 16).
pub fn mhc_site_rows<E: Env + ?Sized>(get: &E) -> Result<i64> {
    env(environment::value_i64(
        "TF_DSV41_MHC_SITE_ROWS",
        raw(get, "TF_DSV41_MHC_SITE_ROWS").as_deref(),
        0,
    ))
}

/// TF_DSV41_GM_GU2 (0 / 1, with TF_DSV41_GM_V2=1).
pub fn gm_gu2<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_GM_GU2",
        raw(get, "TF_DSV41_GM_GU2").as_deref(),
        false,
    ))
}

/// TF_DSV41_DRAFT_CHAIN (0 / 1; unset or blank: host chain): DSpark's chain on the device.
pub fn draft_chain<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_DRAFT_CHAIN",
        raw(get, "TF_DSV41_DRAFT_CHAIN").as_deref(),
        false,
    ))
}

/// TF_DSV41_DRAFT_CHAIN_CUDA (0 / 1, default 1): the native CUDA chain kernel (reads gathered directly).
pub fn draft_chain_cuda<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_DRAFT_CHAIN_CUDA",
        raw(get, "TF_DSV41_DRAFT_CHAIN_CUDA").as_deref(),
        true,
    ))
}

/// TF_DSV41_MARKOV_FULL (0 / 1 / 2, default 2): the full-vocab keyed Markov-Gumbel chain (FULL3 / FULL3+FULL5).
pub fn markov_full<E: Env + ?Sized>(get: &E) -> Result<u8> {
    let v = env(environment::value_u32(
        "TF_DSV41_MARKOV_FULL",
        raw(get, "TF_DSV41_MARKOV_FULL").as_deref(),
        2,
    ))?;
    if v > 2 {
        return Err(KnobError::InvalidEnvironment);
    }
    Ok(v as u8)
}

/// TF_DSV41_MARKOV_FP8 (0 / 1, default 0): the rank-local FP8 E4M3+UE8M0 W2 table in FULL passes.
pub fn markov_fp8<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_MARKOV_FP8",
        raw(get, "TF_DSV41_MARKOV_FP8").as_deref(),
        false,
    ))
}

/// TF_DSV41_DS_DRAFT_NUC (0 / 1, default 1): the analytic K=64 draft nucleus inside FULL passes.
pub fn ds_draft_nuc<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_DS_DRAFT_NUC",
        raw(get, "TF_DSV41_DS_DRAFT_NUC").as_deref(),
        true,
    ))
}

/// TF_DSV41_DS_NUC_GAMMA (default 0): the soft survival penalty of the uncertified K=64 draft fallback.
pub fn ds_nuc_gamma<E: Env + ?Sized>(get: &E) -> Result<f64> {
    let v = env(environment::value_f64(
        "TF_DSV41_DS_NUC_GAMMA",
        raw(get, "TF_DSV41_DS_NUC_GAMMA").as_deref(),
        0.0,
    ))?;
    Ok(if v.is_finite() && v > 0.0 { v } else { 0.0 })
}

/// TF_DSV41_NUCLEUS (default 512; 0 disables the nucleus): candidates a nucleus row asks for.
pub fn nucleus<E: Env + ?Sized>(get: &E) -> Result<u32> {
    env(environment::value_u32(
        "TF_DSV41_NUCLEUS",
        raw(get, "TF_DSV41_NUCLEUS").as_deref(),
        512,
    ))
}

/// The draft proposal calibration knobs (`dspark.proposalCalibration`): alpha / beta, their tail overrides
/// (defaulting to them) and the draft top_p override (0 = unchanged).
pub fn proposal_cal<E: Env + ?Sized>(get: &E) -> Result<crate::dsv41_sampling::ProposalCal> {
    let a = env(environment::value_f64(
        "TF_DSV41_DRAFT_ALPHA",
        raw(get, "TF_DSV41_DRAFT_ALPHA").as_deref(),
        1.0,
    ))?;
    let b = env(environment::value_f64(
        "TF_DSV41_DRAFT_BETA",
        raw(get, "TF_DSV41_DRAFT_BETA").as_deref(),
        1.0,
    ))?;
    let at = match raw(get, "TF_DSV41_DRAFT_ALPHA_TAIL") {
        Some(v) => Some(env(environment::value_f64("TF_DSV41_DRAFT_ALPHA_TAIL", Some(&v), a))?),
        None => None,
    };
    let bt = match raw(get, "TF_DSV41_DRAFT_BETA_TAIL") {
        Some(v) => Some(env(environment::value_f64("TF_DSV41_DRAFT_BETA_TAIL", Some(&v), b))?),
        None => None,
    };
    let tp = env(environment::value_f64(
        "TF_DSV41_DRAFT_TOPP",
        raw(get, "TF_DSV41_DRAFT_TOPP").as_deref(),
        0.0,
    ))?;
    Ok(crate::dsv41_sampling::ProposalCal::from_raw(a, b, at, bt, tp))
}

/// TF_DSV41_GM_V2 (0 / 1 / split, default 1 = one): prefill's routed experts on x3gm v2; 0 = v1.
/// The Zig default is 0; the Rust engine defaults to the served environment's `GM_V2=1`.
pub fn gm_v2<E: Env + ?Sized>(get: &E) -> Result<crate::cuda::x3gm::GmMode> {
    let raw = raw(get, "TF_DSV41_GM_V2");
    crate::cuda::x3gm::GmMode::parse(raw.as_deref()).ok_or(KnobError::InvalidEnvironment)
}

/// TF_DSV41_DRAFT_GRAPHS (0 / 1 / device; unset or blank: host): DSpark's device candidate path. The Rust draft
/// pass's own graphs follow `TF_DS_GRAPHS`; this is read only so an explicit 0 keeps the device chain off like Zig.
pub fn draft_graphs<E: Env + ?Sized>(get: &E) -> Result<u8> {
    let v = env(environment::parse(
        "TF_DSV41_DRAFT_GRAPHS",
        raw(get, "TF_DSV41_DRAFT_GRAPHS").as_deref(),
    ))?;
    Ok(v.unwrap_or(0) as u8)
}

/// TF_DSV41_GM_V3 (0 / 1, default 1): prefill's x3gm through v3 (gm3_kernel); unset or 0: v2 (same bits).
pub fn gm_v3<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_GM_V3",
        raw(get, "TF_DSV41_GM_V3").as_deref(),
        true,
    ))
}

/// TF_DSV41_EXPERT_TOPP (unset or 0: off): the router's expert top-p prune (`router_gemv.cu`'s folded `Prune`);
/// (0, 1] keeps the row's K weights until the cumulative mass reaches `topp` (at least `min_k = 3`); anything else
/// is refused.
pub fn expert_topp<E: Env + ?Sized>(get: &E) -> Result<Option<f64>> {
    let Some(v) = raw(get, "TF_DSV41_EXPERT_TOPP") else {
        return Ok(None);
    };
    let x = env(environment::value_f64("TF_DSV41_EXPERT_TOPP", Some(&v), 0.0))?;
    if x == 0.0 {
        Ok(None)
    } else if x > 0.0 && x <= 1.0 {
        Ok(Some(x))
    } else {
        Err(KnobError::InvalidEnvironment)
    }
}

/// TF_DSV41_ROUTER (gemv | triton | auto; unset or blank: auto): the decode MoE's router. `auto` takes the native
/// gemv router when `router_gemv::DEFAULT_GEMV` is set or the top-p prune is requested, else the Triton route.
pub fn router<E: Env + ?Sized>(get: &E) -> Result<crate::cuda::router_gemv::RouterMode> {
    let raw = raw(get, "TF_DSV41_ROUTER");
    crate::cuda::router_gemv::RouterMode::parse(raw.as_deref()).ok_or(KnobError::InvalidEnvironment)
}

/// TF_DSV41_GATHER_BF16 (0 / 1, default 0): the TP partial-sum exchange rounds the local partial to bf16 (RNE)
/// before the all-gather and widens the gathered buffer back to fp32, halving the interconnect bytes (opt-in lossy).
pub fn gather_bf16<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_GATHER_BF16",
        raw(get, "TF_DSV41_GATHER_BF16").as_deref(),
        false,
    ))
}

/// TF_DSV41_SAMP_BATCH (0 / 1, default 0): batched keyed sampling segments (the Rust samples on the host).
pub fn samp_batch<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_SAMP_BATCH",
        raw(get, "TF_DSV41_SAMP_BATCH").as_deref(),
        false,
    ))
}

/// TF_DSV41_SAMPLED_CAL (toggle, default off): separate greedy/sampled calibration (the Rust has no tables).
pub fn sampled_cal<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_SAMPLED_CAL",
        raw(get, "TF_DSV41_SAMPLED_CAL").as_deref(),
        false,
    ))
}

/// TF_DSV41_PF_OVERLAP_SITE (0 / 1, with PF_OVERLAP >= 2).
pub fn pf_overlap_site<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_PF_OVERLAP_SITE",
        raw(get, "TF_DSV41_PF_OVERLAP_SITE").as_deref(),
        false,
    ))
}

/// TF_DSV41_PF_TBO (0 / 1, default 0).
pub fn pf_tbo<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_PF_TBO",
        raw(get, "TF_DSV41_PF_TBO").as_deref(),
        false,
    ))
}

/// TF_DSV41_PF_TBO_GM_SMS: the SMs x3gm's persistent grid covers at most, 8-48; 0: every SM.
pub const TBO_GM_SMS: u32 = 0;
pub fn pf_tbo_gm_sms<E: Env + ?Sized>(get: &E) -> Result<u32> {
    env(environment::value_u32(
        "TF_DSV41_PF_TBO_GM_SMS",
        raw(get, "TF_DSV41_PF_TBO_GM_SMS").as_deref(),
        TBO_GM_SMS,
    ))
}

/// TF_DSV41_STREAM_LAZY (0 / 1, default 0): long-context stream top-k scratch on demand.
pub fn stream_lazy<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_STREAM_LAZY",
        raw(get, "TF_DSV41_STREAM_LAZY").as_deref(),
        false,
    ))
}

/// TF_DSV41_STREAM_RB (unset / 0 off, 1, 2 or 4).
pub fn stream_rb<E: Env + ?Sized>(get: &E) -> Result<i64> {
    env(environment::value_i64(
        "TF_DSV41_STREAM_RB",
        raw(get, "TF_DSV41_STREAM_RB").as_deref(),
        0,
    ))
}

/// TF_DSV41_INDEX_BOUND (0 by default).
pub fn index_bound<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_INDEX_BOUND",
        raw(get, "TF_DSV41_INDEX_BOUND").as_deref(),
        false,
    ))
}

/// TF_DSV41_SHORT_IDX_SKIP (1 by default).
pub fn short_idx_skip<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_SHORT_IDX_SKIP",
        raw(get, "TF_DSV41_SHORT_IDX_SKIP").as_deref(),
        true,
    ))
}

/// TF_DSV41_PREFETCH_AHEAD (0 by default).
pub fn prefetch_ahead<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_PREFETCH_AHEAD",
        raw(get, "TF_DSV41_PREFETCH_AHEAD").as_deref(),
        false,
    ))
}

/// TF_DSV41_KV_NORM_STORE=1, default off.
pub fn kv_norm_store<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_KV_NORM_STORE",
        raw(get, "TF_DSV41_KV_NORM_STORE").as_deref(),
        false,
    ))
}

/// TF_DSV41_FLOAT_LINEAR=1, default off.
pub fn float_linear<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_FLOAT_LINEAR",
        raw(get, "TF_DSV41_FLOAT_LINEAR").as_deref(),
        false,
    ))
}

/// TF_DSV41_ROUTER_GROUP_ROT=1, default off.
pub fn router_group_rot<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_ROUTER_GROUP_ROT",
        raw(get, "TF_DSV41_ROUTER_GROUP_ROT").as_deref(),
        false,
    ))
}

/// TF_DSV41_ENGRAM_DEDUP (0 / 1, default 1): the prompt Engram path reads and decodes each distinct n-gram row once
/// and expands it to the chunk's positions; 0 reads and decodes every position's row in order.
pub fn engram_dedup<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_ENGRAM_DEDUP",
        raw(get, "TF_DSV41_ENGRAM_DEDUP").as_deref(),
        true,
    ))
}

/// TF_DSV41_X3LD_EPI (unset / 1 on, 0 off, else refused): the decode MoE's expert epilogues fused into the x3ld
/// expert streamer (`x3ld_epi.cu`). The Zig default is 0; the Rust engine defaults to the served environment's 1.
pub fn x3ld_epi<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_X3LD_EPI",
        raw(get, "TF_DSV41_X3LD_EPI").as_deref(),
        true,
    ))
}

/// TF_DSV41_X3LD_EPI_PD (1 or 2, default 2): the x3ld_epi launches' ring depth (PD).
pub fn x3ld_epi_pd<E: Env + ?Sized>(get: &E) -> Result<u32> {
    env(environment::value_u32(
        "TF_DSV41_X3LD_EPI_PD",
        raw(get, "TF_DSV41_X3LD_EPI_PD").as_deref(),
        2,
    ))
}

/// TF_DSV41_L2PF (off | bulk; unset / 0: off): the table-based L2 prefetch (the served env sets 1) with its per-site
/// budgets, pacing, delay and site knobs (`serve_knobs_apply.zig` + `l2pf.zig`'s settings). Off: the old
/// TF_DS_L2_PREFETCH path alone.
pub fn l2pf<E: Env + ?Sized>(get: &E) -> Result<crate::l2pf::Settings> {
    use crate::l2pf::{Mode, Settings};
    let mode = match env(environment::value_u32(
        "TF_DSV41_L2PF",
        raw(get, "TF_DSV41_L2PF").as_deref(),
        0,
    ))? {
        0 => Mode::Off,
        _ => Mode::Bulk,
    };
    let mut s = Settings {
        mode,
        ..Settings::default()
    };
    if mode == Mode::Off {
        return Ok(s);
    }
    fn mib(v: f64) -> u64 {
        ((v * 1024.0 * 1024.0).round() as u64) / 16 * 16
    }
    s.rows = env(environment::value_u32(
        "TF_DSV41_L2PF_ROWS",
        raw(get, "TF_DSV41_L2PF_ROWS").as_deref(),
        s.rows,
    ))?;
    let mb = env(environment::value_f64(
        "TF_DSV41_L2PF_MB",
        raw(get, "TF_DSV41_L2PF_MB").as_deref(),
        12.0,
    ))?;
    if mb > 0.0 {
        s.budget = mib(mb);
    }
    let mb = env(environment::value_f64(
        "TF_DSV41_L2PF_O_MB",
        raw(get, "TF_DSV41_L2PF_O_MB").as_deref(),
        0.0,
    ))?;
    if mb > 0.0 {
        s.budget_o = mib(mb);
    }
    let mb = env(environment::value_f64(
        "TF_DSV41_L2PF_F_MB",
        raw(get, "TF_DSV41_L2PF_F_MB").as_deref(),
        0.0,
    ))?;
    if mb > 0.0 {
        s.budget_f = mib(mb);
    }
    let mb = env(environment::value_f64(
        "TF_DSV41_L2PF_X_MB",
        raw(get, "TF_DSV41_L2PF_X_MB").as_deref(),
        0.0,
    ))?;
    if mb > 0.0 {
        s.budget_x = mib(mb);
    }
    let mb = env(environment::value_f64(
        "TF_DSV41_L2PF_HEAD_MB",
        raw(get, "TF_DSV41_L2PF_HEAD_MB").as_deref(),
        0.0,
    ))?;
    if mb > 0.0 {
        s.budget_head = mib(mb);
    }
    let us = env(environment::value_f64(
        "TF_DSV41_L2PF_DELAY_US",
        raw(get, "TF_DSV41_L2PF_DELAY_US").as_deref(),
        0.0,
    ))?;
    if us >= 0.0 {
        s.delay_ns = (us * 1000.0).round() as u64;
    }
    let kb = env(environment::value_f64(
        "TF_DSV41_L2PF_CHUNK_KB",
        raw(get, "TF_DSV41_L2PF_CHUNK_KB").as_deref(),
        32.0,
    ))?;
    if kb > 0.0 {
        s.chunk = ((kb * 1024.0).round() as u64).clamp(1, u32::MAX as u64) as u32;
    }
    let gbps = env(environment::value_f64(
        "TF_DSV41_L2PF_PACE_GBPS",
        raw(get, "TF_DSV41_L2PF_PACE_GBPS").as_deref(),
        150.0,
    ))?;
    if gbps > 0.0 {
        s.pace_gbps = gbps;
    }
    let ctas = env(environment::value_f64(
        "TF_DSV41_L2PF_PACE_CTAS",
        raw(get, "TF_DSV41_L2PF_PACE_CTAS").as_deref(),
        2.0,
    ))?;
    if ctas > 0.0 {
        s.pace_ctas = (ctas.round() as u64).max(1) as usize;
    }
    s.site_mask = env(environment::value_u32(
        "TF_DSV41_L2PF_SITE_MASK",
        raw(get, "TF_DSV41_L2PF_SITE_MASK").as_deref(),
        7,
    ))? as u8;
    s.ds_mask = env(environment::value_u32(
        "TF_DSV41_DS_L2PF_MASK",
        raw(get, "TF_DSV41_DS_L2PF_MASK").as_deref(),
        8,
    ))? as u8;
    s.o_no_ix = env(environment::value_bool(
        "TF_DSV41_L2PF_O_NO_IX",
        raw(get, "TF_DSV41_L2PF_O_NO_IX").as_deref(),
        false,
    ))?;
    s.f2 = env(environment::value_bool(
        "TF_DSV41_L2PF_F2",
        raw(get, "TF_DSV41_L2PF_F2").as_deref(),
        false,
    ))?;
    s.skip_ix = env(environment::value_bool(
        "TF_DSV41_L2PF_SKIP_IX",
        raw(get, "TF_DSV41_L2PF_SKIP_IX").as_deref(),
        true,
    ))?;
    s.x_reorder = env(environment::value_bool(
        "TF_DSV41_L2PF_X_REORDER",
        raw(get, "TF_DSV41_L2PF_X_REORDER").as_deref(),
        true,
    ))?;
    s.engram_late = env(environment::value_bool(
        "TF_DSV41_L2PF_ENGRAM_LATE",
        raw(get, "TF_DSV41_L2PF_ENGRAM_LATE").as_deref(),
        true,
    ))?;
    // the emitter's site lists: validated as the rules read them (the launches use SITE_MASK and DS_L2PF_MASK)
    for name in [
        "TF_DSV41_L2PF_SITES",
        "TF_DSV41_L2PF_PACE_SITES",
        "TF_DSV41_L2PF_AT",
    ] {
        env(environment::parse(name, raw(get, name).as_deref()))?;
    }
    Ok(s)
}

/// TF_DSV41_CUDA_FUSE_DEC (0 off, unset / 1 on).
pub fn cuda_fuse_dec<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_CUDA_FUSE_DEC",
        raw(get, "TF_DSV41_CUDA_FUSE_DEC").as_deref(),
        true,
    ))
}

/// TF_DSV41_ENGRAM_WKV_FP8 (unset / 0 off, 1 on).
pub fn engram_wkv_fp8<E: Env + ?Sized>(get: &E) -> Result<bool> {
    env(environment::value_bool(
        "TF_DSV41_ENGRAM_WKV_FP8",
        raw(get, "TF_DSV41_ENGRAM_WKV_FP8").as_deref(),
        false,
    ))
}

/// The decode R1 set (ATTN_SPLIT=4 and seven switches at 1), or TF_DSV41_R1 (wins): R1 runs whole or not at all.
pub fn r1<E: Env + ?Sized>(get: &E) -> Result<bool> {
    if let Some(v) = raw(get, "TF_DSV41_R1") {
        return env(environment::value_bool("TF_DSV41_R1", Some(&v), false));
    }
    let names = [
        "TF_DSV41_ATTN_SPLIT",
        "TF_DSV41_ATTN_ROPE",
        "TF_DSV41_MHC_TAIL",
        "TF_DSV41_MHC_DEFER",
        "TF_DSV41_MOE_BF16",
        "TF_DSV41_PRUNE_KIT",
        "TF_DSV41_RG_PRUNE",
        "TF_DSV41_RMS_FOLD",
    ];
    let mut set = 0usize;
    let mut served = 0usize;
    for (i, n) in names.iter().enumerate() {
        if let Some(v) = raw(get, n) {
            set += 1;
            if v.trim_matches(' ') == if i == 0 { "4" } else { "1" } {
                served += 1;
            }
        }
    }
    let _ = set;
    Ok(served == names.len())
}

/// TF_DSV41_MHC_PFDEC: unset / 0 off, else the fewest rows (1-64) a window's mixing mHC sites take mhc_pf at.
pub fn mhc_pf_rows<E: Env + ?Sized>(get: &E) -> Result<i64> {
    env(environment::value_i64(
        "TF_DSV41_MHC_PFDEC",
        raw(get, "TF_DSV41_MHC_PFDEC").as_deref(),
        0,
    ))
}

/// TF_DSV41_INDEX_BUDGET_MIB (1-4,096): the indexer's scores and sort keys a launch.
pub fn index_budget<E: Env + ?Sized>(get: &E) -> Result<Option<i64>> {
    let Some(v) = env(environment::parse(
        "TF_DSV41_INDEX_BUDGET_MIB",
        raw(get, "TF_DSV41_INDEX_BUDGET_MIB").as_deref(),
    ))?
    else {
        return Ok(None);
    };
    Ok(Some((v as i64) << 20))
}

/// block_prefill's stream threshold (TF_DSV41_INDEX_STREAM_MIN, 4,096 visible keys).
pub const STREAM_MIN: i64 = 4096;

/// The long-prompt stream top-k's scratch the buffer plan holds for `limit` positions and `rows`-row segments.
pub fn stream_scratch(cfg: &Config, limit: i64, rows: i64) -> u64 {
    let k = cfg.index_topk as i64;
    if rows <= 16 || k.count_ones() != 1 {
        return 0;
    }
    let mut most: i64 = 0;
    for i in 0..cfg.layers {
        if cfg.mode(i) != Mode::Full || !cfg.is_index_source(i) || cfg.is_candidate_source(i) {
            continue;
        }
        let ratio = cfg.compress_ratio(i) as i64;
        if ratio == 0 {
            continue;
        }
        let keys = limit / ratio;
        if keys < STREAM_MIN {
            continue;
        }
        most = most.max(
            longpf::plan(rows, keys, k) * longpf::splits(keys) * 2 * k * 8,
        );
    }
    most as u64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillMode {
    Full,
    Replay,
}

/// TF_DSV41_PREFILL: the prompt's prefill mode (full | replay); unset is `full`.
pub fn prefill_mode<E: Env + ?Sized>(get: &E) -> Result<PrefillMode> {
    match env(environment::parse(
        "TF_DSV41_PREFILL",
        raw(get, "TF_DSV41_PREFILL").as_deref(),
    ))? {
        None | Some(0) => Ok(PrefillMode::Full),
        Some(1) => Ok(PrefillMode::Replay),
        _ => Err(KnobError::InvalidEnvironment),
    }
}

/// Where a served prompt's last token runs (TF_DSV41_PROMPT_TAIL): `verify` as a decode row (default),
/// or `prefill`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptTail {
    Verify,
    Prefill,
}

pub fn prompt_tail<E: Env + ?Sized>(get: &E) -> Result<PromptTail> {
    match env(environment::parse(
        "TF_DSV41_PROMPT_TAIL",
        raw(get, "TF_DSV41_PROMPT_TAIL").as_deref(),
    ))? {
        None | Some(0) => Ok(PromptTail::Verify),
        Some(1) => Ok(PromptTail::Prefill),
        _ => Err(KnobError::InvalidEnvironment),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptSplit {
    pub prefill: usize,
    pub window: usize,
}

/// A prompt of `n` rows in `tail`'s shape: the rows through the prefill, then the rows of one decode window.
pub fn prompt_split(n: usize, tail: PromptTail) -> PromptSplit {
    match tail {
        PromptTail::Prefill => PromptSplit {
            prefill: n,
            window: 0,
        },
        PromptTail::Verify => PromptSplit {
            prefill: n.saturating_sub(1),
            window: n.min(1),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l2pf::{Mode, Settings, Site};

    fn env_of<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name: &str| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn l2pf_defaults_off_then_the_served_values() {
        let off = l2pf(&env_of(&[])).unwrap();
        assert_eq!(off.mode, Mode::Off);
        assert_eq!(off, Settings::default());

        // the served env snapshot: L2PF=1, MB=12, O=16, F=11, X=16, HEAD=16, PACE=150, F2=1, ENGRAM_LATE=1, DS_MASK=15
        let served = l2pf(&env_of(&[
            ("TF_DSV41_L2PF", "1"),
            ("TF_DSV41_L2PF_MB", "12"),
            ("TF_DSV41_L2PF_O_MB", "16"),
            ("TF_DSV41_L2PF_F_MB", "11"),
            ("TF_DSV41_L2PF_X_MB", "16"),
            ("TF_DSV41_L2PF_HEAD_MB", "16"),
            ("TF_DSV41_L2PF_PACE_GBPS", "150"),
            ("TF_DSV41_L2PF_F2", "1"),
            ("TF_DSV41_L2PF_ENGRAM_LATE", "1"),
            ("TF_DSV41_DS_L2PF_MASK", "15"),
        ]))
        .unwrap();
        assert_eq!(served.mode, Mode::Bulk);
        assert_eq!(served.budget, 12 << 20);
        assert_eq!(served.budget_o, 16 << 20);
        assert_eq!(served.budget_f, 11 << 20);
        assert_eq!(served.budget_x, 16 << 20);
        assert_eq!(served.budget_head, 16 << 20);
        assert_eq!(served.chunk, 32768);
        assert_eq!(served.pace_gbps, 150.0);
        assert_eq!(served.pace_ctas, 2);
        assert_eq!(served.delay_ns, 0);
        assert_eq!(served.site_mask, 7);
        assert_eq!(served.ds_mask, 15);
        assert!(served.f2 && served.engram_late && served.skip_ix && served.x_reorder);
        assert!(!served.o_no_ix);
        assert_eq!(served.site_budget(Site::O), 16 << 20);
        assert_eq!(served.site_budget(Site::F), 11 << 20);
        assert_eq!(served.ns_per_piece(), 218);

        // per-site 0 falls back to the base budget; the pacing/site knobs are honored
        let custom = l2pf(&env_of(&[
            ("TF_DSV41_L2PF", "bulk"),
            ("TF_DSV41_L2PF_MB", "8"),
            ("TF_DSV41_L2PF_F_MB", "0"),
            ("TF_DSV41_L2PF_CHUNK_KB", "64"),
            ("TF_DSV41_L2PF_PACE_CTAS", "4"),
            ("TF_DSV41_L2PF_DELAY_US", "1.5"),
            ("TF_DSV41_L2PF_SITE_MASK", "5"),
            ("TF_DSV41_L2PF_O_NO_IX", "1"),
            ("TF_DSV41_L2PF_SKIP_IX", "0"),
            ("TF_DSV41_L2PF_X_REORDER", "0"),
            ("TF_DSV41_L2PF_ROWS", "32"),
            ("TF_DSV41_L2PF_SITES", "x,o,f"),
            ("TF_DSV41_L2PF_PACE_SITES", "x,f"),
            ("TF_DSV41_L2PF_AT", "before"),
        ]))
        .unwrap();
        assert_eq!(custom.budget, 8 << 20);
        assert_eq!(custom.budget_f, 0);
        assert_eq!(custom.site_budget(Site::F), 8 << 20);
        assert_eq!(custom.chunk, 65536);
        assert_eq!(custom.pace_ctas, 4);
        assert_eq!(custom.delay_ns, 1500);
        assert_eq!(custom.site_mask, 5);
        assert_eq!(custom.rows, 32);
        assert!(custom.o_no_ix && !custom.skip_ix && !custom.x_reorder);

        // an invalid site list is refused when the path is on
        assert!(l2pf(&env_of(&[
            ("TF_DSV41_L2PF", "1"),
            ("TF_DSV41_L2PF_SITES", "x,o"),
        ]))
        .is_err());
        // but not read when off
        assert!(l2pf(&env_of(&[("TF_DSV41_L2PF_SITES", "x,o")])).is_ok());
    }

    #[test]
    fn engram_dedup_defaults_on_and_reads_the_flag() {
        assert!(engram_dedup(&env_of(&[])).unwrap());
        assert!(engram_dedup(&env_of(&[("TF_DSV41_ENGRAM_DEDUP", "")])).unwrap());
        assert!(engram_dedup(&env_of(&[("TF_DSV41_ENGRAM_DEDUP", "1")])).unwrap());
        assert!(!engram_dedup(&env_of(&[("TF_DSV41_ENGRAM_DEDUP", "0")])).unwrap());
        assert!(engram_dedup(&env_of(&[("TF_DSV41_ENGRAM_DEDUP", "2")])).is_err());
    }

    #[test]
    fn gather_bf16_defaults_off_and_reads_the_flag() {
        assert!(!gather_bf16(&env_of(&[])).unwrap());
        assert!(!gather_bf16(&env_of(&[("TF_DSV41_GATHER_BF16", "")])).unwrap());
        assert!(!gather_bf16(&env_of(&[("TF_DSV41_GATHER_BF16", "0")])).unwrap());
        assert!(gather_bf16(&env_of(&[("TF_DSV41_GATHER_BF16", "1")])).unwrap());
        assert!(gather_bf16(&env_of(&[("TF_DSV41_GATHER_BF16", "2")])).is_err());
    }
}
