//! TF_DSV41_L2PF: the decode windows' L2 prefetch tables, filled at boot; prefetch launches on a side stream.
//! Mirrors `l2pf.zig` + `block_prefetch.zig` + `l2pf.cu` / `l2pace.cu`: a site's sources (a projection's suh, svh and
//! trellis words, or the shared expert's gate/up trellises) are `take`n in order within the site's budget into a table
//! of `(address, bytes)` int64 rows, 16-byte aligned, the last one cut to its head. The table lives on the device and
//! the kernels (`tfl2pf::segments_kernel<Bulk>`, `dsv41_l2pace::paced_kernel`) only read weight memory into L2.

use std::ffi::c_int;

use tf_config::Config;

use crate::cuda_abi::Dim3;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config as LaunchConfig};
use crate::cuda_runtime::{Module, Stream};
use crate::weights::{Layer, Linear};

/// `tfl2pf::segments_kernel<Bulk>`: the line fallback (`false`) and the bulk `cp.async.bulk.prefetch.L2` (`true`).
pub const SEGMENTS_SYMBOLS: [&str; 2] = [
    "_ZN6tfl2pf15segments_kernelILb0EEEvPKlij",
    "_ZN6tfl2pf15segments_kernelILb1EEEvPKlij",
];
/// `dsv41_l2pace::paced_kernel`: one thread per CTA issues piece k at `t0 + delay_ns + k * ns_per_piece`.
pub const PACED_SYMBOL: &str = "_ZN12dsv41_l2pace12paced_kernelEPKlijmm";

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum L2pfError {
    #[error("missing kernel symbol {name}")]
    MissingFunction { name: String },
    #[error("l2pf: unsupported launch geometry")]
    Unsupported,
    #[error("CUDA error: {0:?}")]
    Cuda(#[from] CudaError),
}

/// The prefetch modes: off (the old `TF_DS_L2_PREFETCH` path alone) or the table-based bulk path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Bulk,
}

/// The sites a decode layer's prefetch table holds: `.o` after q, `.f` after wo_b, `.x` before the next layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    O,
    F,
    X,
}

impl Site {
    pub const ALL: [Site; 3] = [Site::O, Site::F, Site::X];

    pub fn bit(self) -> u8 {
        match self {
            Site::O => 1,
            Site::F => 2,
            Site::X => 4,
        }
    }
}

/// The knobs (`block.Options`' l2pf fields, as `serve_knobs_apply` sets them).
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub mode: Mode,
    /// TF_DSV41_L2PF_ROWS (16): a window wider than this skips every site.
    pub rows: u32,
    /// TF_DSV41_L2PF_MB (12 MiB): the base budget.
    pub budget: u64,
    /// TF_DSV41_L2PF_{O,F,X}_MB: per-site budgets, 0 = the base budget.
    pub budget_o: u64,
    pub budget_f: u64,
    pub budget_x: u64,
    /// TF_DSV41_L2PF_HEAD_MB (0 = off): the lm_head prefetch budget.
    pub budget_head: u64,
    /// TF_DSV41_L2PF_DELAY_US: the paced kernel's delay before the first piece, in ns.
    pub delay_ns: u64,
    /// TF_DSV41_L2PF_CHUNK_KB (32 KiB): the piece size, in bytes.
    pub chunk: u32,
    /// TF_DSV41_L2PF_PACE_GBPS (150): the paced rate.
    pub pace_gbps: f64,
    /// TF_DSV41_L2PF_PACE_CTAS (2): the paced kernel's CTAs (one thread each).
    pub pace_ctas: usize,
    /// TF_DSV41_L2PF_SITE_MASK (7): bit0 `.o`, bit1 `.f`, bit2 `.x`.
    pub site_mask: u8,
    /// TF_DSV41_DS_L2PF_MASK (8): the DSpark pass's paced sites (1=O, 2=F, 4=X, 8=HEAD).
    pub ds_mask: u8,
    /// TF_DSV41_L2PF_O_NO_IX: skip site `.o` on indexer layers.
    pub o_no_ix: bool,
    /// TF_DSV41_L2PF_F2: the shared expert's gate/up as 16 K-stripe early heads.
    pub f2: bool,
    /// TF_DSV41_L2PF_SKIP_IX (true): omit `ix_wq_b` from site `.x` when the indexer is skipped.
    pub skip_ix: bool,
    /// TF_DSV41_L2PF_X_REORDER (true): warm `ix_wq_b` before `wq_b` on indexer layers.
    pub x_reorder: bool,
    /// TF_DSV41_L2PF_ENGRAM_LATE (true): defer an Engram layer's `.x` prefetch until after its wkv GEMM.
    pub engram_late: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: Mode::Off,
            rows: 16,
            budget: 12 << 20,
            budget_o: 0,
            budget_f: 0,
            budget_x: 0,
            budget_head: 0,
            delay_ns: 0,
            chunk: 32768,
            pace_gbps: 150.0,
            pace_ctas: 2,
            site_mask: 7,
            ds_mask: 8,
            o_no_ix: false,
            f2: false,
            skip_ix: true,
            x_reorder: true,
            engram_late: true,
        }
    }
}

impl Settings {
    pub fn site_budget(&self, site: Site) -> u64 {
        let v = match site {
            Site::O => self.budget_o,
            Site::F => self.budget_f,
            Site::X => self.budget_x,
        };
        if v > 0 {
            v
        } else {
            self.budget
        }
    }

    pub fn site_on(&self, site: Site) -> bool {
        self.site_mask & site.bit() != 0
    }

    pub fn ns_per_piece(&self) -> u64 {
        ns_per_piece(self.chunk, self.pace_gbps)
    }
}

/// The paced kernel's piece spacing: `max(1, round(chunk / pace_gbps))` ns.
pub fn ns_per_piece(chunk: u32, pace_gbps: f64) -> u64 {
    let ns = ((chunk as f64) / pace_gbps).round();
    if !(ns >= 1.0) {
        1
    } else {
        ns as u64
    }
}

/// `tfl2pf`'s grid: max(1, min(sms, ceil(pieces / 128))) with pieces = ceil(total / chunk).
pub fn segments_grid(total: u64, chunk: u32, sms: u32) -> u32 {
    let chunk = (chunk.max(1)) as u64;
    let pieces = total.div_ceil(chunk);
    let blocks = pieces.div_ceil(128);
    blocks.clamp(1, sms.max(1) as u64) as u32
}

/// A span to prefetch: a 16-byte-aligned start and a multiple of 16 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub addr: u64,
    pub bytes: u64,
}

/// A source within the allocation that holds it: `[base, end)` is the allocation, `[offset, offset + bytes)` the span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub base: u64,
    pub end: u64,
    pub offset: u64,
    pub bytes: u64,
}

impl Source {
    /// A whole tensor: its pointer and byte length.
    pub fn whole(addr: u64, bytes: u64) -> Self {
        Self {
            base: addr,
            end: addr.saturating_add(bytes),
            offset: 0,
            bytes,
        }
    }

    /// A span at `offset` within an allocation of `size` bytes.
    pub fn at(addr: u64, size: u64, offset: u64, bytes: u64) -> Self {
        Self {
            base: addr,
            end: addr.saturating_add(size),
            offset,
            bytes,
        }
    }
}

/// Aligns `x` forward to a 16-byte boundary.
pub fn align16(x: u64) -> u64 {
    x.saturating_add(15) & !15
}

/// `l2pf.take`: spans of `srcs` in order within `budget`, each whole, the last one's head; unresolved or empty
/// sources skipped. Starts are 16-byte aligned, ends clamped to the allocation, lengths multiples of 16.
pub fn take(srcs: &[Source], budget: u64) -> Vec<Span> {
    let mut out = Vec::new();
    let mut left = budget;
    for s in srcs {
        if left < 16 {
            break;
        }
        let base = s.base.saturating_add(s.offset);
        let start = align16(base);
        let end = base.saturating_add(s.bytes).min(s.end);
        if end <= start {
            continue;
        }
        let n = left.min(end - start) / 16 * 16;
        if n == 0 {
            continue;
        }
        out.push(Span { addr: start, bytes: n });
        left -= n;
    }
    out
}

/// The emitter's own row count for declared sizes: `takeBudget` over `sizes` (no alignment, no allocation clamp).
pub fn take_budget(sizes: &[u64], budget: u64) -> usize {
    let mut left = budget;
    let mut rows = 0usize;
    for &s in sizes {
        if left < 16 {
            break;
        }
        let n = left.min(s) / 16 * 16;
        if n == 0 {
            continue;
        }
        rows += 1;
        left -= n;
    }
    rows
}

/// `l2pf.rowsOf`: the row count of `srcs`' declared sizes within `budget`.
pub fn rows_of(srcs: &[Source], budget: u64) -> usize {
    let sizes: Vec<u64> = srcs.iter().map(|s| s.bytes).collect();
    take_budget(&sizes, budget)
}

fn push_whole(out: &mut Vec<Source>, addr: u64, bytes: u64) {
    if bytes > 0 {
        out.push(Source::whole(addr, bytes));
    }
}

fn push_linear_suh_svh(out: &mut Vec<Source>, l: &Linear) {
    push_whole(out, l.suh, 2 * l.k as u64);
    push_whole(out, l.svh, 2 * l.n as u64);
}

fn push_linear_words(out: &mut Vec<Source>, l: &Linear) {
    push_whole(out, l.words, l.k as u64 * l.n as u64 * l.k2 as u64 / 16);
}

/// `l2pf._lin_tensors` (a trellis projection): every projection's suh and svh, then their trellis words.
pub fn lin_srcs(out: &mut Vec<Source>, ls: &[&Linear]) {
    for l in ls {
        push_linear_suh_svh(out, l);
    }
    for l in ls {
        push_linear_words(out, l);
    }
}

/// Site `.o` (after q): wo_a's groups, then wo_b.
pub fn sources_o(lay: &Layer) -> Vec<Source> {
    let mut out = Vec::new();
    let groups = (lay.groups as usize).min(lay.wo_a.len());
    let wo_a: Vec<&Linear> = lay.wo_a[..groups].iter().collect();
    lin_srcs(&mut out, &wo_a);
    lin_srcs(&mut out, &[&lay.wo_b]);
    out
}

/// Site `.f` (after wo_b): the router's bias and gate, then the shared expert's gate/up trellises. With `F2` the
/// shared expert's trellises are 16 K-stripe early heads (`head_bytes` each, offsets `si * stripe_bytes`) matching
/// x3ld_epi's gate/up K-stripe order (SK=4, W=4 -> 16 K-stripes).
pub fn sources_f(lay: &Layer, cfg: &Config, settings: &Settings) -> Vec<Source> {
    let mut out = Vec::new();
    let d = cfg.hidden as u64;
    let ex_count = lay.experts.count.saturating_sub(1) as u64;
    let bias_bytes = ex_count * 4;
    let gate_bytes = ex_count * d * 2;
    push_whole(&mut out, lay.gate_b, bias_bytes);
    push_whole(&mut out, lay.gate_w, gate_bytes);
    let shared = lay.experts.shared_gate[1];
    let up_size = lay.experts.shared_up[1];
    let f_budget = settings.site_budget(Site::F);
    let rem = f_budget.saturating_sub(gate_bytes);
    let kt = d / 16;
    let stripe_bytes = shared / 16;
    let head_bytes = stripe_bytes.min((rem / 32) / 16 * 16);
    if settings.f2 && kt % 16 == 0 && shared % 16 == 0 && head_bytes >= 16 {
        for si in 0..16u64 {
            let off = si * stripe_bytes;
            out.push(Source::at(
                lay.experts.shared_gate[0],
                shared,
                off,
                head_bytes,
            ));
            out.push(Source::at(
                lay.experts.shared_up[0],
                up_size,
                off,
                head_bytes,
            ));
        }
    } else {
        push_whole(&mut out, lay.experts.shared_gate[0], shared);
        push_whole(&mut out, lay.experts.shared_up[0], shared);
    }
    out
}

/// The layer's x group (fused_proj): wq_a, wkv, then a KV source's compressor projections.
fn x_group(lay: &Layer) -> Vec<&Linear> {
    let mut ws: Vec<&Linear> = Vec::with_capacity(4);
    ws.push(&lay.wq_a);
    ws.push(&lay.wkv);
    if let Some(c) = lay.comp_wkv.as_ref() {
        ws.push(c);
    }
    if let Some(c) = lay.comp_wgate.as_ref() {
        ws.push(c);
    }
    ws
}

/// Site `.x` (next layer): its x group, then its q group. `reorder` warms `ix_wq_b` before `wq_b` on indexer layers.
pub fn sources_x(lay: &Layer, reorder: bool) -> Vec<Source> {
    let mut out = Vec::new();
    let xg = x_group(lay);
    lin_srcs(&mut out, &xg);
    match lay.idx_wq_b {
        Some(ix) if reorder => lin_srcs(&mut out, &[&ix, &lay.wq_b]),
        Some(ix) => lin_srcs(&mut out, &[&lay.wq_b, &ix]),
        None => lin_srcs(&mut out, &[&lay.wq_b]),
    }
    out
}

/// Site `.x.noix`: the x group + wq_b only (omits the unused `ix_wq_b` when the short-context indexer skip runs).
pub fn sources_x_noix(lay: &Layer) -> Vec<Source> {
    let mut out = Vec::new();
    let xg = x_group(lay);
    lin_srcs(&mut out, &xg);
    lin_srcs(&mut out, &[&lay.wq_b]);
    out
}

/// The head (lm_head): its suh, svh and trellis words.
pub fn sources_head(head: &Linear) -> Vec<Source> {
    let mut out = Vec::new();
    lin_srcs(&mut out, &[head]);
    out
}

/// A filled device table of `(address, bytes)` int64 rows: what the prefetch kernels read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Table {
    pub ptr: u64,
    pub rows: usize,
    pub bytes: u64,
}

impl Table {
    pub const EMPTY: Table = Table {
        ptr: 0,
        rows: 0,
        bytes: 0,
    };

    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.bytes == 0
    }
}

/// A layer's site tables (an empty table is a disabled or empty site).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sites {
    pub o: Table,
    pub f: Table,
    pub x: Table,
    pub x_noix: Table,
}

/// The host-side kernels: the two modules' functions (`segments_kernel<false/true>` and `paced_kernel`).
pub struct Kernels<'a> {
    pub segments: Module<'a>,
    pub paced: Module<'a>,
}

impl<'a> Kernels<'a> {
    pub fn load(d: &'a Driver, l2pf: &[u8], l2pace: &[u8]) -> Result<Kernels<'a>, L2pfError> {
        let segments = Module::load(d, l2pf)?;
        let paced = Module::load(d, l2pace)?;
        for name in SEGMENTS_SYMBOLS {
            segments
                .function(name)
                .map_err(|_| L2pfError::MissingFunction {
                    name: name.to_string(),
                })?;
        }
        paced
            .function(PACED_SYMBOL)
            .map_err(|_| L2pfError::MissingFunction {
                name: PACED_SYMBOL.to_string(),
            })?;
        Ok(Kernels { segments, paced })
    }

    /// `tfl2pf::launch_segments`: a table of `n` rows touched into L2, `chunk` bytes a bulk prefetch, on `grid`
    /// blocks of `threads` (<= 256).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_segments(
        &self,
        s: &Stream<'_>,
        table: u64,
        n: usize,
        grid: u32,
        threads: u32,
        chunk: u32,
        bulk: bool,
    ) -> Result<(), L2pfError> {
        if n == 0 {
            return Ok(());
        }
        if threads == 0 || threads > 256 {
            return Err(L2pfError::Unsupported);
        }
        let name = SEGMENTS_SYMBOLS[usize::from(bulk)];
        let f = self
            .segments
            .function(name)
            .map_err(|_| L2pfError::MissingFunction {
                name: name.to_string(),
            })?;
        let mut args = Args::new();
        args.add(table);
        args.add(n as c_int);
        args.add(chunk);
        let cfg = LaunchConfig {
            grid: Dim3 {
                x: grid.max(1),
                y: 1,
                z: 1,
            },
            block: Dim3 {
                x: threads,
                y: 1,
                z: 1,
            },
            ..LaunchConfig::default()
        };
        f.launch(cfg, s, &mut args)?;
        Ok(())
    }

    /// `dsv41_l2pace::launch_paced`: the table's pieces on `ctas` CTAs (one thread each), piece k at
    /// `t0 + delay_ns + k * ns_per_piece`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_paced(
        &self,
        s: &Stream<'_>,
        table: u64,
        n: usize,
        ctas: usize,
        chunk: u32,
        ns_per_piece: u64,
        delay_ns: u64,
    ) -> Result<(), L2pfError> {
        if n == 0 || ctas == 0 {
            return Ok(());
        }
        let ctas = u32::try_from(ctas).map_err(|_| L2pfError::Unsupported)?;
        let f = self
            .paced
            .function(PACED_SYMBOL)
            .map_err(|_| L2pfError::MissingFunction {
                name: PACED_SYMBOL.to_string(),
            })?;
        let mut args = Args::new();
        args.add(table);
        args.add(n as c_int);
        args.add(chunk);
        args.add(ns_per_piece);
        args.add(delay_ns);
        let cfg = LaunchConfig {
            grid: Dim3 {
                x: ctas,
                y: 1,
                z: 1,
            },
            block: Dim3 {
                x: 32,
                y: 1,
                z: 1,
            },
            ..LaunchConfig::default()
        };
        f.launch(cfg, s, &mut args)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::{Experts, Linear};

    fn linear(addr: u64, k: u32, n: u32, k2: u32) -> Linear {
        Linear {
            words: addr,
            suh: addr + 0x1000_0000,
            svh: addr + 0x2000_0000,
            k,
            n,
            k2,
            plan_n: 0,
        }
    }

    fn layer_with(idx_wq_b: Option<Linear>, shared: u64) -> Layer {
        Layer {
            idx: 0,
            ratio: 1,
            hc_attn: [0; 3],
            hc_ffn: [0; 3],
            attn_norm: 0,
            ffn_norm: 0,
            wq_a: linear(0x1000, 64, 32, 4),
            q_norm: 0,
            wq_b: linear(0x2000, 32, 64, 4),
            wkv: linear(0x3000, 64, 32, 4),
            kv_norm: 0,
            sink: 0,
            wo_a: [linear(0x4000, 32, 16, 4), linear(0x5000, 32, 16, 4), Linear::default(), Linear::default()],
            groups: 2,
            wo_b: linear(0x6000, 32, 64, 4),
            comp_wkv: Some(linear(0x7000, 64, 32, 4)),
            comp_wgate: None,
            comp_norm: 0,
            idx_wq_b,
            idx_proj: 0,
            idx_proj_h: 0,
            idx_wk: None,
            idx_k_norm: 0,
            gate_w: 0x8000,
            gate_w_bf16: 0,
            gate_b: 0x9000,
            gate_b_vl: 0,
            experts: Experts {
                count: 5, // 4 routed experts and the shared one
                shared_gate: [0xa000, shared],
                shared_up: [0xb000, shared],
                ..Experts::default()
            },
            engram_wkv: None,
            engram_qk: 0,
        }
    }

    #[test]
    fn take_spans_are_aligned_whole_and_the_last_cut_to_its_head() {
        // l2pf.zig's test: a whole, an unaligned b clamped to its allocation end, c's head; budget spent before d.
        // (The Zig test's unresolved "gone" source is simply absent here: the Rust builds only resolved sources.)
        let srcs = [
            Source::whole(0x1000, 64),
            Source::whole(0x2008, 100),
            Source::whole(0x4000, 4096),
            Source::whole(0xa000, 64),
        ];
        let out = take(&srcs, 256);
        // a whole (64); b from 0x2010 to its end 0x206c (92 bytes -> 80); c's head: 256 - 64 - 80 = 112
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], Span { addr: 0x1000, bytes: 64 });
        assert_eq!(out[1], Span { addr: 0x2010, bytes: 80 });
        assert_eq!(out[2], Span { addr: 0x4000, bytes: 112 });
        // with every source aligned and located, take agrees with rows_of
        let all = [
            Source::whole(0x1000, 64),
            Source::whole(0x1100, 32),
            Source::whole(0x2000, 4096),
            Source::whole(0x4000, 4096),
            Source::whole(0xa000, 64),
        ];
        let big = take(&all, 1 << 20);
        assert_eq!(big.len(), rows_of(&all, 1 << 20));
        assert_eq!(big.len(), 5);
        assert_eq!(big.iter().map(|s| s.bytes).sum::<u64>(), 64 + 32 + 4096 + 4096 + 64);
    }

    #[test]
    fn take_skips_empty_and_zero_budget_and_never_passes_the_allocation_end() {
        let srcs = [
            Source::whole(0x1000, 0),
            Source::at(0x2000, 64, 48, 100), // only 16 bytes left in the allocation
            Source::whole(0x3000, 32),
        ];
        let out = take(&srcs, 1 << 20);
        assert_eq!(out, vec![Span { addr: 0x2030, bytes: 16 }, Span { addr: 0x3000, bytes: 32 }]);
        assert!(take(&srcs, 8).is_empty());
        assert!(take(&srcs, 15).is_empty());
        assert_eq!(take(&srcs, 16), vec![Span { addr: 0x2030, bytes: 16 }]);
        // zero bytes / alignment: a source wholly before its aligned start is skipped
        let misaligned = [Source::whole(0x1001, 8)];
        assert!(take(&misaligned, 1 << 20).is_empty());
        // rows_of counts declared sizes, 16-multiple
        assert_eq!(rows_of(&srcs, 1 << 20), 2);
        assert_eq!(rows_of(&srcs, 16), 1);
        assert_eq!(take_budget(&[0, 8, 16, 32], 64), 2);
        assert_eq!(take_budget(&[16, 16, 16], 32), 2);
    }

    #[test]
    fn site_o_is_wo_a_groups_then_wo_b_each_suh_svh_then_words() {
        let lay = layer_with(None, 0);
        let srcs = sources_o(&lay);
        // groups=2: suh,svh of wo_a[0], wo_a[1]; then words of wo_a[0], wo_a[1]; then wo_b suh, svh, words
        let bases: Vec<u64> = srcs.iter().map(|s| s.base).collect();
        assert_eq!(
            bases,
            vec![
                0x1000_4000, 0x2000_4000, 0x1000_5000, 0x2000_5000, // wo_a[0], wo_a[1] signs
                0x4000, 0x5000, // wo_a words
                0x1000_6000, 0x2000_6000, 0x6000, // wo_b
            ]
        );
        assert_eq!(srcs[0].bytes, 2 * 32);
        assert_eq!(srcs[1].bytes, 2 * 16);
        assert_eq!(srcs[4].bytes, 32 * 16 * 4 / 16);
        assert_eq!(srcs[8].bytes, 32 * 64 * 4 / 16);
    }

    #[test]
    fn site_f2_is_sixteen_k_stripe_heads_alternating_gate_and_up() {
        // D=5120, shared expert trellis (K 5120 x N 1152, k2 5): (5120/16)*(1152/16)*16*5 = 1_843_200 bytes
        let shared = (5120u64 / 16) * (1152 / 16) * 16 * 5;
        let lay = layer_with(None, shared);
        let cfg = Config {
            hidden: 5120,
            ..Config::default()
        };
        let mut s = Settings {
            f2: true,
            budget_f: 11 << 20,
            ..Settings::default()
        };
        let srcs = sources_f(&lay, &cfg, &s);
        let ex_count = 4u64; // count 5 - 1 routed
        let bias_bytes = ex_count * 4;
        let gate_bytes = ex_count * 5120 * 2;
        assert_eq!(srcs[0].bytes, bias_bytes);
        assert_eq!(srcs[1].bytes, gate_bytes);
        assert_eq!(srcs.len(), 2 + 32);
        let stripe = shared / 16;
        let rem = (11 << 20) - gate_bytes;
        let head = stripe.min((rem / 32) / 16 * 16);
        assert!(head >= 16 && head <= stripe);
        for si in 0..16u64 {
            let g = srcs[2 + 2 * si as usize];
            let u = srcs[3 + 2 * si as usize];
            assert_eq!(g.base, 0xa000);
            assert_eq!(u.base, 0xb000);
            assert_eq!(g.offset, si * stripe);
            assert_eq!(u.offset, si * stripe);
            assert_eq!(g.bytes, head);
            assert_eq!(u.bytes, head);
        }
        // take fits the budget: bias + gate + 32 heads, the last cut or dropped to stay within it
        let spans = take(&srcs, s.site_budget(Site::F));
        assert!(spans.iter().map(|x| x.bytes).sum::<u64>() <= s.site_budget(Site::F));
        assert_eq!(spans[2].addr, 0xa000);
        assert_eq!(spans[3].addr, 0xb000);
        assert_eq!(spans[4].addr, 0xa000 + stripe);
        // head_bytes grows when the budget does (capped by a stripe)
        s.budget_f = 1 << 30;
        let big = sources_f(&lay, &cfg, &s);
        let head_big = stripe.min((((1 << 30) - gate_bytes) / 32) / 16 * 16);
        assert_eq!(head_big, stripe);
        assert_eq!(big[2].bytes, stripe);
        // F2 off: whole gate and up trellises
        s.f2 = false;
        let whole = sources_f(&lay, &cfg, &s);
        assert_eq!(whole.len(), 4);
        assert_eq!(whole[2], Source::whole(0xa000, shared));
        assert_eq!(whole[3], Source::whole(0xb000, shared));
    }

    #[test]
    fn site_f2_requires_whole_k_stripes_and_a_16_byte_head() {
        // D=512 (kt=32, kt % 16 == 0) but a budget that leaves no room for a head: falls back to the whole trellis
        let shared = (512u64 / 16) * (256 / 16) * 16 * 4;
        assert_eq!(shared, 32768);
        let lay = layer_with(None, shared);
        let cfg = Config {
            hidden: 512,
            ..Config::default()
        };
        let s = Settings {
            f2: true,
            budget_f: 512, // less than gate_bytes (4*512*2 = 4096)
            ..Settings::default()
        };
        let srcs = sources_f(&lay, &cfg, &s);
        assert_eq!(srcs.len(), 4);
        assert_eq!(srcs[2], Source::whole(0xa000, shared));
        assert_eq!(srcs[3], Source::whole(0xb000, shared));
        // D not a multiple of 256 (kt not a multiple of 16): no F2
        let cfg2 = Config {
            hidden: 384,
            ..Config::default()
        };
        let s2 = Settings {
            f2: true,
            budget_f: 11 << 20,
            ..Settings::default()
        };
        let lay2 = layer_with(None, shared);
        assert_eq!(sources_f(&lay2, &cfg2, &s2).len(), 4);
    }

    #[test]
    fn x_reorder_warms_ix_wq_b_before_wq_b_on_indexer_layers_only() {
        let ix = linear(0x7100, 32, 64, 4);
        let idx_lay = layer_with(Some(ix), 0);
        let plain_lay = layer_with(None, 0);
        // x group: wq_a, wkv, comp_wkv (ratio 1 kv source), then q group
        let xg_len = 3 * 3; // suh+svh+words each for 3 projections
        let reordered = sources_x(&idx_lay, true);
        let normal = sources_x(&idx_lay, false);
        assert_eq!(reordered.len(), xg_len + 6);
        assert_eq!(normal.len(), xg_len + 6);
        // reorder: ix_wq_b before wq_b, each pair's suh/svh then its words: [ix suh, ix svh, wq_b suh, wq_b svh,
        // ix words, wq_b words]
        assert_eq!(reordered[xg_len].base, 0x7100 + 0x1000_0000); // ix suh
        assert_eq!(reordered[xg_len + 1].base, 0x7100 + 0x2000_0000); // ix svh
        assert_eq!(reordered[xg_len + 2].base, 0x2000 + 0x1000_0000); // wq_b suh
        assert_eq!(reordered[xg_len + 3].base, 0x2000 + 0x2000_0000); // wq_b svh
        assert_eq!(reordered[xg_len + 4].base, 0x7100); // ix words
        assert_eq!(reordered[xg_len + 5].base, 0x2000); // wq_b words
        // default order: wq_b then ix_wq_b
        assert_eq!(normal[xg_len].base, 0x2000 + 0x1000_0000);
        assert_eq!(normal[xg_len + 2].base, 0x7100 + 0x1000_0000);
        assert_eq!(normal[xg_len + 4].base, 0x2000);
        assert_eq!(normal[xg_len + 5].base, 0x7100);
        // a non-indexer layer ignores the reorder flag
        let none = sources_x(&plain_lay, true);
        assert_eq!(none.len(), xg_len + 3);
        assert_eq!(none[xg_len].base, 0x2000 + 0x1000_0000);
        assert_eq!(sources_x(&plain_lay, false), none);
    }

    #[test]
    fn noix_omits_ix_wq_b_and_head_is_the_three_head_tensors() {
        let ix = linear(0x7100, 32, 64, 4);
        let idx_lay = layer_with(Some(ix), 0);
        let xg_len = 3 * 3;
        let noix = sources_x_noix(&idx_lay);
        assert_eq!(noix.len(), xg_len + 3);
        assert_eq!(noix[xg_len].base, 0x2000 + 0x1000_0000); // wq_b suh, no ix_wq_b
        assert!(noix.iter().all(|s| s.base != 0x7100 && s.base != 0x7100 + 0x1000_0000 && s.base != 0x7100 + 0x2000_0000));
        // noix equals x without the ix tensors
        let full = sources_x(&idx_lay, true);
        let ix_bases: Vec<u64> = vec![0x7100, 0x7100 + 0x1000_0000, 0x7100 + 0x2000_0000];
        let full_without_ix: Vec<Source> = full.into_iter().filter(|s| !ix_bases.contains(&s.base)).collect();
        assert_eq!(noix, full_without_ix);
        // head: suh, svh, words
        let head = linear(0x5500, 5120, 64640, 4);
        let hs = sources_head(&head);
        assert_eq!(hs.len(), 3);
        assert_eq!(hs[0], Source::whole(0x5500 + 0x1000_0000, 2 * 5120));
        assert_eq!(hs[1], Source::whole(0x5500 + 0x2000_0000, 2 * 64640));
        assert_eq!(hs[2], Source::whole(0x5500, 5120 * 64640 * 4 / 16));
    }

    #[test]
    fn ns_per_piece_rounds_chunk_over_pace_and_is_at_least_one() {
        assert_eq!(ns_per_piece(32768, 150.0), 218); // 218.453 -> 218
        assert_eq!(ns_per_piece(1024, 3.0), 341); // 341.333 -> 341
        assert_eq!(ns_per_piece(5, 2.0), 3); // 2.5 -> 3 (round half away from zero)
        assert_eq!(ns_per_piece(1, 150.0), 1); // 0.0067 -> 0 -> 1
        assert_eq!(Settings::default().ns_per_piece(), 218);
    }

    #[test]
    fn segments_grid_is_one_block_a_128_pieces_capped_at_the_sms() {
        // 16 MiB at 32 KiB a piece = 512 pieces -> 4 blocks
        assert_eq!(segments_grid(16 << 20, 32768, 121), 4);
        assert_eq!(segments_grid(16 << 20, 32768, 2), 2);
        assert_eq!(segments_grid(16 << 20, 32768, 1), 1);
        assert_eq!(segments_grid(16, 32768, 121), 1);
        assert_eq!(segments_grid(128 * 32768, 32768, 121), 1);
        assert_eq!(segments_grid(129 * 32768, 32768, 121), 2);
        assert_eq!(segments_grid(128 * 121 * 32768, 32768, 121), 121);
    }

    #[test]
    fn settings_budgets_and_mask() {
        let mut s = Settings::default();
        assert_eq!(s.site_budget(Site::O), 12 << 20);
        assert_eq!(s.site_budget(Site::F), 12 << 20);
        assert_eq!(s.site_budget(Site::X), 12 << 20);
        s.budget_o = 16 << 20;
        s.budget_f = 11 << 20;
        s.budget_x = 16 << 20;
        assert_eq!(s.site_budget(Site::O), 16 << 20);
        assert_eq!(s.site_budget(Site::F), 11 << 20);
        assert_eq!(s.site_budget(Site::X), 16 << 20);
        assert!(s.site_on(Site::O) && s.site_on(Site::F) && s.site_on(Site::X));
        s.site_mask = 5;
        assert!(s.site_on(Site::O) && !s.site_on(Site::F) && s.site_on(Site::X));
        s.site_mask = 0;
        assert!(!s.site_on(Site::O) && !s.site_on(Site::F) && !s.site_on(Site::X));
    }
}
