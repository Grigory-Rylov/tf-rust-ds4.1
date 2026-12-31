//! x3ld and x3ld_epi: the decode routed EXL3 experts' faster load path and its fused epilogues (`TF_DSV41_X3LD_EPI`).
//! Mirrors `src/cuda/exl3_block_exl3.zig`'s x3ld half (the served `kernels/cuda/exl3_block/x3ld.cu` and
//! `x3ld_epi.cu` images): the grouped decode GEMV `ld_kernel<CB 2, NT, PD, LO, HI, PROBE>` and its epilogue tails
//! `dsv41_x3ld_epi_{gu,dn,dnb}_<pd>_<lo>_<hi>`.
//!
//! `x3ld` writes Z of every (mat, split, live member row, column) for the (lo, hi) K2 range it was picked for; with
//! `X3LD_EPI` the gate / up tail (`gateup_epilogue`) or the down tail (`down_combine`) runs in the last-arriving CTA of
//! each (expert, member tile, 128 columns) or (row, 128 columns), behind a ticket word the last arriver resets to zero.

use std::ffi::c_int;

use crate::cuda_abi::{Dim3, FunctionAttribute};
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config};
use crate::cuda_runtime::{shared_fits, Module, Stream};

/// The (lo, hi) K2 ranges x3ld / x3ld_epi are built for, tried in order (`exl3_block_exl3.zig` `ranges`).
pub const RANGES: [[u32; 2]; 3] = [[8, 8], [2, 10], [2, 12]];
/// x3ld's (nt, pd) settings (`ld_cfgs`); probe 3 (timing only) has the first two.
pub const LD_CFGS: [[u32; 2]; 3] = [[8, 1], [8, 2], [4, 2]];
/// x3ld_epi's PD settings (`epi_pds`).
pub const EPI_PDS: [u32; 2] = [1, 2];

/// dispatch_ranges: the first range whose (lo, hi) holds [lo, hi], or None (the binding's "unsupported").
pub fn range_index(lo: u32, hi: u32) -> Option<usize> {
    if lo == 8 && hi == 8 {
        Some(0)
    } else if lo >= 2 && hi <= 10 {
        Some(1)
    } else if lo >= 2 && hi <= 12 {
        Some(2)
    } else {
        None
    }
}

/// The (nt, pd) setting's index in `LD_CFGS`.
pub fn cfg_index(nt: u32, pd: u32) -> Option<usize> {
    LD_CFGS.iter().position(|c| c[0] == nt && c[1] == pd)
}

const TAIL16: &str = "PK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii"; // (X0, X1, TP0, TP1, K2_0, K2_1, uids, ucount, members, Z, 6 ints)

/// ld_kernel's mangled name at codebook 2 (mul1).
pub fn ld_symbol(nt: u32, pd: u32, lo: u32, hi: u32, probe: u32) -> String {
    format!("_ZN10dsv41_x3ld9ld_kernelILi2ELi{nt}ELi{pd}ELi{lo}ELi{hi}ELi{probe}EEEv{TAIL16}")
}

/// x3ld_epi.cu's kinds: gate/up (`gu`) and down's combine into fp32 (`dn`) or bf16 (`dnb`) out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpiKind {
    Gu,
    Dn,
    Dnb,
}

impl EpiKind {
    pub const ALL: [EpiKind; 3] = [EpiKind::Gu, EpiKind::Dn, EpiKind::Dnb];

    pub fn tag(self) -> &'static str {
        match self {
            EpiKind::Gu => "gu",
            EpiKind::Dn => "dn",
            EpiKind::Dnb => "dnb",
        }
    }

    pub fn index(self) -> usize {
        match self {
            EpiKind::Gu => 0,
            EpiKind::Dn => 1,
            EpiKind::Dnb => 2,
        }
    }
}

/// x3ld_epi's `extern "C"` kernel name.
pub fn epi_symbol(kind: EpiKind, pd: u32, lo: u32, hi: u32) -> String {
    format!("dsv41_x3ld_epi_{}_{}_{}_{}", kind.tag(), pd, lo, hi)
}

/// The arguments every grouped decode kernel (x3ld and x3ld_epi) takes, plus the grid's sizes. `add`'s order is
/// the kernels' parameter order: the ten 64-bit pointers, then K, N, P, SK, maxm, slots as ints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grouped {
    pub x0: u64,      // fp16 [P, K] rotated inputs of matrix 0 (and of matrix 1 in x1)
    pub x1: u64,
    pub tp0: u64,     // int64 [E]: each expert's trellis words
    pub tp1: u64,
    pub k2_0: u64,    // int32 [E]: each expert's K2
    pub k2_1: u64,
    pub uids: u64,    // int32 [nexp]: distinct experts (group_kernel)
    pub ucount: u64,  // int32 [1]
    pub members: u64, // int32 [nexp, maxm]: row * 32 + slot codes, -1 after the last
    pub z: u64,       // fp32 [mats, SK, P, N]
    pub mats: usize,
    pub k: usize, // K
    pub n: usize, // N
    pub p: usize, // P
    pub sk: usize,
    pub slots: usize,
    pub maxm: usize, // members.size(1)
    pub nexp: usize, // the grid's x for x3ld (uids.size(0))
    pub lo: u32,     // the widths' range over the table
    pub hi: u32,
}

impl Grouped {
    pub fn add(&self, a: &mut Args) {
        for v in [
            self.x0, self.x1, self.tp0, self.tp1, self.k2_0, self.k2_1, self.uids, self.ucount, self.members,
            self.z,
        ] {
            a.add(v);
        }
        for v in [self.k, self.n, self.p, self.sk, self.maxm, self.slots] {
            a.add(v as c_int);
        }
    }
}

/// x3ld_epi.cu's `Epi` (by value): the epilogue's operands, 0 where a kind does not use one.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Epi {
    pub pick: u64,   // int32 [rows, slots]
    pub sv0: u64,    // gate/up: svh_g [E, N]; down: svh_d [E, N]
    pub sv1: u64,    // gate/up: svh_u [E, N]
    pub sd: u64,     // gate/up: suh_d [E, N]
    pub xd: u64,     // gate/up: Xd fp16 [P, N]
    pub y: u64,      // down: y fp32 [P, N]
    pub wts: u64,    // down: [rows, slots]
    pub out: u64,    // down: [rows, N] fp32 or bf16
    pub ticket: u64, // int32, zero between launches
    pub e: c_int,
    pub limit: f32,
    pub act_mode: c_int,
}

const _: () = {
    assert!(std::mem::size_of::<Epi>() == 88);
    assert!(std::mem::offset_of!(Epi, e) == 72);
    assert!(std::mem::offset_of!(Epi, limit) == 76);
    assert!(std::mem::offset_of!(Epi, act_mode) == 80);
};

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum X3ldError {
    #[error("x3ld: shape not supported")]
    Shape,
    #[error("x3ld: unsupported setting or K2 range")]
    Unsupported,
    #[error("x3ld image lacks kernel {0}")]
    MissingKernel(String),
    #[error("CUDA error: {0:?}")]
    Cuda(#[from] CudaError),
}

/// The setting and range x3ldCheck picked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LdCheck {
    pub cfg: usize,
    pub range: usize,
}

/// dsv41_x3ld_grouped_cuda's checks: mul1, even splits, the ring depth a divisor of a warp's k steps.
pub fn x3ld_check(g: &Grouped, nt: u32, pd: u32, probe: u32) -> Result<LdCheck, X3ldError> {
    let cfg = cfg_index(nt, pd).ok_or(X3ldError::Unsupported)?;
    if probe != 0 && (probe != 3 || cfg >= 2) {
        return Err(X3ldError::Unsupported);
    }
    let range = range_index(g.lo, g.hi).ok_or(X3ldError::Unsupported)?;
    if g.sk == 0 || g.k % (16 * g.sk * 4) != 0 || g.n % (16 * nt as usize) != 0 {
        return Err(X3ldError::Shape);
    }
    let per_warp = g.k / (16 * g.sk * 4);
    if per_warp < pd as usize || per_warp % pd as usize != 0 {
        return Err(X3ldError::Shape);
    }
    Ok(LdCheck { cfg, range })
}

/// The ticket words a fused launch counts on (gate/up: expert x member tile x 128 columns; down: row x 128 columns).
pub fn epi_ticket_words(g: &Grouped, kind: EpiKind) -> usize {
    if kind == EpiKind::Gu {
        g.nexp * ((g.maxm + 15) / 16) * (g.n / 128)
    } else {
        (g.p / g.slots) * (g.n / 128)
    }
}

/// The pd index and range x3ldEpiCheck picked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpiCheck {
    pub pd: usize,
    pub range: usize,
}

/// TF_DSV41_X3LD_EPI's checks: x3ld's at nt 8 and pd 1 / 2, plus the fused tails' shapes (down: one split).
pub fn x3ld_epi_check(g: &Grouped, kind: EpiKind, pd: u32) -> Result<EpiCheck, X3ldError> {
    let c = x3ld_check(g, 8, pd, 0)?;
    let pi = EPI_PDS.iter().position(|&p| p == pd).ok_or(X3ldError::Unsupported)?;
    if g.n % 128 != 0 || g.slots == 0 || g.slots > 32 || g.p % g.slots != 0 {
        return Err(X3ldError::Shape);
    }
    match kind {
        EpiKind::Gu => {
            if g.mats != 2 {
                return Err(X3ldError::Shape);
            }
        }
        EpiKind::Dn | EpiKind::Dnb => {
            if g.mats != 1 || g.sk != 1 {
                return Err(X3ldError::Shape);
            }
        }
    }
    Ok(EpiCheck { pd: pi, range: c.range })
}

/// The kernel an x3ld launch runs, with the settings it was picked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    Ld { probe3: bool, cfg: usize, range: usize },
    Epi { kind: EpiKind, pd: usize, range: usize },
}

/// One x3ld / x3ld_epi launch: its kernel, configuration and arguments.
pub struct LaunchPlan {
    pub launch: Launch,
    pub cfg: Config,
    pub args: Args,
}

fn grid_cfg(grid: [usize; 3], block: usize, shared: u32, pdl: bool) -> Config {
    Config {
        grid: Dim3 {
            x: grid[0] as u32,
            y: grid[1] as u32,
            z: grid[2] as u32,
        },
        block: Dim3 {
            x: block as u32,
            y: 1,
            z: 1,
        },
        shared,
        pdl,
        ..Config::default()
    }
}

/// x3ld (expert_loads.grouped): Z of every (mat, split, live member row, column), upstream's bits.
pub fn plan_ld(g: &Grouped, nt: u32, pd: u32, probe: u32, pdl: bool) -> Result<LaunchPlan, X3ldError> {
    let c = x3ld_check(g, nt, pd, probe)?;
    let mt = (g.maxm + 15) / 16;
    let mut args = Args::new();
    g.add(&mut args);
    Ok(LaunchPlan {
        launch: Launch::Ld {
            probe3: probe == 3,
            cfg: c.cfg,
            range: c.range,
        },
        cfg: grid_cfg(
            [g.nexp, g.n / (16 * nt as usize), g.mats * g.sk * mt],
            128,
            0,
            pdl,
        ),
        args,
    })
}

/// x3ld_epi: x3ld (nt 8) with the gateup_epilogue (`gu`) or down_combine (`dn` / `dnb`) in its tail.
pub fn plan_epi(g: &Grouped, kind: EpiKind, pd: u32, epi: Epi) -> Result<LaunchPlan, X3ldError> {
    let c = x3ld_epi_check(g, kind, pd)?;
    if epi.ticket == 0 || epi.pick == 0 {
        return Err(X3ldError::Shape);
    }
    let mt = (g.maxm + 15) / 16;
    let mut args = Args::new();
    g.add(&mut args);
    args.add(epi);
    let grid = if kind == EpiKind::Gu {
        [g.n / 128, g.mats * g.sk * mt, g.nexp]
    } else {
        [g.nexp, g.mats * g.sk * mt, g.n / 128]
    };
    Ok(LaunchPlan {
        launch: Launch::Epi {
            kind,
            pd: c.pd,
            range: c.range,
        },
        cfg: grid_cfg(grid, 128, 0, false),
        args,
    })
}

/// The loaded x3ld and x3ld_epi images: every instance resolved by name at load (a wrong name fails here, not on a
/// rare path).
pub struct Kernels<'a> {
    m_ld: Module<'a>,
    m_epi: Module<'a>,
    ld: [[[Option<String>; 3]; 3]; 2], // [probe 0 / 3][cfg][range]
    epi: [[[String; 3]; 2]; 3],  // [kind][pd - 1][range]
}

impl<'a> Kernels<'a> {
    /// Loads the two images and resolves every instance. An instance whose static shared memory exceeds the
    /// device's opt-in limit is refused here (like Zig's `fitShared`), not opted in: its slot stays empty and a plan
    /// picking it refuses to launch (`Unsupported`), so decode falls back to grouped_cp_kernel.
    pub fn load(
        d: &'a Driver,
        optin: u32,
        x3ld: &[u8],
        x3ld_epi: &[u8],
    ) -> Result<Kernels<'a>, X3ldError> {
        let m_ld = Module::load(d, x3ld)?;
        let m_epi = Module::load(d, x3ld_epi)?;
        let mut ld: [[[Option<String>; 3]; 3]; 2] = std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| None))
        });
        for (ci, c) in LD_CFGS.iter().enumerate() {
            for (ri, r) in RANGES.iter().enumerate() {
                for (pi, probe) in [0u32, 3].into_iter().enumerate() {
                    if probe == 3 && ci >= 2 {
                        continue; // probe 3 has the first two settings only
                    }
                    let name = ld_symbol(c[0], c[1], r[0], r[1], probe);
                    let f = m_ld
                        .function(&name)
                        .map_err(|_| X3ldError::MissingKernel(name.clone()))?;
                    let static_bytes = f.attribute(FunctionAttribute::SharedSizeBytes)? as u32;
                    if !shared_fits(static_bytes, 0, optin) {
                        eprintln!(
                            "dsv41 kernel refused on this GPU ({static_bytes} + 0 B shared > {optin}): {name}"
                        );
                        continue;
                    }
                    ld[pi][ci][ri] = Some(name);
                }
            }
        }
        let mut epi: [[[String; 3]; 2]; 3] = std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| String::new()))
        });
        for kind in EpiKind::ALL {
            for (pi, pd) in EPI_PDS.iter().enumerate() {
                for (ri, r) in RANGES.iter().enumerate() {
                    let name = epi_symbol(kind, *pd, r[0], r[1]);
                    let f = m_epi
                        .function(&name)
                        .map_err(|_| X3ldError::MissingKernel(name.clone()))?;
                    let static_bytes = f.attribute(FunctionAttribute::SharedSizeBytes)? as u32;
                    if !shared_fits(static_bytes, 0, optin) {
                        eprintln!(
                            "dsv41 kernel refused on this GPU ({static_bytes} + 0 B shared > {optin}): {name}"
                        );
                        continue;
                    }
                    epi[kind.index()][pi][ri] = name;
                }
            }
        }
        Ok(Kernels { m_ld, m_epi, ld, epi })
    }

    /// The x3ld instances resolved (15 on GB10: 3 settings x 3 ranges, probe 0, plus 2 x 3 probe 3).
    pub fn ld_instances(&self) -> usize {
        self.ld.iter().flatten().flatten().filter(|x| x.is_some()).count()
    }

    /// The x3ld_epi instances resolved (18 on GB10: 3 kinds x 2 pds x 3 ranges).
    pub fn epi_instances(&self) -> usize {
        self.epi
            .iter()
            .flatten()
            .flatten()
            .filter(|x| !x.is_empty())
            .count()
    }

    fn name(&self, launch: Launch) -> Option<&str> {
        match launch {
            Launch::Ld {
                probe3,
                cfg,
                range,
            } => self.ld[usize::from(probe3)][cfg][range].as_deref(),
            Launch::Epi { kind, pd, range } => Some(self.epi[kind.index()][pd][range].as_str()),
        }
    }

    /// Launches a plan on `stream`.
    pub fn run(&self, plan: &mut LaunchPlan, stream: &Stream<'_>) -> Result<(), X3ldError> {
        let name = self.name(plan.launch).ok_or(X3ldError::Unsupported)?;
        let module = match plan.launch {
            Launch::Ld { .. } => &self.m_ld,
            Launch::Epi { .. } => &self.m_epi,
        };
        module
            .function(name)?
            .launch(plan.cfg, stream, &mut plan.args)?;
        Ok(())
    }

    /// x3ld (expert_loads.grouped) on `stream`.
    pub fn x3ld(
        &self,
        stream: &Stream<'_>,
        g: &Grouped,
        nt: u32,
        pd: u32,
        probe: u32,
        pdl: bool,
    ) -> Result<(), X3ldError> {
        let mut plan = plan_ld(g, nt, pd, probe, pdl)?;
        self.run(&mut plan, stream)
    }

    /// x3ld_epi on `stream`.
    pub fn x3ld_epi(
        &self,
        stream: &Stream<'_>,
        g: &Grouped,
        kind: EpiKind,
        pd: u32,
        epi: Epi,
    ) -> Result<(), X3ldError> {
        let mut plan = plan_epi(g, kind, pd, epi)?;
        self.run(&mut plan, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arg_value<T: Copy>(a: &mut Args, i: usize) -> T {
        let ptrs = a.pointers().unwrap();
        let arr = unsafe { std::slice::from_raw_parts(ptrs, a.len()) };
        unsafe { *(arr[i] as *const T) }
    }

    fn grouped_tp2() -> Grouped {
        Grouped {
            x0: 0x10,
            x1: 0x11,
            tp0: 0x12,
            tp1: 0x13,
            k2_0: 0x14,
            k2_1: 0x15,
            uids: 0x16,
            ucount: 0x17,
            members: 0x18,
            z: 0x19,
            mats: 2,
            k: 5120,
            n: 1152,
            p: 448,
            sk: 4,
            slots: 7,
            maxm: 64,
            nexp: 385,
            lo: 6,
            hi: 10,
        }
    }

    fn grouped_dn() -> Grouped {
        Grouped {
            x0: 0x20,
            x1: 0x20,
            tp0: 0x21,
            tp1: 0x21,
            k2_0: 0x22,
            k2_1: 0x22,
            uids: 0x16,
            ucount: 0x17,
            members: 0x18,
            z: 0x19,
            mats: 1,
            k: 1152,
            n: 5120,
            p: 448,
            sk: 1,
            slots: 7,
            maxm: 64,
            nexp: 385,
            lo: 6,
            hi: 10,
        }
    }

    #[test]
    fn ranges_as_dispatch_ranges_pick_the_first_instance() {
        assert_eq!(range_index(8, 8), Some(0));
        assert_eq!(range_index(4, 10), Some(1));
        assert_eq!(range_index(8, 10), Some(1));
        assert_eq!(range_index(4, 12), Some(2));
        assert_eq!(range_index(2, 12), Some(2));
        assert_eq!(range_index(4, 16), None);
        assert_eq!(range_index(1, 4), None);
        assert_eq!(cfg_index(8, 1), Some(0));
        assert_eq!(cfg_index(8, 2), Some(1));
        assert_eq!(cfg_index(4, 2), Some(2));
        assert_eq!(cfg_index(4, 1), None);
        assert_eq!(cfg_index(8, 3), None);
    }

    #[test]
    fn symbol_names_match_the_served_instances() {
        assert_eq!(
            ld_symbol(8, 1, 2, 10, 0),
            "_ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi1ELi2ELi10ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii"
        );
        assert_eq!(
            ld_symbol(8, 1, 8, 8, 0),
            "_ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi1ELi8ELi8ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii"
        );
        assert_eq!(
            ld_symbol(4, 2, 2, 12, 3),
            "_ZN10dsv41_x3ld9ld_kernelILi2ELi4ELi2ELi2ELi12ELi3EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii"
        );
        assert_eq!(epi_symbol(EpiKind::Gu, 1, 8, 8), "dsv41_x3ld_epi_gu_1_8_8");
        assert_eq!(epi_symbol(EpiKind::Dn, 2, 2, 10), "dsv41_x3ld_epi_dn_2_2_10");
        assert_eq!(epi_symbol(EpiKind::Dnb, 2, 2, 10), "dsv41_x3ld_epi_dnb_2_2_10");
    }

    #[test]
    fn epi_layout_is_the_kernels_by_value_struct() {
        assert_eq!(std::mem::size_of::<Epi>(), 88);
        assert_eq!(std::mem::offset_of!(Epi, pick), 0);
        assert_eq!(std::mem::offset_of!(Epi, ticket), 64);
        assert_eq!(std::mem::offset_of!(Epi, e), 72);
        assert_eq!(std::mem::offset_of!(Epi, limit), 76);
        assert_eq!(std::mem::offset_of!(Epi, act_mode), 80);
        assert_eq!(Epi::default().act_mode, 0);
    }

    #[test]
    fn x3ld_checks_mirror_the_binding() {
        let g = Grouped {
            mats: 2,
            k: 4096,
            n: 1024,
            p: 64,
            sk: 1,
            slots: 8,
            maxm: 64,
            nexp: 64,
            lo: 4,
            hi: 12,
            ..grouped_tp2()
        };
        let c = x3ld_check(&g, 8, 2, 0).unwrap();
        assert_eq!(c.cfg, 1);
        assert_eq!(c.range, 2);
        assert_eq!(x3ld_check(&g, 4, 2, 3), Err(X3ldError::Unsupported));
        assert_eq!(x3ld_check(&g, 4, 1, 0), Err(X3ldError::Unsupported));
        let mut bad = g;
        bad.k = 4096 + 16; // not 16 x SK x 4 warps
        assert_eq!(x3ld_check(&bad, 8, 1, 0), Err(X3ldError::Shape));
        bad = g;
        bad.k = 16 * 4 * 3; // three k steps a warp: not a multiple of pd 2
        assert_eq!(x3ld_check(&bad, 8, 2, 0), Err(X3ldError::Shape));
        // probe 3 is the first two settings only
        assert!(x3ld_check(&g, 8, 1, 3).is_ok());
        assert!(x3ld_check(&g, 8, 2, 3).is_ok());
        assert_eq!(x3ld_check(&g, 4, 2, 3), Err(X3ldError::Unsupported));
    }

    #[test]
    fn x3ld_epi_checks_and_ticket_words() {
        let g = Grouped {
            mats: 2,
            k: 5120,
            n: 1152,
            p: 28,
            sk: 4,
            slots: 7,
            maxm: 4,
            nexp: 28,
            lo: 4,
            hi: 10,
            ..grouped_tp2()
        };
        assert!(x3ld_epi_check(&g, EpiKind::Gu, 1).is_ok());
        assert_eq!(x3ld_epi_check(&g, EpiKind::Dn, 1), Err(X3ldError::Shape));
        assert_eq!(x3ld_epi_check(&g, EpiKind::Dnb, 1), Err(X3ldError::Shape));
        let mut d = g;
        d.mats = 1;
        d.k = 1152;
        d.n = 5120;
        d.sk = 1;
        assert!(x3ld_epi_check(&d, EpiKind::Dnb, 1).is_ok());
        assert_eq!(x3ld_epi_check(&g, EpiKind::Gu, 3), Err(X3ldError::Unsupported));
        assert_eq!(epi_ticket_words(&d, EpiKind::Dn), 4 * 40);
        assert_eq!(epi_ticket_words(&d, EpiKind::Dnb), 4 * 40);
        assert_eq!(epi_ticket_words(&g, EpiKind::Gu), 28 * 1 * 9);
        // slots past 32 refuse (the member codes pack the slot in 5 bits)
        let mut wide = g;
        wide.slots = 33;
        wide.p = 33 * 4;
        assert_eq!(x3ld_epi_check(&wide, EpiKind::Gu, 1), Err(X3ldError::Shape));
        let mut zero = g;
        zero.slots = 0;
        assert_eq!(x3ld_epi_check(&zero, EpiKind::Gu, 1), Err(X3ldError::Shape));
        // P not a multiple of slots
        let mut odd = g;
        odd.p = 29;
        assert_eq!(x3ld_epi_check(&odd, EpiKind::Gu, 1), Err(X3ldError::Shape));
    }

    #[test]
    fn ld_launch_grid_arguments_and_key_arguments() {
        let g = grouped_tp2();
        let plan = plan_ld(&g, 8, 1, 0, false).unwrap();
        assert_eq!(
            plan.launch,
            Launch::Ld {
                probe3: false,
                cfg: 0,
                range: 1
            }
        );
        // grid (nexp, N / 128, mats x SK x member tiles), block 128
        assert_eq!(plan.cfg.grid, Dim3 { x: 385, y: 9, z: 32 });
        assert_eq!(plan.cfg.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(plan.cfg.shared, 0);
        assert!(!plan.cfg.pdl);
        assert_eq!(plan.args.len(), 16);
        let want: [u64; 16] = [
            0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 5120, 1152, 448, 4, 64, 7,
        ];
        for (i, v) in want.iter().enumerate() {
            assert_eq!(plan.args.integer(i), Some(*v), "arg {i}");
        }
        // probe 3 selects the other table, pd 2 the next setting
        let p3 = plan_ld(&g, 8, 2, 3, true).unwrap();
        assert_eq!(
            p3.launch,
            Launch::Ld {
                probe3: true,
                cfg: 1,
                range: 1
            }
        );
        assert!(p3.cfg.pdl);
        // a 64-row window with one member tile: mt 1, P 64 * 8
        let mut small = g;
        small.p = 64 * 8;
        small.maxm = 8;
        small.nexp = 64;
        small.sk = 1;
        small.k = 4096;
        let plan = plan_ld(&small, 8, 1, 0, false).unwrap();
        assert_eq!(plan.cfg.grid, Dim3 { x: 64, y: 9, z: 2 });
    }

    #[test]
    fn epi_launch_grids_and_arguments() {
        let gu = grouped_tp2();
        let epi = Epi {
            pick: 0x30,
            sv0: 0x31,
            sv1: 0x32,
            sd: 0x33,
            xd: 0x34,
            e: 385,
            limit: 10.0,
            act_mode: 1,
            ticket: 0x35,
            ..Epi::default()
        };
        let mut plan = plan_epi(&gu, EpiKind::Gu, 2, epi).unwrap();
        assert_eq!(
            plan.launch,
            Launch::Epi {
                kind: EpiKind::Gu,
                pd: 1,
                range: 1
            }
        );
        // grid (N / 128, mats x SK x member tiles, nexp), block 128, plain launch
        assert_eq!(plan.cfg.grid, Dim3 { x: 9, y: 32, z: 385 });
        assert_eq!(plan.cfg.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(plan.cfg.shared, 0);
        assert!(!plan.cfg.pdl);
        assert_eq!(plan.args.len(), 17);
        let want: [u64; 16] = [
            0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 5120, 1152, 448, 4, 64, 7,
        ];
        for (i, v) in want.iter().enumerate() {
            assert_eq!(plan.args.integer(i), Some(*v), "arg {i}");
        }
        let got: Epi = arg_value(&mut plan.args, 16);
        assert_eq!(got, epi);

        // down: grid (nexp, mats x SK x member tiles, N / 128)
        let dn = grouped_dn();
        let epi = Epi {
            pick: 0x40,
            sv0: 0x41,
            y: 0x42,
            wts: 0x43,
            out: 0x44,
            e: 385,
            ticket: 0x45,
            ..Epi::default()
        };
        let mut plan = plan_epi(&dn, EpiKind::Dn, 2, epi).unwrap();
        assert_eq!(
            plan.launch,
            Launch::Epi {
                kind: EpiKind::Dn,
                pd: 1,
                range: 1
            }
        );
        assert_eq!(plan.cfg.grid, Dim3 { x: 385, y: 4, z: 40 });
        assert_eq!(plan.args.len(), 17);
        let got: Epi = arg_value(&mut plan.args, 16);
        assert_eq!(got, epi);

        // ticket and pick must be set
        assert_eq!(
            plan_epi(&dn, EpiKind::Dn, 1, Epi { ticket: 0, ..epi }).err(),
            Some(X3ldError::Shape)
        );
        assert_eq!(
            plan_epi(&dn, EpiKind::Dn, 1, Epi { pick: 0, ..epi }).err(),
            Some(X3ldError::Shape)
        );
        // pd 3 is not built
        assert_eq!(
            plan_epi(&dn, EpiKind::Dn, 3, epi).err(),
            Some(X3ldError::Unsupported)
        );
        // wrong mats for a kind
        assert_eq!(
            plan_epi(&gu, EpiKind::Dn, 2, epi).err(),
            Some(X3ldError::Shape)
        );
        assert_eq!(
            plan_epi(&dn, EpiKind::Gu, 2, epi).err(),
            Some(X3ldError::Shape)
        );
    }
}
