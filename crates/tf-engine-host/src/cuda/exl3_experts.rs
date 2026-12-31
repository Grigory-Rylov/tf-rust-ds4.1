//! The routed experts of a prompt chunk (exl3/experts.py routed(), the fast path the served build takes at 64 rows
//! and more, with its switches at their served values: the "mma" prompt kernel, work lists, no shared-dense GEMM):
//! eight launches of the served build's kernels (tensorfold_exl3_experts_v19: experts.cu's cubin and the codebook's
//! experts_cb*.cu cubin), as experts.cpp / experts.cu / experts_grouped.cuh launch them: group_count, group_place,
//! work_list, rot_in, grouped_mma (gate and up, the K splits folded), gateup_epilogue, grouped_rows (down) and
//! down_combine. And of a decode window (fewer rows: _routed_fused, the path routed() takes with DECODE "fused",
//! DECODE_PDL, DECODE_READY and the L2 discards at their served values): three launches, decode_prep (the grouping
//! and gate / up's rotated rows), grouped_cp_kernel for gate / up with their epilogue and grouped_cp_kernel for down
//! with the rows' combine, the last two programmatic dependents.
//! Mirrors `exl3_experts.zig`.

use std::ffi::c_int;

use crate::cuda_abi::Dim3;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config};
use crate::cuda_runtime::{Module, Stream};
use crate::elf;
use crate::weights::Experts;
use crate::x3ld;

/// experts.py's settings (GLM_GATEUP, GLM_DOWN by default_config; PROMPT_TILES; MMA_KB; EXACT_ROWS; DECODE_STAGES).
pub const EXACT_ROWS: usize = 64;
pub const PLACE_THREADS: usize = 256; // experts.cu PLACE_THREADS
pub const LIST_THREADS: usize = 1024; // experts.cu LIST_THREADS
pub const MMA_COLS: usize = 64; // experts_grouped.cuh MMA_COLS
pub const MMA_ROWS_GU: usize = 64; // work list rows of the mma kernel
pub const ROWS_ROWS_D: usize = 32; // work list rows of grouped_rows: 16 * PROMPT_TILES["down"][2]
pub const ACT_F32: c_int = 1; // ACT_F32
pub const PREP_THREADS: usize = 256; // experts.cu PREP_THREADS
pub const DECODE_STAGES: usize = 3; // DECODE_STAGES: each warp's ring of trellis copies in grouped_cp_kernel (its S)
pub const GROUP_THREADS: usize = 1024; // experts.cu GROUP_THREADS (group_kernel)

/// The fused decode kernel's ring stages (grouped_cp_kernel's S; TF_EXL3_DECODE_STAGES, default DECODE_STAGES).
pub fn decode_stages() -> usize {
    static STAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *STAGES.get_or_init(|| {
        std::env::var("TF_EXL3_DECODE_STAGES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&s| (1..=8).contains(&s))
            .unwrap_or(DECODE_STAGES)
    })
}

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum ExpertsError {
    #[error("not a cubin with symbols")]
    BadCubin,
    #[error("experts cubin lacks a required kernel")]
    MissingKernel,
    #[error("no default_config tile setting divides the shape")]
    NoTileSetting,
    #[error("rows outside the decode window")]
    NotADecodeWindow,
    #[error("rows outside the prompt chunk range")]
    NotAPromptChunk,
    #[error("shape not supported by the served fast path")]
    UnsupportedShape,
    #[error("x3ld: {0}")]
    X3ld(#[from] x3ld::X3ldError),
    #[error("CUDA error: {0:?}")]
    Cuda(#[from] CudaError),
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
}

/// A K2 range's template: (8, 8), (2, 10) or (2, 16), as every grouped launcher picks it.
pub fn range(lo: u32, hi: u32) -> usize {
    if lo == 8 && hi == 8 {
        0
    } else if lo >= 2 && hi <= 10 {
        1
    } else {
        2
    }
}

/// default_config(K, N): (n tiles, warps, K splits, tiles in flight), GLM's where it divides.
pub fn config(k: usize, n: usize, gateup: bool) -> Result<[usize; 4], ExpertsError> {
    let cands: [[usize; 4]; 5] = [
        if gateup { [8, 4, 4, 1] } else { [8, 4, 1, 1] },
        [8, 4, 2, 1],
        [8, 4, 1, 1],
        [4, 4, 2, 2],
        [4, 4, 1, 2],
    ];
    for c in cands {
        if k % (16 * c[2] * c[1]) == 0 && n % (16 * c[0]) == 0 {
            return Ok(c);
        }
    }
    Err(ExpertsError::NoTileSetting)
}

/// _list_len: a work list's pairs for P member slots over at most maxu places in groups of `rows`.
pub fn list_len(p: usize, maxu: usize, rows: usize) -> usize {
    (p + maxu * (rows - 1)) / rows
}

/// The member lists' stride at R rows with work lists (busiest = R): whole 32-row tiles, at least one.
pub fn member_stride(r: usize) -> usize {
    const TILE: usize = 32;
    TILE.max((r + TILE - 1) / TILE * TILE)
}

/// The cubin's kernels: the plain experts.cu kernels by substring, and the codebook cubin's template instances by
/// template arguments.
pub struct Kernels<'a> {
    pub base: Module<'a>,
    pub cb: Module<'a>,
    pub group: String, // group_kernel: the plain grouping (the "old" decode path)
    pub group_count: String,
    pub group_place: String,
    pub work_list: String,
    pub rot_in: String, // <__nv_bfloat16>
    pub gateup_epilogue: String,
    pub down_combine: String,
    pub combine: String,
    pub decode_prep: String, // <__nv_bfloat16>
    pub mma: [Option<String>; 3],  // grouped_mma_kernel<CB, LO, HI, FOLD true, KB 4> by range()
    pub rows: [Option<String>; 3], // grouped_rows_kernel<CB, 8, 4, 1, LO, HI, 2, FOLD false> by range()
    pub cp: [[Option<String>; 2]; 3], // grouped_cp_kernel<CB, 8, 4, 3, LO, HI, EPI> by range(), EPI - 1
    pub grouped: [[Option<String>; 3]; 3], // grouped_kernel<CB, NT, W, PF, LO, HI>: [setting][range], setting 0=(8,4,1), 1=(8,4,2), 2=(4,4,2)
}

impl<'a> Kernels<'a> {
    /// experts.cu's cubin and the codebook's (experts_cb<codebook>.cu); kernels by name (the anonymous namespace's
    /// hash changes with every build) and template arguments.
    pub fn load(
        d: &'a Driver,
        base_cubin: &[u8],
        cb_cubin: &[u8],
        codebook: u32,
    ) -> Result<Kernels<'a>, ExpertsError> {
        let base = Module::load(d, base_cubin)?;
        let cb = Module::load(d, cb_cubin)?;
        let mut group_count: Option<String> = None;
        let mut group_place: Option<String> = None;
        let mut work_list: Option<String> = None;
        let mut rot_in: Option<String> = None;
        let mut gateup_epilogue: Option<String> = None;
        let mut down_combine: Option<String> = None;
        let mut combine: Option<String> = None;
        let mut decode_prep: Option<String> = None;
        let mut group: Option<String> = None;
        let mut found: u16 = 0;
        const PLAIN: [(&[u8], u16); 9] = [
            (b"18group_count_kernelE", 1),
            (b"18group_place_kernelE", 2),
            (b"16work_list_kernelE", 4),
            (b"13rot_in_kernelI13__nv_bfloat16E", 8),
            (b"22gateup_epilogue_kernelE", 16),
            (b"19down_combine_kernelE", 32),
            (b"18decode_prep_kernelI13__nv_bfloat16E", 64),
            (b"12group_kernelE", 128),
            (b"14combine_kernelE", 256),
        ];
        let mut names = elf::Symbols::init(base_cubin).ok_or(ExpertsError::BadCubin)?;
        while let Some(name) = names.next() {
            for (pat, bit) in PLAIN {
                if find(name, pat).is_none() {
                    continue;
                }
                let s = std::str::from_utf8(name).map_err(|_| ExpertsError::BadCubin)?;
                base.function(s)?;
                let owned = s.to_string();
                match bit {
                    1 => group_count = Some(owned),
                    2 => group_place = Some(owned),
                    4 => work_list = Some(owned),
                    8 => rot_in = Some(owned),
                    16 => gateup_epilogue = Some(owned),
                    32 => down_combine = Some(owned),
                    64 => decode_prep = Some(owned),
                    256 => combine = Some(owned),
                    _ => group = Some(owned),
                }
                found |= bit;
            }
        }
        if found != 511 {
            return Err(ExpertsError::MissingKernel);
        }
        let mut mma: [Option<String>; 3] = std::array::from_fn(|_| None);
        let mut rows: [Option<String>; 3] = std::array::from_fn(|_| None);
        let mut cp: [[Option<String>; 2]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| None));
        let mut grouped: [[Option<String>; 3]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| None));
        let mut names = elf::Symbols::init(cb_cubin).ok_or(ExpertsError::BadCubin)?;
        while let Some(name) = names.next() {
            if let Some(at) = find(name, b"18grouped_mma_kernelI") {
                let mut t = [0i64; 5];
                if !template_args(&name[at + "18grouped_mma_kernel".len()..], &mut t) {
                    continue;
                }
                // <CB, LO, HI, FOLD, KB>
                if t[0] != codebook as i64 || t[3] != 1 || t[4] != 4 {
                    continue;
                }
                let s = std::str::from_utf8(name).map_err(|_| ExpertsError::BadCubin)?;
                cb.function(s)?;
                mma[range(t[1] as u32, t[2] as u32)] = Some(s.to_string());
            } else if let Some(at) = find(name, b"19grouped_rows_kernelI") {
                let mut t = [0i64; 8];
                if !template_args(&name[at + "19grouped_rows_kernel".len()..], &mut t) {
                    continue;
                }
                // <CB, NT, W, PF, LO, HI, G, FOLD>
                if t[0] != codebook as i64
                    || t[1] != 8
                    || t[2] != 4
                    || t[3] != 1
                    || t[6] != 2
                    || t[7] != 0
                {
                    continue;
                }
                let s = std::str::from_utf8(name).map_err(|_| ExpertsError::BadCubin)?;
                cb.function(s)?;
                rows[range(t[4] as u32, t[5] as u32)] = Some(s.to_string());
            } else if let Some(at) = find(name, b"14grouped_kernelI") {
                let mut t = [0i64; 6];
                if !template_args(&name[at + "14grouped_kernel".len()..], &mut t) {
                    continue;
                }
                // <CB, NT, W, PF, LO, HI>
                if t[0] != codebook as i64 || t[2] != 4 {
                    continue;
                }
                let setting = match (t[1], t[3]) {
                    (8, 1) => 0,
                    (8, 2) => 1,
                    (4, 2) => 2,
                    _ => continue,
                };
                let s = std::str::from_utf8(name).map_err(|_| ExpertsError::BadCubin)?;
                cb.function(s)?;
                grouped[setting][range(t[4] as u32, t[5] as u32)] = Some(s.to_string());
            } else if let Some(at) = find(name, b"17grouped_cp_kernelI") {
                let mut t = [0i64; 7];
                if !template_args(&name[at + "17grouped_cp_kernel".len()..], &mut t) {
                    continue;
                }
                // <CB, NT, W, S, LO, HI, EPI>: grouped_cp_launch's one setting, the gate / up (1) and down (2) epilogues
                if t[0] != codebook as i64
                    || t[1] != 8
                    || t[2] != 4
                    || t[3] != decode_stages() as i64
                    || t[6] < 1
                    || t[6] > 2
                {
                    continue;
                }
                let s = std::str::from_utf8(name).map_err(|_| ExpertsError::BadCubin)?;
                cb.function(s)?;
                cp[range(t[4] as u32, t[5] as u32)][(t[6] - 1) as usize] = Some(s.to_string());
            }
        }
        Ok(Kernels {
            base,
            cb,
            group: group.ok_or(ExpertsError::MissingKernel)?,
            group_count: group_count.ok_or(ExpertsError::MissingKernel)?,
            group_place: group_place.ok_or(ExpertsError::MissingKernel)?,
            work_list: work_list.ok_or(ExpertsError::MissingKernel)?,
            rot_in: rot_in.ok_or(ExpertsError::MissingKernel)?,
            gateup_epilogue: gateup_epilogue.ok_or(ExpertsError::MissingKernel)?,
            down_combine: down_combine.ok_or(ExpertsError::MissingKernel)?,
            combine: combine.ok_or(ExpertsError::MissingKernel)?,
            decode_prep: decode_prep.ok_or(ExpertsError::MissingKernel)?,
            mma,
            rows,
            cp,
            grouped,
        })
    }
}

/// The integer and bool template arguments of a mangled kernel name's "I...E" list ("ILi2ELi8ELb1ELi4EE" ->
/// 2, 8, 1, 4); false unless there are exactly out.len of them.
pub fn template_args(s: &[u8], out: &mut [i64]) -> bool {
    if s.is_empty() || s[0] != b'I' {
        return false;
    }
    let mut i: usize = 1;
    let mut n: usize = 0;
    while i < s.len() && s[i] == b'L' {
        if i + 2 >= s.len() {
            return false;
        }
        let kind = s[i + 1];
        let Some(e) = s[i + 2..].iter().position(|&b| b == b'E').map(|p| p + i + 2) else {
            return false;
        };
        if n == out.len() {
            return false;
        }
        out[n] = match kind {
            b'i' | b'b' => match std::str::from_utf8(&s[i + 2..e])
                .ok()
                .and_then(|t| t.parse::<i64>().ok())
            {
                Some(v) => v,
                None => return false,
            },
            _ => return false,
        };
        n += 1;
        i = e + 1;
    }
    n == out.len() && i < s.len() && s[i] == b'E'
}

/// A prompt Scratch (experts.py Scratch(prompt=True)) for up to `rows` rows of `slots` slots, and a chunk's work
/// lists: device addresses the caller allocated with these sizes and initial contents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub rows: usize,
    pub slots: usize,
    pub xg: u64,      // fp16 [rows * slots, D], zeros
    pub xu: u64,      // fp16 [rows * slots, D], zeros
    pub xd: u64,      // fp16 [rows * slots, I], zeros
    pub z: u64,       // fp32 [promptZ(D, I) * rows * slots], zeros
    pub no_y: u64,    // fp32 [1], zeros
    pub ids: u64,     // int32 [min(rows * slots, E)], zeros
    pub count: u64,   // int32 [1], zeros
    pub counts: u64,  // int32 [E], zeros
    pub members: u64, // int32 [min(rows * slots, E) * ceil(rows / 128) * 128], -1
    pub work_gu: u64, // int32 [listLen(rows * slots, maxu, 64) * 2]
    pub work_d: u64,  // int32 [listLen(rows * slots, maxu, 32) * 2]
}

impl Scratch {
    pub fn prompt_z(d: usize, i: usize) -> usize {
        (2 * i + d / 2).max(d)
    }

    /// Bytes of each buffer, in the field order above (xg .. work_d).
    pub fn sizes(rows: usize, slots: usize, d: usize, i: usize, e: usize) -> [usize; 11] {
        let p = rows * slots;
        let maxu = p.min(e);
        [
            2 * p * d,
            2 * p * d,
            2 * p * i,
            4 * Self::prompt_z(d, i) * p,
            4,
            4 * maxu,
            4,
            4 * e,
            4 * maxu * ((rows + 127) / 128 * 128),
            8 * list_len(p, maxu, MMA_ROWS_GU),
            8 * list_len(p, maxu, ROWS_ROWS_D),
        ]
    }
}

/// experts_grouped.cuh's DecodeEpi, field for field (C layout, its defaults; the C padding as zero fields, the bytes
/// every recorded launch passed): grouped_cp_kernel's by-value epilogue. The gate / up launch fills svh_g ..
/// act_mode, the down launch svh_d .. store_y, both pick, E, cnt, the readiness (ready, ready_cnt, epoch) and
/// discard.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodeEpi {
    pub pick: u64,
    pub e: c_int,
    pub pad0: c_int,
    pub svh_g: u64,
    pub svh_u: u64,
    pub suh_d: u64,
    pub xd: u64,
    pub limit: f32,
    pub act_mode: c_int,
    pub svh_d: u64,
    pub y: u64,
    pub wts: u64,
    pub add: u64,
    pub out: u64,
    pub store_y: c_int,
    pub pad1: c_int,
    pub cnt: u64,
    pub ready: u64,
    pub ready_cnt: u64,
    pub epoch: u64,
    pub discard: c_int,
    pub pad2: c_int,
}

impl Default for DecodeEpi {
    fn default() -> Self {
        Self {
            pick: 0,
            e: 0,
            pad0: 0,
            svh_g: 0,
            svh_u: 0,
            suh_d: 0,
            xd: 0,
            limit: 0.0,
            act_mode: 1,
            svh_d: 0,
            y: 0,
            wts: 0,
            add: 0,
            out: 0,
            store_y: 1,
            pad1: 0,
            cnt: 0,
            ready: 0,
            ready_cnt: 0,
            epoch: 0,
            discard: 0,
            pad2: 0,
        }
    }
}

const _: () = {
    // the layout the kernels were compiled with (pointers 8 bytes, ints and floats 4, C padding)
    assert!(std::mem::size_of::<DecodeEpi>() == 144);
    assert!(std::mem::offset_of!(DecodeEpi, svh_g) == 16);
    assert!(std::mem::offset_of!(DecodeEpi, cnt) == 104);
    assert!(std::mem::offset_of!(DecodeEpi, discard) == 136);
};

/// A decode Scratch (experts.py Scratch(prompt=False); the served engine's holds max(n, 64) rows) for windows of up
/// to `rows` rows of `slots` slots: device addresses the caller allocated with these sizes and initial contents. A
/// call writes ids, count and members (decode_prep), the routed slots' xg and xu rows (decode_prep), z and xd
/// (gate / up) and y (down) before it reads them. epoch is the call's number (decode_prep adds one) and ready[u]
/// the number expert place u's rows were last published to down under: both carry over from call to call. The
/// counters cnt_gu, cnt_d and ready_cnt start at zero and each launch's last program leaves them zero. Scratch's
/// counts, no_y and no_work reach no decode launch (experts.cu passes a null pointer for each tensor a launch does
/// not take).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeScratch {
    pub rows: usize,
    pub slots: usize,
    pub xg: u64,        // fp16 [rows * slots, D], zeros
    pub xu: u64,        // fp16 [rows * slots, D], zeros
    pub xd: u64,        // fp16 [rows * slots, I], zeros
    pub z: u64,         // fp32 [max(2 * gate/up splits * I, down splits * D) * rows * slots], zeros
    pub y: u64,         // fp32 [rows * slots, D], zeros
    pub cnt_gu: u64,    // int32 [maxu * max(1, I / 128)], zeros
    pub cnt_d: u64,     // int32 [rows * max(1, D / 128)], zeros
    pub epoch: u64,     // int32 [1], zeros
    pub ready: u64,     // int32 [max(1, maxu)], zeros
    pub ready_cnt: u64, // int32 [max(1, maxu)], zeros
    pub ids: u64,       // int32 [maxu], zeros
    pub count: u64,     // int32 [1], zeros
    pub members: u64,   // int32 [maxu * ceil(rows / 128) * 128], -1
    pub epi_ticket: u64, // int32 [epi_ticket_capacity()], zeros: the x3ld_epi launches' last-arrival ticket
}

impl DecodeScratch {
    /// The x3ld_epi ticket words the scratch holds: gate / up (expert places x member tiles x 128 columns) and down
    /// (rows x 128 columns) of any window up to `rows`, each word zeroed between launches by its last arriver.
    pub fn epi_ticket_capacity(rows: usize, slots: usize, d: usize, i: usize, e: usize) -> usize {
        let maxu = (rows * slots).min(e);
        let gu = maxu * ((rows + 15) / 16) * (i / 128);
        let dn = rows * (d / 128);
        gu.max(dn)
    }

    /// Bytes of each buffer, in the field order above (xg .. epi_ticket); maxu = min(rows * slots, E).
    pub fn sizes(
        rows: usize,
        slots: usize,
        d: usize,
        i: usize,
        e: usize,
    ) -> Result<[usize; 14], ExpertsError> {
        let p = rows * slots;
        let maxu = p.min(e);
        let one: usize = 1;
        let zrow = (2 * config(d, i, true)?[2] * i).max(config(i, d, false)?[2] * d);
        Ok([
            2 * p * d,
            2 * p * d,
            2 * p * i,
            4 * zrow * p,
            4 * p * d,
            4 * maxu * one.max(i / 128),
            4 * rows * one.max(d / 128),
            4,
            4 * one.max(maxu),
            4 * one.max(maxu),
            4 * maxu,
            4,
            4 * maxu * ((rows + 127) / 128 * 128),
            4 * Self::epi_ticket_capacity(rows, slots, d, i, e),
        ])
    }
}

/// Which kernel a decode launch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeKernel {
    Prep,
    GateUp,
    Down,
}

/// One of decode's launches: its kernel (decode_prep, or grouped_cp_kernel with the gate / up or the down epilogue
/// at K2 range `range`), configuration and arguments.
pub struct DecodeLaunch {
    pub kernel: DecodeKernel,
    pub range: usize,
    pub cfg: Config,
    pub args: Args,
}

/// Which kernel a prompt launch runs; the ranged kernels carry the K2 range they were picked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptKernel {
    GroupCount,
    GroupPlace,
    WorkList,
    RotIn,
    Mma { range: usize },
    GateUpEpilogue,
    Rows { range: usize },
    DownCombine,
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

/// decode's first launch (experts.cu exl3x_decode_prep_cuda): block 0 adds one to epoch, groups the picks (ids,
/// count, members) and combines the rows that route no slot; the other blocks rotate gate / up's input rows, a warp
/// a (member, 128 columns, matrix).
fn decode_prep_launch(
    ex: &Experts,
    sc: &DecodeScratch,
    x: u64,
    x_stride: usize,
    pick: u64,
    wts: u64,
    out: u64,
    r: usize,
) -> DecodeLaunch {
    let d: usize = ex.dims as usize;
    let e: usize = ex.count as usize;
    let slots = sc.slots;
    let p = r * slots;
    let mut prep = Args::new();
    prep.add(x);
    prep.add(x_stride as c_int);
    for v in [pick, ex.suh_g, ex.suh_u, sc.xg, sc.xu] {
        prep.add(v);
    }
    for v in [d, slots, e, r] {
        prep.add(v as c_int);
    }
    for v in [sc.ids, sc.count, sc.members] {
        prep.add(v);
    }
    prep.add(r as c_int); // maxm: the member lists' stride
    for v in [wts, sc.y, 0u64, out] {
        prep.add(v); // no add
    }
    for v in [d, 1usize] {
        prep.add(v as c_int); // store_y: a slot that is not routed adds the y it finds
    }
    prep.add(sc.epoch);
    let prep_warps = PREP_THREADS / 32;
    let blocks = 1 + (p * (d / 128) * 2 + prep_warps - 1) / prep_warps;
    DecodeLaunch {
        kernel: DecodeKernel::Prep,
        range: 0,
        cfg: grid_cfg([blocks, 1, 1], PREP_THREADS, (2 * p * 4) as u32, false),
        args: prep,
    }
}

/// decode's three launches in order: experts.py _routed_fused, experts.cu exl3x_decode_prep_cuda and
/// exl3x_grouped_decode_cuda, experts_grouped.cuh grouped_cp_launch.
#[allow(clippy::too_many_arguments)]
pub fn decode_launches(
    ex: &Experts,
    sc: &DecodeScratch,
    x: u64,
    x_stride: usize,
    pick: u64,
    wts: u64,
    out: u64,
    r: usize,
    limit: f32,
) -> Result<[DecodeLaunch; 3], ExpertsError> {
    let d: usize = ex.dims as usize;
    let i: usize = ex.width as usize;
    let e: usize = ex.count as usize;
    let slots = sc.slots;
    // a window holds up to exact_rows rows (the scratch's): the callers send chunks of fewer than exact_rows rows
    // here (routed()), and a round of round.max_rows = exact_rows rows (4 member tiles, as 49..63; maxm <= 128
    // threads)
    if r == 0 || r > EXACT_ROWS || r > sc.rows {
        return Err(ExpertsError::NotADecodeWindow);
    }
    // routed()'s gate of the fused path: GLM's tiles for gate / up (8 n tiles, 4 warps) and down (one split),
    // 128-column blocks, at most 32 slots; and every trellis 16-byte aligned (weights packs each at a multiple of 16
    // bytes)
    let cgu = config(d, i, true)?;
    let cd = config(i, d, false)?;
    if cgu[0] != 8 || cgu[1] != 4 || cd[0] != 8 || cd[1] != 4 || cd[2] != 1 {
        return Err(ExpertsError::UnsupportedShape);
    }
    if i % 128 != 0 || d % 128 != 0 || slots > 32 {
        return Err(ExpertsError::UnsupportedShape);
    }
    let p = r * slots;
    let maxu = p.min(e); // the window's expert places (Scratch.window): ids [maxu], members [maxu, R]
    let mt = (r + 15) / 16; // a place's 16-row member tiles

    let prep = decode_prep_launch(ex, sc, x, x_stride, pick, wts, out, r);

    // gate and up: grid (places, I / 128, 2 matrices x K splits x member tiles), 4 warps copying trellis words
    // through 3-stage rings, the last place first; the program completing a (place, 128 columns) sums the splits
    // into the gate / up epilogue (xd) and the place's last such program publishes ready[place] = epoch; with
    // discard the summed partials (8 x splits <= 32 lanes) and the place's rotated rows leave L2 unwritten
    let mut gu = Args::new();
    for v in [
        sc.xg,
        sc.xu,
        ex.gate_ptr,
        ex.up_ptr,
        ex.gate_k2,
        ex.up_k2,
        sc.ids,
        sc.count,
        sc.members,
        sc.z,
    ] {
        gu.add(v);
    }
    for v in [d, i, p, cgu[2], r, slots] {
        gu.add(v as c_int);
    }
    gu.add(DecodeEpi {
        pick,
        e: e as c_int,
        svh_g: ex.svh_g,
        svh_u: ex.svh_u,
        suh_d: ex.suh_d,
        xd: sc.xd,
        limit,
        act_mode: ACT_F32,
        cnt: sc.cnt_gu,
        ready: sc.ready,
        ready_cnt: sc.ready_cnt,
        epoch: sc.epoch,
        discard: (8 * cgu[2] <= 32) as c_int,
        ..DecodeEpi::default()
    });

    // down: grid (places, D / 128, member tiles), one split; a program copies its first trellis steps, waits for
    // its place's ready == epoch, writes its rows' slot outputs to y, and the program completing a (row, 128
    // columns) combines the row's slots with wts into out, then drops their y from L2 (4 x slots <= 32 lanes);
    // limit and act_mode keep DecodeEpi's defaults
    let mut dn = Args::new();
    for v in [
        sc.xd,
        sc.xd,
        ex.down_ptr,
        ex.down_ptr,
        ex.down_k2,
        ex.down_k2,
        sc.ids,
        sc.count,
        sc.members,
        sc.z,
    ] {
        dn.add(v);
    }
    for v in [i, d, p, 1, r, slots] {
        dn.add(v as c_int);
    }
    dn.add(DecodeEpi {
        pick,
        e: e as c_int,
        svh_d: ex.svh_d,
        y: sc.y,
        wts,
        out,
        cnt: sc.cnt_d,
        ready: sc.ready,
        ready_cnt: sc.ready_cnt,
        epoch: sc.epoch,
        discard: (4 * slots <= 32) as c_int,
        ..DecodeEpi::default()
    });

    Ok([
        prep,
        DecodeLaunch {
            kernel: DecodeKernel::GateUp,
            range: range(ex.k2_gu[0], ex.k2_gu[1]),
            cfg: grid_cfg([maxu, i / 128, 2 * cgu[2] * mt], 4 * 32, 0, true),
            args: gu,
        },
        DecodeLaunch {
            kernel: DecodeKernel::Down,
            range: range(ex.k2_d[0], ex.k2_d[1]),
            cfg: grid_cfg([maxu, d / 128, mt], 4 * 32, 0, true),
            args: dn,
        },
    ])
}

/// routed(x, pick, wts, ex, s, None, R, limit, ACT_F32, before_down=None, shared_slot=slots - 1) on a decode window
/// (R < 64), the served Model.moe's one call a layer: out fp32 [R, D] = each row's slots' expert outputs weighted by
/// wts, summed in slot order. x bf16 [R, D] (row stride x_stride elements), pick int32 and wts fp32 [R, slots]
/// contiguous, every pick an expert id (the shared expert, the last, in every row's last slot); out need not be
/// initialized. Three launches on `stream`: decode_prep plain, gate / up and down as programmatic dependents.
/// TF_EXL3_DECODE=old picks routed()'s "old" decode path (six launches with grouped_kernel) over the fused one.
fn decode_old_enabled() -> bool {
    static MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var("TF_EXL3_DECODE").as_deref() == Ok("old"))
}

/// The "old" decode path's launches in order (experts.py routed() with DECODE "old"): group, rot_in,
/// grouped_kernel (gate / up), gateup_epilogue, grouped_kernel (down), down_combine. Same scratch, same bits.
#[allow(clippy::too_many_arguments)]
pub fn decode_old_launches(
    ex: &Experts,
    sc: &DecodeScratch,
    x: u64,
    x_stride: usize,
    pick: u64,
    wts: u64,
    out: u64,
    r: usize,
    limit: f32,
) -> Result<Vec<(OldKernel, Config, Args)>, ExpertsError> {
    let d: usize = ex.dims as usize;
    let i: usize = ex.width as usize;
    let e: usize = ex.count as usize;
    let slots = sc.slots;
    if r == 0 || r > EXACT_ROWS || r > sc.rows {
        return Err(ExpertsError::NotADecodeWindow);
    }
    let cgu = config(d, i, true)?;
    let cd = config(i, d, false)?;
    if cgu[0] != 8 || cgu[1] != 4 || cd[0] != 8 || cd[1] != 4 || cd[2] != 1 {
        return Err(ExpertsError::UnsupportedShape);
    }
    if i % 128 != 0 || d % 128 != 0 || slots > 32 {
        return Err(ExpertsError::UnsupportedShape);
    }
    let setting = |nt: usize, pf: usize| match (nt, pf) {
        (8, 1) => Some(0usize),
        (8, 2) => Some(1),
        (4, 2) => Some(2),
        _ => None,
    };
    let gu_setting = setting(cgu[0], cgu[3]).ok_or(ExpertsError::NoTileSetting)?;
    let d_setting = setting(cd[0], cd[3]).ok_or(ExpertsError::NoTileSetting)?;
    let p = r * slots;
    let maxu = p.min(e);
    let maxm = r; // the window's members stride (experts.py Scratch.window)
    let mt = (maxm + 15) / 16;

    let mut ls = Vec::with_capacity(6);

    // group: one block, the picks staged in dynamic shared memory (R * slots ints)
    let mut a = Args::new();
    for v in [pick, sc.ids, sc.count, sc.members] {
        a.add(v);
    }
    for v in [r, slots, e, maxm] {
        a.add(v as c_int);
    }
    ls.push((
        OldKernel::Group,
        grid_cfg([1, 1, 1], GROUP_THREADS, (p * 4) as u32, false),
        a,
    ));

    // rot_in: gate / up's rotated rows
    let mut a = Args::new();
    a.add(x);
    a.add(x_stride as c_int);
    for v in [pick, ex.suh_g, ex.suh_u, sc.xg, sc.xu] {
        a.add(v);
    }
    for v in [d, slots, e] {
        a.add(v as c_int);
    }
    ls.push((
        OldKernel::RotIn,
        grid_cfg([p, d / 128, 2], 32, 0, false),
        a,
    ));

    // gate and up: grid (places, I / (16 * nt), 2 matrices x splits x member tiles)
    let mut a = Args::new();
    for v in [
        sc.xg,
        sc.xu,
        ex.gate_ptr,
        ex.up_ptr,
        ex.gate_k2,
        ex.up_k2,
        sc.ids,
        sc.count,
        sc.members,
        sc.z,
    ] {
        a.add(v);
    }
    for v in [d, i, p, cgu[2], maxm, slots] {
        a.add(v as c_int);
    }
    ls.push((
        OldKernel::GateUp {
            setting: gu_setting,
            range: range(ex.k2_gu[0], ex.k2_gu[1]),
        },
        grid_cfg([maxu, i / (16 * cgu[0]), 2 * cgu[2] * mt], 4 * 32, 0, false),
        a,
    ));

    // gateup_epilogue: SK = the gate / up splits (the old path writes them unfolded)
    let mut a = Args::new();
    for v in [sc.z, pick, ex.svh_g, ex.svh_u, ex.suh_d, sc.xd] {
        a.add(v);
    }
    for v in [p, i, cgu[2], e] {
        a.add(v as c_int);
    }
    a.add(limit);
    a.add(ACT_F32);
    ls.push((
        OldKernel::GateUpEpilogue,
        grid_cfg([p, i / 128, 1], 32, 0, false),
        a,
    ));

    // down: grid (places, D / (16 * nt), splits x member tiles), one matrix
    let mut a = Args::new();
    for v in [
        sc.xd,
        sc.xd,
        ex.down_ptr,
        ex.down_ptr,
        ex.down_k2,
        ex.down_k2,
        sc.ids,
        sc.count,
        sc.members,
        sc.z,
    ] {
        a.add(v);
    }
    for v in [i, d, p, cd[2], maxm, slots] {
        a.add(v as c_int);
    }
    ls.push((
        OldKernel::Down {
            setting: d_setting,
            range: range(ex.k2_d[0], ex.k2_d[1]),
        },
        grid_cfg([maxu, d / (16 * cd[0]), cd[2] * mt], 4 * 32, 0, false),
        a,
    ));

    // down_combine: writes the per-slot y (store_y = 1) and sums the row's slots into out
    let mut a = Args::new();
    for v in [sc.z, pick, ex.svh_d, sc.y, wts, 0u64, out] {
        a.add(v);
    }
    for v in [p, d, cd[2], e, slots, 1usize] {
        a.add(v as c_int);
    }
    ls.push((
        OldKernel::DownCombine,
        grid_cfg([r, d / 128, 1], 32 * slots, 0, false),
        a,
    ));

    Ok(ls)
}

/// The old decode path's launches on `stream`.
#[allow(clippy::too_many_arguments)]
pub fn decode_old(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    ex: &Experts,
    sc: &DecodeScratch,
    x: u64,
    x_stride: usize,
    pick: u64,
    wts: u64,
    out: u64,
    r: usize,
    limit: f32,
) -> Result<(), ExpertsError> {
    let launches = decode_old_launches(ex, sc, x, x_stride, pick, wts, out, r, limit)?;
    for (kernel, cfg, mut args) in launches {
        let (module, name) = match kernel {
            OldKernel::Group => (&k.base, k.group.as_str()),
            OldKernel::RotIn => (&k.base, k.rot_in.as_str()),
            OldKernel::GateUpEpilogue => (&k.base, k.gateup_epilogue.as_str()),
            OldKernel::DownCombine => (&k.base, k.down_combine.as_str()),
            OldKernel::GateUp { setting, range } => (
                &k.cb,
                k.grouped[setting][range]
                    .as_deref()
                    .ok_or(ExpertsError::MissingKernel)?,
            ),
            OldKernel::Down { setting, range } => (
                &k.cb,
                k.grouped[setting][range]
                    .as_deref()
                    .ok_or(ExpertsError::MissingKernel)?,
            ),
        };
        let f = module.function(name)?;
        f.launch(cfg, stream, &mut args)?;
    }
    Ok(())
}

/// Which kernel an old-path decode launch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OldKernel {
    Group,
    RotIn,
    GateUp { setting: usize, range: usize },
    GateUpEpilogue,
    Down { setting: usize, range: usize },
    DownCombine,
}

/// The x3ld / x3ld_epi decode path's plan: decode_prep (the grouping and the rotated rows), the gate / up and down
/// grouped kernels, and the fused epilogues when `TF_DSV41_X3LD_EPI` is on and both checks pass.
pub struct X3ldPlan {
    pub prep: DecodeLaunch,
    pub gu: x3ld::Grouped,
    pub dn: x3ld::Grouped,
    pub epi: Option<X3ldEpiPlan>,
}

/// The two x3ld_epi launches' operands: gate / up (`gu`) and down (`dn`, fp32 out: the MoE partial). The gate / up
/// launch is the served `pd = 1` instance; down takes `TF_DSV41_X3LD_EPI_PD` (default 2).
pub struct X3ldEpiPlan {
    pub kind: x3ld::EpiKind,
    pub gu_pd: u32,
    pub dn_pd: u32,
    pub gu: x3ld::Epi,
    pub dn: x3ld::Epi,
}

/// Logs the first decode plan of the process (once): which path ran and why, so serve.log shows whether decode took
/// x3ld_epi, plain x3ld or the grouped_cp_kernel fallback.
fn log_x3ld_plan(msg: impl FnOnce() -> String) {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| eprintln!("x3ld: first decode plan: {}", msg()));
}

/// The x3ld decode path's plan: decode_prep, then either the two x3ld_epi launches (gate/up and down with their
/// epilogues in the tail, behind a ticket) or the plain x3ld gate / up + gateup_epilogue and x3ld down +
/// down_combine. None when the shapes or K2 ranges are outside what the x3ld images serve: `decode` then falls back
/// to the grouped_cp_kernel path.
#[allow(clippy::too_many_arguments)]
pub fn decode_x3ld_launches(
    ex: &Experts,
    sc: &DecodeScratch,
    x: u64,
    x_stride: usize,
    pick: u64,
    wts: u64,
    out: u64,
    r: usize,
    limit: f32,
    epi: bool,
    epi_pd: u32,
) -> Result<Option<X3ldPlan>, ExpertsError> {
    let d: usize = ex.dims as usize;
    let i: usize = ex.width as usize;
    let e: usize = ex.count as usize;
    let slots = sc.slots;
    if r == 0 || r > EXACT_ROWS || r > sc.rows {
        return Err(ExpertsError::NotADecodeWindow);
    }
    // the member codes pack the slot in 5 bits (row * 32 + slot)
    if slots == 0 || slots > 32 {
        return Ok(None);
    }
    let p = r * slots;
    let maxu = p.min(e);
    let gu = x3ld::Grouped {
        x0: sc.xg,
        x1: sc.xu,
        tp0: ex.gate_ptr,
        tp1: ex.up_ptr,
        k2_0: ex.gate_k2,
        k2_1: ex.up_k2,
        uids: sc.ids,
        ucount: sc.count,
        members: sc.members,
        z: sc.z,
        mats: 2,
        k: d,
        n: i,
        p,
        sk: 4,
        slots,
        maxm: r,
        nexp: maxu,
        lo: ex.k2_gu[0],
        hi: ex.k2_gu[1],
    };
    let dn = x3ld::Grouped {
        x0: sc.xd,
        x1: sc.xd,
        tp0: ex.down_ptr,
        tp1: ex.down_ptr,
        k2_0: ex.down_k2,
        k2_1: ex.down_k2,
        uids: sc.ids,
        ucount: sc.count,
        members: sc.members,
        z: sc.z,
        mats: 1,
        k: i,
        n: d,
        p,
        sk: 1,
        slots,
        maxm: r,
        nexp: maxu,
        lo: ex.k2_d[0],
        hi: ex.k2_d[1],
    };
    // the plain path (x3ld at nt 8, pd 1, probe 0) must serve both projections
    let gu_check = x3ld::x3ld_check(&gu, 8, 1, 0);
    let dn_check = x3ld::x3ld_check(&dn, 8, 1, 0);
    if gu_check.is_err() || dn_check.is_err() {
        log_x3ld_plan(|| {
            format!(
                "path=grouped_cp_kernel fallback (x3ld_check gu={:?} dn={:?}) r={r} D={d} I={i} E={e} \
                 slots={slots} k2_gu={:?} k2_d={:?}",
                gu_check.as_ref().err(),
                dn_check.as_ref().err(),
                ex.k2_gu,
                ex.k2_d
            )
        });
        return Ok(None);
    }
    let prep = decode_prep_launch(ex, sc, x, x_stride, pick, wts, out, r);
    let mut epi_plan = None;
    let mut epi_why = String::new();
    if epi {
        // gate / up is the served pd = 1 instance; down takes TF_DSV41_X3LD_EPI_PD (1 or 2)
        let gu_epi = x3ld::x3ld_epi_check(&gu, x3ld::EpiKind::Gu, 1);
        let dn_epi = x3ld::x3ld_epi_check(&dn, x3ld::EpiKind::Dn, epi_pd);
        match (gu_epi, dn_epi) {
            (Ok(gc), Ok(dc)) => {
                let words = x3ld::epi_ticket_words(&gu, x3ld::EpiKind::Gu)
                    .max(x3ld::epi_ticket_words(&dn, x3ld::EpiKind::Dn));
                let cap = DecodeScratch::epi_ticket_capacity(sc.rows, sc.slots, d, i, e);
                if sc.epi_ticket != 0 && pick != 0 && words <= cap {
                    epi_plan = Some(X3ldEpiPlan {
                        kind: x3ld::EpiKind::Dn,
                        gu_pd: 1,
                        dn_pd: epi_pd,
                        gu: x3ld::Epi {
                            pick,
                            sv0: ex.svh_g,
                            sv1: ex.svh_u,
                            sd: ex.suh_d,
                            xd: sc.xd,
                            e: e as c_int,
                            limit,
                            act_mode: ACT_F32,
                            ticket: sc.epi_ticket,
                            ..x3ld::Epi::default()
                        },
                        dn: x3ld::Epi {
                            pick,
                            sv0: ex.svh_d,
                            y: sc.y,
                            wts,
                            out,
                            e: e as c_int,
                            ticket: sc.epi_ticket,
                            ..x3ld::Epi::default()
                        },
                    });
                    epi_why = format!(
                        "gu_pd=1 dn_pd={epi_pd} gu_range={} dn_range={} ticket_words={words}/{cap}",
                        gc.range, dc.range
                    );
                } else {
                    epi_why = format!(
                        "refused: ticket_words={words} cap={cap} ticket=0x{:x} pick=0x{pick:x}",
                        sc.epi_ticket
                    );
                }
            }
            (g, d) => {
                epi_why = format!("refused: gu={:?} dn={:?}", g.err(), d.err());
            }
        }
    } else {
        epi_why.push_str("off");
    }
    if epi_plan.is_some() {
        log_x3ld_plan(|| {
            format!(
                "path=x3ld_epi ({epi_why}) range={} r={r} D={d} I={i} E={e} slots={slots} P={p} maxm={r} nexp={maxu} \
                 k2_gu={:?} k2_d={:?}",
                gu_check.as_ref().expect("checked above").range,
                ex.k2_gu,
                ex.k2_d
            )
        });
    } else {
        log_x3ld_plan(|| {
            format!(
                "path=plain x3ld + gateup_epilogue/down_combine (epi {epi_why}) range={} r={r} D={d} I={i} E={e} \
                 slots={slots} P={p} maxm={r} nexp={maxu} k2_gu={:?} k2_d={:?}",
                gu_check.as_ref().expect("checked above").range,
                ex.k2_gu,
                ex.k2_d
            )
        });
    }
    Ok(Some(X3ldPlan {
        prep,
        gu,
        dn,
        epi: epi_plan,
    }))
}

/// The x3ld / x3ld_epi decode path on `stream`: decode_prep, then the fused epilogues (x3ld_epi) or the plain x3ld
/// kernels with gateup_epilogue / down_combine.
#[allow(clippy::too_many_arguments)]
fn decode_x3ld(
    k: &Kernels<'_>,
    x3ld_k: &x3ld::Kernels<'_>,
    stream: &Stream<'_>,
    ex: &Experts,
    sc: &DecodeScratch,
    plan: X3ldPlan,
    pick: u64,
    wts: u64,
    out: u64,
    r: usize,
    limit: f32,
) -> Result<(), ExpertsError> {
    {
        let mut prep = plan.prep;
        k.base
            .function(&k.decode_prep)?
            .launch(prep.cfg, stream, &mut prep.args)?;
    }
    let d: usize = ex.dims as usize;
    let i: usize = ex.width as usize;
    let e: usize = ex.count as usize;
    let p = r * sc.slots;
    if let Some(ep) = plan.epi {
        x3ld_k.x3ld_epi(stream, &plan.gu, x3ld::EpiKind::Gu, ep.gu_pd, ep.gu)?;
        x3ld_k.x3ld_epi(stream, &plan.dn, ep.kind, ep.dn_pd, ep.dn)?;
        return Ok(());
    }
    // gate / up: x3ld, then gateup_epilogue (SK = the gate / up splits, unfolded)
    x3ld_k.x3ld(stream, &plan.gu, 8, 1, 0, false)?;
    let mut a = Args::new();
    for v in [sc.z, pick, ex.svh_g, ex.svh_u, ex.suh_d, sc.xd] {
        a.add(v);
    }
    for v in [p, i, 4, e] {
        a.add(v as c_int);
    }
    a.add(limit);
    a.add(ACT_F32);
    k.base
        .function(&k.gateup_epilogue)?
        .launch(grid_cfg([p, i / 128, 1], 32, 0, false), stream, &mut a)?;
    // down: x3ld, then down_combine (one split, store_y = 0: nothing reads y after the combine)
    x3ld_k.x3ld(stream, &plan.dn, 8, 1, 0, false)?;
    let mut a = Args::new();
    for v in [sc.z, pick, ex.svh_d, sc.y, wts, 0u64, out] {
        a.add(v);
    }
    for v in [p, d, 1, e, sc.slots, 0usize] {
        a.add(v as c_int);
    }
    k.base
        .function(&k.down_combine)?
        .launch(grid_cfg([r, d / 128, 1], 32 * sc.slots, 0, false), stream, &mut a)?;
    Ok(())
}

/// routed(x, pick, wts, ex, s, None, R, limit, ACT_F32, before_down=None, shared_slot=slots - 1) on a decode window
/// (R < 64), the served Model.moe's one call a layer: out fp32 [R, D] = each row's slots' expert outputs weighted by
/// wts, summed in slot order. x bf16 [R, D] (row stride x_stride elements), pick int32 and wts fp32 [R, slots]
/// contiguous, every pick an expert id (the shared expert, the last, in every row's last slot); out need not be
/// initialized. `TF_DSV41_X3LD_EPI` (default on) takes the x3ld_epi path when its checks pass, else the plain x3ld
/// path when the shapes fit, else the grouped_cp_kernel path (`decode_launches`); `TF_EXL3_DECODE=old` keeps the old
/// six-launch path. All on `stream`.
#[allow(clippy::too_many_arguments)]
pub fn decode(
    k: &Kernels<'_>,
    x3ld_k: &x3ld::Kernels<'_>,
    stream: &Stream<'_>,
    ex: &Experts,
    sc: &DecodeScratch,
    x: u64,
    x_stride: usize,
    pick: u64,
    wts: u64,
    out: u64,
    r: usize,
    limit: f32,
    x3ld_epi: bool,
    x3ld_epi_pd: u32,
) -> Result<(), ExpertsError> {
    if decode_old_enabled() {
        return decode_old(k, stream, ex, sc, x, x_stride, pick, wts, out, r, limit);
    }
    if let Some(plan) =
        decode_x3ld_launches(ex, sc, x, x_stride, pick, wts, out, r, limit, x3ld_epi, x3ld_epi_pd)?
    {
        return decode_x3ld(k, x3ld_k, stream, ex, sc, plan, pick, wts, out, r, limit);
    }
    let mut ls = decode_launches(ex, sc, x, x_stride, pick, wts, out, r, limit)?;
    let mut names: [&str; 3] = [""; 3];
    for (l, n) in ls.iter().zip(names.iter_mut()) {
        *n = match l.kernel {
            DecodeKernel::Prep => k.decode_prep.as_str(),
            DecodeKernel::GateUp => k.cp[l.range][0]
                .as_deref()
                .ok_or(ExpertsError::MissingKernel)?,
            DecodeKernel::Down => k.cp[l.range][1]
                .as_deref()
                .ok_or(ExpertsError::MissingKernel)?,
        };
    }
    for (l, name) in ls.iter_mut().zip(names) {
        let f = match l.kernel {
            DecodeKernel::Prep => k.base.function(name)?,
            DecodeKernel::GateUp | DecodeKernel::Down => k.cb.function(name)?,
        };
        f.launch(l.cfg, stream, &mut l.args)?;
    }
    Ok(())
}

/// The prompt chunk's launches in order (routed() on R >= 64 rows): out fp32 [R, D] = each row's slots' expert
/// outputs weighted by wts, summed in slot order. x bf16 [R, D] (row stride x_stride elements), pick int32 and wts
/// fp32 [R, slots] contiguous; every pick an expert id (the shared expert is the last).
///
/// The mma launch is skipped when n_gu is 0 and the down launch when n_d is 0; the ranged kernel names are checked
/// by `prompt()` before any launch, as the Zig build looks them up before its launches.
#[allow(clippy::too_many_arguments)]
pub fn prompt_launches(
    ex: &Experts,
    sc: &Scratch,
    x: u64,
    x_stride: usize,
    pick: u64,
    wts: u64,
    out: u64,
    r: usize,
    limit: f32,
) -> Result<Vec<(PromptKernel, Config, Args)>, ExpertsError> {
    let d: usize = ex.dims as usize;
    let i: usize = ex.width as usize;
    let e: usize = ex.count as usize;
    let slots = sc.slots;
    if r < EXACT_ROWS || r > sc.rows {
        return Err(ExpertsError::NotAPromptChunk);
    }
    if slots > 32 || i % 128 != 0 || d % 128 != 0 {
        return Err(ExpertsError::UnsupportedShape);
    }
    let cgu = config(d, i, true)?;
    let cd = config(i, d, false)?;
    // the served fast path: mma for gate / up (K chains a multiple of MMA_KB), grouped_rows for down
    let chain_gu = (d / 16) / (cgu[1] * cgu[2]);
    if (d / 16) % (cgu[1] * cgu[2]) != 0 || chain_gu % 4 != 0 {
        return Err(ExpertsError::UnsupportedShape);
    }
    let chain_d = (i / 16) / (cd[1] * cd[2]);
    if (i / 16) % (cd[1] * cd[2]) == 0 && chain_d % 4 == 0 {
        return Err(ExpertsError::UnsupportedShape); // down would take mma
    }
    if cd[2] != 1 {
        return Err(ExpertsError::UnsupportedShape);
    }
    let p = r * slots;
    let maxu = p.min(e);
    let maxm = member_stride(r);
    let n_gu = list_len(p, maxu, MMA_ROWS_GU);
    let n_d = list_len(p, maxu, ROWS_ROWS_D);

    let mut launches = Vec::new();

    // group_count
    let mut a = Args::new();
    a.add(pick);
    a.add(sc.counts);
    a.add(p as c_int);
    launches.push((
        PromptKernel::GroupCount,
        grid_cfg([e, 1, 1], PLACE_THREADS, 0, false),
        a,
    ));

    // group_place
    let mut a = Args::new();
    for v in [pick, sc.counts, sc.ids, sc.count, sc.members] {
        a.add(v);
    }
    for v in [p, slots, e, maxm] {
        a.add(v as c_int);
    }
    launches.push((
        PromptKernel::GroupPlace,
        grid_cfg([e, 1, 1], PLACE_THREADS, 0, false),
        a,
    ));

    // work_list: skip_e = -1 (no shared-dense GEMM)
    let mut a = Args::new();
    for v in [sc.counts, sc.ids, sc.count] {
        a.add(v);
    }
    a.add(maxu as c_int);
    a.add(sc.work_gu);
    a.add(MMA_ROWS_GU as c_int);
    a.add(n_gu as c_int);
    a.add(sc.work_d);
    a.add(ROWS_ROWS_D as c_int);
    a.add(n_d as c_int);
    a.add(-1 as c_int);
    launches.push((
        PromptKernel::WorkList,
        grid_cfg([1, 1, 1], LIST_THREADS, 0, false),
        a,
    ));

    // rot_in
    let mut a = Args::new();
    a.add(x);
    a.add(x_stride as c_int);
    for v in [pick, ex.suh_g, ex.suh_u, sc.xg, sc.xu] {
        a.add(v);
    }
    for v in [d, slots, e] {
        a.add(v as c_int);
    }
    launches.push((
        PromptKernel::RotIn,
        grid_cfg([p, d / 128, 2], 32, 0, false),
        a,
    ));

    // gate and up: grid (1, N / 64, pairs x 2 matrices), the K splits summed in the program (FOLD)
    if n_gu > 0 {
        let mut a = Args::new();
        for v in [
            sc.xg,
            sc.xu,
            ex.gate_ptr,
            ex.up_ptr,
            ex.gate_k2,
            ex.up_k2,
            sc.ids,
            sc.count,
            sc.members,
            sc.z,
        ] {
            a.add(v);
        }
        for v in [d, i, p, cgu[2], cgu[1], maxm, slots, n_gu] {
            a.add(v as c_int);
        }
        a.add(sc.work_gu);
        launches.push((
            PromptKernel::Mma {
                range: range(ex.k2_gu[0], ex.k2_gu[1]),
            },
            grid_cfg([1, i / MMA_COLS, n_gu * 2], 256, 0, false),
            a,
        ));
    }

    // gateup_epilogue
    let mut a = Args::new();
    for v in [sc.z, pick, ex.svh_g, ex.svh_u, ex.suh_d, sc.xd] {
        a.add(v);
    }
    for v in [p, i, 1, e] {
        a.add(v as c_int);
    }
    a.add(limit);
    a.add(ACT_F32);
    launches.push((
        PromptKernel::GateUpEpilogue,
        grid_cfg([p, i / 128, 1], 32, 0, false),
        a,
    ));

    // down: grid (1, D / 128, pairs), 4 warps, two 16-row member tiles a program, one split
    if n_d > 0 {
        let mut a = Args::new();
        for v in [
            sc.xd,
            sc.xd,
            ex.down_ptr,
            ex.down_ptr,
            ex.down_k2,
            ex.down_k2,
            sc.ids,
            sc.count,
            sc.members,
            sc.z,
        ] {
            a.add(v);
        }
        for v in [i, d, p, 1, maxm, slots, n_d] {
            a.add(v as c_int);
        }
        a.add(sc.work_d);
        launches.push((
            PromptKernel::Rows {
                range: range(ex.k2_d[0], ex.k2_d[1]),
            },
            grid_cfg([1, d / 128, n_d], 4 * 32, 0, false),
            a,
        ));
    }

    // down_combine
    let mut a = Args::new();
    for v in [sc.z, pick, ex.svh_d, sc.no_y, wts, 0u64, out] {
        a.add(v);
    }
    for v in [p, d, 1, e, slots, 0usize] {
        a.add(v as c_int);
    }
    launches.push((
        PromptKernel::DownCombine,
        grid_cfg([r, d / 128, 1], 32 * slots, 0, false),
        a,
    ));

    Ok(launches)
}

/// routed(x, pick, wts, ex, s, out, R, limit, ACT_F32) on a prompt chunk (R >= 64): resolves each launch's kernel
/// and launches it on `stream` in order.
#[allow(clippy::too_many_arguments)]
pub fn prompt(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    ex: &Experts,
    sc: &Scratch,
    x: u64,
    x_stride: usize,
    pick: u64,
    wts: u64,
    out: u64,
    r: usize,
    limit: f32,
) -> Result<(), ExpertsError> {
    let launches = prompt_launches(ex, sc, x, x_stride, pick, wts, out, r, limit)?;
    let mma_name = k.mma[range(ex.k2_gu[0], ex.k2_gu[1])]
        .as_deref()
        .ok_or(ExpertsError::MissingKernel)?;
    let down_name = k.rows[range(ex.k2_d[0], ex.k2_d[1])]
        .as_deref()
        .ok_or(ExpertsError::MissingKernel)?;
    for (kernel, cfg, mut args) in launches {
        let name = match kernel {
            PromptKernel::GroupCount => k.group_count.as_str(),
            PromptKernel::GroupPlace => k.group_place.as_str(),
            PromptKernel::WorkList => k.work_list.as_str(),
            PromptKernel::RotIn => k.rot_in.as_str(),
            PromptKernel::Mma { .. } => mma_name,
            PromptKernel::GateUpEpilogue => k.gateup_epilogue.as_str(),
            PromptKernel::Rows { .. } => down_name,
            PromptKernel::DownCombine => k.down_combine.as_str(),
        };
        // the plain kernels live in experts.cu's module; the grouped mma / rows kernels in the codebook's
        let module = match kernel {
            PromptKernel::Mma { .. } | PromptKernel::Rows { .. } => &k.cb,
            _ => &k.base,
        };
        let f = module.function(name)?;
        f.launch(cfg, stream, &mut args)?;
    }
    Ok(())
}

/// exl3x_combine_cuda: out [rows, D] fp32 = each row's slots' y [rows * slots, D] weighted by wts, summed in slot
/// order (fmaf chain from 0). The x3gm path's routed down output is already epilogued, so this is the combine alone.
pub fn combine(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    y: u64,
    wts: u64,
    out: u64,
    rows: usize,
    d: usize,
    slots: usize,
) -> Result<(), ExpertsError> {
    let mut a = Args::new();
    for v in [y, wts, out] {
        a.add(v);
    }
    for v in [d, slots] {
        a.add(v as c_int);
    }
    let cfg = grid_cfg([rows, (d + 255) / 256, 1], 256, 0, false);
    k.base.function(&k.combine)?.launch(cfg, stream, &mut a)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ex_tp2() -> Experts {
        Experts {
            trellis: 0x10,
            gate_ptr: 0x11,
            up_ptr: 0x12,
            down_ptr: 0x13,
            gate_k2: 0x14,
            up_k2: 0x15,
            down_k2: 0x16,
            suh_g: 0x17,
            suh_u: 0x18,
            svh_g: 0x19,
            svh_u: 0x1a,
            suh_d: 0x1b,
            svh_d: 0x1c,
            count: 385,
            dims: 5120,
            width: 1152,
            k2_gu: [6, 10],
            k2_d: [6, 10],
            gm_widths: [(1 << 6) | (1 << 8) | (1 << 10), (1 << 6) | (1 << 8) | (1 << 10)],
            gm_gu_same: true,
            down_k: 1152,
            down_n: 5120,
            shared_gate: [0; 2],
            shared_up: [0; 2],
            shared_down: [0; 2],
            rest: None,
        }
    }

    fn arg_value<T: Copy>(a: &mut Args, i: usize) -> T {
        let ptrs = a.pointers().unwrap();
        let arr = unsafe { std::slice::from_raw_parts(ptrs, a.len()) };
        unsafe { *(arr[i] as *const T) }
    }

    #[test]
    fn template_arguments_of_the_served_experts_kernels() {
        let mut t5 = [0i64; 5];
        assert!(template_args(
            b"ILi2ELi2ELi10ELb1ELi4EEEvPK6__half",
            &mut t5
        ));
        assert_eq!(t5, [2, 2, 10, 1, 4]);
        let mut t8 = [0i64; 8];
        assert!(template_args(
            b"ILi2ELi8ELi4ELi1ELi8ELi8ELi2ELb0EEEvPK6__half",
            &mut t8
        ));
        assert_eq!(t8, [2, 8, 4, 1, 8, 8, 2, 0]);
        assert!(!template_args(b"ILi2ELi8EEEv", &mut t5));
        assert!(!template_args(b"v", &mut t5));
        assert!(!template_args(b"ILi2ELi8ELi4ELi1ELi8ELi8ELi2ELb0EEEv", &mut t5));
    }

    #[test]
    fn a_tp2_deepseek_v4_1_rank_s_prompt_experts_settings_lists_and_ranges() {
        // D 5120, I 1152, 385 experts (the shared one last), 7 slots
        assert_eq!(config(5120, 1152, true), Ok([8, 4, 4, 1]));
        assert_eq!(config(1152, 5120, false), Ok([8, 4, 1, 1]));
        assert_eq!(config(100, 128, true), Err(ExpertsError::NoTileSetting));
        assert_eq!(member_stride(2048), 2048);
        assert_eq!(member_stride(181), 192);
        assert_eq!(member_stride(64), 64);
        assert_eq!(member_stride(20), 32);
        assert_eq!(list_len(2048 * 7, 385, 64), (14336 + 385 * 63) / 64);
        assert_eq!(range(8, 8), 0);
        assert_eq!(range(3, 10), 1);
        assert_eq!(range(4, 12), 2);
        assert_eq!(Scratch::prompt_z(5120, 1152), 5120);
        assert_eq!(
            Scratch::sizes(64, 7, 5120, 1152, 385),
            [
                4587520, 4587520, 1032192, 9175040, 4, 1540, 4, 1540, 197120, 3080, 3088
            ]
        );
    }

    #[test]
    fn a_tp2_deepseek_v4_1_rank_s_decode_scratch_and_windows() {
        // a decoder layer (D 5120, I 1152, 385 experts, 7 slots) and an MTP layer (129 experts, 4 slots), 64 rows
        // the last buffer is the x3ld_epi ticket: max(385 * 4 * 9, 64 * 40) and max(129 * 4 * 9, 64 * 40) words
        assert_eq!(
            DecodeScratch::sizes(64, 7, 5120, 1152, 385),
            Ok([
                4587520, 4587520, 1032192, 16515072, 9175040, 13860, 10240, 4, 1540, 1540, 1540, 4, 197120,
                55440
            ])
        );
        assert_eq!(
            DecodeScratch::sizes(64, 4, 5120, 1152, 129),
            Ok([
                2621440, 2621440, 589824, 9437184, 5242880, 4644, 10240, 4, 516, 516, 516, 4, 66048,
                18576
            ])
        );
        // 1 to 64 rows (no more than the scratch holds; 64: a round of round.max_rows); chunks of 64 and more take
        // the prompt path
        let ex = ex_tp2();
        let sc = DecodeScratch {
            rows: 64,
            slots: 7,
            xg: 0,
            xu: 0,
            xd: 0,
            z: 0,
            y: 0,
            cnt_gu: 0,
            cnt_d: 0,
            epoch: 0,
            ready: 0,
            ready_cnt: 0,
            ids: 0,
            count: 0,
            members: 0,
            epi_ticket: 0,
        };
        for r in [0usize, 65] {
            assert_eq!(
                decode_launches(&ex, &sc, 0, 5120, 0, 0, 0, r, 10.0).err(),
                Some(ExpertsError::NotADecodeWindow)
            );
        }
        assert!(decode_launches(&ex, &sc, 0, 5120, 0, 0, 0, 64, 10.0).is_ok()); // a 64-row round
        let mut small = sc;
        small.rows = 8;
        assert_eq!(
            decode_launches(&ex, &small, 0, 5120, 0, 0, 0, 9, 10.0).err(),
            Some(ExpertsError::NotADecodeWindow)
        );
        assert!(decode_launches(&ex, &small, 0, 5120, 0, 0, 0, 8, 10.0).is_ok());
        let mut wide = sc;
        wide.slots = 33;
        assert_eq!(
            decode_launches(&ex, &wide, 0, 5120, 0, 0, 0, 64, 10.0).err(),
            Some(ExpertsError::UnsupportedShape)
        );
    }

    #[test]
    fn decode_launches_grids_blocks_shared_and_key_arguments() {
        let ex = ex_tp2();
        let sc = DecodeScratch {
            rows: 64,
            slots: 7,
            xg: 0x20,
            xu: 0x21,
            xd: 0x22,
            z: 0x23,
            y: 0x24,
            cnt_gu: 0x25,
            cnt_d: 0x26,
            epoch: 0x27,
            ready: 0x28,
            ready_cnt: 0x29,
            ids: 0x2a,
            count: 0x2b,
            members: 0x2c,
            epi_ticket: 0x2d,
        };
        let mut ls = decode_launches(&ex, &sc, 0x30, 5120, 0x31, 0x32, 0x33, 64, 10.0).unwrap();

        // decode_prep
        assert_eq!(ls[0].kernel, DecodeKernel::Prep);
        assert_eq!(ls[0].range, 0);
        assert_eq!(ls[0].cfg.grid, Dim3 { x: 4481, y: 1, z: 1 });
        assert_eq!(ls[0].cfg.block, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(ls[0].cfg.shared, 2 * 448 * 4);
        assert!(!ls[0].cfg.pdl);
        assert_eq!(ls[0].args.len(), 22);
        let prep_expected: [u64; 22] = [
            0x30, 5120, 0x31, 0x17, 0x18, 0x20, 0x21, 5120, 7, 385, 64, 0x2a, 0x2b, 0x2c, 64, 0x32, 0x24, 0, 0x33,
            5120, 1, 0x27,
        ];
        for (i, want) in prep_expected.iter().enumerate() {
            assert_eq!(ls[0].args.integer(i), Some(*want), "prep arg {i}");
        }

        // gate / up: grouped_cp_kernel with the gate / up epilogue at range 1
        assert_eq!(ls[1].kernel, DecodeKernel::GateUp);
        assert_eq!(ls[1].range, 1);
        assert_eq!(ls[1].cfg.grid, Dim3 { x: 385, y: 9, z: 32 });
        assert_eq!(ls[1].cfg.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(ls[1].cfg.shared, 0);
        assert!(ls[1].cfg.pdl);
        assert_eq!(ls[1].args.len(), 17);
        let gu_expected: [u64; 16] = [
            0x20, 0x21, 0x11, 0x12, 0x14, 0x15, 0x2a, 0x2b, 0x2c, 0x23, 5120, 1152, 448, 4, 64, 7,
        ];
        for (i, want) in gu_expected.iter().enumerate() {
            assert_eq!(ls[1].args.integer(i), Some(*want), "gu arg {i}");
        }
        let epi: DecodeEpi = arg_value(&mut ls[1].args, 16);
        assert_eq!(
            epi,
            DecodeEpi {
                pick: 0x31,
                e: 385,
                svh_g: 0x19,
                svh_u: 0x1a,
                suh_d: 0x1b,
                xd: 0x22,
                limit: 10.0,
                act_mode: 1,
                cnt: 0x25,
                ready: 0x28,
                ready_cnt: 0x29,
                epoch: 0x27,
                discard: 1,
                ..DecodeEpi::default()
            }
        );

        // down: grouped_cp_kernel with the down epilogue at range 1
        assert_eq!(ls[2].kernel, DecodeKernel::Down);
        assert_eq!(ls[2].range, 1);
        assert_eq!(ls[2].cfg.grid, Dim3 { x: 385, y: 40, z: 4 });
        assert_eq!(ls[2].cfg.block, Dim3 { x: 128, y: 1, z: 1 });
        assert!(ls[2].cfg.pdl);
        assert_eq!(ls[2].args.len(), 17);
        let dn_expected: [u64; 16] = [
            0x22, 0x22, 0x13, 0x13, 0x16, 0x16, 0x2a, 0x2b, 0x2c, 0x23, 1152, 5120, 448, 1, 64, 7,
        ];
        for (i, want) in dn_expected.iter().enumerate() {
            assert_eq!(ls[2].args.integer(i), Some(*want), "dn arg {i}");
        }
        let epi: DecodeEpi = arg_value(&mut ls[2].args, 16);
        assert_eq!(
            epi,
            DecodeEpi {
                pick: 0x31,
                e: 385,
                svh_d: 0x1c,
                y: 0x24,
                wts: 0x32,
                out: 0x33,
                cnt: 0x26,
                ready: 0x28,
                ready_cnt: 0x29,
                epoch: 0x27,
                discard: 1,
                ..DecodeEpi::default()
            }
        );

        // an 8-row window: one member tile, smaller grids and prep grid
        let mut small = sc;
        small.rows = 8;
        let ls = decode_launches(&ex, &small, 0x30, 5120, 0x31, 0x32, 0x33, 8, 10.0).unwrap();
        assert_eq!(ls[0].cfg.grid, Dim3 { x: 561, y: 1, z: 1 });
        assert_eq!(ls[1].cfg.grid, Dim3 { x: 56, y: 9, z: 8 });
        assert_eq!(ls[2].cfg.grid, Dim3 { x: 56, y: 40, z: 1 });
    }

    #[test]
    fn prompt_launches_grids_blocks_and_key_arguments() {
        let ex = ex_tp2();
        let sc = Scratch {
            rows: 64,
            slots: 7,
            xg: 0x40,
            xu: 0x41,
            xd: 0x42,
            z: 0x43,
            no_y: 0x44,
            ids: 0x45,
            count: 0x46,
            counts: 0x47,
            members: 0x48,
            work_gu: 0x49,
            work_d: 0x4a,
        };
        let ls = prompt_launches(&ex, &sc, 0x50, 5120, 0x51, 0x52, 0x53, 64, 10.0).unwrap();
        let kernels: Vec<PromptKernel> = ls.iter().map(|(k, _, _)| *k).collect();
        assert_eq!(
            kernels,
            vec![
                PromptKernel::GroupCount,
                PromptKernel::GroupPlace,
                PromptKernel::WorkList,
                PromptKernel::RotIn,
                PromptKernel::Mma { range: 1 },
                PromptKernel::GateUpEpilogue,
                PromptKernel::Rows { range: 1 },
                PromptKernel::DownCombine,
            ]
        );

        // group_count
        assert_eq!(ls[0].1.grid, Dim3 { x: 385, y: 1, z: 1 });
        assert_eq!(ls[0].1.block, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(ls[0].2.len(), 3);
        assert_eq!(ls[0].2.integer(0), Some(0x51));
        assert_eq!(ls[0].2.integer(1), Some(0x47));
        assert_eq!(ls[0].2.integer(2), Some(448));

        // group_place
        assert_eq!(ls[1].1.grid, Dim3 { x: 385, y: 1, z: 1 });
        assert_eq!(ls[1].1.block, Dim3 { x: 256, y: 1, z: 1 });
        let place_expected: [u64; 9] = [0x51, 0x47, 0x45, 0x46, 0x48, 448, 7, 385, 64];
        for (i, want) in place_expected.iter().enumerate() {
            assert_eq!(ls[1].2.integer(i), Some(*want), "place arg {i}");
        }

        // work_list
        assert_eq!(ls[2].1.grid, Dim3 { x: 1, y: 1, z: 1 });
        assert_eq!(ls[2].1.block, Dim3 { x: 1024, y: 1, z: 1 });
        let work_expected: [u64; 11] = [
            0x47,
            0x45,
            0x46,
            385,
            0x49,
            64,
            385,
            0x4a,
            32,
            386,
            (-1i32) as u32 as u64,
        ];
        for (i, want) in work_expected.iter().enumerate() {
            assert_eq!(ls[2].2.integer(i), Some(*want), "work arg {i}");
        }

        // rot_in
        assert_eq!(ls[3].1.grid, Dim3 { x: 448, y: 40, z: 2 });
        assert_eq!(ls[3].1.block, Dim3 { x: 32, y: 1, z: 1 });
        let rot_expected: [u64; 10] = [
            0x50, 5120, 0x51, 0x17, 0x18, 0x40, 0x41, 5120, 7, 385,
        ];
        for (i, want) in rot_expected.iter().enumerate() {
            assert_eq!(ls[3].2.integer(i), Some(*want), "rot arg {i}");
        }

        // grouped_mma
        assert_eq!(ls[4].1.grid, Dim3 { x: 1, y: 18, z: 770 });
        assert_eq!(ls[4].1.block, Dim3 { x: 256, y: 1, z: 1 });
        let mma_expected: [u64; 19] = [
            0x40, 0x41, 0x11, 0x12, 0x14, 0x15, 0x45, 0x46, 0x48, 0x43, 5120, 1152, 448, 4, 4, 64, 7, 385, 0x49,
        ];
        for (i, want) in mma_expected.iter().enumerate() {
            assert_eq!(ls[4].2.integer(i), Some(*want), "mma arg {i}");
        }

        // gateup_epilogue
        assert_eq!(ls[5].1.grid, Dim3 { x: 448, y: 9, z: 1 });
        assert_eq!(ls[5].1.block, Dim3 { x: 32, y: 1, z: 1 });
        let epi_expected: [u64; 10] = [0x43, 0x51, 0x19, 0x1a, 0x1b, 0x42, 448, 1152, 1, 385];
        for (i, want) in epi_expected.iter().enumerate() {
            assert_eq!(ls[5].2.integer(i), Some(*want), "epi arg {i}");
        }
        assert_eq!(ls[5].2.integer(10), Some(10.0f32.to_bits() as u64));
        assert_eq!(ls[5].2.integer(11), Some(ACT_F32 as u32 as u64));

        // grouped_rows (down)
        assert_eq!(ls[6].1.grid, Dim3 { x: 1, y: 40, z: 386 });
        assert_eq!(ls[6].1.block, Dim3 { x: 128, y: 1, z: 1 });
        let rows_expected: [u64; 18] = [
            0x42, 0x42, 0x13, 0x13, 0x16, 0x16, 0x45, 0x46, 0x48, 0x43, 1152, 5120, 448, 1, 64, 7, 386, 0x4a,
        ];
        for (i, want) in rows_expected.iter().enumerate() {
            assert_eq!(ls[6].2.integer(i), Some(*want), "rows arg {i}");
        }

        // down_combine
        assert_eq!(ls[7].1.grid, Dim3 { x: 64, y: 40, z: 1 });
        assert_eq!(ls[7].1.block, Dim3 { x: 224, y: 1, z: 1 });
        let combine_expected: [u64; 13] = [
            0x43, 0x51, 0x1c, 0x44, 0x52, 0, 0x53, 448, 5120, 1, 385, 7, 0,
        ];
        for (i, want) in combine_expected.iter().enumerate() {
            assert_eq!(ls[7].2.integer(i), Some(*want), "combine arg {i}");
        }

        // shape gates
        assert_eq!(
            prompt_launches(&ex, &sc, 0, 5120, 0, 0, 0, 63, 10.0).err(),
            Some(ExpertsError::NotAPromptChunk)
        );
        let mut narrow = sc;
        narrow.rows = 32;
        assert_eq!(
            prompt_launches(&ex, &narrow, 0, 5120, 0, 0, 0, 64, 10.0).err(),
            Some(ExpertsError::NotAPromptChunk)
        );
        let mut wide = sc;
        wide.slots = 33;
        assert_eq!(
            prompt_launches(&ex, &wide, 0, 5120, 0, 0, 0, 64, 10.0).err(),
            Some(ExpertsError::UnsupportedShape)
        );
        // chain_gu not a multiple of MMA_KB: D 256, I 128 -> chain_gu 1
        let mut thin = ex;
        thin.dims = 256;
        thin.width = 128;
        assert_eq!(
            prompt_launches(&thin, &sc, 0, 5120, 0, 0, 0, 64, 10.0).err(),
            Some(ExpertsError::UnsupportedShape)
        );
        // down would take mma: I 1024 -> chain_d 16, a multiple of 4
        let mut tall = ex;
        tall.width = 1024;
        assert_eq!(
            prompt_launches(&tall, &sc, 0, 5120, 0, 0, 0, 64, 10.0).err(),
            Some(ExpertsError::UnsupportedShape)
        );
    }

    #[test]
    fn decode_old_launches_grids_blocks_shared_and_key_arguments() {
        let ex = ex_tp2();
        let sc = DecodeScratch {
            rows: 64,
            slots: 7,
            xg: 0x20,
            xu: 0x21,
            xd: 0x22,
            z: 0x23,
            y: 0x24,
            cnt_gu: 0x25,
            cnt_d: 0x26,
            epoch: 0x27,
            ready: 0x28,
            ready_cnt: 0x29,
            ids: 0x2a,
            count: 0x2b,
            members: 0x2c,
            epi_ticket: 0x2d,
        };
        let ls = decode_old_launches(&ex, &sc, 0x30, 5120, 0x31, 0x32, 0x33, 64, 10.0).unwrap();
        assert_eq!(ls.len(), 6);

        // group: one block, picks staged in dynamic shared memory (64 * 7 * 4)
        assert_eq!(ls[0].0, OldKernel::Group);
        assert_eq!(ls[0].1.grid, Dim3 { x: 1, y: 1, z: 1 });
        assert_eq!(ls[0].1.block, Dim3 { x: 1024, y: 1, z: 1 });
        assert_eq!(ls[0].1.shared, 64 * 7 * 4);
        assert_eq!(ls[0].2.len(), 8);
        let group_expected: [u64; 8] = [0x31, 0x2a, 0x2b, 0x2c, 64, 7, 385, 64];
        for (i, want) in group_expected.iter().enumerate() {
            assert_eq!(ls[0].2.integer(i), Some(*want), "group arg {i}");
        }

        // rot_in: P rows x D/128 x 2 matrices
        assert_eq!(ls[1].0, OldKernel::RotIn);
        assert_eq!(ls[1].1.grid, Dim3 { x: 448, y: 40, z: 2 });
        assert_eq!(ls[1].1.block, Dim3 { x: 32, y: 1, z: 1 });
        assert_eq!(ls[1].2.len(), 10);
        let rot_expected: [u64; 10] = [0x30, 5120, 0x31, 0x17, 0x18, 0x20, 0x21, 5120, 7, 385];
        for (i, want) in rot_expected.iter().enumerate() {
            assert_eq!(ls[1].2.integer(i), Some(*want), "rot arg {i}");
        }

        // gate / up: grouped_kernel<2, 8, 4, 1, 2, 10> (setting 0, range 1), 2 matrices x 4 splits x 4 member tiles
        assert_eq!(
            ls[2].0,
            OldKernel::GateUp { setting: 0, range: 1 }
        );
        assert_eq!(ls[2].1.grid, Dim3 { x: 385, y: 9, z: 32 });
        assert_eq!(ls[2].1.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(ls[2].1.shared, 0);
        assert_eq!(ls[2].2.len(), 16);
        let gu_expected: [u64; 16] = [
            0x20, 0x21, 0x11, 0x12, 0x14, 0x15, 0x2a, 0x2b, 0x2c, 0x23, 5120, 1152, 448, 4, 64, 7,
        ];
        for (i, want) in gu_expected.iter().enumerate() {
            assert_eq!(ls[2].2.integer(i), Some(*want), "gu arg {i}");
        }

        // gateup_epilogue: SK = the gate / up splits (4), unfolded
        assert_eq!(ls[3].0, OldKernel::GateUpEpilogue);
        assert_eq!(ls[3].1.grid, Dim3 { x: 448, y: 9, z: 1 });
        assert_eq!(ls[3].1.block, Dim3 { x: 32, y: 1, z: 1 });
        assert_eq!(ls[3].2.len(), 12);
        let epi_expected: [u64; 10] = [0x23, 0x31, 0x19, 0x1a, 0x1b, 0x22, 448, 1152, 4, 385];
        for (i, want) in epi_expected.iter().enumerate() {
            assert_eq!(ls[3].2.integer(i), Some(*want), "epi arg {i}");
        }
        assert_eq!(arg_value::<f32>(&mut ls[3].2.clone(), 10), 10.0);
        assert_eq!(ls[3].2.integer(11), Some(ACT_F32 as u64));

        // down: grouped_kernel<2, 8, 4, 1, 2, 10> (setting 0, range 1), 1 matrix x 1 split x 4 member tiles
        assert_eq!(ls[4].0, OldKernel::Down { setting: 0, range: 1 });
        assert_eq!(ls[4].1.grid, Dim3 { x: 385, y: 40, z: 4 });
        assert_eq!(ls[4].1.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(ls[4].2.len(), 16);
        let dn_expected: [u64; 16] = [
            0x22, 0x22, 0x13, 0x13, 0x16, 0x16, 0x2a, 0x2b, 0x2c, 0x23, 1152, 5120, 448, 1, 64, 7,
        ];
        for (i, want) in dn_expected.iter().enumerate() {
            assert_eq!(ls[4].2.integer(i), Some(*want), "down arg {i}");
        }

        // down_combine: store_y = 1 (the old path keeps the per-slot y), block 32 * slots
        assert_eq!(ls[5].0, OldKernel::DownCombine);
        assert_eq!(ls[5].1.grid, Dim3 { x: 64, y: 40, z: 1 });
        assert_eq!(ls[5].1.block, Dim3 { x: 224, y: 1, z: 1 });
        assert_eq!(ls[5].2.len(), 13);
        let dc_expected: [u64; 13] = [
            0x23, 0x31, 0x1c, 0x24, 0x32, 0, 0x33, 448, 5120, 1, 385, 7, 1,
        ];
        for (i, want) in dc_expected.iter().enumerate() {
            assert_eq!(ls[5].2.integer(i), Some(*want), "combine arg {i}");
        }

        // a window of 16 rows: one member tile, maxm 16
        let ls16 = decode_old_launches(&ex, &sc, 0x30, 5120, 0x31, 0x32, 0x33, 16, 10.0).unwrap();
        assert_eq!(ls16[0].2.integer(4), Some(16));
        assert_eq!(ls16[2].1.grid, Dim3 { x: 112, y: 9, z: 8 });
        assert_eq!(ls16[2].2.integer(14), Some(16));
        assert_eq!(ls16[4].1.grid, Dim3 { x: 112, y: 40, z: 1 });
        assert_eq!(ls16[5].1.grid, Dim3 { x: 16, y: 40, z: 1 });
    }

    #[test]
    fn decode_x3ld_plan_selects_the_fused_epilogues_plain_x3ld_or_the_fallback() {
        let ex = ex_tp2();
        let sc = DecodeScratch {
            rows: 64,
            slots: 7,
            xg: 0x20,
            xu: 0x21,
            xd: 0x22,
            z: 0x23,
            y: 0x24,
            cnt_gu: 0x25,
            cnt_d: 0x26,
            epoch: 0x27,
            ready: 0x28,
            ready_cnt: 0x29,
            ids: 0x2a,
            count: 0x2b,
            members: 0x2c,
            epi_ticket: 0x2d,
        };
        // TF_DSV41_X3LD_EPI on at pd 2: decode_prep + the two fused launches
        let plan = decode_x3ld_launches(&ex, &sc, 0x30, 5120, 0x31, 0x32, 0x33, 64, 10.0, true, 2)
            .unwrap()
            .unwrap();
        assert_eq!(plan.prep.kernel, DecodeKernel::Prep);
        assert_eq!(plan.prep.cfg.grid, Dim3 { x: 4481, y: 1, z: 1 });
        assert_eq!(plan.prep.cfg.block, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(plan.prep.cfg.shared, 2 * 448 * 4);
        let prep_expected: [u64; 22] = [
            0x30, 5120, 0x31, 0x17, 0x18, 0x20, 0x21, 5120, 7, 385, 64, 0x2a, 0x2b, 0x2c, 64, 0x32, 0x24, 0, 0x33,
            5120, 1, 0x27,
        ];
        let prep = plan.prep.args.clone();
        for (i, want) in prep_expected.iter().enumerate() {
            assert_eq!(prep.integer(i), Some(*want), "prep arg {i}");
        }
        assert_eq!(
            plan.gu,
            x3ld::Grouped {
                x0: 0x20,
                x1: 0x21,
                tp0: 0x11,
                tp1: 0x12,
                k2_0: 0x14,
                k2_1: 0x15,
                uids: 0x2a,
                ucount: 0x2b,
                members: 0x2c,
                z: 0x23,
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
        );
        assert_eq!(
            plan.dn,
            x3ld::Grouped {
                x0: 0x22,
                x1: 0x22,
                tp0: 0x13,
                tp1: 0x13,
                k2_0: 0x16,
                k2_1: 0x16,
                uids: 0x2a,
                ucount: 0x2b,
                members: 0x2c,
                z: 0x23,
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
        );
        let ep = plan.epi.unwrap();
        assert_eq!(ep.kind, x3ld::EpiKind::Dn);
        assert_eq!(ep.gu_pd, 1); // the served gate / up launch is pd 1
        assert_eq!(ep.dn_pd, 2); // TF_DSV41_X3LD_EPI_PD default
        assert_eq!(
            ep.gu,
            x3ld::Epi {
                pick: 0x31,
                sv0: 0x19,
                sv1: 0x1a,
                sd: 0x1b,
                xd: 0x22,
                e: 385,
                limit: 10.0,
                act_mode: ACT_F32,
                ticket: 0x2d,
                ..x3ld::Epi::default()
            }
        );
        assert_eq!(
            ep.dn,
            x3ld::Epi {
                pick: 0x31,
                sv0: 0x1c,
                y: 0x24,
                wts: 0x32,
                out: 0x33,
                e: 385,
                ticket: 0x2d,
                ..x3ld::Epi::default()
            }
        );
        // the ticket fits the scratch: max(385 * 4 * 9, 64 * 40) words
        assert_eq!(
            x3ld::epi_ticket_words(&plan.gu, x3ld::EpiKind::Gu),
            385 * 4 * 9
        );
        assert_eq!(
            x3ld::epi_ticket_words(&plan.dn, x3ld::EpiKind::Dn),
            64 * 40
        );
        assert!(x3ld::epi_ticket_words(&plan.gu, x3ld::EpiKind::Gu)
            <= DecodeScratch::epi_ticket_capacity(64, 7, 5120, 1152, 385));

        // X3LD_EPI off: the same plan without the epilogue operands (plain x3ld + the two epilogue kernels)
        let plan = decode_x3ld_launches(&ex, &sc, 0x30, 5120, 0x31, 0x32, 0x33, 64, 10.0, false, 2)
            .unwrap()
            .unwrap();
        assert!(plan.epi.is_none());
        assert_eq!(plan.gu.k, 5120);

        // a shape with an odd per-warp K chain still serves the fused path: gate / up is pd 1, down's K chain (I/64)
        // is even whenever I is a multiple of 128
        let mut odd = ex;
        odd.dims = 768;
        odd.width = 128;
        let plan = decode_x3ld_launches(&odd, &sc, 0x30, 768, 0x31, 0x32, 0x33, 64, 10.0, true, 2)
            .unwrap()
            .unwrap();
        let ep = plan.epi.unwrap();
        assert_eq!((ep.gu_pd, ep.dn_pd), (1, 2));
        // TF_DSV41_X3LD_EPI_PD=1: down takes the pd 1 instance
        let plan = decode_x3ld_launches(&odd, &sc, 0x30, 768, 0x31, 0x32, 0x33, 64, 10.0, true, 1)
            .unwrap()
            .unwrap();
        assert_eq!(plan.epi.unwrap().dn_pd, 1);
        // a missing ticket pointer: the fused path refuses, plain x3ld serves the shape
        let mut no_ticket = sc;
        no_ticket.epi_ticket = 0;
        let plan = decode_x3ld_launches(&ex, &no_ticket, 0x30, 5120, 0x31, 0x32, 0x33, 64, 10.0, true, 2)
            .unwrap()
            .unwrap();
        assert!(plan.epi.is_none());

        // an unsupported K2 range (4..16) or width: fall back to grouped_cp_kernel
        let mut wide = ex;
        wide.k2_gu = [4, 16];
        assert!(decode_x3ld_launches(&wide, &sc, 0x30, 5120, 0x31, 0x32, 0x33, 64, 10.0, true, 2)
            .unwrap()
            .is_none());
        let mut thin = ex;
        thin.width = 192; // not a multiple of 128
        assert!(decode_x3ld_launches(&thin, &sc, 0x30, 5120, 0x31, 0x32, 0x33, 64, 10.0, true, 2)
            .unwrap()
            .is_none());
        // more than 32 slots: the member codes cannot pack it
        let mut many = sc;
        many.slots = 33;
        assert!(decode_x3ld_launches(&ex, &many, 0x30, 5120, 0x31, 0x32, 0x33, 64, 10.0, true, 2)
            .unwrap()
            .is_none());

        // a window of 8 rows: 1 member tile, maxm 8, P 56, nexp 56
        let plan = decode_x3ld_launches(&ex, &sc, 0x30, 5120, 0x31, 0x32, 0x33, 8, 10.0, true, 2)
            .unwrap()
            .unwrap();
        assert_eq!(plan.gu.p, 56);
        assert_eq!(plan.gu.maxm, 8);
        assert_eq!(plan.gu.nexp, 56);
        assert_eq!(plan.prep.cfg.grid, Dim3 { x: 561, y: 1, z: 1 });

        // rows outside the decode window
        for r in [0usize, 65] {
            assert_eq!(
                decode_x3ld_launches(&ex, &sc, 0x30, 5120, 0x31, 0x32, 0x33, r, 10.0, true, 2).err(),
                Some(ExpertsError::NotADecodeWindow)
            );
        }
    }

    #[test]
    fn decode_x3ld_plan_takes_x3ld_epi_for_the_served_checkpoint_shape() {
        // the served DeepSeek-V4.1-Flash-1214 checkpoint on a TP2 rank: D 5120, expert width 2304/2 = 1152 (2304
        // moe_intermediate_size, 128-column blocks split over two ranks), E 385 (384 routed + shared), slots 7
        // (topk 6 + shared), K2 5 / 6 / 8 (trellis w16 / 8) in every projection -> k2 ranges [5, 8] -> the (2, 10)
        // instances; x3ld_epi gate/up pd 1, down pd 2
        let mut ex = ex_tp2();
        ex.k2_gu = [5, 8];
        ex.k2_d = [5, 8];
        let sc = DecodeScratch {
            rows: 64,
            slots: 7,
            xg: 0x20,
            xu: 0x21,
            xd: 0x22,
            z: 0x23,
            y: 0x24,
            cnt_gu: 0x25,
            cnt_d: 0x26,
            epoch: 0x27,
            ready: 0x28,
            ready_cnt: 0x29,
            ids: 0x2a,
            count: 0x2b,
            members: 0x2c,
            epi_ticket: 0x2d,
        };
        assert_eq!(x3ld::range_index(5, 8), Some(1));
        // C=4: r 4 rows, P 28, one member tile, nexp 28
        let plan = decode_x3ld_launches(&ex, &sc, 0x30, 5120, 0x31, 0x32, 0x33, 4, 10.0, true, 2)
            .unwrap()
            .unwrap();
        let ep = plan.epi.expect("x3ld_epi must serve the served checkpoint shape");
        assert_eq!((ep.gu_pd, ep.dn_pd), (1, 2));
        assert_eq!((plan.gu.p, plan.gu.maxm, plan.gu.nexp), (28, 4, 28));
        assert_eq!((plan.gu.lo, plan.gu.hi), (5, 8));
        assert_eq!((plan.dn.lo, plan.dn.hi), (5, 8));
        // both projections pass x3ld_epi_check at the served settings
        assert!(x3ld::x3ld_epi_check(&plan.gu, x3ld::EpiKind::Gu, 1).is_ok());
        assert!(x3ld::x3ld_epi_check(&plan.dn, x3ld::EpiKind::Dn, 2).is_ok());
        assert_eq!(x3ld::epi_ticket_words(&plan.gu, x3ld::EpiKind::Gu), 28 * 1 * 9);
        assert_eq!(x3ld::epi_ticket_words(&plan.dn, x3ld::EpiKind::Dn), 4 * 40);
        assert!(x3ld::epi_ticket_words(&plan.gu, x3ld::EpiKind::Gu)
            <= DecodeScratch::epi_ticket_capacity(64, 7, 5120, 1152, 385));
        // C=1: r 1 row, P 7, nexp 7
        let plan = decode_x3ld_launches(&ex, &sc, 0x30, 5120, 0x31, 0x32, 0x33, 1, 10.0, true, 2)
            .unwrap()
            .unwrap();
        assert!(plan.epi.is_some());
        assert_eq!((plan.gu.p, plan.gu.maxm, plan.gu.nexp), (7, 1, 7));
        assert_eq!(x3ld::epi_ticket_words(&plan.gu, x3ld::EpiKind::Gu), 7 * 1 * 9);
        // r 64 (a round of round.max_rows): 4 member tiles, nexp capped at E 385
        let plan = decode_x3ld_launches(&ex, &sc, 0x30, 5120, 0x31, 0x32, 0x33, 64, 10.0, true, 2)
            .unwrap()
            .unwrap();
        assert!(plan.epi.is_some());
        assert_eq!((plan.gu.p, plan.gu.maxm, plan.gu.nexp), (448, 64, 385));
        assert_eq!(x3ld::epi_ticket_words(&plan.gu, x3ld::EpiKind::Gu), 385 * 4 * 9);
    }
}
