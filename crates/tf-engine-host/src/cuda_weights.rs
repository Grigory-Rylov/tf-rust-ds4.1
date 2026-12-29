//! CUDA weight admission: codebook and width support for the shared named checkpoint plan.
//! Mirrors the pure admission half of `cuda_weights.zig`.

use std::collections::{HashMap, HashSet};

use sha2::{Digest, Sha256};
use tf_config::Config;

use crate::environment::ProcessEnv;
use crate::ex_stacks::{self, ExStacksError};
use crate::exl3_layout::Codebook;
use crate::float_linear::checked_engram_fp8_bytes;
use crate::named::{Builder, Kind, Named};
use crate::pack::{Pack, PackError};
use crate::partition::{self, PartitionError};
use crate::plan::{ExpertsForm, Form, Plan};

/// The reference's `host_stage.upload_chunk`: 64 MiB upload staging chunks.
pub const UPLOAD_CHUNK: usize = 64 << 20;

/// The dense EXL3 widths the CUDA block kernels instantiate (`cuda/qlinear/exl3_block_dense.zig`).
pub const LINEAR_K2S: [u32; 11] = [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaWeightError {
    Config(tf_config::ConfigError),
    Pack(PackError),
    UnsupportedCudaCodebook,
    UnsupportedCudaWidth,
    UnsupportedCudaExpertWidth,
    UnclaimedTensor,
    InvalidExperts,
    ExStacks(ExStacksError),
    Partition(PartitionError),
    UploadPoisoned,
    WrongDriver,
    DuplicateWeight,
    Overflow,
    InvalidUploadChunk,
    Device(String),
}

impl From<ExStacksError> for CudaWeightError {
    fn from(e: ExStacksError) -> Self {
        CudaWeightError::ExStacks(e)
    }
}

impl From<PartitionError> for CudaWeightError {
    fn from(e: PartitionError) -> Self {
        CudaWeightError::Partition(e)
    }
}

impl From<PackError> for CudaWeightError {
    fn from(e: PackError) -> Self {
        CudaWeightError::Pack(e)
    }
}

impl From<tf_config::ConfigError> for CudaWeightError {
    fn from(e: tf_config::ConfigError) -> Self {
        CudaWeightError::Config(e)
    }
}

pub type Result<T> = std::result::Result<T, CudaWeightError>;

/// `cuda.exl3.variantIndex`: every instantiation of `exl3_linear.cu`, in the kernel table's order.
pub fn exl3_variant_index(halves: u32, codebook: Codebook, warps: u32) -> Option<usize> {
    let mut i = 0usize;
    for w in [4u32, 8, 2] {
        for cb in [Codebook::Mul1, Codebook::Mcg, Codebook::Inst3] {
            let mut h = 2u32;
            while h <= 16 {
                if h == halves && cb == codebook && w == warps {
                    return Some(i);
                }
                i += 1;
                h += 2;
            }
            if cb != Codebook::Mul1 {
                continue;
            }
            let mut h = 3u32;
            while h <= 13 {
                if h == halves && cb == codebook && w == warps {
                    return Some(i);
                }
                i += 1;
                h += 2;
            }
        }
    }
    None
}

/// `block.k2Range`: the instance covering a layer's half-bit widths [lo, hi].
pub fn k2_range(lo: u32, hi: u32) -> Option<[i64; 2]> {
    if lo < 2 || lo > hi {
        return None;
    }
    for r in [[8u32, 8], [2, 10], [2, 12]] {
        if r[0] <= lo && hi <= r[1] {
            return Some([r[0] as i64, r[1] as i64]);
        }
    }
    None
}

/// The device operations the weights uploader needs; a real CUDA adapter implements this over
/// `DeviceBuffer`/`copy_source::Stage`/`launch`, while tests use a recording fake.
pub trait Device: Clone {
    type Buffer;
    fn id(&self) -> u64;
    fn alloc(&self, bytes: usize) -> Result<Self::Buffer>;
    fn ptr(&self, buf: &Self::Buffer) -> u64;
    fn copy_to(
        &self,
        buf: &mut Self::Buffer,
        offset: usize,
        data: &[u8],
    ) -> Result<()>;
    fn synchronize(&self) -> Result<()>;
    fn free(&self, buf: Self::Buffer);
    fn quantize_engram_bf16(
        &self,
        src_bf16: &[u8],
        rows: usize,
        cols: usize,
        dst: &mut Self::Buffer,
        fp8_offset: usize,
        scale_offset: usize,
    ) -> Result<()>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub ptr: u64,
    pub len: usize,
    pub kind: Kind,
    pub sha256: [u8; 32],
    pub shape: [usize; 4],
    pub rank: u8,
}

impl Tensor {
    pub fn dims(&self) -> &[usize] {
        &self.shape[..self.rank as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlainSlice {
    byte_lo: usize,
    byte_len: usize,
    rows: usize,
}

pub struct Weights<D: Device> {
    pub bufs: Vec<D::Buffer>,
    pub map: HashMap<String, Tensor>,
    pub bytes: usize,
    pub digest: bool,
    pub pair_stacks: Option<bool>,
    pub driver: Option<D>,
    pub dirty: bool,
    pub poisoned: bool,
    pub engram_shard_rank: u32,
    pub engram_shard_world: u32,
    pub engram_wkv_fp8: bool,
    /// Equivalent to the reference's non-null `engram_quant_fn`.
    pub engram_quant_enabled: bool,
    pub upload_chunk: usize,
}

impl<D: Device> Default for Weights<D> {
    fn default() -> Self {
        Self {
            bufs: Vec::new(),
            map: HashMap::new(),
            bytes: 0,
            digest: true,
            pair_stacks: None,
            driver: None,
            dirty: false,
            poisoned: false,
            engram_shard_rank: 0,
            engram_shard_world: 1,
            engram_wkv_fp8: false,
            engram_quant_enabled: false,
            upload_chunk: UPLOAD_CHUNK,
        }
    }
}

fn is_plain_f32(n: &Named) -> bool {
    n.kind == Kind::F32
        && (n.name.ends_with(".plain") || n.name.ends_with(".ix_wp"))
        && (n.bytes.len() & 3) == 0
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().into()
}

impl<D: Device> Weights<D> {
    fn plain_slice(&self, n: &Named) -> Result<Option<PlainSlice>> {
        if self.engram_shard_world <= 1 {
            return Ok(None);
        }
        if !is_plain_f32(n) || n.rank != 2 {
            return Ok(None);
        }
        if !n.name.ends_with(".engram.wkv.plain") {
            return Ok(None);
        }
        let rows = u32::try_from(n.shape[0]).map_err(|_| CudaWeightError::Overflow)?;
        let part = partition::share(
            rows,
            self.engram_shard_rank as usize,
            self.engram_shard_world as usize,
        )?;
        let row_bytes = n.shape[1].checked_mul(4).ok_or(CudaWeightError::Overflow)?;
        if n.bytes.len() != n.shape[0].checked_mul(row_bytes).ok_or(CudaWeightError::Overflow)? {
            return Ok(None);
        }
        let byte_lo = (part.lo as usize)
            .checked_mul(row_bytes)
            .ok_or(CudaWeightError::Overflow)?;
        let byte_len = (part.len as usize)
            .checked_mul(row_bytes)
            .ok_or(CudaWeightError::Overflow)?;
        Ok(Some(PlainSlice {
            byte_lo,
            byte_len,
            rows: part.len as usize,
        }))
    }

    fn is_engram_wkv_fp8(&self, n: &Named) -> bool {
        if !self.engram_wkv_fp8 || !self.engram_quant_enabled {
            return false;
        }
        if !is_plain_f32(n) || n.rank != 2 {
            return false;
        }
        if !n.name.ends_with(".engram.wkv.plain") {
            return false;
        }
        if n.shape[0] == 0 || n.shape[1] == 0 || (n.shape[1] & 31) != 0 {
            return false;
        }
        n.shape[0]
            .checked_mul(n.shape[1])
            .and_then(|v| v.checked_mul(4))
            == Some(n.bytes.len())
    }

    fn dev_len(&self, n: &Named) -> Result<usize> {
        if self.is_engram_wkv_fp8(n) {
            let rows = match self.plain_slice(n)? {
                Some(sl) => sl.rows,
                None => n.shape[0],
            };
            return checked_engram_fp8_bytes(rows, n.shape[1])
                .ok_or(CudaWeightError::Overflow);
        }
        if let Some(sl) = self.plain_slice(n)? {
            return Ok(sl.byte_len / 2);
        }
        Ok(if is_plain_f32(n) {
            n.bytes.len() / 2
        } else {
            n.bytes.len()
        })
    }

    fn finish(&mut self) -> Result<()> {
        if self.dirty {
            let d = self
                .driver
                .as_ref()
                .ok_or_else(|| CudaWeightError::Device("no driver".into()))?;
            d.synchronize()?;
            self.dirty = false;
        }
        Ok(())
    }

    /// Failure leaves every owner intact. Retry close after recovery; a successful close clears the map.
    pub fn close(&mut self) -> Result<()> {
        self.finish()?;
        if let Some(d) = self.driver.clone() {
            for buf in self.bufs.drain(..) {
                d.free(buf);
            }
        } else {
            self.bufs.clear();
        }
        self.map.clear();
        self.bytes = 0;
        self.driver = None;
        self.poisoned = false;
        self.dirty = false;
        Ok(())
    }

    /// A failure closes admission. Host copy sources and device buffers remain owned until close.
    pub fn upload(&mut self, d: D, b: &Builder<'_>) -> Result<()> {
        if self.poisoned {
            return Err(CudaWeightError::UploadPoisoned);
        }
        if let Some(existing) = &self.driver {
            if existing.id() != d.id() {
                return Err(CudaWeightError::WrongDriver);
            }
        }
        self.driver = Some(d.clone());
        let result = self.upload_inner(&d, b);
        if result.is_err() {
            self.poisoned = true;
            let _ = self.finish();
        }
        result
    }

    fn upload_inner(&mut self, d: &D, b: &Builder<'_>) -> Result<()> {
        let mut paired: HashSet<usize> = HashSet::with_capacity(b.out.len());
        let pair_stacks = match self.pair_stacks {
            Some(v) => v,
            None => ex_stacks::enabled(&ProcessEnv)?,
        };
        if pair_stacks {
            let names: Vec<&str> = b.out.iter().map(|n| n.name.as_str()).collect();
            let lengths: Vec<usize> = b.out.iter().map(|n| n.bytes.len()).collect();
            for pair in ex_stacks::pairs(&names, &lengths)? {
                if paired.contains(&pair[0]) || paired.contains(&pair[1]) {
                    return Err(CudaWeightError::DuplicateWeight);
                }
                self.transfer(d, &[&b.out[pair[0]], &b.out[pair[1]]])?;
                paired.insert(pair[0]);
                paired.insert(pair[1]);
            }
        }
        for (i, n) in b.out.iter().enumerate() {
            if !paired.contains(&i) {
                self.transfer(d, &[n])?;
            }
        }
        self.finish()
    }

    fn transfer(&mut self, d: &D, items: &[&Named]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        if self.upload_chunk == 0 {
            return Err(CudaWeightError::InvalidUploadChunk);
        }
        let mut seen: HashSet<&str> = HashSet::with_capacity(items.len());
        let mut total = 0usize;
        for n in items {
            if self.map.contains_key(&n.name) || !seen.insert(n.name.as_str()) {
                return Err(CudaWeightError::DuplicateWeight);
            }
            total = total
                .checked_add(self.dev_len(n)?)
                .ok_or(CudaWeightError::Overflow)?;
        }
        let held = self
            .bytes
            .checked_add(total)
            .ok_or(CudaWeightError::Overflow)?;

        let mut metas = Vec::with_capacity(items.len());
        for n in items {
            let sl = self.plain_slice(n)?;
            let src = match &sl {
                Some(s) => &n.bytes[s.byte_lo..s.byte_lo + s.byte_len],
                None => &n.bytes,
            };
            let sha = if self.digest { sha256(src) } else { [0u8; 32] };
            let dlen = self.dev_len(n)?;
            let dkind = if self.is_engram_wkv_fp8(n) {
                Kind::U8
            } else if is_plain_f32(n) {
                Kind::Bf16
            } else {
                n.kind
            };
            let mut shape = n.shape;
            if let Some(s) = &sl {
                shape[0] = s.rows;
            }
            metas.push((
                n.name.clone(),
                Tensor {
                    ptr: 0,
                    len: dlen,
                    kind: dkind,
                    sha256: sha,
                    shape,
                    rank: n.rank,
                },
            ));
        }

        let buf = d.alloc(total)?;
        let base = d.ptr(&buf);
        let mut offset = 0usize;
        for (_, t) in metas.iter_mut() {
            t.ptr = base + offset as u64;
            offset += t.len;
        }
        let buf_index = self.bufs.len();
        self.bufs.push(buf);
        for (name, t) in metas {
            self.map.insert(name, t);
        }
        self.bytes = held;

        let mut offset = 0usize;
        for n in items {
            let sl = self.plain_slice(n)?;
            let src_lo = sl.as_ref().map_or(0, |s| s.byte_lo);
            let src_len = sl.as_ref().map_or(n.bytes.len(), |s| s.byte_len);
            if self.is_engram_wkv_fp8(n) {
                let rows = sl.as_ref().map_or(n.shape[0], |s| s.rows);
                let cols = n.shape[1];
                let row_src_bytes = cols.checked_mul(4).ok_or(CudaWeightError::Overflow)?;
                let row_bf16_bytes = cols.checked_mul(2).ok_or(CudaWeightError::Overflow)?;
                let max_chunk_rows = (self.upload_chunk / row_src_bytes).max(1);
                let codes = rows.checked_mul(cols).ok_or(CudaWeightError::Overflow)?;
                let aligned = codes.checked_add(255).ok_or(CudaWeightError::Overflow)? & !255;
                let fp8_base = offset;
                let scale_base = fp8_base.checked_add(aligned).ok_or(CudaWeightError::Overflow)?;
                let mut r0 = 0usize;
                self.dirty = true;
                while r0 < rows {
                    let nr = (rows - r0).min(max_chunk_rows);
                    let src_len_chunk = nr
                        .checked_mul(row_src_bytes)
                        .ok_or(CudaWeightError::Overflow)?;
                    let bf16_len = nr
                        .checked_mul(row_bf16_bytes)
                        .ok_or(CudaWeightError::Overflow)?;
                    let mut bf16 = vec![0u8; bf16_len];
                    let from = src_lo + r0 * row_src_bytes;
                    let mut j = 0usize;
                    while j < src_len_chunk {
                        bf16[j / 2] = n.bytes[from + j + 2];
                        bf16[j / 2 + 1] = n.bytes[from + j + 3];
                        j += 4;
                    }
                    d.quantize_engram_bf16(
                        &bf16,
                        nr,
                        cols,
                        &mut self.bufs[buf_index],
                        fp8_base + r0 * cols,
                        scale_base + r0 * 4,
                    )?;
                    r0 += nr;
                }
                d.synchronize()?;
                self.dirty = false;
                offset += self.dev_len(n)?;
            } else if is_plain_f32(n) {
                let chunk = self.upload_chunk & !3;
                if chunk == 0 {
                    return Err(CudaWeightError::InvalidUploadChunk);
                }
                let mut from = 0usize;
                self.dirty = true;
                while from < src_len {
                    let len = (src_len - from).min(chunk);
                    let half = len / 2;
                    let mut bf16 = vec![0u8; half];
                    let mut j = 0usize;
                    while j < len {
                        bf16[j / 2] = n.bytes[src_lo + from + j + 2];
                        bf16[j / 2 + 1] = n.bytes[src_lo + from + j + 3];
                        j += 4;
                    }
                    d.copy_to(&mut self.bufs[buf_index], offset + from / 2, &bf16)?;
                    from += len;
                }
                offset += src_len / 2;
            } else {
                if self.upload_chunk == 0 {
                    return Err(CudaWeightError::InvalidUploadChunk);
                }
                let mut from = 0usize;
                self.dirty = true;
                while from < src_len {
                    let len = (src_len - from).min(self.upload_chunk);
                    d.copy_to(
                        &mut self.bufs[buf_index],
                        offset + from,
                        &n.bytes[src_lo + from..src_lo + from + len],
                    )?;
                    from += len;
                }
                offset += src_len;
            }
        }
        debug_assert_eq!(offset, total);
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<Tensor> {
        if self.poisoned {
            None
        } else {
            self.map.get(name).cloned()
        }
    }
}

pub fn admit_width(book: Codebook, halves: u32) -> Result<()> {
    if book != Codebook::Mul1 {
        return Err(CudaWeightError::UnsupportedCudaCodebook);
    }
    if exl3_variant_index(halves, Codebook::Mul1, 4).is_none() {
        return Err(CudaWeightError::UnsupportedCudaWidth);
    }
    Ok(())
}

pub fn admit_expert_widths(lo: u32, hi: u32) -> Result<()> {
    if lo > hi {
        return Err(CudaWeightError::UnsupportedCudaExpertWidth);
    }
    admit_width(Codebook::Mul1, lo)
        .map_err(|_| CudaWeightError::UnsupportedCudaExpertWidth)?;
    admit_width(Codebook::Mul1, hi)
        .map_err(|_| CudaWeightError::UnsupportedCudaExpertWidth)?;
    k2_range(lo, hi).ok_or(CudaWeightError::UnsupportedCudaExpertWidth)?;
    Ok(())
}

pub fn admit_group(pack: &Pack, group: &crate::plan::GroupPlan) -> Result<()> {
    let Form::Exl3(f) = &group.form else {
        // release forms: dtypes, shapes and 32-blocks checked when planned (plan_release.zig)
        return Ok(());
    };
    let k2 = f.part.group.k2();
    admit_width(pack.codebook(&group.prefix)?, k2)?;
    if !LINEAR_K2S.contains(&k2) {
        return Err(CudaWeightError::UnsupportedCudaWidth);
    }
    Ok(())
}

pub fn admit_plan(cfg: &Config, pack: &Pack, plan: &Plan) -> Result<()> {
    cfg.validate_release()?;
    if !plan.leftovers.is_empty() || pack.missing != 0 {
        return Err(CudaWeightError::UnclaimedTensor);
    }
    for layer in &plan.layers {
        for group in &layer.groups {
            admit_group(pack, group)?;
        }
        for projection in &layer.experts {
            let ExpertsForm::Exl3(x) = &projection.form else {
                continue;
            };
            if x.prefixes.len() != x.parts.len() {
                return Err(CudaWeightError::InvalidExperts);
            }
            for (prefix, part) in x.prefixes.iter().zip(x.parts.iter()) {
                admit_width(pack.codebook(prefix)?, part.group.k2())?;
                admit_expert_widths(part.group.k2(), part.group.k2())?;
            }
        }
    }
    if let Some(group) = &plan.head {
        admit_group(pack, group)?;
    }
    if let Some(draft) = &plan.dspark {
        admit_group(pack, &draft.main_proj)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_table_matches_the_ninety_instantiations_in_kernel_order() {
        assert_eq!(exl3_variant_index(2, Codebook::Mul1, 4), Some(0));
        assert_eq!(exl3_variant_index(16, Codebook::Mul1, 4), Some(7));
        assert_eq!(exl3_variant_index(3, Codebook::Mul1, 4), Some(8));
        assert_eq!(exl3_variant_index(13, Codebook::Mul1, 4), Some(13));
        assert_eq!(exl3_variant_index(2, Codebook::Mcg, 4), Some(14));
        assert_eq!(exl3_variant_index(2, Codebook::Inst3, 4), Some(22));
        assert_eq!(exl3_variant_index(2, Codebook::Mul1, 8), Some(30));
        assert_eq!(exl3_variant_index(2, Codebook::Mul1, 2), Some(60));
        assert_eq!(exl3_variant_index(1, Codebook::Mul1, 4), None);
        assert_eq!(exl3_variant_index(2, Codebook::Mul1, 3), None);
    }

    #[test]
    fn width_and_expert_width_admission_follow_the_cuda_tables() {
        for halves in [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16] {
            admit_width(Codebook::Mul1, halves).unwrap();
        }
        for halves in [0, 1, 15, 17] {
            admit_width(Codebook::Mul1, halves).unwrap_err();
        }
        assert_eq!(
            admit_width(Codebook::Mcg, 4),
            Err(CudaWeightError::UnsupportedCudaCodebook)
        );
        assert_eq!(
            admit_width(Codebook::Inst3, 4),
            Err(CudaWeightError::UnsupportedCudaCodebook)
        );
        assert_eq!(k2_range(2, 10), Some([2, 10]));
        assert_eq!(k2_range(8, 8), Some([8, 8]));
        assert_eq!(k2_range(3, 3), Some([2, 10]));
        assert_eq!(k2_range(2, 16), None);
        assert_eq!(k2_range(1, 2), None);
        admit_expert_widths(2, 10).unwrap();
        assert_eq!(
            admit_expert_widths(2, 16),
            Err(CudaWeightError::UnsupportedCudaExpertWidth)
        );
        assert_eq!(
            admit_expert_widths(16, 16),
            Err(CudaWeightError::UnsupportedCudaExpertWidth)
        );
        assert_eq!(
            admit_expert_widths(16, 2),
            Err(CudaWeightError::UnsupportedCudaExpertWidth)
        );
    }

    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Default)]
    struct FakeState {
        next_id: usize,
        next_ptr: u64,
        allocs: Vec<usize>,
        frees: usize,
        syncs: usize,
        copies: Vec<(usize, usize, Vec<u8>)>,
        quant: Vec<(usize, usize, usize, usize, usize)>,
    }

    #[derive(Clone)]
    struct FakeDevice {
        id: u64,
        state: Rc<RefCell<FakeState>>,
    }

    impl FakeDevice {
        fn new(id: u64) -> Self {
            Self {
                id,
                state: Rc::new(RefCell::new(FakeState {
                    next_ptr: 0x1000_0000,
                    ..FakeState::default()
                })),
            }
        }
    }

    struct FakeBuffer {
        id: usize,
        ptr: u64,
        data: Vec<u8>,
    }

    impl Device for FakeDevice {
        type Buffer = FakeBuffer;

        fn id(&self) -> u64 {
            self.id
        }

        fn alloc(&self, bytes: usize) -> Result<Self::Buffer> {
            let mut st = self.state.borrow_mut();
            let id = st.next_id;
            st.next_id += 1;
            let ptr = st.next_ptr;
            st.next_ptr = st
                .next_ptr
                .checked_add((bytes as u64 + 4095) & !4095)
                .unwrap_or(u64::MAX);
            st.allocs.push(bytes);
            Ok(FakeBuffer {
                id,
                ptr,
                data: vec![0u8; bytes],
            })
        }

        fn ptr(&self, buf: &Self::Buffer) -> u64 {
            buf.ptr
        }

        fn copy_to(&self, buf: &mut Self::Buffer, offset: usize, data: &[u8]) -> Result<()> {
            assert!(offset + data.len() <= buf.data.len());
            buf.data[offset..offset + data.len()].copy_from_slice(data);
            self.state
                .borrow_mut()
                .copies
                .push((buf.id, offset, data.to_vec()));
            Ok(())
        }

        fn synchronize(&self) -> Result<()> {
            self.state.borrow_mut().syncs += 1;
            Ok(())
        }

        fn free(&self, _buf: Self::Buffer) {
            self.state.borrow_mut().frees += 1;
        }

        fn quantize_engram_bf16(
            &self,
            src_bf16: &[u8],
            rows: usize,
            cols: usize,
            dst: &mut Self::Buffer,
            fp8_offset: usize,
            scale_offset: usize,
        ) -> Result<()> {
            assert_eq!(src_bf16.len(), rows * cols * 2);
            assert!(fp8_offset + rows * cols <= dst.data.len());
            assert!(scale_offset + rows * 4 <= dst.data.len());
            dst.data[fp8_offset..fp8_offset + rows * cols].fill(0xAB);
            dst.data[scale_offset..scale_offset + rows * 4].fill(0xCD);
            self.state
                .borrow_mut()
                .quant
                .push((rows, cols, fp8_offset, scale_offset, src_bf16.len()));
            Ok(())
        }
    }

    #[test]
    fn plain_f32_uploads_as_bf16_in_chunks_with_source_digest() {
        let dev = FakeDevice::new(1);
        let mut w = Weights::<FakeDevice>::default();
        w.pair_stacks = Some(false);
        w.upload_chunk = 8;
        let pack = Pack::new();
        let mut b = Builder::new(&pack, false);
        let mut bytes = Vec::new();
        for f in [1.0f32, 2.0, -0.0] {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        b.put("x.plain".into(), Kind::F32, &[3], bytes.clone()).unwrap();
        w.upload(dev.clone(), &b).unwrap();

        let t = w.get("x.plain").unwrap();
        assert_eq!(t.kind, Kind::Bf16);
        assert_eq!(t.len, 6);
        assert_eq!(t.dims(), &[3]);
        assert_eq!(t.sha256, sha256(&bytes));
        assert_eq!(t.ptr, w.bufs[0].ptr);
        assert_eq!(
            w.bufs[0].data,
            vec![0x80, 0x3F, 0x00, 0x40, 0x00, 0x80]
        );
        let copies = dev.state.borrow().copies.clone();
        assert_eq!(copies.len(), 2);
        assert_eq!((copies[0].1, copies[0].2.len()), (0, 4));
        assert_eq!((copies[1].1, copies[1].2.len()), (4, 2));
        assert_eq!(dev.state.borrow().syncs, 1);

        w.close().unwrap();
        assert!(w.map.is_empty());
        assert_eq!(w.bytes, 0);
        assert_eq!(w.bufs.len(), 0);
        assert_eq!(dev.state.borrow().frees, 1);
    }

    #[test]
    fn sharded_engram_fp8_slices_rows_converts_chunks_and_places_scales() {
        let dev = FakeDevice::new(1);
        let mut w = Weights::<FakeDevice>::default();
        w.pair_stacks = Some(false);
        w.engram_shard_rank = 1;
        w.engram_shard_world = 2;
        w.engram_wkv_fp8 = true;
        w.engram_quant_enabled = true;
        w.upload_chunk = 4096;
        let rows = 256usize;
        let cols = 32usize;
        let bytes: Vec<u8> = (0..rows * cols * 4).map(|i| (i % 251) as u8).collect();
        let pack = Pack::new();
        let mut b = Builder::new(&pack, false);
        b.put(
            "L1.engram.wkv.plain".into(),
            Kind::F32,
            &[rows, cols],
            bytes.clone(),
        )
        .unwrap();
        w.upload(dev.clone(), &b).unwrap();

        let t = w.get("L1.engram.wkv.plain").unwrap();
        assert_eq!(t.kind, Kind::U8);
        assert_eq!(t.dims(), &[128, 32]);
        assert_eq!(t.len, checked_engram_fp8_bytes(128, cols).unwrap());
        assert_eq!(t.len, 4608);
        let sliced = &bytes[128 * cols * 4..256 * cols * 4];
        assert_eq!(t.sha256, sha256(sliced));
        let quant = &dev.state.borrow().quant;
        assert_eq!(quant.len(), 4);
        assert_eq!(quant[0], (32, cols, 0, 4096, 32 * cols * 2));
        assert_eq!(quant[1], (32, cols, 1024, 4224, 32 * cols * 2));
        assert_eq!(quant[3], (32, cols, 3072, 4480, 32 * cols * 2));
        assert_eq!(w.bufs[0].data[0], 0xAB);
        assert_eq!(w.bufs[0].data[4096], 0xCD);
        assert_eq!(w.bufs[0].data[4607], 0xCD);
    }

    #[test]
    fn pair_stacks_upload_contiguously_and_failures_poison_or_keep_driver() {
        let dev = FakeDevice::new(1);
        let mut w = Weights::<FakeDevice>::default();
        w.pair_stacks = Some(true);
        let pack = Pack::new();
        let mut b = Builder::new(&pack, false);
        b.put(
            "L3.moe.w1.suh".into(),
            Kind::F16,
            &[8],
            vec![1u8; 16],
        )
        .unwrap();
        b.put(
            "L3.moe.shared.0.w1.suh".into(),
            Kind::F16,
            &[8],
            vec![2u8; 16],
        )
        .unwrap();
        b.put("x".into(), Kind::U8, &[4], vec![3u8; 4]).unwrap();
        w.upload(dev.clone(), &b).unwrap();
        assert_eq!(w.bufs.len(), 2);
        let routed = w.get("L3.moe.w1.suh").unwrap();
        let shared = w.get("L3.moe.shared.0.w1.suh").unwrap();
        assert_eq!(shared.ptr, routed.ptr + routed.len as u64);
        assert_eq!(w.bytes, 36);
        assert_eq!(w.bufs[0].data.len(), 32);
        assert_eq!(w.bufs[1].data.len(), 4);

        assert_eq!(
            w.upload(dev.clone(), &b),
            Err(CudaWeightError::DuplicateWeight)
        );
        assert!(w.poisoned);
        assert!(w.get("x").is_none());
        assert_eq!(
            w.upload(dev.clone(), &b),
            Err(CudaWeightError::UploadPoisoned)
        );

        let dev2 = FakeDevice::new(2);
        let mut w2 = Weights::<FakeDevice>::default();
        w2.pair_stacks = Some(false);
        let mut b2 = Builder::new(&pack, false);
        b2.put("x".into(), Kind::U8, &[4], vec![7u8; 4]).unwrap();
        w2.upload(dev.clone(), &b2).unwrap();
        assert_eq!(
            w2.upload(dev2, &b2),
            Err(CudaWeightError::WrongDriver)
        );
        assert!(!w2.poisoned);
        assert_eq!(w2.get("x").unwrap().len, 4);

        w.close().unwrap();
        assert!(!w.poisoned);
        w.upload(FakeDevice::new(3), &b2).unwrap();
        assert_eq!(w.get("x").unwrap().len, 4);
    }

    #[test]
    fn digest_off_and_invalid_chunks_are_explicit() {
        let dev = FakeDevice::new(1);
        let mut w = Weights::<FakeDevice>::default();
        w.pair_stacks = Some(false);
        w.digest = false;
        let pack = Pack::new();
        let mut b = Builder::new(&pack, false);
        b.put("x".into(), Kind::U8, &[4], vec![1, 2, 3, 4]).unwrap();
        w.upload(dev.clone(), &b).unwrap();
        assert_eq!(w.get("x").unwrap().sha256, [0u8; 32]);

        let mut w2 = Weights::<FakeDevice>::default();
        w2.pair_stacks = Some(false);
        w2.upload_chunk = 0;
        let err = w2.upload(dev.clone(), &b).unwrap_err();
        assert_eq!(err, CudaWeightError::InvalidUploadChunk);
        assert!(w2.poisoned);

        let mut w3 = Weights::<FakeDevice>::default();
        w3.pair_stacks = Some(false);
        w3.upload_chunk = 0;
        w3.engram_wkv_fp8 = true;
        w3.engram_quant_enabled = true;
        let mut b3 = Builder::new(&pack, false);
        b3.put(
            "L1.engram.wkv.plain".into(),
            Kind::F32,
            &[4, 32],
            vec![0u8; 4 * 32 * 4],
        )
        .unwrap();
        assert_eq!(
            w3.upload(dev, &b3),
            Err(CudaWeightError::InvalidUploadChunk)
        );
        assert!(w3.poisoned);
    }
}
