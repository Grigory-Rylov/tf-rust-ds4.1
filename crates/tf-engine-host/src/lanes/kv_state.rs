//! Shared logical KV transactions. Backends supply copies and explicit physical formats.
//! Mirrors `kv_state.zig`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Bf16,
    F32,
    CudaFp8_584,
    CudaIndexFp8_132,
    MetalFp4_288,
    MetalIndexFp4_68,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionKind {
    Ring,
    Carry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub live: u64,
    pub backup: u64,
    pub row_bytes: usize,
    pub rows: u32,
    pub kind: RegionKind,
    pub encoding: Encoding,
}

impl Region {
    pub fn bytes(&self) -> usize {
        self.row_bytes * self.rows as usize
    }
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvError {
    #[error("CacheTransactionActive")]
    CacheTransactionActive,
    #[error("BadWindow")]
    BadWindow,
    #[error("BadRegion")]
    BadRegion,
    #[error("NoCacheTransaction")]
    NoCacheTransaction,
    #[error("CopyFailed")]
    CopyFailed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub position: u64,
    pub pending: Option<u32>,
}

impl State {
    /// A failed copy leaves the transaction active. The owner must retry or retain its buffers.
    pub fn begin<F>(
        &mut self,
        regions: &[Region],
        copy: &mut F,
        n: u32,
    ) -> Result<(), KvError>
    where
        F: FnMut(u64, u64, usize) -> Result<(), KvError>,
    {
        if self.pending.is_some() {
            return Err(KvError::CacheTransactionActive);
        }
        if n == 0 || n > 64 || self.position > u64::MAX - n as u64 {
            return Err(KvError::BadWindow);
        }
        for r in regions {
            r.row_bytes
                .checked_mul(r.rows as usize)
                .ok_or(KvError::BadRegion)?;
            if r.row_bytes == 0
                || r.rows == 0
                || (r.kind == RegionKind::Ring && n > r.rows)
            {
                return Err(KvError::BadRegion);
            }
        }
        for r in regions {
            if r.kind == RegionKind::Carry {
                copy(r.backup, r.live, r.bytes())?;
                continue;
            }
            // A ring transaction writes only its next n physical rows; the other backup rows are never read.
            for i in 0..n {
                let off = ((self.position + i as u64) % r.rows as u64) * r.row_bytes as u64;
                copy(r.backup + off, r.live + off, r.row_bytes)?;
            }
        }
        self.pending = Some(n);
        Ok(())
    }

    /// Carries are selected from the accepted projection before keep. A full rollback restores them here.
    pub fn keep<F>(
        &mut self,
        regions: &[Region],
        copy: &mut F,
        count: u32,
    ) -> Result<(), KvError>
    where
        F: FnMut(u64, u64, usize) -> Result<(), KvError>,
    {
        let n = self.pending.ok_or(KvError::NoCacheTransaction)?;
        if count > n {
            return Err(KvError::BadWindow);
        }
        for r in regions {
            if r.kind == RegionKind::Ring {
                // Only pending positions were overwritten. Accepted rows stay in their physical ring slots.
                for i in count..n {
                    let off = ((self.position + i as u64) % r.rows as u64) * r.row_bytes as u64;
                    copy(r.live + off, r.backup + off, r.row_bytes)?;
                }
            } else if count == 0 {
                copy(r.live, r.backup, r.bytes())?;
            }
        }
        self.position += count as u64;
        self.pending = None;
        Ok(())
    }

    pub fn rollback<F>(&mut self, regions: &[Region], copy: &mut F) -> Result<(), KvError>
    where
        F: FnMut(u64, u64, usize) -> Result<(), KvError>,
    {
        self.keep(regions, copy, 0)
    }
}
