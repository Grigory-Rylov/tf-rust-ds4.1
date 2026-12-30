//! A tensor's share of a mesh group, declared once: what is cut, in which units, by canon's rule.
//! Mirrors `fabric/mesh/shard.zig`, `mesh.zig`'s Group and `cluster/canon.zig`'s partition/cover.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Tensor,
    Pipeline,
    Expert,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub axis: Axis,
    pub rank: u32,
    pub world: u32,
    pub first: u32,
    pub stride: u32,
}

impl Group {
    pub fn member(self, k: u32) -> u32 {
        self.first + k * self.stride
    }
}

/// A tensor group alone (a family with no pipeline or expert axis): rank `rank` of `world`.
pub fn tensor_group(rank: u32, world: u32) -> Group {
    Group {
        axis: Axis::Tensor,
        rank,
        world,
        first: 0,
        stride: 1,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonRange {
    pub begin: u32,
    pub end: u32,
}

impl CanonRange {
    pub fn len(self) -> u32 {
        self.end - self.begin
    }
}

/// Split units over ranks proportional to weights: largest remainder, ties to the lower rank, contiguous in rank order.
pub fn canon_partition(units: u32, weights: &[u64]) -> Vec<CanonRange> {
    debug_assert!(weights.len() <= 256);
    let mut total: u128 = 0;
    for &w in weights {
        total += w as u128;
    }
    let mut share = vec![0u32; weights.len()];
    let mut rest = vec![0u128; weights.len()];
    let mut given = 0u32;
    for (i, &w) in weights.iter().enumerate() {
        if total == 0 {
            break;
        }
        let exact = units as u128 * w as u128;
        share[i] = (exact / total) as u32;
        rest[i] = exact % total;
        given += share[i];
    }
    while given < units {
        let mut best = 0usize;
        for i in 0..weights.len() {
            if total == 0
                || rest[i] > rest[best]
                || (rest[best] == 0 && weights[best] == 0 && weights[i] > 0)
            {
                best = i;
            }
        }
        share[best] += 1;
        rest[best] = 0;
        given += 1;
    }
    let mut out = Vec::with_capacity(weights.len());
    let mut at = 0u32;
    for &s in &share {
        out.push(CanonRange {
            begin: at,
            end: at + s,
        });
        at += s;
    }
    out
}

/// The maximal aligned dyadic intervals that cover `r` exactly, smallest offset first.
pub fn canon_cover(r: CanonRange) -> Vec<CanonRange> {
    let mut out = Vec::new();
    let mut at = r.begin;
    while at < r.end {
        let remaining = r.end - at;
        let mut size = 1u32;
        while size <= remaining / 2 {
            size <<= 1;
        }
        if at != 0 {
            let tz = at.trailing_zeros();
            let cap = if tz >= 31 { 1u32 << 31 } else { 1u32 << tz };
            size = size.min(cap);
        }
        out.push(CanonRange {
            begin: at,
            end: at + size,
        });
        at += size;
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Column,
    Row,
    Replicated,
    Vocab,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    Canon,
    Even,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Empty {
    Rank,
    Any,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decl {
    pub kind: Kind,
    pub unit: u64,
    pub rule: Rule,
    pub empty: Empty,
    pub segments: Vec<u64>,
    pub replicate: bool,
}

impl Decl {
    pub fn new(kind: Kind, unit: u64) -> Self {
        Self {
            kind,
            unit,
            rule: Rule::Canon,
            empty: Empty::Rank,
            segments: Vec::new(),
            replicate: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub lo: u64,
    pub hi: u64,
}

impl Range {
    pub fn len(self) -> u64 {
        self.hi - self.lo
    }
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    #[error("BadGroup")]
    BadGroup,
    #[error("NotOnUnits")]
    NotOnUnits,
    #[error("EmptyShare")]
    EmptyShare,
    #[error("Uneven")]
    Uneven,
    #[error("ReplicaMismatch")]
    ReplicaMismatch,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightsError {
    #[error("{0}")]
    Shard(#[from] Error),
    #[error("BadWeights")]
    BadWeights,
    #[error("NotPowerOfTwo")]
    NotPowerOfTwo,
}
pub const MAX_WORLD: usize = 256;

/// The rank's range of `extent` elements under equal weights.
pub fn range(d: &Decl, extent: u64, g: Group) -> Result<Range, Error> {
    if g.world as usize > MAX_WORLD {
        return Err(Error::BadGroup);
    }
    let ones = vec![1u64; g.world as usize];
    match range_weighted(d, extent, g, &ones) {
        Ok(r) => Ok(r),
        Err(WeightsError::Shard(e)) => Err(e),
        Err(_) => Err(Error::BadGroup),
    }
}

/// The rank's range under per-rank capacity weights.
pub fn range_weighted(
    d: &Decl,
    extent: u64,
    g: Group,
    weights: &[u64],
) -> Result<Range, WeightsError> {
    if g.world == 0 || g.world as usize > MAX_WORLD || g.rank >= g.world {
        return Err(WeightsError::Shard(Error::BadGroup));
    }
    if weights.len() != g.world as usize {
        return Err(WeightsError::BadWeights);
    }
    let mut total_w: u128 = 0;
    for &w in weights {
        if w == 0 && d.empty == Empty::Any {
            return Err(WeightsError::BadWeights);
        }
        total_w += w as u128;
    }
    if total_w == 0 {
        return Err(WeightsError::BadWeights);
    }
    if d.unit == 0 || extent % d.unit != 0 || extent / d.unit > u32::MAX as u64 {
        return Err(WeightsError::Shard(Error::NotOnUnits));
    }
    if d.kind == Kind::Replicated {
        return Ok(Range {
            lo: 0,
            hi: extent,
        });
    }
    let units = (extent / d.unit) as u32;
    if d.replicate && units < g.world {
        if units == 0 || g.world % units != 0 {
            return Err(WeightsError::Shard(Error::ReplicaMismatch));
        }
        let head = g.rank / (g.world / units);
        return Ok(Range {
            lo: head as u64 * d.unit,
            hi: (head + 1) as u64 * d.unit,
        });
    }
    if d.rule == Rule::Even && units % g.world != 0 {
        return Err(WeightsError::Shard(Error::Uneven));
    }
    if d.empty == Empty::Any && units < g.world {
        return Err(WeightsError::Shard(Error::EmptyShare));
    }
    let out = canon_partition(units, weights);
    if d.rule == Rule::Even {
        let want = units / g.world;
        for part in &out {
            if part.len() != want {
                return Err(WeightsError::Shard(Error::Uneven));
            }
        }
    }
    if d.empty == Empty::Any {
        for part in &out {
            if part.len() == 0 {
                return Err(WeightsError::Shard(Error::EmptyShare));
            }
        }
    }
    let r = out[g.rank as usize];
    if r.len() == 0 {
        return Err(WeightsError::Shard(Error::EmptyShare));
    }
    Ok(Range {
        lo: r.begin as u64 * d.unit,
        hi: r.end as u64 * d.unit,
    })
}

/// Packed segment ranges under per-rank capacity weights.
pub fn ranges_weighted(
    d: &Decl,
    extent: u64,
    g: Group,
    weights: &[u64],
) -> Result<Vec<Range>, WeightsError> {
    if d.segments.is_empty() {
        return Ok(vec![range_weighted(d, extent, g, weights)?]);
    }
    let mut out = Vec::with_capacity(d.segments.len());
    let mut base: u64 = 0;
    for &w in &d.segments {
        let one = range_weighted(d, w, g, weights)?;
        let end = base
            .checked_add(w)
            .ok_or(WeightsError::Shard(Error::NotOnUnits))?;
        if end > extent {
            return Err(WeightsError::Shard(Error::NotOnUnits));
        }
        out.push(Range {
            lo: base + one.lo,
            hi: base + one.hi,
        });
        base = end;
    }
    if base != extent {
        return Err(WeightsError::Shard(Error::NotOnUnits));
    }
    Ok(out)
}

/// Maximal aligned dyadic intervals covering rank `g.rank`'s weighted share for exact canon.reduce.
pub fn cover_weighted(
    d: &Decl,
    extent: u64,
    g: Group,
    weights: &[u64],
) -> Result<Vec<CanonRange>, WeightsError> {
    let r = range_weighted(d, extent, g, weights)?;
    let units = (extent / d.unit) as u32;
    if units == 0 || (units & (units - 1)) != 0 {
        return Err(WeightsError::NotPowerOfTwo);
    }
    let unit_range = CanonRange {
        begin: (r.lo / d.unit) as u32,
        end: (r.hi / d.unit) as u32,
    };
    Ok(canon_cover(unit_range))
}

/// One range per segment of a packed output, each offset by the segments before it.
pub fn ranges(d: &Decl, extent: u64, g: Group) -> Result<Vec<Range>, Error> {
    if g.world as usize > MAX_WORLD {
        return Err(Error::BadGroup);
    }
    let ones = vec![1u64; g.world as usize];
    match ranges_weighted(d, extent, g, &ones) {
        Ok(v) => Ok(v),
        Err(WeightsError::Shard(e)) => Err(e),
        Err(_) => Err(Error::BadGroup),
    }
}
