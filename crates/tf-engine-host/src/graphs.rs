//! CUDA graph settings, context buckets, program LRU and memory-room rules.
//! Mirrors the host-side parts of `graphs.zig`.

use std::fmt;

use crate::calls::Call;
use crate::environment::{self, Env, EnvError};

/// The graphed row counts (a window's rows are exact; this caps them).
pub const ROW_BUCKETS: [u32; 16] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64,
];
/// Context buckets 0-15 are `size` tokens each; past them each ends `grow` x further.
pub const LINEAR: u32 = 16;
/// A 2K segment's own run-time memory: its buffers are the boot plan's, so only Engram's bulk-read batches.
pub const PREFILL_2K_GIB: f64 = 64.0 / 1024.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphError {
    InvalidEnvironment,
    BadGraphBucket,
    BadGraphFloor,
}

impl From<EnvError> for GraphError {
    fn from(_: EnvError) -> Self {
        GraphError::InvalidEnvironment
    }
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GraphError::InvalidEnvironment => f.write_str("invalid graph environment"),
            GraphError::BadGraphBucket => f.write_str("bad graph bucket"),
            GraphError::BadGraphFloor => f.write_str("bad graph floor"),
        }
    }
}

impl std::error::Error for GraphError {}

fn invalid_legacy_blank(raw: Option<&str>) -> bool {
    match raw {
        Some(text) if !text.is_empty() => text.trim_matches([' ', '\t', '\r', '\n']).is_empty(),
        _ => false,
    }
}

fn canonical_number<E: Env + ?Sized>(name: &str, get: &E) -> Result<(), GraphError> {
    let Some(raw) = get.get(name) else {
        return Ok(());
    };
    if !raw.is_empty() && raw == raw.trim_matches([' ', '\t', '\r', '\n']) {
        return Ok(());
    }
    Err(GraphError::InvalidEnvironment)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Room {
    /// `TF_DSV41_GRAPH_FLOOR_GIB` set: MemAvailable at least this instead.
    pub floor_gib: Option<f64>,
    /// `TF_DSV41_GRAPH_COST_MIB`: a capture's price.
    pub cost_gib: f64,
    /// max(hard floor, workspace floor + a 2K segment's host transient).
    pub keep_gib: f64,
}

impl Default for Room {
    fn default() -> Self {
        Self {
            floor_gib: None,
            cost_gib: 64.0 / 1024.0,
            keep_gib: 4.0,
        }
    }
}

impl Room {
    /// The environment-driven part; the caller supplies the KV budget's hard and workspace floors.
    pub fn from_env_with<E: Env + ?Sized>(
        get: &E,
        hard_floor_gib: f64,
        workspace_floor_gib: f64,
    ) -> Result<Self, GraphError> {
        let mut r = Self::default();
        let raw = get.get("TF_DSV41_GRAPH_FLOOR_GIB");
        r.floor_gib = environment::parse("TF_DSV41_GRAPH_FLOOR_GIB", raw.as_deref())?
            .map(f64::from_bits);
        let cost_mib = environment::value_f64(
            "TF_DSV41_GRAPH_COST_MIB",
            get.get("TF_DSV41_GRAPH_COST_MIB").as_deref(),
            64.0,
        )?;
        r.cost_gib = cost_mib / 1024.0;
        r.keep_gib = hard_floor_gib.max(workspace_floor_gib + PREFILL_2K_GIB);
        Ok(r)
    }

    pub fn fits(self, avail_gib: f64) -> bool {
        if let Some(floor) = self.floor_gib {
            return avail_gib >= floor;
        }
        avail_gib - self.cost_gib >= self.keep_gib
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub on: bool,
    pub max: u32,
    pub programs_max: u32,
    pub bucket: u32,
    pub grow: f64,
    pub rows_max: u32,
    pub room: Room,
    /// `TF_DSV41_GRAPH_FLOOR=hold` (default `shed`): under the floor a miss runs eagerly and held graphs stay.
    pub floor_hold: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            on: false,
            max: 48,
            programs_max: 128,
            bucket: 2048,
            grow: 1.25,
            rows_max: 64,
            room: Room::default(),
            floor_hold: false,
        }
    }
}

impl Settings {
    pub fn validate(self) -> Result<(), GraphError> {
        if self.bucket == 0
            || self.rows_max == 0
            || self.rows_max > 64
            || self.max > u32::MAX / 2
        {
            return Err(GraphError::BadGraphBucket);
        }
        if !self.grow.is_finite() || self.grow < 1.0 || self.grow > 16.0 {
            return Err(GraphError::BadGraphBucket);
        }
        if !self.room.cost_gib.is_finite()
            || self.room.cost_gib < 0.0
            || !self.room.keep_gib.is_finite()
            || self.room.keep_gib < 0.0
        {
            return Err(GraphError::BadGraphFloor);
        }
        if let Some(floor) = self.room.floor_gib {
            if !floor.is_finite() || floor < 0.0 {
                return Err(GraphError::BadGraphFloor);
            }
        }
        Ok(())
    }

    /// The knobs; graphs `on_default` when `TF_DSV41_GRAPHS` is unset (every rank must agree).
    /// `hard_floor_gib` and `workspace_floor_gib` come from the KV budget.
    pub fn from_env_with<E: Env + ?Sized>(
        get: &E,
        on_default: bool,
        hard_floor_gib: f64,
        workspace_floor_gib: f64,
    ) -> Result<Self, GraphError> {
        let mut s = Settings {
            on: on_default,
            ..Settings::default()
        };
        s.on = environment::value_bool(
            "TF_DSV41_GRAPHS",
            get.get("TF_DSV41_GRAPHS").as_deref(),
            on_default,
        )?;
        s.max = environment::value_u32(
            "TF_DSV41_GRAPHS_MAX",
            get.get("TF_DSV41_GRAPHS_MAX").as_deref(),
            48,
        )?;
        let default_programs = s.programs_max.max(s.max.saturating_mul(2));
        s.programs_max = environment::value_u32(
            "TF_DSV41_PROGRAMS_MAX",
            get.get("TF_DSV41_PROGRAMS_MAX").as_deref(),
            default_programs,
        )?;
        canonical_number("TF_DSV41_GRAPH_BUCKET", get)?;
        s.bucket = environment::value_u32(
            "TF_DSV41_GRAPH_BUCKET",
            get.get("TF_DSV41_GRAPH_BUCKET").as_deref(),
            2048,
        )?;
        s.grow = environment::value_f64(
            "TF_DSV41_GRAPH_BUCKET_GROW",
            get.get("TF_DSV41_GRAPH_BUCKET_GROW").as_deref(),
            1.25,
        )?;
        canonical_number("TF_DSV41_GRAPH_ROWS_MAX", get)?;
        let rows = environment::value_u64(
            "TF_DSV41_GRAPH_ROWS_MAX",
            get.get("TF_DSV41_GRAPH_ROWS_MAX").as_deref(),
            64,
        )?;
        if rows == 0 || rows > 64 {
            return Err(GraphError::InvalidEnvironment);
        }
        s.rows_max = rows as u32;
        s.room = Room::from_env_with(get, hard_floor_gib, workspace_floor_gib)?;
        if invalid_legacy_blank(get.get("TF_DSV41_GRAPH_FLOOR").as_deref()) {
            return Err(GraphError::BadGraphFloor);
        }
        s.floor_hold = environment::value_bool(
            "TF_DSV41_GRAPH_FLOOR",
            get.get("TF_DSV41_GRAPH_FLOOR").as_deref(),
            false,
        )
        .map_err(|_| GraphError::BadGraphFloor)?;
        s.validate()?;
        Ok(s)
    }
}

/// Legacy context bucket end (exclusive): `size` steps, then x `grow` (truncated) rounded up to `size`.
fn legacy_end_of(b: u32, size: u64, grow: f64) -> u64 {
    let mut e = size * b.saturating_add(1).min(LINEAR) as u64;
    let mut i: u64 = LINEAR as u64;
    let b64 = b as u64;
    while i <= b64 {
        let nxt = if grow > 1.0 {
            let prod = (e as f64 * grow).trunc() as u64;
            prod.saturating_add(size - 1) / size * size
        } else {
            e + size
        };
        e = nxt.max(e + size);
        i += 1;
    }
    e
}

/// The end (exclusive) of bucket `b`: for default size 2048, sub-buckets 512 and 1024 precede 2048+ so
/// short-context graphs skip all 8 (<=512) or ratio-2 (<=1024) indexers; custom bucket sizes are unchanged.
pub fn end_of(b: u32, size: u64, grow: f64) -> u64 {
    if size == 2048 {
        if b == 0 {
            return 512;
        }
        if b == 1 {
            return 1024;
        }
        return legacy_end_of(b - 2, size, grow);
    }
    legacy_end_of(b, size, grow)
}

/// The context bucket of a window whose last position is `last` (the first bucket ending past it).
pub fn bucket_of(last: u64, size: u64, grow: f64) -> u32 {
    let mut b: u32 = 0;
    while end_of(b, size, grow) <= last {
        b += 1;
    }
    b
}

/// The last position bucket `b`'s graphs score keys for.
pub fn bucket_end(b: u32, size: u64, limit: u64, grow: f64) -> u64 {
    end_of(b, size, grow)
        .saturating_sub(1)
        .min(limit.saturating_sub(1))
}

/// The window's start for emitting a graphed program: its end lands at the bucket's end (the indexer's NK).
pub fn emit_start(n: u32, b: u32, s: &Settings, limit: u64) -> i64 {
    bucket_end(b, s.bucket as u64, limit, s.grow) as i64 + 1 - n as i64
}

/// `part`: 0 a whole window; 1 / 2 its head / tail graph (`TF_DSV41_ROUND_GRAPH=split`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub rows: u32,
    pub ctx: u32,
    pub part: u8,
}

impl Key {
    pub fn new(rows: u32, ctx: u32, part: u8) -> Self {
        Self { rows, ctx, part }
    }
}

/// Why a window's program cannot be captured (None: it can): a glue step that reads the device on the host.
pub fn audit(calls: &[Call]) -> Option<&'static str> {
    if calls
        .iter()
        .any(|c| c.glue && c.name == "glue.trace")
    {
        Some("glue.trace downloads the streams")
    } else {
        None
    }
}

struct ProgramEntry<P> {
    program: P,
    used: u64,
}

/// Host programs outlive their window until an LRU miss. A split window shares one program across both graphs.
pub struct Programs<P> {
    entries: Vec<(Key, ProgramEntry<P>)>,
    tick: u64,
    pub evicted: u64,
}

impl<P> Default for Programs<P> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            tick: 0,
            evicted: 0,
        }
    }
}

impl<P> Programs<P> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Release the oldest before allocating the replacement. No previous window may still borrow its calls.
    pub fn lookup(&mut self, key: Key, max: u32, _name: &str) -> Option<&P> {
        self.tick += 1;
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries[pos].1.used = self.tick;
            return Some(&self.entries[pos].1.program);
        }
        while max != 0 && self.entries.len() >= max as usize {
            let mut oldest = 0usize;
            for (i, (_, e)) in self.entries.iter().enumerate() {
                if e.used < self.entries[oldest].1.used {
                    oldest = i;
                }
            }
            self.evicted += 1;
            self.entries.swap_remove(oldest);
        }
        None
    }

    /// Insert a new program; the caller must have called `lookup` first (no clobber).
    pub fn put(&mut self, key: Key, program: P) {
        assert!(
            !self.entries.iter().any(|(k, _)| *k == key),
            "duplicate program key"
        );
        self.entries.push((
            key,
            ProgramEntry {
                program,
                used: self.tick,
            },
        ));
    }
}

/// Parse `MemAvailable` from `/proc/meminfo` text into GiB.
pub fn parse_mem_available_gib(text: &str) -> Option<f64> {
    for line in text.split('\n') {
        if !line.starts_with("MemAvailable:") {
            continue;
        }
        let mut tokens = line["MemAvailable:".len()..]
            .split(' ')
            .filter(|t| !t.is_empty());
        let kb: u64 = tokens.next()?.parse().ok()?;
        return Some(kb as f64 / (1u64 << 20) as f64);
    }
    None
}

/// MemAvailable now, in GiB, for a capture's measured cost (None where `/proc/meminfo` cannot be read).
pub fn mem_available_gib() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_mem_available_gib(&text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::Begin;

    fn env<'a>(map: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            map.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    fn call(name: &str, glue: bool) -> Call {
        let mut c = Call::new(false, name, Vec::new());
        c.glue = glue;
        c.begin = Begin::None;
        c
    }

    #[test]
    fn default_settings_validate_and_env_overrides_apply() {
        let empty = env(&[]);
        let s = Settings::from_env_with(&empty, false, 4.0, 3.0).unwrap();
        assert_eq!(s, Settings::default());
        s.validate().unwrap();

        let custom = env(&[
            ("TF_DSV41_GRAPHS", "1"),
            ("TF_DSV41_GRAPHS_MAX", "10"),
            ("TF_DSV41_PROGRAMS_MAX", "7"),
            ("TF_DSV41_GRAPH_BUCKET", "1024"),
            ("TF_DSV41_GRAPH_BUCKET_GROW", "2"),
            ("TF_DSV41_GRAPH_ROWS_MAX", "32"),
            ("TF_DSV41_GRAPH_FLOOR", "hold"),
            ("TF_DSV41_GRAPH_FLOOR_GIB", "8.5"),
            ("TF_DSV41_GRAPH_COST_MIB", "128"),
        ]);
        let s = Settings::from_env_with(&custom, false, 4.0, 3.0).unwrap();
        assert!(s.on);
        assert_eq!(s.max, 10);
        assert_eq!(s.programs_max, 7);
        assert_eq!(s.bucket, 1024);
        assert_eq!(s.grow, 2.0);
        assert_eq!(s.rows_max, 32);
        assert!(s.floor_hold);
        assert_eq!(s.room.floor_gib, Some(8.5));
        assert_eq!(s.room.cost_gib, 128.0 / 1024.0);
        assert_eq!(s.room.keep_gib, 4.0);

        let programs_default = env(&[("TF_DSV41_GRAPHS_MAX", "100")]);
        let s = Settings::from_env_with(&programs_default, false, 4.0, 3.0).unwrap();
        assert_eq!(s.programs_max, 200);

        let on_default = env(&[]);
        let s = Settings::from_env_with(&on_default, true, 4.0, 3.0).unwrap();
        assert!(s.on);
    }

    #[test]
    fn invalid_graph_settings_and_noncanonical_numbers_are_refused() {
        for (name, raw) in [
            ("TF_DSV41_GRAPHS", "2"),
            ("TF_DSV41_GRAPH_BUCKET", " 2048"),
            ("TF_DSV41_GRAPH_BUCKET", "   "),
            ("TF_DSV41_GRAPH_BUCKET_GROW", "0.5"),
            ("TF_DSV41_GRAPH_ROWS_MAX", " 64"),
            ("TF_DSV41_GRAPH_ROWS_MAX", "0"),
            ("TF_DSV41_GRAPH_ROWS_MAX", "65"),
            ("TF_DSV41_GRAPH_FLOOR", "  "),
            ("TF_DSV41_GRAPH_FLOOR", "other"),
            ("TF_DSV41_GRAPH_FLOOR_GIB", "-1"),
            ("TF_DSV41_GRAPH_COST_MIB", "-1"),
        ] {
            let pair = [(name, raw)];
            let e = env(&pair);
            assert!(
                Settings::from_env_with(&e, false, 4.0, 3.0).is_err(),
                "{name}={raw:?}"
            );
        }
        assert!(Settings::from_env_with(&env(&[("TF_DSV41_GRAPH_BUCKET", "")]), false, 4.0, 3.0).is_err());
        let s = Settings::from_env_with(&env(&[("TF_DSV41_GRAPH_FLOOR", " ")]), false, 4.0, 3.0);
        assert_eq!(s, Err(GraphError::BadGraphFloor));
    }

    #[test]
    fn context_buckets_follow_legacy_growth_and_the_sub_bucket_split() {
        assert_eq!(end_of(0, 2048, 1.25), 512);
        assert_eq!(end_of(1, 2048, 1.25), 1024);
        assert_eq!(end_of(2, 2048, 1.25), 2048);
        assert_eq!(end_of(3, 2048, 1.25), 4096);
        assert_eq!(end_of(4, 2048, 1.25), 6144);
        assert_eq!(end_of(0, 1024, 1.25), 1024);
        assert_eq!(end_of(1, 1024, 1.25), 2048);
        assert_eq!(end_of(16, 2048, 1.0), 15 * 2048);
        assert_eq!(end_of(18, 2048, 1.0), 17 * 2048);

        assert_eq!(bucket_of(0, 2048, 1.25), 0);
        assert_eq!(bucket_of(511, 2048, 1.25), 0);
        assert_eq!(bucket_of(512, 2048, 1.25), 1);
        assert_eq!(bucket_of(1023, 2048, 1.25), 1);
        assert_eq!(bucket_of(1024, 2048, 1.25), 2);
        assert_eq!(bucket_of(2047, 2048, 1.25), 2);
        assert_eq!(bucket_of(2048, 2048, 1.25), 3);

        assert_eq!(bucket_end(0, 2048, 100_000, 1.25), 511);
        assert_eq!(bucket_end(2, 2048, 100_000, 1.25), 2047);
        assert_eq!(bucket_end(2, 2048, 100, 1.25), 99);

        let s = Settings::default();
        assert_eq!(emit_start(4, 2, &s, 100_000), 2044);
    }

    #[test]
    fn audit_flags_only_glue_trace_and_program_cache_is_lru() {
        assert_eq!(audit(&[call("k.run", false)]), None);
        assert_eq!(
            audit(&[call("glue.trace", true)]),
            Some("glue.trace downloads the streams")
        );
        assert_eq!(audit(&[call("glue.trace", false)]), None);

        let mut p: Programs<u32> = Programs::new();
        let a = Key::new(1, 0, 0);
        let b = Key::new(2, 0, 0);
        let c = Key::new(3, 0, 0);
        assert!(p.lookup(a, 2, "x").is_none());
        p.put(a, 10);
        assert!(p.lookup(b, 2, "x").is_none());
        p.put(b, 20);
        assert_eq!(p.lookup(a, 2, "x"), Some(&10));
        assert!(p.lookup(c, 2, "x").is_none());
        p.put(c, 30);
        assert_eq!(p.evicted, 1);
        assert_eq!(p.len(), 2);
        assert_eq!(p.lookup(a, 2, "x"), Some(&10));
        assert_eq!(p.lookup(b, 2, "x"), None);
        assert_eq!(p.evicted, 2);
        assert_eq!(p.len(), 1);
        assert_eq!(p.lookup(c, 2, "x"), None);
        assert_eq!(p.lookup(a, 2, "x"), Some(&10));

        let mut unlimited: Programs<u32> = Programs::new();
        for i in 0..4 {
            unlimited.put(Key::new(i, 0, 0), i);
        }
        assert!(unlimited.lookup(Key::new(9, 0, 0), 0, "x").is_none());
        assert_eq!(unlimited.len(), 4);
        assert_eq!(unlimited.evicted, 0);
    }

    #[test]
    fn room_fits_uses_the_override_or_the_keep_floor() {
        let r = Room {
            floor_gib: Some(8.0),
            ..Room::default()
        };
        assert!(r.fits(8.0));
        assert!(!r.fits(7.99));
        let r = Room::default();
        assert!(r.fits(4.0625));
        assert!(!r.fits(4.06));
    }

    #[test]
    fn mem_available_parses_gib() {
        let text = "MemTotal:       1000000 kB\nMemFree: 10 kB\nMemAvailable:   4194304 kB\n";
        assert_eq!(parse_mem_available_gib(text), Some(4.0));
        assert_eq!(parse_mem_available_gib("MemTotal: 1 kB\n"), None);
        assert_eq!(parse_mem_available_gib("MemAvailable: nope kB\n"), None);
    }
}
