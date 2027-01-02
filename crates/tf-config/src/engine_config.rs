//! The native engine's settings: one typed struct with defaults, validation and env overrides.
//!
//! This is the single place that parses the engine's environment (`TF_TP_*`, `TF_DS_*`, `TF_RDMA_*`, `TF_FILL_*`,
//! `TF_EXL3_L2_*`, `TF_AOT_WEAKEST`, `TF_LOAD_DIRECT`, `TF_DSV41_PREPARED*`, `TF_IMPRINT_VERIFY`,
//! `TENSORFOLD_HTTP_STRICT_INPUT_LIMITS`). The rest of the engine takes an `EngineConfig` value (or reads it
//! through the `Env` trait it implements) and never calls `std::env::var` itself.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

pub const DEFAULT_CONTEXT: usize = 262144;
pub const MAX_STREAMS: usize = 32;
pub const MAX_STREAMS_DEFAULT: usize = 4;
pub const ROUND_DEFAULT_ROWS: usize = 16;
pub const ROUND_MAX_ROWS: usize = 64;
pub const DEFAULT_PORT: u16 = 29620;
pub const DEFAULT_GID_INDEX: u8 = 5;
pub const DEFAULT_CLOCK_RATIO: u8 = 2;
pub const DEFAULT_L2_SKIP: u8 = 0;
pub const DEFAULT_L2_ATTN_MB: u64 = 16;
pub const DEFAULT_L2_MOE_MB: u64 = 8;
pub const DEFAULT_L2_NEXT_MB: u64 = 16;
pub const DEFAULT_L2_STRETCH_END_MB: u64 = 4;
pub const DEFAULT_L2_DELAY_NS: i64 = 3000;
pub const DEFAULT_L2_RATE_GBPS: f64 = 230.0;
pub const DEFAULT_FILL_ROUNDS: u32 = 4;
pub const PASS_FROM_DEFAULT: usize = 8192;
pub const RESUME_ROWS: usize = 2048;
pub const CHUNK_ROWS: usize = 4096;

/// `TF_DS_SERVED_K`: which of the depth rule's picks the served stream takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ServedK {
    #[default]
    Off,
    All,
    Solo,
}

/// A malformed or out-of-range engine setting.
#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum EngineConfigError {
    #[error("TF_TP_WORLD: a whole number")]
    BadWorld,
    /// `TF_TP_WORLD` other than 2: this build runs tensor parallel over two GPUs only.
        #[error("TF_TP_WORLD: 2 (this build runs tensor parallel over two GPUs)")]
    UnsupportedWorld,
    #[error("TF_TP_RANK: below TF_TP_WORLD")]
    BadRank,
    #[error("TF_TP_PORT: a TCP port, 1 .. 65535")]
    BadPort,
    #[error("TF_DS_ARENA_GIB: a whole number of GiB")]
    BadArena,
    #[error("TF_DS_WINDOW: at least --context")]
    BadWindow,
    #[error("TF_DS_ROUND_ROWS: a round's rows at most, 16 .. 64")]
    BadRoundRows,
    #[error("TF_DS_ROUND_MS: comma-separated numbers")]
    BadRoundMs,
    #[error("TF_DS_STREAMS: the pool's streams, 1 .. 32")]
    BadStreams,
    #[error("TF_DS_NEIGHBOR_RDMA: 0 or 1")]
    BadNeighborMode,
    #[error("TF_DS_FIX_K: a whole number")]
    BadFixK,
    #[error("TF_DS_DRAFT_FLOOR: a whole number")]
    BadDraftFloor,
    #[error("TF_FILL_CHUNKS, TF_FILL_FIRST and TF_FILL_ROUNDS: whole numbers")]
    BadFill,
    #[error("TF_DS_PASS_ROWS: a multiple of the resume grid, at most the chunk rows")]
    BadPassRows,
    #[error("TF_DS_IDX_SPLIT: a whole number of columns")]
    BadIdxSplit,
    #[error("TF_TP_MASTER: rank 0's fabric address")]
    NoMaster,
    #[error("TF_DS_RANK_CACHE: the directory of this rank's rank cache")]
    NoRankCache,
    #[error("TF_DS_KIT: the kernel kit directory")]
    NoKit,
}


/// The native engine's configuration. `Default` is the all-unset environment; `from_env` overrides the fields
/// the environment sets; `validate` checks the ranges and the open-time requirements in one place.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    // Topology and link.
    pub world: u32,
    pub rank: u32,
    pub master: Option<String>,
    pub port: u16,
    pub context: usize,
    pub drafts: bool,
    // Storage.
    pub rank_cache: Option<PathBuf>,
    pub kit: Option<PathBuf>,
    pub aot_dir: Option<PathBuf>,
    pub engram_dir: Option<PathBuf>,
    pub token_map: Option<PathBuf>,
    pub load_direct: bool,
    // Buffers and scheduling.
    pub window: Option<usize>,
    pub arena_gib: usize,
    pub round_rows: usize,
    pub round_ms: Option<Vec<f64>>,
    pub streams: usize,
    pub graphs: bool,
    pub side: bool,
    pub prefetch: bool,
    pub engram_aio: bool,
    // Split and index options.
    pub rdma_devices: Option<String>,
    pub rdma_kernels: Option<PathBuf>,
    pub rdma_gid: u8,
    pub neighbor_rdma: bool,
    pub two_hop: bool,
    pub replay_floor: bool,
    pub idx_split: Option<u32>,
    pub waves: bool,
    pub parity_gu: bool,
    pub par_one: bool,
    pub clock_ratio: u8,
    // L2 prefetch knobs.
    pub l2_skip: u8,
    pub l2_attn_mb: u64,
    pub l2_moe_mb: u64,
    pub l2_next_mb: u64,
    pub l2_stretch_end_mb: u64,
    pub l2_delay_ns: i64,
    pub l2_rate_gbps: f64,
    // Kernel and prepared-layout switches.
    pub aot_weakest: bool,
    pub prepared_only: bool,
    pub prepared_dir: Option<PathBuf>,
    pub prepared_key: Option<String>,
    pub prepared_write: bool,
    pub prepared_verify: bool,
    // Server and store switches.
    pub strict_input_limits: bool,
    pub imprint_verify: bool,
    // Lane settings.
    pub fix_k: Option<usize>,
    pub served_k: ServedK,
    /// Minimum drafts per stream in a shared round (0: the allocator's own choice).
    pub draft_floor: u32,
    pub fill_chunks: usize,
    pub fill_first: usize,
    pub fill_many: bool,
    pub fill_rounds: u32,
    /// Wave admission: a batch is admitted only while the engine is idle and its prefills finish before the
    /// first token is delivered, so decode rounds never stall behind another request's prompt pass.
    pub wave_admit: bool,
    pub solo_overhead: bool,
    pub no_copies: bool,
    pub pass_rows: usize,
    pub pass_from: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            world: 2,
            rank: 0,
            master: None,
            port: DEFAULT_PORT,
            context: DEFAULT_CONTEXT,
            drafts: true,
            rank_cache: None,
            kit: None,
            aot_dir: None,
            engram_dir: None,
            token_map: None,
            load_direct: true,
            window: None,
            arena_gib: 0,
            round_rows: ROUND_DEFAULT_ROWS,
            round_ms: None,
            streams: MAX_STREAMS_DEFAULT,
            graphs: true,
            side: true,
            prefetch: true,
            engram_aio: true,
            rdma_devices: None,
            rdma_kernels: None,
            rdma_gid: DEFAULT_GID_INDEX,
            neighbor_rdma: false,
            two_hop: false,
            replay_floor: false,
            idx_split: None,
            waves: false,
            parity_gu: false,
            par_one: true,
            clock_ratio: DEFAULT_CLOCK_RATIO,
            l2_skip: DEFAULT_L2_SKIP,
            l2_attn_mb: DEFAULT_L2_ATTN_MB,
            l2_moe_mb: DEFAULT_L2_MOE_MB,
            l2_next_mb: DEFAULT_L2_NEXT_MB,
            l2_stretch_end_mb: DEFAULT_L2_STRETCH_END_MB,
            l2_delay_ns: DEFAULT_L2_DELAY_NS,
            l2_rate_gbps: DEFAULT_L2_RATE_GBPS,
            aot_weakest: false,
            prepared_only: false,
            prepared_dir: None,
            prepared_key: None,
            prepared_write: false,
            prepared_verify: false,
            strict_input_limits: false,
            imprint_verify: false,
            fix_k: None,
            served_k: ServedK::Off,
            draft_floor: 0,
            fill_chunks: 0,
            fill_first: 0,
            fill_many: false,
            fill_rounds: DEFAULT_FILL_ROUNDS,
            wave_admit: false,
            solo_overhead: false,
            no_copies: false,
            pass_rows: CHUNK_ROWS,
            pass_from: PASS_FROM_DEFAULT,
        }
    }
}

fn flag(get: &impl Fn(&str) -> Option<String>, name: &str) -> bool {
    get(name).is_some_and(|v| v != "0")
}

/// A flag that defaults to on when unset: `TF_DS_GRAPHS`, `TF_DS_L2_PREFETCH` (the served Zig stack runs both on).
fn flag_default_on(get: &impl Fn(&str) -> Option<String>, name: &str) -> bool {
    get(name).is_none_or(|v| v != "0")
}

fn path(value: Option<String>) -> Option<PathBuf> {
    value.map(PathBuf::from)
}

fn non_empty(value: Option<String>) -> Option<String> {
    value.filter(|s| !s.is_empty())
}

/// `TF_DS_ROUND_MS`: comma-separated f64s with spaces trimmed.
fn parse_ms(text: &str) -> Result<Vec<f64>, EngineConfigError> {
    let mut out = Vec::new();
    for part in text.split(',') {
        let part = part.trim_matches(' ');
        out.push(part.parse::<f64>().map_err(|_| EngineConfigError::BadRoundMs)?);
    }
    if out.is_empty() {
        return Err(EngineConfigError::BadRoundMs);
    }
    Ok(out)
}

/// `TF_DS_PASS_ROWS`: a multiple of the resume grid, at most the chunk rows.
fn parse_pass_rows(text: &str) -> Result<usize, EngineConfigError> {
    let n = text
        .parse::<usize>()
        .map_err(|_| EngineConfigError::BadPassRows)?;
    if n == 0 || n % RESUME_ROWS != 0 || n > CHUNK_ROWS {
        return Err(EngineConfigError::BadPassRows);
    }
    Ok(n)
}

/// The `.bool` settings' words: 1/true/yes/on and 0/false/no/off, blank or unset: None.
fn parse_bool(raw: Option<&str>) -> Result<Option<bool>, EngineConfigError> {
    let Some(v) = raw else { return Ok(None) };
    match v.trim() {
        "" => Ok(None),
        "1" | "true" | "yes" | "on" => Ok(Some(true)),
        "0" | "false" | "no" | "off" => Ok(Some(false)),
        _ => Err(EngineConfigError::BadFill),
    }
}

fn parse_served_k(text: &str) -> ServedK {
    match text {
        "1" | "all" => ServedK::All,
        "solo" => ServedK::Solo,
        _ => ServedK::Off,
    }
}

fn parse_idx_split(value: Option<String>) -> Result<Option<u32>, EngineConfigError> {
    match value {
        None => Ok(None),
        Some(s) => {
            let x: u32 = s.parse().map_err(|_| EngineConfigError::BadIdxSplit)?;
            Ok((x != 0).then_some(x))
        }
    }
}

/// The process environment as an `EngineConfig` lookup (the one place that reads `std::env` for the engine).
pub fn process_env() -> impl Fn(&str) -> Option<String> {
    |name: &str| std::env::var(name).ok()
}

impl EngineConfig {
    /// The config from the process environment.
    pub fn from_process_env() -> Result<EngineConfig, EngineConfigError> {
        EngineConfig::from_env(process_env())
    }

    /// The config from an environment lookup (`|name| std::env::var(name).ok()` in production): every unset
    /// variable keeps its default, a malformed value is an error. Open-time requirements (master, rank cache, kit)
    /// and range checks live in `validate`.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<EngineConfig, EngineConfigError> {
        let mut c = EngineConfig::default();
        c.world = match get("TF_TP_WORLD") {
            Some(v) => v.parse::<u32>().map_err(|_| EngineConfigError::BadWorld)?,
            None => 2,
        };
        if c.world != 2 {
            return Err(EngineConfigError::UnsupportedWorld);
        }
        c.rank = match get("TF_TP_RANK") {
            Some(v) => v.parse::<u32>().map_err(|_| EngineConfigError::BadRank)?,
            None => 0,
        };
        if c.rank >= c.world {
            return Err(EngineConfigError::BadRank);
        }
        c.master = get("TF_TP_MASTER");
        c.port = match get("TF_TP_PORT") {
            Some(v) => v.parse::<u16>().map_err(|_| EngineConfigError::BadPort)?,
            None => DEFAULT_PORT,
        };
        c.arena_gib = match get("TF_DS_ARENA_GIB") {
            Some(v) => v.parse::<usize>().map_err(|_| EngineConfigError::BadArena)?,
            None => 0,
        };
        c.window = match get("TF_DS_WINDOW") {
            Some(v) => Some(v.parse::<usize>().map_err(|_| EngineConfigError::BadWindow)?),
            None => None,
        };
        c.rank_cache = path(get("TF_DS_RANK_CACHE"));
        c.kit = path(get("TF_DS_KIT"));
        c.engram_dir = path(get("TF_DS_ENGRAM"));
        c.token_map = path(get("TF_DS_TOKEN_MAP"));
        c.rdma_devices = non_empty(get("TF_RDMA_DEVICES"));
        c.rdma_kernels = path(get("TF_DS_RDMA_KERNELS"));
        c.rdma_gid = get("TF_RDMA_GID")
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(DEFAULT_GID_INDEX);
        c.round_rows = match get("TF_DS_ROUND_ROWS") {
            Some(v) => v.parse::<usize>().map_err(|_| EngineConfigError::BadRoundRows)?,
            None => ROUND_DEFAULT_ROWS,
        };
        c.round_ms = match get("TF_DS_ROUND_MS") {
            Some(v) => Some(parse_ms(&v)?),
            None => None,
        };
        c.streams = match get("TF_DS_STREAMS") {
            Some(v) => v.parse::<usize>().map_err(|_| EngineConfigError::BadStreams)?,
            None => MAX_STREAMS_DEFAULT,
        };
        c.graphs = flag_default_on(&get, "TF_DS_GRAPHS");
        c.side = flag_default_on(&get, "TF_DS_HC_SIDE");
        c.prefetch = flag_default_on(&get, "TF_DS_L2_PREFETCH");
        c.engram_aio = flag_default_on(&get, "TF_DS_ENGRAM_AIO");
        c.neighbor_rdma = match get("TF_DS_NEIGHBOR_RDMA").as_deref() {
            None | Some("0") => false,
            Some("1") => true,
            Some(_) => return Err(EngineConfigError::BadNeighborMode),
        };
        c.replay_floor = get("TF_DS_REPLAY_FLOOR").as_deref() == Some("1");
        c.two_hop = get("TF_DS_TWO_HOP").as_deref() == Some("1");
        c.idx_split = parse_idx_split(get("TF_DS_IDX_SPLIT"))?;
        c.waves = get("TF_DS_WAVES").as_deref() == Some("1");
        c.parity_gu = get("TF_DS_2D_GU").as_deref() == Some("parity");
        c.par_one = get("TF_DS_PAR_ONE").as_deref() != Some("0");
        c.clock_ratio = get("TF_DS_CLOCK_RATIO")
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(DEFAULT_CLOCK_RATIO);
        c.l2_skip = get("TF_DS_L2_SKIP")
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(DEFAULT_L2_SKIP);
        c.l2_attn_mb = get("TF_DS_L2_ATTN_MB")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_L2_ATTN_MB);
        c.l2_moe_mb = get("TF_DS_L2_MOE_MB")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_L2_MOE_MB);
        c.l2_next_mb = get("TF_DS_L2_NEXT_MB")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_L2_NEXT_MB);
        c.l2_stretch_end_mb = get("TF_DS_L2_STRETCH_END_MB")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_L2_STRETCH_END_MB);
        c.l2_delay_ns = get("TF_EXL3_L2_DELAY_NS")
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(DEFAULT_L2_DELAY_NS);
        c.l2_rate_gbps = get("TF_EXL3_L2_RATE_GBPS")
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(DEFAULT_L2_RATE_GBPS);
        c.aot_weakest = get("TF_AOT_WEAKEST").as_deref() == Some("1");
        c.load_direct = get("TF_LOAD_DIRECT").as_deref() != Some("0");
        c.prepared_only = parse_bool(get("TF_DSV41_PREPARED_ONLY").as_deref())?.unwrap_or(false);
        c.prepared_dir = get("TF_DSV41_PREPARED")
            .filter(|v| !v.trim().is_empty())
            .map(|v| PathBuf::from(v.trim()));
        c.prepared_key = get("TF_DSV41_PREPARED_KEY");
        c.prepared_write = parse_bool(get("TF_DSV41_PREPARED_WRITE").as_deref())?.unwrap_or(false);
        c.prepared_verify = parse_bool(get("TF_DSV41_PREPARED_VERIFY").as_deref())?.unwrap_or(false);
        c.strict_input_limits = get("TENSORFOLD_HTTP_STRICT_INPUT_LIMITS").as_deref() == Some("1");
        c.imprint_verify = get("TF_IMPRINT_VERIFY")
            .is_some_and(|v| v.as_bytes().first().copied() == Some(b'1'));
        c.fix_k = match get("TF_DS_FIX_K") {
            Some(v) => Some(v.parse::<usize>().map_err(|_| EngineConfigError::BadFixK)?),
            None => None,
        };
        c.served_k = match get("TF_DS_SERVED_K") {
            Some(v) => parse_served_k(&v),
            None => ServedK::Off,
        };
        c.draft_floor = match get("TF_DS_DRAFT_FLOOR") {
            Some(v) => v.parse::<u32>().map_err(|_| EngineConfigError::BadDraftFloor)?,
            None => 0,
        };
        c.fill_chunks = match get("TF_FILL_CHUNKS") {
            Some(v) => v.parse::<usize>().map_err(|_| EngineConfigError::BadFill)?,
            None => 0,
        };
        c.fill_first = match get("TF_FILL_FIRST") {
            Some(v) => v.parse::<usize>().map_err(|_| EngineConfigError::BadFill)?,
            None => 0,
        };
        c.fill_many = flag(&get, "TF_FILL_MANY");
        c.fill_rounds = match get("TF_FILL_ROUNDS") {
            Some(v) => v.parse::<u32>().map_err(|_| EngineConfigError::BadFill)?,
            None => DEFAULT_FILL_ROUNDS,
        };
        c.wave_admit = flag(&get, "TF_DS_WAVE_ADMIT");
        c.solo_overhead = flag(&get, "TF_DS_SOLO_OVERHEAD");
        c.no_copies = flag(&get, "TF_DS_NO_COPIES");
        c.pass_rows = match get("TF_DS_PASS_ROWS") {
            Some(v) => parse_pass_rows(&v)?,
            None => CHUNK_ROWS,
        };
        c.pass_from = match get("TF_DS_PASS_FROM") {
            Some(v) => v.parse::<usize>().map_err(|_| EngineConfigError::BadPassRows)?,
            None => PASS_FROM_DEFAULT,
        };
        Ok(c)
    }

    /// The effective pool window: `TF_DS_WINDOW`, else the context.
    pub fn window_or_context(&self) -> usize {
        self.window.unwrap_or(self.context)
    }

    /// The four L2 prefetch fork sizes (attn, moe, next, stretch end), MiB.
    pub fn l2_mb(&self) -> [u64; 4] {
        [self.l2_attn_mb, self.l2_moe_mb, self.l2_next_mb, self.l2_stretch_end_mb]
    }

    /// Range and open-time checks, in the order the open path reports them.
    pub fn validate(&self) -> Result<(), EngineConfigError> {
        if self.world != 2 {
            return Err(EngineConfigError::UnsupportedWorld);
        }
        if self.rank >= self.world {
            return Err(EngineConfigError::BadRank);
        }
        if self.master.is_none() {
            return Err(EngineConfigError::NoMaster);
        }
        if self.port == 0 {
            return Err(EngineConfigError::BadPort);
        }
        if self.window_or_context() < self.context {
            return Err(EngineConfigError::BadWindow);
        }
        if self.rank_cache.is_none() {
            return Err(EngineConfigError::NoRankCache);
        }
        if self.kit.is_none() {
            return Err(EngineConfigError::NoKit);
        }
        if self.streams == 0 || self.streams > MAX_STREAMS {
            return Err(EngineConfigError::BadStreams);
        }
        if let Some(ms) = &self.round_ms {
            if ms.is_empty() {
                return Err(EngineConfigError::BadRoundMs);
            }
        }
        if self.round_rows < ROUND_DEFAULT_ROWS || self.round_rows > ROUND_MAX_ROWS {
            return Err(EngineConfigError::BadRoundRows);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |name: &str| map.get(name).cloned()
    }

    #[test]
    fn defaults_match_the_unset_environment() {
        let c = EngineConfig::from_env(env(&[])).unwrap();
        assert_eq!(c, EngineConfig::default());
        assert_eq!(c.world, 2);
        assert_eq!(c.port, DEFAULT_PORT);
        assert_eq!(c.context, DEFAULT_CONTEXT);
        assert_eq!(c.round_rows, 16);
        assert_eq!(c.streams, 4);
        assert!(c.par_one);
        assert!(c.load_direct);
        assert_eq!(c.l2_mb(), [16, 8, 16, 4]);
        assert_eq!(c.rdma_gid, 5);
        assert_eq!(c.pass_rows, CHUNK_ROWS);
        assert_eq!(c.pass_from, PASS_FROM_DEFAULT);
        // Not openable without the storage and link settings.
        assert_eq!(c.validate(), Err(EngineConfigError::NoMaster));
    }

    #[test]
    fn env_overrides_every_group() {
        let c = EngineConfig::from_env(env(&[
            ("TF_TP_MASTER", "10.1.2.3"),
            ("TF_TP_PORT", "1234"),
            ("TF_TP_WORLD", "2"),
            ("TF_TP_RANK", "1"),
            ("TF_DS_RANK_CACHE", "/cache"),
            ("TF_DS_KIT", "/kit"),
            ("TF_DS_ARENA_GIB", "2"),
            ("TF_DS_WINDOW", "16384"),
            ("TF_DS_ENGRAM", "/engram"),
            ("TF_DS_TOKEN_MAP", "/map"),
            ("TF_RDMA_DEVICES", ""),
            ("TF_DS_RDMA_KERNELS", "/rdma"),
            ("TF_DS_GRAPHS", "1"),
            ("TF_DS_HC_SIDE", "0"),
            ("TF_DS_L2_PREFETCH", "yes"),
            ("TF_DS_ENGRAM_AIO", "1"),
            ("TF_DS_ROUND_ROWS", "48"),
            ("TF_DS_ROUND_MS", "1.5, 2"),
            ("TF_DS_STREAMS", "16"),
            ("TF_DS_FIX_K", "3"),
            ("TF_DS_SERVED_K", "solo"),
            ("TF_FILL_CHUNKS", "2"),
            ("TF_FILL_FIRST", "5"),
            ("TF_FILL_MANY", "1"),
            ("TF_FILL_ROUNDS", "7"),
            ("TF_DS_SOLO_OVERHEAD", "1"),
            ("TF_DS_NO_COPIES", "1"),
            ("TF_DS_PASS_ROWS", "2048"),
            ("TF_DS_PASS_FROM", "16384"),
            ("TF_DS_WAVES", "1"),
            ("TF_DS_2D_GU", "parity"),
            ("TF_DS_PAR_ONE", "0"),
            ("TF_DS_REPLAY_FLOOR", "1"),
            ("TF_DS_TWO_HOP", "1"),
            ("TF_DS_IDX_SPLIT", "1"),
            ("TF_DS_L2_SKIP", "3"),
            ("TF_DS_L2_ATTN_MB", "8"),
            ("TF_EXL3_L2_DELAY_NS", "100"),
            ("TF_EXL3_L2_RATE_GBPS", "50.5"),
            ("TF_AOT_WEAKEST", "1"),
            ("TF_LOAD_DIRECT", "0"),
            ("TF_RDMA_GID", "7"),
            ("TF_DSV41_PREPARED_ONLY", "1"),
            ("TF_DSV41_PREPARED", "/prep"),
            ("TF_DSV41_PREPARED_KEY", "abc"),
            ("TENSORFOLD_HTTP_STRICT_INPUT_LIMITS", "1"),
            ("TF_IMPRINT_VERIFY", "1"),
            ("TF_DS_CLOCK_RATIO", "4"),
        ]))
        .unwrap();
        assert_eq!(c.world, 2);
        assert_eq!(c.rank, 1);
        assert_eq!(c.master.as_deref(), Some("10.1.2.3"));
        assert_eq!(c.port, 1234);
        assert_eq!(c.rank_cache.as_deref(), Some(std::path::Path::new("/cache")));
        assert_eq!(c.kit.as_deref(), Some(std::path::Path::new("/kit")));
        assert_eq!(c.engram_dir.as_deref(), Some(std::path::Path::new("/engram")));
        assert_eq!(c.token_map.as_deref(), Some(std::path::Path::new("/map")));
        assert_eq!(c.rdma_devices, None);
        assert_eq!(c.rdma_kernels.as_deref(), Some(std::path::Path::new("/rdma")));
        assert!(c.graphs);
        assert!(!c.side);
        assert!(c.prefetch);
        assert!(c.engram_aio);
        assert_eq!(c.arena_gib, 2);
        assert_eq!(c.window, Some(16384));
        assert_eq!(c.round_rows, 48);
        assert_eq!(c.round_ms, Some(vec![1.5, 2.0]));
        assert_eq!(c.streams, 16);
        assert_eq!(c.fix_k, Some(3));
        assert_eq!(c.served_k, ServedK::Solo);
        assert_eq!(c.fill_chunks, 2);
        assert_eq!(c.fill_first, 5);
        assert!(c.fill_many);
        assert_eq!(c.fill_rounds, 7);
        assert!(c.solo_overhead);
        assert!(c.no_copies);
        assert_eq!(c.pass_rows, 2048);
        assert_eq!(c.pass_from, 16384);
        assert!(c.waves);
        assert!(c.parity_gu);
        assert!(!c.par_one);
        assert!(c.replay_floor);
        assert!(c.two_hop);
        assert_eq!(c.idx_split, Some(1));
        assert_eq!(c.l2_skip, 3);
        assert_eq!(c.l2_mb(), [8, 8, 16, 4]);
        assert_eq!(c.l2_delay_ns, 100);
        assert_eq!(c.l2_rate_gbps, 50.5);
        assert!(c.aot_weakest);
        assert!(!c.load_direct);
        assert_eq!(c.rdma_gid, 7);
        assert!(c.prepared_only);
        assert_eq!(c.prepared_dir.as_deref(), Some(std::path::Path::new("/prep")));
        assert_eq!(c.prepared_key.as_deref(), Some("abc"));
        assert!(!c.prepared_write);
        assert!(!c.prepared_verify);
        assert!(c.strict_input_limits);
        assert!(c.imprint_verify);
        assert_eq!(c.clock_ratio, 4);
        let mut c = c;
        c.context = 8192;
        c.validate().unwrap();
    }

    #[test]
    fn prepared_switches_parse_like_the_zig_bools() {
        let c = EngineConfig::from_env(env(&[
            ("TF_DSV41_PREPARED_ONLY", "true"),
            ("TF_DSV41_PREPARED_WRITE", "yes"),
            ("TF_DSV41_PREPARED_VERIFY", "off"),
        ]))
        .unwrap();
        assert!(c.prepared_only);
        assert!(c.prepared_write);
        assert!(!c.prepared_verify);
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_DSV41_PREPARED_ONLY", "2")])).unwrap_err(),
            EngineConfigError::BadFill
        );
    }

    #[test]
    fn malformed_values_are_refused() {
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_TP_WORLD", "3")])).unwrap_err(),
            EngineConfigError::UnsupportedWorld
        );
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_TP_WORLD", "4")])).unwrap_err(),
            EngineConfigError::UnsupportedWorld
        );
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_TP_WORLD", "x")])).unwrap_err(),
            EngineConfigError::BadWorld
        );
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_TP_WORLD", "2"), ("TF_TP_RANK", "2")])).unwrap_err(),
            EngineConfigError::BadRank
        );
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_TP_RANK", "x")])).unwrap_err(),
            EngineConfigError::BadRank
        );
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_TP_PORT", "70000")])).unwrap_err(),
            EngineConfigError::BadPort
        );
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_DS_ROUND_MS", "x")])).unwrap_err(),
            EngineConfigError::BadRoundMs
        );
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_DS_PASS_ROWS", "3000")])).unwrap_err(),
            EngineConfigError::BadPassRows
        );
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_FILL_CHUNKS", "x")])).unwrap_err(),
            EngineConfigError::BadFill
        );
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_DS_NEIGHBOR_RDMA", "yes")])).unwrap_err(),
            EngineConfigError::BadNeighborMode
        );
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_DS_IDX_SPLIT", "x")])).unwrap_err(),
            EngineConfigError::BadIdxSplit
        );
        assert_eq!(
            EngineConfig::from_env(env(&[("TF_DS_FIX_K", "x")])).unwrap_err(),
            EngineConfigError::BadFixK
        );
    }

    #[test]
    fn validate_checks_the_open_time_ranges() {
        let mut c = EngineConfig::default();
        assert_eq!(c.validate(), Err(EngineConfigError::NoMaster));
        c.master = Some("192.0.2.7".into());
        assert_eq!(c.validate(), Err(EngineConfigError::NoRankCache));
        c.rank_cache = Some("/cache".into());
        assert_eq!(c.validate(), Err(EngineConfigError::NoKit));
        c.kit = Some("/kit".into());
        c.validate().unwrap();

        c.context = 8192;
        c.window = Some(4096);
        assert_eq!(c.validate(), Err(EngineConfigError::BadWindow));
        c.window = None;
        c.validate().unwrap();

        c.streams = 0;
        assert_eq!(c.validate(), Err(EngineConfigError::BadStreams));
        c.streams = 33;
        assert_eq!(c.validate(), Err(EngineConfigError::BadStreams));
        c.streams = 4;

        c.round_rows = 5;
        assert_eq!(c.validate(), Err(EngineConfigError::BadRoundRows));
        c.round_rows = 100;
        assert_eq!(c.validate(), Err(EngineConfigError::BadRoundRows));
        c.round_rows = 16;

        c.port = 0;
        assert_eq!(c.validate(), Err(EngineConfigError::BadPort));
        c.port = 1;
        c.rank = 2;
        assert_eq!(c.validate(), Err(EngineConfigError::BadRank));
        c.rank = 0;
        c.world = 3;
        assert_eq!(c.validate(), Err(EngineConfigError::UnsupportedWorld));
        c.world = 4;
        assert_eq!(c.validate(), Err(EngineConfigError::UnsupportedWorld));
    }

    #[test]
    fn config_round_trips_through_serde_json() {
        let c = EngineConfig::from_env(env(&[
            ("TF_TP_MASTER", "10.0.0.1"),
            ("TF_DS_RANK_CACHE", "/cache"),
            ("TF_DS_KIT", "/kit"),
            ("TF_DS_WAVES", "1"),
        ]))
        .unwrap();
        let text = serde_json::to_string(&c).unwrap();
        let back: EngineConfig = serde_json::from_str(&text).unwrap();
        assert_eq!(back, c);
        let empty: EngineConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, EngineConfig::default());
    }
}
