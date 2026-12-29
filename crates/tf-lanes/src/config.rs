//! The round loop's constants from the model's attributes and the engine's settings (Python _family_setup).
//! Port of `ref/lanes/config.zig`.

use std::fmt;

use crate::allocate as alloc;
pub use crate::allocate::Cost;
use crate::depth::Constants;
use crate::table::Table;

/// The class default acceptance by depth (Python DraftDepth.depth_prior).
pub const DEFAULT_PRIOR: [f64; 15] = [
    0.85, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    BadMaxRows,
    BadSoloHeadOverhead,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::BadMaxRows => write!(f, "max_rows must be at least 1"),
            ConfigError::BadSoloHeadOverhead => {
                write!(f, "solo_head_overhead_ms must be finite and non-negative")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

/// What a backend reports about its loaded model: the attributes the Python engine reads at setup.
#[derive(Clone, Debug)]
pub struct Model {
    pub solo_head_overhead_ms: Option<f64>, // fixed overhead for a lone head window; null keeps the live estimate
    pub copy_proposals: bool,               // suffix-lookup copy windows; false opts a backend out
    pub exact_width: u32,                   // the widest window that reproduces one-token steps bit for bit
    pub first_copy_rows: u32,               // a lone stream's first copy window (0: the exact width)
    pub gpu_tokens: bool,                   // one-token rounds may run a step ahead (pipelined)
    pub mtp: bool,                          // a draft head is loaded
    pub speculate: bool,                    // the head can draft from a verify's rows
    pub speculate_early: bool,              // draft every row's first draft behind the verify
    pub draft_prior: Vec<f64>,              // the head's acceptance by depth until a stream has its own
    pub depth_rate: f64,                    // the newest round's weight in a depth's acceptance estimate (0: the core's)
    pub plain_guard: bool,                  // plain rounds compete with drafted depths
    pub drafts: u32,                        // head drafts a round at most
    pub window_costs: Vec<Cost>,            // forward ms by exact window width (timed at load)
    pub mtp_step_ms: f64,                   // one chained head step (timed at load)
    pub streams_exact: bool,                // shared forwards keep each stream's bits
    pub hidden_rows: bool,                  // the backend runs several streams' windows in one forward
    pub batch_rows: u32,                    // a shared forward's rows at most (0: 32)
    pub max_streams: u32,                   // a shared forward's streams at most (0: 32)
    pub shared_costs: Vec<Cost>,            // shared forwards' ms by total rows (timed at load)
    pub draft_probabilities: bool,          // the head gives each drafted node's chance of landing
    pub draft_streams: bool,                // the head drafts every stream of a shared round in one batch
    pub head_trees: bool,                   // the head drafts trees of lanes (DraftRequest.lanes) and holds them
    pub lane_costs: Vec<Cost>,              // a lone stream's window ms by rows, up to its widest tree (timed at load)
    pub lone_copies: bool,                  // a lone stream proposes copies (false: only streams in shared rounds do)
}

impl Default for Model {
    fn default() -> Self {
        Self {
            solo_head_overhead_ms: None,
            copy_proposals: true,
            exact_width: 1,
            first_copy_rows: 0,
            gpu_tokens: false,
            mtp: false,
            speculate: false,
            speculate_early: true,
            draft_prior: Vec::new(),
            depth_rate: 0.0,
            plain_guard: false,
            drafts: 1,
            window_costs: Vec::new(),
            mtp_step_ms: 0.0,
            streams_exact: true,
            hidden_rows: false,
            batch_rows: 0,
            max_streams: 0,
            shared_costs: Vec::new(),
            draft_probabilities: false,
            draft_streams: false,
            head_trees: false,
            lane_costs: Vec::new(),
            lone_copies: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub solo_head_overhead_ms: Option<f64>, // fixed overhead for a lone head window; null keeps the live estimate
    pub copy_proposals: bool,               // suffix-lookup copy windows; false opts a backend out
    pub family_width: u32,
    pub max_copy: u32,
    pub first_copy: u32,
    pub base_width: u32,
    pub family_mtp: bool,
    pub speculate_early: bool,
    pub pipelined: bool,
    pub plain_guard: bool,
    pub most_drafts: u32,
    pub family_streams: bool,
    pub batch_rows: u32,
    pub batch_streams: u32,
    pub node_probabilities: bool,
    pub fill_lanes: u32,  // rows a window may grow to with suffix-match branches (0: off; lanes/fill.zig)
    pub fill_match: u32,  // context tokens a suffix-match branch must match (shorter ones are coincidental phrases)
    pub fill_floor: f64,  // the share of grafted rows a stream must keep to go on reading its chain back every round
    pub draft_streams: bool,
    pub head_trees: bool,
    pub head_lanes: u32, // a lone stream's lanes at most, the planner picking each round's (0: the depth rule's chain)
    pub head_depth: u32, // and their depth at most
    pub own_prices: bool, // the planner prices each pick from the stream's own measured rounds (seeded from the table)
    pub depth_prior: Vec<f64>,
    pub family_costs: Table,
    pub shared_costs: Table,
    pub lane_costs: Table, // window ms by rows to 64 (lanes/plan_lanes.zig)
    pub mtp_step_ms: f64,
    pub enter_match: i64, // matching tokens a copy needs (rejects coincidental indentation)
    pub copy_rate: f64,   // a copied token's chance of landing in allocation
    pub lone_copies: bool, // Model.lone_copies
    pub k: Constants,
}

impl Config {
    pub fn init(m: Model, max_rows: u32, max_draft: u32) -> Result<Config, ConfigError> {
        if max_rows < 1 {
            return Err(ConfigError::BadMaxRows);
        }
        if let Some(cost) = m.solo_head_overhead_ms {
            if !cost.is_finite() || cost < 0.0 {
                return Err(ConfigError::BadSoloHeadOverhead);
            }
        }
        let width: u32 = std::cmp::max(1, std::cmp::min(std::cmp::max(m.exact_width, 1), max_rows));
        let max_copy = width - 1;
        let first_rows: i64 = if m.first_copy_rows != 0 {
            m.first_copy_rows as i64
        } else {
            width as i64
        };
        let first_copy: u32 =
            std::cmp::max(1, std::cmp::min(max_copy as i64, first_rows - 1)) as u32;
        let prior: &[f64] = if !m.draft_prior.is_empty() {
            &m.draft_prior
        } else {
            &DEFAULT_PRIOR
        };
        let streams = width >= 2 && m.streams_exact && m.hidden_rows;
        let batch_rows: u32 = if m.batch_rows != 0 { m.batch_rows } else { 32 };
        let mut family_costs = Table::new();
        for c in &m.window_costs {
            if c.width >= 1 && c.width <= width {
                family_costs.put(c.width as i64, c.ms);
            }
        }
        // shared forwards: window costs then timed shared rows (a later table overrides), extended to batch_rows
        let mut timed: Vec<Cost> = Vec::new();
        for table in [&m.window_costs, &m.shared_costs] {
            for c in table {
                if c.width < 1 || c.width > batch_rows {
                    continue;
                }
                if let Some(t) = timed.iter_mut().find(|t| t.width == c.width) {
                    t.ms = c.ms;
                } else {
                    timed.push(*c);
                }
            }
        }
        let depth_prior = prior.to_vec();
        let depth_rate = if m.depth_rate > 0.0 {
            m.depth_rate
        } else {
            Constants::default().depth_rate
        };
        Ok(Config {
            lone_copies: m.lone_copies,
            family_width: width,
            max_copy,
            first_copy,
            base_width: std::cmp::min(width, first_copy + 1),
            family_mtp: m.mtp && width >= 2 && m.speculate,
            speculate_early: m.speculate_early,
            pipelined: m.gpu_tokens,
            plain_guard: m.plain_guard,
            most_drafts: std::cmp::min(m.drafts, std::cmp::min(width - 1, max_draft)),
            family_streams: streams,
            batch_rows,
            batch_streams: if streams {
                if m.max_streams != 0 {
                    m.max_streams
                } else {
                    32
                }
            } else {
                1
            },
            node_probabilities: m.draft_probabilities,
            fill_lanes: 0,
            fill_match: 8,
            fill_floor: 0.35,
            draft_streams: m.draft_streams,
            head_trees: m.head_trees,
            head_lanes: 0,
            head_depth: 16,
            own_prices: true,
            depth_prior,
            family_costs,
            shared_costs: alloc::extend_costs(&timed, batch_rows),
            lane_costs: alloc::extend_costs(&m.lane_costs, 64),
            mtp_step_ms: m.mtp_step_ms,
            enter_match: 8,
            copy_rate: 0.94,
            k: Constants { depth_rate, ..Default::default() },
            solo_head_overhead_ms: m.solo_head_overhead_ms,
            copy_proposals: m.copy_proposals,
        })
    }

    pub fn deinit(&mut self) {
        self.depth_prior = Vec::new();
        self.family_costs = Table::new();
        self.shared_costs = Table::new();
        self.lane_costs = Table::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_derives_widths_like_python() {
        let mut c = Config::init(
            Model {
                exact_width: 64,
                first_copy_rows: 16,
                gpu_tokens: true,
                mtp: true,
                speculate: true,
                drafts: 4,
                hidden_rows: true,
                batch_rows: 128,
                max_streams: 64,
                ..Default::default()
            },
            64,
            63,
        )
        .unwrap();
        assert_eq!(c.first_copy, 15);
        assert_eq!(c.base_width, 16);
        assert_eq!(c.most_drafts, 4);
        assert!(c.family_mtp && c.family_streams);
        assert_eq!(c.k.depth_rate, 0.15);
        c.deinit();
        let mut steady = Config::init(
            Model {
                exact_width: 16,
                mtp: true,
                speculate: true,
                drafts: 4,
                depth_rate: 0.08,
                ..Default::default()
            },
            16,
            15,
        )
        .unwrap();
        assert_eq!(steady.k.depth_rate, 0.08);
        steady.deinit();
    }

    #[test]
    fn solo_allowance_is_opt_in_and_preserved_by_setup() {
        let mut original = Config::init(Model::default(), 8, 7).unwrap();
        assert_eq!(original.solo_head_overhead_ms, None);
        original.deinit();
        let mut selected = Config::init(
            Model { solo_head_overhead_ms: Some(3.5), ..Default::default() },
            8,
            7,
        )
        .unwrap();
        assert_eq!(selected.solo_head_overhead_ms, Some(3.5));
        selected.deinit();
    }

    #[test]
    fn solo_allowance_rejects_invalid_costs_before_allocating() {
        for cost in [-1.0f64, f64::INFINITY, f64::NAN] {
            let result = Config::init(
                Model { solo_head_overhead_ms: Some(cost), ..Default::default() },
                8,
                7,
            );
            assert!(matches!(result, Err(ConfigError::BadSoloHeadOverhead)));
        }
    }

    #[test]
    fn copy_windows_stay_on_unless_a_backend_opts_out() {
        let mut original = Config::init(Model::default(), 8, 7).unwrap();
        assert!(original.copy_proposals);
        original.deinit();
        let mut off = Config::init(
            Model { copy_proposals: false, ..Default::default() },
            8,
            7,
        )
        .unwrap();
        assert!(!off.copy_proposals);
        off.deinit();
    }
}
