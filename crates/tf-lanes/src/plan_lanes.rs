//! A lone stream's lanes each round: the head tree, or the head's chain with grafted copies, that lands the most
//! tokens a round time.

use crate::shape::{self, Odds, Shape};
use crate::table::Table;

/// Lane counts the planner weighs for a head tree (each at most the cap).
pub const SIZES: [u32; 10] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];

/// The pick that keeps the head's chain and grafts copies onto it.
pub const CHAIN_GRAFTS: usize = SIZES.len();

/// A stream's graft prospects this round: rows its suffix matches would graft, and the share of grafted rows it keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Grafts {
    pub rows: u32,
    pub hit: f64,
}

/// A pick's measured round times beyond its table price: the last few, their median the pick's own correction.
#[derive(Clone, Copy, Debug)]
pub struct Measured {
    pub ms: [f64; 9],
    pub n: usize,
}

impl Default for Measured {
    fn default() -> Self {
        Measured { ms: [0.0; 9], n: 0 }
    }
}

impl Measured {
    pub fn add(&mut self, x: f64) {
        self.ms[self.n % self.ms.len()] = x;
        self.n += 1;
    }

    pub fn median(&self) -> f64 {
        let k = self.n.min(self.ms.len());
        if k == 0 {
            return 0.0;
        }
        let mut xs = self.ms;
        xs[..k].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if k % 2 == 1 {
            xs[k / 2]
        } else {
            (xs[k / 2 - 1] + xs[k / 2]) / 2.0
        }
    }
}

/// A pick's own correction: the median of its measured times (none measured: 0).
pub fn own(c: Costs, choice: usize) -> f64 {
    match c.measured {
        None => 0.0,
        Some(m) => m[choice].median(),
    }
}

/// A round's price: the window by rows, a head level, and the stream's time beyond both (chains and trees apart).
#[derive(Clone, Copy)]
pub struct Costs<'a> {
    pub window: &'a Table,
    pub head_ms: f64,
    pub over_ms: f64,
    pub tree_over_ms: Option<f64>,
    /// Each pick's own correction (none measured: the table's price).
    pub measured: Option<&'a [Measured; SIZES.len() + 1]>,
}

impl Costs<'_> {
    pub fn round(&self, rows: usize, steps: usize) -> Option<f64> {
        let w = self.window.get(rows as i64)?;
        Some(w + self.head_ms * steps as f64 + self.over_ms)
    }

    pub fn tree_round(&self, rows: usize, steps: usize) -> Option<f64> {
        let w = self.window.get(rows as i64)?;
        Some(w + self.head_ms * steps as f64 + self.tree_over_ms.unwrap_or(self.over_ms))
    }
}

/// A shape's levels: its deepest lane's depth + 1 (0 for no lanes).
fn levels(s: &Shape) -> usize {
    let mut most = 0usize;
    for &d in &s.depths {
        most = most.max(d as usize);
    }
    if s.depths.is_empty() {
        0
    } else {
        most + 1
    }
}

/// The head's chain of `depth` drafts: tokens it is expected to land (the bonus token not counted).
fn chain_expected(o: Odds, depth: usize) -> f64 {
    let mut total = 0.0;
    let mut reach = 1.0;
    for d in 0..depth {
        reach *= o.chance(d.min(shape::MAX_DEPTH - 1), 0);
        total += reach;
    }
    total
}

/// A pick's table price (the window, its head levels, the stream's time beyond them), for measuring its own
/// correction.
pub fn table_price(c: Costs, p: &Pick) -> Option<f64> {
    if let Some(t) = &p.tree {
        if t.is_chain() {
            c.round(1 + t.parents.len(), levels(t))
        } else {
            c.tree_round(1 + t.parents.len(), levels(t))
        }
    } else {
        c.round(1 + p.depth as usize + p.grafts as usize, p.depth as usize)
    }
}

/// The pick that keeps the head's chain and grafts copies onto it.
#[derive(Clone, Debug, Default)]
pub struct Pick {
    /// An index into [`SIZES`], or [`CHAIN_GRAFTS`].
    pub choice: usize,
    /// The head tree to draft.
    pub tree: Option<Shape>,
    /// The head's chain depth (chain_grafts).
    pub depth: u32,
    /// Grafted rows the round's window keeps.
    pub grafts: u32,
    /// Tokens the round is expected to land, the bonus token included.
    pub expected: f64,
}

/// The most expected tokens a round time: a head tree of each size to `cap` lanes, or the 1-4 draft chain with
/// grafts.
pub fn pick(
    o: Odds,
    c: Costs,
    cap: u32,
    depth_cap: usize,
    grafts: Option<Grafts>,
    wider: bool,
) -> Pick {
    let mut best = Pick {
        choice: 0,
        tree: None,
        depth: 0,
        grafts: 0,
        expected: 0.0,
    };
    let mut best_rate = -1.0f64;
    for (i, &n) in SIZES.iter().enumerate() {
        if n > cap {
            break;
        }
        let t = shape::best(o, n as usize, depth_cap);
        let priced = if t.is_chain() {
            c.round(1 + t.parents.len(), levels(&t))
        } else {
            c.tree_round(1 + t.parents.len(), levels(&t))
        };
        let Some(price) = priced else {
            continue;
        };
        let cost = price + own(c, i);
        let rate = (1.0 + t.expected) / cost;
        if rate > best_rate {
            best = Pick {
                choice: i,
                expected: 1.0 + t.expected,
                tree: Some(t),
                depth: 0,
                grafts: 0,
            };
            best_rate = rate;
        }
    }
    if let Some(g) = grafts {
        if g.rows > 0 {
            for d in 1..(4.min(cap as usize) + 1) {
                let rows: u32 = g.rows.min(cap.saturating_sub(d as u32)) as u32;
                let Some(price) = c.round(1 + d + rows as usize, d) else {
                    continue;
                };
                let cost = price + own(c, CHAIN_GRAFTS);
                let expected = 1.0
                    + chain_expected(o, d.min(depth_cap))
                    + g.hit * rows as f64;
                if expected / cost > best_rate {
                    best = Pick {
                        choice: CHAIN_GRAFTS,
                        tree: None,
                        depth: d as u32,
                        grafts: rows,
                        expected,
                    };
                    best_rate = expected / cost;
                }
            }
        }
    }
    if wider && best.choice + 1 < SIZES.len() && SIZES[best.choice + 1] <= cap {
        let t = shape::best(o, SIZES[best.choice + 1] as usize, depth_cap);
        best = Pick {
            choice: best.choice + 1,
            expected: 1.0 + t.expected,
            tree: Some(t),
            depth: 0,
            grafts: 0,
        };
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cheap_wide_window_picks_the_widest_tree_a_costly_one_a_short_chain() {
        let mut flat = Table::new();
        let mut steep = Table::new();
        for r in 1..34i64 {
            flat.put(r, 10.0);
            steep.put(r, 5.0 + 2.0 * r as f64);
        }
        let o = shape::Odds::init([0.8, 0.1, 0.03, 0.01], 10.0);
        let wide = pick(
            o,
            Costs {
                window: &flat,
                head_ms: 0.0,
                over_ms: 0.0,
                tree_over_ms: None,
                measured: None,
            },
            32,
            16,
            None,
            false,
        );
        assert_eq!(wide.choice, SIZES.len() - 1);
        let narrow = pick(
            o,
            Costs {
                window: &steep,
                head_ms: 0.5,
                over_ms: 1.0,
                tree_over_ms: None,
                measured: None,
            },
            32,
            16,
            None,
            false,
        );
        assert!(SIZES[narrow.choice] <= 4);
    }

    #[test]
    fn a_pick_whose_own_rounds_run_past_its_table_price_loses_to_one_that_does_not() {
        let mut flat = Table::new();
        for r in 1..34i64 {
            flat.put(r, 10.0);
        }
        let o = shape::Odds::init([0.8, 0.1, 0.03, 0.01], 10.0);
        let mut measured = [Measured::default(); SIZES.len() + 1];
        for _ in 0..5 {
            measured[SIZES.len() - 1].add(30.0);
        }
        let p = pick(
            o,
            Costs {
                window: &flat,
                head_ms: 0.0,
                over_ms: 0.0,
                tree_over_ms: None,
                measured: Some(&measured),
            },
            32,
            16,
            None,
            false,
        );
        assert!(p.choice < SIZES.len() - 1);
        assert_eq!(measured[SIZES.len() - 1].median(), 30.0);
    }

    #[test]
    fn grafts_that_keep_landing_win_the_round_when_they_add_more_rows_than_the_head_would() {
        let mut costs = Table::new();
        for r in 1..34i64 {
            costs.put(r, 5.0 + 0.5 * r as f64);
        }
        let o = shape::Odds::init([0.6, 0.1, 0.03, 0.01], 10.0);
        let p = pick(
            o,
            Costs {
                window: &costs,
                head_ms: 0.5,
                over_ms: 1.0,
                tree_over_ms: None,
                measured: None,
            },
            32,
            16,
            Some(Grafts { rows: 20, hit: 0.95 }),
            false,
        );
        assert_eq!(p.choice, CHAIN_GRAFTS);
        assert!(p.grafts == 20 && p.depth >= 1);
    }
}
