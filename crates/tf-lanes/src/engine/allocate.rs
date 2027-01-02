//! Shared rows by landing probability and forward costs between timed widths (Python allocate.py, extend_costs).
//! Port of `ref/lanes/allocate.zig`.

use crate::table::Table;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost {
    pub width: u32,
    pub ms: f64,
}

/// Draft prefixes per stream with the most expected tokens a ms; fixed rows always run.
pub fn allocate(
    fixed: &[u32],
    probs: &[Vec<f64>],
    costs: &Table,
    overhead_ms: f64,
    max_rows: u64,
) -> Vec<u32> {
    allocate_drafts(fixed, probs, costs, overhead_ms, max_rows, HeadCost::default())
}

/// What drafting the counted nodes costs: a head step each, or the deepest stream's steps when one batch drafts all.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeadCost {
    pub step_ms: f64,
    pub batched: bool,
}

/// allocate, each count also priced by the head steps that draft it.
pub fn allocate_drafts(
    fixed: &[u32],
    probs: &[Vec<f64>],
    costs: &Table,
    overhead_ms: f64,
    max_rows: u64,
    head: HeadCost,
) -> Vec<u32> {
    let mut counts = vec![0u32; probs.len()];
    let mut best_counts = vec![0u32; probs.len()];
    let mut rows: u64 = 0;
    for &f in fixed {
        rows += f as u64;
    }
    let mut expected: f64 = rows as f64;
    let mut drafts: u64 = 0;
    let mut deepest: u32 = 0;
    let timed = !costs.empty();
    let mut best = rate(costs, timed, rows, expected, overhead_ms);
    while rows < max_rows {
        // the likeliest next node, ties to the lowest stream (Python's heapq of (-p, stream))
        let mut pick: Option<usize> = None;
        let mut pick_p: f64 = 0.0;
        for (s, p) in probs.iter().enumerate() {
            if counts[s] as usize >= p.len() {
                continue;
            }
            let v = p[counts[s] as usize];
            if pick.is_none() || v > pick_p {
                pick = Some(s);
                pick_p = v;
            }
        }
        let s = match pick {
            Some(s) => s,
            None => break,
        };
        counts[s] += 1;
        rows += 1;
        drafts += 1;
        deepest = deepest.max(counts[s]);
        expected += pick_p;
        let steps: f64 = if head.batched { deepest as f64 } else { drafts as f64 };
        let now = rate(
            costs,
            timed,
            rows,
            expected,
            overhead_ms + head.step_ms * steps,
        );
        if now > best {
            best = now;
            best_counts.copy_from_slice(&counts);
        }
    }
    best_counts
}

fn rate(costs: &Table, timed: bool, total: u64, expected: f64, overhead_ms: f64) -> f64 {
    let mut cost: f64 = 1.0;
    if timed {
        cost = match costs.get(total as i64) {
            Some(v) => v,
            None => return -1.0,
        };
    }
    expected / (cost + overhead_ms)
}

/// A chain's nodes' chances from per-depth acceptance (the j-th lands if every earlier one did).
pub fn chain_probabilities(rates: &[f64], count: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; count];
    let mut reach: f64 = 1.0;
    for (j, o) in out.iter_mut().enumerate() {
        reach *= if j < rates.len() {
            rates[j]
        } else {
            rates[rates.len() - 1]
        };
        *o = reach;
    }
    out
}

/// Costs for 1..rows: timed widths as measured, interpolated between them, the widest's ms a row past it.
pub fn extend_costs(costs: &[Cost], rows: u32) -> Table {
    let mut out = Table::new();
    if costs.is_empty() {
        return out;
    }
    let mut measured = costs.to_vec();
    measured.sort_by(|a, b| a.width.cmp(&b.width));
    let widest = measured[measured.len() - 1];
    let mut total: u32 = 1;
    while total <= rows {
        let value: f64 = if let Some(ms) = find(&measured, total) {
            ms
        } else if total > widest.width {
            widest.ms * total as f64 / widest.width as f64
        } else {
            let above = measured
                .iter()
                .copied()
                .find(|c| c.width > total)
                .expect("a wider measured cost");
            let below = measured.iter().copied().filter(|c| c.width < total).last();
            if let Some(b) = below {
                let span: f64 = (above.width - b.width) as f64;
                b.ms + (above.ms - b.ms) * (total - b.width) as f64 / span
            } else {
                above.ms
            }
        };
        out.put(total as i64, value);
        total += 1;
    }
    out
}

fn find(costs: &[Cost], width: u32) -> Option<f64> {
    costs.iter().find(|c| c.width == width).map(|c| c.ms)
}

/// A shared round's floor (basalt's batch_confident_shares): every stream keeps at least `floor`
/// drafts, capped by the drafts it holds. A lone stream keeps the allocator's own choice.
pub fn apply_floor(counts: &mut [u32], caps: &[usize], floor: u32) {
    if floor == 0 || counts.len() < 2 {
        return;
    }
    for (i, c) in counts.iter_mut().enumerate() {
        let cap = caps.get(i).copied().unwrap_or(0) as u32;
        if cap > 0 {
            *c = (*c).max(floor.min(cap));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_takes_the_widest_round_when_no_cost_is_timed() {
        let empty = Table::new();
        let probs = vec![vec![0.9, 0.5], vec![0.8]];
        let counts = allocate(&[1, 1], &probs, &empty, 0.0, 8);
        assert_eq!(counts, vec![2, 1]);
    }

    #[test]
    fn apply_floor_gives_every_stream_of_a_shared_round_at_least_the_floor() {
        let mut counts = vec![0u32, 1, 3];
        apply_floor(&mut counts, &[4, 4, 4], 2);
        assert_eq!(counts, vec![2, 2, 3]);
        // capped by the drafts a stream holds
        let mut counts = vec![0u32, 0];
        apply_floor(&mut counts, &[1, 0], 2);
        assert_eq!(counts, vec![1, 0]);
        // a lone stream keeps the allocator's choice
        let mut counts = vec![0u32];
        apply_floor(&mut counts, &[4], 2);
        assert_eq!(counts, vec![0]);
        // floor 0 is a no-op
        let mut counts = vec![0u32, 0];
        apply_floor(&mut counts, &[4, 4], 0);
        assert_eq!(counts, vec![0, 0]);
    }

    #[test]
    fn extend_costs_interpolates_and_extrapolates() {
        let t = extend_costs(
            &[
                Cost { width: 4, ms: 8.0 },
                Cost { width: 2, ms: 4.0 },
            ],
            6,
        );
        assert_eq!(t.get(1), Some(4.0));
        assert_eq!(t.get(3), Some(6.0));
        assert_eq!(t.get(6), Some(12.0));
    }
}
