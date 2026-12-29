//! A head tree's shape for a stream's lanes: which of the head's ranked tokens each lane takes, from the stream's odds.
use std::cmp::Ordering;

pub const MAX_DEPTH: usize = 16;
pub const RANKS: usize = 4;

/// How often the target took the head's rank-r token at each depth when that lane was verified (with a prior).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Odds {
    pub took: [[f64; RANKS]; MAX_DEPTH],
    pub seen: [[f64; RANKS]; MAX_DEPTH],
}

impl Default for Odds {
    fn default() -> Self {
        Self { took: [[0.0; RANKS]; MAX_DEPTH], seen: [[0.0; RANKS]; MAX_DEPTH] }
    }
}

impl Odds {
    /// Odds that start from `prior` (the chance for each rank, the same at every depth) worth `weight` lanes.
    pub fn init(prior: [f64; RANKS], weight: f64) -> Odds {
        let mut o = Odds::default();
        for d in 0..MAX_DEPTH {
            for r in 0..RANKS {
                o.took[d][r] = prior[r] * weight;
                o.seen[d][r] = weight;
            }
        }
        o
    }

    /// A verified lane at `depth` and `rank`: whether the target took it.
    pub fn observe(&mut self, depth: usize, rank: usize, took: bool) {
        if depth >= MAX_DEPTH || rank >= RANKS {
            return;
        }
        self.seen[depth][rank] += 1.0;
        if took {
            self.took[depth][rank] += 1.0;
        }
    }

    pub fn chance(&self, depth: usize, rank: usize) -> f64 {
        self.took[depth][rank] / self.seen[depth][rank]
    }
}

/// Draft lanes as a tree: each lane's parent lane (-1: the pending row), the head's rank it takes, its depth (0: first).
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub parents: Vec<i32>,
    pub ranks: Vec<u8>,
    pub depths: Vec<u8>,
    pub expected: f64, // tokens the lanes are expected to land (the bonus token not counted)
}

impl Shape {
    /// Levels the tree spans: its deepest lane's depth plus one.
    pub fn levels(&self) -> u32 {
        let mut most: u32 = 0;
        for &d in &self.depths {
            most = most.max(d as u32);
        }
        most + 1
    }

    pub fn is_chain(&self) -> bool {
        for &r in &self.ranks {
            if r != 0 {
                return false;
            }
        }
        true
    }
}

/// The odds a stream starts from: the head's chance by rank (any depth), worth a few lanes until its own come in.
pub const START_ODDS: [f64; RANKS] = [0.75, 0.08, 0.02, 0.01];
pub const START_WEIGHT: f64 = 4.0;

/// The lanes of the shape's chain (rank 0 from the pending row down), in depth order; their count.
pub fn chain_lanes(s: &Shape, out: &mut [usize]) -> usize {
    let mut n: usize = 0;
    let mut at: i32 = -1;
    while n < out.len() {
        let mut next: Option<usize> = None;
        for (i, (&p, &r)) in s.parents.iter().zip(s.ranks.iter()).enumerate() {
            if p == at && r == 0 {
                next = Some(i);
                break;
            }
        }
        let next = match next {
            Some(x) => x,
            None => return n,
        };
        out[n] = next;
        at = next as i32;
        n += 1;
    }
    n
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    parent: i32,
    depth: u8,
    rank: u8,
    reach: f64,
    value: f64,
}

/// Zig's `std.PriorityQueue` compare: `Less` means `a` is popped before `b` (higher value first).
fn compare(a: &Candidate, b: &Candidate) -> Ordering {
    b.value.partial_cmp(&a.value).unwrap_or(Ordering::Equal)
}

/// Zig's `std.PriorityQueue` (binary heap) with its exact sift-up/sift-down tie-breaking, so equal chances
/// build the same tree as the reference.
struct Queue {
    items: Vec<Candidate>,
}

impl Queue {
    fn new() -> Self {
        Queue { items: Vec::new() }
    }

    fn push(&mut self, elem: Candidate) {
        self.items.push(elem);
        self.sift_up(self.items.len() - 1);
    }

    fn sift_up(&mut self, start: usize) {
        let child = self.items[start];
        let mut child_index = start;
        while child_index > 0 {
            let parent_index = (child_index - 1) >> 1;
            let parent = self.items[parent_index];
            if compare(&child, &parent) != Ordering::Less {
                break;
            }
            self.items[child_index] = parent;
            child_index = parent_index;
        }
        self.items[child_index] = child;
    }

    fn pop(&mut self) -> Option<Candidate> {
        if self.items.is_empty() {
            return None;
        }
        let last = self.items[self.items.len() - 1];
        let item = self.items[0];
        self.items[0] = last;
        self.items.pop();
        if !self.items.is_empty() {
            self.sift_down(0);
        }
        Some(item)
    }

    fn sift_down(&mut self, target_index: usize) {
        let target = self.items[target_index];
        let mut index = target_index;
        loop {
            let Some(lesser_child) = index.checked_mul(2).and_then(|v| v.checked_add(1)) else {
                break;
            };
            if lesser_child >= self.items.len() {
                break;
            }
            let next_child = lesser_child + 1;
            let mut lesser = lesser_child;
            if next_child < self.items.len()
                && compare(&self.items[next_child], &self.items[lesser]) == Ordering::Less
            {
                lesser = next_child;
            }
            if compare(&target, &self.items[lesser]) == Ordering::Less {
                break;
            }
            self.items[index] = self.items[lesser];
            index = lesser;
        }
        self.items[index] = target;
    }
}

/// The `lanes` drafts with the most expected tokens, best first: a lane's value is its chance of being reached and taken.
pub fn best(o: Odds, lanes: usize, depth_cap: usize) -> Shape {
    let mut parents: Vec<i32> = Vec::new();
    let mut ranks: Vec<u8> = Vec::new();
    let mut depths: Vec<u8> = Vec::new();
    let mut queue = Queue::new();
    let cap = depth_cap.min(MAX_DEPTH);
    let mut expected: f64 = 0.0;
    if lanes > 0 && cap > 0 {
        queue.push(Candidate { parent: -1, depth: 0, rank: 0, reach: 1.0, value: o.chance(0, 0) });
    }
    while parents.len() < lanes {
        let c = match queue.pop() {
            Some(c) => c,
            None => break,
        };
        let lane: i32 = parents.len() as i32;
        parents.push(c.parent);
        ranks.push(c.rank);
        depths.push(c.depth);
        expected += c.value;
        if c.rank + 1 < RANKS as u8 {
            queue.push(Candidate {
                parent: c.parent,
                depth: c.depth,
                rank: c.rank + 1,
                reach: c.reach,
                value: c.reach * o.chance(c.depth as usize, (c.rank + 1) as usize),
            });
        }
        if (c.depth as usize) + 1 < cap {
            queue.push(Candidate {
                parent: lane,
                depth: c.depth + 1,
                rank: 0,
                reach: c.value,
                value: c.value * o.chance(c.depth as usize + 1, 0),
            });
        }
    }
    Shape { parents, ranks, depths, expected }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odds_that_only_the_heads_first_choice_lands_give_a_chain() {
        let s = best(Odds::init([0.7, 0.0, 0.0, 0.0], 10.0), 5, MAX_DEPTH);
        assert!(s.is_chain());
        assert_eq!(s.parents, [-1, 0, 1, 2, 3]);
        assert!((s.expected - (0.7 + 0.49 + 0.343 + 0.2401 + 0.16807)).abs() < 1e-9);
    }

    #[test]
    fn a_second_choice_joins_once_it_beats_the_chains_next_lane_and_lanes_follow_their_parents() {
        let s = best(Odds::init([0.6, 0.3, 0.0, 0.0], 10.0), 4, MAX_DEPTH);
        // values: d0r0 .6, d1r0 .36, d0r1 .3, d1r1 under the first .18, d2r0 .216, d1r0 under the second .18
        assert_eq!(s.parents, [-1, 0, -1, 1]);
        assert_eq!(s.ranks, [0, 0, 1, 0]);
        assert_eq!(s.depths, [0, 1, 0, 2]);
        for (i, &p) in s.parents.iter().enumerate() {
            assert!(p < i as i32);
        }
    }

    #[test]
    fn tied_chances_break_as_zigs_priority_queue_does() {
        let s = best(Odds::init([0.5, 0.5, 0.5, 0.5], 10.0), 8, 4);
        assert_eq!(s.parents, [-1, -1, -1, -1, 1, 2, 3, 1]);
        assert_eq!(s.ranks, [0, 1, 2, 3, 0, 0, 0, 1]);
    }

    #[test]
    fn observed_lanes_move_the_odds_from_the_prior() {
        let mut o = Odds::init([0.5, 0.1, 0.0, 0.0], 2.0);
        for _ in 0..8 {
            o.observe(0, 0, true);
        }
        o.observe(0, 1, false);
        assert!(((1.0 + 8.0) / (2.0 + 8.0) - o.chance(0, 0)).abs() < 1e-12);
        assert!((0.2 / 3.0 - o.chance(0, 1)).abs() < 1e-12);
        assert_eq!(o.chance(1, 0), 0.5);
    }
}
