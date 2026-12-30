//! More lanes for one stream: continuations of its context found by suffix match, grafted onto the head's chain.
use std::cmp::Ordering;

/// One proposed continuation of the pending token, the planner's trust in it, and whether Recall's record gave it.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub tokens: Vec<u32>,
    pub weight: f64,
    pub recalled: bool,
}

impl Proposal {
    pub fn new(tokens: Vec<u32>, weight: f64) -> Self {
        Self { tokens, weight, recalled: false }
    }
}

/// Host drafts after a window's held drafts: each one's token, parent draft (-1: the pending row) and Recall's mark.
#[derive(Clone, Debug, PartialEq)]
pub struct Branches {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub recalled: Vec<bool>,
}

/// Distinct continuations of the context's last n tokens (n from `longest` down to `shortest`), most recent match first.
pub fn suffix_candidates(
    context: &[u32],
    longest: usize,
    shortest: usize,
    span: usize,
    most: usize,
) -> Vec<Proposal> {
    let mut out: Vec<Proposal> = Vec::new();
    if context.len() < shortest + 1 || shortest == 0 {
        return out;
    }
    let mut n = longest.min(context.len() - 1);
    while n >= shortest && out.len() < most {
        let tail = &context[context.len() - n..];
        let mut i = context.len() - n;
        while i > 0 && out.len() < most {
            i -= 1;
            if context[i..i + n] != *tail {
                continue;
            }
            let next = &context[i + n..(i + n + span).min(context.len())];
            if seen(&out, next) {
                continue;
            }
            out.push(Proposal::new(next.to_vec(), n as f64));
        }
        n -= 1;
    }
    out
}

fn seen(have: &[Proposal], next: &[u32]) -> bool {
    for p in have {
        if p.tokens.as_slice() == next {
            return true;
        }
    }
    false
}

/// The head's chain the branches graft onto: its drafts (level by level) and the head's other best tokens at each level.
#[derive(Clone, Debug, Default)]
pub struct Trunk {
    pub tokens: Vec<u32>,
    pub others: Vec<[u32; 3]>,
}

/// Proposals grafted onto the trunk, heaviest first, leaving it past its end or at a token the head ranked there.
pub fn graft(trunk: &Trunk, proposals: &[Proposal], budget: usize) -> Branches {
    let mut tokens: Vec<u32> = Vec::new();
    let mut parents: Vec<i32> = Vec::new();
    let mut recalled: Vec<bool> = Vec::new();
    let mut order: Vec<usize> = (0..proposals.len()).collect();
    order.sort_by(|&a, &b| {
        if proposals[a].weight > proposals[b].weight {
            Ordering::Less
        } else if proposals[a].weight < proposals[b].weight {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    });
    let first = trunk.tokens.len();
    for pi in order {
        let mut at: i32 = -1;
        let mut on_trunk = true;
        for (level, &t) in proposals[pi].tokens.iter().enumerate() {
            if on_trunk && level < first && trunk.tokens[level] == t {
                at = level as i32;
                continue;
            }
            if let Some(d) = child(&tokens, &parents, first, at, t) {
                at = d;
                on_trunk = false;
                continue;
            }
            if on_trunk && level < first && !ranked(trunk, level, t) {
                break;
            }
            if tokens.len() == budget {
                break;
            }
            tokens.push(t);
            parents.push(at);
            recalled.push(proposals[pi].recalled);
            at = (first + tokens.len() - 1) as i32;
            on_trunk = false;
        }
    }
    Branches { tokens, parents, recalled }
}

/// The stream's own candidates, then Recall's that no own candidate equals: own context wins ties (graft sorts stably).
pub fn merge(mut own: Vec<Proposal>, recalled: &[Proposal]) -> Vec<Proposal> {
    if recalled.is_empty() {
        return own;
    }
    let own_len = own.len();
    for r in recalled {
        if seen(&own[..own_len], &r.tokens) {
            continue;
        }
        own.push(r.clone());
    }
    own
}

fn ranked(trunk: &Trunk, level: usize, t: u32) -> bool {
    if level >= trunk.others.len() {
        return false;
    }
    trunk.others[level].contains(&t)
}

/// The draft under `parent` already carrying `token`, if the trie has one.
fn child(tokens: &[u32], parents: &[i32], first: usize, parent: i32, token: u32) -> Option<i32> {
    for k in 0..tokens.len() {
        if parents[k] == parent && tokens[k] == token {
            return Some((first + k) as i32);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_candidates_find_what_followed_earlier_occurrences_longest_match_first() {
        let ctx = [1u32, 2, 3, 9, 8, 1, 2, 3, 7, 6, 2, 3];
        let got = suffix_candidates(&ctx, 4, 2, 3, 8);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].tokens, [7, 6, 2]);
        assert_eq!(got[1].tokens, [9, 8, 1]);
    }

    #[test]
    fn graft_without_a_trunk_keeps_shared_prefixes_once_and_respects_the_budget() {
        let ps = [
            Proposal::new(vec![5, 6, 7], 3.0),
            Proposal::new(vec![5, 6, 9], 2.0),
            Proposal::new(vec![4], 1.0),
        ];
        let b = graft(&Trunk::default(), &ps, 8);
        assert_eq!(b.tokens, [5, 6, 7, 9, 4]);
        assert_eq!(b.parents, [-1, 0, 1, 1, -1]);
        let small = graft(&Trunk::default(), &ps, 3);
        assert_eq!(small.tokens, [5, 6, 7]);
    }

    #[test]
    fn graft_extends_the_heads_chain_and_leaves_it_only_at_the_heads_own_ranked_tokens() {
        let trunk = Trunk {
            tokens: vec![5, 6],
            others: vec![[9, 10, 11], [12, 13, 14]],
        };
        let ps = [
            Proposal::new(vec![5, 6, 7, 8], 4.0), // agrees with the chain, then extends it
            Proposal::new(vec![5, 12, 3], 3.0),   // leaves at level 1 for the head's second choice
            Proposal::new(vec![9, 4], 2.0),       // leaves at level 0 for the head's second choice
            Proposal::new(vec![7, 1], 1.0),       // a token the head did not rank: dropped
        ];
        let b = graft(&trunk, &ps, 16);
        assert_eq!(b.tokens, [7, 8, 12, 3, 9, 4]);
        assert_eq!(b.parents, [1, 2, 0, 4, -1, 6]);
    }
}
