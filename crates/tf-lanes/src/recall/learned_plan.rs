//! Choose one LRU victim set only when it can satisfy both disk floors and the learned-store cap.
//! Port of `ref/learned_plan.zig`.

/// One eviction candidate: a learned state on this identity (`key < metas.len`) or another
/// identity's directory. `used` is the recency hint; local states carry `used + (1 << 63)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Candidate {
    pub key: usize,
    pub local: u64,
    pub peer: u64,
    pub cap: u64,
    pub used: u64,
}

/// The bytes that must be reclaimed from each budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Need {
    pub local: u64,
    pub peer: u64,
    pub cap: u64,
}

fn fits(have: Need, need: Need) -> bool {
    have.local >= need.local && have.peer >= need.peer && have.cap >= need.cap
}

/// The LRU victim set covering `need`, or `None` when every candidate together falls short.
/// Ordered by `(used, key)` ascending; returns each selected candidate's `key`.
pub fn choose(candidates: &[Candidate], need: Need) -> Option<Vec<usize>> {
    let mut total = Need::default();
    for c in candidates {
        total.local = total.local.saturating_add(c.local);
        total.peer = total.peer.saturating_add(c.peer);
        total.cap = total.cap.saturating_add(c.cap);
    }
    if !fits(total, need) {
        return None;
    }
    let mut ordered: Vec<Candidate> = candidates.to_vec();
    ordered.sort_by(|x, y| x.used.cmp(&y.used).then(x.key.cmp(&y.key)));
    let mut victims = Vec::new();
    let mut have = Need::default();
    for c in ordered {
        if fits(have, need) {
            break;
        }
        victims.push(c.key);
        have.local = have.local.saturating_add(c.local);
        have.peer = have.peer.saturating_add(c.peer);
        have.cap = have.cap.saturating_add(c.cap);
    }
    Some(victims)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(key: usize, local: u64, peer: u64, cap: u64, used: u64) -> Candidate {
        Candidate {
            key,
            local,
            peer,
            cap,
            used,
        }
    }

    #[test]
    fn both_ranks_use_one_victim_set_and_an_impossible_shortfall_deletes_nothing() {
        let items = [
            candidate(1, 10, 5, 10, 1),
            candidate(2, 10, 25, 10, 2),
            candidate(3, 50, 0, 50, 3),
        ];
        let selected = choose(
            &items,
            Need {
                local: 20,
                peer: 30,
                cap: 0,
            },
        )
        .unwrap();
        assert_eq!(selected, vec![1, 2]);
        assert!(choose(
            &items,
            Need {
                local: 1,
                peer: 31,
                cap: 0,
            },
        )
        .is_none());
        let empty = choose(&items, Need::default()).unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn orders_by_least_recently_used_then_key() {
        let items = [
            candidate(5, 10, 0, 0, 9),
            candidate(2, 10, 0, 0, 2),
            candidate(7, 10, 0, 0, 2),
        ];
        assert_eq!(
            choose(
                &items,
                Need {
                    local: 20,
                    peer: 0,
                    cap: 0,
                },
            ),
            Some(vec![2, 7])
        );
    }

    #[test]
    fn never_selects_a_candidate_twice() {
        let items = [candidate(0, 3, 0, 0, 1), candidate(1, 3, 0, 0, 2)];
        let picked = choose(
            &items,
            Need {
                local: 6,
                peer: 0,
                cap: 0,
            },
        )
        .unwrap();
        assert_eq!(picked, vec![0, 1]);
    }
}
