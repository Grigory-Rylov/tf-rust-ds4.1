//! `TF_DSV41_ROUND_GRAPH`: the decode round's launches without the host's idle gap before the next window's graph.
//! Mirrors `round_graph.zig`.

use std::sync::OnceLock;

use crate::calls::{Begin, Call};
use crate::environment::{self, Env, EnvError, ProcessEnv};
use crate::forward_types::RoundGraph;

/// `TF_DSV41_ROUND_GRAPH = 0 | 1 | words from {split, gate}`; `TF_DSV41_ROUND_GRAPH_HEAD = layers >= 1`.
pub fn settings<E: Env + ?Sized>(get: &E) -> Result<RoundGraph, EnvError> {
    let mut s = RoundGraph::default();
    let bits = environment::parse(
        "TF_DSV41_ROUND_GRAPH",
        get.get("TF_DSV41_ROUND_GRAPH").as_deref(),
    )?
    .unwrap_or(0);
    s.split = bits & 1 != 0;
    s.gate = bits & 2 != 0;
    s.head = environment::value_u32(
        "TF_DSV41_ROUND_GRAPH_HEAD",
        get.get("TF_DSV41_ROUND_GRAPH_HEAD").as_deref(),
        s.head,
    )?;
    Ok(s)
}

static CACHED: OnceLock<RoundGraph> = OnceLock::new();

/// The process's settings (read once; every rank reads the same environment).
pub fn current() -> Result<RoundGraph, EnvError> {
    if let Some(&s) = CACHED.get() {
        return Ok(s);
    }
    let s = settings(&ProcessEnv)?;
    Ok(*CACHED.get_or_init(|| s))
}

/// Where a window's program splits: the first call of layer `head`, moved to one with no side stream open; None: none.
pub fn split_at(cs: &[Call], head: u32) -> Option<usize> {
    let mut layer: u32 = 0;
    let mut side = false;
    let mut dfr = false;
    let mut due = false;
    for (i, c) in cs.iter().enumerate() {
        if c.begin == Begin::Layer {
            layer += 1;
            if layer == head {
                due = true;
            }
        }
        if due && !side && !dfr {
            return if i == 0 { None } else { Some(i) };
        }
        if c.join {
            side = false;
        }
        if c.fork {
            side = true;
        }
        if c.defer_join {
            dfr = false;
        }
        if c.defer_side {
            dfr = true;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(map: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            map.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    fn call(begin: Begin, flags: (bool, bool, bool, bool, bool)) -> Call {
        let (fork, join, side, defer_side, defer_join) = flags;
        let mut c = Call::new(false, "x.y", Vec::new());
        c.begin = begin;
        c.fork = fork;
        c.join = join;
        c.side = side;
        c.defer_side = defer_side;
        c.defer_join = defer_join;
        c
    }

    #[test]
    fn the_knob_words_parse_into_split_gate_and_head() {
        assert_eq!(settings(&env(&[])), Ok(RoundGraph::default()));
        assert_eq!(
            settings(&env(&[("TF_DSV41_ROUND_GRAPH", "1")])),
            Ok(RoundGraph {
                split: true,
                gate: true,
                head: 1
            })
        );
        assert_eq!(
            settings(&env(&[("TF_DSV41_ROUND_GRAPH", "gate")])),
            Ok(RoundGraph {
                split: false,
                gate: true,
                head: 1
            })
        );
        assert_eq!(
            settings(&env(&[
                ("TF_DSV41_ROUND_GRAPH", "split, gate"),
                ("TF_DSV41_ROUND_GRAPH_HEAD", "3")
            ])),
            Ok(RoundGraph {
                split: true,
                gate: true,
                head: 3
            })
        );
        assert_eq!(
            settings(&env(&[("TF_DSV41_ROUND_GRAPH", "0")])),
            Ok(RoundGraph::default())
        );
        assert!(settings(&env(&[("TF_DSV41_ROUND_GRAPH", "chain")])).is_err());
        assert!(settings(&env(&[
            ("TF_DSV41_ROUND_GRAPH", "1"),
            ("TF_DSV41_ROUND_GRAPH_HEAD", "0")
        ]))
        .is_err());
    }

    #[test]
    fn the_split_lands_on_the_head_layers_and_never_inside_an_open_side_or_deferred_fork() {
        let cs = [
            call(Begin::Window, (false, false, false, false, false)),
            call(Begin::None, (false, false, false, false, false)),
            call(Begin::None, (false, false, false, false, false)),
            call(Begin::Layer, (false, false, false, false, false)),
            call(Begin::None, (true, false, true, false, false)),
            call(Begin::None, (false, true, false, false, false)),
            call(Begin::None, (false, false, false, false, false)),
            call(Begin::Layer, (false, false, false, false, false)),
            call(Begin::None, (false, false, false, false, false)),
        ];
        assert_eq!(split_at(&cs, 1), Some(3));
        assert_eq!(split_at(&cs, 2), Some(7));
        assert_eq!(split_at(&cs, 3), None);

        let mut c2 = cs.clone();
        c2[2] = call(Begin::None, (true, false, true, false, false));
        c2[3] = call(Begin::Layer, (false, false, false, false, false));
        c2[4] = call(Begin::None, (false, true, false, false, false));
        assert_eq!(split_at(&c2, 1), Some(5));

        let mut c3 = cs.clone();
        c3[1] = call(Begin::None, (false, false, false, true, false));
        c3[3] = call(Begin::Layer, (false, false, false, false, false));
        c3[6] = call(Begin::None, (false, false, false, false, true));
        assert_eq!(split_at(&c3, 1), Some(7));

        let mut c4 = cs.clone();
        c4[2] = call(Begin::None, (true, true, true, false, false));
        assert_eq!(split_at(&c4, 1), Some(6));
    }
}
