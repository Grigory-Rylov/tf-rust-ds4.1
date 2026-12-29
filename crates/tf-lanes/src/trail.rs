//! What the round loop writes to the decision log: the recorder's events, field for field (events.zig formats).
//! Port of `ref/lanes/trail.zig`.

use crate::backend::BackendResult;
use crate::engine::Engine;
pub use crate::events::{bits, f};
use crate::events::{Field, Value};
use crate::proposer::SuffixLookup;
use crate::stream::{Mode, Stream};
use crate::table::Table;

pub fn str<S: AsRef<str>>(s: S) -> Value {
    Value::Str(s.as_ref().to_string())
}

/// An integer widened to the log's signed 64-bit value (Zig's `@intCast` in `int`).
pub trait IntValue {
    fn int_value(self) -> i64;
}

macro_rules! int_value {
    ($($t:ty),* $(,)?) => {
        $(impl IntValue for $t {
            fn int_value(self) -> i64 {
                self as i64
            }
        })*
    };
}

int_value!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

pub fn int<T: IntValue>(x: T) -> Value {
    Value::Int(x.int_value())
}

pub fn boolean(b: bool) -> Value {
    Value::Bool(b)
}

pub fn u32s(xs: &[u32]) -> Value {
    Value::U32s(xs.to_vec())
}

pub fn i32s(xs: &[i32]) -> Value {
    Value::I32s(xs.to_vec())
}

pub fn u64s(xs: &[u64]) -> Value {
    Value::U64s(xs.to_vec())
}

pub fn i64s(xs: &[i64]) -> Value {
    Value::I64s(xs.to_vec())
}

pub fn list(xs: Vec<Value>) -> Value {
    Value::List(xs)
}

pub fn event(e: &mut Engine<'_>, fields: &[Field]) {
    if let Some(log) = e.log.as_mut() {
        log.add(fields);
    }
}

pub fn pipe(e: &mut Engine<'_>, s: &Stream, before: Option<Mode>, got: &[u32]) {
    event(
        e,
        &[
            f("ev", str("pipe")),
            f("stream", str(&s.id)),
            f("mode", mode_name(before)),
            f("after", mode_name(s.mode)),
            f("got", Value::U32s(got.to_vec())),
        ],
    );
}

pub fn mode_name(m: Option<Mode>) -> Value {
    match m {
        Some(Mode::Pipe) => str("pipe"),
        Some(Mode::Drain) => str("drain"),
        Some(Mode::Verify) => str("verify"),
        Some(Mode::Exit) => str("exit"),
        None => Value::Null,
    }
}

/// Fill in queued draws' tokens where the recorder reads them: the end of an admission or a step.
pub fn resolve(e: &mut Engine<'_>) -> BackendResult<()> {
    if e.log.is_none() {
        return Ok(());
    }
    let n = e.unread.len();
    for i in 0..n {
        let event = e.unread[i].event;
        let handle = e.unread[i].handle;
        let token = e.backend.read(handle)?;
        if let Some(log) = e.log.as_mut() {
            log.set(event, "token", int(token))?;
        }
    }
    e.unread.clear();
    Ok(())
}

pub fn finish(e: &mut Engine<'_>, s: &Stream) {
    event(
        e,
        &[
            f("ev", str("finish")),
            f("stream", str(&s.id)),
            f("reason", str(s.reason.name())),
            f("emitted", Value::U32s(s.emitted().to_vec())),
            f("rounds", int(s.rounds)),
            f("drafted", int(s.drafted)),
            f("accepted", int(s.accepted)),
            f("cache_len", int(s.cache_len)),
        ],
    );
}

pub fn table(t: &Table) -> Value {
    let mut rows: Vec<Value> = Vec::new();
    for (k, slot) in t.slots.iter().enumerate() {
        let v = match slot {
            Some(v) => *v,
            None => continue,
        };
        rows.push(Value::List(vec![int(k), bits(v)]));
    }
    Value::List(rows)
}

/// The loop's state after a step: the recorder's `state` event, field for field.
pub fn state(e: &mut Engine<'_>) {
    if e.log.is_none() {
        return;
    }
    let overhead: Vec<Value> = e
        .rule
        .overhead
        .iter()
        .map(|x| Value::List(vec![int(x.streams), bits(x.ms)]))
        .collect();
    let mut streams: Vec<Value> = Vec::with_capacity(e.live.len());
    for sptr in &e.live {
        let s = unsafe { &**sptr };
        let pending = match s.pending {
            Some(p) => vec![p],
            None => Vec::new(),
        };
        let d: Value = match &s.depth {
            Some(st) => {
                let p: Vec<u64> = st.p.iter().map(|x| x.to_bits()).collect();
                Value::Obj(vec![
                    f("p", Value::U64s(p)),
                    f("rounds", int(st.rounds)),
                    f("plain", st.plain.map(int).unwrap_or(Value::Null)),
                    f("wait", st.wait.map(int).unwrap_or(Value::Null)),
                    f("ms", st.ms.as_ref().map(table).unwrap_or(Value::Null)),
                ])
            }
            None => Value::Null,
        };
        let proposer: Value = match &s.proposer {
            Some(p) => match p.as_any().downcast_ref::<SuffixLookup>() {
                Some(x) => Value::Obj(vec![
                    f("silent_for", int(x.silent_for)),
                    f("recent", Value::I64s(x.recent.clone())),
                    f("proposals", int(x.proposals)),
                    f("proposed_tokens", int(x.proposed_tokens)),
                    f("judged_tokens", int(x.judged_tokens)),
                    f("accepted_tokens", int(x.accepted_tokens)),
                    f("silenced_rounds", int(x.silenced_rounds)),
                    f("last_match", int(x.last_match)),
                ]),
                None => Value::Null,
            },
            None => Value::Null,
        };
        streams.push(Value::Obj(vec![
            f("id", str(&s.id)),
            f("cache_len", int(s.cache_len)),
            f("emitted", int(s.emitted().len())),
            f("pending", Value::U32s(pending)),
            f("rounds", int(s.rounds)),
            f("drafted", int(s.drafted)),
            f("accepted", int(s.accepted)),
            f("force", Value::U32s(s.force.clone())),
            f("depth", d),
            f("mode", mode_name(s.mode)),
            f("copy_width", s.copy_width.map(int).unwrap_or(Value::Null)),
            f("served", s.served.map(int).unwrap_or(Value::Null)),
            f("granted", s.granted.map(int).unwrap_or(Value::Null)),
            f("next", s.next.as_ref().map(|h| int(h.count)).unwrap_or(Value::Null)),
            f("inflight", Value::Bool(s.inflight.is_some())),
            f("proposer", proposer),
        ]));
    }
    let alone = e.alone;
    let drafted = e.drafted;
    let accepted = e.accepted;
    let round_ms = table(&e.rule.round_ms);
    let shared_rounds = e.shared_rounds;
    event(
        e,
        &[
            f("ev", str("state")),
            f("alone", Value::Bool(alone)),
            f("drafted", int(drafted)),
            f("accepted", int(accepted)),
            f("round_ms", round_ms),
            f("overhead_ms", Value::List(overhead)),
            f("shared_rounds", int(shared_rounds)),
            f("streams", Value::List(streams)),
        ],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{
        Backend, BackendResult, Clock, DraftRequest, Feed, Mark, Verified, Window,
    };
    use crate::config::{Config, Model};
    use crate::engine::Unread;
    use crate::events::Log;
    use crate::stream::{Reason, Spec};

    struct MockBackend;

    impl Backend for MockBackend {
        fn prefill(&mut self, _s: &mut Stream) -> BackendResult<()> {
            Ok(())
        }
        fn first(&mut self, _s: &mut Stream, _position: u64) -> BackendResult<u64> {
            Ok(1)
        }
        fn queue(&mut self, _s: &mut Stream, _feed: Feed, _position: u64) -> BackendResult<u64> {
            Ok(1)
        }
        fn read(&mut self, handle: u64) -> BackendResult<u32> {
            Ok(handle as u32 + 100)
        }
        fn verify(&mut self, _windows: &[Window<'_>], _out: &mut [Verified<'_>]) -> BackendResult<()> {
            Ok(())
        }
        fn keep(&mut self, _windows: &[Window<'_>], _paths: &[&[u32]]) -> BackendResult<()> {
            Ok(())
        }
        fn draft(&mut self, _requests: &[DraftRequest<'_>]) -> BackendResult<()> {
            Ok(())
        }
        fn release(&mut self, _s: &mut Stream) {}
    }

    struct MockClock;

    impl Clock for MockClock {
        fn start(&mut self) {}
        fn elapsed_ms(&mut self, _mark: Mark) -> f64 {
            0.0
        }
    }

    fn engine(cfg: &Config) -> Engine<'_> {
        let mut e = Engine::init(cfg, Box::new(MockBackend), Box::new(MockClock));
        e.log = Some(Log::new());
        e
    }

    #[test]
    fn str_and_int_make_log_values() {
        assert_eq!(str("pipe"), Value::Str("pipe".to_string()));
        assert_eq!(str(String::from("x")), Value::Str("x".to_string()));
        assert_eq!(int(7u32), Value::Int(7));
        assert_eq!(int(7u64), Value::Int(7));
        assert_eq!(int(-3i32), Value::Int(-3));
        assert_eq!(int(4usize), Value::Int(4));
    }

    #[test]
    fn mode_names_match_the_zig_tags() {
        assert_eq!(mode_name(Some(Mode::Pipe)), str("pipe"));
        assert_eq!(mode_name(Some(Mode::Drain)), str("drain"));
        assert_eq!(mode_name(Some(Mode::Verify)), str("verify"));
        assert_eq!(mode_name(Some(Mode::Exit)), str("exit"));
        assert_eq!(mode_name(None), Value::Null);
    }

    #[test]
    fn table_lists_set_slots_as_bits() {
        let mut t = Table::default();
        t.put(1, 1.5);
        t.put(3, 0.25);
        assert_eq!(
            table(&t),
            Value::List(vec![
                Value::List(vec![Value::Int(1), bits(1.5)]),
                Value::List(vec![Value::Int(3), bits(0.25)]),
            ])
        );
        assert_eq!(table(&Table::default()), Value::List(Vec::new()));
    }

    #[test]
    fn event_writes_only_with_a_log() {
        let cfg = Config::init(Model::default(), 4, 3).unwrap();
        let mut e = Engine::init(&cfg, Box::new(MockBackend), Box::new(MockClock));
        event(&mut e, &[f("ev", str("x"))]);
        assert!(e.log.is_none());
        e.log = Some(Log::new());
        event(&mut e, &[f("ev", str("x")), f("n", int(2u32))]);
        assert_eq!(
            e.log.as_ref().unwrap().events,
            vec![vec![f("ev", str("x")), f("n", int(2))]]
        );
    }

    #[test]
    fn finish_and_pipe_write_the_round_fields() {
        let cfg = Config::init(Model::default(), 4, 3).unwrap();
        let mut e = engine(&cfg);
        let mut s = Stream::init(Spec { id: "a", prompt: &[1], max_new: 4, ..Default::default() });
        s.context.extend_from_slice(&[5, 6]);
        s.reason = Reason::Stop;
        s.rounds = 2;
        s.drafted = 3;
        s.accepted = 1;
        s.cache_len = 7;
        finish(&mut e, &s);
        assert_eq!(
            e.log.as_ref().unwrap().events[0],
            vec![
                f("ev", str("finish")),
                f("stream", str("a")),
                f("reason", str("stop")),
                f("emitted", Value::U32s(vec![5, 6])),
                f("rounds", int(2)),
                f("drafted", int(3)),
                f("accepted", int(1)),
                f("cache_len", int(7)),
            ]
        );
        s.mode = Some(Mode::Verify);
        pipe(&mut e, &s, Some(Mode::Pipe), &[3, 4]);
        assert_eq!(
            e.log.as_ref().unwrap().events[1],
            vec![
                f("ev", str("pipe")),
                f("stream", str("a")),
                f("mode", str("pipe")),
                f("after", str("verify")),
                f("got", Value::U32s(vec![3, 4])),
            ]
        );
    }

    #[test]
    fn resolve_fills_queued_draw_tokens() {
        let cfg = Config::init(Model::default(), 4, 3).unwrap();
        let mut e = engine(&cfg);
        let at = e
            .log
            .as_mut()
            .unwrap()
            .add(&[f("ev", str("queue")), f("token", Value::Null)]);
        e.unread.push(Unread { event: at, handle: 7 });
        resolve(&mut e).unwrap();
        assert!(e.unread.is_empty());
        let fields = &e.log.as_ref().unwrap().events[at];
        assert_eq!(fields[1], f("token", int(107u32)));
    }

    #[test]
    fn state_writes_the_streams_and_rule_tables() {
        use crate::depth::{Overhead, State};
        use crate::stream::Held;

        let cfg = Config::init(Model::default(), 4, 3).unwrap();
        let mut e = engine(&cfg);
        e.alone = false;
        e.drafted = 4;
        e.accepted = 3;
        e.shared_rounds = 1;
        e.rule.round_ms.put(2, 1.5);
        e.rule.overhead.push(Overhead { streams: 2, ms: 0.5, head: 0.0 });
        let mut s = Stream::init(Spec { id: "a", prompt: &[1], max_new: 4, ..Default::default() });
        s.context.extend_from_slice(&[5, 6]);
        s.pending = Some(9);
        s.force.push(2);
        s.copy_width = Some(5);
        s.served = Some(1);
        s.granted = Some(2);
        s.next = Some(Held { count: 3, tokens: None, parents: None });
        s.inflight = Some(77);
        s.mode = Some(Mode::Drain);
        s.cache_len = 4;
        s.rounds = 2;
        s.drafted = 2;
        s.accepted = 1;
        let mut ms = Table::new();
        ms.put(1, 0.5);
        s.depth = Some(State { p: vec![0.5, 0.25], rounds: 2, plain: Some(1), wait: None, ms: Some(ms) });
        e.live.push(&mut s as *mut Stream);
        state(&mut e);

        let fields = &e.log.as_ref().unwrap().events[0];
        assert_eq!(fields[0], f("ev", str("state")));
        assert_eq!(fields[1], f("alone", Value::Bool(false)));
        assert_eq!(fields[2], f("drafted", int(4)));
        assert_eq!(fields[3], f("accepted", int(3)));
        assert_eq!(
            fields[4],
            f(
                "round_ms",
                Value::List(vec![Value::List(vec![int(2), bits(1.5)])])
            )
        );
        assert_eq!(
            fields[5],
            f(
                "overhead_ms",
                Value::List(vec![Value::List(vec![int(2), bits(0.5)])])
            )
        );
        assert_eq!(fields[6], f("shared_rounds", int(1)));
        let Value::List(streams) = &fields[7].v else {
            panic!("streams is a list");
        };
        assert_eq!(streams.len(), 1);
        let Value::Obj(obj) = &streams[0] else {
            panic!("stream is an object");
        };
        let get = |k: &str| obj.iter().find(|x| x.k == k).unwrap().v.clone();
        assert_eq!(get("id"), str("a"));
        assert_eq!(get("cache_len"), int(4u64));
        assert_eq!(get("emitted"), int(2usize));
        assert_eq!(get("pending"), Value::U32s(vec![9]));
        assert_eq!(get("rounds"), int(2u64));
        assert_eq!(get("drafted"), int(2u64));
        assert_eq!(get("accepted"), int(1u64));
        assert_eq!(get("force"), Value::U32s(vec![2]));
        assert_eq!(get("mode"), str("drain"));
        assert_eq!(get("copy_width"), int(5u32));
        assert_eq!(get("served"), int(1u64));
        assert_eq!(get("granted"), int(2u32));
        assert_eq!(get("next"), int(3u32));
        assert_eq!(get("inflight"), Value::Bool(true));
        assert_eq!(get("proposer"), Value::Null);
        let Value::Obj(depth) = get("depth") else {
            panic!("depth is an object");
        };
        let get_depth = |k: &str| depth.iter().find(|x| x.k == k).unwrap().v.clone();
        assert_eq!(get_depth("p"), Value::U64s(vec![0.5f64.to_bits(), 0.25f64.to_bits()]));
        assert_eq!(get_depth("rounds"), int(2u64));
        assert_eq!(get_depth("plain"), int(1u64));
        assert_eq!(get_depth("wait"), Value::Null);
        assert_eq!(
            get_depth("ms"),
            Value::List(vec![Value::List(vec![int(1), bits(0.5)])])
        );
    }
}
