//! A stream's way into the rounds: its prompt pass whole or a chunk a round, then its first token and drafts.
//! Port of `ref/lanes/open.zig`.

use std::fmt;

use crate::backend::{BackendError, BackendResult, BoxError, DraftRequest, Feed};
use crate::engine::Engine;
use crate::events::f;
use crate::logprob::Row as LogRow;
use crate::stream::{Held, Stream};
use crate::trail;
use crate::windows as win;

/// The host cancelled the stream during its prompt pass or before its first token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Whether a backend error is the host's cancellation (Zig's `error.Cancelled`).
pub fn is_cancelled(err: &BoxError) -> bool {
    if err.downcast_ref::<Cancelled>().is_some() {
        return true;
    }
    err.to_string() == "cancelled"
}

/// Prefill a stream, draw its first token and ask for its first drafts; it takes part from the next round.
pub fn add(e: &mut Engine<'_>, s: &mut Stream) -> BackendResult<()> {
    trail::event(
        e,
        &[f("ev", trail::str("add")), f("stream", trail::str(&s.id))],
    );
    if let Err(err) = e.backend.prefill(s) {
        if is_cancelled(&err) {
            e.backend.release(s); // the host finishes a cancelled stream without the core
        }
        return Err(err);
    }
    opened(e, s)
}

/// After the prompt pass: the first token drawn and committed, the first drafts asked; rounds from the next.
pub fn opened(e: &mut Engine<'_>, s: &mut Stream) -> BackendResult<()> {
    if s.is_cancelled() {
        // cancelled in its last chunk: no first token
        e.backend.release(s);
        return Err(Cancelled.into());
    }
    s.context.truncate(s.prompt_len);
    s.rows.clear();
    s.pending = None;
    s.cache_len = s.prompt_len as u64;
    let position: u64 = s.prompt_len as u64;
    let drawn = e.draw_first(s, position)?;
    let mut feed = Feed::Handle(drawn);
    if let Some(t) = e.forced_next(s) {
        feed = Feed::Value(t);
    }
    let mut asked: Option<u32> = None;
    if e.cfg.family_mtp && s.drafts {
        // the head reads the prompt's last row and the first token, and drafts the one after it
        let d: u32 = e.rule.depth(win::who(s)) as u32;
        asked = Some(d);
        let start = s.prompt_len as u64;
        e.backend.draft(&[DraftRequest {
            stream: s,
            follow: &[],
            first: Some(feed),
            rows: None,
            start,
            position: position + 1,
            depth: d,
            early: false,
            lanes: None,
            ranks: false,
        }])?;
        s.drop_held();
        s.next = Some(Held { count: d, tokens: None, parents: None });
        if let Some(held) = e.backend.tree(s)? {
            s.next = Some(held); // a tree head's first drafts as host tokens, as every later round's
        }
    } else if e.cfg.pipelined && s.logprobs.is_none() && s.grammar.is_none() {
        e.queue_next(s, feed)?;
    }
    let value = e.read_feed(feed)?;
    if let Some(d) = asked {
        trail::event(
            e,
            &[
                f("ev", trail::str("draft")),
                f("stream", trail::str(&s.id)),
                f("depth", trail::int(d)),
                f("position", trail::int(position + 1)),
                f("follow", trail::u32s(&[value])),
                f("rows", crate::events::Value::Null),
            ],
        );
    }
    if e.log.is_some() {
        let first = match feed {
            Feed::Handle(_) => value,
            Feed::Value(_) => e.backend.read(drawn)?,
        };
        trail::event(
            e,
            &[
                f("ev", trail::str("first")),
                f("stream", trail::str(&s.id)),
                f("position", trail::int(position)),
                f("drawn", trail::int(first)),
                f("token", trail::int(value)),
            ],
        );
    }
    let mut first_row = [LogRow::default(); 1];
    if s.logprobs.is_some() {
        first_row[0] = e.backend.first_row(s)?.for_token(value);
    }
    let row_slice: &[LogRow] = if s.logprobs.is_some() { &first_row } else { &[] };
    let _ = s.commit(&[value], row_slice)?;
    s.pending = Some(value);
    trail::resolve(e)?;
    if s.finished {
        trail::finish(e, s);
        e.release(s);
        return Ok(());
    }
    e.live.push(s as *mut Stream);
    Ok(())
}

/// Whether the backend can run a prompt pass a chunk at a time between rounds (`fillStream`).
pub fn fills(e: &Engine<'_>) -> bool {
    e.backend.has_prefill_step()
}

/// One chunk of a stream's prompt pass; true once the stream is opened and joins the next round.
pub fn fill_stream(e: &mut Engine<'_>, s: &mut Stream, first: bool) -> BackendResult<bool> {
    if first {
        trail::event(
            e,
            &[f("ev", trail::str("add")), f("stream", trail::str(&s.id))],
        );
    }
    if !e.backend.has_prefill_step() {
        return Err(BackendError::NoPrefillSteps.into());
    }
    let done = match e.backend.prefill_step(s) {
        Ok(done) => done,
        Err(err) => {
            if is_cancelled(&err) {
                e.backend.release(s); // the host finishes a cancelled stream without the core
            }
            return Err(err);
        }
    };
    if !done {
        return Ok(false);
    }
    opened(e, s)?;
    Ok(true)
}
