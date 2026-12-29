//! DeepSeek-V4.1 replies streamed: reasoning, content and DSML tool calls as deltas over the growing text.
//!
//! Mirrors `zig/src/families/deepseek_v41/serve/tool_stream.zig`.

use std::collections::HashSet;

use crate::scan::{
    block_tag, find_from, hold, invoke_end, param_close, partial, search_heads_invoke,
    search_heads_param, Invoke, Match, ParamHead, THINK_END, TAG_WINDOW,
};
use crate::types::{fragment, param_value};
use crate::{Call, IdSource, Tools};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delta {
    Reasoning(Vec<u8>),
    Content(Vec<u8>),
    /// A call opens: its index among the reply's calls, id and name (arguments "").
    Call {
        index: usize,
        id: Vec<u8>,
        name: Vec<u8>,
    },
    /// More of a call's arguments.
    Arguments { index: usize, text: Vec<u8> },
}

/// A search for a fixed-length tag at or after `from`, resumed where it stopped as the text grows.
struct Finder {
    from: usize,
    scanned: usize,
    found: Option<Match>,
}

impl Default for Finder {
    fn default() -> Self {
        Self {
            from: 0,
            scanned: 0,
            found: None,
        }
    }
}

impl Finder {
    fn reset(&mut self, from: usize) {
        self.from = from;
        self.scanned = from;
        self.found = None;
    }

    fn block(&mut self, text: &[u8], close: bool) -> Option<Match> {
        if let Some(m) = self.found {
            return Some(m);
        }
        let start = self.from.max(self.scanned.saturating_sub(TAG_WINDOW));
        self.found = block_tag(text, start, text.len(), close);
        self.scanned = text.len();
        self.found
    }
}

/// The invoke being read: its header, the searches for its end and the next invoke, and its parameters so far.
struct Open {
    m: Invoke,
    end: Finder,
    nxt: Finder,
    end_m: Option<Match>,
    nxt_m: Option<Invoke>,
    param_pos: usize,
    call: Call,
    seen: HashSet<Vec<u8>>,
    pending: Option<ParamHead>, // a parameter whose closing tag has not come yet
    close_scan: usize,
}

pub struct Stream {
    thinking: bool,
    tools: Tools,
    ids: IdSource,
    sent_reasoning: usize,
    sent_content: usize,
    in_calls: bool,
    /// The reply's usable calls, as sent.
    pub calls: Vec<Call>,
    sent_args: Vec<usize>,
    sent_close: Vec<bool>,
    // incremental state over the growing text
    think_end: Option<usize>,
    think_scan: usize,
    text_blk: Finder,
    rest_at: Option<usize>,
    rest_blk: Finder,
    close_blk: Finder,
    body_at: usize,
    done: Vec<Call>, // every invoke read to its fixed end, usable or not
    settled: usize,  // done calls before this one are sent whole (or unusable)
    settled_known: usize, // the usable calls among them
    resume_at: usize,
    open: Option<Open>,
    scratch: Vec<u8>,
}

impl Stream {
    pub fn new(thinking: bool, tools: Tools, ids: IdSource) -> Self {
        Self {
            thinking,
            tools,
            ids,
            sent_reasoning: 0,
            sent_content: 0,
            in_calls: false,
            calls: Vec::new(),
            sent_args: Vec::new(),
            sent_close: Vec::new(),
            think_end: None,
            think_scan: 0,
            text_blk: Finder::default(),
            rest_at: None,
            rest_blk: Finder::default(),
            close_blk: Finder::default(),
            body_at: 0,
            done: Vec::new(),
            settled: 0,
            settled_known: 0,
            resume_at: 0,
            open: None,
            scratch: Vec::new(),
        }
    }

    fn find_think_end(&mut self, text: &[u8]) -> Option<usize> {
        if let Some(e) = self.think_end {
            return Some(e);
        }
        let from = self.think_scan.saturating_sub(THINK_END.len() - 1);
        self.think_end = find_from(text, from, THINK_END);
        self.think_scan = text.len();
        self.think_end
    }

    /// The deltas `text` (the whole reply so far) adds; `finished` releases held text and closes an open call.
    pub fn feed(&mut self, text: &[u8], finished: bool, out: &mut Vec<Delta>) {
        let offered = self.tools.offered();
        let mut end: Option<usize> = None;
        let mut blk_all: Option<Match> = None;
        if self.thinking {
            end = self.find_think_end(text);
            blk_all = self.text_blk.block(text, false);
            if end.is_none() && (blk_all.is_none() || !offered) {
                let mut h = partial(text, THINK_END);
                if offered {
                    h = h.max(hold(text));
                }
                let upto = if finished { text.len() } else { text.len() - h };
                if upto > self.sent_reasoning {
                    out.push(Delta::Reasoning(text[self.sent_reasoning..upto].to_vec()));
                    self.sent_reasoning = upto;
                }
                return;
            }
        }
        let sp = crate::split(text, self.thinking, end, blk_all);
        if sp.reasoning.len() > self.sent_reasoning {
            out.push(Delta::Reasoning(
                sp.reasoning[self.sent_reasoning..].to_vec(),
            ));
            self.sent_reasoning = sp.reasoning.len();
        }
        if self.rest_at != Some(sp.rest_at) {
            self.rest_at = Some(sp.rest_at);
            self.rest_blk.reset(sp.rest_at);
        }
        let rest = &text[sp.rest_at..];
        let blk = if offered {
            self.rest_blk.block(text, false)
        } else {
            None
        };
        let mut limit: usize;
        if let Some(b) = blk {
            limit = b.start - sp.rest_at;
            if rest[..limit].ends_with(b"\n\n") {
                limit -= 2;
            }
        } else if finished {
            limit = rest.len();
        } else {
            limit = rest.len() - if offered { hold(rest) } else { 0 };
        }
        if limit > self.sent_content && !self.in_calls {
            out.push(Delta::Content(rest[self.sent_content..limit].to_vec()));
            self.sent_content = limit;
        }
        let b = match blk {
            Some(b) => b,
            None => return,
        };
        if !self.in_calls {
            self.in_calls = true;
            self.body_at = b.end;
            self.resume_at = b.end;
            self.close_blk.reset(b.end);
        }
        let close = self.close_blk.block(text, true);
        let to = close.map_or(text.len(), |c| c.start);
        self.read_calls(text, to);
        // calls in order (finished, then open); finished ones already sent are skipped: a token costs open calls only
        while self.settled < self.done.len() {
            let name_opt = self
                .tools
                .resolve(&self.done[self.settled].name)
                .map(|n| n.to_vec());
            let name = match name_opt {
                Some(n) => n,
                None => {
                    self.settled += 1;
                    continue;
                }
            };
            if self.settled_known == self.calls.len() || !self.sent_close[self.settled_known] {
                break;
            }
            self.done[self.settled].name = name;
            self.settled_known += 1;
            self.settled += 1;
        }
        let mut k = self.settled_known;
        let total = self.done.len() + usize::from(self.open.is_some());
        for j in self.settled..total {
            let is_done = j < self.done.len();
            let resolved_name: Option<Vec<u8>> = {
                let c_name = if is_done {
                    &self.done[j].name
                } else {
                    &self.open.as_ref().unwrap().call.name
                };
                self.tools.resolve(c_name).map(|n| n.to_vec())
            };
            let name = match resolved_name {
                Some(n) => n,
                None => continue,
            };
            if is_done {
                self.done[j].name = name.clone();
            } else {
                self.open.as_mut().unwrap().call.name = name.clone();
            }
            if k == self.calls.len() {
                let (id, nm) = {
                    let c = if is_done {
                        &self.done[j]
                    } else {
                        &self.open.as_ref().unwrap().call
                    };
                    (c.id.clone(), c.name.clone())
                };
                self.calls.push(Call {
                    id: id.clone(),
                    name: nm.clone(),
                    args: Vec::new(),
                    closed: false,
                });
                self.sent_args.push(0);
                self.sent_close.push(false);
                out.push(Delta::Call {
                    index: k,
                    id,
                    name: nm,
                });
            }
            let (c_args_len, c_closed) = {
                let c = if is_done {
                    &self.done[j]
                } else {
                    &self.open.as_ref().unwrap().call
                };
                (c.args.len(), c.closed)
            };
            {
                let c = if is_done {
                    &self.done[j]
                } else {
                    &self.open.as_ref().unwrap().call
                };
                self.calls[k].args = c.args.clone();
            }
            self.scratch.clear();
            {
                let c = if is_done {
                    &self.done[j]
                } else {
                    &self.open.as_ref().unwrap().call
                };
                let start = self.sent_args[k];
                for (n, arg) in c.args[start..].iter().enumerate() {
                    fragment(&mut self.scratch, start + n == 0, &arg.key, &arg.value);
                }
            }
            self.sent_args[k] = c_args_len;
            if (c_closed || finished) && !self.sent_close[k] {
                self.scratch
                    .extend_from_slice(if c_args_len > 0 { b"}" } else { b"{}" });
                self.sent_close[k] = true;
                self.calls[k].closed = true;
            }
            if !self.scratch.is_empty() {
                out.push(Delta::Arguments {
                    index: k,
                    text: self.scratch.clone(),
                });
            }
            k += 1;
        }
    }

    /// The calls body `text[body_at..to]`, resumed: invokes whose end is fixed are read once.
    fn read_calls(&mut self, text: &[u8], to: usize) {
        loop {
            if self.open.is_none() {
                let found = search_heads_invoke(&text[..to], self.resume_at.min(to));
                let m = match found.hit {
                    Some(m) => m,
                    None => {
                        self.resume_at = self.resume_at.max(found.again); // a header still arriving is read again
                        return;
                    }
                };
                // names are copied: `text` is the caller's growing buffer, gone by a later feed
                let id = self.ids.make(self.done.len());
                let name = m.name.clone();
                let mut o = Open {
                    param_pos: m.m.end,
                    call: Call::new(id, name),
                    m,
                    end: Finder::default(),
                    nxt: Finder::default(),
                    end_m: None,
                    nxt_m: None,
                    seen: HashSet::new(),
                    pending: None,
                    close_scan: 0,
                };
                o.end.reset(o.m.m.end);
                o.nxt.reset(o.m.m.end);
                self.open = Some(o);
            }
            let mut o = self.open.take().unwrap();
            if o.end_m.is_none() {
                let start = o.end.from.max(o.end.scanned.saturating_sub(TAG_WINDOW));
                o.end_m = invoke_end(text, start, to);
                o.end.scanned = to;
            }
            if o.nxt_m.is_none() {
                let from = o.nxt.from.max(o.nxt.scanned).min(to);
                let found = search_heads_invoke(&text[..to], from);
                o.nxt_m = found.hit;
                o.nxt.scanned = found.again;
            }
            let end = o.end_m;
            let nxt = o.nxt_m.clone();
            let stop = if end.is_some()
                && (nxt.is_none() || end.unwrap().start < nxt.as_ref().unwrap().m.start)
            {
                end.unwrap().start
            } else if let Some(n) = &nxt {
                n.m.start
            } else {
                to
            };
            self.open = Some(o);
            self.read_params(text, stop);
            let mut o = self.open.take().unwrap();
            o.call.closed = end.is_some() && stop == end.unwrap().start;
            if o.call.closed || nxt.is_some() {
                // its end is fixed: read for good
                self.resume_at = if o.call.closed {
                    end.unwrap().end
                } else {
                    stop
                };
                self.done.push(o.call);
                continue;
            }
            self.open = Some(o);
            return;
        }
    }

    /// The open invoke's parameters up to `stop`; a parameter whose closing tag is still missing is resumed.
    fn read_params(&mut self, text: &[u8], stop: usize) {
        let mut o = self.open.take().unwrap();
        let t = &text[..stop];
        loop {
            if o.pending.is_none() {
                let found = search_heads_param(t, o.param_pos.min(t.len()));
                match found.hit {
                    Some(h) => {
                        o.close_scan = h.end;
                        o.pending = Some(h);
                    }
                    None => {
                        o.param_pos = o.param_pos.max(found.again);
                        self.open = Some(o);
                        return;
                    }
                }
            }
            let h = o.pending.take().unwrap();
            let c = match param_close(t, h.end.max(o.close_scan.saturating_sub(TAG_WINDOW))) {
                Some(c) => c,
                None => {
                    o.close_scan = stop;
                    o.pending = Some(h);
                    self.open = Some(o);
                    return;
                }
            };
            o.param_pos = c.end;
            if o.seen.contains(&h.name) {
                continue;
            }
            o.seen.insert(h.name.clone());
            // the value is copied too: the kept call is serialized again at the reply's end, after `text` is gone
            let raw = t[h.end..c.start].to_vec();
            let value = param_value(&raw, h.string, self.tools.prop(&o.call.name, &h.name));
            o.call.args.push(crate::Arg {
                key: h.name,
                value,
            });
        }
    }

    pub fn finish(&mut self, text: &[u8], out: &mut Vec<Delta>) {
        self.feed(text, true, out);
    }
}
