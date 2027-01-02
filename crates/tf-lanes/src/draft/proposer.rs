//! Copy proposals from a stream's own context (Python SuffixLookupProposer) behind a small proposer interface.
use std::any::Any;
use std::collections::HashMap;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProposerError {
    #[error("bad ngram")]
    BadNgram,
    #[error("min_match below ngram")]
    MinMatchBelowNgram,
}


/// What the round loop asks of a proposer: a copied continuation, its evidence, and how it fared.
pub trait Proposer: Any {
    /// Tokens valid until the next `propose`.
    fn propose<'a>(&'a mut self, context: &[u32], max_draft: i64) -> &'a [u32];

    fn last_match(&self) -> i64;

    fn observe(&mut self, _proposed: i64, _accepted: i64) {}

    fn as_any(&self) -> &dyn Any;

    fn as_any_mut(&mut self) -> &mut dyn Any;
}

pub const MAX_NGRAM: usize = 8;
pub type Key = [u32; MAX_NGRAM];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub ngram: usize,
    pub min_match: i64,
    pub max_extension: i64,
    pub silence_rounds: i64,
    pub window: usize,
    pub confident_match: i64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            ngram: 3,
            min_match: 6,
            max_extension: 64,
            silence_rounds: 16,
            window: 4,
            confident_match: 24,
        }
    }
}

/// Continuations backed by enough matching context; silent for a while after a run of rejected proposals.
#[derive(Clone, Debug)]
pub struct SuffixLookup {
    pub params: Params,
    pub index: HashMap<Key, Vec<u32>>,
    pub indexed: usize,
    pub last_key: Key,
    pub recent: Vec<i64>,
    pub silent_for: i64,
    pub out: Vec<u32>,
    pub proposals: i64,
    pub proposed_tokens: i64,
    pub judged_tokens: i64,
    pub accepted_tokens: i64,
    pub silenced_rounds: i64,
    pub last_match: i64,
    pub last_confident: bool,
}

impl SuffixLookup {
    pub fn init(params: Params) -> Result<SuffixLookup, ProposerError> {
        if params.ngram < 1 || params.ngram > MAX_NGRAM {
            return Err(ProposerError::BadNgram);
        }
        if params.min_match < params.ngram as i64 {
            return Err(ProposerError::MinMatchBelowNgram);
        }
        let mut p = params;
        p.window = p.window.max(1);
        Ok(SuffixLookup {
            params: p,
            index: HashMap::new(),
            indexed: 0,
            last_key: [u32::MAX; MAX_NGRAM],
            recent: Vec::new(),
            silent_for: 0,
            out: Vec::new(),
            proposals: 0,
            proposed_tokens: 0,
            judged_tokens: 0,
            accepted_tokens: 0,
            silenced_rounds: 0,
            last_match: 0,
            last_confident: false,
        })
    }

    fn clear_index(&mut self) {
        self.index.clear();
    }

    fn key_at(&self, context: &[u32], end: usize) -> Key {
        let mut key: Key = [u32::MAX; MAX_NGRAM];
        let n = self.params.ngram;
        key[0..n].copy_from_slice(&context[end - n..end]);
        key
    }

    fn extend(&mut self, context: &[u32]) {
        let n = self.params.ngram;
        let mut position = self.indexed.max(n - 1);
        while position < context.len() {
            let key = self.key_at(context, position + 1);
            self.index.entry(key).or_default().push(position as u32);
            position += 1;
        }
        self.indexed = context.len();
    }

    fn match_length(&self, context: &[u32], end: usize) -> i64 {
        let len: i64 = context.len() as i64;
        let e: i64 = end as i64;
        let mut length: i64 = 0;
        let limit = self.params.max_extension.min(e);
        while length < limit {
            let back = len - 1 - length;
            if back < 0 {
                break;
            }
            if context[(e - 1 - length) as usize] == context[back as usize] {
                length += 1;
            } else {
                break;
            }
        }
        length
    }

    /// Python `propose`: the copied continuation (owned by the proposer until the next call), or empty.
    pub fn propose(&mut self, context: &[u32], max_draft: i64) -> &[u32] {
        let n = self.params.ngram;
        self.out.clear();
        if max_draft <= 0 || context.len() < n + 1 {
            return &self.out;
        }
        if self.silent_for > 0 {
            self.silent_for -= 1;
            self.silenced_rounds += 1;
            return &self.out;
        }
        // the context changed underneath the index (a new request): rebuild it
        let changed = self.indexed > context.len()
            || (self.indexed != 0 && self.key_at(context, self.indexed) != self.last_key);
        if changed {
            self.clear_index();
            self.indexed = 0;
        }
        self.extend(context);
        self.last_key = self.key_at(context, self.indexed);
        let tail = self.key_at(context, context.len());
        let positions = match self.index.get(&tail) {
            Some(p) => p,
            None => return &self.out,
        };
        if positions.is_empty() {
            return &self.out;
        }
        let mut best_end: i64 = -1;
        let mut best_len: i64 = 0;
        let mut i = positions.len();
        while i > 0 {
            i -= 1;
            let end = positions[i] as i64 + 1;
            if end >= context.len() as i64 {
                continue;
            }
            let length = self.match_length(context, end as usize);
            if length > best_len {
                best_len = length;
                best_end = end;
                if length >= self.params.max_extension {
                    break;
                }
            }
        }
        self.last_confident = false;
        self.last_match = best_len;
        if best_end < 0 || best_len < self.params.min_match {
            return &self.out;
        }
        self.last_confident = best_len >= self.params.confident_match;
        let from: usize = best_end as usize;
        let to = context.len().min(from.saturating_add(max_draft as usize));
        self.out.extend_from_slice(&context[from..to]);
        if !self.out.is_empty() {
            self.proposals += 1;
            self.proposed_tokens += self.out.len() as i64;
        }
        &self.out
    }

    pub fn observe(&mut self, proposed: i64, accepted: i64) {
        self.judged_tokens += proposed;
        self.accepted_tokens += accepted;
        if proposed <= 0 {
            return;
        }
        self.recent.push(accepted);
        if self.recent.len() > self.params.window {
            let drop = self.recent.len() - self.params.window;
            self.recent.copy_within(drop.., 0);
            self.recent.truncate(self.params.window);
        }
        if self.recent.len() >= self.params.window {
            if let Some(&most) = self.recent.iter().max() {
                if most == 0 {
                    self.silent_for = self.params.silence_rounds;
                    self.recent.clear();
                }
            }
        }
    }
}

impl Proposer for SuffixLookup {
    fn propose<'a>(&'a mut self, context: &[u32], max_draft: i64) -> &'a [u32] {
        SuffixLookup::propose(self, context, max_draft)
    }

    fn last_match(&self) -> i64 {
        self.last_match
    }

    fn observe(&mut self, proposed: i64, accepted: i64) {
        SuffixLookup::observe(self, proposed, accepted);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A corpus of recent replies (Tundra's corpus draft): a ring of tokens with an n-gram index. A stream's
/// suffix that matches at least `min_match` tokens in the corpus proposes the continuation.
#[derive(Clone, Debug)]
pub struct Corpus {
    pub tokens: Vec<u32>,
    pub index: HashMap<Key, Vec<u32>>,
    pub ngram: usize,
    pub cap: usize,
    pub indexed: usize,
}

impl Corpus {
    pub fn new(ngram: usize, cap: usize) -> Corpus {
        Corpus {
            tokens: Vec::new(),
            index: HashMap::new(),
            ngram: ngram.clamp(1, MAX_NGRAM),
            cap: cap.max(1024),
            indexed: 0,
        }
    }

    fn key_at(&self, tokens: &[u32], end: usize) -> Key {
        let mut key: Key = [u32::MAX; MAX_NGRAM];
        let n = self.ngram;
        key[0..n].copy_from_slice(&tokens[end - n..end]);
        key
    }

    /// Append a reply's tokens; the oldest half is dropped when the ring is full.
    pub fn append(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        self.tokens.extend_from_slice(tokens);
        if self.tokens.len() > self.cap {
            let drop = self.tokens.len() - self.cap / 2;
            self.tokens.drain(..drop);
            self.index.clear();
            self.indexed = 0;
        }
        let n = self.ngram;
        let mut position = self.indexed.max(n - 1);
        while position < self.tokens.len() {
            let key = self.key_at(&self.tokens, position + 1);
            self.index.entry(key).or_default().push(position as u32);
            position += 1;
        }
        self.indexed = self.tokens.len();
    }

    /// The longest suffix of `context` that matches the corpus (at least `min_match` tokens), and the
    /// continuation after it; returns the match length (0: no match).
    pub fn lookup(
        &self,
        context: &[u32],
        min_match: i64,
        max_extension: i64,
        max_draft: i64,
        out: &mut Vec<u32>,
    ) -> i64 {
        out.clear();
        let n = self.ngram;
        if max_draft <= 0 || context.len() < n + 1 || self.tokens.len() < n + 1 {
            return 0;
        }
        let tail = self.key_at(context, context.len());
        let Some(positions) = self.index.get(&tail) else {
            return 0;
        };
        let mut best_end: i64 = -1;
        let mut best_len: i64 = 0;
        for &p in positions.iter().rev() {
            let end = p as i64 + 1;
            if end >= self.tokens.len() as i64 {
                continue;
            }
            let length = match_length(context, &self.tokens, end as usize, max_extension);
            if length > best_len {
                best_len = length;
                best_end = end;
                if length >= max_extension {
                    break;
                }
            }
        }
        if best_end < 0 || best_len < min_match {
            return 0;
        }
        let from = best_end as usize;
        let to = self.tokens.len().min(from + max_draft as usize);
        out.extend_from_slice(&self.tokens[from..to]);
        best_len
    }
}

/// How many tokens of `context`'s tail match `corpus[..end]` backwards, at most `limit`.
fn match_length(context: &[u32], corpus: &[u32], end: usize, limit: i64) -> i64 {
    let mut length: i64 = 0;
    let max = limit.min(end as i64).min(context.len() as i64);
    while length < max {
        if context[context.len() - 1 - length as usize] == corpus[end - 1 - length as usize] {
            length += 1;
        } else {
            break;
        }
    }
    length
}

/// A proposer over the shared corpus of recent replies (Tundra's corpus draft).
pub struct CorpusProposer {
    pub corpus: std::sync::Arc<std::sync::Mutex<Corpus>>,
    pub min_match: i64,
    pub max_extension: i64,
    pub out: Vec<u32>,
    pub last_match: i64,
    pub proposals: i64,
    pub proposed_tokens: i64,
    pub accepted_tokens: i64,
}

impl CorpusProposer {
    pub fn new(
        corpus: std::sync::Arc<std::sync::Mutex<Corpus>>,
        min_match: i64,
        max_extension: i64,
    ) -> CorpusProposer {
        CorpusProposer {
            corpus,
            min_match,
            max_extension,
            out: Vec::new(),
            last_match: 0,
            proposals: 0,
            proposed_tokens: 0,
            accepted_tokens: 0,
        }
    }

    pub fn propose(&mut self, context: &[u32], max_draft: i64) -> &[u32] {
        let c = self.corpus.lock().unwrap_or_else(|e| e.into_inner());
        self.last_match = c.lookup(context, self.min_match, self.max_extension, max_draft, &mut self.out);
        if self.last_match > 0 {
            self.proposals += 1;
            self.proposed_tokens += self.out.len() as i64;
        }
        &self.out
    }

    pub fn observe(&mut self, proposed: i64, accepted: i64) {
        self.proposed_tokens += 0;
        self.accepted_tokens += accepted;
        let _ = proposed;
    }
}

impl Proposer for CorpusProposer {
    fn propose<'a>(&'a mut self, context: &[u32], max_draft: i64) -> &'a [u32] {
        CorpusProposer::propose(self, context, max_draft)
    }

    fn last_match(&self) -> i64 {
        self.last_match
    }

    fn observe(&mut self, proposed: i64, accepted: i64) {
        CorpusProposer::observe(self, proposed, accepted);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corpus_proposes_the_continuation_after_a_repeated_suffix() {
        let mut c = Corpus::new(3, 4096);
        c.append(&[10, 11, 12, 13, 14, 15, 16]);
        let mut out = Vec::new();
        let ctx = [1, 2, 3, 10, 11, 12, 13];
        let len = c.lookup(&ctx, 4, 64, 4, &mut out);
        assert_eq!(len, 4);
        assert_eq!(out, vec![14, 15, 16]);
        // a suffix shorter than min_match proposes nothing
        let ctx = [1, 2, 3, 10, 11];
        let len = c.lookup(&ctx, 4, 64, 4, &mut out);
        assert_eq!(len, 0);
        assert!(out.is_empty());
    }

    #[test]
    fn corpus_drops_the_oldest_half_when_full() {
        let mut c = Corpus::new(2, 1024);
        c.append(&vec![7u32; 1024]);
        c.append(&[8, 9, 10]);
        assert!(c.tokens.len() <= 1024);
        assert_eq!(&c.tokens[c.tokens.len() - 3..], &[8, 9, 10]);
    }

    #[test]
    fn suffix_lookup_copies_the_continuation_after_a_repeated_ngram() {
        let mut s = SuffixLookup::init(Params { ngram: 2, min_match: 2, ..Default::default() }).unwrap();
        let ctx = [1u32, 2, 3, 4, 5, 9, 1, 2, 3];
        let got = s.propose(&ctx, 3);
        assert_eq!(got, &[4, 5, 9]);
        assert_eq!(s.last_match, 3);
    }
}
