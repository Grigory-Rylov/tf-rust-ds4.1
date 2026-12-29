//! DeepSeek-V4.1's encoder: pre-tokenizer splits and byte-level BPE.
//!
//! Mirrors `zig/src/families/deepseek_v41/serve/encoder.zig`.

use std::borrow::Cow;

use crate::tokenizer::{Tokenizer, CJK, CRLF, L, M, MISSING, N, P, S, WS};
use crate::unicode;

const CACHE_SLOTS: usize = 1 << 15;
const KEY_MAX: usize = 22;
const IDS_MAX: usize = 8;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Slot {
    key: [u8; KEY_MAX],
    key_len: u8,
    n: u8,
    ids: [u32; IDS_MAX],
}

const EMPTY_SLOT: Slot = Slot {
    key: [0; KEY_MAX],
    key_len: 0xFF,
    n: 0,
    ids: [0; IDS_MAX],
};

/// A merge waiting in the heap: ordered by rank, then position.
#[derive(Clone, Copy)]
struct Pending {
    key: u64,
    id: u32,
}

fn heap_push(heap: &mut Vec<Pending>, p: Pending) {
    heap.push(p);
    let mut i = heap.len() - 1;
    while i > 0 {
        let parent = (i - 1) / 2;
        if heap[parent].key <= p.key {
            break;
        }
        heap[i] = heap[parent];
        i = parent;
    }
    heap[i] = p;
}

fn heap_pop(heap: &mut Vec<Pending>) -> Option<Pending> {
    let len = heap.len();
    if len == 0 {
        return None;
    }
    let top = heap[0];
    let last = heap[len - 1];
    heap.truncate(len - 1);
    let n = len - 1;
    if n == 0 {
        return Some(top);
    }
    let mut i = 0usize;
    loop {
        let l = 2 * i + 1;
        if l >= n {
            break;
        }
        let c = if l + 1 < n && heap[l + 1].key < heap[l].key {
            l + 1
        } else {
            l
        };
        if heap[c].key >= last.key {
            break;
        }
        heap[i] = heap[c];
        i = c;
    }
    heap[i] = last;
    Some(top)
}

/// One thread's encoding state: BPE scratch and a direct-mapped cache of short pieces' ids.
pub struct Encoder {
    cache: Vec<Slot>,
    sym: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    heap: Vec<Pending>,
}

impl Encoder {
    pub fn new() -> Self {
        Self {
            cache: vec![EMPTY_SLOT; CACHE_SLOTS],
            sym: Vec::new(),
            prev: Vec::new(),
            next: Vec::new(),
            heap: Vec::new(),
        }
    }

    /// Appends the ids of `text` to `out`. Invalid UTF-8 reads as U+FFFD.
    pub fn encode(&mut self, tok: &Tokenizer, text: &[u8], out: &mut Vec<u32>) {
        let valid: Cow<[u8]> = if std::str::from_utf8(text).is_ok() {
            Cow::Borrowed(text)
        } else {
            Cow::Owned(String::from_utf8_lossy(text).into_owned().into_bytes())
        };
        let valid = valid.as_ref();
        let mut done = 0usize;
        let mut at = 0usize;
        while let Some(hit) = tok.raw.next(valid, at) {
            self.normalized_pass(tok, &valid[done..hit.start], out);
            out.push(hit.id);
            done = hit.end;
            at = hit.end;
        }
        self.normalized_pass(tok, &valid[done..], out);
    }

    fn normalized_pass(&mut self, tok: &Tokenizer, s: &[u8], out: &mut Vec<u32>) {
        let mut done = 0usize;
        while let Some(hit) = tok.normalized.next(s, done) {
            self.digits(tok, &s[done..hit.start], out);
            out.push(hit.id);
            done = hit.end;
        }
        self.digits(tok, &s[done..], out);
    }

    /// Split 1: `\p{N}{1,3}` isolated.
    fn digits(&mut self, tok: &Tokenizer, s: &[u8], out: &mut Vec<u32>) {
        let mut gap = 0usize;
        let mut i = 0usize;
        while i < s.len() {
            let d = unicode::decode_at(s, i);
            if tok.class(d.0) & N == 0 {
                i += d.1;
                continue;
            }
            self.cjk(tok, &s[gap..i], out);
            let mut j = i;
            let mut count = 0usize;
            while j < s.len() && count < 3 {
                let x = unicode::decode_at(s, j);
                if tok.class(x.0) & N == 0 {
                    break;
                }
                j += x.1;
                count += 1;
            }
            self.piece(tok, &s[i..j], out);
            i = j;
            gap = j;
        }
        self.cjk(tok, &s[gap..], out);
    }

    /// Split 2: the CJK and kana runs isolated.
    fn cjk(&mut self, tok: &Tokenizer, s: &[u8], out: &mut Vec<u32>) {
        if s.is_empty() {
            return;
        }
        let mut gap = 0usize;
        let mut i = 0usize;
        while i < s.len() {
            if s[i] < 0xE3 || s[i] > 0xE9 {
                i += unicode::decode_at(s, i).1;
                continue;
            }
            let d = unicode::decode_at(s, i);
            if tok.class(d.0) & CJK == 0 {
                i += d.1;
                continue;
            }
            self.words(tok, &s[gap..i], out);
            let mut j = i + d.1;
            while j < s.len() {
                let x = unicode::decode_at(s, j);
                if tok.class(x.0) & CJK == 0 {
                    break;
                }
                j += x.1;
            }
            self.words(tok, &s[i..j], out);
            i = j;
            gap = j;
        }
        self.words(tok, &s[gap..], out);
    }

    /// Split 3: the word regex, leftmost-first, as matches and the gaps between them.
    fn words(&mut self, tok: &Tokenizer, s: &[u8], out: &mut Vec<u32>) {
        if s.is_empty() {
            return;
        }
        let mut gap = 0usize;
        let mut i = 0usize;
        while i < s.len() {
            let end = match match_at(tok, s, i) {
                Some(end) => end,
                None => {
                    i += unicode::decode_at(s, i).1;
                    continue;
                }
            };
            if gap < i {
                self.piece(tok, &s[gap..i], out);
            }
            self.piece(tok, &s[i..end], out);
            i = end;
            gap = end;
        }
        if gap < s.len() {
            self.piece(tok, &s[gap..], out);
        }
    }

    /// A piece's BPE ids, through the cache.
    fn piece(&mut self, tok: &Tokenizer, s: &[u8], out: &mut Vec<u32>) {
        if s.len() == 1 {
            let id = tok.byte_id[s[0] as usize];
            if id != MISSING {
                out.push(id);
            }
            return;
        }
        if s.len() <= KEY_MAX {
            let idx = (hash_of(s) & ((CACHE_SLOTS - 1) as u64)) as usize;
            let slot = &self.cache[idx];
            if slot.key_len as usize == s.len() && &slot.key[..s.len()] == s {
                out.extend_from_slice(&slot.ids[..slot.n as usize]);
                return;
            }
            let before = out.len();
            self.bpe(tok, s, out);
            let got_len = out.len() - before;
            if got_len <= IDS_MAX {
                let slot = &mut self.cache[idx];
                slot.key[..s.len()].copy_from_slice(s);
                slot.key_len = s.len() as u8;
                slot.n = got_len as u8;
                slot.ids[..got_len].copy_from_slice(&out[before..]);
            }
            return;
        }
        self.bpe(tok, s, out);
    }

    /// `tokenizers`' `Word::merge_all`: a min-heap of (rank, position) merges, stale ones skipped.
    fn bpe(&mut self, tok: &Tokenizer, s: &[u8], out: &mut Vec<u32>) {
        let n = s.len();
        let m = &tok.merges;
        self.sym.resize(n, 0);
        self.prev.resize(n, 0);
        self.next.resize(n, 0);
        let sym = &mut self.sym;
        let prev = &mut self.prev;
        let next = &mut self.next;
        let heap = &mut self.heap;
        for (i, &b) in s.iter().enumerate() {
            sym[i] = tok.byte_id[b as usize];
            prev[i] = if i == 0 { NONE } else { (i - 1) as u32 };
            next[i] = if i + 1 == n { NONE } else { (i + 1) as u32 };
        }
        heap.clear();
        for i in 0..n.saturating_sub(1) {
            if let Some(v) = m.get(sym[i], sym[i + 1]) {
                heap_push(
                    heap,
                    Pending {
                        key: ((v >> 32) << 32) | i as u64,
                        id: v as u32,
                    },
                );
            }
        }
        while let Some(top) = heap_pop(heap) {
            let pos = top.key as u32;
            if sym[pos as usize] == NONE {
                continue;
            }
            let right = next[pos as usize];
            if right == NONE {
                continue;
            }
            let v = match m.get(sym[pos as usize], sym[right as usize]) {
                Some(v) => v,
                None => continue,
            };
            if v as u32 != top.id {
                continue;
            }
            sym[pos as usize] = top.id;
            sym[right as usize] = NONE;
            next[pos as usize] = next[right as usize];
            if next[right as usize] != NONE {
                prev[next[right as usize] as usize] = pos;
            }
            if prev[pos as usize] != NONE {
                let p = prev[pos as usize] as usize;
                if let Some(pv) = m.get(sym[p], sym[pos as usize]) {
                    heap_push(
                        heap,
                        Pending {
                            key: ((pv >> 32) << 32) | p as u64,
                            id: pv as u32,
                        },
                    );
                }
            }
            if next[pos as usize] != NONE {
                let nx = next[pos as usize] as usize;
                if let Some(nv) = m.get(sym[pos as usize], sym[nx]) {
                    heap_push(
                        heap,
                        Pending {
                            key: ((nv >> 32) << 32) | pos as u64,
                            id: nv as u32,
                        },
                    );
                }
            }
        }
        let mut i = 0u32;
        while i != NONE {
            let v = sym[i as usize];
            if v != MISSING {
                out.push(v);
            }
            i = next[i as usize];
        }
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

/// The end of the word regex's match starting at `i`, or `None`.
fn match_at(t: &Tokenizer, s: &[u8], i: usize) -> Option<usize> {
    let c0 = unicode::decode_at(s, i);
    let f0 = t.class(c0.0);
    let j = i + c0.1;
    let c1 = if j < s.len() {
        Some(unicode::decode_at(s, j))
    } else {
        None
    };
    let f1 = c1.map(|c| t.class(c.0)).unwrap_or(0);
    // [!-/:-@[-`{-~][A-Za-z]+
    if c0.0 < 0x80
        && (0x20..=0x7E).contains(&(c0.0 as u8))
        && !(c0.0 as u8).is_ascii_alphanumeric()
        && c0.0 != b' ' as u32
    {
        if let Some(c1) = c1 {
            if c1.0 < 0x80 && (c1.0 as u8).is_ascii_alphabetic() {
                let mut k = j + 1;
                while k < s.len() && s[k].is_ascii_alphabetic() {
                    k += 1;
                }
                return Some(k);
            }
        }
    }
    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if f0 & (CRLF | L | P | S) == 0 && f1 & (L | M) != 0 {
        return Some(run_of(t, s, j + c1.unwrap().1, L | M));
    }
    if f0 & (L | M) != 0 {
        return Some(run_of(t, s, j, L | M));
    }
    // ' '?[\p{P}\p{S}]+[\r\n]*
    if c0.0 == b' ' as u32 && f1 & (P | S) != 0 {
        let k = run_of(t, s, j + c1.unwrap().1, P | S);
        return Some(run_of(t, s, k, CRLF));
    }
    if f0 & (P | S) != 0 {
        let k = run_of(t, s, j, P | S);
        return Some(run_of(t, s, k, CRLF));
    }
    if f0 & WS == 0 {
        return None;
    }
    // \s*[\r\n]+ | \s+(?!\S) | \s+
    let mut last_crlf: Option<usize> = if f0 & CRLF != 0 { Some(i) } else { None };
    let mut last_start = i;
    let mut k = j;
    while k < s.len() {
        let x = unicode::decode_at(s, k);
        let fx = t.class(x.0);
        if fx & WS == 0 {
            break;
        }
        if fx & CRLF != 0 {
            last_crlf = Some(k);
        }
        last_start = k;
        k += x.1;
    }
    if let Some(p) = last_crlf {
        return Some(p + 1);
    }
    if k == s.len() {
        return Some(k);
    }
    if last_start > i {
        return Some(last_start);
    }
    Some(k)
}

#[inline]
fn run_of(t: &Tokenizer, s: &[u8], from: usize, mask: u8) -> usize {
    let mut k = from;
    while k < s.len() {
        let x = unicode::decode_at(s, k);
        if t.class(x.0) & mask == 0 {
            break;
        }
        k += x.1;
    }
    k
}

/// Cache hash; only selects a slot, so any good 64-bit hash is correct.
fn hash_of(s: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
