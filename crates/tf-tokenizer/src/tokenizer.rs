//! DeepSeek-V4.1's tokenizer.json, read and driven as Hugging Face `tokenizers` does.
//!
//! Mirrors `zig/src/families/deepseek_v41/serve/tokenizer.zig`.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::Mutex;

use serde_json::Value;

use crate::encoder::Encoder;
use crate::unicode;

/// The 32-bit id of a token; ids past the vocabulary decode to nothing.
pub type Id = u32;

/// A byte the vocabulary has no token for.
pub const MISSING: Id = u32::MAX - 1;

pub const L: u8 = 1;
pub const M: u8 = 2;
pub const N: u8 = 4;
pub const P: u8 = 8;
pub const S: u8 = 16;
pub const WS: u8 = 32;
pub const CJK: u8 = 64;
pub const CRLF: u8 = 128;

/// Classes of every code point below `TABLE_END`; the rest are looked up.
const TABLE_END: usize = 0x30000;

fn class_of(cp: u32) -> u8 {
    let mut f = 0u8;
    let cat = 1u32 << unicode::category(cp);
    if cat & unicode::LETTER != 0 {
        f |= L;
    }
    if cat & unicode::MARK != 0 {
        f |= M;
    }
    if cat & unicode::NUMBER != 0 {
        f |= N;
    }
    if cat & unicode::PUNCTUATION != 0 {
        f |= P;
    }
    if cat & unicode::SYMBOL != 0 {
        f |= S;
    }
    if unicode::is_space(cp) {
        f |= WS;
    }
    if (0x4E00..=0x9FA5).contains(&cp) || (0x3040..=0x30FF).contains(&cp) {
        f |= CJK;
    }
    if cp == 0x0D || cp == 0x0A {
        f |= CRLF;
    }
    f
}

/// GPT-2's byte alphabet: printable Latin-1 maps to itself, the other 68 bytes to U+0100 onwards.
fn byte_chars_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut next = 256u32;
    for b in 0..256usize {
        let printable = (b >= b'!' as usize && b <= b'~' as usize)
            || (b >= 0xA1 && b <= 0xAC)
            || b >= 0xAE;
        table[b] = if printable { b as u32 } else { next };
        if !printable {
            next += 1;
        }
    }
    table
}

const MERGES_EMPTY: u64 = u64::MAX;

/// A merge table entry: (left, right) -> rank and merged id, open addressing on a power-of-two table.
pub struct Merges {
    keys: Vec<u64>,
    vals: Vec<u64>,
    mask: u64,
}

impl Merges {
    pub(crate) fn new(len: usize) -> Self {
        let mut cap: u64 = 16;
        while cap < (len as u64) * 2 {
            cap *= 2;
        }
        Self {
            keys: vec![MERGES_EMPTY; cap as usize],
            vals: vec![0; cap as usize],
            mask: cap - 1,
        }
    }

    #[inline]
    fn slot(&self, key: u64) -> u64 {
        (key.wrapping_mul(0x9E3779B97F4A7C15) >> 40) & self.mask
    }

    pub(crate) fn put(&mut self, left: Id, right: Id, rank: u32, id: Id) {
        let key = ((left as u64) << 32) | right as u64;
        let mut i = self.slot(key);
        while self.keys[i as usize] != MERGES_EMPTY {
            if self.keys[i as usize] == key {
                return; // the first rank wins
            }
            i = (i + 1) & self.mask;
        }
        self.keys[i as usize] = key;
        self.vals[i as usize] = ((rank as u64) << 32) | id as u64;
    }

    #[inline]
    pub fn get(&self, left: Id, right: Id) -> Option<u64> {
        let key = ((left as u64) << 32) | right as u64;
        let mut i = self.slot(key);
        loop {
            let k = self.keys[i as usize];
            if k == key {
                return Some(self.vals[i as usize]);
            }
            if k == MERGES_EMPTY {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }
}

/// Added tokens as a byte trie, matched leftmost-longest.
pub struct Trie {
    first: [u32; 256],
    edges: HashMap<u64, u32>,
    ends: Vec<Option<Id>>, // node 0 is the root
}

impl Trie {
    pub fn new() -> Self {
        Self {
            first: [0; 256],
            edges: HashMap::new(),
            ends: Vec::new(),
        }
    }

    pub(crate) fn insert(&mut self, s: &[u8], id: Id) {
        if s.is_empty() {
            return;
        }
        if self.ends.is_empty() {
            self.ends.push(None);
        }
        let mut node: u32 = 0;
        for (i, &b) in s.iter().enumerate() {
            let next = if i == 0 {
                let cur = self.first[b as usize];
                if cur == 0 {
                    self.ends.push(None);
                    let n = (self.ends.len() - 1) as u32;
                    self.first[b as usize] = n;
                    n
                } else {
                    cur
                }
            } else {
                let key = ((node as u64) << 8) | b as u64;
                if let Some(&v) = self.edges.get(&key) {
                    v
                } else {
                    self.ends.push(None);
                    let n = (self.ends.len() - 1) as u32;
                    self.edges.insert(key, n);
                    n
                }
            };
            node = next;
        }
        if self.ends[node as usize].is_none() {
            self.ends[node as usize] = Some(id);
        }
    }

    /// The leftmost match at or after `from`, longest at its start.
    pub fn next(&self, s: &[u8], from: usize) -> Option<Hit> {
        let mut i = from;
        while i < s.len() {
            let mut node = self.first[s[i] as usize];
            if node == 0 {
                i += 1;
                continue;
            }
            let mut best: Option<Hit> = None;
            let mut j = i + 1;
            loop {
                if let Some(id) = self.ends[node as usize] {
                    best = Some(Hit {
                        start: i,
                        end: j,
                        id,
                    });
                }
                if j == s.len() {
                    break;
                }
                match self.edges.get(&(((node as u64) << 8) | s[j] as u64)) {
                    Some(&n) => node = n,
                    None => break,
                }
                j += 1;
            }
            if let Some(b) = best {
                return Some(b);
            }
            i += 1;
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub start: usize,
    pub end: usize,
    pub id: Id,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerError {
    InvalidTokenizer,
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid tokenizer.json")
    }
}

impl std::error::Error for TokenizerError {}

#[derive(Debug)]
pub enum LoadError {
    Io(std::io::Error),
    InvalidTokenizer,
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "io error: {e}"),
            LoadError::InvalidTokenizer => write!(f, "invalid tokenizer.json"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<std::io::Error> for LoadError {
    fn from(e: std::io::Error) -> Self {
        LoadError::Io(e)
    }
}

impl From<TokenizerError> for LoadError {
    fn from(_: TokenizerError) -> Self {
        LoadError::InvalidTokenizer
    }
}

pub struct Tokenizer {
    /// Every id's decoded bytes: `bytes[offsets[id]..offsets[id + 1]]`.
    bytes: Vec<u8>,
    offsets: Vec<u32>,
    pub(crate) byte_id: [Id; 256],
    pub(crate) merges: Merges,
    pub(crate) raw: Trie,
    pub(crate) normalized: Trie,
    special: Vec<bool>,
    strings: Vec<String>,
    by_string: HashMap<String, Id>,
    classes: Vec<u8>,
    pool: Mutex<Vec<Encoder>>,
}

fn json_int_nonneg(v: &Value) -> Result<u32, TokenizerError> {
    let n = v.as_number().ok_or(TokenizerError::InvalidTokenizer)?;
    if !(n.is_i64() || n.is_u64()) {
        return Err(TokenizerError::InvalidTokenizer);
    }
    let i = n.as_i64().ok_or(TokenizerError::InvalidTokenizer)?;
    if i < 0 {
        return Err(TokenizerError::InvalidTokenizer);
    }
    u32::try_from(i).map_err(|_| TokenizerError::InvalidTokenizer)
}

struct Added {
    id: Id,
    content: String,
    is_special: bool,
    norm: bool,
}

impl Tokenizer {
    pub fn vocab_size(&self) -> u32 {
        (self.offsets.len() - 1) as u32
    }

    /// Loads `dir/tokenizer.json` (or the file itself when `path` ends in `.json`).
    pub fn load(path: impl AsRef<Path>) -> Result<Tokenizer, LoadError> {
        let p = path.as_ref();
        let file = if p.to_string_lossy().ends_with(".json") {
            p.to_path_buf()
        } else {
            p.join("tokenizer.json")
        };
        let text = std::fs::read_to_string(file)?;
        Ok(Self::parse(&text)?)
    }

    pub fn parse(json_text: &str) -> Result<Tokenizer, TokenizerError> {
        let doc: Value =
            serde_json::from_str(json_text).map_err(|_| TokenizerError::InvalidTokenizer)?;
        let doc_obj = doc.as_object().ok_or(TokenizerError::InvalidTokenizer)?;
        let model = doc_obj
            .get("model")
            .and_then(|v| v.as_object())
            .ok_or(TokenizerError::InvalidTokenizer)?;
        let vocab = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or(TokenizerError::InvalidTokenizer)?;
        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_array())
            .ok_or(TokenizerError::InvalidTokenizer)?;
        let added: &[Value] = match doc_obj.get("added_tokens") {
            None => &[],
            Some(Value::Array(a)) => a.as_slice(),
            Some(_) => return Err(TokenizerError::InvalidTokenizer),
        };

        let mut added_info: Vec<Added> = Vec::with_capacity(added.len());
        for x in added {
            let obj = x
                .as_object()
                .ok_or(TokenizerError::InvalidTokenizer)?;
            let id_v = obj
                .get("id")
                .ok_or(TokenizerError::InvalidTokenizer)?;
            let id = json_int_nonneg(id_v)?;
            let content = obj
                .get("content")
                .and_then(|v| v.as_str())
                .ok_or(TokenizerError::InvalidTokenizer)?;
            let is_special = matches!(obj.get("special"), Some(Value::Bool(true)));
            let norm = match obj.get("normalized") {
                Some(Value::Bool(b)) => *b,
                Some(_) => false,
                None => !is_special,
            };
            if matches!(obj.get("single_word"), Some(Value::Bool(true))) {
                return Err(TokenizerError::InvalidTokenizer);
            }
            added_info.push(Added {
                id,
                content: content.to_string(),
                is_special,
                norm,
            });
        }

        let mut size: usize = 0;
        for (_k, v) in vocab.iter() {
            let id = json_int_nonneg(v)?;
            size = size.max(id as usize + 1);
        }
        for a in &added_info {
            size = size.max(a.id as usize + 1);
        }

        let mut strings: Vec<String> = vec![String::new(); size];
        let mut by_string: HashMap<String, Id> =
            HashMap::with_capacity(vocab.len() + added_info.len());
        for (k, v) in vocab.iter() {
            let id = json_int_nonneg(v)?;
            strings[id as usize] = k.clone();
            by_string.insert(k.clone(), id);
        }
        let mut special = vec![false; size];
        let mut raw = Trie::new();
        let mut normalized = Trie::new();
        for a in added_info {
            strings[a.id as usize] = a.content.clone();
            by_string.insert(a.content.clone(), a.id);
            special[a.id as usize] = a.is_special;
            if a.norm {
                normalized.insert(a.content.as_bytes(), a.id);
            } else {
                raw.insert(a.content.as_bytes(), a.id);
            }
        }

        // decoded bytes: a token whose characters are all in the byte alphabet maps through it, else its own UTF-8
        let byte_chars = byte_chars_table();
        let mut char_byte = [-1i16; 0x144];
        for (b, &cp) in byte_chars.iter().enumerate() {
            char_byte[cp as usize] = b as i16;
        }
        let mut offsets: Vec<u32> = Vec::with_capacity(size + 1);
        let mut bytes: Vec<u8> = Vec::new();
        for piece in &strings {
            offsets.push(bytes.len() as u32);
            let start = bytes.len();
            let mut ok = true;
            for ch in piece.chars() {
                let cp = ch as usize;
                if cp >= 0x144 || char_byte[cp] < 0 {
                    ok = false;
                    break;
                }
                bytes.push(char_byte[cp] as u8);
            }
            if !ok {
                bytes.truncate(start);
                bytes.extend_from_slice(piece.as_bytes());
            }
        }
        offsets.push(bytes.len() as u32);

        let mut byte_id = [MISSING; 256];
        let mut buf = [0u8; 4];
        for (b, &cp) in byte_chars.iter().enumerate() {
            let ch = char::from_u32(cp).expect("byte char");
            let s = ch.encode_utf8(&mut buf);
            byte_id[b] = by_string.get(s).copied().unwrap_or(MISSING);
        }

        let mut merges = Merges::new(merges_arr.len());
        let mut joined = String::new();
        for (rank, m) in merges_arr.iter().enumerate() {
            let (left, right): (&str, &str) = match m {
                Value::String(pair) => {
                    let sp = pair.find(' ').ok_or(TokenizerError::InvalidTokenizer)?;
                    (&pair[..sp], &pair[sp + 1..])
                }
                Value::Array(pair) => {
                    if pair.len() != 2 {
                        return Err(TokenizerError::InvalidTokenizer);
                    }
                    let l = pair[0]
                        .as_str()
                        .ok_or(TokenizerError::InvalidTokenizer)?;
                    let r = pair[1]
                        .as_str()
                        .ok_or(TokenizerError::InvalidTokenizer)?;
                    (l, r)
                }
                _ => return Err(TokenizerError::InvalidTokenizer),
            };
            joined.clear();
            joined.push_str(left);
            joined.push_str(right);
            let l = *by_string
                .get(left)
                .ok_or(TokenizerError::InvalidTokenizer)?;
            let r = *by_string
                .get(right)
                .ok_or(TokenizerError::InvalidTokenizer)?;
            let id = *by_string
                .get(joined.as_str())
                .ok_or(TokenizerError::InvalidTokenizer)?;
            merges.put(l, r, rank as u32, id);
        }

        let mut classes = vec![0u8; TABLE_END];
        for (cp, c) in classes.iter_mut().enumerate() {
            *c = if (0xD800..=0xDFFF).contains(&cp) {
                0
            } else {
                class_of(cp as u32)
            };
        }

        Ok(Tokenizer {
            bytes,
            offsets,
            byte_id,
            merges,
            raw,
            normalized,
            special,
            strings,
            by_string,
            classes,
            pool: Mutex::new(Vec::new()),
        })
    }

    /// An id's bytes as the ByteLevel decoder gives them (possibly part of a character).
    #[inline]
    pub fn token_bytes(&self, id: Id) -> &[u8] {
        if id as usize >= self.offsets.len() - 1 {
            return &[];
        }
        let a = self.offsets[id as usize] as usize;
        let b = self.offsets[id as usize + 1] as usize;
        &self.bytes[a..b]
    }

    /// The id of a whole token string (`convert_tokens_to_ids`).
    pub fn token_id(&self, piece: &str) -> Option<Id> {
        self.by_string.get(piece).copied()
    }

    pub fn token_string(&self, id: Id) -> &str {
        self.strings.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    pub fn is_special(&self, id: Id) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }

    #[inline]
    pub fn class(&self, cp: u32) -> u8 {
        if (cp as usize) < TABLE_END {
            self.classes[cp as usize]
        } else {
            class_of(cp)
        }
    }

    /// `encode(text)` into a new vector of ids (through a pooled encoder).
    pub fn encode_alloc(&self, text: &[u8]) -> Vec<Id> {
        let enc = {
            let mut pool = self.pool.lock().unwrap();
            pool.pop()
        };
        let mut enc = enc.unwrap_or_else(Encoder::new);
        let mut out = Vec::new();
        enc.encode(self, text, &mut out);
        self.pool.lock().unwrap().push(enc);
        out
    }

    /// `decode(ids, skip_special_tokens=False)`: every id's bytes, then invalid UTF-8 as U+FFFD.
    pub fn decode_alloc(&self, ids: &[Id]) -> Vec<u8> {
        let mut d = Detokenizer::new();
        let mut out = Vec::new();
        for &id in ids {
            d.push(self, id, &mut out);
        }
        d.flush(&mut out);
        out
    }
}

/// Text from ids a token at a time, equal to decoding all at once; invalid maximal subparts become U+FFFD.
pub struct Detokenizer {
    held: [u8; 4],
    n: u8,
}

impl Detokenizer {
    pub fn new() -> Self {
        Self {
            held: [0; 4],
            n: 0,
        }
    }

    /// Appends the text `id` completes to `out`.
    pub fn push(&mut self, tok: &Tokenizer, id: Id, out: &mut Vec<u8>) {
        let b = tok.token_bytes(id);
        if b.is_empty() {
            return;
        }
        if self.n == 0 && std::str::from_utf8(b).is_ok() {
            out.extend_from_slice(b); // the common case
            return;
        }
        for &x in b {
            self.byte(x, out);
        }
    }

    /// Whether a character is waiting for its next bytes.
    pub fn pending(&self) -> bool {
        self.n > 0
    }

    pub(crate) fn byte(&mut self, x: u8, out: &mut Vec<u8>) {
        self.held[self.n as usize] = x;
        self.n += 1;
        while self.n > 0 {
            match scan_prefix(&self.held[..self.n as usize]) {
                Scan::Incomplete => return,
                Scan::Char(len) => {
                    out.extend_from_slice(&self.held[..len]);
                    self.drop(len);
                }
                Scan::Invalid(len) => {
                    out.extend_from_slice("\u{FFFD}".as_bytes());
                    self.drop(len);
                }
            }
        }
    }

    fn drop(&mut self, len: usize) {
        let n = self.n as usize;
        self.held.copy_within(len..n, 0);
        self.n = (n - len) as u8;
    }

    /// The end of the stream: a character still incomplete is one U+FFFD.
    pub fn flush(&mut self, out: &mut Vec<u8>) {
        if self.n > 0 {
            out.extend_from_slice("\u{FFFD}".as_bytes());
        }
        self.n = 0;
    }
}

impl Default for Detokenizer {
    fn default() -> Self {
        Self::new()
    }
}

enum Scan {
    Char(usize),
    Invalid(usize),
    Incomplete,
}

/// The sequence at the start of `s`: a whole character, an invalid maximal subpart, or a prefix still open.
fn scan_prefix(s: &[u8]) -> Scan {
    let b = s[0];
    if b < 0x80 {
        return Scan::Char(1);
    }
    let mut lo: u8 = 0x80;
    let mut hi: u8 = 0xBF;
    let need: usize = match b {
        0xC2..=0xDF => 1,
        0xE0..=0xEF => 2,
        0xF0..=0xF4 => 3,
        _ => return Scan::Invalid(1),
    };
    if b == 0xE0 {
        lo = 0xA0;
    }
    if b == 0xED {
        hi = 0x9F;
    }
    if b == 0xF0 {
        lo = 0x90;
    }
    if b == 0xF4 {
        hi = 0x8F;
    }
    for j in 1..=need {
        if j >= s.len() {
            return Scan::Incomplete;
        }
        if s[j] < lo || s[j] > hi {
            return Scan::Invalid(j);
        }
        lo = 0x80;
        hi = 0xBF;
    }
    Scan::Char(need + 1)
}
