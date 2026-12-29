//! DSML markup in DeepSeek-V4.1 replies: Python-exact whitespace, tag and header matchers over a growing text.
//!
//! Mirrors `zig/src/families/deepseek_v41/serve/tool_scan.zig`.

pub const THINK_END: &[u8] = b"</think>";
pub const MARK: &[u8] = b"<\xef\xbd\x9cDSML\xef\xbd\x9c";
pub const MARK_CLOSE: &[u8] = b"</\xef\xbd\x9cDSML\xef\xbd\x9c";
pub const BLOCK_NAMES: &[&[u8]] = &[b"calls", b"tool_calls", b"function_calls"];

/// Text that may still become a calls block's opening tag (with its blank line) is held back.
pub const OPEN_TAGS: [&[u8]; 8] = [
    b"<\xef\xbd\x9cDSML\xef\xbd\x9c calls>",
    b"<\xef\xbd\x9cDSML\xef\xbd\x9ccalls>",
    b"<\xef\xbd\x9cDSML\xef\xbd\x9ctool_calls>",
    b"<\xef\xbd\x9cDSML\xef\xbd\x9cfunction_calls>",
    b"\n\n<\xef\xbd\x9cDSML\xef\xbd\x9c calls>",
    b"\n\n<\xef\xbd\x9cDSML\xef\xbd\x9ccalls>",
    b"\n\n<\xef\xbd\x9cDSML\xef\xbd\x9ctool_calls>",
    b"\n\n<\xef\xbd\x9cDSML\xef\xbd\x9cfunction_calls>",
];

/// The longest a tag can be (an isspace character is up to 3 bytes): searches resume this far back.
pub const TAG_WINDOW: usize = 64;

/// The byte length of the `str.isspace` whitespace character at `i`, else 0.
pub fn py_space(s: &[u8], i: usize) -> usize {
    if i >= s.len() {
        return 0;
    }
    let b = s[i];
    if b < 0x80 {
        return if (9..=13).contains(&b) || (0x1c..=0x20).contains(&b) {
            1
        } else {
            0
        };
    }
    let n = match b {
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf7 => 4,
        _ => return 0,
    };
    if i + n > s.len() {
        return 0;
    }
    let cp = match std::str::from_utf8(&s[i..i + n]) {
        Ok(st) => match st.chars().next() {
            Some(c) => c as u32,
            None => return 0,
        },
        Err(_) => return 0,
    };
    match cp {
        0x85 | 0xa0 | 0x1680 | 0x2000..=0x200a | 0x2028 | 0x2029 | 0x202f | 0x205f | 0x3000 => n,
        _ => 0,
    }
}

/// Bounds of `str.strip()`: strips isspace characters at both ends.
pub fn py_strip_bounds(s: &[u8]) -> (usize, usize) {
    let mut a = 0usize;
    while a < s.len() {
        let n = py_space(s, a);
        if n == 0 {
            break;
        }
        a += n;
    }
    let mut b = s.len();
    while b > a {
        let mut c = b - 1;
        while c > a && s[c] & 0xc0 == 0x80 {
            c -= 1;
        }
        if py_space(s, c) != b - c {
            break;
        }
        b = c;
    }
    (a, b)
}

/// `str.strip()`: strips isspace characters at both ends.
pub fn py_strip(s: &[u8]) -> &[u8] {
    let (a, b) = py_strip_bounds(s);
    &s[a..b]
}

/// `str.rstrip()`: strips isspace characters at the end.
pub fn py_rstrip(s: &[u8]) -> &[u8] {
    let (_, b) = py_strip_bounds(s);
    &s[..b]
}

/// The longest proper prefix of `tag` that `text` ends with.
pub fn partial(text: &[u8], tag: &[u8]) -> usize {
    let mut k = (tag.len() - 1).min(text.len());
    while k > 0 {
        if text.ends_with(&tag[..k]) {
            return k;
        }
        k -= 1;
    }
    0
}

/// Trailing text that may still become a calls block's opening tag.
pub fn hold(text: &[u8]) -> usize {
    let mut most = 0usize;
    for t in OPEN_TAGS {
        most = most.max(partial(text, t));
    }
    most
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Match {
    pub start: usize,
    pub end: usize,
}

pub fn find_from(hay: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from >= hay.len() || needle.is_empty() {
        return None;
    }
    let tail = &hay[from..];
    tail.windows(needle.len())
        .position(|w| w == needle)
        .map(|p| from + p)
}

pub fn rfind_from(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).rposition(|w| w == needle)
}

/// `<｜DSML｜` (or `</｜DSML｜`) at `i`: where the tag's name starts.
fn mark_at(s: &[u8], i: usize, close: bool) -> Option<usize> {
    let m = if close { MARK_CLOSE } else { MARK };
    if s.get(i..).map_or(false, |t| t.starts_with(m)) {
        Some(i + m.len())
    } else {
        None
    }
}

fn word(s: &[u8], at: usize, w: &[u8]) -> Option<usize> {
    if s.get(at..).map_or(false, |t| t.starts_with(w)) {
        Some(at + w.len())
    } else {
        None
    }
}

/// `\s?` + one of `names`: the end of the name, else null (the optional space given back when the name fails).
fn spaced_word(s: &[u8], at: usize, names: &[&[u8]]) -> Option<usize> {
    let sp = py_space(s, at);
    for from in [at + sp, at] {
        for n in names {
            if let Some(e) = word(s, from, n) {
                return Some(e);
            }
        }
        if sp == 0 {
            break;
        }
    }
    None
}

fn spaces(s: &[u8], at: usize) -> usize {
    let mut k = at;
    loop {
        let n = py_space(s, k);
        if n == 0 {
            return k;
        }
        k += n;
    }
}

/// The first `<｜DSML｜\s?(calls|tool_calls|function_calls)>` (or its `</` form) in `s[from..to]`.
pub fn block_tag(s: &[u8], from: usize, to: usize, close: bool) -> Option<Match> {
    if from > to || to > s.len() {
        return None;
    }
    let t = &s[..to];
    let mut i = from;
    while let Some(p) = find_from(t, i, if close { MARK_CLOSE } else { MARK }) {
        let n = mark_at(t, p, close).unwrap();
        if let Some(e) = spaced_word(t, n, BLOCK_NAMES) {
            if e < t.len() && t[e] == b'>' {
                return Some(Match {
                    start: p,
                    end: e + 1,
                });
            }
        }
        i = p + 1;
    }
    None
}

/// A header read at a position: matched, refused, or cut off by the end of the text (it may match later).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Got {
    Ok,
    No,
    More,
}

#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub got: Got,
    pub at: usize,
}

fn word_step(t: &[u8], at: usize, w: &[u8]) -> Step {
    let have = t.get(at..).unwrap_or(b"");
    if have.starts_with(w) {
        return Step {
            got: Got::Ok,
            at: at + w.len(),
        };
    }
    let got = if have.len() < w.len() && w.starts_with(have) {
        Got::More
    } else {
        Got::No
    };
    Step { got, at: 0 }
}

/// `\s?` + one of `names`, three-way.
fn spaced_step(t: &[u8], at: usize, names: &[&[u8]]) -> Step {
    if at >= t.len() {
        return Step {
            got: Got::More,
            at: 0,
        };
    }
    let sp = py_space(t, at);
    let mut more = false;
    for n in names {
        let st = word_step(t, at + sp, n);
        if st.got == Got::Ok {
            return st;
        }
        more = more || st.got == Got::More;
    }
    if sp > 0 {
        for n in names {
            if word_step(t, at, n).got == Got::Ok {
                return word_step(t, at, n);
            }
        }
    }
    Step {
        got: if more { Got::More } else { Got::No },
        at: 0,
    }
}

/// `\s+` (`plus`) or `\s*` then `c`.
fn spaced_char(t: &[u8], at: usize, plus: bool, c: u8) -> Step {
    let sp = spaces(t, at);
    if sp >= t.len() {
        return Step {
            got: Got::More,
            at: 0,
        };
    }
    if plus && sp == at {
        return Step {
            got: Got::No,
            at: 0,
        };
    }
    if t[sp] == c {
        Step {
            got: Got::Ok,
            at: sp + 1,
        }
    } else {
        Step {
            got: Got::No,
            at: 0,
        }
    }
}

/// `\s+` then `w`.
fn spaced_then(t: &[u8], at: usize, w: &[u8]) -> Step {
    let sp = spaces(t, at);
    if sp >= t.len() {
        return Step {
            got: Got::More,
            at: 0,
        };
    }
    if sp == at {
        return Step {
            got: Got::No,
            at: 0,
        };
    }
    word_step(t, sp, w)
}

pub enum Probe<T> {
    Ok(T),
    No,
    More,
}

#[derive(Clone, Debug)]
pub struct Invoke {
    pub m: Match,
    pub name: Vec<u8>,
}

/// `<｜DSML｜\s?invoke\s+name="([^"]*)"\s*>`: the match and the name.
pub fn invoke_at(t: &[u8], p: usize) -> Probe<Invoke> {
    let n = match mark_at(t, p, false) {
        Some(n) => n,
        None => return Probe::No,
    };
    let e = spaced_step(t, n, &[b"invoke"]);
    if e.got != Got::Ok {
        return if e.got == Got::More {
            Probe::More
        } else {
            Probe::No
        };
    }
    let q = spaced_then(t, e.at, b"name=\"");
    if q.got != Got::Ok {
        return if q.got == Got::More {
            Probe::More
        } else {
            Probe::No
        };
    }
    let close = match find_from(t, q.at, b"\"") {
        Some(c) => c,
        None => return Probe::More,
    };
    let gt = spaced_char(t, close + 1, false, b'>');
    if gt.got != Got::Ok {
        return if gt.got == Got::More {
            Probe::More
        } else {
            Probe::No
        };
    }
    Probe::Ok(Invoke {
        m: Match {
            start: p,
            end: gt.at,
        },
        name: t[q.at..close].to_vec(),
    })
}

pub struct Search<T> {
    pub hit: Option<T>,
    pub again: usize,
}

/// The first whole header at/after `from`, and where to search again (first cut-off header, or before a late tag).
pub fn search_heads_invoke(t: &[u8], from: usize) -> Search<Invoke> {
    let mut i = from;
    let mut first_more: Option<usize> = None;
    while let Some(p) = find_from(t, i, MARK) {
        match invoke_at(t, p) {
            Probe::Ok(h) => {
                return Search {
                    hit: Some(h),
                    again: p,
                }
            }
            Probe::More => {
                if first_more.is_none() {
                    first_more = Some(p);
                }
            }
            Probe::No => {}
        }
        i = p + 1;
    }
    Search {
        hit: None,
        again: first_more.unwrap_or_else(|| from.max(t.len().saturating_sub(MARK.len() - 1))),
    }
}

pub fn invoke_open(s: &[u8], from: usize, to: usize) -> Option<Invoke> {
    if from > to {
        return None;
    }
    search_heads_invoke(&s[..to], from).hit
}

pub fn invoke_end(s: &[u8], from: usize, to: usize) -> Option<Match> {
    if from > to {
        return None;
    }
    let t = &s[..to];
    let mut i = from;
    while let Some(p) = find_from(t, i, MARK_CLOSE) {
        let n = mark_at(t, p, true).unwrap();
        if let Some(e) = spaced_word(t, n, &[b"invoke>"]) {
            return Some(Match { start: p, end: e });
        }
        i = p + 1;
    }
    None
}

#[derive(Clone, Debug)]
pub struct ParamHead {
    pub start: usize,
    pub end: usize,
    pub name: Vec<u8>,
    pub string: bool,
}

/// A parameter's opening tag: `<｜DSML｜\s?parameter\s+name="([^"]*)"\s+string="(true|false)"\s*>`.
pub fn param_head_at(t: &[u8], p: usize) -> Probe<ParamHead> {
    let n = match mark_at(t, p, false) {
        Some(n) => n,
        None => return Probe::No,
    };
    let e = spaced_step(t, n, &[b"parameter"]);
    if e.got != Got::Ok {
        return if e.got == Got::More {
            Probe::More
        } else {
            Probe::No
        };
    }
    let q = spaced_then(t, e.at, b"name=\"");
    if q.got != Got::Ok {
        return if q.got == Got::More {
            Probe::More
        } else {
            Probe::No
        };
    }
    let close = match find_from(t, q.at, b"\"") {
        Some(c) => c,
        None => return Probe::More,
    };
    let v = spaced_then(t, close + 1, b"string=\"");
    if v.got != Got::Ok {
        return if v.got == Got::More {
            Probe::More
        } else {
            Probe::No
        };
    }
    let yes = word_step(t, v.at, b"true\"");
    let no = word_step(t, v.at, b"false\"");
    let flag = if yes.got == Got::Ok {
        yes
    } else if no.got == Got::Ok {
        no
    } else {
        return if yes.got == Got::More || no.got == Got::More {
            Probe::More
        } else {
            Probe::No
        };
    };
    let gt = spaced_char(t, flag.at, false, b'>');
    if gt.got != Got::Ok {
        return if gt.got == Got::More {
            Probe::More
        } else {
            Probe::No
        };
    }
    Probe::Ok(ParamHead {
        start: p,
        end: gt.at,
        name: t[q.at..close].to_vec(),
        string: yes.got == Got::Ok,
    })
}

pub fn search_heads_param(t: &[u8], from: usize) -> Search<ParamHead> {
    let mut i = from;
    let mut first_more: Option<usize> = None;
    while let Some(p) = find_from(t, i, MARK) {
        match param_head_at(t, p) {
            Probe::Ok(h) => {
                return Search {
                    hit: Some(h),
                    again: p,
                }
            }
            Probe::More => {
                if first_more.is_none() {
                    first_more = Some(p);
                }
            }
            Probe::No => {}
        }
        i = p + 1;
    }
    Search {
        hit: None,
        again: first_more.unwrap_or_else(|| from.max(t.len().saturating_sub(MARK.len() - 1))),
    }
}

/// The first `</｜DSML｜\s?parameter>` in `t[from..]`.
pub fn param_close(t: &[u8], from: usize) -> Option<Match> {
    if from > t.len() {
        return None;
    }
    let mut i = from;
    while let Some(p) = find_from(t, i, MARK_CLOSE) {
        let n = mark_at(t, p, true).unwrap();
        if let Some(e) = spaced_word(t, n, &[b"parameter>"]) {
            return Some(Match { start: p, end: e });
        }
        i = p + 1;
    }
    None
}

#[derive(Clone, Debug)]
pub struct Param {
    pub name: Vec<u8>,
    pub string: bool,
    pub raw: Vec<u8>,
    pub end: usize,
}

/// The leftmost whole parameter in `s[from..to]` (the lazy value up to the first closing tag).
pub fn param_in(s: &[u8], from: usize, to: usize) -> Option<Param> {
    if from > to {
        return None;
    }
    let t = &s[..to];
    let mut i = from;
    while let Some(p) = find_from(t, i, MARK) {
        if let Probe::Ok(h) = param_head_at(t, p) {
            if let Some(c) = param_close(t, h.end) {
                return Some(Param {
                    name: h.name,
                    string: h.string,
                    raw: t[h.end..c.start].to_vec(),
                    end: c.end,
                });
            }
        }
        i = p + 1;
    }
    None
}
