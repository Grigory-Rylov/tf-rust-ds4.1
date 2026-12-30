//! Snapshot eviction order, excluding entries borrowed by unfinished prompt passes.

use crate::prompt_cache::{Entry, Store};

pub fn victim_but(s: &Store, skip: Option<*mut Entry>, prompt: &[u32], born: u32) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, &p) in s.entries.iter().enumerate() {
        let e = unsafe { &*p };
        if e.borrowers > 0 || e.shared || e.branched || skip == Some(p) || is_active_rewind(s, e, prompt) {
            continue;
        }
        // a longer request's tokens extend it
        let now = born > e.born
            && prompt.len() > e.tokens.len()
            && prompt[..e.tokens.len()] == e.tokens[..];
        let best_used = best.map(|b| unsafe { (*s.entries[b]).used });
        if (now || extended(s, p as *const Entry))
            && best_used.map_or(true, |u| e.used < u)
        {
            best = Some(i);
        }
    }
    if let Some(i) = best {
        return Some(i);
    }
    let mut oldest: Option<usize> = None;
    for (i, &p) in s.entries.iter().enumerate() {
        let e = unsafe { &*p };
        if e.borrowers == 0
            && skip != Some(p)
            && oldest.map_or(true, |o| before(s, e, unsafe { &*s.entries[o] }, prompt))
        {
            oldest = Some(i);
        }
    }
    oldest
}

/// Only live continuations make a prefix a branch point or a superseded state.
pub fn extended(s: &Store, e: *const Entry) -> bool {
    let e = unsafe { &*e };
    for &p in &s.entries {
        if p as *const Entry == e as *const Entry {
            continue;
        }
        let o = unsafe { &*p };
        if !o.expired
            && o.born > e.born
            && o.tokens.len() > e.tokens.len()
            && o.tokens[..e.tokens.len()] == e.tokens[..]
        {
            return true;
        }
    }
    false
}

fn before(s: &Store, e: &Entry, o: &Entry, prompt: &[u32]) -> bool {
    let e_rewind = is_active_rewind(s, e, prompt);
    let o_rewind = is_active_rewind(s, o, prompt);
    if e_rewind != o_rewind {
        o_rewind
    } else {
        e.used < o.used
    }
}

fn is_active_rewind(s: &Store, e: &Entry, prompt: &[u32]) -> bool {
    !e.expired
        && e.at == s.active_rewind_at
        && e.tokens.len() <= prompt.len()
        && e.tokens[..] == prompt[..e.tokens.len()]
}
