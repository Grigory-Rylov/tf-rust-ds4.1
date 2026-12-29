//! Cache invalidation is immediate; storage and peer drops wait for a host boundary and the last restore borrower.

use crate::prompt_cache::{Entry, Saved, Store};

/// Called inside backend operations: no destruction, allocation, or peer command is allowed here.
pub fn expired(s: &mut Store, saved: Saved) {
    for &p in &s.entries {
        let e = unsafe { &mut *p };
        if e.saved == saved && !e.expired {
            e.expired = true;
            s.counts.evicted += 1;
            return;
        }
    }
}

/// Reclaim invalid entries between backend operations, keeping every outstanding lookup alive.
pub fn collect(s: &mut Store) {
    let mut i: usize = 0;
    while i < s.entries.len() {
        let e = unsafe { &*s.entries[i] };
        if e.expired && e.borrowers == 0 {
            s.remove(i);
        } else {
            i += 1;
        }
    }
}

/// Release a lookup without reporting a restore, including cancellation and admission failure.
pub fn release(s: &mut Store, e: *mut Entry) {
    unsafe {
        if (*e).borrowers > 0 {
            (*e).borrowers -= 1;
        }
    }
    collect(s);
}
