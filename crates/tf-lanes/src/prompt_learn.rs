//! --learn: a shared cut's kept state written to disk above the free-disk floor and within the cap, on every rank.

use crate::backend::BoxError;
use crate::learned_disk::AdmissionResult;
use crate::learned_plan::{choose, Candidate, Need};
use crate::prompt_cache::{note, Entry, Store};
use crate::prompt_imprint::Imprint;

/// A shared cut's state written to disk once (--learn): later sessions read it back, after a restart too.
pub fn learn(s: &mut Store, e: *const Entry, starts: &[u32]) {
    let Some(im_ptr) = s.imprint else { return };
    let im = unsafe { &mut *im_ptr };
    let e = unsafe { &*e };
    if !e.decode_spans.is_empty() {
        return; // learned states are prompt arithmetic only: their key holds no span map
    }
    let vtable = unsafe { &*s.family.vtable };
    let write = vtable.write;
    let peer_need_fn = vtable.peer_need;
    let peer_reclaim_fn = vtable.peer_reclaim;
    let reclaim_fn = vtable.reclaim;
    let peer_reserve_fn = vtable.peer_reserve;
    let peer_finish_fn = vtable.peer_finish;
    let peer_other_remove_fn = vtable.peer_other_remove;
    let Some(write) = write else { return };
    let key = Imprint::key_of(&e.tokens);
    if im.admission.waiting(&im.dir) {
        return;
    }
    if finish_pending(s, im).is_err() {
        im.admission.refuse(&im.dir);
        return;
    }
    if im.has(key) || e.bytes > im.cap {
        return;
    }
    let payload_bytes = match e
        .bytes
        .checked_add(256 + (e.tokens.len() + starts.len()) as u64 * 4)
    {
        Some(v) => v,
        None => return,
    };
    let scratch = match im.index_scratch_bytes() {
        Ok(v) => v,
        Err(_) => return,
    };
    let disk_bytes = match payload_bytes.checked_add(scratch) {
        Some(v) => v,
        None => return,
    };
    if im.admission.waiting(&im.dir) {
        return;
    }
    let local_need = match im.admission.shortfall(&im.dir, disk_bytes) {
        Some(v) => v,
        None => {
            im.admission.refuse(&im.dir);
            return;
        }
    };
    let extra = disk_bytes - e.bytes;
    let peer_need = if let Some(need) = peer_need_fn {
        match need(s.family.ptr, e.saved, extra) {
            Ok(v) => v,
            Err(_) => {
                im.admission.refuse(&im.dir);
                return;
            }
        }
    } else {
        0
    };
    if peer_need == u64::MAX {
        im.admission.refuse(&im.dir);
        return;
    }
    let others = match other_candidates(s, im) {
        Ok(v) => v,
        Err(_) => {
            im.admission.refuse(&im.dir);
            return;
        }
    };
    let dir_bytes = match crate::learned_dirs::bytes(&im.dir) {
        Ok(v) => v,
        Err(_) => return,
    };
    let others_bytes = match crate::learned_dirs::total_others(&im.root, &im.dir) {
        Ok(v) => v,
        Err(_) => return,
    };
    let used = match im.total().max(dir_bytes).checked_add(others_bytes) {
        Some(v) => v,
        None => return,
    };
    let used_plus = match used.checked_add(payload_bytes) {
        Some(v) => v,
        None => return,
    };
    let cap_need = used_plus.saturating_sub(im.cap);
    let mut candidates = Vec::with_capacity(im.metas.len() + others.len());
    for (i, meta) in im.metas.iter().enumerate() {
        let peer = if let Some(reclaim) = peer_reclaim_fn {
            match reclaim(s.family.ptr, meta.key) {
                Ok(v) => v,
                Err(_) => {
                    im.admission.refuse(&im.dir);
                    return;
                }
            }
        } else {
            0
        };
        let local = if let Some(f) = reclaim_fn {
            match f(s.family.ptr, &im.dir, meta.key) {
                Ok(v) => v,
                Err(_) => return,
            }
        } else {
            0
        };
        candidates.push(Candidate {
            key: i,
            local,
            peer,
            cap: meta.bytes,
            used: meta.used.saturating_add(1 << 63),
        });
    }
    let current_count = im.metas.len();
    for (j, other) in others.iter().enumerate() {
        candidates.push(Candidate {
            key: current_count + j,
            local: other.local,
            peer: other.peer,
            cap: other.local,
            used: other.used,
        });
    }
    let victims = match choose(
        &candidates,
        Need {
            local: local_need,
            peer: peer_need,
            cap: cap_need,
        },
    ) {
        Some(v) => v,
        None => {
            im.admission.refuse(&im.dir);
            learning_paused(im);
            return;
        }
    };
    let keys: Vec<u64> = victims
        .iter()
        .map(|&victim| {
            if victim < current_count {
                im.metas[victim].key
            } else {
                others[victim - current_count].id
            }
        })
        .collect();
    for (&victim, &victim_key) in victims.iter().zip(keys.iter()) {
        if victim < current_count {
            if unlearn_checked(s, im, victim_key).is_err() {
                im.admission.refuse(&im.dir);
                return;
            }
        } else {
            if let Some(remove_other) = peer_other_remove_fn {
                if remove_other(s.family.ptr, victim_key).is_err() {
                    im.admission.refuse(&im.dir);
                    return;
                }
            }
            if crate::learned_dirs::remove_other(&im.root, &im.dir, victim_key).is_err() {
                im.admission.refuse(&im.dir);
                return;
            }
        }
    }
    im.others = match crate::learned_dirs::total_others(&im.root, &im.dir) {
        Ok(v) => v,
        Err(_) => return,
    };
    match im.admission.reserve(&im.dir, disk_bytes) {
        AdmissionResult::Quiet => return,
        AdmissionResult::Refused => {
            learning_paused(im);
            return;
        }
        AdmissionResult::Ready => {}
    }
    let outcome: Result<(), ()> = (|| {
        if let Some(peer_reservation) = peer_reserve_fn {
            if peer_reservation(s.family.ptr, e.saved, key, extra).is_err() {
                return Err(());
            }
        }
        if im.begin_write(key).is_err() {
            return Err(());
        }
        if let Err(err) = write(s.family.ptr, e.saved, &im.dir, key) {
            if let Err(cleanup_err) = finish_pending(s, im) {
                note(format_args!("learned cleanup remains pending ({cleanup_err})"));
            }
            note(format_args!(
                "learning {} tokens failed ({err}); retry delayed",
                e.at
            ));
            return Err(());
        }
        if let Err(err) = im.add(key, e.at, &e.tokens, starts, e.bytes) {
            if let Err(cleanup_err) = finish_pending(s, im) {
                note(format_args!("learned cleanup remains pending ({cleanup_err})"));
            }
            note(format_args!(
                "indexing {} learned tokens failed ({err}); retry delayed",
                e.at
            ));
            return Err(());
        }
        if im.clear_pending().is_err() {
            return Err(());
        }
        Ok(())
    })();
    let success = outcome.is_ok();
    if let Some(finish) = peer_finish_fn {
        if let Err(err) = finish(s.family.ptr, key, success) {
            note(format_args!("finishing peer disk admission failed ({err})"));
        }
    }
    im.admission.finish(&im.dir, disk_bytes, success);
    if success && !cfg!(test) {
        eprintln!("prompt cache: learned {} tokens to disk", e.at);
    }
}

/// A planned stop: a learned write left half made is settled now, not at the next learn.
pub fn settle(s: &mut Store, im: *mut Imprint) {
    let im = unsafe { &mut *im };
    if let Err(err) = finish_pending(s, im) {
        note(format_args!("learned cleanup remains pending ({err})"));
    }
}

/// Learned state `key` forgotten: its files (the family's), then its index record.
fn unlearn_checked(s: &mut Store, im: &mut Imprint, key: u64) -> Result<(), BoxError> {
    let vtable = unsafe { &*s.family.vtable };
    if let Some(f) = vtable.forget_checked {
        f(s.family.ptr, &im.dir, key)?;
    } else if let Some(f) = vtable.forget {
        f(s.family.ptr, &im.dir, key);
    }
    im.remove(key)?;
    Ok(())
}

pub fn unlearn(s: &mut Store, im: &mut Imprint, key: u64) {
    if let Err(err) = unlearn_checked(s, im, key) {
        note(format_args!("forgetting a learned state failed ({err})"));
    }
}

fn finish_pending(s: &mut Store, im: &mut Imprint) -> Result<(), BoxError> {
    let Some(key) = im.pending_write()? else {
        return Ok(());
    };
    if !im.has(key) {
        let drop_pending = unsafe { (*s.family.vtable).forget_checked }
            .ok_or_else(|| -> BoxError { "unchecked learned cleanup".into() })?;
        drop_pending(s.family.ptr, &im.dir, key)?;
    }
    im.clear_pending()?;
    Ok(())
}

struct Other {
    id: u64,
    local: u64,
    peer: u64,
    used: u64,
}

fn other_candidates(s: &Store, im: &Imprint) -> Result<Vec<Other>, BoxError> {
    let mut out = Vec::new();
    let mut cursor: Option<u64> = None;
    let vtable = unsafe { &*s.family.vtable };
    loop {
        let local = crate::learned_dirs::next(&im.root, &im.dir, cursor)?;
        let peer = if let Some(f) = vtable.peer_other_next {
            f(s.family.ptr, cursor)?
        } else {
            None
        };
        let id = match (local, peer) {
            (Some(l), Some(p)) => l.min(p),
            (Some(l), None) => l,
            (None, Some(p)) => p,
            (None, None) => break,
        };
        let own_bytes = crate::learned_dirs::other_bytes(&im.root, &im.dir, id)?;
        let peer_bytes = if let Some(f) = vtable.peer_other_bytes {
            f(s.family.ptr, id)?
        } else {
            0
        };
        let peer_used = if let Some(f) = vtable.peer_other_used {
            f(s.family.ptr, id)?
        } else {
            0
        };
        out.push(Other {
            id,
            local: own_bytes,
            peer: peer_bytes,
            used: crate::learned_dirs::used(&im.root, id)?.max(peer_used),
        });
        cursor = Some(id);
    }
    Ok(out)
}

fn learning_paused(im: &Imprint) {
    note(format_args!(
        "learning paused: free disk cannot preserve the {} MiB floor",
        im.admission.floor >> 20
    ));
}
