//! Several live slots on the GPU path: the pure operation constants, env count and stacked-role sizing.
//! Mirrors the pure parts of `slots.zig`.

use std::fmt;

use crate::buffers::Plan;
use crate::environment::{self, Env, EnvError};
use crate::rowmode;

/// Plan-link operations of this workstream.
pub const OP_SELECT: i64 = 16;
pub const OP_ROWS: i64 = 17;
pub const OP_ROWS_KEEP: i64 = 18;
pub const OP_ROWS_DROP: i64 = 19;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotError {
    RowsNeedPool,
    SlotRange,
    NotBound,
}

impl From<EnvError> for SlotError {
    fn from(_: EnvError) -> Self {
        SlotError::SlotRange
    }
}

impl fmt::Display for SlotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            SlotError::RowsNeedPool => "rows need a pool",
            SlotError::SlotRange => "slot out of range",
            SlotError::NotBound => "role not bound",
        })
    }
}

impl std::error::Error for SlotError {}

/// `TF_DSV41_SLOTS`: live slots (1: today's one-slot path, nothing stacked). Every rank must set the same.
pub fn count_from_env<E: Env + ?Sized>(get: &E) -> Result<u32, EnvError> {
    environment::value_u32("TF_DSV41_SLOTS", get.get("TF_DSV41_SLOTS").as_deref(), 1)
}

/// `init`'s pool/slot-count gate.
pub fn check_init(kv_slots: Option<u32>, n: u32) -> Result<(), SlotError> {
    let Some(slots) = kv_slots else {
        return Err(SlotError::RowsNeedPool);
    };
    if slots != n {
        return Err(SlotError::SlotRange);
    }
    Ok(())
}

/// `activate`/`view`'s slot bound.
pub fn check_slot(n: u32, slot: u32) -> Result<(), SlotError> {
    if slot >= n {
        return Err(SlotError::SlotRange);
    }
    Ok(())
}

/// "s.L<i>.…" of a backbone layer (DSpark's blocks keep their own one-slot rings).
pub fn backbone(role: &str, layers: u32) -> bool {
    let rest = role.get(3..).unwrap_or("");
    let Some(dot) = rest.find('.') else {
        return false;
    };
    match rest[..dot].parse::<u32>() {
        Ok(layer) => layer < layers,
        Err(_) => false,
    }
}

/// The stacked roles `bindBases` would size: each ring/carry backbone role's per-slot byte length.
/// The KV page-table roles are added by the caller that owns the device tables.
pub fn stacked_role_bytes(
    plan: &Plan,
    n: u32,
    layers: u32,
) -> Result<Vec<(String, u64)>, SlotError> {
    if n == 0 {
        return Err(SlotError::SlotRange);
    }
    let mut out = Vec::new();
    for role in &plan.sizes_order {
        if !(rowmode::is_ring(role) || rowmode::is_carry(role)) || !backbone(role, layers) {
            continue;
        }
        let Some(&size) = plan.sizes.get(role) else {
            continue;
        };
        if size % n as u64 != 0 {
            return Err(SlotError::NotBound);
        }
        out.push((role.clone(), size / n as u64));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(map: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            map.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    #[test]
    fn slot_count_env_and_bounds() {
        let empty = env(&[]);
        assert_eq!(count_from_env(&empty), Ok(1));
        let two = env(&[("TF_DSV41_SLOTS", "2")]);
        assert_eq!(count_from_env(&two), Ok(2));
        assert!(count_from_env(&env(&[("TF_DSV41_SLOTS", "0")])).is_err());
        assert!(count_from_env(&env(&[("TF_DSV41_SLOTS", "17")])).is_err());

        assert_eq!(check_init(Some(2), 2), Ok(()));
        assert_eq!(check_init(None, 2), Err(SlotError::RowsNeedPool));
        assert_eq!(check_init(Some(2), 3), Err(SlotError::SlotRange));
        assert_eq!(check_slot(2, 1), Ok(()));
        assert_eq!(check_slot(2, 2), Err(SlotError::SlotRange));
    }

    #[test]
    fn backbone_layers_exclude_dspark_and_non_layers() {
        assert!(backbone("s.L0.carry", 40));
        assert!(backbone("s.L39.swa.v", 40));
        assert!(!backbone("s.L40.carry", 40));
        assert!(!backbone("s.Lx.carry", 40));
        assert!(!backbone("s.L2", 40));
        assert!(!backbone("s.", 40));
        assert!(!backbone("s", 40));
        assert!(!backbone("", 40));
    }

    #[test]
    fn stacked_roles_size_rings_and_carries_per_slot() {
        let mut plan = Plan::new();
        for role in [
            "s.L0.swa.v",
            "s.L0.swa.s",
            "s.L2.carry",
            "s.L40.carry",
            "s.L1.comp.v",
            "w.L0.carry",
            "s.kv.pt",
        ] {
            plan.sizes.insert(role.to_string(), 512);
            plan.sizes_order.push(role.to_string());
        }
        let roles = stacked_role_bytes(&plan, 4, 40).unwrap();
        assert_eq!(
            roles,
            vec![
                ("s.L0.swa.v".to_string(), 128),
                ("s.L0.swa.s".to_string(), 128),
                ("s.L2.carry".to_string(), 128),
            ]
        );
        let mut bad = Plan::new();
        bad.sizes.insert("s.L0.swa.v".to_string(), 513);
        bad.sizes_order.push("s.L0.swa.v".to_string());
        assert_eq!(stacked_role_bytes(&bad, 4, 40), Err(SlotError::NotBound));
        assert_eq!(
            stacked_role_bytes(&Plan::new(), 0, 40),
            Err(SlotError::SlotRange)
        );
    }
}
