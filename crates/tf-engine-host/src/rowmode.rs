//! Row-mode role naming helpers.
//! Mirrors the pure role predicates in `rowmode.zig`.

pub const TABLE_ROLE: &str = "s.rows.tab";

/// "s.L<i>.swa.v" / ".s": a layer's SWA ring.
pub fn is_ring(role: &str) -> bool {
    role.starts_with("s.L") && (role.ends_with(".swa.v") || role.ends_with(".swa.s"))
}

/// "s.L<i>.carry": a ratio-2 kv source's carry.
pub fn is_carry(role: &str) -> bool {
    role.starts_with("s.L") && role.ends_with(".carry")
}

/// "s.kv.pt" / "s.kv.ct": a slot's page table / split table.
pub fn is_table(role: &str) -> bool {
    role == "s.kv.pt" || role == "s.kv.ct"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacked_roles_are_recognized_by_name() {
        assert!(is_ring("s.L7.swa.v") && is_ring("s.L7.swa.s"));
        assert!(!is_ring("s.L7.comp.v"));
        assert!(is_carry("s.L2.carry") && !is_carry("w.L2.comp"));
        assert!(is_table("s.kv.pt") && is_table("s.kv.ct") && !is_table("s.kv.comp.L2"));
    }
}
