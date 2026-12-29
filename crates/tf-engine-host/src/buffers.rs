//! Buffer role scopes and tensor extents. Mirrors the pure parts of `buffers.zig`.

use std::collections::{HashMap, HashSet};

use crate::calls::{Arg, Call, Dt, Role, Tensor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Persistent,
    Window,
    Layer,
}

impl Scope {
    pub fn index(self) -> usize {
        match self {
            Scope::Persistent => 0,
            Scope::Window => 1,
            Scope::Layer => 2,
        }
    }
}

/// "s." own allocation; "w."/"L." one arena.
pub fn scope_of(role: &str) -> Scope {
    if role.starts_with("s.") {
        Scope::Persistent
    } else if role.starts_with("w.") {
        Scope::Window
    } else {
        Scope::Layer
    }
}

pub fn dt_size(dt: Dt) -> u64 {
    match dt {
        Dt::Bool | Dt::I8 | Dt::U8 => 1,
        Dt::Bf16 | Dt::F16 | Dt::I16 => 2,
        Dt::F32 | Dt::I32 => 4,
        Dt::F64 | Dt::I64 => 8,
    }
}

/// Bytes from the role's first byte that a view reaches (0: an empty tensor).
pub fn extent(t: &Tensor) -> u64 {
    let mut last: i64 = 0;
    for (&n, &s) in t.shape.iter().zip(&t.stride) {
        if n == 0 {
            return 0;
        }
        last += (n - 1) * s;
    }
    t.offset as u64 + ((last as u64) + 1) * dt_size(t.dt)
}

/// Every role a window's calls name, sized by its largest view, over every row bucket.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub sizes: HashMap<String, u64>,
    pub sizes_order: Vec<String>,
    /// the weights the programs read by name (forms_inplace leaves those in place)
    pub weights: HashSet<String>,
    pub weights_order: Vec<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub roles: [usize; 3],
    pub bytes: [u64; 3],
}

impl Plan {
    pub fn new() -> Self {
        Self::default()
    }

    fn note(&mut self, x: &Arg) {
        match x {
            Arg::List(items) => {
                for y in items {
                    self.note(y);
                }
            }
            Arg::T(t) | Arg::OpaqueTable(t) => match &t.role {
                Role::Buf(r) => {
                    let n = extent(t);
                    if n == 0 {
                        return;
                    }
                    if let Some(old) = self.sizes.get_mut(r) {
                        *old = (*old).max(n);
                    } else {
                        self.sizes.insert(r.clone(), n);
                        self.sizes_order.push(r.clone());
                    }
                }
                Role::Weight(w) => {
                    if self.weights.insert(w.clone()) {
                        self.weights_order.push(w.clone());
                    }
                }
                Role::Empty => {}
            },
            _ => {}
        }
    }

    /// Takes every role of `cs` into the plan (call once a row bucket).
    pub fn add(&mut self, cs: &[Call]) {
        for c in cs {
            for x in &c.args {
                self.note(&x.arg);
            }
        }
    }

    /// Bytes by scope, each role rounded up to 256 (its place in the arena or its own allocation).
    pub fn totals(&self) -> Totals {
        let mut t = Totals::default();
        for k in &self.sizes_order {
            let v = self.sizes[k];
            let s = scope_of(k).index();
            t.roles[s] += 1;
            t.bytes[s] += v.saturating_add(255) & !255;
        }
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extent_is_the_reach_from_the_roles_first_byte() {
        let t = Tensor {
            role: Role::Buf("w.x".into()),
            dt: Dt::Bf16,
            shape: vec![3, 4096],
            stride: vec![16384, 1],
            offset: 8192,
        };
        assert_eq!(extent(&t), 8192 + (2 * 16384 + 4095 + 1) * 2);
        let e = Tensor {
            role: Role::Buf("w.x".into()),
            dt: Dt::F32,
            shape: vec![0],
            stride: vec![1],
            offset: 0,
        };
        assert_eq!(extent(&e), 0);
    }

    #[test]
    fn plan_takes_largest_view_per_role_and_totals_by_scope() {
        let mut p = Plan::new();
        let t = |role: &str, shape: &[i64], stride: &[i64], dt: Dt| Tensor {
            role: Role::Buf(role.into()),
            dt,
            shape: shape.to_vec(),
            stride: stride.to_vec(),
            offset: 0,
        };
        let call = Call::new(
            false,
            "x",
            vec![
                crate::calls::Named::new("a", Arg::T(t("w.a", &[10], &[1], Dt::F32))),
                crate::calls::Named::new("b", Arg::List(vec![Arg::T(t("w.a", &[20], &[1], Dt::F32))])),
                crate::calls::Named::new("c", Arg::T(t("s.b", &[1], &[1], Dt::U8))),
                crate::calls::Named::new("d", Arg::T(t("L.c", &[1], &[1], Dt::Bf16))),
                crate::calls::Named::new(
                    "e",
                    Arg::OpaqueTable(Tensor {
                        role: Role::Weight("L0.w".into()),
                        dt: Dt::Bf16,
                        shape: vec![],
                        stride: vec![],
                        offset: 0,
                    }),
                ),
            ],
        );
        p.add(&[call]);
        assert_eq!(p.sizes["w.a"], 80);
        assert_eq!(p.sizes["s.b"], 1);
        assert_eq!(p.sizes["L.c"], 2);
        assert!(p.weights.contains("L0.w"));
        let totals = p.totals();
        assert_eq!(totals.roles, [1, 1, 1]);
        assert_eq!(totals.bytes, [256, 256, 256]);
    }
}
