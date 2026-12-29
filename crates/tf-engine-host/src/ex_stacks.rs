//! TF_DSV41_EX_STACKS: routed and shared expert suh / svh uploaded back to back, so the forms' stacks are views.
//! Mirrors `ex_stacks.zig`.

use std::collections::HashMap;

use crate::environment::{self, Env, EnvError};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExStacksError {
    Environment(EnvError),
    LengthMismatch,
}

impl From<EnvError> for ExStacksError {
    fn from(e: EnvError) -> Self {
        ExStacksError::Environment(e)
    }
}

pub type Result<T> = std::result::Result<T, ExStacksError>;

pub fn enabled<E: Env + ?Sized>(get: &E) -> Result<bool> {
    let raw = get.get("TF_DSV41_EX_STACKS");
    Ok(environment::value_bool(
        "TF_DSV41_EX_STACKS",
        raw.as_deref(),
        false,
    )?)
}

/// The shared expert's tensor for a routed suh / svh ("L3.moe.w1.suh" -> "L3.moe.shared.0.w1.suh"), else None.
pub fn shared_of(name: &str) -> Option<String> {
    let at = name.find(".moe.w")?;
    let rest = &name[at + ".moe.".len()..];
    if rest.len() != "w1.suh".len() {
        return None;
    }
    let b = rest.as_bytes();
    if !(b"123".contains(&b[1])) {
        return None;
    }
    if !rest.ends_with(".suh") && !rest.ends_with(".svh") {
        return None;
    }
    Some(format!("{}.moe.shared.0.{rest}", &name[..at]))
}

/// The routed weight starting a stack role ("s.L3.ex.suh_g" -> "L3.moe.w1.suh"; g w1, u w3, d w2), else None.
pub fn stack_weight(role: &str) -> Option<String> {
    if !role.starts_with("s.L") {
        return None;
    }
    let ex = role.find(".ex.")?;
    let what = &role[ex + 4..];
    if what.len() != 5 || what.as_bytes()[3] != b'_' {
        return None;
    }
    let kind = &what[..3];
    if kind != "suh" && kind != "svh" {
        return None;
    }
    let w = match what.as_bytes()[4] {
        b'g' => "w1",
        b'u' => "w3",
        b'd' => "w2",
        _ => return None,
    };
    Some(format!("{}.moe.{w}.{kind}", &role[2..ex]))
}

/// Index pairs (routed, shared) of `names` to upload together: both present and the routed one's length 16-aligned.
pub fn pairs(names: &[&str], lens: &[usize]) -> Result<Vec<[usize; 2]>> {
    if names.len() != lens.len() {
        return Err(ExStacksError::LengthMismatch);
    }
    let mut at: HashMap<&str, usize> = HashMap::with_capacity(names.len());
    for (i, n) in names.iter().enumerate() {
        at.insert(n, i);
    }
    let mut out = Vec::new();
    for (i, n) in names.iter().enumerate() {
        let Some(s) = shared_of(n) else { continue };
        let Some(&j) = at.get(s.as_str()) else {
            continue;
        };
        if lens[i] % 16 != 0 {
            continue;
        }
        out.push([i, j]);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bound {
    pub roles: u32,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub ptr: u64,
    pub len: usize,
}

pub trait WeightLookup {
    fn get(&self, name: &str) -> Option<Span>;
}

pub trait RoleBinding {
    fn address_of(&self, role: &str) -> Option<u64>;
    fn external(&mut self, role: &str, addr: u64) -> Result<()>;
}

/// Binds `sizes`'s stacks to their routed weight where the shared half follows.
pub fn bind<R: RoleBinding, W: WeightLookup>(
    r: &mut R,
    weights: &W,
    sizes: &HashMap<String, usize>,
) -> Result<Bound> {
    let mut out = Bound::default();
    for (role, &size) in sizes {
        let Some(wn) = stack_weight(role) else { continue };
        if r.address_of(role).is_some() {
            continue;
        }
        let Some(t) = weights.get(&wn) else { continue };
        let Some(sn) = shared_of(&wn) else { continue };
        let Some(s) = weights.get(&sn) else { continue };
        if s.ptr != t.ptr.wrapping_add(t.len as u64) || size > t.len + s.len {
            continue;
        }
        r.external(role, t.ptr)?;
        out.roles += 1;
        out.bytes += (t.len + s.len) as u64;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Weights {
        map: HashMap<String, Span>,
    }

    impl WeightLookup for Weights {
        fn get(&self, name: &str) -> Option<Span> {
            self.map.get(name).copied()
        }
    }

    #[derive(Default)]
    struct Roles {
        addrs: HashMap<String, u64>,
    }

    impl RoleBinding for Roles {
        fn address_of(&self, role: &str) -> Option<u64> {
            self.addrs.get(role).copied()
        }

        fn external(&mut self, role: &str, addr: u64) -> Result<()> {
            self.addrs.insert(role.to_string(), addr);
            Ok(())
        }
    }

    #[test]
    fn names_pairs_and_binding_follow_the_reference_rules() {
        assert_eq!(
            shared_of("L3.moe.w1.suh").as_deref(),
            Some("L3.moe.shared.0.w1.suh")
        );
        assert_eq!(
            shared_of("L40.moe.w2.svh").as_deref(),
            Some("L40.moe.shared.0.w2.svh")
        );
        assert_eq!(shared_of("L3.moe.w1.trellis"), None);
        assert_eq!(shared_of("L3.moe.shared.0.w1.suh"), None);
        assert_eq!(stack_weight("s.L3.ex.suh_g").as_deref(), Some("L3.moe.w1.suh"));
        assert_eq!(stack_weight("s.L3.ex.svh_u").as_deref(), Some("L3.moe.w3.svh"));
        assert_eq!(stack_weight("s.L3.ex.suh_d").as_deref(), Some("L3.moe.w2.suh"));
        assert_eq!(stack_weight("s.L3.ex.tp_g"), None);
        assert_eq!(stack_weight("s.L3.ex.k2_d"), None);

        let names = [
            "L3.moe.shared.0.w1.suh",
            "L3.attn.wq_b.trellis",
            "L3.moe.w1.suh",
            "L3.moe.w2.svh",
            "L3.moe.shared.0.w2.svh",
        ];
        let p = pairs(&names, &[64, 8, 4096, 4090, 64]).unwrap();
        assert_eq!(p, vec![[2, 0]]);
        assert_eq!(pairs(&names, &[64, 8]), Err(ExStacksError::LengthMismatch));

        let mut w = Weights::default();
        w.map.insert("L3.moe.w1.suh".into(), Span { ptr: 0x1000, len: 4096 });
        w.map.insert("L3.moe.shared.0.w1.suh".into(), Span { ptr: 0x2000, len: 64 });
        w.map.insert("L3.moe.w3.suh".into(), Span { ptr: 0x9000, len: 4096 });
        w.map.insert("L3.moe.shared.0.w3.suh".into(), Span { ptr: 0x20000, len: 64 });
        w.map.insert("L3.moe.w2.suh".into(), Span { ptr: 0x30000, len: 4096 });
        w.map.insert("L3.moe.shared.0.w2.suh".into(), Span { ptr: 0x31000, len: 64 });
        let mut sizes = HashMap::new();
        sizes.insert("s.L3.ex.suh_g".to_string(), 4096 + 64);
        sizes.insert("s.L3.ex.suh_u".to_string(), 4096 + 64);
        sizes.insert("s.L3.ex.suh_d".to_string(), 4096 + 128);
        sizes.insert("s.L3.ex.tp_g".to_string(), 64);
        let mut r = Roles::default();
        let got = bind(&mut r, &w, &sizes).unwrap();
        assert_eq!(got.roles, 1);
        assert_eq!(got.bytes, 4096 + 64);
        assert_eq!(r.address_of("s.L3.ex.suh_g"), Some(0x1000));
        assert_eq!(r.address_of("s.L3.ex.suh_u"), None);
        assert_eq!(r.address_of("s.L3.ex.suh_d"), None);
        assert_eq!(r.address_of("s.L3.ex.tp_g"), None);
    }

    #[test]
    fn pairs_scale_to_many_routed_and_shared_entries() {
        let names: Vec<String> = (0..80)
            .flat_map(|i| {
                [
                    format!("L{i}.moe.w1.suh"),
                    format!("L{i}.moe.shared.0.w1.suh"),
                ]
            })
            .collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let lens = vec![16usize; names.len()];
        let got = pairs(&refs, &lens).unwrap();
        assert_eq!(got.len(), 80);
        for (i, pair) in got.iter().enumerate() {
            assert_eq!(*pair, [2 * i, 2 * i + 1]);
        }
    }
}
