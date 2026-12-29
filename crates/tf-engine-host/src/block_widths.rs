//! The width tables a forward is emitted over. Mirrors the pure `block.Widths` owner.

use std::collections::HashMap;

/// How a release projection's weight is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleaseForm {
    Fp8,
    Bf16,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidthError {
    #[error("NoWidth")]
    NoWidth,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Widths {
    pub dense: HashMap<String, u32>,
    pub experts: HashMap<u32, [[u32; 2]; 2]>,
    pub gm: HashMap<u32, [u32; 2]>,
    pub release: HashMap<String, ReleaseForm>,
}

impl Widths {
    pub fn k2(&self, name: &str) -> Result<u32, WidthError> {
        self.dense.get(name).copied().ok_or(WidthError::NoWidth)
    }

    /// A projection the pack keeps as a float matrix (`<name>.plain`, no trellis): the width table records 0.
    pub fn plain(&self, name: &str) -> bool {
        self.dense.get(name).copied() == Some(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k2_reports_missing_widths_and_plain_reads_zero_width() {
        let mut w = Widths::default();
        assert_eq!(w.k2("L0.attn.wq_a"), Err(WidthError::NoWidth));
        assert!(!w.plain("L0.attn.wq_a"));
        w.dense.insert("L0.attn.wq_a".into(), 4);
        w.dense.insert("L1.attn.wq_a".into(), 0);
        assert_eq!(w.k2("L0.attn.wq_a"), Ok(4));
        assert!(w.plain("L1.attn.wq_a"));
        assert!(!w.plain("L0.attn.wq_a"));
    }
}
