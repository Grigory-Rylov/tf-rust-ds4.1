//! Remap tree grammar masks to the chain rows selected by the resolver.
//! Mirrors `target_masks.zig`.

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskError {
    #[error("InvalidGrammarMasks")]
    InvalidGrammarMasks,
}

pub fn chain(masks: &[u32], tree_rows: usize, rows: &[u8]) -> Result<Vec<u32>, MaskError> {
    if masks.is_empty() {
        return Ok(Vec::new());
    }
    if tree_rows == 0 || masks.len() % tree_rows != 0 {
        return Err(MaskError::InvalidGrammarMasks);
    }
    let words = masks.len() / tree_rows;
    let mut out = vec![0u32; rows.len() * words];
    for (i, &row) in rows.iter().enumerate() {
        let row = row as usize;
        if row >= tree_rows {
            return Err(MaskError::InvalidGrammarMasks);
        }
        out[i * words..][..words]
            .copy_from_slice(&masks[row * words..][..words]);
    }
    Ok(out)
}
