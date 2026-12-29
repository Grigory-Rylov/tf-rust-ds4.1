//! Window rows as chains or trees, the accepted path and tree trimming (Python lane_tree, sanitize_tree).
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceptError {
    ParentAfterChild,
}

impl fmt::Display for AcceptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AcceptError::ParentAfterChild => f.write_str("parent after child"),
        }
    }
}

impl std::error::Error for AcceptError {}

/// Each row's parent row (row 0 is the pending token): a chain when `parents` (drafts' parents) is null.
pub fn row_parents(rows: usize, parents: Option<&[i32]>) -> Vec<i32> {
    let mut out = vec![0i32; rows];
    for (r, o) in out.iter_mut().enumerate() {
        if r == 0 {
            *o = -1;
        } else if let Some(p) = parents {
            let q = p[r - 1];
            *o = if q < 0 { 0 } else { q + 1 };
        } else {
            *o = r as i32 - 1;
        }
    }
    out
}

/// Each row's depth (its distance from row 0); parents must precede their children.
pub fn depths(parents: &[i32]) -> Result<Vec<u32>, AcceptError> {
    let mut out = vec![0u32; parents.len()];
    for (row, &q) in parents.iter().enumerate() {
        if q < 0 {
            out[row] = 0;
        } else {
            if q >= row as i32 {
                return Err(AcceptError::ParentAfterChild);
            }
            out[row] = out[q as usize] + 1;
        }
    }
    Ok(out)
}

pub fn is_chain(parents: &[i32]) -> bool {
    for (row, &q) in parents.iter().enumerate() {
        if q != row as i32 - 1 {
            return false;
        }
    }
    true
}

/// Rows of the accepted path from row 0: follow the first child (by row) whose token is the target's pick.
pub fn accept_path(tokens: &[u32], parents: &[i32], picks: &[u32]) -> Vec<u32> {
    let mut path: Vec<u32> = Vec::new();
    path.push(0);
    loop {
        let at = path[path.len() - 1];
        let want = picks[at as usize];
        let mut next: Option<u32> = None;
        for (row, &q) in parents.iter().enumerate() {
            if q == at as i32 && tokens[row] == want {
                next = Some(row as u32);
                break;
            }
        }
        match next {
            Some(n) => path.push(n),
            None => break,
        }
    }
    path
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
}

/// The first `budget` nodes, dropping orphaned subtrees and nodes whose parents do not precede them.
pub fn sanitize_tree(tokens: &[u32], parents: &[i32], budget: usize) -> Tree {
    let n = budget.min(tokens.len()).min(parents.len());
    let mut kept = vec![-1i32; n];
    let mut out_t: Vec<u32> = Vec::new();
    let mut out_p: Vec<i32> = Vec::new();
    for i in 0..n {
        let q = parents[i];
        if q >= 0 && (q >= i as i32 || kept[q as usize] < 0) {
            continue;
        }
        kept[i] = out_t.len() as i32;
        out_t.push(tokens[i]);
        out_p.push(if q < 0 { -1 } else { kept[q as usize] });
    }
    Tree { tokens: out_t, parents: out_p }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accept_path_follows_matching_children() {
        let parents = [-1i32, 0, 0, 1];
        let path = accept_path(&[5, 6, 7, 8], &parents, &[7, 9, 9, 9]);
        assert_eq!(path, [0, 2]);
        let chain = row_parents(3, None);
        assert_eq!(chain, [-1, 0, 1]);
    }

    #[test]
    fn sanitize_drops_orphans() {
        let t = sanitize_tree(&[1, 2, 3, 4], &[-1, 0, 5, 2], 4);
        assert_eq!(t.tokens, [1, 2]);
        assert_eq!(t.parents, [-1, 0]);
    }
}
