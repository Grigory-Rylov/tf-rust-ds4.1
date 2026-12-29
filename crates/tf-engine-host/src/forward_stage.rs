//! Disaggregated CUDA stage forward boundary checks.
//! Mirrors the pure validation parts of `forward_stage.zig`.

use crate::stage_range::{Rank, MAX_WINDOW};

pub const RESIDUAL_WORDS_PER_ROW: usize = 20480;
pub const PREMIX_WORDS_PER_ROW: usize = 4;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardStageError {
    #[error("WrongModelRange")]
    WrongModelRange,
    #[error("BadWindow")]
    BadWindow,
    #[error("BadStageBuffers")]
    BadStageBuffers,
    #[error("BadStageCacheShape")]
    BadStageCacheShape,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageBuffers<'a> {
    pub residual_in: &'a [u16],
    pub premix_in: &'a [u32],
    pub residual_out: &'a [u16],
    pub premix_out: &'a [u32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrontOutput<'a> {
    pub residual: &'a [u16],
    pub premix: &'a [u32],
    pub candidates: Option<&'a [i32]>,
}

fn window_rows(ids_len: usize, planned_rows: u32) -> Result<(), ForwardStageError> {
    if ids_len == 0 || ids_len > planned_rows as usize || ids_len > MAX_WINDOW as usize {
        return Err(ForwardStageError::BadWindow);
    }
    Ok(())
}

fn boundary_lengths(rows: usize) -> (usize, usize) {
    (
        rows * RESIDUAL_WORDS_PER_ROW,
        rows * PREMIX_WORDS_PER_ROW,
    )
}

pub fn check_stage_buffers(
    ids: &[u32],
    planned_rows: u32,
    stage_rank: Option<Rank>,
    row: &StageBuffers<'_>,
) -> Result<(), ForwardStageError> {
    let rank = stage_rank.ok_or(ForwardStageError::WrongModelRange)?;
    window_rows(ids.len(), planned_rows)?;
    let (words, coefficients) = boundary_lengths(ids.len());
    if row.residual_out.len() != words || row.premix_out.len() != coefficients {
        return Err(ForwardStageError::BadStageBuffers);
    }
    if rank == Rank::SparkA {
        if !row.residual_in.is_empty() || !row.premix_in.is_empty() {
            return Err(ForwardStageError::BadStageBuffers);
        }
    } else if row.residual_in.len() != words || row.premix_in.len() != coefficients {
        return Err(ForwardStageError::BadStageBuffers);
    }
    Ok(())
}

pub fn check_front_output(
    ids: &[u32],
    planned_rows: u32,
    front_stage: bool,
    candidate_blocks: u32,
    out: &FrontOutput<'_>,
) -> Result<(), ForwardStageError> {
    if !front_stage {
        return Err(ForwardStageError::WrongModelRange);
    }
    window_rows(ids.len(), planned_rows)?;
    let (words, coefficients) = boundary_lengths(ids.len());
    if out.residual.len() != words || out.premix.len() != coefficients {
        return Err(ForwardStageError::BadStageBuffers);
    }
    if let Some(candidates) = out.candidates {
        if candidates.len() != ids.len() * candidate_blocks as usize {
            return Err(ForwardStageError::BadStageBuffers);
        }
    }
    Ok(())
}

pub fn check_front_replay_output(
    rows: u32,
    front_stage: bool,
    candidate_blocks: u32,
    out: &FrontOutput<'_>,
) -> Result<(), ForwardStageError> {
    if !front_stage {
        return Err(ForwardStageError::WrongModelRange);
    }
    if rows == 0 || rows > MAX_WINDOW {
        return Err(ForwardStageError::BadWindow);
    }
    let (words, coefficients) = boundary_lengths(rows as usize);
    if out.residual.len() != words || out.premix.len() != coefficients {
        return Err(ForwardStageError::BadStageBuffers);
    }
    if let Some(candidates) = out.candidates {
        if candidates.len() != rows as usize * candidate_blocks as usize {
            return Err(ForwardStageError::BadStageBuffers);
        }
    }
    Ok(())
}

/// The pure shape/range part of `stageCache`: a pending span on a spark_b stage or the front stage.
pub fn check_stage_cache_span(
    stage_rank: Option<Rank>,
    front_stage: bool,
    pending_rows: Option<u32>,
    pool_len: usize,
    keys_len: usize,
) -> Result<(), ForwardStageError> {
    if stage_rank != Some(Rank::SparkB) && !front_stage {
        return Err(ForwardStageError::WrongModelRange);
    }
    let n = pending_rows.ok_or(ForwardStageError::BadWindow)?;
    if pool_len != n as usize || keys_len != n as usize {
        return Err(ForwardStageError::BadStageCacheShape);
    }
    Ok(())
}

/// The pure gate of `frontCache`.
pub fn check_front_cache(front_stage: bool) -> Result<(), ForwardStageError> {
    if !front_stage {
        return Err(ForwardStageError::WrongModelRange);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffers<'a>(
        residual_in: &'a [u16],
        premix_in: &'a [u32],
        residual_out: &'a [u16],
        premix_out: &'a [u32],
    ) -> StageBuffers<'a> {
        StageBuffers {
            residual_in,
            premix_in,
            residual_out,
            premix_out,
        }
    }

    #[test]
    fn stage_buffers_require_the_sender_receiver_shapes() {
        let ids = [1u32, 2];
        let words = vec![0u16; 2 * RESIDUAL_WORDS_PER_ROW];
        let premix = vec![0u32; 2 * PREMIX_WORDS_PER_ROW];

        let a = buffers(&[], &[], &words, &premix);
        assert_eq!(
            check_stage_buffers(&ids, 2, Some(Rank::SparkA), &a),
            Ok(())
        );
        assert_eq!(
            check_stage_buffers(&ids, 2, None, &a),
            Err(ForwardStageError::WrongModelRange)
        );
        assert_eq!(
            check_stage_buffers(&ids, 1, Some(Rank::SparkA), &a),
            Err(ForwardStageError::BadWindow)
        );
        assert_eq!(
            check_stage_buffers(&[], 2, Some(Rank::SparkA), &a),
            Err(ForwardStageError::BadWindow)
        );
        let a_bad_in = buffers(&[1u16], &[], &words, &premix);
        assert_eq!(
            check_stage_buffers(&ids, 2, Some(Rank::SparkA), &a_bad_in),
            Err(ForwardStageError::BadStageBuffers)
        );

        let b = buffers(&words, &premix, &words, &premix);
        assert_eq!(
            check_stage_buffers(&ids, 2, Some(Rank::SparkB), &b),
            Ok(())
        );
        let b_missing = buffers(&[], &[], &words, &premix);
        assert_eq!(
            check_stage_buffers(&ids, 2, Some(Rank::SparkB), &b_missing),
            Err(ForwardStageError::BadStageBuffers)
        );
        let short_out = buffers(&words, &premix, &words[1..], &premix);
        assert_eq!(
            check_stage_buffers(&ids, 2, Some(Rank::SparkB), &short_out),
            Err(ForwardStageError::BadStageBuffers)
        );
    }

    #[test]
    fn front_output_checks_planned_rows_candidates_and_stage_flag() {
        let ids = [7u32];
        let words = vec![0u16; RESIDUAL_WORDS_PER_ROW];
        let premix = vec![0u32; PREMIX_WORDS_PER_ROW];
        let candidates = vec![0i32; 4];
        let out = FrontOutput {
            residual: &words,
            premix: &premix,
            candidates: Some(&candidates),
        };
        assert_eq!(check_front_output(&ids, 1, true, 4, &out), Ok(()));
        assert_eq!(
            check_front_output(&ids, 1, false, 4, &out),
            Err(ForwardStageError::WrongModelRange)
        );
        assert_eq!(
            check_front_output(&ids, 0, true, 4, &out),
            Err(ForwardStageError::BadWindow)
        );
        let bad_candidates = FrontOutput {
            candidates: Some(&candidates[..3]),
            ..out
        };
        assert_eq!(
            check_front_output(&ids, 1, true, 4, &bad_candidates),
            Err(ForwardStageError::BadStageBuffers)
        );
        let no_candidates = FrontOutput {
            candidates: None,
            ..out
        };
        assert_eq!(check_front_output(&ids, 1, true, 4, &no_candidates), Ok(()));
    }

    #[test]
    fn front_replay_checks_rows_without_planned_rows() {
        let words = vec![0u16; 2 * RESIDUAL_WORDS_PER_ROW];
        let premix = vec![0u32; 2 * PREMIX_WORDS_PER_ROW];
        let candidates = vec![0i32; 2 * 3];
        let out = FrontOutput {
            residual: &words,
            premix: &premix,
            candidates: Some(&candidates),
        };
        assert_eq!(check_front_replay_output(2, true, 3, &out), Ok(()));
        assert_eq!(
            check_front_replay_output(0, true, 3, &out),
            Err(ForwardStageError::BadWindow)
        );
        assert_eq!(
            check_front_replay_output(MAX_WINDOW + 1, true, 3, &out),
            Err(ForwardStageError::BadWindow)
        );
        assert_eq!(
            check_front_replay_output(2, false, 3, &out),
            Err(ForwardStageError::WrongModelRange)
        );
        let bad = FrontOutput {
            candidates: Some(&candidates[..5]),
            ..out
        };
        assert_eq!(
            check_front_replay_output(2, true, 3, &bad),
            Err(ForwardStageError::BadStageBuffers)
        );
    }

    #[test]
    fn stage_cache_span_requires_a_pending_matching_shape() {
        assert_eq!(
            check_stage_cache_span(Some(Rank::SparkB), false, Some(3), 3, 3),
            Ok(())
        );
        assert_eq!(
            check_stage_cache_span(Some(Rank::SparkA), true, Some(3), 3, 3),
            Ok(())
        );
        assert_eq!(
            check_stage_cache_span(Some(Rank::SparkA), false, Some(3), 3, 3),
            Err(ForwardStageError::WrongModelRange)
        );
        assert_eq!(
            check_stage_cache_span(Some(Rank::SparkB), false, None, 3, 3),
            Err(ForwardStageError::BadWindow)
        );
        assert_eq!(
            check_stage_cache_span(Some(Rank::SparkB), false, Some(3), 2, 3),
            Err(ForwardStageError::BadStageCacheShape)
        );
        assert_eq!(check_front_cache(true), Ok(()));
        assert_eq!(
            check_front_cache(false),
            Err(ForwardStageError::WrongModelRange)
        );
    }
}
