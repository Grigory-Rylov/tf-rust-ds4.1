//! A committed token's log probability under the target's raw distribution, with its best tokens (OpenAI logprobs).

/// The most alternatives a row carries (OpenAI's `top_logprobs` limit).
pub const MAX_TOP: usize = 20;

/// The words a backend writes for one row: the log normalizer, the pick's logit, the best ids, their logits, the rank.
pub const WORDS: usize = 3 + 2 * MAX_TOP;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    pub token: u32,   // the committed token
    pub logprob: f32, // its log probability; NaN when it was forced and is not among the best `count`
    pub count: u8,
    pub ids: [u32; MAX_TOP], // logit descending, ties by the lower id
    pub logprobs: [f32; MAX_TOP],
    pub rank: u32, // vLLM's: the vocabulary's tokens at or above it, itself included, when the backend was asked for it
}

impl Default for Row {
    fn default() -> Self {
        Self {
            token: 0,
            logprob: 0.0,
            count: 0,
            ids: [0; MAX_TOP],
            logprobs: [0.0; MAX_TOP],
            rank: 0,
        }
    }
}

impl Row {
    /// One row from a backend's words: `pick` is the token whose logit the backend gathered, `count` best ids follow.
    pub fn from_words(w: &[u32], pick: u32, count: u8) -> Row {
        assert!(count as usize <= MAX_TOP && w.len() >= WORDS);
        let lse: f32 = f32::from_bits(w[0]);
        let mut r = Row {
            token: pick,
            logprob: f32::from_bits(w[1]) - lse,
            count,
            ids: [0; MAX_TOP],
            logprobs: [0.0; MAX_TOP],
            rank: w[2 + 2 * MAX_TOP],
        };
        for i in 0..count as usize {
            r.ids[i] = w[2 + i];
            r.logprobs[i] = f32::from_bits(w[2 + MAX_TOP + i]) - lse;
        }
        r
    }

    /// A forced token's row at this position: its log probability among the best, else NaN.
    pub fn for_token(self, token: u32) -> Row {
        if token == self.token {
            return self;
        }
        let mut out = self;
        out.token = token;
        out.logprob = f32::NAN;
        for i in 0..self.count as usize {
            if self.ids[i] == token {
                out.logprob = self.logprobs[i];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_reads_the_normalizer_the_pick_and_the_best_ids_from_the_backends_words() {
        let mut w = [0u32; WORDS];
        w[0] = (2.5f32).to_bits();
        w[1] = (2.0f32).to_bits();
        w[2] = 7;
        w[3] = 9;
        w[2 + MAX_TOP] = (2.0f32).to_bits();
        w[3 + MAX_TOP] = (1.0f32).to_bits();
        let r = Row::from_words(&w, 7, 2);
        assert_eq!(r.logprob, -0.5);
        assert_eq!(&r.ids[0..2], &[7, 9]);
        assert_eq!(r.logprobs[1], -1.5);
        assert_eq!(Row::for_token(r, 9).logprob, -1.5);
        assert!(Row::for_token(r, 3).logprob.is_nan());
    }
}
