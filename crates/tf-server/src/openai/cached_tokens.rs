//! No reply or counter claims more cached tokens than its prompt holds.

/// The engine's count clamped to the prompt: the reply, its done line and the counter use one value.
pub fn within(cached: Option<u32>, prompt_len: usize) -> usize {
    (cached.unwrap_or(0) as usize).min(prompt_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_tokens_never_exceed_the_prompt() {
        assert_eq!(within(None, 10), 0);
        assert_eq!(within(Some(5), 10), 5);
        assert_eq!(within(Some(20), 10), 10);
        assert_eq!(within(Some(20), 0), 0);
    }
}
