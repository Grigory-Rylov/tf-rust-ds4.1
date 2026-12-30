//! `n` above 1 on chat and completions: choice seeds and the choice cap.

use crate::fields::MOST_CHOICES;

pub const MOST: u32 = MOST_CHOICES;

/// Choice `i`'s seed: choice 0 keeps the request's (so n = 1 is unchanged); the rest are mix(seed ^ i) in 63 bits.
pub fn seed_of(seed: u64, i: u32) -> u64 {
    if i == 0 {
        seed
    } else {
        tf_sampling::lanes::mix(seed ^ i as u64) & ((1u64 << 63) - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choice_zero_keeps_the_request_seed_and_others_mix_in_63_bits() {
        assert_eq!(seed_of(0xFFFF_FFFF_FFFF_FFFF, 0), 0xFFFF_FFFF_FFFF_FFFF);
        let one = seed_of(7, 1);
        let two = seed_of(7, 2);
        assert_eq!(one, tf_sampling::lanes::mix(7 ^ 1) & ((1u64 << 63) - 1));
        assert_ne!(one, two);
        assert_eq!(one >> 63, 0);
        assert_eq!(two >> 63, 0);
        assert_eq!(MOST, 16);
    }
}
