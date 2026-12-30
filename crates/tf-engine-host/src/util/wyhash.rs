//! Zig `std.hash.Wyhash` (wyhash v4.2, streaming): the AOT guard keys and Triton launch fingerprints use it.
//! Mirrors Zig's `lib/std/hash/wyhash.zig` byte for byte.

const SECRET: [u64; 4] = [
    0xa076_1d64_78bd_642f,
    0xe703_7ed1_a0b4_28db,
    0x8ebc_6af0_9c88_c6e3,
    0x5899_65cc_7537_4cc3,
];

#[inline]
fn mum(a: &mut u64, b: &mut u64) {
    let x = (*a as u128).wrapping_mul(*b as u128);
    *a = x as u64;
    *b = (x >> 64) as u64;
}

#[inline]
fn mix(mut a: u64, mut b: u64) -> u64 {
    mum(&mut a, &mut b);
    a ^ b
}

#[inline]
fn read8(data: &[u8]) -> u64 {
    u64::from_le_bytes(data[..8].try_into().unwrap())
}

#[inline]
fn read4(data: &[u8]) -> u64 {
    u32::from_le_bytes(data[..4].try_into().unwrap()) as u64
}

pub struct Wyhash {
    a: u64,
    b: u64,
    state: [u64; 3],
    total_len: usize,
    buf: [u8; 48],
    buf_len: usize,
}

impl Wyhash {
    pub fn init(seed: u64) -> Self {
        let s = seed ^ mix(seed ^ SECRET[0], SECRET[1]);
        Self {
            a: 0,
            b: 0,
            state: [s; 3],
            total_len: 0,
            buf: [0u8; 48],
            buf_len: 0,
        }
    }

    pub fn update(&mut self, input: &[u8]) {
        self.total_len += input.len();
        if input.len() <= 48 - self.buf_len {
            self.buf[self.buf_len..self.buf_len + input.len()].copy_from_slice(input);
            self.buf_len += input.len();
            return;
        }
        let mut i = 0usize;
        if self.buf_len > 0 {
            i = 48 - self.buf_len;
            self.buf[self.buf_len..48].copy_from_slice(&input[..i]);
            let buf = self.buf;
            self.round(&buf);
            self.buf_len = 0;
        }
        while i + 48 < input.len() {
            let block: &[u8; 48] = input[i..i + 48].try_into().unwrap();
            self.round(block);
            i += 48;
        }
        let remaining = &input[i..];
        if remaining.len() < 16 && i >= 48 {
            let rem = 16 - remaining.len();
            self.buf[48 - rem..48].copy_from_slice(&input[i - rem..i]);
        }
        self.buf[..remaining.len()].copy_from_slice(remaining);
        self.buf_len = remaining.len();
    }

    pub fn finalize(&self) -> u64 {
        let mut new_self = Self {
            a: self.a,
            b: self.b,
            state: self.state,
            total_len: self.total_len,
            buf: [0u8; 48],
            buf_len: 0,
        };
        if self.total_len <= 16 {
            new_self.small_key(&self.buf[..self.buf_len]);
        } else {
            let mut scratch = [0u8; 16];
            let (input, offset): (&[u8], usize) = if self.buf_len < 16 {
                let rem = 16 - self.buf_len;
                scratch[..rem].copy_from_slice(&self.buf[48 - rem..48]);
                scratch[rem..16].copy_from_slice(&self.buf[..self.buf_len]);
                (&scratch, rem)
            } else {
                (&self.buf[..self.buf_len], 0)
            };
            new_self.final0();
            new_self.final1(input, offset);
        }
        new_self.final2()
    }

    fn small_key(&mut self, input: &[u8]) {
        if input.len() >= 4 {
            let end = input.len() - 4;
            let quarter = (input.len() >> 3) << 2;
            self.a = (read4(&input[0..]) << 32) | read4(&input[quarter..]);
            self.b = (read4(&input[end..]) << 32) | read4(&input[end - quarter..]);
        } else if !input.is_empty() {
            self.a = ((input[0] as u64) << 16)
                | ((input[input.len() >> 1] as u64) << 8)
                | input[input.len() - 1] as u64;
            self.b = 0;
        } else {
            self.a = 0;
            self.b = 0;
        }
    }

    fn round(&mut self, input: &[u8; 48]) {
        for i in 0..3usize {
            let a = read8(&input[16 * i..]);
            let b = read8(&input[16 * i + 8..]);
            self.state[i] = mix(a ^ SECRET[i + 1], b ^ self.state[i]);
        }
    }

    fn final0(&mut self) {
        self.state[0] ^= self.state[1] ^ self.state[2];
    }

    fn final1(&mut self, input_lb: &[u8], start_pos: usize) {
        let input = &input_lb[start_pos..];
        let mut i = 0usize;
        while i + 16 < input.len() {
            self.state[0] = mix(read8(&input[i..]) ^ SECRET[1], read8(&input[i + 8..]) ^ self.state[0]);
            i += 16;
        }
        self.a = read8(&input_lb[input_lb.len() - 16..input_lb.len() - 8]);
        self.b = read8(&input_lb[input_lb.len() - 8..]);
    }

    fn final2(&mut self) -> u64 {
        self.a ^= SECRET[1];
        self.b ^= self.state[0];
        mum(&mut self.a, &mut self.b);
        mix(self.a ^ SECRET[0] ^ self.total_len as u64, self.b ^ SECRET[1])
    }

    pub fn hash(seed: u64, input: &[u8]) -> u64 {
        let mut self_ = Self::init(seed);
        if input.len() <= 16 {
            self_.small_key(input);
        } else {
            let mut i = 0usize;
            if input.len() >= 48 {
                while i + 48 < input.len() {
                    let block: &[u8; 48] = input[i..i + 48].try_into().unwrap();
                    self_.round(block);
                    i += 48;
                }
                self_.final0();
            }
            self_.final1(input, i);
        }
        self_.total_len = input.len();
        self_.final2()
    }
}

#[cfg(test)]
mod tests {
    use super::Wyhash;

    #[test]
    fn zig_test_vectors() {
        let vectors: [(u64, u64, &[u8]); 7] = [
            (0, 0x0409638ee2bde459, b""),
            (1, 0xa8412d091b5fe0a9, b"a"),
            (2, 0x32dd92e4b2915153, b"abc"),
            (3, 0x8619124089a3a16b, b"message digest"),
            (4, 0x7a43afb61d7f5f40, b"abcdefghijklmnopqrstuvwxyz"),
            (5, 0xff42329b90e50d58, b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"),
            (6, 0xc39cab13b115aad3, b"12345678901234567890123456789012345678901234567890123456789012345678901234567890"),
        ];
        for (seed, expected, input) in vectors {
            assert_eq!(Wyhash::hash(seed, input), expected);
        }
    }

    #[test]
    fn iterative_matches_one_shot() {
        let mut input = [b'Z'; 48].to_vec();
        input.extend_from_slice(b"01234567890abcdefg");
        for i in 0..17 {
            let payload = &input[..input.len() - i];
            let one = Wyhash::hash(0, payload);
            let mut w = Wyhash::init(0);
            w.update(payload);
            assert_eq!(one, w.finalize());
        }
    }
}
