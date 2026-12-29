//! The loop guard's novelty signal (TensorFold 0.6's call_gate.ThinkLoop, on token ids): a reply still thinking whose
//! reasoning stopped saying anything new. A window of `width` reply tokens is dry when less than `least` of its token
//! `gram`-grams (with the `gram - 1` tokens before it) were in no earlier window; `windows` dry windows in a row fire.
//! A templated loop, each line fresh while its 8-grams recycle, has no exact cycle for `cycleAt` to find; this sees it.
use std::collections::HashSet;

pub const WIDTH: usize = 1024;
pub const GRAM: usize = 8;
pub const LEAST: f64 = 0.02;

#[derive(Clone, Debug)]
pub struct Novelty {
    pub windows: u32,
    pub seen: HashSet<[u32; GRAM]>, // every earlier window's grams
    pub start: usize,               // the open window's first reply token
    pub dry: u32,                   // windows in a row with less than `least` new
}

impl Novelty {
    pub fn new(windows: u32) -> Self {
        Self { windows, seen: HashSet::new(), start: 0, dry: 0 }
    }

    /// The share of the grams of `head` then `tail` that no earlier window had, each counted as often as it occurs.
    fn share(&self, head: &[u32], tail: &[u32]) -> f64 {
        let grams = (head.len() + tail.len()).saturating_sub(GRAM - 1);
        let mut fresh: usize = 0;
        for j in 0..grams {
            let mut key: [u32; GRAM] = [0; GRAM];
            for (idx, k) in key.iter_mut().enumerate() {
                let at = j + idx;
                *k = if at < head.len() { head[at] } else { tail[at - head.len()] };
            }
            fresh += usize::from(!self.seen.contains(&key));
        }
        fresh as f64 / grams.max(1) as f64
    }

    /// Count the reply's newest token, the think block still open: at a window's end, the window's share of new grams
    /// (its grams join `seen`); null inside a window.
    pub fn observe(&mut self, reply: &[u32]) -> Option<f64> {
        if reply.len() < self.start + WIDTH {
            return None;
        }
        let seq_start = self.start.saturating_sub(GRAM - 1);
        let seq = &reply[seq_start..self.start + WIDTH];
        let new = self.share(seq, &[]);
        let count = seq.len() + 1 - GRAM;
        self.seen.reserve(count);
        for j in 0..count {
            let mut key: [u32; GRAM] = [0; GRAM];
            key.copy_from_slice(&seq[j..j + GRAM]);
            self.seen.insert(key);
        }
        self.start += WIDTH;
        self.dry = if new < LEAST { self.dry + 1 } else { 0 };
        Some(new)
    }

    /// Whether the window `observe` just ended fires: the `windows`-th dry one in a row.
    pub fn fires(&self) -> bool {
        self.dry >= self.windows
    }

    /// The index in `tokens`, the reply's next ones, whose window end fires as `observe` and `fires` would decide it;
    /// read-only. Only a batch's first window end may fire (ThinkLoop.cut), and the stream's commit keeps to that.
    pub fn fires_at(&self, reply: &[u32], tokens: &[u32]) -> Option<usize> {
        let need = self.start + WIDTH - reply.len(); // tokens until the open window ends
        if need > tokens.len() || self.dry + 1 < self.windows {
            return None;
        }
        let seq_start = self.start.saturating_sub(GRAM - 1);
        if self.share(&reply[seq_start..], &tokens[0..need]) < LEAST {
            Some(need - 1)
        } else {
            None
        }
    }
}

/// Sequences the tests share with the Python reference (call_gate.ThinkLoop driven token by token): fresh tokens, a
/// loop of 13 (longer than `cycleAt`'s periods), and a three-letter LCG text whose grams run out.
pub mod reference {
    pub fn fresh(out: &mut Vec<u32>, from: u32, count: usize) {
        for i in 0..count {
            out.push(1000 + from + i as u32);
        }
    }

    pub fn loop13(out: &mut Vec<u32>, count: usize) {
        for j in 0..count {
            out.push(5000 + (j % 13) as u32);
        }
    }

    pub fn lcg(out: &mut Vec<u32>, count: usize) {
        let mut x: u64 = 1;
        for _ in 0..count {
            x = (1103515245 * x + 12345) % (1 << 31);
            out.push(7000 + ((x >> 16) % 3) as u32);
        }
    }
}

/// Each finished window's share of new grams over `tokens`, token by token.
#[cfg(test)]
fn shares(tokens: &[u32]) -> Vec<f64> {
    let mut n = Novelty::new(10);
    let mut out = Vec::new();
    for end in 1..tokens.len() + 1 {
        if let Some(new) = n.observe(&tokens[0..end]) {
            out.push(new);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_windows_share_of_new_grams_is_the_python_guards() {
        let mut tokens: Vec<u32> = Vec::new();
        reference::fresh(&mut tokens, 0, 2500);
        reference::loop13(&mut tokens, 20000);
        let got = shares(&tokens);
        assert_eq!(&got[0..6], &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);

        // the LCG text: each window's new grams, as the Python guard counts them (the first window has 1017 grams)
        tokens.clear();
        reference::lcg(&mut tokens, 60 * WIDTH);
        let got = shares(&tokens);
        let fresh: [u16; 60] = [
            1017, 880, 756, 658, 546, 440, 414, 340, 288, 244, 225, 148, 159, 144, 113, 100, 89, 84, 70, 62, 39, 30,
            27, 31, 29, 29, 26, 15, 19, 5, 8, 7, 11, 5, 2, 4, 2, 4, 2, 0, 1, 0, 2, 1, 2, 0, 1, 2, 1, 1, 1, 0, 0, 0, 1,
            0, 0, 0, 0, 0,
        ];
        assert_eq!(fresh.len(), got.len());
        for (i, (&new, &count)) in got.iter().zip(fresh.iter()).enumerate() {
            let denom = if i == 0 { 1017.0 } else { 1024.0 };
            assert_eq!(new, count as f64 / denom);
        }
    }

    #[test]
    fn a_batchs_window_end_fires_where_the_token_by_token_count_does() {
        let mut tokens: Vec<u32> = Vec::new();
        reference::loop13(&mut tokens, 4 * WIDTH);
        let mut n = Novelty::new(2);
        for end in 1..WIDTH + 1 {
            let _ = n.observe(&tokens[0..end]);
        }
        assert_eq!(n.fires_at(&tokens[0..WIDTH], &tokens[WIDTH..2 * WIDTH]), None); // the first dry window
        for end in WIDTH + 1..2 * WIDTH + 1 {
            let _ = n.observe(&tokens[0..end]);
        }
        assert!(n.dry == 1 && !n.fires());
        let reply = &tokens[0..2 * WIDTH + 5];
        for end in 2 * WIDTH + 1..reply.len() + 1 {
            let _ = n.observe(&tokens[0..end]);
        }
        assert_eq!(n.fires_at(reply, &tokens[reply.len()..]), Some(WIDTH - 6));
        assert_eq!(n.fires_at(reply, &tokens[reply.len()..3 * WIDTH - 1]), None); // ends after
        for end in reply.len() + 1..3 * WIDTH + 1 {
            let _ = n.observe(&tokens[0..end]);
        }
        assert!(n.dry == 2 && n.fires());
    }
}
