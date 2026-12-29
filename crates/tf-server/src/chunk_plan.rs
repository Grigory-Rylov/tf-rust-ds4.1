//! Where a prompt's prefill chunks start (Python's PrefillPlan and message_markers):
//! prompts that agree up to a start cut alike up to it. Mirrors `chunk_plan.zig` Plan/starts/withCut.

/// Chunk starts: 0, then the first resume point `min_chunk` or more tokens on, else `step` tokens on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// 0: the engine cuts prompts itself.
    pub step: u32,
    /// The special tokens that open any message.
    pub openers: Vec<u32>,
    /// The tokens that open an assistant message.
    pub assistant: Vec<u32>,
    pub min_chunk: u32,
}

impl Default for Plan {
    fn default() -> Self {
        Self {
            step: 0,
            openers: Vec::new(),
            assistant: Vec::new(),
            min_chunk: 256,
        }
    }
}

impl Plan {
    /// Resume points: every assistant message's start, and the second message's.
    fn points(&self, ids: &[u32]) -> Vec<u32> {
        let mut found: Vec<u32> = Vec::new();
        let mut seen: usize = 0;
        if !self.openers.is_empty() {
            for (i, &t) in ids.iter().enumerate() {
                if !self.openers.contains(&t) {
                    continue;
                }
                seen += 1;
                if seen == 2 {
                    found.push(i as u32);
                    break;
                }
            }
        }
        let k = self.assistant.len();
        if k > 0 && ids.len() >= k {
            for i in 0..=ids.len() - k {
                if &ids[i..i + k] == self.assistant.as_slice() {
                    found.push(i as u32);
                }
            }
        }
        found.sort_unstable();
        let mut out: Vec<u32> = Vec::with_capacity(found.len());
        for q in found {
            if q > 0 && out.last().copied() != Some(q) {
                out.push(q);
            }
        }
        out
    }

    /// The starts after 0 of `ids`' chunks; empty with no step.
    pub fn starts(&self, ids: &[u32]) -> Vec<u32> {
        if self.step == 0 {
            return Vec::new();
        }
        let found = if (!self.openers.is_empty() || !self.assistant.is_empty()) && ids.len() > 1 {
            self.points(ids)
        } else {
            Vec::new()
        };
        let mut out: Vec<u32> = Vec::new();
        let mut last: usize = 0;
        let mut i: usize = 0;
        loop {
            // too close to the last start: merged into its chunk
            while i < found.len() && (found[i] as usize) < last.saturating_add(self.min_chunk as usize) {
                i += 1;
            }
            let mut next = last.saturating_add(self.step as usize);
            if i < found.len() && (found[i] as usize) < next {
                next = found[i] as usize;
            }
            if next >= ids.len() {
                return out;
            }
            out.push(next as u32);
            last = next;
        }
    }
}

/// `starts` with `cut` too: a state kept just before a conversation's own text reads only shared tokens.
pub fn with_cut(starts: &[u32], cut: u32, len: usize, min_chunk: u32) -> Vec<u32> {
    if cut == 0 || cut as usize >= len {
        return starts.to_vec();
    }
    let mut out: Vec<u32> = Vec::with_capacity(starts.len() + 1);
    for &s in starts {
        let distance = s.max(cut) - s.min(cut);
        if distance >= min_chunk {
            out.push(s);
        }
    }
    out.push(cut);
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_step_cuts_nothing_and_steps_regularly() {
        assert!(Plan::default().starts(&[1, 2, 3, 4]).is_empty());
        let plan = Plan {
            step: 100,
            min_chunk: 256,
            ..Plan::default()
        };
        assert_eq!(plan.starts(&[0u32; 250]), vec![100, 200]);
        assert_eq!(plan.starts(&[0u32; 100]), vec![]);
        assert_eq!(plan.starts(&[0u32; 300]), vec![100, 200]);
    }

    #[test]
    fn markers_become_resume_points_and_merge_inside_min_chunk() {
        let plan = Plan {
            step: 1000,
            openers: vec![9],
            assistant: vec![7, 8],
            min_chunk: 256,
        };
        let mut ids = vec![0u32; 1200];
        ids[100] = 9;
        ids[200] = 9; // second opener -> point 200
        ids[300] = 7;
        ids[301] = 8; // assistant header -> point 300
        ids[900] = 7;
        ids[901] = 8; // assistant header -> point 900
        assert_eq!(plan.points(&ids), vec![200, 300, 900]);
        // 200 is within min_chunk of the start 0, so it is absorbed; 300 and 900 become the cuts.
        assert_eq!(plan.starts(&ids), vec![300, 900]);
    }

    #[test]
    fn with_cut_drops_starts_too_near_and_sorts() {
        assert_eq!(with_cut(&[100, 300], 0, 1000, 256), vec![100, 300]);
        assert_eq!(with_cut(&[100, 300], 1000, 1000, 256), vec![100, 300]);
        assert_eq!(with_cut(&[100, 300, 900], 400, 1000, 256), vec![100, 400, 900]);
        assert_eq!(with_cut(&[100, 300, 900], 500, 1000, 256), vec![100, 500, 900]);
        assert_eq!(with_cut(&[100, 300, 900], 600, 1000, 256), vec![100, 300, 600, 900]);
    }
}
