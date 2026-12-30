//! Milliseconds by an integer key (rows or drafts): the int -> float dicts the depth rule reads in Python.

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table {
    pub slots: Vec<Option<f64>>,
}

impl Table {
    pub fn new() -> Self {
        Self { slots: Vec::new() }
    }

    pub fn get(&self, key: i64) -> Option<f64> {
        if key < 0 || key >= self.slots.len() as i64 {
            return None;
        }
        self.slots[key as usize]
    }

    /// Set `key` (growing the table): keys are small non-negative ints.
    pub fn put(&mut self, key: i64, value: f64) {
        assert!(key >= 0);
        let at = key as usize;
        if at >= self.slots.len() {
            self.slots.resize(at + 1, None);
        }
        self.slots[at] = Some(value);
    }

    /// Python's `not costs`: no key set.
    pub fn empty(&self) -> bool {
        for slot in &self.slots {
            if slot.is_some() {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_get_and_put() {
        let mut t = Table::default();
        assert!(t.empty());
        t.put(3, 1.5);
        assert_eq!(t.get(3), Some(1.5));
        assert_eq!(t.get(2), None);
        assert_eq!(t.get(-1), None);
    }
}
