//! Pure RDMA ring planning: slot parts over devices, sequence immediates, arrivals, send
//! completions, two-hop collectives and settings validation.
//! Mirrors `families/dsv41/rdma_seq.zig`, `comm.zig` and `rdma.zig`.

use crate::cuda_nccl::DataType;

pub const MAX_RANKS: usize = 8;
pub const MAX_DEVICES: usize = 4;
pub const MAX_SLOTS: usize = 16;

pub const DEFAULT_GID_INDEX: u8 = 5;

/// Device `d`'s part of an `n`-byte slot over `nd` devices: whole 16-byte units each, the last device takes the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub off: u64,
    pub len: u64,
}

pub fn part(n: u64, nd: u32, d: u32) -> Part {
    if nd == 0 || d >= nd {
        return Part { off: 0, len: 0 };
    }
    let unit = n / 16 / u64::from(nd) * 16;
    let off = unit * u64::from(d);
    let len = if d == nd - 1 { n - off } else { unit };
    Part { off, len }
}

/// The immediate a write carries: its sequence's low 32 bits, in network order as the Python build's ring sends it.
pub fn immediate(q: u64) -> u32 {
    (q as u32).to_be()
}

/// A receive completion's immediate back to a sequence. A device delivers a peer's parts in order, so it extends
/// `last`, the sequence that device delivered from that peer before.
pub fn extend(last: u64, imm: u32) -> u64 {
    let mut q = (last & !0xffff_ffff) | u64::from(u32::from_be(imm));
    if q <= last {
        q += 1 << 32;
    }
    q
}

/// The sequences that became publishable after an arrival; none when `from > to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arrival {
    pub from: u64,
    pub to: u64,
}

/// What each peer has delivered: the last sequence each device brought and the last one published in the flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arrivals {
    pub nd: u32,
    pub got: [[u64; MAX_DEVICES]; MAX_RANKS],
    pub published: [u64; MAX_RANKS],
}

impl Arrivals {
    pub fn new(nd: u32) -> Self {
        Arrivals {
            nd,
            got: [[0; MAX_DEVICES]; MAX_RANKS],
            published: [0; MAX_RANKS],
        }
    }

    /// A receive completion from `peer` on device `d`: the sequences `from`..`to` (inclusive; none when from > to) whose
    /// every part is now in, to publish in order.
    pub fn arrive(&mut self, peer: usize, d: usize, imm: u32) -> Arrival {
        if self.nd == 0
            || self.nd as usize > MAX_DEVICES
            || peer >= MAX_RANKS
            || d >= self.nd as usize
        {
            return Arrival {
                from: self.published.get(peer).copied().unwrap_or(0) + 1,
                to: self.published.get(peer).copied().unwrap_or(0),
            };
        }
        self.got[peer][d] = extend(self.got[peer][d], imm);
        let mut in_seq = self.got[peer][0];
        for device in 1..self.nd as usize {
            in_seq = in_seq.min(self.got[peer][device]);
        }
        let from = self.published[peer] + 1;
        if in_seq > self.published[peer] {
            self.published[peer] = in_seq;
        }
        Arrival { from, to: in_seq }
    }
}

/// Write completions a gather's slot still owes: one a peer and device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sends {
    pub need: u32,
    pub slots: u32,
    pub seq: [u64; MAX_SLOTS],
    pub done: [u32; MAX_SLOTS],
}

impl Sends {
    pub fn new(need: u32, slots: u32) -> Self {
        Sends {
            need,
            slots,
            seq: [0; MAX_SLOTS],
            done: [0; MAX_SLOTS],
        }
    }

    /// One completed write of sequence `q`: `q` when it was the last its slot owed (the slot may be staged again).
    pub fn complete(&mut self, q: u64) -> Option<u64> {
        if self.slots == 0 || self.slots as usize > MAX_SLOTS {
            return None;
        }
        let slot = (q % u64::from(self.slots)) as usize;
        if self.seq[slot] != q {
            self.seq[slot] = q;
            self.done[slot] = 0;
        }
        self.done[slot] += 1;
        if self.done[slot] == self.need {
            Some(q)
        } else {
            None
        }
    }
}

/// One point-to-point step of a two-hop all-gather: the slots (rank indices) this rank sends to `peer`, then the
/// slots it receives from it, in posting order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hop {
    pub peer: u32,
    pub send: [u32; 2],
    pub recv: [u32; 2],
    pub n: usize,
}

/// Rank g's two hops on four ranks (g ^ 2, then g ^ 1).
pub fn hops(g: u32) -> [Hop; 2] {
    [
        Hop {
            peer: g ^ 2,
            send: [g, 0],
            recv: [g ^ 2, 0],
            n: 1,
        },
        Hop {
            peer: g ^ 1,
            send: [g, g ^ 2],
            recv: [g ^ 1, g ^ 3],
            n: 2,
        },
    ]
}

pub fn data_type_size(dtype: DataType) -> usize {
    match dtype {
        DataType::I8 | DataType::U8 => 1,
        DataType::F16 | DataType::Bf16 => 2,
        DataType::I32 | DataType::U32 | DataType::F32 => 4,
        DataType::I64 | DataType::U64 | DataType::F64 => 8,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub slots: u32,
    pub max_bytes: usize,
    pub gid_index: u8,
    pub stage_blocks: u32,
    pub collect_blocks: u32,
    pub collect_grain: u32,
    pub pdl: bool,
    pub own_early: bool,
    pub unroll: bool,
    pub fence: bool,
    pub probing: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            slots: 4,
            max_bytes: 0,
            gid_index: DEFAULT_GID_INDEX,
            stage_blocks: 16,
            collect_blocks: 48,
            collect_grain: 4,
            pdl: true,
            own_early: true,
            unroll: true,
            fence: true,
            probing: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsError {
    BadSlots,
    BadMaxBytes,
    BadDevices,
    BadWorld,
    BadRank,
}

impl Settings {
    /// Defaults with `max_bytes` set.
    pub fn new(max_bytes: usize) -> Self {
        Settings {
            max_bytes,
            ..Settings::default()
        }
    }

    pub fn validate(&self, devices: usize, rank: u32, world: u32) -> Result<(), SettingsError> {
        if !(2..=MAX_RANKS as u32).contains(&world) {
            return Err(SettingsError::BadWorld);
        }
        if rank >= world {
            return Err(SettingsError::BadRank);
        }
        if devices == 0 || devices > MAX_DEVICES {
            return Err(SettingsError::BadDevices);
        }
        if !(2..=MAX_SLOTS as u32).contains(&self.slots) {
            return Err(SettingsError::BadSlots);
        }
        if self.max_bytes == 0 || self.max_bytes % 64 != 0 {
            return Err(SettingsError::BadMaxBytes);
        }
        Ok(())
    }
}

/// TF_RDMA_GID: the RDMA rings' source GID index (the port's RoCE v2 IPv4 entry); 5 as served on the recipe authors'
/// nodes.
pub fn rdma_gid_from_env() -> u8 {
    gid_from_value(std::env::var("TF_RDMA_GID").ok().as_deref())
}

fn gid_from_value(value: Option<&str>) -> u8 {
    value
        .and_then(|v| v.parse::<u8>().ok())
        .unwrap_or(DEFAULT_GID_INDEX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rdma_plan_parts_cover_whole_16_byte_units_and_the_last_takes_the_rest() {
        let a = part(120_000, 2, 0);
        let b = part(120_000, 2, 1);
        assert_eq!(a, Part { off: 0, len: 60_000 });
        assert_eq!(b, Part { off: 60_000, len: 60_000 });
        let c = part(48, 2, 1);
        assert_eq!(c, Part { off: 16, len: 32 });
        assert_eq!(part(0, 2, 0).len, 0);
        assert_eq!(part(0, 2, 1).len, 0);
        assert_eq!(part(4096, 1, 0).len, 4096);
    }

    #[test]
    fn rdma_plan_immediates_extend_a_devices_last_sequence_across_the_32_bit_wrap() {
        assert_eq!(extend(0, immediate(1)), 1);
        assert_eq!(extend(6, immediate(7)), 7);
        assert_eq!(extend(0xffff_ffff, immediate(1 << 32)), 1 << 32);
        assert_eq!(
            extend((1 << 32) + 2, immediate((1 << 32) + 3)),
            (1 << 32) + 3
        );
        // the Python build's htonl: the wire bytes are big-endian
        assert_eq!(u32::from_be(immediate(0x0102_0304)), 0x0102_0304);
    }

    #[test]
    fn rdma_plan_sequence_publishes_once_every_device_delivered_its_part() {
        let mut a = Arrivals::new(2);
        let mut r = a.arrive(1, 0, immediate(1));
        assert!(r.from > r.to);
        r = a.arrive(1, 0, immediate(2));
        assert!(r.from > r.to);
        r = a.arrive(1, 1, immediate(1));
        assert_eq!(r, Arrival { from: 1, to: 1 });
        r = a.arrive(1, 1, immediate(2));
        assert_eq!(r, Arrival { from: 2, to: 2 });
        // another peer is independent
        r = a.arrive(3, 1, immediate(1));
        assert!(r.from > r.to);
        // one device: every completion publishes its sequence
        let mut b = Arrivals::new(1);
        r = b.arrive(0, 0, immediate(1));
        assert_eq!(r.to, 1);
    }

    #[test]
    fn rdma_plan_slot_completes_after_its_last_write() {
        let mut s = Sends::new(6, 4);
        for _ in 0..5 {
            assert_eq!(s.complete(1), None);
        }
        assert_eq!(s.complete(1), Some(1));
        // sequence 5 reuses slot 1 and starts its own count
        for _ in 0..5 {
            assert_eq!(s.complete(5), None);
        }
        assert_eq!(s.complete(2), None);
        assert_eq!(s.complete(5), Some(5));
    }

    #[test]
    fn rdma_plan_hops_partner_symmetrically_on_four_ranks() {
        for g in 0..4u32 {
            let h = hops(g);
            assert_eq!(h[0].peer, g ^ 2);
            assert_eq!(h[1].peer, g ^ 1);
            assert_eq!(h[0].n, 1);
            assert_eq!(h[1].n, 2);
            let p0 = hops(g ^ 2);
            assert_eq!(h[0].send[..h[0].n], p0[0].recv[..p0[0].n]);
            assert_eq!(h[0].recv[..h[0].n], p0[0].send[..p0[0].n]);
            let p1 = hops(g ^ 1);
            assert_eq!(h[1].send[..h[1].n], p1[1].recv[..p1[1].n]);
            assert_eq!(h[1].recv[..h[1].n], p1[1].send[..p1[1].n]);
        }
    }

    #[test]
    fn rdma_plan_data_type_sizes() {
        assert_eq!(data_type_size(DataType::I8), 1);
        assert_eq!(data_type_size(DataType::U8), 1);
        assert_eq!(data_type_size(DataType::F16), 2);
        assert_eq!(data_type_size(DataType::Bf16), 2);
        assert_eq!(data_type_size(DataType::I32), 4);
        assert_eq!(data_type_size(DataType::U32), 4);
        assert_eq!(data_type_size(DataType::F32), 4);
        assert_eq!(data_type_size(DataType::I64), 8);
        assert_eq!(data_type_size(DataType::U64), 8);
        assert_eq!(data_type_size(DataType::F64), 8);
    }

    #[test]
    fn rdma_plan_settings_defaults_and_validation() {
        let s = Settings::new(4096);
        assert_eq!(s.slots, 4);
        assert_eq!(s.gid_index, 5);
        assert_eq!(s.stage_blocks, 16);
        assert_eq!(s.collect_blocks, 48);
        assert_eq!(s.collect_grain, 4);
        assert!(s.pdl && s.own_early && s.unroll && s.fence);
        assert!(!s.probing);
        assert_eq!(s.validate(2, 0, 2), Ok(()));

        assert_eq!(
            Settings { slots: 1, ..s }.validate(2, 0, 2),
            Err(SettingsError::BadSlots)
        );
        assert_eq!(
            Settings { slots: 17, ..s }.validate(2, 0, 2),
            Err(SettingsError::BadSlots)
        );
        assert_eq!(
            Settings { max_bytes: 0, ..s }.validate(2, 0, 2),
            Err(SettingsError::BadMaxBytes)
        );
        assert_eq!(
            Settings { max_bytes: 100, ..s }.validate(2, 0, 2),
            Err(SettingsError::BadMaxBytes)
        );
        assert_eq!(s.validate(0, 0, 2), Err(SettingsError::BadDevices));
        assert_eq!(s.validate(5, 0, 2), Err(SettingsError::BadDevices));
        assert_eq!(s.validate(2, 0, 1), Err(SettingsError::BadWorld));
        assert_eq!(s.validate(2, 0, 9), Err(SettingsError::BadWorld));
        assert_eq!(s.validate(2, 2, 2), Err(SettingsError::BadRank));
    }

    #[test]
    fn rdma_plan_gid_parses_from_value_or_defaults_to_5() {
        assert_eq!(gid_from_value(None), 5);
        assert_eq!(gid_from_value(Some("7")), 7);
        assert_eq!(gid_from_value(Some("300")), 5);
        assert_eq!(gid_from_value(Some("abc")), 5);
        assert_eq!(rdma_gid_from_env(), 5);
    }
}
