//! Ranks' liveness lines: a 64-byte record carries ready digests and error names, and NCCL_COMM_ID
//! names the host and port the lines use. Mirrors the pure parts of `cuda/tp_watch.zig`.

use std::net::{Ipv4Addr, SocketAddrV4};

pub const RECORD_BYTES: usize = 64;
pub const TEXT_BYTES: usize = 56;
pub const READY_KIND: u32 = 1;
pub const ERROR_KIND: u32 = 2;
pub const MAX_LINES: usize = 16;

/// One record on a line: ready, or an error and its name.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub kind: u32,
    pub rank: u32,
    pub text: [u8; TEXT_BYTES],
}

impl Record {
    pub fn new(kind: u32, rank: u32) -> Self {
        Self {
            kind,
            rank,
            text: [0; TEXT_BYTES],
        }
    }

    /// A ready record carrying the first 32 bytes of the rank's checkpoint digest.
    pub fn ready(rank: u32, digest: &[u8; 32]) -> Self {
        let mut r = Self::new(READY_KIND, rank);
        r.text[..32].copy_from_slice(digest);
        r
    }

    /// An error record carrying `name`, cut to the record's 56 text bytes.
    pub fn error(rank: u32, name: &[u8]) -> Self {
        let mut r = Self::new(ERROR_KIND, rank);
        let n = name.len().min(TEXT_BYTES);
        r.text[..n].copy_from_slice(&name[..n]);
        r
    }

    /// The NUL-terminated text, as the watcher logs it.
    pub fn text(&self) -> &[u8] {
        let n = self
            .text
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(TEXT_BYTES);
        &self.text[..n]
    }

    pub fn to_bytes(&self) -> [u8; RECORD_BYTES] {
        let mut out = [0u8; RECORD_BYTES];
        out[..4].copy_from_slice(&self.kind.to_ne_bytes());
        out[4..8].copy_from_slice(&self.rank.to_ne_bytes());
        out[8..].copy_from_slice(&self.text);
        out
    }

    pub fn from_bytes(bytes: &[u8; RECORD_BYTES]) -> Self {
        let mut text = [0u8; TEXT_BYTES];
        text.copy_from_slice(&bytes[8..]);
        Self {
            kind: u32::from_ne_bytes(bytes[..4].try_into().unwrap()),
            rank: u32::from_ne_bytes(bytes[4..8].try_into().unwrap()),
            text,
        }
    }
}

/// NCCL_COMM_ID's host (IPv4) at its port plus one, wrapping at 16 bits.
pub fn parse_address(id: &str) -> Option<SocketAddrV4> {
    let colon = id.rfind(':')?;
    let port = id[colon + 1..].parse::<u16>().ok()?;
    let ip = id[..colon].parse::<Ipv4Addr>().ok()?;
    Some(SocketAddrV4::new(ip, port.wrapping_add(1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_is_64_bytes_and_a_name_past_56_bytes_is_cut() {
        assert_eq!(std::mem::size_of::<Record>(), RECORD_BYTES);
        let name = [b'x'; 70];
        let r = Record::error(1, &name);
        assert_eq!(r.text().len(), 56);
        assert_eq!(r.text(), &[b'x'; 56]);
        let bytes = r.to_bytes();
        assert_eq!(bytes.len(), 64);
        let back = Record::from_bytes(&bytes);
        assert_eq!(back, r);
    }

    #[test]
    fn ready_records_carry_the_digest_and_zero_text_stops_at_nul() {
        let digest: [u8; 32] = std::array::from_fn(|i| i as u8 + 1);
        let r = Record::ready(3, &digest);
        assert_eq!(r.kind, READY_KIND);
        assert_eq!(r.rank, 3);
        assert_eq!(&r.text[..32], &digest);
        assert_eq!(r.text().len(), 32);
        assert_eq!(Record::from_bytes(&r.to_bytes()), r);
    }

    #[test]
    fn address_takes_the_last_colon_and_adds_one_to_the_port() {
        let a = parse_address("10.0.0.1:1234").unwrap();
        assert_eq!(*a.ip(), Ipv4Addr::new(10, 0, 0, 1));
        assert_eq!(a.port(), 1235);

        let a = parse_address("127.0.0.1:65535").unwrap();
        assert_eq!(a.port(), 0);

        assert!(parse_address("10.0.0.1").is_none());
        assert!(parse_address("10.0.0.1:abc").is_none());
        assert!(parse_address("[::1]:1234").is_none());
        assert!(parse_address("10.0.0.1:70000").is_none());
    }
}
