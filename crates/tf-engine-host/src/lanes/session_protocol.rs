//! Host control-channel preflight: every rank accepts the same session protocol before model boot plans.
//! Mirrors the pure framing and agreement rules of `session_protocol.zig`.

pub const MAX_RANKS: u32 = 64;
pub const TIMEOUT_NS: u64 = 5_000_000_000;

/// Reject older peers before either rank waits for the new image settings frame or v6 op_sess_admit key payload.
pub const IDENTITY: [i64; 2] = [0x4453563431534553, 6];

/// TF_DSV41_IMAGES / TF_DSV41_BIAS_VL as one boot frame ("DSV41IMG", bit 0 images, bit 1 the image bias): both decide
/// the bias tensors a rank loads and the prefill programs both ranks enter, so a rank set otherwise must refuse to boot.
pub fn image_wire(images: bool, bias: bool) -> [i64; 2] {
    [
        0x44535634314d4947,
        images as i64 | ((bias as i64) << 1),
    ]
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionProtocolError {
    #[error("BadSessionProtocolRank")]
    BadSessionProtocolRank,
    #[error("SessionProtocolMismatch")]
    SessionProtocolMismatch,
    #[error("Io")]
    Io,
}

pub trait PlanLink {
    fn world(&self) -> u32;
    fn rank(&self) -> u32;
    fn now_ns(&self) -> u64;
    fn send(&mut self, peer: u32, words: &[i64], deadline: u64)
        -> Result<(), SessionProtocolError>;
    fn recv(
        &mut self,
        peer: u32,
        words: &mut [i64],
        deadline: u64,
    ) -> Result<(), SessionProtocolError>;
}

pub fn preflight(link: &mut impl PlanLink) -> Result<(), SessionProtocolError> {
    agree(link, IDENTITY)
}

pub fn agree(link: &mut impl PlanLink, mine: [i64; 2]) -> Result<(), SessionProtocolError> {
    let world = link.world();
    let rank = link.rank();
    if world == 0 || rank >= world || world > MAX_RANKS {
        return Err(SessionProtocolError::BadSessionProtocolRank);
    }
    if world == 1 {
        return Ok(());
    }
    let deadline = link.now_ns() + TIMEOUT_NS;
    let mut peer = [0i64; 2];
    if rank == 0 {
        let mut ok = true;
        for r in 1..world {
            link.send(r, &mine, deadline)?;
            link.recv(r, &mut peer, deadline)?;
            ok = ok && mine == peer;
        }
        let verdict = [ok as i64];
        for r in 1..world {
            link.send(r, &verdict, deadline)?;
        }
        if !ok {
            return Err(SessionProtocolError::SessionProtocolMismatch);
        }
    } else {
        link.recv(0, &mut peer, deadline)?;
        link.send(0, &mine, deadline)?;
        let mut verdict = [0i64; 1];
        link.recv(0, &mut verdict, deadline)?;
        if verdict[0] != 1 || mine != peer {
            return Err(SessionProtocolError::SessionProtocolMismatch);
        }
    }
    Ok(())
}
