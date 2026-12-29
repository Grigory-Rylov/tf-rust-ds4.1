//! Rank-to-rank TCP link: length-prefixed frames for each round's step and NCCL's id.
//! Mirrors `families/dsv41/link.zig`.

use std::io::{self, Read, Write};
use std::mem::size_of;
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::os::unix::io::{AsRawFd, FromRawFd, RawFd};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkError {
    BadAddress,
    SocketFailed,
    BindFailed,
    ListenFailed,
    AcceptFailed,
    ConnectFailed,
    PeerDown,
    FrameTooLong,
}

impl std::fmt::Display for LinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LinkError::BadAddress => "bad link address",
            LinkError::SocketFailed => "socket failed",
            LinkError::BindFailed => "bind failed",
            LinkError::ListenFailed => "listen failed",
            LinkError::AcceptFailed => "accept failed",
            LinkError::ConnectFailed => "connect failed",
            LinkError::PeerDown => "peer rank went down",
            LinkError::FrameTooLong => "link frame too long",
        })
    }
}

impl std::error::Error for LinkError {}

pub struct Link {
    stream: TcpStream,
}

impl Link {
    fn tune(stream: &TcpStream) {
        let fd = stream.as_raw_fd();
        let one: libc::c_int = 1;
        let busy_us: libc::c_int = 50;
        let one_len = size_of::<libc::c_int>() as libc::socklen_t;
        unsafe {
            libc::setsockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_NODELAY,
                &one as *const _ as *const libc::c_void,
                one_len,
            );
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_BUSY_POLL,
                &busy_us as *const _ as *const libc::c_void,
                one_len,
            );
        }
    }

    /// Rank 0: listen on `ip`:`port` and take the one peer's connection.
    pub fn listen(ip: [u8; 4], port: u16) -> Result<Link, LinkError> {
        let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
        if fd < 0 {
            return Err(LinkError::SocketFailed);
        }
        let one: libc::c_int = 1;
        let one_len = size_of::<libc::c_int>() as libc::socklen_t;
        unsafe {
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_REUSEADDR,
                &one as *const _ as *const libc::c_void,
                one_len,
            );
        }
        let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
        addr.sin_family = libc::AF_INET as libc::sa_family_t;
        addr.sin_port = port.to_be();
        addr.sin_addr = libc::in_addr {
            s_addr: u32::from_ne_bytes(ip),
        };
        let bind = unsafe {
            libc::bind(
                fd,
                &addr as *const _ as *const libc::sockaddr,
                size_of::<libc::sockaddr_in>() as libc::socklen_t,
            )
        };
        if bind != 0 {
            unsafe { libc::close(fd) };
            return Err(LinkError::BindFailed);
        }
        if unsafe { libc::listen(fd, 1) } != 0 {
            unsafe { libc::close(fd) };
            return Err(LinkError::ListenFailed);
        }
        let listener = unsafe { TcpListener::from_raw_fd(fd) };
        let (stream, _) = listener.accept().map_err(|_| LinkError::AcceptFailed)?;
        drop(listener);
        Link::tune(&stream);
        Ok(Link { stream })
    }

    /// Rank 1: connect to rank 0, retrying for up to `seconds` while it starts.
    pub fn connect(ip: [u8; 4], port: u16, seconds: u32) -> Result<Link, LinkError> {
        let target = SocketAddrV4::new(Ipv4Addr::from(ip), port);
        let deadline = Instant::now() + Duration::from_secs(u64::from(seconds));
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let attempt_timeout = if remaining.is_zero() {
                Duration::from_millis(250)
            } else {
                remaining.min(Duration::from_millis(250))
            };
            let started = Instant::now();
            match TcpStream::connect_timeout(&target.into(), attempt_timeout) {
                Ok(stream) => {
                    Link::tune(&stream);
                    return Ok(Link { stream });
                }
                Err(_) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(LinkError::ConnectFailed);
                    }
                    if let Some(wait) = Duration::from_millis(250).checked_sub(started.elapsed()) {
                        let left = deadline.saturating_duration_since(now);
                        if left.is_zero() {
                            return Err(LinkError::ConnectFailed);
                        }
                        std::thread::sleep(wait.min(left));
                    }
                }
            }
        }
    }

    pub fn close(self) {
        drop(self);
    }

    fn write_all(&self, bytes: &[u8]) -> Result<(), LinkError> {
        let mut stream = &self.stream;
        let mut done = 0;
        while done < bytes.len() {
            match stream.write(&bytes[done..]) {
                Ok(0) => return Err(LinkError::PeerDown),
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(LinkError::PeerDown),
            }
        }
        Ok(())
    }

    fn read_all(&self, out: &mut [u8]) -> Result<(), LinkError> {
        let mut stream = &self.stream;
        let mut done = 0;
        while done < out.len() {
            match stream.read(&mut out[done..]) {
                Ok(0) => return Err(LinkError::PeerDown),
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(LinkError::PeerDown),
            }
        }
        Ok(())
    }

    /// One frame: its length (u32, little-endian), then its bytes.
    pub fn send(&self, bytes: &[u8]) -> Result<(), LinkError> {
        let len = u32::try_from(bytes.len()).map_err(|_| LinkError::FrameTooLong)?;
        self.write_all(&len.to_le_bytes())?;
        self.write_all(bytes)
    }

    /// recv, polling the socket without blocking for up to `spin_ns` first; after it the read blocks.
    pub fn recv_spin<'a>(
        &self,
        buf: &'a mut [u8],
        spin_ns: u64,
    ) -> Result<&'a [u8], LinkError> {
        let fd = self.stream.as_raw_fd();
        let mut len = [0u8; 4];
        let mut got = 0usize;
        let start = Instant::now();
        let mut polls: u32 = 0;
        while got < len.len() {
            match recv_nonblocking(fd, &mut len[got..])? {
                Some(n) => got += n,
                None => {
                    polls = polls.wrapping_add(1);
                    if polls % 64 == 0 && start.elapsed().as_nanos() as u64 > spin_ns {
                        break;
                    }
                    std::hint::spin_loop();
                }
            }
        }
        if got < len.len() {
            self.read_all(&mut len[got..])?;
        }
        let n = u32::from_le_bytes(len) as usize;
        if n > buf.len() {
            return Err(LinkError::FrameTooLong);
        }
        self.read_all(&mut buf[..n])?;
        Ok(&buf[..n])
    }

    /// The next frame into `buf` (a frame longer than `buf` is refused); its bytes.
    pub fn recv<'a>(&self, buf: &'a mut [u8]) -> Result<&'a [u8], LinkError> {
        let mut len = [0u8; 4];
        self.read_all(&mut len)?;
        let n = u32::from_le_bytes(len) as usize;
        if n > buf.len() {
            return Err(LinkError::FrameTooLong);
        }
        self.read_all(&mut buf[..n])?;
        Ok(&buf[..n])
    }
}

/// Reads once without blocking; `None` when the socket would block, an error when the peer is gone.
fn recv_nonblocking(fd: RawFd, out: &mut [u8]) -> Result<Option<usize>, LinkError> {
    loop {
        let n = unsafe {
            libc::recv(
                fd,
                out.as_mut_ptr() as *mut libc::c_void,
                out.len(),
                libc::MSG_DONTWAIT,
            )
        };
        if n > 0 {
            return Ok(Some(n as usize));
        }
        if n == 0 {
            return Err(LinkError::PeerDown);
        }
        match io::Error::last_os_error().raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(e) if e == libc::EAGAIN || e == libc::EWOULDBLOCK => return Ok(None),
            _ => return Err(LinkError::PeerDown),
        }
    }
}

/// "192.0.2.7" as four bytes.
pub fn parse_ip(text: &str) -> Result<[u8; 4], LinkError> {
    let mut out = [0u8; 4];
    let mut parts = text.split('.');
    for b in &mut out {
        let part = parts.next().ok_or(LinkError::BadAddress)?;
        if part.is_empty() || !part.bytes().all(|c| c.is_ascii_digit()) {
            return Err(LinkError::BadAddress);
        }
        *b = part.parse::<u8>().map_err(|_| LinkError::BadAddress)?;
    }
    if parts.next().is_some() {
        return Err(LinkError::BadAddress);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn free_port() -> u16 {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.local_addr().unwrap().port()
    }

    #[test]
    fn link_addresses_parse_as_four_bytes() {
        assert_eq!(parse_ip("192.0.2.7"), Ok([192, 0, 2, 7]));
        assert_eq!(parse_ip("10.200.30"), Err(LinkError::BadAddress));
        assert_eq!(parse_ip("256.0.0.1"), Err(LinkError::BadAddress));
        assert_eq!(parse_ip("1.2.3.4.5"), Err(LinkError::BadAddress));
        assert_eq!(parse_ip(""), Err(LinkError::BadAddress));
        assert_eq!(parse_ip("+1.2.3.4"), Err(LinkError::BadAddress));
        assert_eq!(parse_ip("01.2.3.4"), Ok([1, 2, 3, 4]));
    }

    #[test]
    fn link_frames_cross_loopback_in_order() {
        let port = free_port();
        let peer = thread::spawn(move || {
            let link = Link::connect([127, 0, 0, 1], port, 10).unwrap();
            link.send(b"step 1").unwrap();
            link.send(b"").unwrap();
            link.send(b"polled").unwrap();
            link.send(b"late").unwrap();
            link.close();
        });
        let link = Link::listen([127, 0, 0, 1], port).unwrap();
        let mut buf = [0u8; 64];
        assert_eq!(link.recv(&mut buf).unwrap(), b"step 1");
        assert_eq!(link.recv(&mut buf).unwrap(), b"");
        assert_eq!(
            link.recv_spin(&mut buf, 1000 * 1_000_000).unwrap(),
            b"polled"
        );
        assert_eq!(link.recv_spin(&mut buf, 0).unwrap(), b"late");
        peer.join().unwrap();
    }

    #[test]
    fn link_refuses_a_frame_longer_than_the_buffer() {
        let port = free_port();
        let peer = thread::spawn(move || {
            let link = Link::connect([127, 0, 0, 1], port, 10).unwrap();
            link.send(b"too long for the buffer").unwrap();
            link.close();
        });
        let link = Link::listen([127, 0, 0, 1], port).unwrap();
        let mut buf = [0u8; 8];
        assert_eq!(link.recv(&mut buf), Err(LinkError::FrameTooLong));
        peer.join().unwrap();
    }

    #[test]
    fn link_recv_spin_reads_a_ready_frame_without_blocking() {
        let port = free_port();
        let peer = thread::spawn(move || {
            let link = Link::connect([127, 0, 0, 1], port, 10).unwrap();
            link.send(b"ready").unwrap();
            link.send(b"later").unwrap();
            link.close();
        });
        let link = Link::listen([127, 0, 0, 1], port).unwrap();
        let mut buf = [0u8; 16];
        assert_eq!(link.recv_spin(&mut buf, 0).unwrap(), b"ready");
        assert_eq!(link.recv_spin(&mut buf, 50 * 1_000_000).unwrap(), b"later");
        peer.join().unwrap();
    }
}
