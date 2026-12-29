//! Pure host framing parts of the Pillow child decoder: the Python child script, the request framing and the
//! reply parsing. Mirrors the pure host parts of `pil.zig`.

/// The child: a request is the image's length (u64 LE) and bytes; the answer a status byte (0: pixels,
/// 1: Pillow's DecompressionBombError, 2: another error), width, height and the length of what follows
/// (u64 LE each), then the RGB rows or the error's text. The lane refuses past 134,217,728 pixels:
/// twice `Image.MAX_IMAGE_PIXELS`.
pub const SCRIPT: &str = r#"import io, struct, sys, warnings
from PIL import Image
warnings.simplefilter("ignore")
Image.MAX_IMAGE_PIXELS = 67108864
inp, out = sys.stdin.buffer, sys.stdout.buffer
def take(n):
    b = inp.read(n)
    if len(b) < n:
        sys.exit(0)
    return b
out.write(b"PIL" + Image.__version__.encode().ljust(13))
out.flush()
while True:
    data = take(struct.unpack("<Q", take(8))[0])
    try:
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
        px = image.tobytes()
        out.write(struct.pack("<BQQQ", 0, image.width, image.height, len(px)) + px)
    except Image.DecompressionBombError as e:
        m = str(e).encode()
        out.write(struct.pack("<BQQQ", 1, 0, 0, len(m)) + m)
    except Exception as e:
        m = str(e).encode()
        out.write(struct.pack("<BQQQ", 2, 0, 0, len(m)) + m)
    out.flush()"#;

/// The greeting length the child writes on start: "PIL" then its version padded to 13 bytes.
pub const GREETING_BYTES: usize = 16;

/// The version length within the greeting.
pub const VERSION_BYTES: usize = 13;

/// The reply header length: status byte, width, height and body length (u64 LE each).
pub const REPLY_HEADER_BYTES: usize = 25;

/// A request: the image's length (u64 LE) followed by its bytes.
pub fn encode_request(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + data.len());
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(data);
    out
}

/// What Pillow's child answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PilReply {
    Rgb { w: usize, h: usize, px: Vec<u8> },
    Refused(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PilError {
    BadGreeting,
    BadReply,
    /// No python3, or a child that never greeted with Pillow.
    NoPillow,
    /// The child's protocol reply was malformed.
    BadPillowReply,
    /// The child's pipes failed (the caller restarts it once).
    Io(String),
}

impl std::fmt::Display for PilError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PilError::BadGreeting => f.write_str("bad Pillow greeting"),
            PilError::BadReply => f.write_str("bad Pillow reply"),
            PilError::NoPillow => f.write_str("no python3 with Pillow"),
            PilError::BadPillowReply => f.write_str("bad Pillow reply"),
            PilError::Io(e) => write!(f, "Pillow child I/O: {e}"),
        }
    }
}

impl std::error::Error for PilError {}

/// Check the child's 16-byte greeting ("PIL" then its 13-byte version) and return the version.
pub fn parse_greeting(hello: &[u8; GREETING_BYTES]) -> Result<[u8; VERSION_BYTES], PilError> {
    if &hello[0..3] != b"PIL" {
        return Err(PilError::BadGreeting);
    }
    let mut version = [0u8; VERSION_BYTES];
    version.copy_from_slice(&hello[3..16]);
    Ok(version)
}

/// Parse the child's reply header and body. Status 0 carries RGB pixels (`w * h * 3` bytes), 1 carries
/// Pillow's DecompressionBombError text, 2 carries another error's text prefixed as the lane refuses it.
pub fn parse_reply(
    header: &[u8; REPLY_HEADER_BYTES],
    body: &[u8],
) -> Result<PilReply, PilError> {
    let status = header[0];
    let w = u64::from_le_bytes(header[1..9].try_into().unwrap());
    let h = u64::from_le_bytes(header[9..17].try_into().unwrap());
    let n = u64::from_le_bytes(header[17..25].try_into().unwrap());
    if n != body.len() as u64 {
        return Err(PilError::BadReply);
    }
    match status {
        0 => {
            let expected = w
                .checked_mul(h)
                .and_then(|v| v.checked_mul(3))
                .ok_or(PilError::BadReply)?;
            if n != expected {
                return Err(PilError::BadReply);
            }
            let w = usize::try_from(w).map_err(|_| PilError::BadReply)?;
            let h = usize::try_from(h).map_err(|_| PilError::BadReply)?;
            Ok(PilReply::Rgb {
                w,
                h,
                px: body.to_vec(),
            })
        }
        1 => Ok(PilReply::Refused(String::from_utf8_lossy(body).into_owned())),
        2 => Ok(PilReply::Refused(format!(
            "image input: {}",
            String::from_utf8_lossy(body)
        ))),
        _ => Err(PilError::BadReply),
    }
}

/// The long-lived `python3 -I` child that decodes the formats `picture.rs` does not (Pillow's own pixels, the
/// DeepSeek reference's `load_image`).
pub struct Pil {
    child: std::process::Child,
    stdin: Option<std::process::ChildStdin>,
    stdout: std::io::BufReader<std::process::ChildStdout>,
    version: [u8; VERSION_BYTES],
}

/// What Pillow's child decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decoded {
    Rgb(crate::picture::Rgb),
    Refused(String),
}

impl Pil {
    /// The child started and its Pillow named; `Err(NoPillow)` when there is no python3 or no Pillow.
    pub fn start() -> Result<Pil, PilError> {
        use std::process::{Command, Stdio};
        let mut child = Command::new("python3")
            .arg("-I")
            .arg("-c")
            .arg(SCRIPT)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|_| PilError::NoPillow)?;
        let stdin = child.stdin.take().ok_or(PilError::NoPillow)?;
        let stdout = child.stdout.take().ok_or(PilError::NoPillow)?;
        let mut stdout = std::io::BufReader::new(stdout);
        let mut hello = [0u8; GREETING_BYTES];
        if read_exact(&mut stdout, &mut hello).is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(PilError::NoPillow);
        }
        let version = parse_greeting(&hello).map_err(|_| PilError::NoPillow)?;
        Ok(Pil {
            child,
            stdin: Some(stdin),
            stdout,
            version,
        })
    }

    /// Pillow's version, trailing spaces trimmed.
    pub fn version_text(&self) -> &str {
        let end = self
            .version
            .iter()
            .rposition(|b| *b != b' ')
            .map_or(0, |i| i + 1);
        std::str::from_utf8(&self.version[..end]).unwrap_or("")
    }

    /// Ends the child: its stdin closes (the script exits at EOF), then it is reaped.
    pub fn stop(mut self) {
        drop(self.stdin.take());
        let _ = self.child.wait();
    }

    /// The image's RGB as Pillow's `open(...).convert("RGB")` gives it, or the lane's refusal. A child that died is
    /// started again once.
    pub fn decode(&mut self, data: &[u8]) -> Result<Decoded, PilError> {
        match self.exchange(data) {
            Ok(d) => Ok(d),
            Err(PilError::BadPillowReply) | Err(PilError::NoPillow) => Err(PilError::BadPillowReply),
            Err(e) => {
                eprintln!("{{\"vision\": \"Pillow's child failed ({e}): starting it again\"}}");
                let _ = self.child.kill();
                let _ = self.child.wait();
                self.respawn()?;
                self.exchange(data)
            }
        }
    }

    fn respawn(&mut self) -> Result<(), PilError> {
        use std::process::{Command, Stdio};
        let mut child = Command::new("python3")
            .arg("-I")
            .arg("-c")
            .arg(SCRIPT)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|_| PilError::NoPillow)?;
        let stdin = child.stdin.take().ok_or(PilError::NoPillow)?;
        let stdout = child.stdout.take().ok_or(PilError::NoPillow)?;
        let mut stdout = std::io::BufReader::new(stdout);
        let mut hello = [0u8; GREETING_BYTES];
        if read_exact(&mut stdout, &mut hello).is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(PilError::NoPillow);
        }
        let version = parse_greeting(&hello).map_err(|_| PilError::NoPillow)?;
        self.child = child;
        self.stdin = Some(stdin);
        self.stdout = stdout;
        self.version = version;
        Ok(())
    }

    fn exchange(&mut self, data: &[u8]) -> Result<Decoded, PilError> {
        use std::io::Write;
        let stdin = self.stdin.as_mut().ok_or(PilError::NoPillow)?;
        let req = encode_request(data);
        stdin.write_all(&req).map_err(|e| PilError::Io(e.to_string()))?;
        stdin.flush().map_err(|e| PilError::Io(e.to_string()))?;
        let mut head = [0u8; REPLY_HEADER_BYTES];
        read_exact(&mut self.stdout, &mut head).map_err(|e| PilError::Io(e.to_string()))?;
        let w = u64::from_le_bytes(head[1..9].try_into().unwrap());
        let h = u64::from_le_bytes(head[9..17].try_into().unwrap());
        let n = u64::from_le_bytes(head[17..25].try_into().unwrap());
        if head[0] == 0 {
            let expected = w
                .checked_mul(h)
                .and_then(|v| v.checked_mul(3))
                .ok_or(PilError::BadPillowReply)?;
            if n != expected {
                return Err(PilError::BadPillowReply);
            }
        }
        let n = usize::try_from(n).map_err(|_| PilError::BadPillowReply)?;
        let mut body = vec![0u8; n];
        read_exact(&mut self.stdout, &mut body).map_err(|e| PilError::Io(e.to_string()))?;
        match head[0] {
            0 => Ok(Decoded::Rgb(crate::picture::Rgb {
                w: usize::try_from(w).map_err(|_| PilError::BadPillowReply)?,
                h: usize::try_from(h).map_err(|_| PilError::BadPillowReply)?,
                px: body,
            })),
            1 => Ok(Decoded::Refused(String::from_utf8_lossy(&body).into_owned())),
            2 => Ok(Decoded::Refused(format!(
                "image input: {}",
                String::from_utf8_lossy(&body)
            ))),
            _ => Err(PilError::BadPillowReply),
        }
    }
}

fn read_exact(reader: &mut impl std::io::Read, buf: &mut [u8]) -> std::io::Result<()> {
    reader.read_exact(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(status: u8, w: u64, h: u64, n: u64) -> [u8; REPLY_HEADER_BYTES] {
        let mut head = [0u8; REPLY_HEADER_BYTES];
        head[0] = status;
        head[1..9].copy_from_slice(&w.to_le_bytes());
        head[9..17].copy_from_slice(&h.to_le_bytes());
        head[17..25].copy_from_slice(&n.to_le_bytes());
        head
    }

    #[test]
    fn request_framing() {
        let data = b"hello";
        let req = encode_request(data);
        assert_eq!(&req[..8], &5u64.to_le_bytes());
        assert_eq!(&req[8..], data);
        assert_eq!(req.len(), 13);
        assert_eq!(&encode_request(b"")[..], &0u64.to_le_bytes());
    }

    #[test]
    fn greeting_checks_pil() {
        let mut hello = [0u8; GREETING_BYTES];
        hello[..3].copy_from_slice(b"PIL");
        hello[3..16].copy_from_slice(b"12.3.0       ");
        assert_eq!(&parse_greeting(&hello).unwrap(), b"12.3.0       ");
        hello[0] = b'X';
        assert_eq!(parse_greeting(&hello), Err(PilError::BadGreeting));
    }

    #[test]
    fn status_0_reads_rgb() {
        let px = vec![1u8, 2, 3, 4, 5, 6];
        let head = header(0, 2, 1, 6);
        assert_eq!(
            parse_reply(&head, &px).unwrap(),
            PilReply::Rgb {
                w: 2,
                h: 1,
                px: px.clone()
            }
        );
        // px length must equal w*h*3 and n.
        assert_eq!(
            parse_reply(&header(0, 2, 1, 5), &px[..5]),
            Err(PilError::BadReply)
        );
        assert_eq!(
            parse_reply(&header(0, 2, 1, 6), &px[..5]),
            Err(PilError::BadReply)
        );
    }

    #[test]
    fn status_1_and_2_refuse() {
        let body = b"DecompressionBombError";
        assert_eq!(
            parse_reply(&header(1, 0, 0, body.len() as u64), body).unwrap(),
            PilReply::Refused("DecompressionBombError".to_string())
        );
        let body = b"cannot identify image file";
        assert_eq!(
            parse_reply(&header(2, 0, 0, body.len() as u64), body).unwrap(),
            PilReply::Refused("image input: cannot identify image file".to_string())
        );
        // Body length must match the header length.
        assert_eq!(
            parse_reply(&header(1, 0, 0, 3), b"toolong"),
            Err(PilError::BadReply)
        );
    }

    #[test]
    fn bad_status_and_bad_lengths() {
        assert_eq!(parse_reply(&header(3, 0, 0, 0), &[]), Err(PilError::BadReply));
        assert_eq!(parse_reply(&header(255, 0, 0, 1), b"x"), Err(PilError::BadReply));
        assert_eq!(parse_reply(&header(0, 0, 0, 0), &[]).unwrap(), PilReply::Rgb { w: 0, h: 0, px: Vec::new() });
    }
}
