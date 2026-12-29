//! Pure host planning parts of the vision path: the reasoning-effort table the template takes and the payload
//! framing of a prepared image (its six-u32 grid header and patches).
//! Mirrors the pure host parts of `text.zig` and `vision.zig`.

/// A name and its number, as the template's "Reasoning Effort: N" line takes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Effort {
    pub name: &'static str,
    pub value: i64,
}

/// The served lane's effort numbers: rising, inside the template's 1-100, its own three where it names them.
pub const EFFORTS: [Effort; 6] = [
    Effort {
        name: "minimal",
        value: 25,
    },
    Effort {
        name: "low",
        value: 50,
    },
    Effort {
        name: "medium",
        value: 62,
    },
    Effort {
        name: "high",
        value: 75,
    },
    Effort {
        name: "xhigh",
        value: 88,
    },
    Effort {
        name: "max",
        value: 100,
    },
];

/// A prepared image's payload header: six u32 little-endian grid fields, then eight zero bytes.
pub const HEADER_BYTES: usize = 32;

/// The span a picture can take at most (aligner rows, a newline each row, the delimiters).
pub const MAX_SPAN: usize = 4096;

/// The placeholder the template renders for each image (U+FF5C fullwidth vertical line).
pub const PLACEHOLDER: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";

/// A prepared image's grid: padded pixel size, the ViT patch grid and the LLM token grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PayloadGrid {
    pub best_h: usize,
    pub best_w: usize,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
}

impl PayloadGrid {
    /// The six grid fields, little-endian u32, zero-padded to `HEADER_BYTES`.
    pub fn encode(&self) -> [u8; HEADER_BYTES] {
        let mut out = [0u8; HEADER_BYTES];
        let fields = [
            self.best_h,
            self.best_w,
            self.n_vit_h,
            self.n_vit_w,
            self.n_llm_h,
            self.n_llm_w,
        ];
        for (i, x) in fields.into_iter().enumerate() {
            let at = i * 4;
            out[at..at + 4].copy_from_slice(&(x as u32).to_le_bytes());
        }
        out
    }

    /// Read the six grid fields from a payload header; requires at least `HEADER_BYTES` bytes.
    pub fn decode(header: &[u8]) -> Result<Self, VisionPlanError> {
        if header.len() < HEADER_BYTES {
            return Err(VisionPlanError::TooShort);
        }
        let field = |i: usize| -> usize {
            let at = i * 4;
            u32::from_le_bytes([
                header[at],
                header[at + 1],
                header[at + 2],
                header[at + 3],
            ]) as usize
        };
        Ok(Self {
            best_h: field(0),
            best_w: field(1),
            n_vit_h: field(2),
            n_vit_w: field(3),
            n_llm_h: field(4),
            n_llm_w: field(5),
        })
    }

    /// `[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]`.
    pub fn span_tokens(&self) -> usize {
        self.n_llm_h
            .checked_mul(self.n_llm_w.saturating_add(1))
            .and_then(|v| v.checked_add(2))
            .unwrap_or(usize::MAX)
    }

    /// The number of ViT patches in the picture.
    pub fn patches(&self) -> usize {
        self.n_vit_h
            .checked_mul(self.n_vit_w)
            .unwrap_or(usize::MAX)
    }

    /// The payload length for patches of `patch_in` bytes each: the header plus bf16 patches.
    pub fn payload_len(&self, patch_in: usize) -> usize {
        self.patches()
            .checked_mul(patch_in)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(HEADER_BYTES))
            .unwrap_or(usize::MAX)
    }

    /// Check a prepared image's payload: at least the header, exactly the grid's payload length, span within
    /// `MAX_SPAN`, and decode its grid.
    pub fn validate_payload(payload: &[u8], patch_in: usize) -> Result<Self, VisionPlanError> {
        let grid = Self::decode(payload)?;
        if payload.len() != grid.payload_len(patch_in) {
            return Err(VisionPlanError::BadLength);
        }
        if grid.span_tokens() > MAX_SPAN {
            return Err(VisionPlanError::SpanTooLarge);
        }
        Ok(grid)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionPlanError {
    TooShort,
    BadLength,
    SpanTooLarge,
}

impl std::fmt::Display for VisionPlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VisionPlanError::TooShort => f.write_str("bad image payload: shorter than the grid header"),
            VisionPlanError::BadLength => f.write_str("bad image payload: length does not match the grid"),
            VisionPlanError::SpanTooLarge => f.write_str("bad image payload: span exceeds the limit"),
        }
    }
}

impl std::error::Error for VisionPlanError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_numbers_rise_and_match_the_template() {
        let mut last = 0i64;
        for e in EFFORTS {
            assert!(e.value > last && e.value <= 100);
            last = e.value;
        }
        let value = |name: &str| EFFORTS.iter().find(|e| e.name == name).map(|e| e.value);
        assert_eq!(value("low"), Some(50));
        assert_eq!(value("high"), Some(75));
        assert_eq!(value("max"), Some(100));
        assert_eq!(
            EFFORTS.map(|e| e.name),
            ["minimal", "low", "medium", "high", "xhigh", "max"]
        );
        assert_eq!(EFFORTS.map(|e| e.value), [25, 50, 62, 75, 88, 100]);
    }

    #[test]
    fn header_roundtrip() {
        let g = PayloadGrid {
            best_h: 462,
            best_w: 644,
            n_vit_h: 33,
            n_vit_w: 46,
            n_llm_h: 11,
            n_llm_w: 16,
        };
        let buf = g.encode();
        assert_eq!(u32::from_le_bytes(buf[16..20].try_into().unwrap()), 11);
        assert_eq!(&buf[24..32], &[0u8; 8]);
        assert_eq!(PayloadGrid::decode(&buf).unwrap(), g);
        assert_eq!(PayloadGrid::decode(&buf[..31]), Err(VisionPlanError::TooShort));
    }

    #[test]
    fn span_tokens_example() {
        let g = PayloadGrid {
            best_h: 462,
            best_w: 644,
            n_vit_h: 33,
            n_vit_w: 46,
            n_llm_h: 11,
            n_llm_w: 16,
        };
        assert_eq!(g.span_tokens(), 189);
        assert_eq!(g.patches(), 33 * 46);
    }

    #[test]
    fn payload_length_and_validation() {
        const PATCH_IN: usize = 3 * 14 * 14;
        let g = PayloadGrid {
            best_h: 462,
            best_w: 644,
            n_vit_h: 33,
            n_vit_w: 46,
            n_llm_h: 11,
            n_llm_w: 16,
        };
        let n = HEADER_BYTES + g.patches() * PATCH_IN * 2;
        assert_eq!(g.payload_len(PATCH_IN), n);

        let mut payload = vec![0u8; n];
        payload[..HEADER_BYTES].copy_from_slice(&g.encode());
        assert_eq!(
            PayloadGrid::validate_payload(&payload, PATCH_IN).unwrap(),
            g
        );

        // Short header.
        assert_eq!(
            PayloadGrid::validate_payload(&payload[..HEADER_BYTES - 1], PATCH_IN),
            Err(VisionPlanError::TooShort)
        );
        // Exact payload length.
        assert_eq!(
            PayloadGrid::validate_payload(&payload[..n - 1], PATCH_IN),
            Err(VisionPlanError::BadLength)
        );
        let mut long = payload.clone();
        long.push(0);
        assert_eq!(
            PayloadGrid::validate_payload(&long, PATCH_IN),
            Err(VisionPlanError::BadLength)
        );
        // Span limit: one patch, but more than MAX_SPAN tokens.
        let big = PayloadGrid {
            n_vit_h: 1,
            n_vit_w: 1,
            n_llm_h: 4096,
            n_llm_w: 1,
            ..PayloadGrid::default()
        };
        assert!(big.span_tokens() > MAX_SPAN);
        let mut big_payload = vec![0u8; big.payload_len(PATCH_IN)];
        big_payload[..HEADER_BYTES].copy_from_slice(&big.encode());
        assert_eq!(
            PayloadGrid::validate_payload(&big_payload, PATCH_IN),
            Err(VisionPlanError::SpanTooLarge)
        );
    }
}
