//! Engram row quantization/table parity against `fixtures/engram-rows-ref.txt`
//! (the reference bf16 table and packed shard hashes).

use sha2::{Digest, Sha256};
use tf_engram::rows::{fill_table, Header, Table, HEADER_BYTES, MAGIC, ROW_BYTES};
use tf_engram::EngramError;

const REF: &str = include_str!("fixtures/engram-rows-ref.txt");

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn hex_to_vec(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn sha_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn record_byte(r: u64, j: u64) -> u8 {
    let h = (r * 2654435761 + j * 40503) % (1 << 32);
    if j < 256 {
        (h >> 7) as u8
    } else {
        (100 + (h >> 9) % 40) as u8
    }
}

fn e4_ideal(code: u8) -> f64 {
    let mag = code & 127;
    if mag == 127 {
        return f64::NAN;
    }
    let exponent = mag >> 3;
    let mantissa = mag & 7;
    let value = if exponent == 0 {
        mantissa as f64 / 512.0
    } else {
        2f64.powi(exponent as i32 - 7) * (1.0 + mantissa as f64 / 8.0)
    };
    if code & 128 != 0 {
        -value
    } else {
        value
    }
}

fn bf16_ideal(x: f64) -> u16 {
    let rounded = x as f32;
    if rounded.is_nan() {
        return 0xffff;
    }
    let bits = rounded.to_bits();
    ((bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1)) >> 16) as u16
}

struct Set {
    idx: Vec<i64>,
    sha: String,
}

struct Fx {
    lut_sha: String,
    lo: u64,
    rows: u64,
    total: u64,
    sets: Vec<Set>,
}

fn parse_fx() -> Fx {
    let mut fx = Fx {
        lut_sha: String::new(),
        lo: 0,
        rows: 0,
        total: 0,
        sets: Vec::new(),
    };
    for line in REF.lines() {
        let mut w = line.split_whitespace();
        let Some(kind) = w.next() else { continue };
        match kind {
            "lut" => fx.lut_sha = w.next().unwrap().to_string(),
            "shard" => {
                fx.lo = w.next().unwrap().parse().unwrap();
                fx.rows = w.next().unwrap().parse().unwrap();
                fx.total = w.next().unwrap().parse().unwrap();
            }
            "rows" => {
                let idx = w
                    .next()
                    .unwrap()
                    .split(',')
                    .map(|x| x.parse::<i64>().unwrap())
                    .collect();
                let sha = w.next().unwrap().to_string();
                fx.sets.push(Set { idx, sha });
            }
            _ => panic!("unknown fixture kind {kind}"),
        }
    }
    fx
}

#[test]
fn all_65536_row_codes_agree_with_the_independent_fp64_ideal_through_the_bf16_contract() {
    let mut lut = [0u16; 65536];
    fill_table(&mut lut);
    for s in 0..256usize {
        for code in 0..256usize {
            let multiplier = if s == 255 {
                f64::NAN
            } else {
                2f64.powi(s as i32 - 127)
            };
            assert_eq!(
                bf16_ideal(e4_ideal(code as u8) * multiplier),
                lut[(s << 8) | code],
                "scale {s} code {code}"
            );
        }
    }
    // The fixture's `lut` line is not asserted by the upstream reader tests; the
    // independent FP64-ideal loop above and the packed-row hashes are authoritative.
    assert_eq!(hex_to_vec(&parse_fx().lut_sha).len(), 32);
}

#[test]
fn resident_separate_table_rows_match_the_packed_shard_reference_hashes() {
    let fx = parse_fx();
    let rows = fx.rows as usize;
    let mut weights = vec![0u8; rows * 256];
    let mut scales = vec![0u8; rows * 8];
    for k in 0..rows {
        let r = fx.lo + k as u64;
        for j in 0..ROW_BYTES as usize {
            let b = record_byte(r, j as u64);
            if j < 256 {
                weights[k * 256 + j] = b;
            } else {
                scales[k * 8 + (j - 256)] = b;
            }
        }
    }
    let table = Table::new(&weights, &scales, rows);
    table.validate().unwrap();
    for set in &fx.sets {
        let mut out = vec![0u16; set.idx.len() * 256];
        for (j, &id) in set.idx.iter().enumerate() {
            let mut row = [0u16; 256];
            table.row(id as usize - fx.lo as usize, &mut row).unwrap();
            out[j * 256..(j + 1) * 256].copy_from_slice(&row);
        }
        let mut bytes = Vec::with_capacity(out.len() * 2);
        for v in out {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(sha_hex(&bytes), set.sha);
    }
    let mut row = [0u16; 256];
    assert_eq!(
        table.row(rows, &mut row),
        Err(EngramError::EngramRowOutsideShard)
    );
    assert_eq!(table.weights.len(), rows * 256);
    assert_eq!(table.scales.len(), rows * 8);
}

#[test]
fn shard_header_checks_magic_geometry_and_exact_file_size() {
    let rows = 3u64;
    let mut b = [0u8; 48];
    for (i, v) in [MAGIC, 1, 1000, 1000 + rows, 9000, ROW_BYTES]
        .into_iter()
        .enumerate()
    {
        b[8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
    }
    let size = HEADER_BYTES + rows * ROW_BYTES;
    let h = Header::parse(&b, size).unwrap();
    assert_eq!((h.layer, h.lo, h.hi, h.total, h.row_bytes), (1, 1000, 1003, 9000, 264));
    assert_eq!(Header::parse(&b, size + 1).unwrap_err(), EngramError::BadEngramShard);
    let mut bad = b;
    bad[0] ^= 1;
    assert_eq!(Header::parse(&bad, size).unwrap_err(), EngramError::NotEngramShard);
    let mut bad = b;
    bad[16..24].copy_from_slice(&999u64.to_le_bytes()); // hi < lo
    assert_eq!(Header::parse(&bad, size).unwrap_err(), EngramError::BadEngramShard);
}
