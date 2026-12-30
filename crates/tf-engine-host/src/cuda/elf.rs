//! The function symbols of a cubin (ELF64), so a kernel is found by its template arguments: the served build's names
//! carry a hash of the anonymous namespace that changes with every build.
//! Mirrors `elf.zig`.

/// An iterator over the first `SHT_SYMTAB` section's `STT_FUNC` symbols, named through its linked string table.
pub struct Symbols<'a> {
    bytes: &'a [u8],
    sym: usize,
    end: usize,
    entsize: usize,
    strtab: usize,
}

impl<'a> Symbols<'a> {
    /// The first SYMTAB section's function symbols; null when `bytes` is not a 64-bit little-endian ELF.
    pub fn init(bytes: &'a [u8]) -> Option<Symbols<'a>> {
        if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 || bytes[5] != 1 {
            return None;
        }
        let shoff = u64::from_le_bytes(bytes[0x28..0x30].try_into().ok()?) as usize;
        let shentsize = u16::from_le_bytes([bytes[0x3a], bytes[0x3b]]) as usize;
        let shnum = u16::from_le_bytes([bytes[0x3c], bytes[0x3d]]) as usize;
        for i in 0..shnum {
            let h = shoff.checked_add(i.checked_mul(shentsize)?)?;
            if h.checked_add(64).is_none_or(|end| end > bytes.len()) {
                return None;
            }
            let typ = u32::from_le_bytes(bytes[h + 4..h + 8].try_into().ok()?);
            if typ != 2 {
                continue; // SHT_SYMTAB
            }
            let off = u64::from_le_bytes(bytes[h + 24..h + 32].try_into().ok()?) as usize;
            let size = u64::from_le_bytes(bytes[h + 32..h + 40].try_into().ok()?) as usize;
            let link = u32::from_le_bytes(bytes[h + 40..h + 44].try_into().ok()?) as usize;
            let ent = u64::from_le_bytes(bytes[h + 56..h + 64].try_into().ok()?);
            let sh = shoff.checked_add(link.checked_mul(shentsize)?)?;
            if sh.checked_add(64).is_none_or(|end| end > bytes.len()) || ent == 0 {
                return None;
            }
            let strtab = u64::from_le_bytes(bytes[sh + 24..sh + 32].try_into().ok()?) as usize;
            return Some(Symbols {
                bytes,
                sym: off,
                end: off.checked_add(size)?,
                entsize: ent as usize,
                strtab,
            });
        }
        None
    }

    /// The next function symbol's name.
    pub fn next(&mut self) -> Option<&'a [u8]> {
        let bytes = self.bytes;
        while self.sym.checked_add(self.entsize).is_some_and(|next| next <= self.end)
            && self.sym.checked_add(24).is_some_and(|end| end <= bytes.len())
        {
            let e = &bytes[self.sym..];
            self.sym += self.entsize;
            if e[4] & 0xf != 2 {
                continue; // STT_FUNC
            }
            let at = self
                .strtab
                .checked_add(u32::from_le_bytes(e[0..4].try_into().ok()?) as usize)?;
            if at >= bytes.len() {
                return None;
            }
            let z = at + bytes[at..].iter().position(|&c| c == 0)?;
            return Some(&bytes[at..z]);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::Symbols;

    fn put_u16(b: &mut [u8], at: usize, v: u16) {
        b[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn put_u32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put_u64(b: &mut [u8], at: usize, v: u64) {
        b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn a_tiny_elf_s_function_symbols() {
        // ELF header, a string table and a symbol table: names "", "kern_a", "data_b"; kern_a is a FUNC
        let mut b = [0u8; 512];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 1;
        let strtab = 256;
        let names = b"\x00kern_a\x00data_b\x00";
        b[strtab..strtab + names.len()].copy_from_slice(names);
        let symtab = 300;
        put_u32(&mut b, symtab + 24, 1);
        b[symtab + 24 + 4] = 0x12; // global FUNC
        put_u32(&mut b, symtab + 48, 8);
        b[symtab + 48 + 4] = 0x11; // global OBJECT
        let shoff: usize = 64;
        put_u64(&mut b, 0x28, shoff as u64);
        put_u16(&mut b, 0x3a, 64);
        put_u16(&mut b, 0x3c, 3);
        // section 1: STRTAB, section 2: SYMTAB linked to 1
        put_u32(&mut b, shoff + 64 + 4, 3);
        put_u64(&mut b, shoff + 64 + 24, strtab as u64);
        put_u32(&mut b, shoff + 128 + 4, 2);
        put_u64(&mut b, shoff + 128 + 24, symtab as u64);
        put_u64(&mut b, shoff + 128 + 32, 72);
        put_u32(&mut b, shoff + 128 + 40, 1);
        put_u64(&mut b, shoff + 128 + 56, 24);
        let mut s = Symbols::init(&b).unwrap();
        assert_eq!(s.next(), Some(&b"kern_a"[..]));
        assert_eq!(s.next(), None);
    }

    #[test]
    fn non_elf_bytes_have_no_symbols() {
        assert!(Symbols::init(&[]).is_none());
        assert!(Symbols::init(&[0u8; 64]).is_none());
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 2; // big-endian
        assert!(Symbols::init(&b).is_none());
    }
}
