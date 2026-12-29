//! Prepared weight folders (TF_DSV41_PREPARED, _WRITE, _VERIFY): built layer images cached on disk for a fast boot.
//! Mirrors `prepared.zig`.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use std::time::Instant;

use sha2::{Digest, Sha256};
use tf_config::{Config, Format};

use crate::checkpoint_drop;
use crate::environment::{self, EnvError};
use crate::mesh_shard::Error as ShardError;
use crate::named::{Builder, Kind, Named};
use crate::pack::Pack;
use crate::partition::{self, PartitionError};
use crate::release_shard::Cuts;

pub const MAGIC: &[u8; 8] = b"TFDSV41P";
/// the image layout; the pack identity's v3 framing moves every key's folder, so old folders are never read
pub const VERSION: u32 = 2;
pub const PAGE: u64 = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreparedError {
    Io(String),
    NotFound,
    Environment(EnvError),
    CheckpointChanged,
    BadEntry,
    BadMagic,
    BadVersion,
    Truncated,
    DigestMismatch,
    ShortRead,
    Partition(PartitionError),
    Shard(ShardError),
    PreparedEntryVerificationFailed,
}

impl From<io::Error> for PreparedError {
    fn from(e: io::Error) -> Self {
        if e.kind() == io::ErrorKind::NotFound {
            PreparedError::NotFound
        } else {
            PreparedError::Io(e.to_string())
        }
    }
}

impl From<EnvError> for PreparedError {
    fn from(e: EnvError) -> Self {
        PreparedError::Environment(e)
    }
}

impl From<PartitionError> for PreparedError {
    fn from(e: PartitionError) -> Self {
        PreparedError::Partition(e)
    }
}

impl From<ShardError> for PreparedError {
    fn from(e: ShardError) -> Self {
        PreparedError::Shard(e)
    }
}

/// What the images depend on besides the pack's bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Key {
    pub rank: u32,
    pub world: u32,
    pub o_groups: u32,
    pub blocks: Vec<u32>,
    pub dspark: bool,
    /// the checkpoint's weight format; EXL3 keys hash as before
    pub format: Format,
    /// the release's resolved cuts (release_shard over the mesh): a slice that moves at the same shape is a new key
    pub cuts: Option<Cuts>,
    /// every backbone layer also holds moe.bias_vl (one more tensor)
    pub image_bias: bool,
}

/// The key of rank `rank` of `world`: the checkpoint's format and, for the release, its cuts on the mesh.
pub fn key_for(
    c: &Config,
    rank: u32,
    world: u32,
    blocks: &[u32],
    dspark: bool,
    image_bias: bool,
) -> Result<Key, PreparedError> {
    let cuts = if c.format == Format::ReleaseFp8 {
        Some(Cuts::of(c, rank, world)?)
    } else {
        None
    };
    Ok(Key {
        rank,
        world,
        o_groups: c.o_groups,
        blocks: blocks.to_vec(),
        dspark,
        format: c.format,
        cuts,
        image_bias,
    })
}

/// The builders' source, so a change to how images are made never reads an old folder.
const SOURCES: [&[u8]; 16] = [
    include_bytes!("named.rs"),
    include_bytes!("plan.rs"),
    include_bytes!("partition.rs"),
    include_bytes!("stage.rs"),
    include_bytes!("pack.rs"),
    include_bytes!("pack_read.rs"),
    include_bytes!("projection.rs"),
    include_bytes!("names.rs"),
    include_bytes!("plan_release.rs"),
    include_bytes!("stage_release.rs"),
    include_bytes!("release_shard.rs"),
    include_bytes!("exl3_layout.rs"),
    include_bytes!("prepared.rs"),
    include_bytes!("prepared_only.rs"),
    include_bytes!("prepared_geometry.rs"),
    include_bytes!("prepared_json.rs"),
];

pub fn sources_digest() -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(MAGIC);
    h.update(VERSION.to_le_bytes());
    for s in SOURCES {
        h.update(s);
    }
    h.finalize().into()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub hits: u32,
    pub misses: u32,
    pub written: u32,
    pub read_bytes: u64,
    pub read_ns: u64,
    pub write_ns: u64,
}

#[derive(Clone, Debug)]
pub struct Cache {
    /// `<dir>/<key>/rank<r>`
    pub root: String,
    pub write: bool,
    pub verify: bool,
    pub only: bool,
    /// The pack's content identity the key holds for other owners
    pub pack_digest: [u8; 32],
    pub stats: Stats,
}

impl Default for Cache {
    fn default() -> Self {
        Self {
            root: String::new(),
            write: false,
            verify: false,
            only: false,
            pack_digest: [0u8; 32],
            stats: Stats::default(),
        }
    }
}

fn env_raw(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

impl Cache {
    /// The cache TF_DSV41_PREPARED names, or None when unset.
    pub fn from_env(pack: &Pack, key: &Key) -> Result<Option<Cache>, PreparedError> {
        let raw = env_raw("TF_DSV41_PREPARED");
        let Some(dir) = environment::path("TF_DSV41_PREPARED", raw.as_deref())? else {
            return Ok(None);
        };
        let digest = pack_digest(pack)?;
        let write_raw = env_raw("TF_DSV41_PREPARED_WRITE");
        let verify_raw = env_raw("TF_DSV41_PREPARED_VERIFY");
        let write = environment::value_bool("TF_DSV41_PREPARED_WRITE", write_raw.as_deref(), false)?;
        let verify =
            environment::value_bool("TF_DSV41_PREPARED_VERIFY", verify_raw.as_deref(), false)?;
        let c = Cache::open(&dir, digest, key, write, verify)?;
        if let Err(_e) = crate::prepared_only::write(&c, pack, key) {
            // checkpoint loading continues even when manifest publication fails
        }
        Ok(Some(c))
    }

    pub fn open(
        dir: &str,
        pack_digest: [u8; 32],
        key: &Key,
        write: bool,
        verify: bool,
    ) -> Result<Cache, PreparedError> {
        let mut h = Sha256::new();
        h.update(MAGIC);
        h.update(VERSION.to_le_bytes());
        h.update(sources_digest());
        h.update(pack_digest);
        // canon's split is outside the sources, so the key holds its result
        let own = partition::output_groups(key.o_groups, key.rank as usize, key.world as usize)?;
        for word in [
            key.rank,
            key.world,
            key.o_groups,
            u32::from(key.dspark),
            key.blocks.len() as u32,
            own.lo,
            own.len,
        ] {
            h.update(word.to_le_bytes());
        }
        for block in &key.blocks {
            h.update(block.to_le_bytes());
        }
        if key.format != Format::Exl3 {
            h.update(b"release_fp8");
        }
        // the mesh's split is outside the sources too, so a release key holds its resolved ranges
        if let Some(c) = key.cuts {
            for r in [c.groups, c.width, c.ids, c.vocab] {
                h.update(r.lo.to_le_bytes());
                h.update(r.len.to_le_bytes());
            }
        }
        // only when on, so the folders of text-only keys keep their names
        if key.image_bias {
            h.update(b"image_bias");
        }
        let digest: [u8; 32] = h.finalize().into();
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(hex, "{b:02x}");
        }
        let root = format!("{dir}/{hex}/rank{}", key.rank);
        if write {
            fs::create_dir_all(&root)?;
        }
        Ok(Cache {
            root,
            write,
            verify,
            only: false,
            pack_digest,
            stats: Stats::default(),
        })
    }

    fn path(&self, tag: &str, suffix: &str) -> String {
        format!("{}/{tag}.bin{suffix}", self.root)
    }

    /// Asks the kernel to read `<tag>.bin` ahead (POSIX_FADV_WILLNEED); a missing file is ignored, nothing waits.
    pub fn will_need(&self, tag: &str) {
        let path = self.path(tag, "");
        let Ok(file) = File::open(&path) else {
            return;
        };
        #[cfg(target_os = "linux")]
        unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                0,
                0,
                libc::POSIX_FADV_WILLNEED,
            );
        }
        #[cfg(not(target_os = "linux"))]
        let _ = file;
    }

    /// Fills `b` from `<tag>.bin`: true when read, false when there is no usable file (`b` is then untouched).
    pub fn get(
        &mut self,
        b: &mut Builder,
        tag: &str,
        expected: &[Named],
    ) -> Result<bool, PreparedError> {
        let path = self.path(tag, "");
        let t0 = Instant::now();
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(_) => {
                if self.only {
                    return Err(crate::prepared_only::entry_failure(tag));
                }
                self.stats.misses += 1;
                return Ok(false);
            }
        };
        let result = read_into(&file, b, self.verify || self.only, expected);
        checkpoint_drop::drop(&file);
        match result {
            Ok(got) => {
                self.stats.hits += 1;
                self.stats.read_bytes += got;
                self.stats.read_ns += t0.elapsed().as_nanos() as u64;
                Ok(true)
            }
            Err(_e) => {
                if self.only {
                    return Err(crate::prepared_only::entry_failure(tag));
                }
                self.stats.misses += 1;
                Ok(false)
            }
        }
    }

    /// Writes `<tag>.bin` from `b` when writing is on and the file is missing.
    pub fn put(&mut self, b: &Builder, tag: &str) -> Result<(), PreparedError> {
        if !self.write {
            return Ok(());
        }
        let final_path = self.path(tag, "");
        let tmp_path = self.path(tag, ".tmp");
        let t0 = Instant::now();
        {
            let file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp_path)?;
            write_out(&file, b)?;
        }
        fs::rename(&tmp_path, &final_path)?;
        self.stats.written += 1;
        self.stats.write_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }
}

/// Content identity: names, lengths, verified headers and tensor bytes.
pub fn pack_digest(p: &Pack) -> Result<[u8; 32], PreparedError> {
    let mut h = Sha256::new();
    h.update(b"TensorFold dsv41 pack v3");
    for (i, name) in p.files.iter().enumerate() {
        let path = Path::new(&p.dir).join(name);
        let file = if let Some(handle) = p.handle(i) {
            // read through the held handle without taking ownership
            let meta = handle.metadata()?;
            let sha = hash_file(handle, meta.len())?;
            let after = handle.metadata()?;
            if metadata_changed(&meta, &after) {
                return Err(PreparedError::CheckpointChanged);
            }
            (meta.len(), sha)
        } else {
            let file = File::open(&path)?;
            let meta = file.metadata()?;
            let sha = hash_file(&file, meta.len())?;
            let after = file.metadata()?;
            if metadata_changed(&meta, &after) {
                return Err(PreparedError::CheckpointChanged);
            }
            (meta.len(), sha)
        };
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update(file.0.to_le_bytes());
        h.update(file.1);
    }
    Ok(h.finalize().into())
}

fn metadata_changed(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    a.dev() != b.dev()
        || a.ino() != b.ino()
        || a.size() != b.size()
        || a.mtime() != b.mtime()
        || a.mtime_nsec() != b.mtime_nsec()
        || a.ctime() != b.ctime()
        || a.ctime_nsec() != b.ctime_nsec()
}

fn hash_file(file: &File, size: u64) -> Result<[u8; 32], PreparedError> {
    let mut h = Sha256::new();
    let mut chunk = [0u8; 65536];
    let mut off: u64 = 0;
    while off < size {
        let want = (size - off).min(chunk.len() as u64) as usize;
        let mut got = 0usize;
        while got < want {
            let n = file.read_at(&mut chunk[got..want], off + got as u64)?;
            if n == 0 {
                return Err(PreparedError::ShortRead);
            }
            got += n;
        }
        h.update(&chunk[..want]);
        off += want as u64;
    }
    Ok(h.finalize().into())
}

/// The pack's content digest: an open cache's, else reuse verified per-file digests here.
pub fn pack_identity(p: &Pack, cache: Option<&Cache>) -> Result<[u8; 32], PreparedError> {
    if let Some(c) = cache {
        return Ok(c.pack_digest);
    }
    pack_digest(p)
}

#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    kind: u8,
    rank: u8,
    name_len: u16,
    pad: u32,
    shape: [u64; 4],
    offset: u64,
    len: u64,
    sha256: [u8; 32],
}

const ENTRY_SIZE: usize = 88;

impl Entry {
    fn to_bytes(&self) -> [u8; ENTRY_SIZE] {
        let mut out = [0u8; ENTRY_SIZE];
        out[0] = self.kind;
        out[1] = self.rank;
        out[2..4].copy_from_slice(&self.name_len.to_le_bytes());
        out[4..8].copy_from_slice(&self.pad.to_le_bytes());
        for (i, d) in self.shape.iter().enumerate() {
            let at = 8 + i * 8;
            out[at..at + 8].copy_from_slice(&d.to_le_bytes());
        }
        out[40..48].copy_from_slice(&self.offset.to_le_bytes());
        out[48..56].copy_from_slice(&self.len.to_le_bytes());
        out[56..88].copy_from_slice(&self.sha256);
        out
    }

    fn from_bytes(b: &[u8]) -> Entry {
        let mut e = Entry::default();
        e.kind = b[0];
        e.rank = b[1];
        e.name_len = u16::from_le_bytes(b[2..4].try_into().unwrap());
        e.pad = u32::from_le_bytes(b[4..8].try_into().unwrap());
        for i in 0..4 {
            let at = 8 + i * 8;
            e.shape[i] = u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        }
        e.offset = u64::from_le_bytes(b[40..48].try_into().unwrap());
        e.len = u64::from_le_bytes(b[48..56].try_into().unwrap());
        e.sha256.copy_from_slice(&b[56..88]);
        e
    }
}

fn kind_to_u8(k: Kind) -> u8 {
    match k {
        Kind::F32 => 0,
        Kind::Bf16 => 1,
        Kind::F16 => 2,
        Kind::I16 => 3,
        Kind::U8 => 4,
    }
}

fn kind_from_u8(v: u8) -> Option<Kind> {
    Some(match v {
        0 => Kind::F32,
        1 => Kind::Bf16,
        2 => Kind::F16,
        3 => Kind::I16,
        4 => Kind::U8,
        _ => return None,
    })
}

fn aligned(n: u64) -> Result<u64, PreparedError> {
    Ok(n.checked_add(PAGE - 1)
        .ok_or(PreparedError::BadEntry)?
        & !(PAGE - 1))
}

fn write_out(file: &File, b: &Builder) -> Result<(), PreparedError> {
    let mut head: Vec<u8> = Vec::new();
    head.extend_from_slice(MAGIC);
    head.extend_from_slice(&VERSION.to_le_bytes());
    head.extend_from_slice(&(b.out.len() as u32).to_le_bytes());
    let mut size: u64 = 16;
    for n in &b.out {
        if n.name.len() > u16::MAX as usize {
            return Err(PreparedError::BadEntry);
        }
        size = size
            .checked_add(ENTRY_SIZE as u64)
            .and_then(|v| v.checked_add(n.name.len() as u64))
            .ok_or(PreparedError::BadEntry)?;
    }
    let mut at = aligned(size)?;
    for n in &b.out {
        let sha: [u8; 32] = Sha256::digest(&n.bytes).into();
        let e = Entry {
            kind: kind_to_u8(n.kind),
            rank: n.rank,
            name_len: n.name.len() as u16,
            pad: 0,
            shape: [
                n.shape[0] as u64,
                n.shape[1] as u64,
                n.shape[2] as u64,
                n.shape[3] as u64,
            ],
            offset: at,
            len: n.bytes.len() as u64,
            sha256: sha,
        };
        head.extend_from_slice(&e.to_bytes());
        head.extend_from_slice(n.name.as_bytes());
        at = aligned(at.checked_add(n.bytes.len() as u64).ok_or(PreparedError::BadEntry)?)?;
    }
    file.write_all_at(&head, 0)?;
    let mut cursor = aligned(size)?;
    for n in &b.out {
        file.write_all_at(&n.bytes, cursor)?;
        cursor = aligned(
            cursor
                .checked_add(n.bytes.len() as u64)
                .ok_or(PreparedError::BadEntry)?,
        )?;
    }
    file.set_len(cursor)?;
    Ok(())
}

/// Reads every tensor of a file into `b` (each into its own buffer); returns payload bytes. On error `b` gets nothing.
pub fn read_into(
    file: &File,
    b: &mut Builder,
    verify: bool,
    expected: &[Named],
) -> Result<u64, PreparedError> {
    let mut fixed = [0u8; 16];
    let n = file.read_at(&mut fixed, 0)?;
    if n != 16 {
        return Err(PreparedError::Truncated);
    }
    if &fixed[0..8] != MAGIC {
        return Err(PreparedError::BadMagic);
    }
    if u32::from_le_bytes(fixed[8..12].try_into().unwrap()) != VERSION {
        return Err(PreparedError::BadVersion);
    }
    let count = u32::from_le_bytes(fixed[12..16].try_into().unwrap());
    let total = file.metadata()?.len();
    if count != expected.len() as u32
        || count > 1_000_000
        || total < 16
        || count as u64 > (total - 16) / (ENTRY_SIZE as u64 + 1)
    {
        return Err(PreparedError::BadEntry);
    }
    let mut got: Vec<Named> = Vec::with_capacity(count as usize);
    let mut off: u64 = 16;
    let mut first_payload: u64 = total;
    let mut payload_end: u64 = 0;
    let mut bytes: u64 = 0;
    for _ in 0..count {
        let mut ebuf = [0u8; ENTRY_SIZE];
        if read_exact_at(file, &mut ebuf, off)? != ENTRY_SIZE {
            return Err(PreparedError::Truncated);
        }
        let e = Entry::from_bytes(&ebuf);
        off = off
            .checked_add(ENTRY_SIZE as u64)
            .ok_or(PreparedError::BadEntry)?;
        let end = e.offset.checked_add(e.len).ok_or(PreparedError::BadEntry)?;
        let name_end = off
            .checked_add(e.name_len as u64)
            .ok_or(PreparedError::BadEntry)?;
        if e.offset < payload_end {
            return Err(PreparedError::BadEntry);
        }
        first_payload = first_payload.min(e.offset);
        payload_end = end;
        if name_end > first_payload {
            return Err(PreparedError::BadEntry);
        }
        if end > total
            || e.offset % PAGE != 0
            || name_end > e.offset
            || e.name_len == 0
            || e.rank == 0
            || e.rank > 4
            || e.pad != 0
            || e.kind > kind_to_u8(Kind::U8)
        {
            return Err(PreparedError::BadEntry);
        }
        let mut elements: u64 = 1;
        for d in &e.shape[..e.rank as usize] {
            if *d == 0 {
                return Err(PreparedError::BadEntry);
            }
            elements = elements.checked_mul(*d).ok_or(PreparedError::BadEntry)?;
        }
        for d in &e.shape[e.rank as usize..] {
            if *d != 1 {
                return Err(PreparedError::BadEntry);
            }
        }
        let kind = kind_from_u8(e.kind).ok_or(PreparedError::BadEntry)?;
        let item_size = kind.size() as u64;
        if elements
            .checked_mul(item_size)
            .ok_or(PreparedError::BadEntry)?
            != e.len
        {
            return Err(PreparedError::BadEntry);
        }
        let mut name = vec![0u8; e.name_len as usize];
        if read_exact_at(file, &mut name, off)? != name.len() {
            return Err(PreparedError::Truncated);
        }
        off = name_end;
        let want = &expected[got.len()];
        if name != want.name.as_bytes()
            || e.kind != kind_to_u8(want.kind)
            || e.rank != want.rank
        {
            return Err(PreparedError::BadEntry);
        }
        for i in 0..4 {
            if e.shape[i] != want.shape[i] as u64 {
                return Err(PreparedError::BadEntry);
            }
        }
        for prior in &got {
            if prior.name.as_bytes() == name.as_slice() {
                return Err(PreparedError::BadEntry);
            }
        }
        let len = usize::try_from(e.len).map_err(|_| PreparedError::BadEntry)?;
        let mut data = vec![0u8; len];
        if read_exact_at(file, &mut data, e.offset)? != len {
            return Err(PreparedError::Truncated);
        }
        if verify {
            let sha: [u8; 32] = Sha256::digest(&data).into();
            if sha != e.sha256 {
                return Err(PreparedError::DigestMismatch);
            }
        }
        let mut shape = [1usize; 4];
        for i in 0..4 {
            shape[i] = usize::try_from(e.shape[i]).map_err(|_| PreparedError::BadEntry)?;
        }
        let name = String::from_utf8(name).map_err(|_| PreparedError::BadEntry)?;
        bytes = bytes.checked_add(e.len).ok_or(PreparedError::BadEntry)?;
        got.push(Named {
            name,
            kind,
            shape,
            rank: e.rank,
            bytes: data,
        });
    }
    b.out.extend(got);
    Ok(bytes)
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> Result<usize, PreparedError> {
    let mut got = 0usize;
    while got < buf.len() {
        let n = file.read_at(&mut buf[got..], offset + got as u64)?;
        if n == 0 {
            break;
        }
        got += n;
    }
    Ok(got)
}
