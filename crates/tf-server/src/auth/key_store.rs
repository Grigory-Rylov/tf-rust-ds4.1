//! API keys held as SHA-256 digests with labels; a restricted key file reread on change or SIGHUP.
//! Mirrors `auth.zig` Store/init/readFile/refresh/matchIdentity/byDigest.

use std::collections::HashMap;
use std::fs::{self, Metadata, OpenOptions};
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use sha2::{Digest, Sha256};

use crate::auth::{self, ScopeParseError, Scopes};

const KEY_FILE_LIMIT: usize = 1 << 20;
const LATIN1_SPACE: &[u8] = b" \t\r\n\x0b\x0c\x1c\x1d\x1e\x1f\x85\xa0";
const LINE_TRIM: &[char] = &[' ', '\t', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\x1f'];

/// Module-global SIGHUP flag: every Store observes a forced reload, as Zig `auth.reload_requested`.
static RELOAD_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_hangup(_: libc::c_int) {
    RELOAD_REQUESTED.store(true, Ordering::Release);
}

/// Hears SIGHUP as "reread the key file".
pub fn install_hangup() {
    unsafe {
        libc::signal(libc::SIGHUP, on_hangup as *const () as libc::sighandler_t);
    }
}

/// Asks every Store to reread its key file on the next request.
pub fn request_reload() {
    RELOAD_REQUESTED.store(true, Ordering::Release);
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Key {
    pub digest: [u8; 32],
    pub label: String,
    pub scopes: Scopes,
}

/// A verified key: the request's own copy of its label, its digest (admission's principal) and its scopes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matched {
    pub label: String,
    pub digest: [u8; 32],
    pub scopes: Scopes,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyStoreError {
    #[error("KeyFile")]
    KeyFile,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStamp {
    dev: i128,
    ino: i128,
    mtime_ns: i128,
    size: i128,
    mode: i128,
}

impl FileStamp {
    fn from_metadata(meta: &Metadata) -> Self {
        Self {
            dev: meta.dev() as i128,
            ino: meta.ino() as i128,
            mtime_ns: meta.mtime() as i128 * 1_000_000_000 + meta.mtime_nsec() as i128,
            size: meta.size() as i128,
            mode: meta.mode() as i128,
        }
    }
}

enum ReadFileError {
    Unsafe,
    Invalid,
}

#[derive(Debug)]
struct Inner {
    static_keys: Vec<Key>,
    path: Option<PathBuf>,
    file: Vec<Key>,
    valid: bool,
    stamp: Option<FileStamp>,
    checked_ns: Option<u128>,
}

fn now_ns() -> u128 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    if rc != 0 {
        return 0;
    }
    ts.tv_sec as u128 * 1_000_000_000 + ts.tv_nsec as u128
}

fn empty_digest() -> [u8; 32] {
    let digest = Sha256::digest(b"");
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn ct_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn header_digest(value: &[u8]) -> [u8; 32] {
    let text = tf_engine_host::http_conn::latin1_string(value);
    auth::digest_key(text.as_bytes()).unwrap_or_else(empty_digest)
}

fn trim_latin1_space(mut value: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = value.split_first() {
        if LATIN1_SPACE.contains(&first) {
            value = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = value.split_last() {
        if LATIN1_SPACE.contains(&last) {
            value = rest;
        } else {
            break;
        }
    }
    value
}

fn read_file(inner: &mut Inner, problem: &mut String) -> Result<(), ReadFileError> {
    let path = inner.path.as_ref().ok_or(ReadFileError::Unsafe)?;
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|_| ReadFileError::Unsafe)?;
    let meta = file.metadata().map_err(|_| ReadFileError::Unsafe)?;
    if !meta.file_type().is_file() || meta.mode() & 0o066 != 0 {
        if inner.valid {
            let reason = if !meta.file_type().is_file() {
                "not a regular file"
            } else {
                "readable or writable by other users"
            };
            eprintln!(
                "[tensorfold] API key file {}: mode 0{:o}, {reason}",
                path.display(),
                meta.mode() & 0o7777
            );
        }
        *problem = "API key file must be a regular file unreadable and unwritable by other users; use chmod 600".to_string();
        return Err(ReadFileError::Invalid);
    }
    if meta.size() > KEY_FILE_LIMIT as u64 {
        *problem = "API key file exceeds 1 MiB".to_string();
        return Err(ReadFileError::Invalid);
    }
    let mut text = Vec::with_capacity(KEY_FILE_LIMIT + 1);
    (&mut file)
        .take(KEY_FILE_LIMIT as u64 + 1)
        .read_to_end(&mut text)
        .map_err(|_| ReadFileError::Unsafe)?;
    if text.len() > KEY_FILE_LIMIT {
        *problem = "API key file exceeds 1 MiB".to_string();
        return Err(ReadFileError::Invalid);
    }
    let text = std::str::from_utf8(&text).map_err(|_| ReadFileError::Unsafe)?;
    let mut keys: Vec<Key> = Vec::new();
    let mut assigned: HashMap<[u8; 32], Scopes> = HashMap::new();
    for old in &inner.static_keys {
        assigned.insert(old.digest, old.scopes);
    }
    for raw in text.split(|ch| ch == '\n' || ch == '\r') {
        let line = raw.trim_matches(LINE_TRIM);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (label, scopes, key) = match line.find(':') {
            Some(colon) => {
                let label_text = line[..colon].trim_matches(|ch| ch == ' ' || ch == '\t');
                let parsed = auth::parse_label(label_text).map_err(|err| {
                    *problem = match err {
                        ScopeParseError::InvalidLabel => {
                            "API key labels need 1-64 letters, digits, dots, underscores or hyphens".to_string()
                        }
                        ScopeParseError::InvalidScopes => {
                            "API key scopes are [inference], [read], [inference,read], [switch], [inference,switch], [read,switch] or [admin]".to_string()
                        }
                    };
                    ReadFileError::Invalid
                })?;
                let key = line[colon + 1..].trim_matches(|ch| ch == ' ' || ch == '\t');
                (parsed.name, parsed.scopes, key)
            }
            None => (format!("file-{}", keys.len() + 1), auth::FULL, line),
        };
        let digest = auth::digest_key(key.as_bytes()).ok_or_else(|| {
            *problem = "API keys must be nonempty text without whitespace".to_string();
            ReadFileError::Invalid
        })?;
        if let Some(existing) = assigned.get(&digest) {
            if *existing != scopes {
                *problem = "the same API key cannot have different scopes".to_string();
                return Err(ReadFileError::Invalid);
            }
        }
        assigned.insert(digest, scopes);
        keys.push(Key {
            digest,
            label,
            scopes,
        });
    }
    if keys.is_empty() {
        *problem = "API key file contains no keys".to_string();
        return Err(ReadFileError::Invalid);
    }
    inner.file = keys;
    inner.stamp = Some(FileStamp::from_metadata(&meta));
    Ok(())
}

fn stat_stamp(path: &Path) -> Option<FileStamp> {
    fs::metadata(path).ok().map(|meta| FileStamp::from_metadata(&meta))
}

impl Inner {
    fn refresh(&mut self, forced: bool, now_ns: u128) {
        if self.path.is_none() {
            return;
        }
        if !forced {
            if let Some(last) = self.checked_ns {
                if now_ns.saturating_sub(last) < 1_000_000_000 {
                    return;
                }
            }
        }
        self.checked_ns = Some(now_ns);
        let stamp = self.path.as_ref().and_then(|path| stat_stamp(path));
        let changed = stamp.is_none() || forced || !self.valid || stamp != self.stamp;
        if !changed {
            return;
        }
        let mut problem = String::new();
        let ok = stamp.is_some() && read_file(self, &mut problem).is_ok();
        if ok {
            self.valid = true;
        } else {
            if self.valid {
                eprintln!(
                    "[tensorfold] API key file reload refused; authenticated routes remain closed"
                );
            }
            self.file.clear();
            self.valid = false;
        }
    }

    fn find_key(&self, candidates: &[[u8; 32]; 2]) -> Option<&Key> {
        for keys in [&self.static_keys, &self.file] {
            for key in keys {
                let mut matched = false;
                for candidate in candidates {
                    matched = ct_eq(&key.digest, candidate) || matched;
                }
                if matched {
                    return Some(key);
                }
            }
        }
        None
    }

    fn find_digest(&self, digest: &[u8; 32]) -> Option<&Key> {
        for keys in [&self.static_keys, &self.file] {
            for key in keys {
                if ct_eq(&key.digest, digest) {
                    return Some(key);
                }
            }
        }
        None
    }
}

/// API key store: static CLI/environment keys plus an optional restricted key file.
#[derive(Debug)]
pub struct Store {
    inner: Mutex<Inner>,
    metrics_open: bool,
}

impl Store {
    /// `keys` from --api-key, `environment` from TENSORFOLD_API_KEY; errors carry Python's message.
    pub fn init(
        keys: &[String],
        environment: &str,
        path: Option<&str>,
        metrics_open: bool,
        problem: &mut String,
    ) -> Result<Store, KeyStoreError> {
        let mut static_keys = Vec::with_capacity(keys.len());
        for (i, key) in keys.iter().enumerate() {
            let digest = auth::digest_key(key.as_bytes()).ok_or_else(|| {
                *problem = "API keys must be nonempty text without whitespace".to_string();
                KeyStoreError::KeyFile
            })?;
            static_keys.push(Key {
                digest,
                label: format!("cli-{}", i + 1),
                scopes: auth::FULL,
            });
        }
        for (i, raw) in environment.split(',').enumerate() {
            let key = raw.trim_matches(|ch| matches!(ch, ' ' | '\t' | '\r' | '\n' | '\x0b' | '\x0c'));
            if key.is_empty() {
                continue;
            }
            let digest = auth::digest_key(key.as_bytes()).ok_or_else(|| {
                *problem = "API keys must be nonempty text without whitespace".to_string();
                KeyStoreError::KeyFile
            })?;
            static_keys.push(Key {
                digest,
                label: format!("env-{}", i + 1),
                scopes: auth::FULL,
            });
        }
        let mut inner = Inner {
            static_keys,
            path: path.map(PathBuf::from),
            file: Vec::new(),
            valid: true,
            stamp: None,
            checked_ns: None,
        };
        if inner.path.is_some() {
            match read_file(&mut inner, problem) {
                Ok(()) => {}
                Err(ReadFileError::Unsafe) => {
                    if problem.is_empty() {
                        *problem = "API key file cannot be opened safely".to_string();
                    }
                    return Err(KeyStoreError::KeyFile);
                }
                Err(ReadFileError::Invalid) => return Err(KeyStoreError::KeyFile),
            }
        }
        Ok(Store {
            inner: Mutex::new(inner),
            metrics_open,
        })
    }

    pub fn enabled(&self) -> bool {
        let inner = self.inner.lock().unwrap();
        !inner.static_keys.is_empty() || inner.path.is_some()
    }

    pub fn metrics_open(&self) -> bool {
        self.metrics_open
    }

    /// Asks every Store to reread its key file on the next request.
    pub fn request_reload(&self) {
        request_reload();
    }

    /// The label of the key a request carries (Authorization: Bearer, or x-api-key), or None.
    pub fn match_label(
        &self,
        authorization: Option<&[u8]>,
        x_api_key: Option<&[u8]>,
    ) -> Option<String> {
        self.match_identity_at(authorization, x_api_key, now_ns())
            .map(|matched| matched.label)
    }

    /// The key a request carries with its scopes; the first configured key wins when both headers hold one.
    pub fn match_identity(
        &self,
        authorization: Option<&[u8]>,
        x_api_key: Option<&[u8]>,
    ) -> Option<Matched> {
        self.match_identity_at(authorization, x_api_key, now_ns())
    }

    pub fn match_identity_at(
        &self,
        authorization: Option<&[u8]>,
        x_api_key: Option<&[u8]>,
        now_ns: u128,
    ) -> Option<Matched> {
        let forced = RELOAD_REQUESTED.swap(false, Ordering::AcqRel);
        let mut inner = self.inner.lock().unwrap();
        inner.refresh(forced, now_ns);
        let mut candidates = [empty_digest(), empty_digest()];
        if let Some(value) = authorization {
            if let Some(space) = value.iter().position(|&ch| ch == b' ') {
                if value[..space].eq_ignore_ascii_case(b"bearer") {
                    candidates[0] = header_digest(trim_latin1_space(&value[space + 1..]));
                }
            }
        }
        candidates[1] = x_api_key.map(header_digest).unwrap_or_else(empty_digest);
        if !inner.valid {
            return None;
        }
        let key = inner.find_key(&candidates)?;
        Some(Matched {
            label: key.label.clone(),
            digest: key.digest,
            scopes: key.scopes,
        })
    }

    /// The key with this digest in the current store, after its refresh; None once gone or the file is refused.
    pub fn by_digest_at(&self, digest: [u8; 32], now_ns: u128) -> Option<Matched> {
        let forced = RELOAD_REQUESTED.swap(false, Ordering::AcqRel);
        let mut inner = self.inner.lock().unwrap();
        inner.refresh(forced, now_ns);
        if !inner.valid {
            return None;
        }
        let key = inner.find_digest(&digest)?;
        Some(Matched {
            label: key.label.clone(),
            digest,
            scopes: key.scopes,
        })
    }

    pub fn by_digest(&self, digest: [u8; 32]) -> Option<Matched> {
        self.by_digest_at(digest, now_ns())
    }

    #[cfg(test)]
    fn static_len(&self) -> usize {
        self.inner.lock().unwrap().static_keys.len()
    }

    #[cfg(test)]
    fn file_len(&self) -> usize {
        self.inner.lock().unwrap().file.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tf-key-store-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_key_file(path: &Path, contents: &str, mode: u32) {
        fs::write(path, contents).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    #[test]
    fn static_env_and_file_keys_match_headers_and_scopes() {
        let dir = temp_dir("match");
        let path = dir.join("keys");
        write_key_file(&path, "ops: sk-file\nsk-unlabelled\n", 0o600);
        let path_text = path.to_str().unwrap();
        let mut problem = String::new();
        let store = Store::init(
            &[
                "sk-one".to_string(),
                "sk-two".to_string(),
                "sk-three".to_string(),
                "sk-four".to_string(),
            ],
            " sk-env , ,sk-env2 ",
            Some(path_text),
            false,
            &mut problem,
        )
        .unwrap();
        assert_eq!(store.static_len(), 6);
        assert_eq!(store.file_len(), 2);
        assert!(store.enabled());
        assert_eq!(
            store.match_label(Some(b"Bearer sk-one"), None).as_deref(),
            Some("cli-1")
        );
        assert_eq!(
            store.match_label(None, Some(b"sk-env")).as_deref(),
            Some("env-1")
        );
        // empty segment still advances the env counter
        assert_eq!(
            store.match_label(None, Some(b"sk-env2")).as_deref(),
            Some("env-3")
        );
        let ops = store.match_identity(Some(b"Bearer sk-file"), None).unwrap();
        assert_eq!(ops.label, "ops");
        assert_eq!(ops.scopes, auth::FULL);
        assert_eq!(
            store.match_label(None, Some(b"sk-unlabelled")).as_deref(),
            Some("file-2")
        );
        assert_eq!(
            store
                .match_label(Some(b"Bearer sk-file"), Some(b"sk-one"))
                .unwrap(),
            "cli-1"
        );
        assert!(store.match_label(Some(b"Basic sk-one"), None).is_none());
        assert!(store.match_label(Some(b"Bearer  sk-file  "), None).is_some());
        let digest = auth::digest_key(b"sk-file").unwrap();
        assert_eq!(store.by_digest(digest).unwrap().label, "ops");

        // Reload after edit.
        write_key_file(&path, "ops: sk-file\nci: sk-other\n", 0o600);
        let base = now_ns();
        let later = base + 2_000_000_000u128;
        assert_eq!(
            store
                .match_identity_at(None, Some(b"sk-other"), later)
                .unwrap()
                .label,
            "ci"
        );
        // Refused mode clears the file keys and closes authenticated routes.
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(store
            .match_identity_at(Some(b"Bearer sk-file"), None, base + 4_000_000_000)
            .is_none());
        assert!(store
            .match_identity_at(Some(b"Bearer sk-one"), None, base + 4_000_000_000)
            .is_none());
        // Recovered 0600 file reloads again.
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            store
                .match_identity_at(Some(b"Bearer sk-file"), None, base + 6_000_000_000)
                .unwrap()
                .label,
            "ops"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn restricted_scopes_and_duplicate_conflicts_are_enforced() {
        let dir = temp_dir("scopes");
        let path = dir.join("keys");
        write_key_file(&path, "ro[read]: sk-r\nops[inference,read]: sk-rw\n", 0o600);
        let mut problem = String::new();
        let store = Store::init(
            &[],
            "",
            Some(path.to_str().unwrap()),
            false,
            &mut problem,
        )
        .unwrap();
        assert_eq!(
            store.match_identity(None, Some(b"sk-r")).unwrap().scopes,
            Scopes {
                read: true,
                listed: true,
                ..Scopes::default()
            }
        );
        assert!(store.match_identity(None, Some(b"sk-rw")).unwrap().scopes.inference);

        let conflict = dir.join("conflict");
        write_key_file(&conflict, "a[read]: sk-same\nb[inference]: sk-same\n", 0o600);
        let mut problem = String::new();
        assert_eq!(
            Store::init(&[], "", Some(conflict.to_str().unwrap()), false, &mut problem).unwrap_err(),
            KeyStoreError::KeyFile
        );
        assert_eq!(problem, "the same API key cannot have different scopes");

        let static_conflict = dir.join("static-conflict");
        write_key_file(&static_conflict, "a[read]: sk-one\n", 0o600);
        let mut problem = String::new();
        assert_eq!(
            Store::init(
                &["sk-one".to_string()],
                "",
                Some(static_conflict.to_str().unwrap()),
                false,
                &mut problem
            )
            .unwrap_err(),
            KeyStoreError::KeyFile
        );
        assert_eq!(problem, "the same API key cannot have different scopes");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unsafe_or_invalid_key_files_are_refused_with_problems() {
        let dir = temp_dir("refuse");
        let path = dir.join("keys");
        write_key_file(&path, "ops: sk-one\n", 0o644);
        let mut problem = String::new();
        assert_eq!(
            Store::init(&[], "", Some(path.to_str().unwrap()), false, &mut problem).unwrap_err(),
            KeyStoreError::KeyFile
        );
        assert!(problem.contains("chmod 600"));
        for mode in [0o620, 0o602, 0o622] {
            fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
            let mut problem = String::new();
            assert_eq!(
                Store::init(&[], "", Some(path.to_str().unwrap()), false, &mut problem).unwrap_err(),
                KeyStoreError::KeyFile
            );
            assert!(problem.contains("chmod 600"));
        }

        let empty = dir.join("empty");
        write_key_file(&empty, "# only comment\n\n", 0o600);
        let mut problem = String::new();
        assert_eq!(
            Store::init(&[], "", Some(empty.to_str().unwrap()), false, &mut problem).unwrap_err(),
            KeyStoreError::KeyFile
        );
        assert_eq!(problem, "API key file contains no keys");

        let bad_label = dir.join("bad-label");
        write_key_file(&bad_label, "bad label!: sk\n", 0o600);
        let mut problem = String::new();
        assert_eq!(
            Store::init(&[], "", Some(bad_label.to_str().unwrap()), false, &mut problem).unwrap_err(),
            KeyStoreError::KeyFile
        );
        assert!(problem.contains("API key labels need"));

        let bad_scope = dir.join("bad-scope");
        write_key_file(&bad_scope, "a[admin,inference]: sk\n", 0o600);
        let mut problem = String::new();
        assert_eq!(
            Store::init(&[], "", Some(bad_scope.to_str().unwrap()), false, &mut problem).unwrap_err(),
            KeyStoreError::KeyFile
        );
        assert!(problem.contains("API key scopes are"));

        let bad_key = dir.join("bad-key");
        write_key_file(&bad_key, "ops: has space\n", 0o600);
        let mut problem = String::new();
        assert_eq!(
            Store::init(&[], "", Some(bad_key.to_str().unwrap()), false, &mut problem).unwrap_err(),
            KeyStoreError::KeyFile
        );
        assert_eq!(problem, "API keys must be nonempty text without whitespace");

        let missing = dir.join("missing");
        let mut problem = String::new();
        assert_eq!(
            Store::init(&[], "", Some(missing.to_str().unwrap()), false, &mut problem).unwrap_err(),
            KeyStoreError::KeyFile
        );
        assert_eq!(problem, "API key file cannot be opened safely");

        let mut problem = String::new();
        assert_eq!(
            Store::init(&["has space".to_string()], "", None, false, &mut problem).unwrap_err(),
            KeyStoreError::KeyFile
        );
        assert_eq!(problem, "API keys must be nonempty text without whitespace");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reload_request_and_by_digest_follow_the_current_store() {
        let dir = temp_dir("reload");
        let path = dir.join("keys");
        write_key_file(&path, "ops: sk-one\n", 0o600);
        let mut problem = String::new();
        let store = Store::init(
            &["sk-cli".to_string()],
            "",
            Some(path.to_str().unwrap()),
            true,
            &mut problem,
        )
        .unwrap();
        assert!(store.metrics_open());
        let digest = auth::digest_key(b"sk-one").unwrap();
        let base = now_ns();
        assert_eq!(store.by_digest_at(digest, base).unwrap().label, "ops");
        write_key_file(&path, "ops: sk-one\nci: sk-two\n", 0o600);
        store.request_reload();
        let digest_two = auth::digest_key(b"sk-two").unwrap();
        let later = base + 2_000_000_000u128;
        assert_eq!(store.by_digest_at(digest_two, later).unwrap().label, "ci");
        // Old request label survives while the file reloads.
        assert_eq!(store.by_digest_at(digest, later).unwrap().label, "ops");
        assert_eq!(
            store.match_label(Some(b"Bearer sk-cli"), None).as_deref(),
            Some("cli-1")
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
