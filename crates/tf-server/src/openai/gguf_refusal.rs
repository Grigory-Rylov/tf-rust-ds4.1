//! The host adapter does not admit a GGUF file into the checkpoint directory's serving path.
//! Mirrors `gguf_refusal.zig`.

pub const MESSAGE: &str = "GGUF serving is coming. Use a supported checkpoint directory for this build.";

/// The refusal for a `.gguf` path (ASCII case-insensitive), else None.
pub fn for_path(path: &[u8]) -> Option<&'static str> {
    if path.len() >= 5 && path[path.len() - 5..].eq_ignore_ascii_case(b".gguf") {
        Some(MESSAGE)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_paths_are_refused_case_insensitively() {
        assert_eq!(for_path(b"model.gguf"), Some(MESSAGE));
        assert_eq!(for_path(b"/a/b/MODEL.GGUF"), Some(MESSAGE));
        assert_eq!(for_path(b"model.gguf.bak"), None);
        assert_eq!(for_path(b".gguf"), Some(MESSAGE));
        assert_eq!(for_path(b"gguf"), None);
        assert_eq!(for_path(b""), None);
    }
}
