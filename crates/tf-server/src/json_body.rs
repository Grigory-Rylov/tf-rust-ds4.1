//! Request bodies as JSON (an empty body reads as `{}`): a framing refusal or the decoder's message.
//! Mirrors `http_body.zig` readJson/readJsonMax body-limit messages and parse-error kind.

use tf_json::Value;

use crate::errors::Cx;

pub const LIMIT: usize = 32 * 1024 * 1024;

pub fn too_big_message(max: usize) -> String {
    if max >= 1024 * 1024 {
        format!("request body exceeds the {} MiB limit", max / (1024 * 1024))
    } else {
        format!("request body exceeds the {} KiB limit", max / 1024)
    }
}

pub fn read_json_max(body: &[u8], max: usize) -> Result<Value, Cx> {
    if body.len() > max {
        return Err(Cx::refuse(too_big_message(max)));
    }
    let raw = if body.is_empty() { b"{}" } else { body };
    tf_json::parse(raw).map_err(Cx::other)
}

pub fn read_json(body: &[u8]) -> Result<Value, Cx> {
    read_json_max(body, LIMIT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::Kind;

    #[test]
    fn empty_and_valid_bodies_parse_as_json() {
        assert_eq!(read_json(b"").unwrap().as_object().unwrap().len(), 0);
        let value = read_json(br#"{"a": 1}"#).unwrap();
        assert_eq!(value.get(b"a").unwrap().as_str(), None);
        assert_eq!(
            read_json(b"not json").unwrap_err().kind,
            Kind::Other
        );
        assert!(!read_json(b"not json").unwrap_err().message.is_empty());
    }

    #[test]
    fn body_limits_use_mib_or_kib_wording_and_refuse_before_parsing() {
        assert_eq!(too_big_message(LIMIT), "request body exceeds the 32 MiB limit");
        assert_eq!(too_big_message(65536), "request body exceeds the 64 KiB limit");
        let too_big = read_json_max(b"{}", 1).unwrap_err();
        assert_eq!(too_big.kind, Kind::Request);
        assert_eq!(too_big.message, "request body exceeds the 0 KiB limit");
        assert_eq!(
            read_json_max(&vec![b' '; 1024 * 1024], 1024 * 1024 - 1)
                .unwrap_err()
                .message,
            "request body exceeds the 1023 KiB limit"
        );
        assert_eq!(
            read_json_max(&vec![b' '; 1024 * 1024 + 1], 1024 * 1024)
                .unwrap_err()
                .message,
            "request body exceeds the 1 MiB limit"
        );
    }
}
