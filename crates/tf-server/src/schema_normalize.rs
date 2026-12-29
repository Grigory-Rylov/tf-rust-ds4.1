//! JSON Schema normalization for xgrammar: unanchored pattern search and required-first property ordering.
//! Mirrors `schema_normalize.zig`.

use tf_json::{Object, Value};

/// Normalizes a JSON Schema for xgrammar: rewrites unanchored string `pattern` to search semantics
/// and places `required` object properties before optional ones (preserving relative order).
pub fn normalize_schema(value: &Value) -> Value {
    normalize_node(value, 0, false, false)
}

/// Like `normalize_schema`, but for XML-style tool parameters: top-level string properties are emitted
/// unquoted before `</...>`, so unanchored `pattern` search uses `[^<]*` instead of `.*`.
pub fn normalize_xml_tool_schema(value: &Value) -> Value {
    normalize_node(value, 0, true, false)
}

fn normalize_node(value: &Value, depth: usize, xml_root: bool, xml_str: bool) -> Value {
    if depth > 64 {
        return value.clone();
    }
    if let Value::Array(items) = value {
        return Value::Array(
            items
                .iter()
                .map(|item| normalize_node(item, depth + 1, false, false))
                .collect(),
        );
    }
    let Value::Object(obj) = value else {
        return value.clone();
    };
    let req = obj.get(b"required");
    let mut out = Object::new();
    for (k, v) in obj.iter() {
        let key = k;
        if key == b"properties" {
            if let Value::Object(props) = v {
                out.insert(
                    k.to_vec(),
                    Value::Object(normalize_properties(
                        props,
                        req,
                        depth + 1,
                        xml_root && depth == 0,
                    )),
                );
                continue;
            }
        }
        if key == b"pattern" {
            if let Value::String(s) = v {
                out.insert(k.to_vec(), Value::String(search_pattern_with(s, xml_str)));
                continue;
            }
        }
        if matches!(
            key,
            b"$defs" | b"definitions" | b"patternProperties" | b"dependentSchemas"
        ) {
            if let Value::Object(map) = v {
                let mut normalized = Object::new();
                for (dk, dv) in map.iter() {
                    normalized.insert(dk.to_vec(), normalize_node(dv, depth + 1, false, false));
                }
                out.insert(k.to_vec(), Value::Object(normalized));
                continue;
            }
        }
        if matches!(
            key,
            b"items"
                | b"additionalProperties"
                | b"additionalItems"
                | b"contains"
                | b"propertyNames"
                | b"not"
                | b"if"
                | b"then"
                | b"else"
                | b"prefixItems"
                | b"anyOf"
                | b"oneOf"
                | b"allOf"
        ) {
            out.insert(k.to_vec(), normalize_node(v, depth + 1, false, false));
            continue;
        }
        out.insert(k.to_vec(), v.clone());
    }
    Value::Object(out)
}

fn is_required(req: Option<&Value>, key: &[u8]) -> bool {
    let Some(Value::Array(items)) = req else {
        return false;
    };
    items
        .iter()
        .any(|item| matches!(item, Value::String(s) if s.as_slice() == key))
}

fn normalize_properties(
    props: &Object,
    req: Option<&Value>,
    depth: usize,
    xml_props: bool,
) -> Object {
    let mut out = Object::new();
    // Required properties first (preserving relative order), then optional properties (preserving relative order).
    for (k, v) in props.iter() {
        if is_required(req, k) {
            out.insert(
                k.to_vec(),
                normalize_node(v, depth, false, xml_props),
            );
        }
    }
    for (k, v) in props.iter() {
        if !is_required(req, k) {
            out.insert(
                k.to_vec(),
                normalize_node(v, depth, false, xml_props),
            );
        }
    }
    out
}

fn is_unescaped_end_anchor(b: &[u8]) -> bool {
    if b.is_empty() || b[b.len() - 1] != b'$' {
        return false;
    }
    let mut slashes = 0usize;
    let mut i = b.len() - 1;
    while i > 0 && b[i - 1] == b'\\' {
        slashes += 1;
        i -= 1;
    }
    slashes % 2 == 0
}

/// Converts a JSON Schema `pattern` (search semantics) into an xgrammar full-match regex.
pub fn search_pattern(pat: &[u8]) -> Vec<u8> {
    search_pattern_with(pat, false)
}

pub fn search_pattern_with(pat: &[u8], xml_str: bool) -> Vec<u8> {
    let wild: &[u8] = if xml_str { b"[^<]*" } else { b".*" };
    if pat.is_empty() {
        return if xml_str {
            b"^[^<]*$".to_vec()
        } else {
            b"^.*$".to_vec()
        };
    }
    let mut branches: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_class = false;
    let mut escaped = false;
    for (i, &ch) in pat.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == b'\\' {
            escaped = true;
            continue;
        }
        if in_class {
            if ch == b']' {
                in_class = false;
            }
            continue;
        }
        if ch == b'[' {
            in_class = true;
        } else if ch == b'(' {
            depth += 1;
        } else if ch == b')' {
            depth = depth.saturating_sub(1);
        } else if ch == b'|' && depth == 0 {
            branches.push(&pat[start..i]);
            start = i + 1;
        }
    }
    branches.push(&pat[start..]);
    if branches.len() == 1 && pat[0] == b'^' && is_unescaped_end_anchor(pat) {
        return pat.to_vec();
    }
    let mut buf: Vec<u8> = Vec::new();
    buf.push(b'^');
    if branches.len() > 1 {
        buf.extend_from_slice(b"(?:");
    }
    for (idx, raw) in branches.iter().enumerate() {
        if idx > 0 {
            buf.push(b'|');
        }
        let mut b = *raw;
        let anchored_start = b.first() == Some(&b'^');
        if anchored_start {
            b = &b[1..];
        }
        let anchored_end = is_unescaped_end_anchor(b);
        if anchored_end {
            b = &b[..b.len() - 1];
        }
        if b.is_empty() {
            if !anchored_start || !anchored_end {
                buf.extend_from_slice(wild);
            }
            continue;
        }
        if !anchored_start {
            buf.extend_from_slice(wild);
        }
        if !anchored_start || !anchored_end {
            buf.extend_from_slice(b"(?:");
            buf.extend_from_slice(b);
            buf.push(b')');
        } else {
            buf.extend_from_slice(b);
        }
        if !anchored_end {
            buf.extend_from_slice(wild);
        }
    }
    if branches.len() > 1 {
        buf.push(b')');
    }
    buf.push(b'$');
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &[u8]) -> Value {
        tf_json::parse(text).unwrap()
    }

    #[test]
    fn search_pattern_rewrites_unanchored_patterns_and_is_idempotent() {
        let cases: &[(&[u8], &[u8])] = &[
            (br"\S", br"^.*(?:\S).*$"),
            (b"^[a-z]+$", b"^[a-z]+$"),
            (b"^foo", b"^(?:foo).*$"),
            (b"bar$", b"^.*(?:bar)$"),
            (b"^a|b$", b"^(?:(?:a).*|.*(?:b))$"),
            (br"foo\$", br"^.*(?:foo\$).*$"),
            (br"foo\\$", br"^.*(?:foo\\)$"),
            (b"", b"^.*$"),
        ];
        for (input, want) in cases {
            let once = search_pattern(input);
            assert_eq!(once, want.to_vec());
            assert_eq!(search_pattern(&once), once);
        }
        assert_eq!(search_pattern_with(b"", true), b"^[^<]*$");
        assert_eq!(
            search_pattern_with(b"x", true),
            b"^[^<]*(?:x)[^<]*$".to_vec()
        );
        assert_eq!(
            search_pattern_with(b"^x$", true),
            b"^x$".to_vec()
        );
    }

    #[test]
    fn normalize_schema_puts_required_first_and_preserves_property_named_pattern() {
        let raw = json(
            br#"{"type":"object","properties":{"description":{"type":"string","pattern":"\\S"},"pattern":{"type":"string"},"id":{"type":"integer"}},"required":["id"]}"#,
        );
        let norm = normalize_schema(&raw);
        let props = norm.as_object().unwrap().get(b"properties").unwrap().as_object().unwrap();
        let keys: Vec<Vec<u8>> = props.iter().map(|(k, _)| k.to_vec()).collect();
        assert_eq!(
            keys,
            vec![b"id".to_vec(), b"description".to_vec(), b"pattern".to_vec()]
        );
        assert_eq!(
            props
                .get(b"description")
                .unwrap()
                .as_object()
                .unwrap()
                .get(b"pattern")
                .unwrap()
                .as_str()
                .unwrap(),
            br"^.*(?:\S).*$"
        );
        assert_eq!(
            props
                .get(b"pattern")
                .unwrap()
                .as_object()
                .unwrap()
                .get(b"type")
                .unwrap()
                .as_str()
                .unwrap(),
            b"string"
        );
    }

    #[test]
    fn xml_tool_schema_uses_xml_wildcards_only_at_top_level_properties() {
        let raw = json(
            br#"{"type":"object","properties":{"a":{"type":"string","pattern":"x"},"b":{"type":"object","properties":{"c":{"type":"string","pattern":"y"}}}}}"#,
        );
        let norm = normalize_xml_tool_schema(&raw);
        let props = norm.as_object().unwrap().get(b"properties").unwrap().as_object().unwrap();
        let a = props.get(b"a").unwrap().as_object().unwrap();
        assert_eq!(a.get(b"pattern").unwrap().as_str().unwrap(), b"^[^<]*(?:x)[^<]*$");
        let c = props
            .get(b"b")
            .unwrap()
            .as_object()
            .unwrap()
            .get(b"properties")
            .unwrap()
            .as_object()
            .unwrap()
            .get(b"c")
            .unwrap()
            .as_object()
            .unwrap();
        assert_eq!(c.get(b"pattern").unwrap().as_str().unwrap(), b"^.*(?:y).*$");
    }

    #[test]
    fn nested_containers_and_depth_limit_are_handled() {
        let raw = json(
            br#"{"$defs":{"x":{"type":"string","pattern":"z"}},"anyOf":[{"pattern":"q"},{"type":"number"}],"pattern":"top"}"#,
        );
        let norm = normalize_schema(&raw);
        let obj = norm.as_object().unwrap();
        let defs = obj.get(b"$defs").unwrap().as_object().unwrap();
        let x = defs.get(b"x").unwrap().as_object().unwrap();
        assert_eq!(x.get(b"pattern").unwrap().as_str().unwrap(), b"^.*(?:z).*$");
        assert_eq!(obj.get(b"pattern").unwrap().as_str().unwrap(), b"^.*(?:top).*$");
        let any = obj.get(b"anyOf").unwrap().as_array().unwrap();
        assert_eq!(
            any[0].as_object().unwrap().get(b"pattern").unwrap().as_str().unwrap(),
            b"^.*(?:q).*$"
        );
    }
}
