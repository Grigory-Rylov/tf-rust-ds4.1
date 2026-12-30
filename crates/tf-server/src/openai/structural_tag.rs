//! response_format structural_tag: free text; each structure's begin opens a region its schema holds to its end.
//! Mirrors the pure build/validation in `structural_tag.zig`.

use tf_json::{Object, Options, Value};

use crate::errors::{Cx, Kind};
use crate::grammar_pure;
use crate::schema_normalize::normalize_schema;

/// The most structures one request may list, and the most triggers.
pub const MOST: usize = 64;
/// The longest begin, end or trigger, in bytes.
pub const LONGEST: usize = 256;
/// The most blanks a region's JSON takes between two tokens.
const BLANKS: i64 = 32;

const FIELD: &str = "response_format structural_tag";
const NO_STRUCTURES: &str = "response_format structural_tag needs structures: a non-empty list of {\"begin\", \"schema\", \"end\"}";
const BAD_TRIGGERS: &str = "response_format structural_tag triggers must be a non-empty list of non-empty strings";

fn field<'a>(v: &'a Value, key: &[u8]) -> Option<&'a Value> {
    match v.get(key) {
        Some(Value::Null) | None => None,
        Some(x) => Some(x),
    }
}

fn node(kind: &str, entries: Vec<(&str, Value)>) -> Value {
    let mut o = Object::new();
    o.insert(b"type".to_vec(), Value::String(kind.as_bytes().to_vec()));
    for (k, v) in entries {
        o.insert(k.as_bytes().to_vec(), v);
    }
    Value::Object(o)
}

fn text_value(bytes: &[u8]) -> Value {
    Value::String(bytes.to_vec())
}

fn bare_message(full: &str) -> &str {
    match full.rfind(": line ") {
        Some(at) => &full[..at],
        None => full,
    }
}

/// A schema field as its object: JSON text parsed, true as {}, anything else but an object refused.
pub fn schema_value(raw: &Value, where_: &str) -> Result<Value, Cx> {
    let mut value = raw.clone();
    if let Value::String(s) = raw {
        value = match tf_json::parse_text(s) {
            Ok(v) => v,
            Err(e) => {
                return Err(Cx::new(
                    Kind::Request,
                    format!("{where_} is not valid JSON: {}", bare_message(&e)),
                ));
            }
        };
    }
    if let Value::Bool(b) = value {
        value = if b {
            Value::Object(Object::new())
        } else {
            Value::Null
        };
    }
    if value.as_object().is_none() {
        return Err(Cx::new(
            Kind::Request,
            format!("{where_} must be a JSON schema object"),
        ));
    }
    Ok(normalize_schema(&value))
}

fn tag_text(v: Option<&Value>, i: usize, key: &str) -> Result<Vec<u8>, Cx> {
    let s = v.unwrap_or(&Value::Null);
    let Value::String(bytes) = s else {
        return Err(Cx::new(
            Kind::Request,
            format!("{FIELD} structures[{i}].{key} must be a non-empty string"),
        ));
    };
    if bytes.is_empty() {
        return Err(Cx::new(
            Kind::Request,
            format!("{FIELD} structures[{i}].{key} must be a non-empty string"),
        ));
    }
    if bytes.len() > LONGEST {
        return Err(Cx::new(
            Kind::Request,
            format!(
                "{FIELD} structures[{i}].{key} is {} bytes, past the {LONGEST}-byte limit",
                bytes.len()
            ),
        ));
    }
    Ok(bytes.clone())
}

/// Without triggers: each distinct begin no shorter begin starts, so every begin starts with exactly one trigger.
pub fn defaults(begins: &[Vec<u8>]) -> Value {
    let mut out: Vec<Value> = Vec::new();
    for (i, b) in begins.iter().enumerate() {
        let mut held = false;
        for (j, x) in begins.iter().enumerate() {
            if b.starts_with(x) && (x.len() < b.len() || j < i) {
                held = true;
                break;
            }
        }
        if !held {
            out.push(text_value(b));
        }
    }
    Value::Array(out)
}

/// Given triggers: distinct, each starting some begin, and every begin starting with exactly one.
pub fn triggers(v: &Value, begins: &[Vec<u8>]) -> Result<Value, Cx> {
    let Value::Array(items) = v else {
        return Err(Cx::new(Kind::Request, BAD_TRIGGERS));
    };
    if items.is_empty() {
        return Err(Cx::new(Kind::Request, BAD_TRIGGERS));
    }
    if items.len() > MOST {
        return Err(Cx::new(
            Kind::Request,
            format!("{FIELD} takes at most {MOST} triggers"),
        ));
    }
    for (k, t) in items.iter().enumerate() {
        let Value::String(bytes) = t else {
            return Err(Cx::new(Kind::Request, BAD_TRIGGERS));
        };
        if bytes.is_empty() {
            return Err(Cx::new(Kind::Request, BAD_TRIGGERS));
        }
        if bytes.len() > LONGEST {
            return Err(Cx::new(
                Kind::Request,
                format!(
                    "{FIELD} triggers[{k}] is {} bytes, past the {LONGEST}-byte limit",
                    bytes.len()
                ),
            ));
        }
        for x in &items[..k] {
            if let Value::String(xb) = x {
                if xb == bytes {
                    return Err(Cx::new(
                        Kind::Request,
                        format!(
                            "{FIELD} trigger {} is listed twice",
                            String::from_utf8_lossy(bytes)
                        ),
                    ));
                }
            }
        }
        let used = begins.iter().any(|b| b.starts_with(bytes));
        if !used {
            return Err(Cx::new(
                Kind::Request,
                format!(
                    "{FIELD} trigger {} starts no structure's begin",
                    String::from_utf8_lossy(bytes)
                ),
            ));
        }
    }
    for (i, b) in begins.iter().enumerate() {
        let mut first: Option<&[u8]> = None;
        for t in items {
            let Value::String(tb) = t else {
                continue;
            };
            if !b.starts_with(tb) {
                continue;
            }
            if let Some(f) = first {
                return Err(Cx::new(
                    Kind::Request,
                    format!(
                        "{FIELD} structures[{i}].begin {} starts with two triggers, {} and {}",
                        String::from_utf8_lossy(b),
                        String::from_utf8_lossy(f),
                        String::from_utf8_lossy(tb)
                    ),
                ));
            }
            first = Some(tb);
        }
        if first.is_none() {
            return Err(Cx::new(
                Kind::Request,
                format!(
                    "{FIELD} structures[{i}].begin {} starts with none of the triggers",
                    String::from_utf8_lossy(b)
                ),
            ));
        }
    }
    Ok(v.clone())
}

/// xgrammar's structural tag for `rf` (triggered_tags: text, and a tag wherever a trigger starts), or its refusal.
pub fn build(rf: &Value) -> Result<Vec<u8>, Cx> {
    let Some(list) = field(rf, b"structures") else {
        if field(rf, b"format").is_some() {
            return Err(Cx::new(
                Kind::Request,
                format!("{FIELD} takes structures and triggers, not xgrammar's format object"),
            ));
        }
        return Err(Cx::new(Kind::Request, NO_STRUCTURES));
    };
    let Value::Array(structures) = list else {
        return Err(Cx::new(Kind::Request, NO_STRUCTURES));
    };
    if structures.is_empty() {
        return Err(Cx::new(Kind::Request, NO_STRUCTURES));
    }
    if structures.len() > MOST {
        return Err(Cx::new(
            Kind::Request,
            format!("{FIELD} takes at most {MOST} structures"),
        ));
    }
    let mut tags: Vec<Value> = Vec::with_capacity(structures.len());
    let mut begins: Vec<Vec<u8>> = Vec::with_capacity(structures.len());
    for (i, s) in structures.iter().enumerate() {
        if s.as_object().is_none() {
            return Err(Cx::new(
                Kind::Request,
                format!(
                    "{FIELD} structures[{i}] must be an object with begin, schema and end"
                ),
            ));
        }
        let begin = tag_text(s.get(b"begin"), i, "begin")?;
        let end = tag_text(s.get(b"end"), i, "end")?;
        let Some(raw) = field(s, b"schema") else {
            return Err(Cx::new(
                Kind::Request,
                format!("{FIELD} structures[{i}] needs schema (a JSON schema object)"),
            ));
        };
        let where_ = format!("{FIELD} structures[{i}].schema");
        let schema = schema_value(raw, &where_)?;
        let content = node(
            "json_schema",
            vec![
                ("json_schema", schema),
                ("max_whitespace_cnt", Value::Int(BLANKS.to_string().into_bytes())),
            ],
        );
        tags.push(node(
            "tag",
            vec![
                ("begin", text_value(&begin)),
                ("content", content),
                ("end", text_value(&end)),
            ],
        ));
        begins.push(begin);
    }
    let trigger_value = match field(rf, b"triggers") {
        Some(t) => triggers(t, &begins)?,
        None => defaults(&begins),
    };
    let format = node(
        "triggered_tags",
        vec![
            ("triggers", trigger_value),
            ("tags", Value::Array(tags)),
            ("stop_after_first", Value::Bool(false)),
        ],
    );
    let text = tf_json::stringify(
        &node("structural_tag", vec![("format", format)]),
        Options {
            ascii: false,
            compact: true,
        },
    );
    if text.len() > grammar_pure::MAX_TEXT {
        return Err(Cx::new(
            Kind::Request,
            format!(
                "{FIELD} compiles to {} bytes of grammar, past the {}-byte limit: send fewer or smaller schemas",
                text.len(),
                grammar_pure::MAX_TEXT
            ),
        ));
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WEATHER: &str = r#"{"begin":"<weather>","schema":{"type":"object","required":["city"]},"end":"</weather>"}"#;
    const TIME: &str = r#"{"begin":"<time>","schema":"{\"type\": \"object\"}","end":"</time>"}"#;
    const SHORT: &str = r#"{"begin":"<w","schema":{"type":"object"},"end":"</w"}"#;
    const HEAD: &str = r#"{"response_format":{"type":"structural_tag""#;

    fn json(text: &[u8]) -> Value {
        tf_json::parse(text).unwrap()
    }

    fn parse_build(body: &str) -> Value {
        let rf = json(body.as_bytes());
        let rf = rf.as_object().unwrap().get(b"response_format").unwrap();
        let text = build(rf).unwrap();
        json(&text)
    }

    fn str_field<'a>(v: &'a Value, key: &[u8]) -> &'a [u8] {
        v.as_object().unwrap().get(key).unwrap().as_str().unwrap()
    }

    #[test]
    fn one_region_defaults_and_given_triggers() {
        let cases: Vec<(String, Vec<&[u8]>, Vec<&[u8]>)> = vec![
            (
                format!("{HEAD},\"structures\":[{WEATHER}]}}}}"),
                vec![b"<weather>"],
                vec![b"<weather>"],
            ),
            (
                format!("{HEAD},\"structures\":[{WEATHER},{TIME},{WEATHER}]}}}}"),
                vec![b"<weather>", b"<time>"],
                vec![b"<weather>", b"<time>", b"<weather>"],
            ),
            (
                format!("{HEAD},\"structures\":[{WEATHER},{TIME}],\"triggers\":[\"<\"]}}}}"),
                vec![b"<"],
                vec![b"<weather>", b"<time>"],
            ),
            (
                format!("{HEAD},\"structures\":[{WEATHER},{SHORT}],\"triggers\":null}}}}"),
                vec![b"<w"],
                vec![b"<weather>", b"<w"],
            ),
        ];
        for (body, want_triggers, want_begins) in cases {
            let v = parse_build(&body);
            assert_eq!(str_field(&v, b"type"), b"structural_tag");
            let f = v.as_object().unwrap().get(b"format").unwrap();
            assert_eq!(str_field(f, b"type"), b"triggered_tags");
            assert_eq!(
                f.as_object().unwrap().get(b"stop_after_first").unwrap().as_bool(),
                Some(false)
            );
            let ts = f.as_object().unwrap().get(b"triggers").unwrap().as_array().unwrap();
            let ts: Vec<&[u8]> = ts.iter().map(|t| t.as_str().unwrap()).collect();
            assert_eq!(ts, want_triggers);
            let tags = f.as_object().unwrap().get(b"tags").unwrap().as_array().unwrap();
            assert_eq!(tags.len(), want_begins.len());
            for (tag, begin) in tags.iter().zip(want_begins) {
                assert_eq!(str_field(tag, b"type"), b"tag");
                assert_eq!(str_field(tag, b"begin"), begin);
                let mut end = b"</".to_vec();
                end.extend_from_slice(&begin[1..]);
                assert_eq!(str_field(tag, b"end"), end.as_slice());
                let content = tag.as_object().unwrap().get(b"content").unwrap();
                assert_eq!(str_field(content, b"type"), b"json_schema");
                let schema = content.as_object().unwrap().get(b"json_schema").unwrap();
                assert_eq!(str_field(schema, b"type"), b"object");
                assert!(matches!(
                    content
                        .as_object()
                        .unwrap()
                        .get(b"max_whitespace_cnt"),
                    Some(Value::Int(t)) if t.as_slice() == b"32"
                ));
            }
        }
    }

    #[test]
    fn invalid_regions_and_triggers_are_refused_with_the_reason() {
        let long = format!("<{}>", "a".repeat(LONGEST));
        let mut many = format!("{HEAD},\"structures\":[{WEATHER}");
        for _ in 0..MOST {
            many.push(',');
            many.push_str(WEATHER);
        }
        many.push_str("]}}");
        let mut lots = format!(
            "{HEAD},\"structures\":[{WEATHER}],\"triggers\":[\"<weather>\""
        );
        for k in 0..MOST {
            lots.push_str(&format!(",\"<w{k}\""));
        }
        lots.push_str("]}}");
        let filler = "x".repeat(grammar_pure::MAX_TEXT);
        let big = format!(
            "{HEAD},\"structures\":[{{\"begin\":\"<a>\",\"schema\":{{\"description\":\"{filler}\"}},\"end\":\"</a>\"}}]}}}}"
        );
        let cases: Vec<(String, &str)> = vec![
            (format!("{HEAD}}}}}"), "needs structures"),
            (format!("{HEAD},\"structures\":[]}}}}"), "needs structures"),
            (
                format!("{HEAD},\"format\":{{\"type\":\"any_text\"}}}}}}"),
                "not xgrammar's format object",
            ),
            (
                format!("{HEAD},\"structures\":[\"<a>\"]}}}}"),
                "structures[0] must be an object",
            ),
            (
                format!(
                    "{HEAD},\"structures\":[{{\"begin\":\"\",\"schema\":{{}},\"end\":\"</a>\"}}]}}}}"
                ),
                "structures[0].begin must be",
            ),
            (
                format!(
                    "{HEAD},\"structures\":[{{\"begin\":\"<a>\",\"schema\":{{}}}}]}}}}"
                ),
                "structures[0].end must be",
            ),
            (
                format!(
                    "{HEAD},\"structures\":[{{\"begin\":\"{long}\",\"schema\":{{}},\"end\":\"</a>\"}}]}}}}"
                ),
                "structures[0].begin is 258 bytes, past the 256-byte limit",
            ),
            (
                format!(
                    "{HEAD},\"structures\":[{WEATHER},{{\"begin\":\"<a>\",\"end\":\"</a>\"}}]}}}}"
                ),
                "structures[1] needs schema",
            ),
            (
                format!(
                    "{HEAD},\"structures\":[{{\"begin\":\"<a>\",\"schema\":\"{{nope\",\"end\":\"</a>\"}}]}}}}"
                ),
                "structures[0].schema is not valid JSON",
            ),
            (
                format!(
                    "{HEAD},\"structures\":[{{\"begin\":\"<a>\",\"schema\":[1],\"end\":\"</a>\"}}]}}}}"
                ),
                "structures[0].schema must be a JSON schema object",
            ),
            (
                format!("{HEAD},\"structures\":[{WEATHER}],\"triggers\":[]}}}}"),
                "triggers must be a non-empty list",
            ),
            (
                format!(
                    "{HEAD},\"structures\":[{WEATHER}],\"triggers\":[\"<weather>\",\"[\"]}}}}"
                ),
                "trigger [ starts no structure",
            ),
            (
                format!(
                    "{HEAD},\"structures\":[{WEATHER},{TIME}],\"triggers\":[\"<w\"]}}}}"
                ),
                "structures[1].begin <time> starts with none",
            ),
            (
                format!(
                    "{HEAD},\"structures\":[{WEATHER}],\"triggers\":[\"<\",\"<\"]}}}}"
                ),
                "trigger < is listed twice",
            ),
            (
                format!(
                    "{HEAD},\"structures\":[{WEATHER}],\"triggers\":[\"<\",\"<w\"]}}}}"
                ),
                "structures[0].begin <weather> starts with two triggers, < and <w",
            ),
            (
                format!(
                    "{HEAD},\"structures\":[{WEATHER}],\"triggers\":[\"{long}\"]}}}}"
                ),
                "triggers[0] is 258 bytes",
            ),
            (many, "takes at most 64 structures"),
            (lots, "takes at most 64 triggers"),
            (big, "past the 524288-byte limit"),
        ];
        for (body, says) in cases {
            let parsed = json(body.as_bytes());
            let rf = parsed.as_object().unwrap().get(b"response_format").unwrap();
            let err = build(rf).unwrap_err();
            assert_eq!(err.kind, Kind::Request);
            assert!(
                err.message.contains(says),
                "want {says}, got {}",
                err.message
            );
        }
    }
}
