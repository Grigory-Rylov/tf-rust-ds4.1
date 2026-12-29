//! Offered tools and tool_choice as the template should see them (`tools.active_tool_specs`).
//! Mirrors `tool_specs.zig`.

use tf_json::Value;

use crate::errors::{Cx, Kind};
use crate::py_str::py_str;

fn trim_bytes(bytes: &[u8]) -> &[u8] {
    let mut start = 0usize;
    let mut end = bytes.len();
    const TRIM: &[u8] = b" \t\r\n\x0b\x0c";
    while start < end && TRIM.contains(&bytes[start]) {
        start += 1;
    }
    while end > start && TRIM.contains(&bytes[end - 1]) {
        end -= 1;
    }
    &bytes[start..end]
}

/// `str(value or "").strip()`.
fn name_text(v: Option<&Value>) -> Vec<u8> {
    let Some(value) = v else {
        return Vec::new();
    };
    if !value.truthy() {
        return Vec::new();
    }
    trim_bytes(&py_str(value)).to_vec()
}

pub fn tool_name(tool: &Value) -> Vec<u8> {
    let Some(obj) = tool.as_object() else {
        return Vec::new();
    };
    if let Some(function) = obj.get(b"function") {
        if let Some(fobj) = function.as_object() {
            return name_text(fobj.get(b"name"));
        }
    }
    name_text(obj.get(b"name"))
}

fn lower_eq(text: &[u8], want: &str) -> bool {
    trim_bytes(text).eq_ignore_ascii_case(want.as_bytes())
}

fn first_truthy<'a>(v: &'a Value, keys: &[&[u8]]) -> Option<&'a Value> {
    for key in keys {
        if let Some(found) = v.get(key) {
            if found.truthy() {
                return Some(found);
            }
        }
    }
    None
}

pub fn choice_disables(choice: Option<&Value>) -> bool {
    let Some(c) = choice else {
        return false;
    };
    if let Some(s) = c.as_str() {
        return lower_eq(s, "none");
    }
    if c.as_object().is_some() {
        let Some(value) = first_truthy(c, &[b"type", b"mode"]) else {
            return false;
        };
        return value.as_str().is_some_and(|s| lower_eq(s, "none"));
    }
    false
}

/// OpenAI's "required" or a named function/custom tool: the reply must call a tool.
pub fn choice_requires_call(choice: Option<&Value>) -> bool {
    let Some(c) = choice else {
        return false;
    };
    if let Some(s) = c.as_str() {
        return lower_eq(s, "required");
    }
    if c.as_object().is_some() {
        let value = first_truthy(c, &[b"type", b"mode"])
            .map(py_str)
            .unwrap_or_default();
        if lower_eq(&value, "required") {
            return true;
        }
        let function = c.get(b"function");
        if lower_eq(&value, "function") {
            return function.is_some_and(|f| f.as_object().is_some());
        }
        return lower_eq(&value, "custom") && c.get(b"name").is_some();
    }
    false
}

fn named_kind(c: &Value) -> Vec<u8> {
    let Some(obj) = c.as_object() else {
        return Vec::new();
    };
    let Some(t) = obj.get(b"type") else {
        return Vec::new();
    };
    if !t.truthy() {
        return Vec::new();
    }
    let kind = py_str(t);
    if kind.eq_ignore_ascii_case(b"function") {
        return b"function".to_vec();
    }
    if kind.eq_ignore_ascii_case(b"custom") {
        return b"custom".to_vec();
    }
    Vec::new()
}

/// The tools the reply may call: none for "none", only the same-namespace named one for a named tool.
pub fn active(tools: Option<&Value>, choice: Option<&Value>) -> Result<Vec<Value>, Cx> {
    select(tools, choice, false)
}

/// The tools rendered into the prompt: keeps offered tools under "none" so the session prefix cache stays warm.
pub fn rendered(tools: Option<&Value>, choice: Option<&Value>) -> Result<Vec<Value>, Cx> {
    select(tools, choice, true)
}

fn select(
    tools: Option<&Value>,
    choice: Option<&Value>,
    keep_on_none: bool,
) -> Result<Vec<Value>, Cx> {
    let mut specs: Vec<&Value> = Vec::new();
    if let Some(t) = tools {
        if !t.is_null() {
            let Value::Array(items) = t else {
                return Err(Cx::other("tools must be a list"));
            };
            for (i, tool) in items.iter().enumerate() {
                if tool.as_object().is_none() {
                    return Err(Cx::new(Kind::Other, format!("tools[{i}] must be an object")));
                }
                if tool_name(tool).is_empty() {
                    return Err(Cx::new(
                        Kind::Other,
                        format!("tools[{i}] must include a function name"),
                    ));
                }
            }
            specs = items.iter().collect();
        }
    }
    if choice_disables(choice) {
        return Ok(if keep_on_none {
            specs.into_iter().cloned().collect()
        } else {
            Vec::new()
        });
    }
    if specs.is_empty() {
        if choice_requires_call(choice) {
            return Err(Cx::other(
                "tool_choice requires a tool call, but the request offers no tools",
            ));
        }
        return Ok(Vec::new());
    }
    let Some(c) = choice else {
        return Ok(specs.into_iter().cloned().collect());
    };
    let selected_kind = named_kind(c);
    if selected_kind.is_empty() {
        return Ok(specs.into_iter().cloned().collect());
    }
    let requested = if selected_kind == b"custom" {
        name_text(c.get(b"name"))
    } else {
        let Some(function) = c.get(b"function") else {
            return Err(Cx::other(
                "tool_choice function must include a function object",
            ));
        };
        if function.as_object().is_none() {
            return Err(Cx::other(
                "tool_choice function must include a function object",
            ));
        }
        name_text(function.get(b"name"))
    };
    if requested.is_empty() {
        return Err(Cx::other("tool_choice must include a selected tool name"));
    }
    let mut named: Vec<Value> = Vec::new();
    for tool in specs {
        let actual = tool.get(b"type");
        let namespace = if selected_kind == b"function" {
            actual.is_none()
                || actual.is_some_and(|a| a.as_str().is_some_and(|s| s == b"function"))
        } else {
            actual.is_some_and(|a| a.as_str().is_some_and(|s| s == b"custom"))
        };
        if namespace && tool_name(tool) == requested {
            named.push(tool.clone());
        }
    }
    if named.is_empty() {
        return Err(Cx::new(
            Kind::Other,
            format!(
                "tool_choice requested unknown tool '{}'",
                String::from_utf8_lossy(&requested)
            ),
        ));
    }
    Ok(named)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &[u8]) -> Value {
        tf_json::parse(text).unwrap()
    }

    #[test]
    fn tool_names_come_from_function_or_top_level_name() {
        assert_eq!(
            tool_name(&json(br#"{"type":"function","function":{"name":" foo "}}"#)),
            b"foo"
        );
        assert_eq!(tool_name(&json(br#"{"name":"bar"}"#)), b"bar");
        assert_eq!(tool_name(&json(br#"{"function":{"name":""},"name":"fallback"}"#)), b"");
        assert_eq!(tool_name(&json(br#"{"function":{"name":"   "},"name":"fallback"}"#)), b"");
        assert_eq!(tool_name(&json(b"[]")), b"");
        assert_eq!(tool_name(&json(br#"{"function":{"name":5}}"#)), b"5");
    }

    #[test]
    fn choice_disables_and_requires_call_rules() {
        assert!(choice_disables(Some(&json(br#"" NONE ""#))));
        assert!(choice_disables(Some(&json(br#"{"type":"none"}"#))));
        assert!(choice_disables(Some(&json(br#"{"mode":" None "}"#))));
        assert!(!choice_disables(Some(&json(br#"{"type":"required"}"#))));
        assert!(!choice_disables(None));
        assert!(!choice_disables(Some(&json(b"5"))));

        assert!(choice_requires_call(Some(&json(br#""required""#))));
        assert!(choice_requires_call(Some(&json(br#"{"type":"required"}"#))));
        assert!(choice_requires_call(Some(&json(br#"{"mode":"required"}"#))));
        assert!(choice_requires_call(Some(&json(
            br#"{"type":"function","function":{"name":"a"}}"#
        ))));
        assert!(!choice_requires_call(Some(&json(br#"{"type":"function"}"#))));
        assert!(choice_requires_call(Some(&json(
            br#"{"type":"custom","name":"a"}"#
        ))));
        assert!(!choice_requires_call(Some(&json(br#"{"type":"custom"}"#))));
        assert!(!choice_requires_call(None));
    }

    #[test]
    fn active_and_rendered_select_tools_by_choice() {
        let tools = json(
            br#"[{"type":"function","function":{"name":"a"}},{"type":"function","function":{"name":"b"}},{"type":"custom","name":"c"}]"#,
        );
        let all = active(Some(&tools), None).unwrap();
        assert_eq!(all.len(), 3);
        assert!(active(Some(&tools), Some(&json(br#""none""#))).unwrap().is_empty());
        assert_eq!(rendered(Some(&tools), Some(&json(br#""none""#))).unwrap().len(), 3);

        let b = active(
            Some(&tools),
            Some(&json(br#"{"type":"function","function":{"name":"b"}}"#)),
        )
        .unwrap();
        assert_eq!(b.len(), 1);
        assert_eq!(tool_name(&b[0]), b"b");

        let c = active(
            Some(&tools),
            Some(&json(br#"{"type":"custom","name":"c"}"#)),
        )
        .unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(tool_name(&c[0]), b"c");

        let err = active(
            Some(&tools),
            Some(&json(br#"{"type":"custom","name":"a"}"#)),
        )
        .unwrap_err();
        assert_eq!(err.message, "tool_choice requested unknown tool 'a'");
        assert_eq!(err.kind, Kind::Other);
    }

    #[test]
    fn invalid_tools_and_choices_are_refused() {
        let err = active(Some(&json(br#"{}"#)), None).unwrap_err();
        assert_eq!(err.message, "tools must be a list");
        let err = active(Some(&json(br#"[5]"#)), None).unwrap_err();
        assert_eq!(err.message, "tools[0] must be an object");
        let err = active(Some(&json(br#"[{"type":"function","function":{}}]"#)), None).unwrap_err();
        assert_eq!(err.message, "tools[0] must include a function name");
        let err = active(None, Some(&json(br#""required""#))).unwrap_err();
        assert_eq!(
            err.message,
            "tool_choice requires a tool call, but the request offers no tools"
        );
        let tools = json(br#"[{"type":"function","function":{"name":"a"}}]"#);
        let err = active(
            Some(&tools),
            Some(&json(br#"{"type":"function"}"#)),
        )
        .unwrap_err();
        assert_eq!(
            err.message,
            "tool_choice function must include a function object"
        );
        let err = active(
            Some(&tools),
            Some(&json(br#"{"type":"function","function":{"name":"  "}}"#)),
        )
        .unwrap_err();
        assert_eq!(err.message, "tool_choice must include a selected tool name");
    }
}
