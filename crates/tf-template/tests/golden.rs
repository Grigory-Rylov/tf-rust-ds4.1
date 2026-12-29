use std::fs;

use tf_json::{parse_text, Value};
use tf_template::{
    budget_of, effort_of, render, Error, ImageHook, Options, Problem,
};

/// Golden cases from `zig/src/families/deepseek_v41/fixtures/serve/template.jsonl`.
#[test]
fn golden_template() {
    let fixture = fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/template_golden.jsonl"
    ))
    .expect("read fixture");

    let mut cases = 0usize;
    let mut refusals = 0usize;
    let mut efforts = 0usize;
    for (lineno, line) in fixture.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let c = parse_text(line.as_bytes())
            .unwrap_or_else(|e| panic!("fixture line {}: {e}", lineno + 1));
        let c_obj = c.as_object().expect("case object");

        let thinking = c_obj
            .get(b"thinking_v4")
            .or_else(|| c_obj.get(b"thinking"))
            .and_then(|v| v.as_bool())
            .expect("thinking bool");
        let budget = budget_of(c_obj.get(b"budget").expect("budget")).unwrap_or(0);
        let drop_thinking = c_obj
            .get(b"drop_thinking")
            .and_then(|v| v.as_bool())
            .expect("drop_thinking bool");
        let generation = c_obj
            .get(b"generation")
            .and_then(|v| v.as_bool())
            .expect("generation bool");

        let mut image_text: Vec<u8> = Vec::new();
        let mut has_image = false;
        if let Some(t) = c_obj.get(b"image_text") {
            if let Some(s) = t.as_str() {
                image_text = s.to_vec();
                has_image = true;
            }
        }
        let hook = |_: &Value| image_text.clone();

        let mut o = Options::new();
        o.thinking = thinking;
        o.budget = budget;
        o.drop_thinking = drop_thinking;
        o.add_generation_prompt = generation;

        if let Some(field) = c_obj.get(b"effort_field") {
            let text: &[u8] = match field {
                Value::String(s) => s,
                Value::Int(t) => t,
                _ => panic!("effort_field must be a string or int"),
            };
            let level: Option<u8> =
                effort_of(text).unwrap_or_else(|| panic!("unexpected effort refusal for {text:?}"));
            o.thinking = level.is_some();
            o.budget = level.unwrap_or(75);
            assert_eq!(thinking, o.thinking);
            efforts += 1;
        }
        if let Some(t) = c_obj.get(b"tools") {
            if let Some(arr) = t.as_array() {
                o.tools = arr;
            }
        }
        if let Some(rf) = c_obj.get(b"response_format") {
            if !rf.is_null() {
                o.response_format = Some(rf);
            }
        }
        if has_image {
            o.image = Some(&hook as ImageHook);
        }

        let messages = c_obj.get(b"messages").expect("messages");
        let want = c_obj
            .get(b"expected_v4")
            .or_else(|| c_obj.get(b"expected"))
            .expect("expected");
        if c_obj.get(b"expected_v4").is_some() {
            assert!(!c_obj
                .get(b"v4_reason")
                .and_then(|v| v.as_str())
                .expect("v4_reason")
                .is_empty());
        }

        let mut problem = Problem::default();
        let got = render(messages, &o, &mut problem);
        let ok = match want {
            Value::String(want) => match &got {
                Ok(g) => g.as_slice() == want.as_slice(),
                Err(_) => false,
            },
            _ => matches!(got, Err(Error::Refused)),
        };
        if !ok {
            match &got {
                Ok(g) => {
                    if let Value::String(want) = want {
                        let k = g
                            .iter()
                            .zip(want.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        panic!(
                            "template case {} differs at byte {}: want {:?}, got {:?}",
                            lineno + 1,
                            k,
                            String::from_utf8_lossy(&want[k..want.len().min(k + 160)]),
                            String::from_utf8_lossy(&g[k..g.len().min(k + 160)]),
                        );
                    }
                    panic!("template case {}: expected refusal, got text", lineno + 1);
                }
                Err(_) => panic!(
                    "template case {}: refused: {}",
                    lineno + 1,
                    problem.message
                ),
            }
        }
        if !matches!(want, Value::String(_)) {
            refusals += 1;
        }
        cases += 1;
    }
    eprintln!("template golden: {cases} cases, {refusals} refusals, {efforts} effort fields");
    assert!(cases > 0);
}
