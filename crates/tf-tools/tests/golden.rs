use std::fs;

use tf_json::{parse_text, Value};
use tf_tools::{parse, Delta, IdSource, Stream, Tools};

fn as_usize(v: &Value) -> usize {
    match v {
        Value::Int(t) => std::str::from_utf8(t).unwrap().parse().unwrap(),
        _ => panic!("expected int, got {v:?}"),
    }
}

fn delta_equal(want: &Value, got: &Delta) -> bool {
    let w = want.as_array().expect("delta array");
    let kind = w[0].as_str().unwrap();
    match got {
        Delta::Reasoning(t) => kind == b"r" && w[1].as_str() == Some(t.as_slice()),
        Delta::Content(t) => kind == b"c" && w[1].as_str() == Some(t.as_slice()),
        Delta::Call { index, name, .. } => {
            kind == b"open"
                && as_usize(&w[1]) == *index
                && w[2].as_str() == Some(name.as_slice())
        }
        Delta::Arguments { index, text } => {
            kind == b"args"
                && as_usize(&w[1]) == *index
                && w[2].as_str() == Some(text.as_slice())
        }
    }
}

fn calls_equal(want: &Value, got: &[tf_tools::Call]) -> bool {
    let want = want.as_array().expect("calls array");
    if want.len() != got.len() {
        return false;
    }
    for (w, c) in want.iter().zip(got) {
        let wa = w.as_array().expect("call pair");
        if wa[0].as_str() != Some(c.name.as_slice()) {
            return false;
        }
        if wa[1].as_str() != Some(c.arguments().as_slice()) {
            return false;
        }
    }
    true
}

/// Golden cases from `zig/src/families/deepseek_v41/fixtures/serve/dsml.jsonl`.
#[test]
fn golden_dsml() {
    let fixture = fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/dsml.jsonl"
    ))
    .expect("read fixture");
    let mut cases = 0usize;
    let mut bad = 0usize;
    let mut feeds = 0usize;
    let mut failures: Vec<String> = Vec::new();
    for (lineno, line) in fixture.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let c = parse_text(line.as_bytes())
            .unwrap_or_else(|e| panic!("fixture line {}: {e}", lineno + 1));
        cases += 1;
        let text = c.get(b"text").and_then(|v| v.as_str()).expect("text");
        let thinking = c
            .get(b"thinking_v4")
            .or_else(|| c.get(b"thinking"))
            .and_then(|v| v.as_bool())
            .expect("thinking bool");
        let empty: Vec<Value> = Vec::new();
        let tools_arr: &[Value] = c
            .get(b"tools")
            .and_then(|v| v.as_array())
            .unwrap_or(&empty);
        let mut offered = Tools::init(tools_arr);
        offered.unknown_calls = false; // the reference behaviour: a call to a tool not offered stays in the content

        let mut why: Option<&'static str> = None;
        let p = parse(text, thinking, &offered, &IdSource::default());
        let wp = c.get(b"parse").expect("parse");
        if wp.get(b"reasoning").and_then(|v| v.as_str()) != Some(p.reasoning.as_slice()) {
            why = Some("parse reasoning");
        }
        if why.is_none()
            && wp.get(b"content").and_then(|v| v.as_str()) != Some(p.content.as_slice())
        {
            why = Some("parse content");
        }
        if why.is_none() && !calls_equal(wp.get(b"calls").expect("parse calls"), &p.calls) {
            why = Some("parse calls");
        }

        let mut s = Stream::new(thinking, offered.clone(), IdSource::default());
        let mut out: Vec<Delta> = Vec::new();
        let cuts = c.get(b"cuts").and_then(|v| v.as_array()).expect("cuts");
        let deltas = c.get(b"deltas").and_then(|v| v.as_array()).expect("deltas");
        for (k, want) in deltas.iter().enumerate() {
            if why.is_some() {
                break;
            }
            out.clear();
            if k < cuts.len() {
                let cut = as_usize(&cuts[k]);
                s.feed(&text[..cut], false, &mut out);
            } else {
                s.finish(text, &mut out);
            }
            feeds += 1;
            let want_arr = want.as_array().expect("delta list");
            if want_arr.len() != out.len() {
                why = Some("stream delta count");
                failures.push(format!(
                    "case {} feed {}/{}: want {} deltas, got {}",
                    lineno + 1,
                    k,
                    deltas.len(),
                    want_arr.len(),
                    out.len()
                ));
            } else {
                for (w, g) in want_arr.iter().zip(out.iter()) {
                    if !delta_equal(w, g) {
                        why = Some("stream delta");
                        failures.push(format!(
                            "case {} feed {}: want {:?}, got {:?}",
                            lineno + 1,
                            k,
                            String::from_utf8_lossy(&tf_json::stringify(
                                w,
                                tf_json::Options {
                                    ascii: false,
                                    compact: true
                                }
                            )),
                            g
                        ));
                        break;
                    }
                }
            }
        }
        if why.is_none()
            && !calls_equal(c.get(b"stream_calls").expect("stream_calls"), &s.calls)
        {
            why = Some("stream calls");
        }
        if let Some(w) = why {
            bad += 1;
            if failures.len() < 5 {
                failures.push(format!(
                    "case {}: {} (thinking={})",
                    lineno + 1,
                    w,
                    thinking
                ));
            }
        }
    }
    eprintln!(
        "dsml golden: {}/{} replies equal ({feeds} stream feeds)",
        cases - bad,
        cases
    );
    for f in &failures {
        eprintln!("  {f}");
    }
    assert_eq!(bad, 0);
}
