use std::fs;
use std::path::PathBuf;

use serde_json::Value;
use tf_tokenizer::Tokenizer;

/// Golden cases produced by Hugging Face `tokenizers` on the real
/// `DeepSeek-V4.1-Flash` tokenizer.json. Set `TF_DSV41_TOKENIZER` to the
/// tokenizer.json path (or a directory containing it) to run.
#[test]
fn golden_tokenizer() {
    let Some(path) = std::env::var_os("TF_DSV41_TOKENIZER") else {
        eprintln!("skip: TF_DSV41_TOKENIZER is not set");
        return;
    };
    let tok = Tokenizer::load(PathBuf::from(path)).expect("load tokenizer");
    let fixture = fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/tokenizer_golden.jsonl"
    ))
    .expect("read fixture");

    let mut enc = 0usize;
    let mut dec = 0usize;
    for line in fixture.lines() {
        let v: Value = serde_json::from_str(line).expect("fixture line");
        match v["kind"].as_str().unwrap() {
            "encode" => {
                let text = v["text"].as_str().unwrap();
                let ids: Vec<u32> = v["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect();
                let got = tok.encode_alloc(text.as_bytes());
                assert_eq!(got, ids, "encode mismatch for {text:?}");
                enc += 1;
            }
            "decode" => {
                let ids: Vec<u32> = v["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect();
                let text = v["text"].as_str().unwrap();
                let got = tok.decode_alloc(&ids);
                assert_eq!(
                    String::from_utf8(got).unwrap(),
                    text,
                    "decode mismatch for {ids:?}"
                );
                dec += 1;
            }
            other => panic!("unknown kind {other}"),
        }
    }
    eprintln!("golden ok: {enc} encode, {dec} decode");

    // Special token lookup and invalid-UTF-8 lossy encoding.
    let bos = "<\u{FF5C}begin\u{2581}of\u{2581}sentence\u{FF5C}>";
    assert_eq!(tok.token_id(bos), Some(0));
    assert_eq!(tok.encode_alloc(bos.as_bytes()), vec![0]);
    assert_eq!(
        tok.encode_alloc(b"a\xffb"),
        tok.encode_alloc("a\u{FFFD}b".as_bytes())
    );
}
