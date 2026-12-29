//! Startup-line parity tests, ported from `serve_line.zig`.

use std::cell::Cell;

use tf_engine_host::serve_line::{line, print, resolved, Comm, Source};

fn fixture<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |name| {
        pairs
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| (*v).to_string())
    }
}

#[test]
fn startup_line_resolved_state_source_mapping_and_identical_rank_settings() {
    let unset = line(resolved(false, Comm::Nccl, false, false, fixture(&[])));
    assert_eq!(
        unset,
        "dsv41 serve: pieces_floor=0(default) comm=nccl(default) graphs=0(default) side_streams=0(default)"
    );
    let off = line(resolved(
        false,
        Comm::Nccl,
        false,
        false,
        fixture(&[
            ("TF_DSV41_PIECES_FLOOR", "0"),
            ("TF_COMM_BACKEND", "nccl"),
            ("TF_DSV41_ROUND_GRAPH", "0"),
            ("TF_DSV41_BRANCHES", "0"),
        ]),
    ));
    assert_eq!(
        off,
        "dsv41 serve: pieces_floor=0(set) comm=nccl(set) graphs=0(set) side_streams=0(set)"
    );
    let pairs = [
        ("TF_DSV41_PIECES_FLOOR", "1"),
        ("TF_DSV41_ROUND_GRAPH", "1"),
    ];
    let on = resolved(true, Comm::Roce, true, true, fixture(&pairs));
    assert_eq!(
        line(on),
        "dsv41 serve: pieces_floor=1(set) comm=roce(default) graphs=1(set) side_streams=1(default)"
    );
    assert_eq!(
        line(on),
        line(resolved(true, Comm::Roce, true, true, fixture(&pairs)))
    );
    // The accepted transport can differ from the requested backend after a session fallback.
    let fallback = line(resolved(
        false,
        Comm::Nccl,
        false,
        false,
        fixture(&[("TF_COMM_BACKEND", "roce")]),
    ));
    assert_eq!(
        fallback,
        "dsv41 serve: pieces_floor=0(default) comm=nccl(set) graphs=0(default) side_streams=0(default)"
    );
    assert_eq!(
        resolved(false, Comm::Mailbox, false, false, fixture(&[]))
            .comm
            .kind,
        Comm::Mailbox
    );
}

#[test]
fn startup_line_tf_roce_alone_never_marks_the_accepted_transport_as_set() {
    for raw in ["0", "1", ""] {
        let pairs = [("TF_ROCE", raw)];
        let s = resolved(false, Comm::Roce, false, false, fixture(&pairs));
        assert_eq!(s.comm.source, Source::Default);
        assert!(s.ignored_roce);
        assert!(line(s).contains("comm=roce(default)"));
    }
    let s = resolved(
        false,
        Comm::Nccl,
        false,
        false,
        fixture(&[("TF_ROCE", "0"), ("TF_COMM_BACKEND", "nccl")]),
    );
    assert_eq!(s.comm.source, Source::Set);
}

#[test]
fn startup_line_one_ignored_variable_notice_per_startup_none_when_absent() {
    let settings = Cell::new(0usize);
    let notices = Cell::new(0usize);
    let mut output = |text: &str| {
        if text.starts_with("dsv41 serve:") {
            settings.set(settings.get() + 1);
        }
        if text.contains("TF_ROCE is ignored") {
            notices.set(notices.get() + 1);
        }
    };
    print(
        resolved(false, Comm::Nccl, false, false, fixture(&[])),
        &mut output,
    );
    assert_eq!(settings.get(), 1);
    assert_eq!(notices.get(), 0);
    print(
        resolved(false, Comm::Roce, false, false, fixture(&[("TF_ROCE", "0")])),
        &mut output,
    );
    assert_eq!(settings.get(), 2);
    assert_eq!(notices.get(), 1);
}
