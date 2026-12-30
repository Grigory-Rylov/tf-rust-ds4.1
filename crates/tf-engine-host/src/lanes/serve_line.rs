//! DeepSeek-V4.1's startup settings, reported by each rank after its model loads.
//! Mirrors `serve_line.zig`.

/// Whether a setting was left to the engine's default or set by the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Default,
    Set,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comm {
    Nccl,
    Mailbox,
    Roce,
}

impl Comm {
    pub fn as_str(self) -> &'static str {
        match self {
            Comm::Nccl => "nccl",
            Comm::Mailbox => "mailbox",
            Comm::Roce => "roce",
        }
    }
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Default => "default",
            Source::Set => "set",
        }
    }
}

/// A resolved setting: the engine's on/off state and where it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value {
    pub on: bool,
    pub source: Source,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommSetting {
    pub kind: Comm,
    pub source: Source,
}

/// The settings a repeated-prompt A/B compares, as the engine resolved them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub pieces_floor: Value,
    pub comm: CommSetting,
    pub graphs: Value,
    pub side_streams: Value,
    pub ignored_roce: bool,
}

fn source(is_set: bool) -> Source {
    if is_set {
        Source::Set
    } else {
        Source::Default
    }
}

/// State comes from the loaded engine; only its provenance comes from the environment.
pub fn resolved<F>(
    pieces_floor: bool,
    comm: Comm,
    graphs: bool,
    side_streams: bool,
    get: F,
) -> Settings
where
    F: Fn(&str) -> Option<String>,
{
    Settings {
        pieces_floor: Value {
            on: pieces_floor,
            source: source(get("TF_DSV41_PIECES_FLOOR").is_some()),
        },
        comm: CommSetting {
            kind: comm,
            source: source(get("TF_COMM_BACKEND").is_some()),
        },
        graphs: Value {
            on: graphs,
            source: source(get("TF_DSV41_ROUND_GRAPH").is_some()),
        },
        side_streams: Value {
            on: side_streams,
            source: source(get("TF_DSV41_BRANCHES").is_some()),
        },
        ignored_roce: get("TF_ROCE").is_some(),
    }
}

fn value(v: Value) -> &'static str {
    match (v.on, v.source) {
        (true, Source::Set) => "1(set)",
        (true, Source::Default) => "1(default)",
        (false, Source::Set) => "0(set)",
        (false, Source::Default) => "0(default)",
    }
}

/// Each rank prints its accepted transport and resolved state, with the source of each setting.
pub fn line(s: Settings) -> String {
    format!(
        "dsv41 serve: pieces_floor={} comm={}({}) graphs={} side_streams={}",
        value(s.pieces_floor),
        s.comm.kind.as_str(),
        s.comm.source.as_str(),
        value(s.graphs),
        value(s.side_streams)
    )
}

/// Called once at startup on each rank; the notice describes an ignored variable, not a transport choice.
pub fn print<F: FnMut(&str)>(s: Settings, mut output: F) {
    output(&line(s));
    if s.ignored_roce {
        output("dsv41: TF_ROCE is ignored; DeepSeek uses TF_COMM_BACKEND for its transport");
    }
}
