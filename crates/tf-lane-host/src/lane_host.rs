//! The lane core served to the HTTP threads: one thread owns `core` and steps rounds while any stream lives.
//! Port of `ref/lane_host.zig`.

use std::any::Any;
use std::borrow::Cow;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tf_lanes::prompt_cache as pc;
use tf_lanes::proposer::SuffixLookup;
use tf_lanes::{engine, grammar, proposer, stream};

use crate::engine_api as api;
use crate::lane_host_admit as admit;
use crate::lane_host_end as ends;
use crate::lane_host_fill as fill;
use crate::lane_host_learn as learn;
use crate::lane_host_lone as lone;
use crate::lane_host_recall as recalls;
use crate::lane_host_rows as rows_host;
use crate::lane_host_status as status;

/// Set while the engine thread runs; cleared when it returns. The HTTP listener exits the process
/// when the engine thread is gone: a listener answering requests nobody serves is a zombie.
pub static ENGINE_ALIVE: AtomicBool = AtomicBool::new(false);

const FULL_RETRY_NS: i64 = 1_000_000_000;
const LONG_PASS_NS: i64 = 1_000_000_000;
const FINISH_NS: i64 = 5 * 1_000_000_000;
const FINISH_LEFT: i64 = 256;
const ALONE_WORDS: &str = "the engine has no memory for this request's caches with nothing else running: lower --context or --parallel";

/// The host's mutex; a poisoned lock is recovered (Zig's uncancelable lock never fails).
pub struct HostMutex(Mutex<()>);

impl HostMutex {
    pub fn new() -> HostMutex {
        HostMutex(Mutex::new(()))
    }

    pub fn lock(&self) -> MutexGuard<'_, ()> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The host's wake condition (Zig's `std.Io.Condition`), paired with `HostMutex`.
pub struct HostCondvar(Condvar);

impl HostCondvar {
    pub fn new() -> HostCondvar {
        HostCondvar(Condvar::new())
    }

    /// Wait at most `dur`; returns the reacquired guard and whether the timeout expired.
    pub fn wait_timeout<'a>(
        &self,
        g: MutexGuard<'a, ()>,
        dur: Duration,
    ) -> (MutexGuard<'a, ()>, bool) {
        let (g, res) = self
            .0
            .wait_timeout(g, dur)
            .unwrap_or_else(|e| e.into_inner());
        (g, res.timed_out())
    }

    pub fn signal(&self) {
        self.0.notify_one();
    }

    pub fn broadcast(&self) {
        self.0.notify_all();
    }
}

pub struct LaneHost {
    /// The lane core (raw pointer: the caller keeps it alive for the host, and its cfg outlives it).
    pub core: *mut engine::Engine,
    pub info_: api::Info,
    pub min_match: i64,
    pub mutex: HostMutex,
    pub wake: HostCondvar,
    pub queued: Vec<*mut Job>,
    pub admitted: Vec<*mut Job>,
    /// admitted jobs whose prompt is still going in, a chunk a round, oldest first
    pub filling: Vec<*mut Job>,
    /// the rounds since a prompt pass's last step (`Info.fill_rounds`)
    pub fill_since: u32,
    /// `Info.wave_admit`: the engine thread opens admission for one batch while the engine is idle
    pub admit_open: bool,
    pub cancels: Vec<api::Id>,
    pub closing: bool,
    pub stale: bool,
    /// the learner's last step: a put-back has not reached the device, so replies are refused
    pub thread: Option<std::thread::JoinHandle<()>>,
    /// tokens a round landed, for the 2 s decode rate
    pub decoded: Vec<status::Mark>,
    pub prefill_rate: f64,
    pub prefill_at: i64,
    pub live_tokens: Vec<u32>,
    /// A Metal engine's keepalive target, set by the family that owns the queue; None keeps the ticker off.
    pub keepalive_target: Option<api::keepalive::Target>,
    pub live_generated: u64,
    /// the backend's driver for a lone greedy stream; None: every stream in the lane core
    pub lone: Option<api::Lone>,
    /// the job that driver holds now
    pub lone_job: Option<*mut Job>,
    /// kept prompt states (engine thread only); the backend restores and saves them
    pub cache: Option<*mut pc::Store>,
    /// Recall's record: drafts from earlier requests (`lane_host_recall.rs`)
    pub recall: Option<*mut tf_lanes::recall_store::Store>,
    /// Tundra's corpus draft: recent replies' tokens, shared across jobs (`TF_DS_CORPUS_DRAFT=1`)
    pub corpus: std::sync::Arc<std::sync::Mutex<proposer::Corpus>>,
    pub corpus_draft: bool,
    /// the backend prefills `Request.decode_spans` with decoded rows' arithmetic, cache or not
    pub decoded_rows: bool,
    /// the backend's memory counts; None: `Engine.memory` reports none
    pub memory: Option<api::MemorySource>,
    /// the backend's words for a request it refuses; None: the error's name
    pub explain: Option<api::Explain>,
    /// the family's Sliding Weights learner; None: learn requests are refused
    pub learner: Option<api::Learner>,
    /// learn requests waiting for an idle engine
    pub lessons: Vec<Lesson>,
    /// the learner holds a begun job (engine thread only)
    pub lesson_open: bool,
    /// jobs admitted so far: each job's `seq`
    pub admissions: u64,
    /// lanes the backend had memory for at its last LaneMemory, until a job ends
    pub memory_lanes: Option<usize>,
    /// ns a warm pass waits for other work before its first chunk (0: none), set by its family
    pub warm_quiet: u64,
    /// the Mac app's questions about kept states, and the disk writer's quiet
    pub disk: rows_host::Disk,
    /// the request at the queue's front waits for room in the backend's pool (its prompt pass refused ContextFull while
    /// other streams ran): admitted again once fewer than this many streams are active, or at full_retry (a backend
    /// may refuse for a while to keep its kept states, waiting for one stream, and then place it)
    pub full_wait: Option<usize>,
    pub full_retry: i64,
    /// after a long prompt pass (the whole pass runs inside its admission, no round meanwhile), the streams within
    /// finish_left tokens of their max_tokens decode before the next admission, finish_ns at most: such a stream ends
    /// and frees its extent (its kept state then resumes in place) instead of waiting out every queued pass, as the
    /// Python lane's fills leave decoding its share
    pub finish_until: Option<i64>,
    /// Host start for `now_ns` (Zig's awake clock).
    started_at: Instant,
}

pub struct Lesson {
    pub request: *const api::LearnRequest,
    pub sink: api::LearnSink,
}

/// A job's heap pointer is its identity (and the context of its cancel/yield/share hooks).
pub struct Job {
    pub host: *mut LaneHost,
    pub id: api::Id,
    /// The caller keeps the request and its slices alive until `Finished` (transmuted to `'static` in `submit_fn`).
    pub request: *const api::Request<'static>,
    pub sink: api::Sink,
    pub stream: stream::Stream,
    pub proposer: Option<Box<SuffixLookup>>,
    /// Tundra's corpus draft proposer (TF_DS_CORPUS_DRAFT=1): proposes from recent replies' tokens
    pub corpus_proposer: Option<Box<proposer::CorpusProposer>>,
    /// its reads of Recall's record (`lane_host_recall.rs`)
    pub recall: recalls::Slot,
    pub delivered: usize,
    pub started: bool,
    /// a lone driver's prefilled event went out
    pub prefill_sent: bool,
    /// its first prompt chunk ran
    pub fill_began: bool,
    pub began: i64,
    /// The engine thread says the prompt pass is going: status readers may count this job's fill atomics.
    pub fill_on: AtomicBool,
    pub prefilled: Option<i64>,
    /// the kept state the backend restores, until its prompt pass reports
    pub entry: Option<*mut pc::Entry>,
    /// Where the pass keeps states. In Rust `Stream.reuse.marks` owns the allocation; this stays empty and is kept
    /// for parity with the Zig field.
    pub marks: Vec<u32>,
    /// the store's kept count when the job looked it up
    pub kept0: u64,
    /// its admission's number
    pub seq: u64,
    /// the admissions count when it first waited at the head for pool room
    pub waits_since: Option<u64>,
}

impl Job {
    fn new(
        host: *mut LaneHost,
        id: api::Id,
        request: *const api::Request<'static>,
        sink: api::Sink,
    ) -> Job {
        Job {
            host,
            id,
            request,
            sink,
            // Placeholder until `admit_one` builds the real stream from the request.
            stream: stream::Stream::init(stream::Spec::default()),
            proposer: None,
            corpus_proposer: None,
            recall: recalls::Slot::default(),
            delivered: 0,
            started: false,
            prefill_sent: false,
            fill_began: false,
            began: 0,
            fill_on: AtomicBool::new(false),
            prefilled: None,
            entry: None,
            marks: Vec::new(),
            kept0: 0,
            seq: 0,
            waits_since: None,
        }
    }

    /// Report a restored prefix or its failed copy; an untouched prefix remains kept.
    pub fn reported(job: *mut Job) {
        // SAFETY: `job` is a live heap-allocated Job owned by the engine thread.
        unsafe {
            let entry = match (*job).entry.take() {
                Some(e) => e,
                None => return,
            };
            let h = (*job).host;
            let store = match (*h).cache {
                Some(store) => store,
                None => return,
            };
            if !(*job).started {
                (*store).release(entry);
                return;
            }
            let s = &mut (*job).stream;
            s.reuse.saved = None; // the backend restores before its first chunk; a later keep may free it
            let ok = !s.reuse_failed && s.cached == (*entry).at;
            let prompt = (*(*job).request).cache_key();
            if s.reuse_failed || ok {
                (*store).resumed(entry, prompt, ok);
            } else {
                (*store).release(entry);
            }
        }
    }
}

/// The backend's prompt pass stands at a mark: the cache keeps the stream's state there.
fn kept_hook(ptr: *mut c_void, s: &mut stream::Stream, at: u32) {
    let job = ptr as *mut Job;
    // SAFETY: `ptr` is the live Job whose stream the prompt pass is filling.
    unsafe {
        Job::reported(job); // before a keep can evict the entry the pass restored
        let h = (*job).host;
        let store = match (*h).cache {
            Some(store) => store,
            None => return,
        };
        let r = &*(*job).request;
        let spans = (*h).spans(r);
        let _ = (*store).keep_born(
            r.cache_key(),
            r.born_len(),
            at,
            Some(s as *mut stream::Stream as *mut c_void),
            r.chunks,
            spans,
        ); // a lane image's rows keyed by its digest
    }
}

/// A proposer that delegates to the job's `SuffixLookup` (and the corpus proposer, when on) by raw pointer
/// (the job owns both).
struct ProposerPtr(*mut SuffixLookup, *mut proposer::CorpusProposer);

impl proposer::Proposer for ProposerPtr {
    fn propose<'a>(&'a mut self, context: &[u32], max_draft: i64) -> &'a [u32] {
        // SAFETY: the pointers are the live proposers owned by the Job for the stream's lifetime.
        if !self.1.is_null() {
            let got = unsafe { (&mut *self.1).propose(context, max_draft) };
            if !got.is_empty() {
                return got;
            }
        }
        unsafe { (&mut *self.0).propose(context, max_draft) }
    }

    fn last_match(&self) -> i64 {
        if !self.1.is_null() {
            let m = unsafe { (*self.1).last_match };
            if m > 0 {
                return m;
            }
        }
        unsafe { (*self.0).last_match }
    }

    fn observe(&mut self, proposed: i64, accepted: i64) {
        unsafe { (&mut *self.0).observe(proposed, accepted) }
        if !self.1.is_null() {
            unsafe { (&mut *self.1).observe(proposed, accepted) }
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl LaneHost {
    pub fn init(core: &mut engine::Engine, info: api::Info) -> LaneHost {
        let mut enforced = info;
        enforced.loop_guard = true;
        // SAFETY: the caller keeps `core` alive for the host's lifetime; the pointer is only used on the engine
        // thread (or for read-only queries under the host lock).
        let core: *mut engine::Engine = core as *mut engine::Engine;
        LaneHost {
            core,
            info_: enforced,
            min_match: 4,
            mutex: HostMutex::new(),
            wake: HostCondvar::new(),
            queued: Vec::new(),
            admitted: Vec::new(),
            filling: Vec::new(),
            fill_since: 0,
            admit_open: false,
            cancels: Vec::new(),
            closing: false,
            stale: false,
            thread: None,
            decoded: Vec::new(),
            prefill_rate: 0.0,
            prefill_at: 0,
            live_tokens: Vec::new(),
            keepalive_target: None,
            live_generated: 0,
            lone: None,
            lone_job: None,
            cache: None,
            recall: None,
            corpus: std::sync::Arc::new(std::sync::Mutex::new(proposer::Corpus::new(3, 32768))),
            corpus_draft: std::env::var("TF_DS_CORPUS_DRAFT").ok().as_deref() == Some("1"),
            decoded_rows: false,
            memory: None,
            explain: None,
            learner: None,
            lessons: Vec::new(),
            lesson_open: false,
            admissions: 0,
            memory_lanes: None,
            warm_quiet: 0,
            disk: api::ImprintDisk::default(),
            full_wait: None,
            full_retry: 0,
            finish_until: None,
            started_at: Instant::now(),
        }
    }

    /// Nanoseconds since the host started (Zig's awake clock; only differences matter).
    pub fn now_ns(&self) -> i64 {
        self.started_at.elapsed().as_nanos() as i64
    }

    pub fn start(&mut self) -> std::io::Result<()> {
        // Set before the spawn so the listener never sees a false "engine gone" in the start race.
        ENGINE_ALIVE.store(true, Ordering::Release);
        // SAFETY: the thread joins before `stop`/drop; the host lives until then (as in Zig's Thread.spawn).
        let addr = self as *mut LaneHost as usize;
        let thread = std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(move || {
                run(addr as *mut LaneHost);
            })?;
        self.thread = Some(thread);
        Ok(())
    }

    /// Stops admitting, cancels what is left and joins the engine thread.
    pub fn stop(&mut self) {
        rows_host::drain_thread(self as *mut LaneHost);
        rows_host::close(self as *mut LaneHost);
        let closed = api::LearnEvent::Done {
            message: "the engine closed".to_string(),
        };
        for l in &self.lessons {
            (l.sink.event)(l.sink.ctx, &closed);
        }
        self.lessons.clear();
        self.queued.clear();
        self.admitted.clear();
        self.filling.clear();
        self.cancels.clear();
        self.decoded.clear();
        self.live_tokens.clear();
    }

    pub fn engine(&mut self) -> api::Engine {
        api::Engine {
            ctx: self as *mut LaneHost as *mut c_void,
            vtable: &VTABLE,
        }
    }

    /// The family's queue as a keepalive target, when it set one.
    fn keepalive_fn(ctx: *mut c_void) -> Option<api::keepalive::Target> {
        // SAFETY: `ctx` is the live LaneHost from `engine()`.
        unsafe { (*(ctx as *mut LaneHost)).keepalive_target }
    }

    fn info_fn(ctx: *mut c_void) -> api::Info {
        // SAFETY: `ctx` is the live LaneHost from `engine()`.
        unsafe { (*(ctx as *mut LaneHost)).info_.clone() }
    }

    fn submit_fn(
        ctx: *mut c_void,
        id: api::Id,
        request: *const api::Request<'_>,
        sink: api::Sink,
    ) -> Result<(), api::SubmitError> {
        let h = ctx as *mut LaneHost;
        // SAFETY: the caller keeps the request and its slices alive until the job's `Finished` event; the
        // job only stores the pointer, so erasing its lifetime here is sound for that span.
        let request: *const api::Request<'static> = unsafe { std::mem::transmute(request) };
        let job = Box::into_raw(Box::new(Job::new(h, id, request, sink)));
        // SAFETY: the host lock serializes the queue and closing/stale flags with the engine thread.
        let _g = unsafe { (*h).mutex.lock() };
        unsafe {
            if (*h).closing || (*h).stale {
                drop(Box::from_raw(job));
                return if (*h).closing {
                    Err(api::SubmitError::Closed)
                } else {
                    Err(api::SubmitError::Stale)
                };
            }
            // foreground before background, each in arrival order (the Python job queue's priority)
            let background = (*(*job).request).background;
            let queued = &mut (*h).queued;
            let mut at = queued.len();
            while !background && at > 0 && (*(*queued[at - 1]).request).background {
                at -= 1;
            }
            queued.insert(at, job);
            (*h).wake.signal();
        }
        Ok(())
    }

    fn cancel_fn(ctx: *mut c_void, id: api::Id) {
        let h = ctx as *mut LaneHost;
        // SAFETY: the host lock serializes the cancel list with the engine thread.
        let _g = unsafe { (*h).mutex.lock() };
        unsafe {
            (*h).cancels.push(id);
            (*h).wake.signal();
        }
    }

    fn memory_fn(ctx: *mut c_void, reset_peak: bool) -> Option<api::Memory> {
        // SAFETY: `ctx` is the live LaneHost from `engine()`.
        let source = unsafe { (*(ctx as *mut LaneHost)).memory }?;
        (source.read)(source.ctx, reset_peak)
    }

    pub fn emit(job: *mut Job, event: api::Event<'_>) {
        // SAFETY: `job` is a live Job whose sink and id stay valid during the call.
        unsafe {
            let sink = (*job).sink;
            (sink.event)(sink.ctx, (*job).id, &event);
        }
    }

    /// A job's cancel hook for its prompt pass: its id is in `cancels`, or the host is closing (read under the lock).
    fn cancelled_hook(ctx: *mut c_void) -> bool {
        let job = ctx as *mut Job;
        // SAFETY: `ctx` is the live Job pointer; the host lock serializes the cancel list and closing flag.
        unsafe {
            let h = (*job).host;
            let _g = (*h).mutex.lock();
            (*h).closing || (*h).cancels.contains(&(*job).id)
        }
    }

    /// A background pass's yield hook: a foreground request waits or a stream decodes (read under the lock).
    fn yields_to_hook(ctx: *mut c_void) -> bool {
        let job = ctx as *mut Job;
        // SAFETY: `ctx` is the live Job pointer; the host lock serializes the shared flags.
        unsafe {
            let h = (*job).host;
            let _g = (*h).mutex.lock();
            (*h).foreground_waiting() || (*(*h).core).active_count() > 0
        }
    }

    /// Whether work besides this job's prompt pass waits (a queued request, another pass, a decoding stream, a cancel):
    /// a stepped pass then ends its step after its chunks, else it runs on (asked on the engine thread, between chunks).
    fn others_wait_hook(ctx: *mut c_void) -> bool {
        let job = ctx as *mut Job;
        // SAFETY: `ctx` is the live Job pointer; the host lock serializes the shared lists and flags.
        unsafe {
            let h = (*job).host;
            let _g = (*h).mutex.lock();
            !(*h).queued.is_empty()
                || (*h).filling.len() > 1
                || (*(*h).core).active_count() > 0
                || !(*h).cancels.is_empty()
                || (*h).closing
        }
    }

    /// A foreground request is queued (they queue ahead of every background one); the caller holds the lock.
    pub fn foreground_waiting(&self) -> bool {
        match self.queued.first() {
            // SAFETY: a queued job's request stays valid until its `Finished` event.
            Some(&job) => !unsafe { (*(*job).request).background },
            None => false,
        }
    }

    /// Waits `warm_quiet` for other work (a request, a decoding stream, a cancel): true if none came.
    fn quiet(&mut self, job: *const Job) -> bool {
        let until = Instant::now() + Duration::from_nanos(self.warm_quiet);
        let mut g = self.mutex.lock();
        loop {
            // SAFETY: `job` is the live job being admitted.
            let id = unsafe { (*job).id };
            if self.closing
                || self.foreground_waiting()
                || unsafe { (*self.core).active_count() } != 0
                || self.cancels.contains(&id)
            {
                return false;
            }
            let now = Instant::now();
            if now >= until {
                return true;
            }
            let (g2, timed_out) = self.wake.wait_timeout(g, until - now);
            g = g2;
            if timed_out {
                return true;
            }
        }
    }

    /// Hands a stream the tokens its rounds committed since the last delivery (their logprob rows first).
    pub fn send(&mut self, job: *mut Job) {
        // SAFETY: `job` is a live Job owned by the engine thread.
        unsafe {
            let j = &mut *job;
            let emitted_len = j.stream.emitted().len();
            if emitted_len > j.delivered {
                let sink = j.sink;
                let id = j.id;
                if j.stream.logprobs.is_some() {
                    let rows = &j.stream.rows[j.delivered..emitted_len];
                    (sink.event)(sink.ctx, id, &api::Event::Logprobs(rows));
                }
                let tokens = &j.stream.emitted()[j.delivered..emitted_len];
                (sink.event)(sink.ctx, id, &api::Event::Tokens(tokens));
                let n = emitted_len - j.delivered;
                let host = j.host;
                j.delivered = emitted_len;
                status::note_decoded(host, n);
            }
        }
    }

    /// Sends a stream's new tokens; true once it has finished and left the lists a status read walks.
    pub fn deliver(&mut self, job: *mut Job) -> bool {
        self.send(job);
        // SAFETY: `job` is a live Job until `finish` frees it.
        if !unsafe { (*job).stream.finished } {
            return false;
        }
        self.remove(job);
        // SAFETY: the stream is still live here.
        let reason: api::Reason = match unsafe { (*job).stream.reason } {
            stream::Reason::Length => api::Reason::Length,
            stream::Reason::Cancelled => api::Reason::Cancelled,
            stream::Reason::Error => api::Reason::Failed,
            _ => api::Reason::Stop,
        };
        // SAFETY: the stream is still live here; `problem` is static text.
        let problem = unsafe { (*job).stream.problem };
        self.finish(job, reason, problem);
        true
    }

    pub fn finish(&mut self, job: *mut Job, reason: api::Reason, message: &str) {
        self.memory_lanes = None; // a lane may have freed: the next admission asks the backend for memory again
        Job::reported(job);
        // SAFETY: `job` is live until the final Box::from_raw below.
        unsafe {
            (*job).marks = Vec::new();
        }
        let started = unsafe { (*job).started };
        let stats: api::Stats = if started {
            let began = unsafe { (*job).began };
            let prefilled = unsafe { (*job).prefilled };
            // SAFETY: the stream is live until the teardown below.
            let s = unsafe { &(*job).stream };
            api::Stats {
                rounds: s.rounds,
                drafted: s.drafted,
                accepted: s.accepted,
                depths: depths_of(s),
                min_rows: s.min_rows,
                loop_period: s.loop_period,
                loop_novelty: s.loop_novelty,
                prefill_seconds: prefilled
                    .map(|done| done.saturating_sub(began).max(0) as f64 / 1e9),
                ..Default::default()
            }
        } else {
            api::Stats::default()
        };
        let told = if started {
            recalls::finished(self as *mut LaneHost, job, reason, stats)
        } else {
            stats
        };
        Self::emit(
            job,
            api::Event::Finished {
                reason,
                stats: told,
                message,
            },
        );
        if started {
            // SAFETY: the stream and its owned grammar are live here; the job is freed at the end.
            unsafe {
                if self.corpus_draft {
                    // Tundra's corpus draft: the reply's tokens join the shared corpus for later requests.
                    let s = &(*job).stream;
                    if s.prompt_len < s.context.len() {
                        let reply = &s.context[s.prompt_len..];
                        if let Ok(mut c) = self.corpus.lock() {
                            c.append(reply);
                        }
                    }
                }
                if let Some(g) = (*job).stream.grammar.take() {
                    (*g).deinit();
                    drop(Box::from_raw(g));
                }
                (*job).stream.deinit();
                (*job).proposer = None;
                (*job).corpus_proposer = None;
                recalls::release(job);
            }
        }
        // SAFETY: the job was allocated with Box::into_raw in `submit_fn`; nothing else holds it now.
        unsafe {
            drop(Box::from_raw(job));
        }
    }

    /// Prefills the next queued request into a free lane; false when none waits or no lane is free.
    fn admit_one(&mut self) -> bool {
        if self.info_.wave_admit && !self.admit_open {
            return false;
        }
        let h = self as *mut LaneHost;
        let job: *mut Job;
        {
            let _g = self.mutex.lock();
            // a stale device takes no reply: `learn.refuse` ends the queued ones instead
            if self.stale || self.queued.is_empty() {
                return false;
            }
            let max_lanes = self.info_.lanes as usize;
            let limit = match self.memory_lanes {
                Some(m) => m.min(max_lanes),
                None => max_lanes,
            };
            if self.admitted.len() >= limit {
                return false;
            }
            // a backend that holds one prompt pass at a time admits the next request once the pass ends: its lookup
            // then finds what that pass kept, and nothing keeps before its own pass, as with a pass run whole
            if unsafe { (*self.core).backend.prefill_one() } && !self.filling.is_empty() {
                return false;
            }
            if let Some(n) = self.full_wait {
                let active = unsafe { (*self.core).active_count() };
                if active > 0 && active >= n && self.now_ns() < self.full_retry {
                    return false;
                }
                self.full_wait = None;
            }
            if let Some(t) = self.finish_until {
                if self.now_ns() < t && self.near_end() {
                    return false;
                }
                self.finish_until = None;
            }
            let Some(at) = admit::pick(self) else {
                return false; // a shared cache pool's head waits for room
            };
            job = self.queued.remove(at);
            // SAFETY: the job is live and not yet started.
            unsafe {
                (*job).seq = self.admissions;
            }
            self.admissions += 1;
            self.admitted.push(job);
        }
        // SAFETY: the job is live and its request outlives it.
        let r = unsafe { &*(*job).request };
        if r.background && r.max_tokens == 0 && self.warm_quiet > 0 && !self.quiet(job) {
            return self.cancel(job); // other work came first: it never ran
        }
        let spans = self.spans(r);
        let mut reuse = stream::Reuse::default();
        // the entry stays alive until the backend restores it: nothing keeps between here and this stream's own pass
        if Self::keyed(r) {
            if let Some(store) = self.cache {
                if r.prompt_logprobs.is_none() && !r.untaught {
                    // SAFETY: the cache is owned by the engine thread; the request outlives the lookup.
                    let lookup = unsafe {
                        (*store).lookup_rewind(
                            r.cache_key(),
                            r.born_len(),
                            r.history_len,
                            r.rewind_len,
                            r.shared_prefixes,
                            r.chunks,
                            spans,
                        )
                    };
                    // SAFETY: `job` is live; the lookup's entry is borrowed until the pass reports.
                    unsafe {
                        (*job).entry = lookup.entry;
                        (*job).kept0 = (*store).counts.kept;
                    }
                    let (saved, at) = match lookup.entry {
                        Some(e) => (Some(unsafe { (*e).saved }), unsafe { (*e).at }),
                        None => (None, 0),
                    };
                    reuse = stream::Reuse {
                        saved,
                        at,
                        marks: lookup.marks,
                        hook: Some(stream::MarkHook {
                            ptr: job as *mut c_void,
                            at: kept_hook,
                        }),
                    };
                }
            }
        }
        match SuffixLookup::init(proposer::Params {
            min_match: self.min_match,
            ..Default::default()
        }) {
            Ok(p) => unsafe { (*job).proposer = Some(Box::new(p)) },
            Err(_) => return self.drop(job, "the drafter could not start"),
        }
        if self.corpus_draft {
            // Tundra's corpus draft: a suffix of at least 12 tokens found in recent replies proposes the continuation.
            let cp = proposer::CorpusProposer::new(self.corpus.clone(), 12, 64);
            unsafe { (*job).corpus_proposer = Some(Box::new(cp)) };
        }
        let recall_ptr = recalls::reader(h, job);
        let proposer_box: Option<Box<dyn proposer::Proposer>> = unsafe {
            match (*job).proposer.as_mut() {
                Some(p) => {
                    let cp = match (*job).corpus_proposer.as_mut() {
                        Some(c) => c.as_mut() as *mut proposer::CorpusProposer,
                        None => std::ptr::null_mut(),
                    };
                    Some(Box::new(ProposerPtr(p.as_mut() as *mut SuffixLookup, cp)))
                }
                None => None,
            }
        };
        let grammar_ptr = match r.structure {
            Some(st) => match self.constraint(&st) {
                Ok(g) => Some(g),
                Err(_) => {
                    // SAFETY: the job is live; drop the proposer and reader before failing it.
                    unsafe { (*job).proposer = None };
                    unsafe { (*job).corpus_proposer = None };
                    recalls::release(job);
                    return self.drop(job, "the reply's grammar could not start (xgrammar)");
                }
            },
            None => None,
        };
        let stop_check = r
            .stop
            .map(|s| stream::StopCheck { ptr: s.ctx, check: s.check });
        let cancel_check = Some(stream::CancelCheck {
            ptr: job as *mut c_void,
            check: Self::cancelled_hook,
        });
        let yield_check = if r.background && r.max_tokens == 0 {
            Some(stream::CancelCheck {
                ptr: job as *mut c_void,
                check: Self::yields_to_hook,
            })
        } else {
            None
        };
        let share_check = Some(stream::CancelCheck {
            ptr: job as *mut c_void,
            check: Self::others_wait_hook,
        });
        let spec = stream::Spec {
            id: "request",
            prompt: r.prompt,
            max_new: r.max_tokens,
            eos: r.eos,
            sampling: r.sampling,
            drafts: r.drafts,
            proposer: proposer_box,
            recall: recall_ptr,
            stop_check,
            cancel_check,
            yield_check,
            share_check,
            think_budget: r.think_budget,
            think_close: r.think_close,
            think_end: r.think_end.map(|t| t as i64).unwrap_or(-1),
            think_open: None,
            loop_guard: r.loop_guard,
            loop_windows: r.loop_windows,
            chunks: r.chunks,
            history_len: r.history_len,
            shared_prefixes: r.shared_prefixes,
            reuse,
            decide: r.decide,
            untaught: r.untaught,
            logprobs: r.logprobs,
            prompt_logprobs: r.prompt_logprobs,
            grammar: grammar_ptr,
            decode_spans: spans,
            images: r.images,
            key: r.cache_key,
            lane_images: r.lane_images,
        };
        let s = stream::Stream::init(spec);
        // SAFETY: `job` is live; replace its placeholder stream.
        unsafe {
            (*job).stream = s;
            (*job).started = true;
            (*job).fill_on.store(true, Ordering::Release); // status readers count the fill from here until the pass reports
        }
        let began = self.now_ns();
        unsafe { (*job).began = began };
        if r.max_tokens == 0 && self.info_.warm_turns {
            return self.warm_pass(job, began);
        }
        if lone::fits(h, job) {
            return lone::run(h, job, began, false);
        }
        if unsafe { (*self.core).fills() } {
            self.filling.push(job);
            return true;
        }
        if let Err(e) = unsafe { (*self.core).add_stream(&mut (*job).stream) } {
            if is_cancelled(e.as_ref()) {
                return self.cancel(job);
            }
            if is_lane_memory(e.as_ref()) {
                return self.requeue(job);
            }
            if is_context_full(e.as_ref()) {
                if unsafe { (*self.core).active_count() } > 0 {
                    return self.requeue_full(job);
                }
                let w = self.words(e.as_ref());
                return self.drop(job, &w);
            }
            let w = self.words(e.as_ref());
            return self.drop(job, &w);
        }
        self.prefilled(job, began);
        let now = self.now_ns();
        if now - began >= LONG_PASS_NS {
            let _g = self.mutex.lock();
            self.finish_until = Some(now + FINISH_NS);
        }
        if !self.info_.wave_admit {
            let _ = self.deliver(job);
        }
        true
    }

    /// The next filling job's next prompt chunk: the other streams' rounds run between chunks, not after the prompt.
    /// A pass that began waits out Info.fill_rounds of those rounds between two of its steps (none when none decodes).
    fn fill_one(&mut self) {
        if self.filling.is_empty() {
            return;
        }
        let at = fill::next(self);
        let job = self.filling[at];
        // SAFETY: `job` is a live filling job.
        if unsafe { (*job).fill_began }
            && self.fill_since < self.info_.fill_rounds
            && unsafe { (*self.core).active_count() } > 0
        {
            return;
        }
        self.fill_since = 0;
        let first = !unsafe { (*job).fill_began };
        unsafe { (*job).fill_began = true };
        let res = unsafe { (*self.core).fill_stream(&mut (*job).stream, first) };
        match res {
            Err(e) => {
                if is_cancelled(e.as_ref()) {
                    self.cancel(job);
                } else if is_lane_memory(e.as_ref()) {
                    fill::unfill(self as *mut LaneHost, job);
                    self.requeue(job);
                } else if is_context_full(e.as_ref()) {
                    // a pass the pool cannot place yet while other streams run waits for one of them
                    if first && unsafe { (*self.core).active_count() } > 0 {
                        fill::unfill(self as *mut LaneHost, job);
                        self.requeue_full(job);
                    } else {
                        let w = self.words(e.as_ref());
                        self.drop(job, &w);
                    }
                } else {
                    let w = self.words(e.as_ref());
                    self.drop(job, &w);
                }
            }
            Ok(done) => {
                if !done {
                    return;
                }
                self.filling.remove(at);
                let began = unsafe { (*job).began };
                self.prefilled(job, began);
                let _ = self.deliver(job);
            }
        }
    }

    /// A reply's grammar from the server's compiler (`Info.structures` engines get requests that carry one).
    fn constraint(
        &self,
        st: &api::Structure<'_>,
    ) -> Result<*mut grammar::Constraint, grammar::GrammarError> {
        let c = st.compiler.ok_or(grammar::GrammarError::GrammarSetup)?;
        let kind = match st.kind {
            api::StructureKind::Json => grammar::Kind::Json,
            api::StructureKind::JsonSchema => grammar::Kind::JsonSchema,
            api::StructureKind::Regex => grammar::Kind::Regex,
            api::StructureKind::Choice => grammar::Kind::Choice,
            api::StructureKind::Grammar => grammar::Kind::Grammar,
            api::StructureKind::StructuralTag => grammar::Kind::StructuralTag,
        };
        // SAFETY: the compiler pointer comes from the server and stays live for the request.
        let mut k = unsafe { (*c).constraint(kind, st.text.as_bytes(), st.after)? };
        if !st.ban.is_empty() {
            k.ban = st.ban.to_vec();
        }
        Ok(Box::into_raw(Box::new(k)))
    }

    /// Whether an admitted stream decodes within finish_left tokens of its max_tokens (the lock held).
    fn near_end(&self) -> bool {
        for &jp in &self.admitted {
            // SAFETY: admitted jobs are live until their `Finished` event.
            let job = unsafe { &*jp };
            if job.started && !job.stream.finished && job.stream.budget_left() <= FINISH_LEFT {
                return true;
            }
        }
        false
    }

    pub fn prefilled(&mut self, job: *mut Job, began: i64) {
        let done = self.now_ns();
        // SAFETY: `job` is a live Job owned by the engine thread.
        unsafe { (*job).fill_on.store(false, Ordering::Release) }; // the pass reported: status readers stop counting this fill
        {
            let _g = self.mutex.lock();
            // SAFETY: the request outlives the job.
            let r = unsafe { &*(*job).request };
            let cached = unsafe { (*job).stream.cached };
            if done > began {
                self.prefill_rate = (r.prompt.len() as f64 - cached as f64)
                    / ((done - began) as f64 / 1e9);
            }
            self.prefill_at = done;
            unsafe { (*job).prefilled = Some(done) };
        }
        let cached = unsafe { (*job).stream.cached };
        let prompt_len = unsafe {
            let r = &*(*job).request;
            r.prompt.len()
        };
        rows_host::prefilled(
            self as *mut LaneHost,
            prompt_len.saturating_sub(cached as usize),
            done - began,
        );
        Job::reported(job);
        if let Some(store) = self.cache {
            // SAFETY: the cache is owned by the engine thread.
            let kept = unsafe { (*store).counts.kept.saturating_sub((*job).kept0) };
            unsafe { (*store).report(prompt_len, cached, kept) };
        }
        Self::emit(job, api::Event::Prefilled(cached));
        if unsafe { (*job).stream.prompt_logprobs.is_some() } {
            let rows = unsafe { &(*job).stream.prompt_rows };
            Self::emit(job, api::Event::PromptLogprobs(rows.as_slice()));
        }
        recalls::prompted(self as *mut LaneHost, job);
    }

    /// A request's decoded prompt rows, for a backend that keeps their bits (`decoded_rows`); otherwise none.
    fn spans<'a>(&self, r: &'a api::Request<'_>) -> &'a [[u32; 2]] {
        if self.decoded_rows {
            r.decode_spans
        } else {
            &[]
        }
    }

    /// A request the prompt cache can key: a lane image's positions hold its placeholder, so its rows count only with
    /// a key that spells them (the server's, one word a position).
    fn keyed(r: &api::Request<'_>) -> bool {
        r.lane_images.is_empty() || r.cache_key.len() == r.prompt.len()
    }

    /// A prompt-only pass on a `warm_turns` engine: the backend prefills, the cache keeps its end (a mark, if keyed on)
    fn warm_pass(&mut self, job: *mut Job, began: i64) -> bool {
        // SAFETY: `job` is live and its stream owns the prompt pass.
        let prefill = unsafe { (*self.core).backend.prefill(&mut (*job).stream) };
        if let Err(e) = prefill {
            // a yield ends it like a cancel: what it prefilled is kept
            if !is_cancelled(e.as_ref()) && !is_yielded(e.as_ref()) {
                let w = self.words(e.as_ref());
                return self.drop(job, &w);
            }
            unsafe { (*self.core).backend.release(&mut (*job).stream) };
            return self.cancel(job);
        }
        self.prefilled(job, began);
        if let Some(store) = self.cache {
            // SAFETY: the request and stream are live; the cache is owned by the engine thread.
            let r = unsafe { &*(*job).request };
            if !r.untaught && unsafe { (*store).rules.lookahead == 0 } && Self::keyed(r) {
                let spans = self.spans(r);
                let stream_ptr =
                    unsafe { &mut (*job).stream as *mut stream::Stream as *mut c_void };
                unsafe {
                    let _ = (*store).keep_born(
                        r.cache_key(),
                        r.born_len(),
                        r.prompt.len() as u32,
                        Some(stream_ptr),
                        r.chunks,
                        spans,
                    );
                }
            }
        }
        unsafe { (*self.core).backend.release(&mut (*job).stream) };
        self.remove(job);
        self.finish(job, api::Reason::Length, "");
        true
    }

    /// A failure in words: the family's `explain`, else the error's Display text (the port's stand-in for Zig's
    /// `@errorName`; backends' `explain` callbacks match Display text).
    pub fn words(&self, e: &(dyn std::error::Error + 'static)) -> Cow<'static, str> {
        if let Some(x) = self.explain {
            if let Some(t) = (x.text)(x.ctx, e) {
                return Cow::Borrowed(t);
            }
        }
        Cow::Owned(e.to_string())
    }

    pub fn drop(&mut self, job: *mut Job, message: &str) -> bool {
        self.remove(job);
        // SAFETY: `job` is live until `finish` frees it.
        if unsafe { (*job).started } && !unsafe { (*job).stream.finished } {
            unsafe { (*self.core).discard(&mut (*job).stream) };
        }
        self.finish(job, api::Reason::Failed, message);
        true
    }

    /// A request whose prompt pass the backend's pool cannot hold while other streams run (`ContextFull`, before
    /// anything of it was placed) goes back to the queue's front and waits until one of them ends, as the Python
    /// lane's window waits, instead of failing, or a second at most (the backend may place it by then).
    fn requeue_full(&mut self, job: *mut Job) -> bool {
        // SAFETY: `job` is live and holds a stream in the engine core.
        unsafe { (*self.core).discard(&mut (*job).stream) };
        {
            let _g = self.mutex.lock();
            if let Some(i) = self.admitted.iter().position(|&j| j == job) {
                self.admitted.remove(i);
            }
            self.queued.insert(0, job);
            // SAFETY: the engine core is live on the engine thread.
            self.full_wait = Some(unsafe { (*self.core).active_count() });
            self.full_retry = self.now_ns() + FULL_RETRY_NS;
        }
        // SAFETY: `job` is live and off the lists before the teardown, as requeue does.
        unsafe {
            (*job).fill_on.store(false, Ordering::Release);
            Job::reported(job); // the entry it looked up goes back: its next admission looks it up again
            if let Some(g) = (*job).stream.grammar.take() {
                (*g).deinit();
                drop(Box::from_raw(g));
            }
            (*job).stream.deinit();
            (*job).proposer = None;
            (*job).corpus_proposer = None;
            recalls::release(job);
            (*job).started = false;
            (*job).fill_began = false;
            (*job).began = 0;
            (*job).prefilled = None;
            (*job).delivered = 0;
            (*job).prefill_sent = false;
            (*job).marks = Vec::new();
        }
        false
    }

    /// No memory for another lane yet: the job waits at the queue's head, and admission holds until a job ends.
    fn requeue(&mut self, job: *mut Job) -> bool {
        let mut waits = false;
        let others;
        {
            let _g = self.mutex.lock();
            if let Some(i) = self.admitted.iter().position(|&j| j == job) {
                self.admitted.remove(i);
            }
            others = self.admitted.len();
            if others > 0 {
                // with nothing else running no memory comes back: it would wait forever
                self.queued.insert(0, job);
                waits = true;
            }
        }
        if !waits {
            let message = if others > 0 { "out of memory" } else { ALONE_WORDS };
            self.finish(job, api::Reason::Failed, message);
            return true;
        }
        // SAFETY: `job` is live and off the lists before the teardown a status reader could have walked into.
        unsafe {
            (*job).fill_on.store(false, Ordering::Release);
            Job::reported(job);
            if let Some(g) = (*job).stream.grammar.take() {
                (*g).deinit(); // the next admission compiles its own
                drop(Box::from_raw(g));
            }
            (*job).stream.deinit();
            (*job).proposer = None;
            (*job).corpus_proposer = None;
            recalls::release(job);
            (*job).started = false;
            (*job).fill_began = false;
            (*job).entry = None; // looked up again at its next admission
            (*job).marks = Vec::new();
        }
        self.memory_lanes = Some(others);
        false
    }

    /// A job cancelled in its prompt pass, its lane already released.
    fn cancel(&mut self, job: *mut Job) -> bool {
        self.remove(job);
        self.finish(job, api::Reason::Cancelled, "");
        true
    }

    pub fn remove(&mut self, job: *mut Job) {
        fill::unfill(self as *mut LaneHost, job);
        let _g = self.mutex.lock();
        if let Some(i) = self.admitted.iter().position(|&j| j == job) {
            self.admitted.remove(i);
        }
    }
}

/// The engine thread: steps rounds while any stream lives, admits, fills, learns and writes on idle turns.
fn run(h: *mut LaneHost) {
    loop {
        ends::take_cancels(h);
        rows_host::answer(h);
        learn::refuse(h);
        // Wave admission: one batch at a time, admitted while the engine is idle; its prefills finish before the
        // first token is delivered, so the decode rounds do not stall behind another request's prompt pass.
        unsafe {
            (*h).admit_open = (*(*h).core).active_count() == 0;
        }
        // SAFETY: the engine thread owns the host's queue and admitted lists (mutations lock the mutex).
        while unsafe { (&mut *h).admit_one() } {}
        unsafe {
            (*h).admit_open = false;
        }
        unsafe { (&mut *h).fill_one() };
        status::note_live(h);
        // SAFETY: the engine thread locks the host mutex for shared-state reads.
        let g = unsafe { (*h).mutex.lock() };
        let closing = unsafe { (*h).closing };
        if closing {
            let left = unsafe { (*h).queued.len() + (*h).admitted.len() };
            drop(g);
            if unsafe { (*h).lesson_open } {
                if let Some(learner) = unsafe { (*h).learner } {
                    (learner.abort)(learner.ctx);
                }
                unsafe { (*h).lesson_open = false };
            }
            if left == 0 {
                rows_host::flush(h);
                ENGINE_ALIVE.store(false, Ordering::Release);
                return;
            }
            ends::close_all(h);
            continue;
        }
        let active = unsafe { (*(*h).core).active_count() };
        if active == 0 {
            if unsafe { !(*h).filling.is_empty() } {
                drop(g);
                continue;
            }
            if learn::ready(h) {
                drop(g);
                learn::step(h);
                continue;
            }
            if rows_host::ready(h) {
                drop(g);
                rows_host::step(h);
                continue;
            }
            let wait = unsafe {
                (*h).cancels.is_empty()
                    && ((*h).queued.is_empty()
                        || (*h).admitted.len() >= (*h).info_.lanes as usize)
            };
            if wait {
                let (g2, _) = unsafe { (*h).wake.wait_timeout(g, Duration::from_millis(100)) };
                drop(g2);
            } else {
                drop(g);
            }
            continue;
        }
        drop(g);
        if let Err(e) = unsafe { (*(*h).core).step() } {
            let message = e.to_string(); // Zig's @errorName(e): the Display text of the backend error
            ends::fail_all(h, &message);
            continue;
        }
        unsafe {
            (*h).fill_since = (*h).fill_since.saturating_add(1);
        }
        let mut i: usize = 0;
        loop {
            let len = unsafe { (*h).admitted.len() };
            if i >= len {
                break;
            }
            let job = unsafe { (&(*h).admitted)[i] };
            if unsafe { (&mut *h).deliver(job) } {
                continue; // it left the list: the next job slid into slot i
            }
            i += 1;
        }
        lone::reclaim(h);
    }
}

/// A stream's head chains by depth as a reply's stats carry them (a depth past the API's counts adds to its last).
fn depths_of(s: &stream::Stream) -> [api::DraftDepth; api::draft_depths] {
    let mut out = [api::DraftDepth::default(); api::draft_depths];
    for (j, d) in s.depths.iter().enumerate() {
        let o = &mut out[j.min(out.len() - 1)];
        o.drafted += d.drafted;
        o.reached += d.reached;
        o.kept += d.kept;
    }
    out
}

fn stop_is(e: &(dyn std::error::Error + 'static), want: tf_lanes::backend::Stop) -> bool {
    tf_lanes::backend::stop_of(e) == Some(want)
}

fn is_cancelled(e: &(dyn std::error::Error + 'static)) -> bool {
    stop_is(e, tf_lanes::backend::Stop::Cancelled)
}

fn is_yielded(e: &(dyn std::error::Error + 'static)) -> bool {
    stop_is(e, tf_lanes::backend::Stop::Yielded)
}

fn is_context_full(e: &(dyn std::error::Error + 'static)) -> bool {
    stop_is(e, tf_lanes::backend::Stop::ContextFull)
}

fn is_lane_memory(e: &(dyn std::error::Error + 'static)) -> bool {
    stop_is(e, tf_lanes::backend::Stop::LaneMemory)
}

static VTABLE: api::VTable = api::VTable {
    info: LaneHost::info_fn,
    submit: LaneHost::submit_fn,
    cancel: LaneHost::cancel_fn,
    status: status::read,
    stats: status::stats,
    memory: LaneHost::memory_fn,
    keepalive: Some(LaneHost::keepalive_fn),
    score: None,
    decide: None,
    learn: Some(learn::submit),
    recall: Some(recalls::attach),
    imprint: Some(rows_host::ask),
    drain: Some(rows_host::drain),
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::Mutex as StdMutex;

    use tf_lanes::backend::{
        Alternative, Backend, BackendResult, DraftRequest, Features, Feed, Verified, Window,
    };
    use tf_lanes::config::{Config, Cost, Model};
    use tf_lanes::fake::{Fake, FixedClock};
    use tf_lanes::logprob::Row as LogprobRow;

    fn config() -> Config {
        let mut costs = Vec::new();
        for w in 1..=16u32 {
            costs.push(Cost {
                width: w,
                ms: 5.0 + 0.8 * w as f64,
            });
        }
        Config::init(
            Model {
                exact_width: 16,
                gpu_tokens: true,
                mtp: true,
                speculate: true,
                speculate_early: false,
                drafts: 4,
                window_costs: costs,
                mtp_step_ms: 0.5,
                hidden_rows: true,
                batch_rows: 32,
                max_streams: 8,
                draft_streams: true,
                ..Default::default()
            },
            16,
            15,
        )
        .expect("test config")
    }

    fn info(lanes: u32) -> api::Info {
        api::Info {
            lanes,
            ..Default::default()
        }
    }

    fn config8() -> Config {
        Config::init(
            Model {
                exact_width: 8,
                gpu_tokens: true,
                hidden_rows: true,
                ..Default::default()
            },
            8,
            7,
        )
        .expect("config8")
    }

    fn config8_plain() -> Config {
        Config::init(
            Model {
                exact_width: 8,
                hidden_rows: true,
                ..Default::default()
            },
            8,
            7,
        )
        .expect("config8_plain")
    }

    fn shared_fake(fake: Fake) -> (SharedFake, SharedFake) {
        let shared = SharedFake(Arc::new(StdMutex::new(fake)));
        (shared.clone(), shared)
    }

    /// A `Fake` shared between the lane engine and the test (and a lone driver), so tests can change its knobs
    /// while the host thread runs (the Zig tests hold one `Fake` value whose vtable both sides share).
    #[derive(Clone)]
    struct SharedFake(Arc<StdMutex<Fake>>);

    impl SharedFake {
        fn lock(&self) -> std::sync::MutexGuard<'_, Fake> {
            self.0.lock().unwrap_or_else(|e| e.into_inner())
        }
    }

    impl Backend for SharedFake {
        fn prefill(&mut self, s: &mut stream::Stream) -> BackendResult<()> {
            self.lock().prefill(s)
        }
        fn prefill_step(&mut self, s: &mut stream::Stream) -> BackendResult<bool> {
            self.lock().prefill_step(s)
        }
        fn has_prefill_step(&self) -> bool {
            self.lock().has_prefill_step()
        }
        fn prefill_one(&self) -> bool {
            self.lock().prefill_one()
        }
        fn reports_fill(&self) -> bool {
            self.lock().reports_fill()
        }
        fn first(&mut self, s: &mut stream::Stream, position: u64) -> BackendResult<u64> {
            self.lock().first(s, position)
        }
        fn first_masked(
            &mut self,
            s: &mut stream::Stream,
            position: u64,
            mask: &[u32],
        ) -> BackendResult<u64> {
            self.lock().first_masked(s, position, mask)
        }
        fn queue(
            &mut self,
            s: &mut stream::Stream,
            feed: Feed,
            position: u64,
        ) -> BackendResult<u64> {
            self.lock().queue(s, feed, position)
        }
        fn read(&mut self, handle: u64) -> BackendResult<u32> {
            self.lock().read(handle)
        }
        fn verify(
            &mut self,
            windows: &[Window<'_>],
            out: &mut [Verified<'_>],
        ) -> BackendResult<()> {
            self.lock().verify(windows, out)
        }
        fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> BackendResult<()> {
            self.lock().keep(windows, paths)
        }
        fn draft(&mut self, requests: &[DraftRequest<'_>]) -> BackendResult<()> {
            self.lock().draft(requests)
        }
        fn alternatives(
            &mut self,
            s: &stream::Stream,
            out: &mut [Alternative],
        ) -> BackendResult<usize> {
            self.lock().alternatives(s, out)
        }
        fn held(&mut self, s: &stream::Stream, out: &mut [u32]) -> BackendResult<()> {
            self.lock().held(s, out)
        }
        fn first_row(&mut self, s: &stream::Stream) -> BackendResult<LogprobRow> {
            self.lock().first_row(s)
        }
        fn has_features(&self) -> bool {
            self.lock().has_features()
        }
        fn features(
            &mut self,
            s: &stream::Stream,
            taps: &[u32],
            start: u64,
            count: u32,
        ) -> BackendResult<Features> {
            self.lock().features(s, taps, start, count)
        }
        fn release(&mut self, s: &mut stream::Stream) {
            self.lock().release(s)
        }
    }

    struct MemCounts {
        resets: u32,
    }

    fn mem_read(ctx: Option<*mut c_void>, reset_peak: bool) -> Option<api::Memory> {
        let p = ctx?;
        let c = unsafe { &mut *(p as *mut MemCounts) };
        if reset_peak {
            c.resets += 1;
        }
        Some(api::Memory {
            active: 5,
            peak: if reset_peak { 5 } else { 9 },
            ..Default::default()
        })
    }

    fn explain_sampling(
        _ctx: Option<*mut c_void>,
        err: &dyn std::error::Error,
    ) -> Option<&'static str> {
        if err.to_string() == "sampling refused" {
            Some("send temperature 0")
        } else {
            None
        }
    }

    #[derive(Default)]
    struct FakeLearner {
        sink: Option<api::LearnSink>,
        steps: u32,
        total: u32,
        examples: usize,
    }

    impl FakeLearner {
        fn new() -> FakeLearner {
            FakeLearner {
                total: 3,
                ..Default::default()
            }
        }
    }

    fn fake_learner_begin(
        ctx: *mut c_void,
        request: *const api::LearnRequest,
        sink: api::LearnSink,
    ) -> Result<(), tf_lanes::backend::BoxError> {
        let l = unsafe { &mut *(ctx as *mut FakeLearner) };
        let total = l.total;
        let examples = unsafe { &*request }.train.len();
        l.sink = Some(sink);
        l.total = total;
        l.steps = 0;
        l.examples = examples;
        Ok(())
    }

    fn fake_learner_step(ctx: *mut c_void) -> api::Step {
        let l = unsafe { &mut *(ctx as *mut FakeLearner) };
        l.steps += 1;
        if l.steps < l.total {
            return api::Step {
                done: false,
                changed: false,
                stale: false,
            };
        }
        if let Some(sink) = l.sink {
            let learned = api::LearnEvent::Learned {
                recalled: true,
                steps: l.steps,
                loss: 0.5,
                neurons: Vec::new(),
            };
            (sink.event)(sink.ctx, &learned);
            let done = api::LearnEvent::Done {
                message: String::new(),
            };
            (sink.event)(sink.ctx, &done);
        }
        api::Step {
            done: true,
            changed: true,
            stale: false,
        }
    }

    fn fake_learner_abort(ctx: *mut c_void) {
        let l = unsafe { &mut *(ctx as *mut FakeLearner) };
        if let Some(sink) = l.sink {
            let done = api::LearnEvent::Done {
                message: "aborted".to_string(),
            };
            (sink.event)(sink.ctx, &done);
        }
    }

    struct LearnState {
        tags: Vec<&'static str>,
        steps: u32,
        done: bool,
    }

    struct LearnBox {
        state: StdMutex<LearnState>,
        cond: Condvar,
    }

    impl LearnBox {
        fn new() -> Arc<LearnBox> {
            Arc::new(LearnBox {
                state: StdMutex::new(LearnState {
                    tags: Vec::new(),
                    steps: 0,
                    done: false,
                }),
                cond: Condvar::new(),
            })
        }

        fn sink(self: &Arc<Self>) -> api::LearnSink {
            api::LearnSink {
                ctx: Arc::as_ptr(self) as *mut c_void,
                event: learn_box_event,
            }
        }

        fn wait(self: &Arc<Self>, timeout: Duration) {
            let deadline = Instant::now() + timeout;
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            while !g.done {
                let now = Instant::now();
                assert!(now < deadline, "timeout waiting for learn done");
                let (g2, _) = self
                    .cond
                    .wait_timeout(g, deadline - now)
                    .unwrap_or_else(|e| e.into_inner());
                g = g2;
            }
        }

        fn tags(self: &Arc<Self>) -> Vec<&'static str> {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .tags
                .clone()
        }

        fn steps(self: &Arc<Self>) -> u32 {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .steps
        }
    }

    fn learn_box_event(ctx: *mut c_void, event: *const api::LearnEvent) {
        let b = unsafe { &*(ctx as *const LearnBox) };
        let event = unsafe { &*event };
        let mut g = b.state.lock().unwrap_or_else(|e| e.into_inner());
        match event {
            api::LearnEvent::Learned { steps, .. } => {
                g.tags.push("learned");
                g.steps = *steps;
            }
            api::LearnEvent::Progress(_) => g.tags.push("progress"),
            api::LearnEvent::Done { .. } => {
                g.tags.push("done");
                g.done = true;
            }
        }
        b.cond.notify_all();
    }

    struct CancelPrefill {
        engine: api::Engine,
        id: api::Id,
        at: usize,
    }

    fn cancel_prefill_call(ctx: *mut c_void, _s: &mut stream::Stream, chunk: usize) {
        let c = unsafe { &*(ctx as *const CancelPrefill) };
        if chunk == c.at {
            c.engine.cancel(c.id);
        }
    }

    struct Seen {
        history: u32,
        shared: [u32; 2],
    }

    fn seen_prefill(ctx: *mut c_void, s: &mut stream::Stream, _chunk: usize) {
        let seen = unsafe { &mut *(ctx as *mut Seen) };
        seen.history = s.history_len;
        let n = s.shared_prefixes.len().min(seen.shared.len());
        seen.shared[..n].copy_from_slice(&s.shared_prefixes[..n]);
    }

    struct Pool {
        room: std::sync::atomic::AtomicBool,
        asked: std::sync::atomic::AtomicU32,
    }

    fn pool_fits(ctx: *mut c_void, prompt: u32, max_tokens: u32) -> bool {
        let p = unsafe { &*(ctx as *const Pool) };
        p.asked.store(prompt + max_tokens, Ordering::Relaxed);
        p.room.load(Ordering::Relaxed)
    }

    const SHORT_PROMPT: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
    const LONG_PROMPT: [u32; 64] = [7; 64];

    fn pool_small_fits(_ctx: *mut c_void, prompt: u32, _max_tokens: u32) -> bool {
        prompt < 64
    }

    struct LoneDriver {
        be: SharedFake,
        opened: u32,
        resumed: u32,
    }

    impl LoneDriver {
        fn run(
            ctx: *mut c_void,
            s: *mut stream::Stream,
            hooks: api::LoneHooks,
        ) -> Result<bool, tf_lanes::backend::BoxError> {
            let l = unsafe { &mut *(ctx as *mut LoneDriver) };
            let s = unsafe { &mut *s };
            if !hooks.resumed {
                l.opened += 1;
                let _ = l.be.opening(s)?;
                (hooks.committed)(hooks.ctx);
                s.pending = s.context.last().copied();
                s.cache_len = s.prompt_len as u64; // as a backend's hand-over leaves it: the first token not yet fed
                return Ok(true);
            }
            l.resumed += 1;
            while !s.finished {
                let t = tf_lanes::fake::next(&s.context, None, s.context.len() as u64);
                let _ = s.commit(&[t], &[])?;
                (hooks.committed)(hooks.ctx);
            }
            l.be.release(s);
            Ok(false)
        }
    }

    struct LoneCancel {
        be: SharedFake,
    }

    impl LoneCancel {
        fn run(
            ctx: *mut c_void,
            s: *mut stream::Stream,
            _hooks: api::LoneHooks,
        ) -> Result<bool, tf_lanes::backend::BoxError> {
            let l = unsafe { &mut *(ctx as *mut LoneCancel) };
            let s = unsafe { &mut *s };
            let _ = l.be.opening(s)?;
            Ok(true)
        }
    }

    #[derive(Default)]
    struct Collected {
        tokens: Vec<u32>,
        prefilled: Option<u32>,
        finished: Vec<api::Reason>,
        messages: Vec<String>,
    }

    struct Collector {
        state: StdMutex<Collected>,
        cond: Condvar,
    }

    impl Collector {
        fn new() -> Arc<Collector> {
            Arc::new(Collector {
                state: StdMutex::new(Collected::default()),
                cond: Condvar::new(),
            })
        }

        fn sink(self: &Arc<Self>) -> api::Sink {
            api::Sink {
                ctx: Arc::as_ptr(self) as *mut c_void,
                event: collect_event,
            }
        }

        fn wait_finished(self: &Arc<Self>, n: usize, timeout: Duration) -> Collected {
            let deadline = Instant::now() + timeout;
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if g.finished.len() >= n {
                    return Collected {
                        tokens: g.tokens.clone(),
                        prefilled: g.prefilled,
                        finished: g.finished.clone(),
                        messages: g.messages.clone(),
                    };
                }
                let now = Instant::now();
                assert!(
                    now < deadline,
                    "timeout waiting for {} finished events (got {})",
                    n,
                    g.finished.len()
                );
                let (g2, _) = self
                    .cond
                    .wait_timeout(g, deadline - now)
                    .unwrap_or_else(|e| e.into_inner());
                g = g2;
            }
        }

        fn snapshot(self: &Arc<Self>) -> Collected {
            let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            Collected {
                tokens: g.tokens.clone(),
                prefilled: g.prefilled,
                finished: g.finished.clone(),
                messages: g.messages.clone(),
            }
        }

        fn wait_reason(self: &Arc<Self>, timeout: Duration) -> api::Reason {
            let got = self.wait_finished(1, timeout);
            got.finished[0]
        }

        fn starts_within(self: &Arc<Self>, timeout: Duration) -> bool {
            let deadline = Instant::now() + timeout;
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if !g.tokens.is_empty() {
                    return true;
                }
                let now = Instant::now();
                if now >= deadline {
                    return false;
                }
                let (g2, _) = self
                    .cond
                    .wait_timeout(g, deadline - now)
                    .unwrap_or_else(|e| e.into_inner());
                g = g2;
            }
        }

        fn tokens_len(self: &Arc<Self>) -> usize {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .tokens
                .len()
        }

        fn message(self: &Arc<Self>) -> String {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .messages
                .last()
                .cloned()
                .unwrap_or_default()
        }
    }

    fn collect_event(_ctx: *mut c_void, _id: api::Id, event: *const api::Event<'_>) {
        // SAFETY: `ctx` is the live `Collector` behind the Arc the test keeps until the host stops.
        let c = unsafe { &*(_ctx as *const Collector) };
        let event = unsafe { &*event };
        let mut g = c.state.lock().unwrap_or_else(|e| e.into_inner());
        match event {
            api::Event::Prefilled(n) => g.prefilled = Some(*n),
            api::Event::Tokens(toks) => g.tokens.extend_from_slice(toks),
            api::Event::Finished {
                reason, message, ..
            } => {
                g.finished.push(*reason);
                g.messages.push((*message).to_string());
            }
            api::Event::Logprobs(_) | api::Event::PromptLogprobs(_) => {}
        }
        c.cond.notify_all();
    }

    fn noop_event(_ctx: *mut c_void, _id: api::Id, _event: *const api::Event<'_>) {}

    fn noop_sink() -> api::Sink {
        api::Sink {
            ctx: std::ptr::null_mut(),
            event: noop_event,
        }
    }

    fn boxed_job(
        host: *mut LaneHost,
        id: api::Id,
        request: *const api::Request<'static>,
        sink: api::Sink,
    ) -> *mut Job {
        Box::into_raw(Box::new(Job::new(host, id, request, sink)))
    }

    fn wait_status(
        eng: api::Engine,
        deadline: Duration,
        mut pred: impl FnMut(&api::Status) -> bool,
    ) -> api::Status {
        let until = Instant::now() + deadline;
        let mut status = api::Status::default();
        let mut buf = [0u32; 16];
        loop {
            eng.status(&mut status, &mut buf);
            if pred(&status) {
                return status;
            }
            assert!(Instant::now() < until, "status condition not met: {status:?}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn submit_round_loop_delivers_tokens_and_finished() {
        let cfg = config();
        let mut engine = engine::Engine::init(
            &cfg,
            Box::new(Fake::new()),
            Box::new(FixedClock::default()),
        );
        let mut host = LaneHost::init(&mut engine, info(1));
        host.start().unwrap();
        let eng = host.engine();
        let collector = Collector::new();
        let prompt = [3u32, 1, 4, 1, 5];
        let request = api::Request {
            prompt: &prompt,
            max_tokens: 4,
            eos: &[],
            drafts: false,
            ..Default::default()
        };
        eng.submit(1, &request, collector.sink()).expect("submit");
        let got = collector.wait_finished(1, Duration::from_secs(5));
        assert_eq!(got.tokens.len(), 4);
        assert_eq!(got.finished, vec![api::Reason::Length]);
        assert_eq!(got.prefilled, Some(0));
        host.stop();
    }

    #[test]
    fn cancels_queued_and_admitted_jobs() {
        let cfg = config();
        let mut engine = engine::Engine::init(
            &cfg,
            Box::new(Fake::new()),
            Box::new(FixedClock::default()),
        );
        let mut host = LaneHost::init(&mut engine, info(1));
        host.start().unwrap();
        let eng = host.engine();
        let c_long = Collector::new();
        let c_queued = Collector::new();
        let prompt = [3u32, 1, 4];
        let long = api::Request {
            prompt: &prompt,
            max_tokens: 1_000_000,
            eos: &[],
            drafts: false,
            ..Default::default()
        };
        let queued = api::Request {
            prompt: &prompt,
            max_tokens: 1_000_000,
            eos: &[],
            drafts: false,
            ..Default::default()
        };
        eng.submit(1, &long, c_long.sink()).expect("submit long");
        wait_status(eng, Duration::from_secs(5), |s| {
            s.running == 1 && s.streams == 1
        });
        eng.submit(2, &queued, c_queued.sink()).expect("submit queued");
        wait_status(eng, Duration::from_secs(5), |s| s.waiting == 1);
        eng.cancel(2);
        let q = c_queued.wait_finished(1, Duration::from_secs(5));
        assert_eq!(q.finished, vec![api::Reason::Cancelled]);
        eng.cancel(1);
        let l = c_long.wait_finished(1, Duration::from_secs(5));
        assert_eq!(l.finished, vec![api::Reason::Cancelled]);
        host.stop();
    }

    #[test]
    fn status_counts_running_waiting_and_streams() {
        let cfg = config();
        let mut engine = engine::Engine::init(
            &cfg,
            Box::new(Fake::new()),
            Box::new(FixedClock::default()),
        );
        let mut host = LaneHost::init(&mut engine, info(1));
        let eng = host.engine();
        let c1 = Collector::new();
        let c2 = Collector::new();
        let prompt = [1u32, 2, 3];
        let r1 = api::Request {
            prompt: &prompt,
            max_tokens: 1_000_000,
            eos: &[],
            drafts: false,
            ..Default::default()
        };
        let r2 = api::Request {
            prompt: &prompt,
            max_tokens: 1_000_000,
            eos: &[],
            drafts: false,
            ..Default::default()
        };
        eng.submit(1, &r1, c1.sink()).expect("submit 1");
        eng.submit(2, &r2, c2.sink()).expect("submit 2");
        let mut status = api::Status::default();
        let mut buf = [0u32; 4];
        eng.status(&mut status, &mut buf);
        assert_eq!(status.waiting, 2);
        assert_eq!(status.running, 0);
        assert_eq!(status.streams, 0);
        host.start().unwrap();
        let status = wait_status(eng, Duration::from_secs(5), |s| {
            s.running == 1 && s.waiting == 1 && s.streams == 1
        });
        assert_eq!(status.running, 1);
        assert_eq!(status.waiting, 1);
        assert_eq!(status.streams, 1);
        assert_eq!(status.generation_tokens, 0.max(status.generation_tokens));
        host.stop();
        let _ = c1.wait_finished(1, Duration::from_secs(5));
        let _ = c2.wait_finished(1, Duration::from_secs(5));
    }

    #[test]
    fn fill_next_prefers_foreground_then_shortest_prompt() {
        let cfg = config();
        let mut engine = engine::Engine::init(
            &cfg,
            Box::new(Fake::new()),
            Box::new(FixedClock::default()),
        );
        let mut host = LaneHost::init(&mut engine, info(2));
        let h = &mut host as *mut LaneHost;
        let bg_req = Box::new(api::Request::<'static> {
            background: true,
            ..Default::default()
        });
        let fg_long = Box::new(api::Request::<'static> {
            background: false,
            ..Default::default()
        });
        let fg_short = Box::new(api::Request::<'static> {
            background: false,
            ..Default::default()
        });
        let j_bg = boxed_job(h, 1, &*bg_req as *const _, noop_sink());
        let j_fg_long = boxed_job(h, 2, &*fg_long as *const _, noop_sink());
        let j_fg_short = boxed_job(h, 3, &*fg_short as *const _, noop_sink());
        unsafe {
            (*j_bg).stream.prompt_len = 100;
            (*j_bg).stream.cached = 0;
            (*j_fg_long).stream.prompt_len = 50;
            (*j_fg_long).stream.cached = 0;
            (*j_fg_short).stream.prompt_len = 10;
            (*j_fg_short).stream.cached = 4;
        }
        host.filling.push(j_bg);
        host.filling.push(j_fg_long);
        host.filling.push(j_fg_short);
        assert_eq!(fill::next(&host), 2);

        // a background short prompt never beats a foreground long one
        host.filling.clear();
        let bg2_req = Box::new(api::Request::<'static> {
            background: true,
            ..Default::default()
        });
        let j_bg2 = boxed_job(h, 4, &*bg2_req as *const _, noop_sink());
        unsafe {
            (*j_bg2).stream.prompt_len = 1;
            (*j_bg2).stream.cached = 0;
        }
        host.filling.push(j_bg2);
        host.filling.push(j_fg_long);
        assert_eq!(fill::next(&host), 1);
        host.filling.clear();
        unsafe {
            drop(Box::from_raw(j_bg));
            drop(Box::from_raw(j_fg_long));
            drop(Box::from_raw(j_fg_short));
            drop(Box::from_raw(j_bg2));
        }
    }

    static ADMIT_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(8);

    fn fits_prompt_limit(_ctx: *mut c_void, prompt: u32, _max_tokens: u32) -> bool {
        prompt <= ADMIT_LIMIT.load(Ordering::Relaxed)
    }

    #[test]
    fn admit_pick_lets_fitting_requests_bypass_a_blocked_head() {
        let cfg = config();
        let mut engine = engine::Engine::init(
            &cfg,
            Box::new(Fake::new()),
            Box::new(FixedClock::default()),
        );
        // one live stream so active_count() > 0
        let mut live = stream::Stream::init(stream::Spec {
            id: "live",
            prompt: &[1u32, 2, 3],
            max_new: 10,
            eos: &[],
            ..Default::default()
        });
        engine.add_stream(&mut live).expect("add live stream");
        let mut host = LaneHost::init(&mut engine, info(2));
        host.info_.admit = Some(api::Admit {
            ctx: std::ptr::null_mut(),
            fits: fits_prompt_limit,
        });
        static LONG: [u32; 20] = [0; 20];
        static SHORT: [u32; 5] = [0; 5];
        let head_req = Box::new(api::Request::<'static> {
            prompt: &LONG,
            max_tokens: 4,
            ..Default::default()
        });
        let behind_req = Box::new(api::Request::<'static> {
            prompt: &SHORT,
            max_tokens: 4,
            ..Default::default()
        });
        let admitted_req = Box::new(api::Request::<'static> {
            prompt: &SHORT,
            max_tokens: 4,
            ..Default::default()
        });
        let h = &mut host as *mut LaneHost;
        let head = boxed_job(h, 1, &*head_req as *const _, noop_sink());
        let behind = boxed_job(h, 2, &*behind_req as *const _, noop_sink());
        let admitted = boxed_job(h, 3, &*admitted_req as *const _, noop_sink());
        unsafe { (*admitted).seq = 0 };
        host.admissions = 1;
        host.queued.push(head);
        host.queued.push(behind);
        host.admitted.push(admitted);
        // the head does not fit, but an older admitted stream runs: the fitting request behind goes first
        assert_eq!(admit::pick(&host), Some(1));
        // the head fits when the pool has room: it goes first
        ADMIT_LIMIT.store(100, Ordering::Relaxed);
        assert_eq!(admit::pick(&host), Some(0));
        // head blocked and no admitted stream predates its wait: hold
        ADMIT_LIMIT.store(8, Ordering::Relaxed);
        host.admitted.clear();
        host.queued.clear();
        host.queued.push(head);
        assert_eq!(admit::pick(&host), None);
        unsafe {
            drop(Box::from_raw(head));
            drop(Box::from_raw(behind));
            drop(Box::from_raw(admitted));
        }
    }

    #[test]
    fn memory_counts_and_none_without_source() {
        let cfg = Config::init(Model::default(), 1, 0).expect("min config");
        let (be, _fake) = shared_fake(Fake::new());
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(&mut engine, info(1));
        assert!(host.engine().memory(false).is_none());
        let mut counts = MemCounts { resets: 0 };
        host.memory = Some(api::MemorySource {
            ctx: Some(&mut counts as *mut MemCounts as *mut c_void),
            read: mem_read,
        });
        assert_eq!(host.engine().memory(false).map(|m| m.peak), Some(9));
        assert_eq!(host.engine().memory(true).map(|m| m.peak), Some(5));
        assert_eq!(counts.resets, 1);
    }

    #[test]
    fn refused_request_fails_alone_in_backends_words() {
        let cfg = config8();
        let (be, fake) = shared_fake(Fake::new());
        fake.lock().refuse_sampled = true;
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(&mut engine, info(2));
        host.explain = Some(api::Explain {
            ctx: None,
            text: explain_sampling,
        });
        host.start().unwrap();
        let eng = host.engine();
        let plain = Collector::new();
        let sampled = Collector::new();
        let prompt = [2u32, 7, 1, 8];
        let greedy = api::Request {
            prompt: &prompt,
            max_tokens: 64,
            eos: &[],
            ..Default::default()
        };
        let keyed = api::Request {
            prompt: &prompt,
            max_tokens: 64,
            eos: &[],
            sampling: Some(api::Sampling {
                seed: 3,
                temperature: 0.7,
                top_k: 5,
                ..api::Sampling::new(3)
            }),
            ..Default::default()
        };
        eng.submit(1, &greedy, plain.sink()).expect("submit greedy");
        eng.submit(2, &keyed, sampled.sink()).expect("submit sampled");
        assert_eq!(
            sampled.wait_reason(Duration::from_secs(5)),
            api::Reason::Failed
        );
        assert_eq!(sampled.message(), "send temperature 0");
        assert_eq!(
            plain.wait_reason(Duration::from_secs(5)),
            api::Reason::Length
        );
        assert_eq!(plain.tokens_len(), 64);
        host.stop();
    }

    #[test]
    fn waits_for_memory_whole_and_stepped() {
        waits_for_memory(false);
        waits_for_memory(true);
    }

    fn waits_for_memory(stepped: bool) {
        let cfg = config8();
        let initial = if stepped {
            Fake::new().stepped()
        } else {
            Fake::new()
        };
        let (be, fake) = shared_fake(initial);
        {
            let mut f = fake.lock();
            f.memory_lanes = Some(1);
            if stepped {
                f.prefill_chunks = 3;
            }
        }
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(&mut engine, info(2));
        host.start().unwrap();
        let eng = host.engine();
        let first = Collector::new();
        let second = Collector::new();
        let prompt = [2u32, 7, 1, 8];
        let request = api::Request {
            prompt: &prompt,
            max_tokens: 48,
            eos: &[],
            ..Default::default()
        };
        eng.submit(1, &request, first.sink()).expect("submit 1");
        eng.submit(2, &request, second.sink()).expect("submit 2");
        assert_eq!(
            first.wait_reason(Duration::from_secs(5)),
            api::Reason::Length
        );
        assert_eq!(
            second.wait_reason(Duration::from_secs(5)),
            api::Reason::Length
        );
        assert_eq!(second.tokens_len(), 48);
        host.stop();
    }

    #[test]
    fn serves_core_tokens_in_order_and_cancels_between_rounds() {
        let cfg = config8();
        let (be, fake) = shared_fake(Fake::new());
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(&mut engine, info(2));
        host.start().unwrap();
        let eng = host.engine();
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let request = api::Request {
            prompt: &prompt,
            max_tokens: 24,
            eos: &[],
            ..Default::default()
        };
        let boxed = Collector::new();
        eng.submit(1, &request, boxed.sink()).expect("submit");
        assert_eq!(
            boxed.wait_reason(Duration::from_secs(5)),
            api::Reason::Length
        );
        let got = boxed.snapshot();
        let mut history: Vec<u32> = prompt.to_vec();
        for &t in &got.tokens {
            assert_eq!(tf_lanes::fake::next(&history, None, history.len() as u64), t);
            history.push(t);
        }
        assert_eq!(got.tokens.len(), 24);

        let gone = Collector::new();
        let long = api::Request {
            prompt: &prompt,
            max_tokens: 100000,
            eos: &[],
            ..Default::default()
        };
        eng.submit(2, &long, gone.sink()).expect("submit long");
        eng.cancel(2);
        assert_eq!(
            gone.wait_reason(Duration::from_secs(5)),
            api::Reason::Cancelled
        );

        let chunked_prompt = [8u32, 6, 7, 5, 3, 0, 9, 2, 1, 4];
        let chunked_request = api::Request {
            prompt: &chunked_prompt,
            max_tokens: 1,
            eos: &[],
            ..Default::default()
        };
        let chunked = Collector::new();
        let mut prefill_cancel = CancelPrefill {
            engine: eng,
            id: 3,
            at: 2,
        };
        {
            let mut f = fake.lock();
            f.prefill_chunks = 10;
            f.prefill_count = 0;
            f.prefill_hook = Some(cancel_prefill_call);
            f.prefill_hook_ctx = &mut prefill_cancel as *mut CancelPrefill as *mut c_void;
        }
        eng.submit(3, &chunked_request, chunked.sink())
            .expect("submit chunked");
        assert_eq!(
            chunked.wait_reason(Duration::from_secs(5)),
            api::Reason::Cancelled
        );
        assert!(fake.lock().prefill_count <= 3);
        assert!(fake.lock().lanes.is_empty());

        // the lone driver's prompt pass (Backend.opening), cancelled the same way
        let lone_be = fake.clone();
        let mut lone_driver = LoneCancel { be: lone_be };
        host.lone = Some(api::Lone {
            ctx: &mut lone_driver as *mut LoneCancel as *mut c_void,
            sampled: false,
            logprobs: false,
            structures: false,
            min_budget: 0,
            resumes: false,
            run: LoneCancel::run,
        });
        let mut prefill_cancel_lone = CancelPrefill {
            engine: eng,
            id: 4,
            at: 2,
        };
        {
            let mut f = fake.lock();
            f.prefill_count = 0;
            f.prefill_hook_ctx =
                &mut prefill_cancel_lone as *mut CancelPrefill as *mut c_void;
        }
        let lone_box = Collector::new();
        eng.submit(4, &chunked_request, lone_box.sink())
            .expect("submit lone");
        assert_eq!(
            lone_box.wait_reason(Duration::from_secs(5)),
            api::Reason::Cancelled
        );
        assert!(fake.lock().prefill_count <= 3);
        assert!(fake.lock().lanes.is_empty());
        host.stop();
    }

    #[test]
    fn learn_steps_while_idle_and_bare_host_refuses() {
        let cfg = config8();
        let (be, _fake) = shared_fake(Fake::new());
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let learn = api::LearnRequest {
            train: vec![api::Example {
                ids: vec![1, 2, 3],
                start: 2,
                decide: 0,
                ..Default::default()
            }],
            ..Default::default()
        };
        let refused = LearnBox::new();
        let mut bare = LaneHost::init(&mut engine, info(1));
        assert_eq!(
            bare.engine().learn(&learn, refused.sink()),
            Err(api::LearnError::Unsupported)
        );
        let mut host = LaneHost::init(&mut engine, info(2));
        let mut fake_learner = FakeLearner::new();
        host.learner = Some(api::Learner {
            ctx: &mut fake_learner as *mut FakeLearner as *mut c_void,
            begin: fake_learner_begin,
            step: fake_learner_step,
            abort: fake_learner_abort,
        });
        host.start().unwrap();
        let box1 = LearnBox::new();
        host.engine().learn(&learn, box1.sink()).expect("learn");
        box1.wait(Duration::from_secs(5));
        assert_eq!(box1.tags(), vec!["learned", "done"]);
        assert_eq!(box1.steps(), 3);
        assert_eq!(fake_learner.examples, 1);

        let replies = Collector::new();
        let prompt = [3u32, 1, 4, 1, 5];
        let request = api::Request {
            prompt: &prompt,
            max_tokens: 8,
            eos: &[],
            ..Default::default()
        };
        let box2 = LearnBox::new();
        host.engine().learn(&learn, box2.sink()).expect("learn 2");
        host.engine()
            .submit(9, &request, replies.sink())
            .expect("submit");
        box2.wait(Duration::from_secs(5));
        assert_eq!(
            replies.wait_reason(Duration::from_secs(5)),
            api::Reason::Length
        );
        host.stop();
    }

    #[test]
    fn fills_prompts_chunk_a_round_and_cancels_between_chunks() {
        let cfg = config8();
        let (be, fake) = shared_fake(Fake::new().stepped());
        fake.lock().prefill_chunks = 4;
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(&mut engine, info(2));
        host.start().unwrap();
        let eng = host.engine();
        let p1 = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let p2 = [2u32, 7, 1, 8, 2, 8];
        let prompts: [&[u32]; 2] = [&p1[..], &p2[..]];
        let requests: Vec<api::Request<'_>> = prompts
            .iter()
            .map(|p| api::Request {
                prompt: *p,
                max_tokens: 24,
                eos: &[],
                ..Default::default()
            })
            .collect();
        let boxes = [Collector::new(), Collector::new()];
        for (i, (req, b)) in requests.iter().zip(boxes.iter()).enumerate() {
            eng.submit((i + 1) as u64, req, b.sink()).expect("submit");
        }
        for (prompt, b) in prompts.iter().zip(boxes.iter()) {
            assert_eq!(
                b.wait_reason(Duration::from_secs(5)),
                api::Reason::Length
            );
            let got = b.snapshot();
            let mut history: Vec<u32> = prompt.to_vec();
            for &t in &got.tokens {
                assert_eq!(tf_lanes::fake::next(&history, None, history.len() as u64), t);
                history.push(t);
            }
            assert_eq!(got.tokens.len(), 24);
        }
        assert_eq!(fake.lock().prefill_count, 8);

        let mut prefill_cancel = CancelPrefill {
            engine: eng,
            id: 3,
            at: 1,
        };
        {
            let mut f = fake.lock();
            f.prefill_chunks = 10;
            f.prefill_count = 0;
            f.prefill_hook = Some(cancel_prefill_call);
            f.prefill_hook_ctx = &mut prefill_cancel as *mut CancelPrefill as *mut c_void;
        }
        let chunked = Collector::new();
        eng.submit(3, &requests[0], chunked.sink())
            .expect("submit 3");
        assert_eq!(
            chunked.wait_reason(Duration::from_secs(5)),
            api::Reason::Cancelled
        );
        assert_eq!(chunked.tokens_len(), 0);
        assert!(fake.lock().prefill_count <= 3);
        assert!(fake.lock().lanes.is_empty());
        host.stop();
    }

    #[test]
    fn hands_history_and_shared_prefixes_to_stream() {
        let cfg = config8();
        let (be, fake) = shared_fake(Fake::new());
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(&mut engine, info(1));
        host.start().unwrap();
        let mut seen = Seen {
            history: 0,
            shared: [0, 0],
        };
        {
            let mut f = fake.lock();
            f.prefill_hook = Some(seen_prefill);
            f.prefill_hook_ctx = &mut seen as *mut Seen as *mut c_void;
        }
        let collector = Collector::new();
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let shared = [2u32, 4];
        let request = api::Request {
            prompt: &prompt,
            max_tokens: 2,
            eos: &[],
            history_len: 6,
            shared_prefixes: &shared,
            ..Default::default()
        };
        host.engine()
            .submit(1, &request, collector.sink())
            .expect("submit");
        assert_eq!(
            collector.wait_reason(Duration::from_secs(5)),
            api::Reason::Length
        );
        assert_eq!(seen.history, 6);
        assert_eq!(seen.shared, shared);
        host.stop();
    }

    #[test]
    fn shared_cache_pool_waits_in_order_until_stream_leaves() {
        let cfg = config8();
        let (be, _fake) = shared_fake(Fake::new());
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut pool = Pool {
            room: std::sync::atomic::AtomicBool::new(false),
            asked: std::sync::atomic::AtomicU32::new(0),
        };
        let mut host = LaneHost::init(
            &mut engine,
            api::Info {
                lanes: 2,
                admit: Some(api::Admit {
                    ctx: &mut pool as *mut Pool as *mut c_void,
                    fits: pool_fits,
                }),
                ..Default::default()
            },
        );
        host.start().unwrap();
        let eng = host.engine();
        let a = Collector::new();
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let long = api::Request {
            prompt: &prompt,
            max_tokens: 100000,
            eos: &[],
            ..Default::default()
        };
        eng.submit(1, &long, a.sink()).expect("submit long");
        assert!(a.starts_within(Duration::from_secs(5)));
        let b = Collector::new();
        let short = api::Request {
            prompt: &prompt,
            max_tokens: 4,
            eos: &[],
            ..Default::default()
        };
        eng.submit(2, &short, b.sink()).expect("submit short");
        let deadline = Instant::now() + Duration::from_secs(5);
        while pool.asked.load(Ordering::Relaxed) != prompt.len() as u32 + 4 {
            assert!(Instant::now() < deadline, "pool never asked");
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(b.tokens_len(), 0);
        assert!(b.snapshot().finished.is_empty());
        eng.cancel(1);
        assert_eq!(
            a.wait_reason(Duration::from_secs(5)),
            api::Reason::Cancelled
        );
        assert_eq!(b.wait_reason(Duration::from_secs(5)), api::Reason::Length);
        assert_eq!(b.tokens_len(), 4);
        host.stop();
    }

    #[test]
    fn short_request_behind_waiter_runs_beside_running_stream() {
        let cfg = config8();
        let (be, _fake) = shared_fake(Fake::new());
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(
            &mut engine,
            api::Info {
                lanes: 3,
                admit: Some(api::Admit {
                    ctx: std::ptr::null_mut(),
                    fits: pool_small_fits,
                }),
                ..Default::default()
            },
        );
        host.start().unwrap();
        let eng = host.engine();
        let a = Collector::new();
        let long = Collector::new();
        let short = Collector::new();
        let running = api::Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 100000,
            eos: &[],
            ..Default::default()
        };
        let big = api::Request {
            prompt: &LONG_PROMPT,
            max_tokens: 4,
            eos: &[],
            ..Default::default()
        };
        let small = api::Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 4,
            eos: &[],
            ..Default::default()
        };
        eng.submit(1, &running, a.sink()).expect("submit a");
        assert!(a.starts_within(Duration::from_secs(2)));
        eng.submit(2, &big, long.sink()).expect("submit big");
        eng.submit(3, &small, short.sink()).expect("submit small");
        assert_eq!(
            short.wait_reason(Duration::from_secs(2)),
            api::Reason::Length
        );
        assert_eq!(short.tokens_len(), 4);
        assert_eq!(long.tokens_len(), 0);
        eng.cancel(1);
        assert_eq!(
            a.wait_reason(Duration::from_secs(2)),
            api::Reason::Cancelled
        );
        assert_eq!(
            long.wait_reason(Duration::from_secs(2)),
            api::Reason::Length
        );
        host.stop();
    }

    #[test]
    fn waiter_goes_next_once_streams_it_waited_on_end() {
        let cfg = config8();
        let (be, _fake) = shared_fake(Fake::new());
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(
            &mut engine,
            api::Info {
                lanes: 3,
                admit: Some(api::Admit {
                    ctx: std::ptr::null_mut(),
                    fits: pool_small_fits,
                }),
                ..Default::default()
            },
        );
        host.start().unwrap();
        let eng = host.engine();
        let a = Collector::new();
        let long = Collector::new();
        let b = Collector::new();
        let late = Collector::new();
        let running = api::Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 100000,
            eos: &[],
            ..Default::default()
        };
        let big = api::Request {
            prompt: &LONG_PROMPT,
            max_tokens: 4,
            eos: &[],
            ..Default::default()
        };
        let small = api::Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 4,
            eos: &[],
            ..Default::default()
        };
        eng.submit(1, &running, a.sink()).expect("submit a");
        assert!(a.starts_within(Duration::from_secs(2)));
        eng.submit(2, &big, long.sink()).expect("submit big");
        eng.submit(3, &running, b.sink()).expect("submit b");
        assert!(b.starts_within(Duration::from_secs(2)));
        eng.cancel(1);
        assert_eq!(
            a.wait_reason(Duration::from_secs(2)),
            api::Reason::Cancelled
        );
        eng.submit(4, &small, late.sink()).expect("submit late");
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(late.tokens_len(), 0);
        assert_eq!(long.tokens_len(), 0);
        eng.cancel(3);
        assert_eq!(
            b.wait_reason(Duration::from_secs(2)),
            api::Reason::Cancelled
        );
        assert_eq!(
            long.wait_reason(Duration::from_secs(2)),
            api::Reason::Length
        );
        assert_eq!(
            late.wait_reason(Duration::from_secs(2)),
            api::Reason::Length
        );
        host.stop();
    }

    #[test]
    fn lane_memory_retried_once_lane_frees() {
        let cfg = config8();
        let (be, fake) = shared_fake(Fake::new());
        fake.lock().memory_lanes = Some(1);
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(&mut engine, info(2));
        host.start().unwrap();
        let eng = host.engine();
        let a = Collector::new();
        let b = Collector::new();
        let running = api::Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 100000,
            eos: &[],
            ..Default::default()
        };
        let small = api::Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 4,
            eos: &[],
            ..Default::default()
        };
        eng.submit(1, &running, a.sink()).expect("submit a");
        assert!(a.starts_within(Duration::from_secs(2)));
        eng.submit(2, &small, b.sink()).expect("submit b");
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(b.tokens_len(), 0);
        eng.cancel(1);
        assert_eq!(b.wait_reason(Duration::from_secs(2)), api::Reason::Length);
        fake.lock().memory_lanes = None;
        let c = Collector::new();
        let d = Collector::new();
        let running3 = api::Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 100000,
            eos: &[],
            ..Default::default()
        };
        let running4 = api::Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 100000,
            eos: &[],
            ..Default::default()
        };
        eng.submit(3, &running3, c.sink()).expect("submit c");
        eng.submit(4, &running4, d.sink()).expect("submit d");
        assert!(c.starts_within(Duration::from_secs(2)));
        assert!(d.starts_within(Duration::from_secs(2)));
        eng.cancel(3);
        eng.cancel(4);
        assert_eq!(
            c.wait_reason(Duration::from_secs(2)),
            api::Reason::Cancelled
        );
        assert_eq!(
            d.wait_reason(Duration::from_secs(2)),
            api::Reason::Cancelled
        );
        host.stop();
    }

    #[test]
    fn no_memory_alone_fails_in_words_not_spinning() {
        let cfg = config8();
        let (be, fake) = shared_fake(Fake::new());
        fake.lock().memory_lanes = Some(0);
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(&mut engine, info(2));
        host.start().unwrap();
        let eng = host.engine();
        let a = Collector::new();
        let small = api::Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 4,
            eos: &[],
            ..Default::default()
        };
        eng.submit(1, &small, a.sink()).expect("submit a");
        assert_eq!(
            a.wait_reason(Duration::from_secs(2)),
            api::Reason::Failed
        );
        assert!(a.message().contains("memory"));
        fake.lock().memory_lanes = None;
        let b = Collector::new();
        let small2 = api::Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 4,
            eos: &[],
            ..Default::default()
        };
        eng.submit(2, &small2, b.sink()).expect("submit b");
        assert_eq!(b.wait_reason(Duration::from_secs(2)), api::Reason::Length);
        host.stop();
    }

    #[test]
    fn failed_round_ends_held_and_later_requests_run() {
        let cfg = config8_plain();
        let (be, fake) = shared_fake(Fake::new());
        fake.lock().fail_round = Some(3);
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(&mut engine, info(1));
        host.start().unwrap();
        let eng = host.engine();
        let prompt = [2u32, 7, 1, 8];
        let request = api::Request {
            prompt: &prompt,
            max_tokens: 48,
            eos: &[],
            ..Default::default()
        };
        let held = Collector::new();
        let queued = Collector::new();
        eng.submit(1, &request, held.sink()).expect("submit 1");
        eng.submit(2, &request, queued.sink()).expect("submit 2");
        assert_eq!(
            held.wait_reason(Duration::from_secs(5)),
            api::Reason::Failed
        );
        assert_eq!(held.message(), "gpu failed");
        assert_eq!(
            queued.wait_reason(Duration::from_secs(5)),
            api::Reason::Length
        );
        assert_eq!(queued.tokens_len(), 48);
        let later = Collector::new();
        eng.submit(3, &request, later.sink()).expect("submit 3");
        assert_eq!(
            later.wait_reason(Duration::from_secs(5)),
            api::Reason::Length
        );
        assert_eq!(later.tokens_len(), 48);
        host.stop();
    }

    fn serve_lone(request: &api::Request<'_>, resumes: bool) -> (u32, u32) {
        let cfg = config();
        let (be, fake) = shared_fake(Fake::new());
        let mut engine =
            engine::Engine::init(&cfg, Box::new(be), Box::new(FixedClock::default()));
        let mut host = LaneHost::init(&mut engine, info(2));
        let mut driver = LoneDriver {
            be: fake.clone(),
            opened: 0,
            resumed: 0,
        };
        host.lone = Some(api::Lone {
            ctx: &mut driver as *mut LoneDriver as *mut c_void,
            sampled: false,
            logprobs: false,
            structures: false,
            min_budget: 0,
            resumes,
            run: LoneDriver::run,
        });
        host.start().unwrap();
        let collector = Collector::new();
        host.engine()
            .submit(1, request, collector.sink())
            .expect("submit");
        assert_eq!(
            collector.wait_reason(Duration::from_secs(5)),
            api::Reason::Length
        );
        let got = collector.snapshot();
        let mut history: Vec<u32> = request.prompt.to_vec();
        for &t in &got.tokens {
            assert_eq!(tf_lanes::fake::next(&history, None, history.len() as u64), t);
            history.push(t);
        }
        assert_eq!(got.tokens.len(), request.max_tokens as usize);
        assert!(fake.lock().lanes.is_empty());
        host.stop();
        (driver.opened, driver.resumed)
    }

    #[test]
    fn lone_driver_reclaims_last_stream_tokens_once_in_order() {
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let request = api::Request {
            prompt: &prompt,
            max_tokens: 24,
            eos: &[],
            ..Default::default()
        };
        let (opened, resumed) = serve_lone(&request, true);
        assert_eq!(opened, 1);
        assert_eq!(resumed, 1);
    }

    #[test]
    fn lone_driver_leaves_undrafted_stream_in_core() {
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let request = api::Request {
            prompt: &prompt,
            max_tokens: 24,
            eos: &[],
            drafts: false,
            ..Default::default()
        };
        let (opened, resumed) = serve_lone(&request, true);
        assert_eq!(opened, 0);
        assert_eq!(resumed, 0);
    }

    #[test]
    fn lone_driver_without_resumes_never_gets_stream_back() {
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let request = api::Request {
            prompt: &prompt,
            max_tokens: 24,
            eos: &[],
            ..Default::default()
        };
        let (opened, resumed) = serve_lone(&request, false);
        assert_eq!(opened, 1);
        assert_eq!(resumed, 0);
    }
}
