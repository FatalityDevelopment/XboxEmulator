//! Building graphics pipelines off the render thread.
//!
//! A draw's pipeline is its fragment shader (from the draw's state) and
//! its vertex shader (screen-space vertices, the fixed-function transform
//! or a vertex program). A driver can take seconds to build a big one the
//! first time it sees it (later runs come from its cache), and building it
//! on the render thread stopped the console with it: the emulation thread
//! waits for the render thread at least once a frame.
//!
//! So the emulation thread asks first: a draw whose pipeline is [`Ready`]
//! goes to the renderer; one whose pipeline is not is drawn in software
//! (the same picture, slower), and the renderer is asked once to build it
//! ([`Builder`], on threads of their own, several at once). A pipeline
//! that cannot be built is marked broken: its draws stay in software.

use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::Error;
use crate::vk::{GraphicsPipeline, PipelineBuilder};

/// Which vertex shader a draw needs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum VertexKey {
    /// Vertices already in screen space (`gfx_vertex.wgsl`).
    Screen,
    /// The fixed-function transform.
    Fixed,
    /// A vertex program (its instructions).
    Program(Arc<Vec<[u32; 4]>>),
}

impl VertexKey {
    /// The vertex shader a draw needs: screen-space vertices unless it has
    /// attributes to transform, then its program if it has one.
    pub(crate) fn of(transform: bool, program: Option<&Arc<Vec<[u32; 4]>>>) -> Self {
        match (transform, program) {
            (false, _) => Self::Screen,
            (true, Some(p)) => Self::Program(p.clone()),
            (true, None) => Self::Fixed,
        }
    }
}

/// A vertex program's instructions, hashed (the emulation thread keeps the
/// last one: programs change far less often than draws come).
pub(crate) fn program_hash(program: &[[u32; 4]]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    program.hash(&mut h);
    h.finish()
}

/// A pipeline's identity: its fragment key ([`crate::fragment::key`]),
/// which vertex shader (0 screen, 1 fixed, 2 a program) and the program's
/// [`program_hash`].
pub(crate) fn pipeline_hash(fragment_key: &[u32], vertex: u8, program: u64) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    fragment_key.hash(&mut h);
    vertex.hash(&mut h);
    program.hash(&mut h);
    h.finish()
}

/// [`pipeline_hash`] for a vertex key.
pub(crate) fn hash_for(fragment_key: &[u32], vertex: &VertexKey) -> u64 {
    match vertex {
        VertexKey::Screen => pipeline_hash(fragment_key, 0, 0),
        VertexKey::Fixed => pipeline_hash(fragment_key, 1, 0),
        VertexKey::Program(p) => pipeline_hash(fragment_key, 2, program_hash(p)),
    }
}

/// Whether a pipeline can be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Readiness {
    Ready,
    /// It failed to build: software draws with it.
    Broken,
    /// Not built (yet).
    Missing,
}

/// The pipelines built and failed, by [`pipeline_hash`]: the render thread
/// writes, the emulation thread reads.
#[derive(Debug, Default)]
pub(crate) struct Ready {
    ready: Mutex<HashSet<u64>>,
    broken: Mutex<HashSet<u64>>,
}

impl Ready {
    pub(crate) fn check(&self, hash: u64) -> Readiness {
        if self.ready.lock().is_ok_and(|r| r.contains(&hash)) {
            Readiness::Ready
        } else if self.broken.lock().is_ok_and(|b| b.contains(&hash)) {
            Readiness::Broken
        } else {
            Readiness::Missing
        }
    }

    pub(crate) fn mark_ready(&self, hash: u64) {
        if let Ok(mut r) = self.ready.lock() {
            r.insert(hash);
        }
    }

    pub(crate) fn mark_broken(&self, hash: u64) {
        if let Ok(mut b) = self.broken.lock() {
            b.insert(hash);
        }
    }
}

/// A pipeline to build.
struct Job {
    key: Vec<u32>,
    hash: u64,
    state: Vec<u32>,
    vertex: VertexKey,
}

/// A pipeline built (or not), with the time it took.
pub(crate) struct Built {
    pub(crate) key: Vec<u32>,
    pub(crate) hash: u64,
    pub(crate) pipeline: Result<GraphicsPipeline, Error>,
    pub(crate) took: Duration,
}

/// The threads that build pipelines. Dropping it waits for the builds
/// under way (they must go before the device they build on).
#[derive(Debug)]
pub(crate) struct Builder {
    jobs: Option<Sender<Job>>,
    done: Receiver<Built>,
    threads: Vec<JoinHandle<()>>,
}

/// How many pipelines build at once: a driver compiles one shader on one
/// core, for up to seconds, and a new area of a game asks for dozens; the
/// emulation and render threads keep a core each.
fn workers() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(3)).clamp(1, 6)
}

impl Builder {
    /// A builder on `builder`'s device; `screen` is the screen-space
    /// vertex shader (SPIR-V).
    pub(crate) fn new(builder: PipelineBuilder, screen: Vec<u32>) -> Self {
        let (jobs, inbox) = channel::<Job>();
        let inbox = Arc::new(Mutex::new(inbox));
        let (outbox, done) = channel();
        let threads = (0..workers())
            .filter_map(|i| {
                let (inbox, outbox) = (inbox.clone(), outbox.clone());
                let (builder, screen) = (builder.clone(), screen.clone());
                std::thread::Builder::new()
                    .name(format!("xbox-pipelines-{i}"))
                    .spawn(move || work(&builder, &screen, &inbox, &outbox))
                    .ok()
            })
            .collect();
        Self { jobs: Some(jobs), done, threads }
    }

    /// Asks for the pipeline with `key` (and `hash`) for draws with
    /// `state` and `vertex`.
    pub(crate) fn request(&self, key: Vec<u32>, hash: u64, state: &[u32], vertex: VertexKey) {
        if let Some(jobs) = &self.jobs {
            let _ = jobs.send(Job { key, hash, state: state.to_vec(), vertex });
        }
    }

    /// The pipelines built since the last call.
    pub(crate) fn finished(&self) -> impl Iterator<Item = Built> + '_ {
        self.done.try_iter()
    }
}

impl Drop for Builder {
    fn drop(&mut self) {
        self.jobs = None;
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// A worker: builds the jobs it takes from `inbox` until the builder goes.
fn work(
    builder: &PipelineBuilder,
    screen: &[u32],
    inbox: &Mutex<Receiver<Job>>,
    outbox: &Sender<Built>,
) {
    loop {
        // The lock is held only while waiting for a job, not while building.
        let Ok(job) = inbox.lock().map_err(drop).and_then(|r| r.recv().map_err(drop)) else {
            return;
        };
        let start = Instant::now();
        let vertex = match &job.vertex {
            VertexKey::Screen => Ok(screen.to_vec()),
            VertexKey::Fixed => crate::vertex::compile(&crate::vertex::source(None)),
            VertexKey::Program(p) => crate::vertex::compile(&crate::vertex::source(Some(p))),
        };
        let pipeline = vertex
            .and_then(|v| {
                crate::fragment::compile(&crate::fragment::source(&job.state)).map(|f| (v, f))
            })
            .map_err(Error)
            .and_then(|(v, f)| builder.build(&v, &f));
        let built = Built { key: job.key, hash: job.hash, pipeline, took: start.elapsed() };
        if outbox.send(built).is_err() {
            return;
        }
    }
}
