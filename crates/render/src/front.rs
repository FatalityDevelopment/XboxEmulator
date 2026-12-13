//! The graphics renderer on a thread of its own.
//!
//! [`Front`] stays with the console. It keeps track of RAM: which pages
//! the GPU copy holds (a shadow of them), which it has compared since RAM
//! could last change, and what draws wrote that RAM does not have yet. A
//! draw or clear goes to the render thread with the pages it needs that
//! changed; building it, its shaders, Vulkan's commands and their
//! submission happen there, while the console runs on. A flush is the
//! one wait: the render thread finishes everything and sends back what
//! draws wrote, which the front puts in RAM.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    thread::JoinHandle,
};

use xbox_gpu::{ClearJob, RasterJob};

use std::collections::HashSet;

use crate::{
    Error,
    graphics::{GraphicsRaster, STATE_WORDS, Upload, surface_ranges},
    merge,
    pipelines::{Readiness, Ready, VertexKey},
};

/// Bytes of a page, the unit of uploads.
const PAGE: usize = 4096;
/// Draws and clears sent to the thread together.
const BATCH: usize = 128;
/// Requests queued at most before the console waits for the renderer.
const QUEUE: usize = 32;

/// A draw's write spans and its surfaces' RAM.
type Targets = (Vec<(u32, u32)>, [(u64, u64); 2]);

/// What the render thread is asked to do.
enum Request {
    /// Draws and clears, in order (sent together: waking the thread for
    /// each one cost more than the thread saved).
    Batch(Vec<Request>),
    Draw(RasterJob, Vec<Upload>, usize),
    Clear(ClearJob, Vec<Upload>, usize),
    /// Build the pipeline for draws with this state and vertex shader
    /// (see [`crate::pipelines`]).
    Build(Vec<u32>, VertexKey),
    /// Finish everything and read these (merged) ranges back.
    Flush(Vec<(u32, u32)>),
    Stats,
}

/// What it answers.
enum Reply {
    Flushed(Result<Vec<Upload>, Error>),
    Stats(String),
}

/// The console's side of the threaded graphics renderer.
pub(crate) struct Front {
    requests: Option<SyncSender<Request>>,
    replies: Receiver<Reply>,
    thread: Option<JoinHandle<()>>,
    name: String,
    others: Vec<String>,
    /// The render thread met an error: software draws from then on.
    failed: Arc<AtomicBool>,
    /// What the GPU copy holds (but for what draws wrote that is not
    /// back), which of its pages are valid, and which were compared since
    /// RAM could last change (a bit each).
    shadow: Vec<u8>,
    valid: Vec<bool>,
    checked: Vec<u64>,
    /// What draws wrote that RAM does not have yet, and a bit per page.
    pending: Vec<(u32, u32)>,
    pending_pages: Vec<u64>,
    /// Draws and clears not sent yet (see [`Request::Batch`]).
    queued: Vec<Request>,
    /// The pipelines the render thread has built ([`crate::pipelines`]),
    /// those asked for, the last ready one (most draws use the one before
    /// theirs) and the last vertex program's hash.
    ready: Arc<Ready>,
    requested: HashSet<u64>,
    last_ready: Option<u64>,
    last_program: Option<(Arc<Vec<[u32; 4]>>, u64)>,
    /// The last draw's write spans and surfaces, already checked and
    /// pending in this run: a draw to the same ones skips them (most draws
    /// are).
    last_targets: Option<Targets>,
    pub(crate) draws: u64,
}

impl Front {
    /// Starts the render thread with `raster`.
    pub(crate) fn new(raster: GraphicsRaster) -> Self {
        let name = raster.vulkan().name().to_string();
        let ready = raster.ready();
        let others = raster.vulkan().others().to_vec();
        let (requests, inbox) = sync_channel(QUEUE);
        let (outbox, replies) = sync_channel(4);
        let failed = Arc::new(AtomicBool::new(false));
        let flag = failed.clone();
        let thread = std::thread::Builder::new()
            .name("xbox-render".into())
            .spawn(move || serve(raster, &inbox, &outbox, &flag))
            .expect("the render thread starts");
        Self {
            requests: Some(requests),
            replies,
            thread: Some(thread),
            name,
            others,
            failed,
            shadow: Vec::new(),
            valid: Vec::new(),
            checked: Vec::new(),
            pending: Vec::new(),
            pending_pages: Vec::new(),
            queued: Vec::new(),
            last_targets: None,
            ready,
            requested: HashSet::new(),
            last_ready: None,
            last_program: None,
            draws: 0,
        }
    }

    /// Whether the renderer has the pipeline for `job`; when it is still
    /// missing, has it built (once) and says no: software draws it, the
    /// console goes on (a driver can take seconds over a new shader).
    fn pipeline_ready(&mut self, job: &RasterJob) -> bool {
        let state = &job.words[..STATE_WORDS];
        let vertex = VertexKey::of(!job.attributes.is_empty(), job.program.as_ref());
        let program = match &vertex {
            VertexKey::Program(p) => match &self.last_program {
                Some((last, h)) if Arc::ptr_eq(last, p) => *h,
                _ => {
                    let h = crate::pipelines::program_hash(p);
                    self.last_program = Some((p.clone(), h));
                    h
                }
            },
            _ => 0,
        };
        let kind = match vertex {
            VertexKey::Screen => 0,
            VertexKey::Fixed => 1,
            VertexKey::Program(_) => 2,
        };
        let hash = crate::pipelines::pipeline_hash(&crate::fragment::key(state), kind, program);
        if self.last_ready == Some(hash) {
            return true;
        }
        match self.ready.check(hash) {
            Readiness::Ready => {
                self.last_ready = Some(hash);
                true
            }
            Readiness::Broken => false,
            Readiness::Missing => {
                if self.requested.insert(hash) {
                    self.send(Request::Build(state.to_vec(), vertex));
                }
                false
            }
        }
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn others(&self) -> &[String] {
        &self.others
    }

    pub(crate) fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// Queues a draw or clear, sending the queue when it is long.
    fn queue(&mut self, request: Request) -> bool {
        self.queued.push(request);
        if self.queued.len() >= BATCH {
            return self.send_queued();
        }
        !self.failed()
    }

    /// Sends what is queued.
    fn send_queued(&mut self) -> bool {
        if self.queued.is_empty() {
            return true;
        }
        let batch = std::mem::replace(&mut self.queued, Vec::with_capacity(BATCH));
        self.send(Request::Batch(batch))
    }

    fn send(&self, request: Request) -> bool {
        let sent = self.requests.as_ref().is_some_and(|r| r.send(request).is_ok());
        if !sent {
            self.failed.store(true, Ordering::Release);
        }
        sent
    }

    fn page_pending(&self, p: usize) -> bool {
        self.pending_pages.get(p / 64).is_some_and(|w| w >> (p % 64) & 1 != 0)
    }

    pub(crate) fn holds(&self, address: u32, length: u32) -> bool {
        !self.pending.is_empty() && {
            let (a, n) = (address as usize, length as usize);
            (a / PAGE..(a + n).div_ceil(PAGE)).any(|p| self.page_pending(p))
        }
    }

    pub(crate) fn holding(&self) -> bool {
        !self.pending.is_empty()
    }

    pub(crate) fn held(&self) -> Vec<(u32, u32)> {
        if self.pending.is_empty() { Vec::new() } else { crate::page_runs(&self.pending_pages) }
    }

    /// A push buffer run starts: the CPU may have written RAM anywhere
    /// draws do not hold.
    pub(crate) fn begin_run(&mut self) {
        self.checked.fill(0);
        self.last_targets = None;
        // The last run's draws go to the thread now.
        self.send_queued();
    }

    /// Sizes the tracking for `ram`.
    fn track(&mut self, ram: &mut [u8]) {
        let len = ram.len();
        if self.shadow.len() != len {
            self.flush(ram);
            self.shadow = vec![0; len];
            self.valid = vec![false; len.div_ceil(PAGE)];
            let words = len.div_ceil(PAGE).div_ceil(64);
            self.checked = vec![0; words];
            self.last_targets = None;
            self.pending_pages = vec![0; words];
        }
    }

    /// The pages of `ranges` not compared since RAM could last change
    /// that differ from what the GPU copy holds (but none that draws
    /// hold): their bytes, in runs, and the shadow updated.
    fn changed(&mut self, ranges: impl Iterator<Item = (u64, u64)>, ram: &[u8]) -> Vec<Upload> {
        let len = ram.len();
        let page = |p: usize| p * PAGE..((p + 1) * PAGE).min(len);
        let mut stale: Vec<usize> = Vec::new();
        for (a, n) in ranges.filter(|&(_, n)| n > 0) {
            let end = (a + n).min(len as u64) as usize;
            let mut p = a as usize / PAGE;
            let last = end.div_ceil(PAGE);
            while p < last {
                let word = self.checked[p / 64];
                if word == u64::MAX {
                    p = (p / 64 + 1) * 64;
                    continue;
                }
                let bit = 1u64 << (p % 64);
                if word & bit == 0 {
                    self.checked[p / 64] |= bit;
                    if !self.valid[p]
                        || !self.page_pending(p) && ram[page(p)] != self.shadow[page(p)]
                    {
                        stale.push(p);
                    }
                }
                p += 1;
            }
        }
        if stale.is_empty() {
            return Vec::new();
        }
        stale.sort_unstable();
        stale.dedup();
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &p in &stale {
            match runs.last_mut() {
                Some((first, count)) if *first + *count == p => *count += 1,
                _ => runs.push((p, 1)),
            }
        }
        runs.into_iter()
            .map(|(p, n)| {
                let range = p * PAGE..page(p + n - 1).end;
                self.shadow[range.clone()].copy_from_slice(&ram[range.clone()]);
                self.valid[p..p + n].fill(true);
                Upload { addr: range.start as u32, bytes: ram[range].to_vec() }
            })
            .collect()
    }

    fn note_writes(&mut self, writes: &[(u32, u32)]) {
        if self.pending.len() >= 256 {
            merge(&mut self.pending);
        }
        for &(a, n) in writes {
            self.pending.push((a, n));
            for p in (a as usize / PAGE)..(a as usize + n as usize).div_ceil(PAGE) {
                if let Some(w) = self.pending_pages.get_mut(p / 64) {
                    *w |= 1 << (p % 64);
                }
            }
        }
    }

    /// Queues a draw; false if it cannot be drawn here.
    pub(crate) fn draw(&mut self, job: RasterJob, ram: &mut [u8]) -> bool {
        if self.failed() || job.words.len() < 384 {
            return false;
        }
        if job.vertices.is_empty() && job.attributes.is_empty() {
            // Tiles and planes are the compute renderer's.
            return false;
        }
        if !self.pipeline_ready(&job) {
            return false;
        }
        self.track(ram);
        let surfaces = surface_ranges(&job.words);
        let writes = spans(&job.writes);
        let same = self.last_targets.as_ref().is_some_and(|(w, s)| *w == writes && *s == surfaces);
        let reads = job.reads.iter().map(|&(a, n)| (u64::from(a), u64::from(n)));
        let uploads = if same {
            self.changed(reads, ram)
        } else {
            let targets = writes.iter().map(|&(a, n)| (u64::from(a), u64::from(n)));
            let uploads = self.changed(reads.chain(targets).chain(surfaces), ram);
            self.note_writes(&writes);
            self.last_targets = Some((writes, surfaces));
            uploads
        };
        self.draws += 1;
        let len = ram.len();
        self.queue(Request::Draw(job, uploads, len))
    }

    /// Queues a clear; false if it cannot be done here.
    pub(crate) fn clear(&mut self, job: ClearJob, ram: &mut [u8]) -> bool {
        let channels = (job.flags >> 4) & 0xF;
        if self.failed() || job.words.len() < 384 || channels != 0 && channels != 0xF {
            return false;
        }
        self.track(ram);
        let surfaces = surface_ranges(&job.words);
        let writes = spans(&job.writes);
        let ranges = writes.iter().map(|&(a, n)| (u64::from(a), u64::from(n))).chain(surfaces);
        let uploads = self.changed(ranges, ram);
        self.note_writes(&writes);
        let len = ram.len();
        self.queue(Request::Clear(job, uploads, len))
    }

    /// Waits for every draw and puts what they wrote in RAM.
    pub(crate) fn flush(&mut self, ram: &mut [u8]) {
        self.flush_where(ram, |_| true);
    }

    /// Waits for every draw and puts what they wrote in
    /// `address..address + length` in RAM; the rest stays held.
    pub(crate) fn flush_range(&mut self, ram: &mut [u8], address: u32, length: u32) {
        let end = u64::from(address) + u64::from(length);
        self.flush_where(ram, |(a, n)| {
            u64::from(a) < end && u64::from(address) < u64::from(a) + u64::from(n)
        });
    }

    /// Reads back the pending writes `wanted` picks (merged first).
    fn flush_where(&mut self, ram: &mut [u8], wanted: impl Fn((u32, u32)) -> bool) {
        // Whoever asked may write RAM next.
        self.checked.fill(0);
        self.last_targets = None;
        if self.pending.is_empty() {
            return;
        }
        let mut all = std::mem::take(&mut self.pending);
        merge(&mut all);
        let (mut ranges, kept): (Vec<_>, Vec<_>) = all.into_iter().partition(|&r| wanted(r));
        self.pending_pages.fill(0);
        self.note_writes(&kept);
        if ranges.is_empty() {
            return;
        }
        merge(&mut ranges);
        let ranges: Vec<(u32, u32)> =
            ranges.into_iter().filter_map(|(a, n)| xbox_gpu_clip(a, n, ram.len())).collect();
        if !self.send_queued() || !self.send(Request::Flush(ranges)) {
            return;
        }
        match self.replies.recv() {
            Ok(Reply::Flushed(Ok(back))) => {
                for u in back {
                    let (a, end) = (u.addr as usize, u.addr as usize + u.bytes.len());
                    ram[a..end].copy_from_slice(&u.bytes);
                    self.shadow[a..end].copy_from_slice(&u.bytes);
                }
            }
            Ok(Reply::Flushed(Err(error))) => {
                eprintln!(
                    "vulkan renderer: {error}; the last draws are lost, drawing in software from now on"
                );
                self.failed.store(true, Ordering::Release);
            }
            _ => self.failed.store(true, Ordering::Release),
        }
    }

    pub(crate) fn stats(&self) -> String {
        if !self.send(Request::Stats) {
            return String::new();
        }
        match self.replies.recv() {
            Ok(Reply::Stats(s)) => s,
            _ => String::new(),
        }
    }
}

/// A draw's writes (often a range a row) as spans: ranges less than 64 KiB
/// apart join, with what lies between (its pages are compared and uploaded
/// as the draw's, so reading the span back brings nothing stale).
fn spans(writes: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut sorted = writes.to_vec();
    sorted.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(4);
    for (a, n) in sorted {
        let end = a.saturating_add(n);
        match out.last_mut() {
            Some((b, m)) if a <= b.saturating_add(*m).saturating_add(0x1_0000) => {
                *m = end.max(*b + *m) - *b;
            }
            _ => out.push((a, n)),
        }
    }
    out
}

/// `(a, n)` clipped to RAM of `len` bytes.
fn xbox_gpu_clip(a: u32, n: u32, len: usize) -> Option<(u32, u32)> {
    let end = (u64::from(a) + u64::from(n)).min(len as u64);
    (u64::from(a) < end).then(|| (a, (end - u64::from(a)) as u32))
}

impl Drop for Front {
    fn drop(&mut self) {
        // Closing the queue ends the thread.
        self.requests = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The render thread: serves requests until the queue closes. Batches
/// are submitted when full and at flushes: submitting each burst of draws
/// costs the driver more than the device gains from starting early.
fn serve(
    mut raster: GraphicsRaster,
    inbox: &Receiver<Request>,
    outbox: &SyncSender<Reply>,
    failed: &AtomicBool,
) {
    let fail = |raster: &mut GraphicsRaster, error: &Error| {
        if !failed.swap(true, Ordering::AcqRel) {
            eprintln!("vulkan renderer: {error}; drawing in software from now on");
        }
        raster.abandon();
    };
    let mut later: std::collections::VecDeque<Request> = std::collections::VecDeque::new();
    loop {
        let request = match later.pop_front() {
            Some(r) => r,
            None => loop {
                // Idle, it still takes in the pipelines built meanwhile:
                // draws wait for them (in software) without sending any.
                match inbox.recv_timeout(std::time::Duration::from_millis(5)) {
                    Ok(r) => break r,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => raster.collect(),
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
                }
            },
        };
        match request {
            Request::Batch(requests) => later.extend(requests),
            Request::Draw(job, uploads, len) => {
                if !failed.load(Ordering::Acquire)
                    && let Err(e) = raster.draw(&job, &uploads, len)
                {
                    fail(&mut raster, &e);
                }
            }
            Request::Clear(job, uploads, len) => {
                if !failed.load(Ordering::Acquire)
                    && let Err(e) = raster.clear(&job, &uploads, len)
                {
                    fail(&mut raster, &e);
                }
            }
            Request::Build(state, vertex) => {
                if !failed.load(Ordering::Acquire) {
                    raster.request(&state, vertex);
                }
            }
            Request::Flush(ranges) => {
                let back = if failed.load(Ordering::Acquire) {
                    Err(Error("the renderer failed".into()))
                } else {
                    raster.flush_pending(&ranges)
                };
                if let Err(e) = &back {
                    fail(&mut raster, e);
                }
                if outbox.send(Reply::Flushed(back)).is_err() {
                    return;
                }
            }
            Request::Stats => {
                if outbox.send(Reply::Stats(raster.stats())).is_err() {
                    return;
                }
            }
        }
    }
}
