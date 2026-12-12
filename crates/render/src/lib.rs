//! xbox-render — the NV2A's drawing on the host GPU, through Vulkan's
//! graphics pipeline where the device can (`graphics.rs`), else as a
//! compute shader port of the software renderer (see `docs/gpu-host.md`).
//!
//! Besides `crates/jit`, this is the only crate allowed `unsafe`, and
//! inside it only `vk.rs` uses it (ported from Ps2Emulator's `crates/gpu`,
//! with its soundness argument): every Vulkan call goes through that
//! module's small safe interface (buffers, compute pipelines, submissions).
//!
//! [`VulkanRaster`] implements [`xbox_gpu::Raster`]: it runs the NV2A's
//! pixel pipeline (`xbox_gpu::RASTER_SPIRV`, the WGSL port of the software
//! renderer) on a GPU copy of the console's RAM, at the same addresses.
//! Before a draw it brings the copy up to date where the draw looks (4 KiB
//! pages that differ from what the GPU holds, tracked by a host-side
//! shadow of the copy) and starts it without waiting. What draws wrote
//! comes back to RAM when the NV2A asks ([`Raster::flush`]): at the end of
//! a push buffer run, or before anything else touches those bytes, so a
//! run's draws are waited for and read back once. The software renderer
//! stays the reference and the fallback.

mod fragment;
mod graphics;
mod vertex;
mod vk;

use std::time::{Duration, Instant};

use vk::{Buffer, IN_FLIGHT, Memory, Pipeline, SETS_PER_SUBMIT, Step, Vulkan};
pub use vk::{Device, DeviceKind, Error};
use xbox_gpu::{RASTER_SPIRV, RASTER_WORKGROUP, Raster, RasterJob};

/// Bytes of a page of the RAM copy, the unit of uploads.
const PAGE: usize = 4096;

/// The smallest staging buffer. Draws upload from a few KiB to a few MiB;
/// with buffers sized to each, the boot made and freed one every 30 draws,
/// at about a millisecond each. With 1 MiB, the pool (at most
/// [`IN_FLIGHT`] + 1 buffers) holds 65 MiB of host memory at most.
const STAGING_MIN: usize = 1 << 20;

/// Draws submitted together, at most. Each submission costs the driver
/// about 75 µs, whatever it holds (0.4 s of the boot with one per draw).
/// Draws are held back only while the device has work: a batch goes as
/// soon as it is full, the device is idle, or something needs its results.
const BATCH: usize = 16;

/// Ranges of results held at which they are merged.
const PENDING_MERGE: usize = 256;

/// Sorts `ranges` (address, length) and merges those that overlap or
/// touch.
fn merge(ranges: &mut Vec<(u32, u32)>) {
    ranges.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    for &(a, n) in ranges.iter() {
        let end = u64::from(a) + u64::from(n);
        match merged.last_mut() {
            Some((b, m)) if u64::from(a) <= u64::from(*b) + u64::from(*m) => {
                *m = (end.max(u64::from(*b) + u64::from(*m)) - u64::from(*b)) as u32;
            }
            _ => merged.push((a, n)),
        }
    }
    *ranges = merged;
}

/// Draws staged but not yet submitted: they share one staging buffer.
#[derive(Default)]
struct Batch {
    /// The staging buffer (its index in the pool) and the bytes used.
    staging: usize,
    used: usize,
    /// Every draw's uploads (staging offset, RAM address, length).
    regions: Vec<(u64, u64, u64)>,
    draws: Vec<Queued>,
    /// Dispatches the draws need.
    dispatches: usize,
}

/// A draw in a [`Batch`].
struct Queued {
    /// Its uploads in [`Batch::regions`], and where its job is staged.
    regions: std::ops::Range<usize>,
    job_at: u64,
    job_bytes: u64,
    invocations: u32,
}

/// The NV2A's pixel pipeline as a compute shader on a Vulkan device.
struct ComputeRaster {
    vulkan: Vulkan,
    pipeline: Pipeline,
    /// The GPU copy of RAM, its host-side shadow (what the copy holds, but
    /// for what draws wrote that is not back yet), and which pages of it
    /// are valid.
    copy: Option<Buffer>,
    shadow: Vec<u8>,
    valid: Vec<bool>,
    /// Host buffers for uploads, one per submission that may be running.
    staging: Vec<Buffer>,
    /// Draws not submitted yet.
    batch: Option<Batch>,
    /// The host buffer results come back through, and the job on the
    /// device.
    readback: Option<Buffer>,
    job: Option<Buffer>,
    /// What draws wrote that RAM does not have yet: (address, length)
    /// ranges, and a bit per page they touch.
    pending: Vec<(u32, u32)>,
    pending_pages: Vec<u64>,
    /// Draws done, and refused after an error.
    draws: u64,
    /// Submissions of draws.
    submissions: u64,
    failed: bool,
    /// Flushes that read something back.
    flushes: u64,
    /// Time spent preparing draws (finding and staging stale pages),
    /// waiting for the device, and copying results back to RAM.
    prepare: Duration,
    device: Duration,
    read_back: Duration,
    /// Bytes uploaded and read back.
    uploaded: u64,
    downloaded: u64,
}

impl std::fmt::Debug for ComputeRaster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComputeRaster").field("device", &self.vulkan.name()).finish_non_exhaustive()
    }
}

/// The Vulkan devices on this machine, the automatic choice first.
///
/// # Errors
///
/// If Vulkan cannot be loaded.
pub fn devices() -> Result<Vec<Device>, Error> {
    Vulkan::devices()
}

impl ComputeRaster {
    /// The compute renderer on `vulkan`.
    fn new(vulkan: Vulkan) -> Result<Self, Error> {
        let pipeline = vulkan.pipeline(RASTER_SPIRV, 3, 4)?;
        Ok(Self {
            vulkan,
            pipeline,
            copy: None,
            shadow: Vec::new(),
            valid: Vec::new(),
            staging: Vec::new(),
            batch: None,
            readback: None,
            job: None,
            pending: Vec::new(),
            pending_pages: Vec::new(),
            draws: 0,
            submissions: 0,
            failed: false,
            flushes: 0,
            prepare: Duration::ZERO,
            device: Duration::ZERO,
            read_back: Duration::ZERO,
            uploaded: 0,
            downloaded: 0,
        })
    }

    fn vulkan(&self) -> &Vulkan {
        &self.vulkan
    }

    /// A staging buffer of at least `size` bytes no running submission
    /// uses: its index in the pool.
    fn staging_for(&mut self, size: usize) -> Result<usize, Error> {
        let size = size.next_power_of_two().max(STAGING_MIN);
        // The smallest that fits, keeping big ones for big uploads.
        let fits = self
            .staging
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.is_busy() && b.size() as usize >= size)
            .min_by_key(|(_, b)| b.size());
        if let Some((i, _)) = fits {
            return Ok(i);
        }
        let buffer = self.vulkan.buffer(size as u64, Memory::Host)?;
        // At most IN_FLIGHT submissions run, so one more buffer than that
        // always leaves one free.
        if let Some(i) = self.staging.iter().position(|b| !b.is_busy()) {
            self.staging[i] = buffer;
            return Ok(i);
        }
        assert!(self.staging.len() <= IN_FLIGHT, "a free staging buffer");
        self.staging.push(buffer);
        Ok(self.staging.len() - 1)
    }

    fn page_pending(&self, p: usize) -> bool {
        self.pending_pages.get(p / 64).is_some_and(|w| w >> (p % 64) & 1 != 0)
    }

    fn run(&mut self, job: &RasterJob, ram: &mut [u8]) -> Result<(), Error> {
        let start = Instant::now();
        let len = ram.len();
        if self.shadow.len() != len {
            self.flush_pending(ram)?;
            self.copy = Some(self.vulkan.buffer(len as u64, Memory::Device)?);
            self.shadow = vec![0; len];
            self.valid = vec![false; len.div_ceil(PAGE)];
            self.pending_pages = vec![0; len.div_ceil(PAGE).div_ceil(64)];
        }

        // The pages the draw looks at that the copy does not hold yet.
        let page = |p: usize| p * PAGE..((p + 1) * PAGE).min(len);
        let mut pages: Vec<usize> = job
            .reads
            .iter()
            .chain(&job.writes)
            .flat_map(|&(a, n)| (a as usize / PAGE)..(a as usize + n as usize).div_ceil(PAGE))
            .collect();
        pages.sort_unstable();
        pages.dedup();
        // A page with pending results is not stale, and is not compared:
        // the NV2A brings them back before anything else writes there and
        // before RAM goes back to the CPU, so nothing but draws changed it
        // since, and RAM and the shadow both still hold what was there
        // before them. (The surfaces are most of what a draw touches.)
        let stale: Vec<usize> = pages
            .into_iter()
            .filter(|&p| {
                !self.valid[p] || !self.page_pending(p) && ram[page(p)] != self.shadow[page(p)]
            })
            .collect();
        // Runs of consecutive stale pages: (first page, count).
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &p in &stale {
            match runs.last_mut() {
                Some((first, count)) if *first + *count == p => *count += 1,
                _ => runs.push((p, 1)),
            }
        }
        let upload: usize = runs.iter().map(|&(p, n)| page(p + n - 1).end - p * PAGE).sum();
        let job_bytes = job.words.len() * 4;
        if self.job.as_ref().is_none_or(|b| (b.size() as usize) < job_bytes) {
            // Queued and running draws may still read the old one.
            self.submit_batch()?;
            self.vulkan.wait()?;
            self.job = None;
            self.job = Some(
                self.vulkan
                    .buffer(job_bytes.next_power_of_two().max(PAGE) as u64, Memory::Device)?,
            );
        }
        let dispatches = u64::from(job.invocations).div_ceil(self.per_dispatch()) as usize;
        let fits = self.batch.as_ref().is_some_and(|b| {
            b.used + upload + job_bytes <= self.staging[b.staging].size() as usize
                && b.dispatches + dispatches <= SETS_PER_SUBMIT as usize
        });
        if !fits {
            self.submit_batch()?;
            let staging = self.staging_for(upload + job_bytes)?;
            self.batch = Some(Batch { staging, ..Batch::default() });
        }

        // Stage the pages, then the job, after what the batch holds.
        let batch = self.batch.as_mut().expect("started above");
        let staging = &mut self.staging[batch.staging];
        let first_region = batch.regions.len();
        let mut at = batch.used;
        for &(p, n) in &runs {
            let range = p * PAGE..page(p + n - 1).end;
            staging.write(at, &ram[range.clone()]);
            self.shadow[range.clone()].copy_from_slice(&ram[range.clone()]);
            self.valid[p..p + n].fill(true);
            batch.regions.push((at as u64, range.start as u64, range.len() as u64));
            at += range.len();
        }
        let words: Vec<u8> = job.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        staging.write(at, &words);
        batch.draws.push(Queued {
            regions: first_region..batch.regions.len(),
            job_at: at as u64,
            job_bytes: job_bytes as u64,
            invocations: job.invocations,
        });
        batch.used = at + job_bytes;
        batch.dispatches += dispatches;
        self.uploaded += upload as u64;
        let full = batch.draws.len() >= BATCH || self.vulkan.is_idle()?;
        self.prepare += start.elapsed();
        if full {
            self.submit_batch()?;
        }

        if self.pending.len() >= PENDING_MERGE {
            // Results may stay here across many push buffer runs: the same
            // surfaces, over and over.
            merge(&mut self.pending);
        }
        for &(a, n) in &job.writes {
            self.pending.push((a, n));
            for p in (a as usize / PAGE)..(a as usize + n as usize).div_ceil(PAGE) {
                self.pending_pages[p / 64] |= 1 << (p % 64);
            }
        }
        self.draws += 1;
        Ok(())
    }

    /// Invocations of one dispatch, at most.
    fn per_dispatch(&self) -> u64 {
        u64::from(self.vulkan.max_groups().min(65_535)) * u64::from(RASTER_WORKGROUP)
    }

    /// Submits the queued draws, if any, without waiting for them.
    fn submit_batch(&mut self) -> Result<(), Error> {
        let Some(batch) = self.batch.take() else {
            return Ok(());
        };
        let start = Instant::now();
        let per_dispatch = self.per_dispatch();
        // Each dispatch's first invocation, its push constant.
        let firsts: Vec<Vec<[u8; 4]>> = batch
            .draws
            .iter()
            .map(|d| {
                (0..u64::from(d.invocations))
                    .step_by(per_dispatch as usize)
                    .map(|first| (first as u32).to_le_bytes())
                    .collect()
            })
            .collect();
        let (staging, copy, job_buffer) = (
            &self.staging[batch.staging],
            self.copy.as_ref().expect("made by the draw"),
            self.job.as_ref().expect("made by the draw"),
        );
        let buffers = [copy, job_buffer, copy];
        let mut steps = Vec::with_capacity(batch.draws.len() * 3);
        for (draw, firsts) in batch.draws.iter().zip(&firsts) {
            steps.push(Step::Copies {
                from: staging,
                to: copy,
                regions: &batch.regions[draw.regions.clone()],
            });
            steps.push(Step::Copy {
                from: staging,
                from_offset: draw.job_at,
                to: job_buffer,
                to_offset: 0,
                size: draw.job_bytes,
            });
            for first in firsts {
                let left = u64::from(draw.invocations) - u64::from(u32::from_le_bytes(*first));
                let groups = left.min(per_dispatch).div_ceil(u64::from(RASTER_WORKGROUP)) as u32;
                steps.push(Step::Dispatch {
                    pipeline: &self.pipeline,
                    buffers: &buffers,
                    immediates: first,
                    groups,
                });
            }
        }
        // Waits only if every slot is running.
        self.vulkan.submit_async(&steps)?;
        self.device += start.elapsed();
        self.submissions += 1;
        Ok(())
    }

    /// Waits for the draws and copies what they wrote back to RAM (and the
    /// shadow, which then matches the copy there again).
    fn flush_pending(&mut self, ram: &mut [u8]) -> Result<(), Error> {
        self.submit_batch()?;
        if self.pending.is_empty() {
            return Ok(());
        }
        let start = Instant::now();
        let mut ranges = std::mem::take(&mut self.pending);
        self.pending_pages.fill(0);
        ranges.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for (a, n) in ranges {
            let (a, end) = (a as usize, a as usize + n as usize);
            match merged.last_mut() {
                Some((_, last)) if a <= *last => *last = (*last).max(end),
                _ => merged.push((a, end)),
            }
        }
        let total: usize = merged.iter().map(|&(a, end)| end - a).sum();
        let readback = self.readback.as_ref().map_or(0, |b| b.size() as usize);
        if readback < total {
            // The last flush waited for everything: no submission uses it.
            self.readback = None;
            self.readback = Some(
                self.vulkan.buffer(total.next_power_of_two().max(PAGE) as u64, Memory::Readback)?,
            );
        }
        let mut regions = Vec::with_capacity(merged.len());
        let mut back = 0;
        for &(a, end) in &merged {
            regions.push((a as u64, back as u64, (end - a) as u64));
            back += end - a;
        }
        let (copy, readback) = (
            self.copy.as_ref().expect("made by the first draw"),
            self.readback.as_ref().expect("made above"),
        );
        self.vulkan.submit(&[Step::Copies { from: copy, to: readback, regions: &regions }])?;
        let copying = Instant::now();
        self.device += copying - start;
        let mut back = 0;
        for &(a, end) in &merged {
            readback.read(back, &mut ram[a..end]);
            self.shadow[a..end].copy_from_slice(&ram[a..end]);
            back += end - a;
        }
        self.read_back += copying.elapsed();
        self.downloaded += total as u64;
        self.flushes += 1;
        Ok(())
    }
}

impl Raster for ComputeRaster {
    fn draw(&mut self, job: &RasterJob, ram: &mut [u8]) -> bool {
        if self.failed || job.invocations == 0 {
            return false;
        }
        match self.run(job, ram) {
            Ok(()) => true,
            Err(error) => {
                // Draws queued with this one may be lost, as at a failed
                // flush.
                eprintln!("vulkan renderer: {error}; drawing in software from now on");
                self.batch = None;
                self.failed = true;
                false
            }
        }
    }

    fn flush(&mut self, ram: &mut [u8]) {
        if let Err(error) = self.flush_pending(ram) {
            eprintln!(
                "vulkan renderer: {error}; the last draws are lost, drawing in software from now on"
            );
            self.batch = None;
            self.pending.clear();
            self.pending_pages.fill(0);
            self.failed = true;
        }
    }

    fn holds(&self, address: u32, length: u32) -> bool {
        !self.pending.is_empty() && {
            let (a, n) = (address as usize, length as usize);
            (a / PAGE..(a + n).div_ceil(PAGE)).any(|p| self.page_pending(p))
        }
    }

    fn holding(&self) -> bool {
        !self.pending.is_empty()
    }

    fn held(&self) -> Vec<(u32, u32)> {
        page_runs(&self.pending_pages)
    }

    fn name(&self) -> String {
        format!("vulkan ({})", self.vulkan.name())
    }

    fn stats(&self) -> String {
        format!(
            "{} draws in {} submissions, {} read-backs; preparing {:.2} s, waiting for the device {:.2} s, \
             copying back {:.2} s; the device busy {:.2} s; {} MiB uploaded, {} MiB read back",
            self.draws,
            self.submissions,
            self.flushes,
            self.prepare.as_secs_f64(),
            self.device.as_secs_f64(),
            self.read_back.as_secs_f64(),
            self.vulkan.busy(),
            self.uploaded >> 20,
            self.downloaded >> 20,
        )
    }
}

/// The NV2A's drawing on a Vulkan device: through the graphics pipeline
/// where the device has what it needs (see `graphics.rs`), else as a
/// compute shader port of the software renderer. `XBOX_RENDERER=compute`
/// asks for the latter.
pub struct VulkanRaster {
    inner: Inner,
    /// The graphics renderer failed: software draws from now on.
    failed: bool,
}

enum Inner {
    Compute(Box<ComputeRaster>),
    Graphics(Box<graphics::GraphicsRaster>),
}

impl std::fmt::Debug for VulkanRaster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanRaster").field("device", &self.device()).finish_non_exhaustive()
    }
}

impl VulkanRaster {
    /// Opens a device (`wanted`: part of its name; else the automatic
    /// choice, see [`devices`]) and makes the renderer.
    ///
    /// # Errors
    ///
    /// If there is no usable Vulkan device or its pipelines cannot be made.
    pub fn new(wanted: Option<&str>) -> Result<Self, Error> {
        let vulkan = Vulkan::new(wanted)?;
        let compute = std::env::var("XBOX_RENDERER").is_ok_and(|r| r == "compute");
        let inner = if vulkan.has_graphics() && !compute {
            Inner::Graphics(Box::new(graphics::GraphicsRaster::new(vulkan)?))
        } else {
            Inner::Compute(Box::new(ComputeRaster::new(vulkan)?))
        };
        Ok(Self { inner, failed: false })
    }

    /// The compute renderer, whatever the device can do (for tests that
    /// compare it with the software renderer).
    ///
    /// # Errors
    ///
    /// As [`VulkanRaster::new`].
    pub fn compute(wanted: Option<&str>) -> Result<Self, Error> {
        Ok(Self {
            inner: Inner::Compute(Box::new(ComputeRaster::new(Vulkan::new(wanted)?)?)),
            failed: false,
        })
    }

    fn vulkan(&self) -> &Vulkan {
        match &self.inner {
            Inner::Compute(r) => r.vulkan(),
            Inner::Graphics(r) => r.vulkan(),
        }
    }

    /// The device's name.
    #[must_use]
    pub fn device(&self) -> &str {
        self.vulkan().name()
    }

    /// The other Vulkan devices found, best first.
    #[must_use]
    pub fn others(&self) -> &[String] {
        self.vulkan().others()
    }

    /// Draws done.
    #[must_use]
    pub fn draws(&self) -> u64 {
        match &self.inner {
            Inner::Compute(r) => r.draws,
            Inner::Graphics(r) => r.draws,
        }
    }

    /// Whether it draws through the graphics pipeline.
    #[must_use]
    pub fn is_graphics(&self) -> bool {
        matches!(self.inner, Inner::Graphics(_))
    }
}

impl Raster for VulkanRaster {
    fn draw(&mut self, job: &RasterJob, ram: &mut [u8]) -> bool {
        if self.failed {
            return false;
        }
        match &mut self.inner {
            Inner::Compute(r) => r.draw(job, ram),
            Inner::Graphics(r) => match r.draw(job, ram) {
                Ok(done) => done,
                Err(error) => {
                    eprintln!("vulkan renderer: {error}; drawing in software from now on");
                    r.abandon();
                    self.failed = true;
                    false
                }
            },
        }
    }

    fn clear(&mut self, job: &xbox_gpu::ClearJob, ram: &mut [u8]) -> bool {
        if self.failed {
            return false;
        }
        match &mut self.inner {
            Inner::Compute(_) => false,
            Inner::Graphics(r) => match r.clear(job, ram) {
                Ok(done) => done,
                Err(error) => {
                    eprintln!("vulkan renderer: {error}; drawing in software from now on");
                    r.abandon();
                    self.failed = true;
                    false
                }
            },
        }
    }

    fn flush(&mut self, ram: &mut [u8]) {
        match &mut self.inner {
            Inner::Compute(r) => r.flush(ram),
            Inner::Graphics(r) => {
                if let Err(error) = r.flush_pending(ram) {
                    eprintln!(
                        "vulkan renderer: {error}; the last draws are lost, drawing in software from now on"
                    );
                    r.abandon();
                    self.failed = true;
                }
            }
        }
    }

    fn holds(&self, address: u32, length: u32) -> bool {
        match &self.inner {
            Inner::Compute(r) => r.holds(address, length),
            Inner::Graphics(r) => r.holds(address, length),
        }
    }

    fn holding(&self) -> bool {
        match &self.inner {
            Inner::Compute(r) => r.holding(),
            Inner::Graphics(r) => r.holding(),
        }
    }

    fn held(&self) -> Vec<(u32, u32)> {
        match &self.inner {
            Inner::Compute(r) => r.held(),
            Inner::Graphics(r) => r.held(),
        }
    }

    fn takes_vertices(&self) -> bool {
        !self.failed && matches!(self.inner, Inner::Graphics(_))
    }

    fn begin_run(&mut self) {
        if let Inner::Graphics(r) = &mut self.inner {
            r.begin_run();
        }
    }

    fn takes_transforms(&self) -> bool {
        static CPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.takes_vertices()
            && !*CPU.get_or_init(|| std::env::var_os("XBOX_CPU_VERTICES").is_some())
    }

    fn name(&self) -> String {
        match &self.inner {
            Inner::Compute(r) => r.name(),
            Inner::Graphics(r) => format!("vulkan graphics ({})", r.vulkan().name()),
        }
    }

    fn stats(&self) -> String {
        match &self.inner {
            Inner::Compute(r) => r.stats(),
            Inner::Graphics(r) => r.stats(),
        }
    }
}

/// A [`VulkanRaster`] being made on another thread, so opening the device
/// and building the pipeline (about half a second) overlaps the console
/// starting up. It is waited for when first used: every draw goes where it
/// would have with the renderer made up front, and if making it fails, the
/// software renderer draws everything, as it would have then.
pub struct Starting {
    thread: Option<std::thread::JoinHandle<Result<VulkanRaster, Error>>>,
    raster: Option<VulkanRaster>,
    /// Told once whether the renderer could be made.
    report: Option<Report>,
}

/// What [`Starting`] tells of the renderer it made, or could not.
type Report = Box<dyn FnOnce(Result<&VulkanRaster, &Error>) + Send>;

impl std::fmt::Debug for Starting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Starting")
            .field("ready", &self.thread.is_none())
            .field("raster", &self.raster)
            .finish_non_exhaustive()
    }
}

impl Starting {
    /// Starts making a [`VulkanRaster`] (as [`VulkanRaster::new`] with
    /// `wanted`); `report` is told the outcome when it is first needed.
    #[must_use]
    pub fn new(
        wanted: Option<String>,
        report: impl FnOnce(Result<&VulkanRaster, &Error>) + Send + 'static,
    ) -> Self {
        let thread = std::thread::spawn(move || VulkanRaster::new(wanted.as_deref()));
        Self { thread: Some(thread), raster: None, report: Some(Box::new(report)) }
    }

    /// The renderer, once made; `None` if it could not be.
    fn ready(&mut self) -> Option<&mut VulkanRaster> {
        if let Some(thread) = self.thread.take() {
            let made = thread
                .join()
                .unwrap_or_else(|_| Err(Error("the renderer's thread panicked".into())));
            if let Some(report) = self.report.take() {
                report(made.as_ref());
            }
            self.raster = made.ok();
        }
        self.raster.as_mut()
    }
}

impl Raster for Starting {
    fn draw(&mut self, job: &RasterJob, ram: &mut [u8]) -> bool {
        self.ready().is_some_and(|r| r.draw(job, ram))
    }

    // Nothing is held before the first draw, which is what waits for the
    // renderer.
    fn flush(&mut self, ram: &mut [u8]) {
        if let Some(r) = self.raster.as_mut() {
            r.flush(ram);
        }
    }

    fn holds(&self, address: u32, length: u32) -> bool {
        self.raster.as_ref().is_some_and(|r| r.holds(address, length))
    }

    fn holding(&self) -> bool {
        self.raster.as_ref().is_some_and(Raster::holding)
    }

    fn held(&self) -> Vec<(u32, u32)> {
        self.raster.as_ref().map_or_else(Vec::new, Raster::held)
    }

    // The first draw waits for the renderer: until then, draws come as
    // tiles (which it refuses if it takes vertices, and software draws
    // them) — so ask it whether it takes vertices once it is ready.
    fn takes_vertices(&self) -> bool {
        self.raster.as_ref().is_some_and(Raster::takes_vertices)
    }

    fn clear(&mut self, job: &xbox_gpu::ClearJob, ram: &mut [u8]) -> bool {
        self.ready().is_some_and(|r| r.clear(job, ram))
    }

    fn begin_run(&mut self) {
        if let Some(r) = self.raster.as_mut() {
            r.begin_run();
        }
    }

    fn takes_transforms(&self) -> bool {
        self.raster.as_ref().is_some_and(Raster::takes_transforms)
    }

    fn name(&self) -> String {
        match &self.raster {
            Some(r) => r.name(),
            None if self.thread.is_some() => "vulkan (starting)".into(),
            None => "software (no Vulkan)".into(),
        }
    }

    fn stats(&self) -> String {
        self.raster.as_ref().map(Raster::stats).unwrap_or_default()
    }
}

/// The runs of set bits in a page bitmap, as (address, length) in bytes.
pub(crate) fn page_runs(pages: &[u64]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for (w, &word) in pages.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let page = (w * 64 + b) as u32;
            match runs.last_mut() {
                Some((a, n)) if *a + *n == page * PAGE as u32 => *n += PAGE as u32,
                _ => runs.push((page * PAGE as u32, PAGE as u32)),
            }
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::Starting;
    use xbox_gpu::{Raster, RasterJob};

    #[test]
    fn a_renderer_that_cannot_be_made_leaves_every_draw_to_software() {
        let told = Arc::new(Mutex::new(None));
        let t = told.clone();
        let mut starting = Starting::new(Some("no device has this name".into()), move |made| {
            *t.lock().unwrap() = Some(made.is_ok());
        });
        let job = RasterJob { invocations: 64, ..RasterJob::default() };
        let mut ram = vec![0u8; 4096];
        assert!(!starting.draw(&job, &mut ram), "refused: software draws it");
        assert_eq!(*told.lock().unwrap(), Some(false), "told once, when first needed");
        assert!(!starting.holds(0, 4096));
        starting.flush(&mut ram);
        let mut other = Starting::new(Some("no device has this name".into()), |_| {});
        other.flush(&mut ram);
        assert_eq!(other.name(), "vulkan (starting)", "a flush does not wait for it");
        assert_eq!(starting.name(), "software (no Vulkan)");
    }
}
