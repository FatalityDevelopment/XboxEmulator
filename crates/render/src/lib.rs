//! xbox-render — the NV2A's drawing on the host GPU, through Vulkan
//! compute (see `docs/gpu-host.md`).
//!
//! Besides `crates/jit`, this is the only crate allowed `unsafe`, and
//! inside it only `vk.rs` uses it (ported from Ps2Emulator's `crates/gpu`,
//! with its soundness argument): every Vulkan call goes through that
//! module's small safe interface (buffers, compute pipelines, submissions
//! that are waited for).
//!
//! [`VulkanRaster`] implements [`xbox_gpu::Raster`]: it runs the NV2A's
//! pixel pipeline (`xbox_gpu::RASTER_SPIRV`, the WGSL port of the software
//! renderer) on a GPU copy of the console's RAM, at the same addresses.
//! Before a draw it brings the copy up to date where the draw looks (4 KiB
//! pages that differ from what the GPU holds, tracked by a host-side
//! shadow of the copy); after it, it reads back the surfaces the draw
//! wrote. The software renderer stays the reference and the fallback.

mod vk;

use vk::{Buffer, Memory, Pipeline, Step, Vulkan};
pub use vk::{Device, DeviceKind, Error};
use xbox_gpu::{RASTER_SPIRV, RASTER_WORKGROUP, Raster, RasterJob};

/// Bytes of a page of the RAM copy, the unit of uploads.
const PAGE: usize = 4096;

/// The NV2A's pixel pipeline on a Vulkan device.
pub struct VulkanRaster {
    vulkan: Vulkan,
    pipeline: Pipeline,
    /// The GPU copy of RAM, its host-side shadow (what the copy holds), and
    /// which pages of it are valid.
    copy: Option<Buffer>,
    shadow: Vec<u8>,
    valid: Vec<bool>,
    /// Host buffers for uploads and readbacks, and the job on the device.
    staging: Option<Buffer>,
    readback: Option<Buffer>,
    job: Option<Buffer>,
    /// Draws done, and refused after an error.
    pub draws: u64,
    failed: bool,
}

impl std::fmt::Debug for VulkanRaster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanRaster").field("device", &self.vulkan.name()).finish_non_exhaustive()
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

impl VulkanRaster {
    /// Opens a device (`wanted`: part of its name; else the automatic
    /// choice, see [`devices`]) and builds the pixel pipeline.
    ///
    /// # Errors
    ///
    /// If there is no usable Vulkan device or the pipeline cannot be made.
    pub fn new(wanted: Option<&str>) -> Result<Self, Error> {
        let vulkan = Vulkan::new(wanted)?;
        let pipeline = vulkan.pipeline(RASTER_SPIRV, 2, 4)?;
        Ok(Self {
            vulkan,
            pipeline,
            copy: None,
            shadow: Vec::new(),
            valid: Vec::new(),
            staging: None,
            readback: None,
            job: None,
            draws: 0,
            failed: false,
        })
    }

    /// The device's name.
    #[must_use]
    pub fn device(&self) -> &str {
        self.vulkan.name()
    }

    /// The other Vulkan devices found, best first.
    #[must_use]
    pub fn others(&self) -> &[String] {
        self.vulkan.others()
    }

    /// A host buffer of at least `size` bytes in `slot`, grown to a power
    /// of two.
    fn ensure(
        vulkan: &Vulkan,
        slot: &mut Option<Buffer>,
        size: usize,
        memory: Memory,
    ) -> Result<(), Error> {
        if slot.as_ref().is_none_or(|b| (b.size() as usize) < size) {
            *slot = None;
            *slot = Some(vulkan.buffer(size.next_power_of_two().max(PAGE) as u64, memory)?);
        }
        Ok(())
    }

    fn run(&mut self, job: &RasterJob, ram: &mut [u8]) -> Result<(), Error> {
        let len = ram.len();
        if self.shadow.len() != len {
            self.copy = Some(self.vulkan.buffer(len as u64, Memory::Device)?);
            self.shadow = vec![0; len];
            self.valid = vec![false; len.div_ceil(PAGE)];
        }

        // The pages the draw looks at that the copy does not hold yet.
        let mut pages: Vec<usize> = job
            .reads
            .iter()
            .chain(&job.writes)
            .flat_map(|&(a, n)| (a as usize / PAGE)..(a as usize + n as usize).div_ceil(PAGE))
            .collect();
        pages.sort_unstable();
        pages.dedup();
        let page = |p: usize| p * PAGE..((p + 1) * PAGE).min(len);
        let stale: Vec<usize> = pages
            .into_iter()
            .filter(|&p| !self.valid[p] || ram[page(p)] != self.shadow[page(p)])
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
        Self::ensure(&self.vulkan, &mut self.staging, upload + job_bytes, Memory::Host)?;
        let readback: usize = job.writes.iter().map(|&(_, n)| n as usize).sum();
        Self::ensure(&self.vulkan, &mut self.readback, readback, Memory::Readback)?;
        if self.job.as_ref().is_none_or(|b| (b.size() as usize) < job_bytes) {
            self.job = None;
            self.job = Some(
                self.vulkan
                    .buffer(job_bytes.next_power_of_two().max(PAGE) as u64, Memory::Device)?,
            );
        }

        // Fill the staging buffer: the pages, then the job.
        let staging = self.staging.as_mut().expect("made above");
        let mut at = 0;
        for &(p, n) in &runs {
            let range = p * PAGE..page(p + n - 1).end;
            staging.write(at, &ram[range.clone()]);
            self.shadow[range.clone()].copy_from_slice(&ram[range.clone()]);
            self.valid[p..p + n].fill(true);
            at += range.len();
        }
        let words: Vec<u8> = job.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        staging.write(upload, &words);

        let (staging, copy, readback_buffer, job_buffer) = (
            self.staging.as_ref().expect("made above"),
            self.copy.as_ref().expect("made above"),
            self.readback.as_ref().expect("made above"),
            self.job.as_ref().expect("made above"),
        );
        let mut steps = Vec::new();
        let mut at = 0u64;
        for &(p, n) in &runs {
            let size = (page(p + n - 1).end - p * PAGE) as u64;
            steps.push(Step::Copy {
                from: staging,
                from_offset: at,
                to: copy,
                to_offset: (p * PAGE) as u64,
                size,
            });
            at += size;
        }
        steps.push(Step::Copy {
            from: staging,
            from_offset: upload as u64,
            to: job_buffer,
            to_offset: 0,
            size: job_bytes as u64,
        });
        // The pixels, in dispatches of at most the device's group count.
        let per_dispatch =
            u64::from(self.vulkan.max_groups().min(65_535)) * u64::from(RASTER_WORKGROUP);
        let firsts: Vec<[u8; 4]> = (0..u64::from(job.pixels))
            .step_by(per_dispatch as usize)
            .map(|first| (first as u32).to_le_bytes())
            .collect();
        let buffers = [copy, job_buffer];
        for first in &firsts {
            let left = u64::from(job.pixels) - u64::from(u32::from_le_bytes(*first));
            let groups = left.min(per_dispatch).div_ceil(u64::from(RASTER_WORKGROUP)) as u32;
            steps.push(Step::Dispatch {
                pipeline: &self.pipeline,
                buffers: &buffers,
                immediates: first,
                groups,
            });
        }
        let mut back = 0u64;
        for &(a, n) in &job.writes {
            steps.push(Step::Copy {
                from: copy,
                from_offset: u64::from(a),
                to: readback_buffer,
                to_offset: back,
                size: u64::from(n),
            });
            back += u64::from(n);
        }
        self.vulkan.submit(&steps)?;

        // What it wrote, back to RAM (and the shadow, which now matches).
        let mut back = 0;
        for &(a, n) in &job.writes {
            let range = a as usize..a as usize + n as usize;
            readback_buffer.read(back, &mut ram[range.clone()]);
            self.shadow[range.clone()].copy_from_slice(&ram[range]);
            back += n as usize;
        }
        self.draws += 1;
        Ok(())
    }
}

impl Raster for VulkanRaster {
    fn draw(&mut self, job: &RasterJob, ram: &mut [u8]) -> bool {
        if self.failed || job.pixels == 0 {
            return false;
        }
        match self.run(job, ram) {
            Ok(()) => true,
            Err(error) => {
                eprintln!("vulkan renderer: {error}; drawing in software from now on");
                self.failed = true;
                false
            }
        }
    }

    fn name(&self) -> String {
        format!("vulkan ({})", self.vulkan.name())
    }
}
