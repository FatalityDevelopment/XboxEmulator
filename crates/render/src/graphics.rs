//! The NV2A's drawing through Vulkan's graphics pipeline: the graphics
//! card rasterizes, blends and tests depth and stencil itself, and the
//! colour and zeta surfaces live in GPU images.
//!
//! - **Draws** arrive as vertices ([`RasterJob::vertices`]), transformed,
//!   clipped and culled by the geometry path. A fixed vertex shader puts
//!   them back into clip space; the fragment shader is made for the
//!   draw's combiner and texture setup ([`crate::fragment`]) and cached.
//!   Textures are read from a GPU copy of RAM, as the compute renderer
//!   does. Blending, the colour write mask, depth and stencil are dynamic
//!   state: changing them never builds a pipeline.
//! - **Surfaces** are images keyed by address, pitch, format and
//!   swizzling, loaded from the RAM copy when first used or when RAM
//!   changed under them, and stored back to it when something needs the
//!   bytes: a draw sampling them, a flush (then read back to RAM), or
//!   another surface at the same memory.
//! - **Clears** are clears of the images.
//!
//! RAM is mirrored as in the compute renderer: pages a draw reads are
//! compared with a shadow of what the copy holds and uploaded when they
//! differ, and what draws wrote comes back at a flush.

use std::sync::Arc;

use crate::pipelines::{Builder, Ready, VertexKey};
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use ash::vk;
use xbox_gpu::{ClearJob, RasterJob, VERTEX_FLOATS, spirv};

use crate::Error;
use crate::vk::{
    Aspect, Buffer, FixedState, GRAPHICS_IMMEDIATES, GraphicsPipeline, IN_FLIGHT, Image, ImageKind,
    Memory, Pipeline, Rect, RenderCommand, SETS_PER_SUBMIT, Step, Vulkan,
};

/// Bytes of a page of the RAM copy, the unit of uploads.
const PAGE: usize = 4096;
/// The smallest staging buffer.
const STAGING_MIN: usize = 1 << 20;
/// Bytes of a vertex record; states and vertex runs are aligned to it.
const RECORD: usize = VERTEX_FLOATS * 4;
/// Words of a draw's state.
pub(crate) const STATE_WORDS: usize = 384;
/// Draws held back at most before a submission (sooner if the device is
/// idle).
const BATCH: usize = 64;
/// Push constant bytes of the surface conversions.
const SURFACE_IMMEDIATES: u32 = 44;
/// Word offsets in the state.
mod at {
    pub(super) const SURFACE: usize = 16;
    pub(super) const SHADER: usize = 32;
    pub(super) const FRAGMENT: usize = 48;
}

/// Bytes of RAM at an address: pages for the RAM copy, or read back.
pub(crate) struct Upload {
    pub(crate) addr: u32,
    pub(crate) bytes: Vec<u8>,
}

/// The RAM a state's colour and zeta surfaces cover, down to the clip's
/// last row: the front checks it for changes (a surface image is loaded
/// whole).
pub(crate) fn surface_ranges(state: &[u32]) -> [(u64, u64); 2] {
    let (c, z) = GraphicsRaster::keys(state);
    let rows = (state[at::SURFACE + 8] as i32).max(0) as u32 + 1;
    let range = |k: SurfaceKey| if k.width().is_some() { k.range(rows) } else { (0, 0) };
    [range(c), if z.format != 0 { range(z) } else { (0, 0) }]
}

/// Which surface, and how its pixels are laid out in RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SurfaceKey {
    zeta: bool,
    /// Its first pixel's physical address.
    base: u32,
    pitch: u32,
    /// Colour: the SET_SURFACE_FORMAT colour field; zeta: 1 Z16, 2 Z24S8.
    format: u32,
    /// A swizzled surface's width and height ((0, 0): pitch-linear).
    swizzle: (u32, u32),
}

impl SurfaceKey {
    fn bpp(&self) -> u32 {
        match (self.zeta, self.format) {
            (true, 1) => 2,
            (true, _) => 4,
            (false, f) if (1..=3).contains(&(f & 0xF)) => 2,
            _ => 4,
        }
    }

    /// Its width in pixels, if it has a usable layout.
    fn width(&self) -> Option<u32> {
        match self.swizzle {
            (0, 0) => (self.pitch >= self.bpp()).then(|| (self.pitch / self.bpp()).min(4096)),
            (w, _) => Some(w.min(4096)),
        }
    }

    /// The RAM of its first `height` rows: (address, length).
    fn range(&self, height: u32) -> (u64, u64) {
        let len = match self.swizzle {
            (0, 0) => u64::from(self.pitch) * u64::from(height),
            (w, h) => u64::from(w) * u64::from(h) * u64::from(self.bpp()),
        };
        (u64::from(self.base), len)
    }

    /// The largest depth value of its format.
    fn depth_max(&self) -> f32 {
        if self.format == 1 { 65535.0 } else { 16_777_215.0 }
    }

    fn overlaps(&self, height: u32, (a, n): (u64, u64)) -> bool {
        let (b, m) = self.range(height);
        a < b + m && b < a + n
    }
}

/// A surface in an image.
struct Surface {
    key: SurfaceKey,
    image: Image,
    /// The rectangle (x0, y0, x1, y1, inclusive) draws changed since the
    /// RAM copy last had the image's pixels.
    dirty: Option<(u32, u32, u32, u32)>,
    /// RAM changed under it: load it from the RAM copy before using it.
    stale: bool,
    /// Rows draws and clears used: its memory, for overlaps (the image
    /// may be taller).
    rows: u32,
}

impl Surface {
    fn height(&self) -> u32 {
        self.image.size().1
    }

    /// Its memory: (address, length).
    fn range(&self) -> (u64, u64) {
        self.key.range(self.rows)
    }
}

/// An image a step uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageRef {
    Surface(usize),
    /// A surface's image replaced by a bigger one, until submitted.
    Retired(usize),
    /// A colour or depth image standing in where a draw has no such
    /// surface.
    Dummy(usize),
}

/// The images a draw renders into (colour, depth) and the area both
/// cover.
type Targets = (ImageRef, ImageRef, (u32, u32));

/// What a batch does, in order.
enum Op {
    /// Uploads `regions[range]` from staging to the RAM copy.
    Upload(std::ops::Range<usize>),
    /// RAM copy → image, or the reverse, for a rectangle of a surface.
    Load(ImageRef, SurfaceKey, Rect),
    Store(ImageRef, SurfaceKey, Rect),
    /// Draws and clears into two images.
    Render {
        color: ImageRef,
        depth: ImageRef,
        commands: Vec<Command>,
    },
}

/// A command of an [`Op::Render`].
enum Command {
    Draw { pipeline: usize, push: [u8; 32], state: FixedState, first: u32, count: u32 },
    Clear { rect: Rect, color: Option<[f32; 4]>, depth: Option<f32>, stencil: Option<u32> },
}

/// A submitted batch's vectors (blob, regions, ops), kept for their room.
type Spare = (Vec<u32>, Vec<(u64, u64, u64)>, Vec<Op>);

/// Draws not submitted yet.
#[derive(Default)]
struct Batch {
    /// The staging buffer (its index in the pool) and the bytes of
    /// uploads in it.
    staging: Option<usize>,
    used: usize,
    regions: Vec<(u64, u64, u64)>,
    ops: Vec<Op>,
    /// The draws' states and vertices, copied to the device first.
    blob: Vec<u32>,
    /// Images replaced while the batch still uses them.
    retired: Vec<Image>,
    draws: usize,
    /// The last constants put in the blob, and where (words).
    constants: Option<(std::sync::Arc<Vec<[f32; 4]>>, u32)>,
}

impl Batch {
    /// Descriptor sets its steps need.
    fn sets(&self) -> usize {
        self.ops
            .iter()
            .map(|op| match op {
                Op::Upload(_) => 0,
                Op::Load(_, k, _) | Op::Store(_, k, _) => {
                    usize::from(!k.zeta) + usize::from(k.zeta)
                }
                Op::Render { .. } => 1,
            })
            .sum()
    }
}

/// The NV2A's pixel pipeline on Vulkan's graphics pipeline.
pub(crate) struct GraphicsRaster {
    /// Builds pipelines on its own thread (first: it goes before the
    /// device it builds on).
    builder: Builder,
    /// What is built, for the emulation thread.
    ready: Arc<Ready>,
    /// Pipelines asked of the builder and not back yet.
    pending: std::collections::HashSet<Vec<u32>>,
    vulkan: Vulkan,
    vertex: Vec<u32>,
    /// Pipelines by fragment shader key, and in order of creation.
    shaders: HashMap<Vec<u32>, usize>,
    pipelines: Vec<GraphicsPipeline>,
    /// Keys whose shader failed to build: their draws go to software.
    broken: std::collections::HashSet<Vec<u32>>,
    color_load: Pipeline,
    color_store: Pipeline,
    zeta_load: Pipeline,
    zeta_store: Pipeline,
    /// The GPU copy of RAM (the front keeps track of what it holds).
    copy: Option<Buffer>,
    ram_len: usize,
    staging: Vec<Buffer>,
    /// The batch's states and vertices on the device, and the scratch
    /// buffer zeta conversions go through.
    data: Option<Buffer>,
    scratch: Option<Buffer>,
    readback: Option<Buffer>,
    surfaces: Vec<Surface>,
    dummies: Vec<Image>,
    batch: Option<Batch>,
    /// The last batch's vectors, emptied: the next one reuses their room.
    spare: Spare,
    pub(crate) draws: u64,
    clears: u64,
    submissions: u64,
    flushes: u64,
    prepare: Duration,
    device: Duration,
    read_back: Duration,
    compile: Duration,
    uploaded: u64,
    downloaded: u64,
}

impl GraphicsRaster {
    /// The renderer on `vulkan`, which must have graphics pipelines.
    pub(crate) fn new(vulkan: Vulkan) -> Result<Self, Error> {
        let words = |bytes: &[u8]| -> Vec<u32> {
            bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
        };
        let color_load =
            vulkan.pipeline_with_images(spirv::COLOR_LOAD, 1, 1, SURFACE_IMMEDIATES)?;
        let color_store =
            vulkan.pipeline_with_images(spirv::COLOR_STORE, 1, 1, SURFACE_IMMEDIATES)?;
        let zeta_load = vulkan.pipeline(spirv::ZETA_LOAD, 2, SURFACE_IMMEDIATES)?;
        let zeta_store = vulkan.pipeline(spirv::ZETA_STORE, 2, SURFACE_IMMEDIATES)?;
        let vertex = words(spirv::VERTEX);
        Ok(Self {
            builder: Builder::new(vulkan.pipeline_builder(), vertex.clone()),
            ready: Arc::new(Ready::default()),
            pending: std::collections::HashSet::new(),
            vertex,
            vulkan,
            shaders: HashMap::new(),
            pipelines: Vec::new(),
            broken: std::collections::HashSet::new(),
            color_load,
            color_store,
            zeta_load,
            zeta_store,
            copy: None,
            ram_len: 0,
            staging: Vec::new(),
            data: None,
            scratch: None,
            readback: None,
            surfaces: Vec::new(),
            dummies: Vec::new(),
            batch: None,
            spare: (Vec::new(), Vec::new(), Vec::new()),
            draws: 0,
            clears: 0,
            submissions: 0,
            flushes: 0,
            prepare: Duration::ZERO,
            device: Duration::ZERO,
            read_back: Duration::ZERO,
            compile: Duration::ZERO,
            uploaded: 0,
            downloaded: 0,
        })
    }

    pub(crate) fn vulkan(&self) -> &Vulkan {
        &self.vulkan
    }

    /// A staging buffer of at least `size` bytes no running submission
    /// uses: its index in the pool.
    fn staging_for(&mut self, size: usize) -> Result<usize, Error> {
        self.staging_besides(size, None)
    }

    /// As [`GraphicsRaster::staging_for`], but not buffer `taken` (the
    /// batch's, not submitted yet, so not busy either).
    fn staging_besides(&mut self, size: usize, taken: Option<usize>) -> Result<usize, Error> {
        let size = size.next_power_of_two().max(STAGING_MIN);
        let free = |i: usize, b: &Buffer| !b.is_busy() && Some(i) != taken;
        let fits = self
            .staging
            .iter()
            .enumerate()
            .filter(|&(i, b)| free(i, b) && b.size() as usize >= size)
            .min_by_key(|(_, b)| b.size());
        if let Some((i, _)) = fits {
            return Ok(i);
        }
        let buffer = self.vulkan.buffer(size as u64, Memory::Host)?;
        if let Some(i) = self.staging.iter().enumerate().position(|(i, b)| free(i, b)) {
            self.staging[i] = buffer;
            return Ok(i);
        }
        assert!(self.staging.len() <= 2 * IN_FLIGHT + 1, "a free staging buffer");
        self.staging.push(buffer);
        Ok(self.staging.len() - 1)
    }

    /// Makes the RAM copy for `len` bytes of RAM, if not made yet.
    fn mirror(&mut self, len: usize) -> Result<(), Error> {
        if self.ram_len != len {
            self.submit_batch()?;
            self.vulkan.wait()?;
            self.copy = None;
            self.copy = Some(self.vulkan.buffer(len as u64, Memory::Device)?);
            self.ram_len = len;
            self.surfaces.clear();
        }
        Ok(())
    }

    /// The batch, started if there is none.
    fn batch(&mut self) -> &mut Batch {
        let spare = &mut self.spare;
        self.batch.get_or_insert_with(|| Batch {
            blob: std::mem::take(&mut spare.0),
            regions: std::mem::take(&mut spare.1),
            ops: std::mem::take(&mut spare.2),
            ..Batch::default()
        })
    }

    /// Room in the batch for a draw's steps: submitted first if it is
    /// nearly full.
    fn make_room(&mut self) -> Result<(), Error> {
        let full = self.batch.as_ref().is_some_and(|b| {
            b.sets() + 8 > SETS_PER_SUBMIT as usize || b.draws >= BATCH || b.ops.len() > 200
        });
        if full {
            self.submit_batch()?;
        }
        Ok(())
    }

    /// Puts `uploads` (pages RAM changed, from the front) in the RAM
    /// copy; surfaces over them are stale (stored first if they hold
    /// draws: those pages were not uploaded, as the front never uploads
    /// what draws hold).
    fn apply(&mut self, uploads: &[Upload]) -> Result<(), Error> {
        if uploads.is_empty() {
            return Ok(());
        }
        let upload: usize = uploads.iter().map(|u| u.bytes.len()).sum();
        let fits = self.batch.as_ref().is_some_and(|b| {
            b.staging.is_some_and(|s| b.used + upload <= self.staging[s].size() as usize)
        });
        if !fits {
            if self.batch.as_ref().is_some_and(|b| b.staging.is_some()) {
                self.submit_batch()?;
            }
            let staging = self.staging_for(upload)?;
            self.batch().staging = Some(staging);
        }
        let batch = self.batch.as_mut().expect("made above");
        let staging = &mut self.staging[batch.staging.expect("set above")];
        let first = batch.regions.len();
        let mut at = batch.used;
        for u in uploads {
            staging.write(at, &u.bytes);
            batch.regions.push((at as u64, u64::from(u.addr), u.bytes.len() as u64));
            at += u.bytes.len();
        }
        batch.used = at;
        batch.ops.push(Op::Upload(first..batch.regions.len()));
        self.uploaded += upload as u64;
        for u in uploads {
            let changed = (u64::from(u.addr), u.bytes.len() as u64);
            for i in 0..self.surfaces.len() {
                if self.surfaces[i].overlaps_range(changed) {
                    self.store(ImageRef::Surface(i))?;
                    self.surfaces[i].stale = true;
                }
            }
        }
        Ok(())
    }

    /// The surface for `key` with at least `height` rows, made if need
    /// be: its index. Other surfaces over its memory are stored first (if
    /// they hold draws RAM does not have) and become stale.
    fn surface(&mut self, key: SurfaceKey, height: u32) -> Result<usize, Error> {
        let width = key.width().ok_or_else(|| Error("a surface without a layout".into()))?;
        let height = match key.swizzle {
            (0, 0) => height.max(1),
            (_, h) => h.max(1),
        };
        if let Some(i) = self.surfaces.iter().position(|s| s.key == key) {
            self.surfaces[i].rows = self.surfaces[i].rows.max(height);
            if self.surfaces[i].height() >= height {
                return Ok(i);
            }
            // Too small: a bigger image takes over, loaded from RAM (with
            // what the old one drew stored there first).
            self.make_room()?;
            let new_height = height.next_multiple_of(64).min(4096);
            let image = self.image(key, width, new_height)?;
            let old = std::mem::replace(&mut self.surfaces[i].image, image);
            let dirty = self.surfaces[i].dirty.take();
            let batch = self.batch();
            batch.retired.push(old);
            let retired = ImageRef::Retired(batch.retired.len() - 1);
            if let Some((x0, y0, x1, y1)) = dirty {
                batch.ops.push(Op::Store(retired, key, (x0, y0, x1 - x0 + 1, y1 - y0 + 1)));
            }
            self.surfaces[i].stale = true;
            return Ok(i);
        }
        let rows = height;
        let height = match key.swizzle {
            (0, 0) => height.next_multiple_of(64).min(4096),
            _ => height,
        };
        let range = key.range(rows);
        for j in 0..self.surfaces.len() {
            if self.surfaces[j].overlaps_range(range) {
                self.store(ImageRef::Surface(j))?;
                self.surfaces[j].stale = true;
            }
        }
        let image = self.image(key, width, height)?;
        self.surfaces.push(Surface { key, image, dirty: None, stale: true, rows });
        Ok(self.surfaces.len() - 1)
    }

    fn image(&self, key: SurfaceKey, width: u32, height: u32) -> Result<Image, Error> {
        let kind = if key.zeta { ImageKind::DepthStencil } else { ImageKind::Color };
        self.vulkan.image(kind, width, height)
    }

    /// A stand-in image of `kind` and size: its index.
    fn dummy(&mut self, kind: ImageKind, (w, h): (u32, u32)) -> Result<usize, Error> {
        if let Some(i) = self.dummies.iter().position(|d| d.kind() == kind && d.size() == (w, h)) {
            return Ok(i);
        }
        let image = self.vulkan.image(kind, w, h)?;
        self.dummies.push(image);
        Ok(self.dummies.len() - 1)
    }

    /// Stores what draws changed in surface `r` to the RAM copy.
    fn store(&mut self, r: ImageRef) -> Result<(), Error> {
        let ImageRef::Surface(i) = r else { return Ok(()) };
        if let Some((x0, y0, x1, y1)) = self.surfaces[i].dirty.take() {
            let key = self.surfaces[i].key;
            self.make_room()?;
            self.batch().ops.push(Op::Store(r, key, (x0, y0, x1 - x0 + 1, y1 - y0 + 1)));
        }
        Ok(())
    }

    /// Loads surface `i` from the RAM copy if RAM changed under it (after
    /// uploading the pages it covers, and storing the other surfaces over
    /// its memory that hold draws the copy lacks).
    fn load_if_stale(&mut self, i: usize) -> Result<(), Error> {
        if !self.surfaces[i].stale {
            return Ok(());
        }
        let range = self.surfaces[i].range();
        for j in 0..self.surfaces.len() {
            if j != i && self.surfaces[j].dirty.is_some() && self.surfaces[j].overlaps_range(range)
            {
                self.store(ImageRef::Surface(j))?;
            }
        }
        let s = &self.surfaces[i];
        let key = s.key;
        let (w, h) = s.image.size();
        self.surfaces[i].stale = false;
        self.batch().ops.push(Op::Load(ImageRef::Surface(i), key, (0, 0, w, h)));
        Ok(())
    }

    /// What the emulation thread asks before sending a draw (see
    /// [`crate::pipelines`]).
    pub(crate) fn ready(&self) -> Arc<Ready> {
        self.ready.clone()
    }

    /// A pipeline's key: its fragment key and its vertex shader.
    fn pipeline_key(state: &[u32], vertex: &VertexKey) -> Vec<u32> {
        let mut key = crate::fragment::key(state);
        match vertex {
            VertexKey::Screen => key.push(0),
            VertexKey::Fixed => key.push(1),
            VertexKey::Program(p) => {
                key.push(2);
                key.extend(p.iter().flatten());
            }
        }
        key
    }

    /// Takes in the pipelines the builder finished.
    pub(crate) fn collect(&mut self) {
        while let Some(built) = self.builder.finished().next() {
            self.pending.remove(&built.key);
            self.compile += built.took;
            match built.pipeline {
                Ok(p) => {
                    self.pipelines.push(p);
                    self.shaders.insert(built.key, self.pipelines.len() - 1);
                    self.ready.mark_ready(built.hash);
                }
                Err(e) => {
                    eprintln!("vulkan renderer: a shader failed ({e}); software draws it");
                    self.broken.insert(built.key);
                    self.ready.mark_broken(built.hash);
                }
            }
        }
    }

    /// Has the pipeline for draws with `state` and `vertex` built, unless
    /// it is or is on its way.
    pub(crate) fn request(&mut self, state: &[u32], vertex: VertexKey) {
        self.collect();
        let key = Self::pipeline_key(state, &vertex);
        let hash = crate::pipelines::hash_for(&crate::fragment::key(state), &vertex);
        if self.shaders.contains_key(&key) {
            self.ready.mark_ready(hash);
        } else if self.broken.contains(&key) {
            self.ready.mark_broken(hash);
        } else if self.pending.insert(key.clone()) {
            self.builder.request(key, hash, state, vertex);
        }
    }

    /// The pipeline for `state`'s fragment shader, built here if need be
    /// (the emulation thread sends only draws whose pipeline is built,
    /// so this is rare); `None` if it cannot be built.
    fn pipeline(&mut self, state: &[u32], vertex: &VertexKey) -> Option<usize> {
        let key = Self::pipeline_key(state, vertex);
        if let Some(&i) = self.shaders.get(&key) {
            return Some(i);
        }
        if self.broken.contains(&key) {
            return None;
        }
        let start = Instant::now();
        let vertex_spirv = match vertex {
            VertexKey::Screen => Ok(self.vertex.clone()),
            VertexKey::Fixed => crate::vertex::compile(&crate::vertex::source(None)),
            VertexKey::Program(p) => crate::vertex::compile(&crate::vertex::source(Some(p))),
        };
        let built = vertex_spirv
            .and_then(|v| crate::fragment::compile(&crate::fragment::source(state)).map(|f| (v, f)))
            .map_err(Error)
            .and_then(|(v, f)| self.vulkan.graphics_pipeline(&v, &f));
        self.compile += start.elapsed();
        match built {
            Ok(p) => {
                self.pipelines.push(p);
                self.shaders.insert(key, self.pipelines.len() - 1);
                Some(self.pipelines.len() - 1)
            }
            Err(e) => {
                eprintln!("vulkan renderer: a shader failed ({e}); software draws it");
                self.broken.insert(key);
                None
            }
        }
    }

    /// The colour and zeta surfaces a state names.
    fn keys(state: &[u32]) -> (SurfaceKey, SurfaceKey) {
        let w = |i: usize| state[at::SURFACE + i];
        let swizzle = (w(14), w(15));
        let color = SurfaceKey {
            zeta: false,
            base: w(0).wrapping_add(w(2)),
            pitch: w(3),
            format: w(4),
            swizzle,
        };
        let zeta = SurfaceKey {
            zeta: true,
            base: w(9).wrapping_add(w(11)),
            pitch: w(12),
            format: w(13),
            swizzle,
        };
        (color, zeta)
    }

    /// The images to render into: the surfaces' (made, stored-from and
    /// loaded as need be) or stand-ins. `None` if there is nothing to
    /// render into.
    fn targets(
        &mut self,
        (color, zeta): (Option<SurfaceKey>, Option<SurfaceKey>),
        height: u32,
    ) -> Result<Option<Targets>, Error> {
        let c = match color {
            Some(k) => Some(self.surface(k, height)?),
            None => None,
        };
        let z = match zeta {
            Some(k) => Some(self.surface(k, height)?),
            None => None,
        };
        for i in [c, z].into_iter().flatten() {
            self.load_if_stale(i)?;
            // Others over this memory lose their draws to it from here:
            // they go to RAM first.
            let range = self.surfaces[i].range();
            for j in 0..self.surfaces.len() {
                if j != i
                    && self.surfaces[j].dirty.is_some()
                    && self.surfaces[j].overlaps_range(range)
                {
                    self.store(ImageRef::Surface(j))?;
                }
            }
        }
        let size = |i: usize| self.surfaces[i].image.size();
        Ok(match (c, z) {
            (Some(c), Some(z)) => {
                let (cw, ch) = size(c);
                let (zw, zh) = size(z);
                Some((ImageRef::Surface(c), ImageRef::Surface(z), (cw.min(zw), ch.min(zh))))
            }
            (Some(c), None) => {
                let s = size(c);
                let d = self.dummy(ImageKind::DepthStencil, s)?;
                Some((ImageRef::Surface(c), ImageRef::Dummy(d), s))
            }
            (None, Some(z)) => {
                let s = size(z);
                let d = self.dummy(ImageKind::Color, s)?;
                Some((ImageRef::Dummy(d), ImageRef::Surface(z), s))
            }
            (None, None) => None,
        })
    }

    /// Adds a render command into `color` and `depth`, joining the last
    /// render step if it draws into the same images.
    fn render(&mut self, color: ImageRef, depth: ImageRef, command: Command) {
        let batch = self.batch();
        if let Some(Op::Render { color: c, depth: d, commands }) = batch.ops.last_mut()
            && *c == color
            && *d == depth
        {
            commands.push(command);
            return;
        }
        batch.ops.push(Op::Render { color, depth, commands: vec![command] });
    }

    /// Notes that draws changed `rect` of surface `r`: other surfaces over
    /// its memory are out of date (stored first if they hold draws).
    fn dirty(&mut self, r: ImageRef, (x0, y0, x1, y1): (u32, u32, u32, u32)) -> Result<(), Error> {
        if let ImageRef::Surface(i) = r {
            self.surfaces[i].rows = self.surfaces[i].rows.max(y1 + 1);
            let range = self.surfaces[i].range();
            for j in 0..self.surfaces.len() {
                if j != i && self.surfaces[j].overlaps_range(range) {
                    if self.surfaces[j].dirty.is_some() {
                        self.store(ImageRef::Surface(j))?;
                    }
                    self.surfaces[j].stale = true;
                }
            }
            let d = &mut self.surfaces[i].dirty;
            *d = Some(match *d {
                Some((a, b, c, e)) => (a.min(x0), b.min(y0), c.max(x1), e.max(y1)),
                None => (x0, y0, x1, y1),
            });
        }
        Ok(())
    }

    /// Stores surfaces whose memory `reads` covers, so the RAM copy has
    /// their pixels for a draw that samples them.
    fn store_read(&mut self, reads: &[(u32, u32)]) -> Result<(), Error> {
        for i in 0..self.surfaces.len() {
            let s = &self.surfaces[i];
            if s.dirty.is_some()
                && reads.iter().any(|&(a, n)| s.overlaps_range((u64::from(a), u64::from(n))))
            {
                self.store(ImageRef::Surface(i))?;
            }
        }
        Ok(())
    }

    /// A draw; false if this renderer cannot do it (software then draws
    /// it).
    pub(crate) fn draw(
        &mut self,
        job: &RasterJob,
        uploads: &[Upload],
        ram_len: usize,
    ) -> Result<bool, Error> {
        let transform = !job.attributes.is_empty();
        if !transform && job.vertices.is_empty() || job.words.len() < STATE_WORDS {
            return Ok(false);
        }
        self.collect();
        let start = Instant::now();
        self.mirror(ram_len)?;
        self.apply(uploads)?;
        let state = &job.words[..STATE_WORDS];
        let vertex = VertexKey::of(transform, job.program.as_ref());
        let Some(pipeline) = self.pipeline(state, &vertex) else { return Ok(false) };
        let w = |i: usize| state[at::SURFACE + i] as i32;
        let clip = (w(5).max(0), w(6).max(0), w(7), w(8));
        let fr = |i: usize| state[at::FRAGMENT + i];
        let (ckey, zkey) = Self::keys(state);
        let depth_test = fr(8) != 0;
        let stencil_test = fr(11) != 0;
        let mask = fr(19);
        let uses_zeta = zkey.format != 0 && zkey.width().is_some() && (depth_test || stencil_test);
        let uses_color = ckey.width().is_some() && mask != 0;
        // The box of the vertices, inside the clip (all of the clip for
        // vertices the GPU transforms).
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for v in job.vertices.as_chunks::<VERTEX_FLOATS>().0 {
            x0 = x0.min(v[0]);
            y0 = y0.min(v[1]);
            x1 = x1.max(v[0]);
            y1 = y1.max(v[1]);
        }
        if transform {
            (x0, y0, x1, y1) = (clip.0 as f32, clip.1 as f32, clip.2 as f32, clip.3 as f32);
        }
        let bx0 = (x0.floor() as i32).max(clip.0);
        let by0 = (y0.floor() as i32).max(clip.1);
        let bx1 = (x1.ceil() as i32).min(clip.2);
        let by1 = (y1.ceil() as i32).min(clip.3);
        if bx0 > bx1 || by0 > by1 || clip.2 < clip.0 || clip.3 < clip.1 {
            return Ok(true);
        }
        self.make_room()?;
        // Textures (and anything else read), then the surfaces. The
        // zeta surface the draw tests is in the reads too: it is the
        // draw's own image here.
        let own = |k: SurfaceKey, used: bool| used.then(|| k.range(clip.3.max(0) as u32 + 1));
        let mine = [own(ckey, uses_color), own(zkey, uses_zeta)];
        let reads: Vec<(u32, u32)> = job
            .reads
            .iter()
            .copied()
            .filter(|&(a, n)| {
                let (a, n) = (u64::from(a), u64::from(n));
                !mine.iter().flatten().any(|&(b, m)| a >= b && a + n <= b + m)
            })
            .collect();
        self.store_read(&reads)?;
        let targets = self
            .targets((uses_color.then_some(ckey), uses_zeta.then_some(zkey)), clip.3 as u32 + 1)?;
        let Some((color, depth, (aw, ah))) = targets else {
            self.prepare += start.elapsed();
            return Ok(true);
        };
        let sx0 = clip.0.min(aw as i32) as u32;
        let sy0 = clip.1.min(ah as i32) as u32;
        let sx1 = ((clip.2 + 1).max(0) as u32).min(aw);
        let sy1 = ((clip.3 + 1).max(0) as u32).min(ah);
        if sx0 >= sx1 || sy0 >= sy1 {
            self.prepare += start.elapsed();
            return Ok(true);
        }
        let zmax = if uses_zeta { zkey.depth_max() } else { 16_777_215.0 };
        let mut fixed = fixed_state(state, (sx0, sy0, sx1 - sx0, sy1 - sy0), uses_zeta, zmax);
        if transform {
            (fixed.cull, fixed.front) = culling(state);
        }
        // The state and vertices (and constants, shared while the same).
        let batch = self.batch();
        // Words; records (vertices in screen space) are RECORD bytes.
        let record = RECORD / 4;
        let words = |blob: &Vec<u32>| blob.len() as u32;
        batch.blob.resize(batch.blob.len().next_multiple_of(record), 0);
        let state_at = words(&batch.blob);
        batch.blob.extend_from_slice(state);
        let (mut constants_at, mut attributes_at, mut indices_at) = (0, 0, 0);
        let (first, count);
        if transform {
            let constants = job.constants.clone().unwrap_or_default();
            constants_at = match &batch.constants {
                Some((c, at)) if std::sync::Arc::ptr_eq(c, &constants) => *at,
                _ => {
                    let at = words(&batch.blob);
                    batch.blob.extend(constants.iter().flatten().map(|f| f.to_bits()));
                    batch.blob.resize(batch.blob.len() + (192 - constants.len().min(192)) * 4, 0);
                    batch.constants = Some((constants, at));
                    at
                }
            };
            attributes_at = words(&batch.blob);
            batch.blob.extend(job.attributes.iter().map(|f| f.to_bits()));
            indices_at = words(&batch.blob);
            batch.blob.extend_from_slice(&job.indices);
            (first, count) = (0, job.indices.len() as u32);
        } else {
            batch.blob.resize(batch.blob.len().next_multiple_of(record), 0);
            first = (batch.blob.len() / record) as u32;
            batch.blob.extend(job.vertices.iter().map(|f| f.to_bits()));
            count = (job.vertices.len() / VERTEX_FLOATS) as u32;
        }
        batch.draws += 1;
        // Vertices the GPU transforms come out in pixels, the others are in
        // samples already.
        let (across, down) = if transform { samples(state[at::SURFACE + 4]) } else { (1.0, 1.0) };
        let mut push = [0u8; 32];
        for (k, v) in [
            state_at,
            constants_at,
            attributes_at,
            indices_at,
            (aw as f32 / across).to_bits(),
            (ah as f32 / down).to_bits(),
            (1.0 / zmax).to_bits(),
            u32::from(job.varying) | u32::from(job.arrays) << 16,
        ]
        .into_iter()
        .enumerate()
        {
            push[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        self.render(color, depth, Command::Draw { pipeline, push, state: fixed, first, count });
        let rect = (bx0.max(0) as u32, by0.max(0) as u32, bx1.max(0) as u32, by1.max(0) as u32);
        if uses_color {
            self.dirty(color, rect)?;
        }
        if uses_zeta {
            self.dirty(depth, rect)?;
        }
        self.draws += 1;
        self.prepare += start.elapsed();
        if self.batch.as_ref().is_some_and(|b| b.draws >= BATCH) {
            self.submit_batch()?;
        }
        Ok(true)
    }

    /// A clear; false if this renderer cannot do it.
    pub(crate) fn clear(
        &mut self,
        job: &ClearJob,
        uploads: &[Upload],
        ram_len: usize,
    ) -> Result<bool, Error> {
        if job.words.len() < STATE_WORDS {
            return Ok(false);
        }
        let channels = (job.flags >> 4) & 0xF;
        if channels != 0 && channels != 0xF {
            // Some channels only: the NV2A clears RAM.
            return Ok(false);
        }
        let start = Instant::now();
        self.mirror(ram_len)?;
        self.apply(uploads)?;
        let state = &job.words[..STATE_WORDS];
        let (ckey, zkey) = Self::keys(state);
        let color = channels != 0 && ckey.width().is_some();
        let zeta = job.flags & 3 != 0 && zkey.format != 0 && zkey.width().is_some();
        let (x0, y0, x1, y1) = job.rect;
        if !color && !zeta || x0 > x1 || y0 > y1 {
            return Ok(true);
        }
        self.make_room()?;
        let targets = self.targets((color.then_some(ckey), zeta.then_some(zkey)), y1 + 1)?;
        let Some((ci, zi, (aw, ah))) = targets else { return Ok(true) };
        let (x1, y1) = ((x1 + 1).min(aw), (y1 + 1).min(ah));
        if x0 >= x1 || y0 >= y1 {
            return Ok(true);
        }
        let v = job.color;
        let unit = |shift: u32| ((v >> shift) & 0xFF) as f32 / 255.0;
        let z = job.zeta;
        let (depth, stencil) = if zkey.format == 1 {
            ((z & 0xFFFF) as f32 / 65535.0, None)
        } else {
            ((z >> 8) as f32 / 16_777_215.0, Some(z & 0xFF))
        };
        self.render(
            ci,
            zi,
            Command::Clear {
                rect: (x0, y0, x1 - x0, y1 - y0),
                color: color.then(|| [unit(16), unit(8), unit(0), unit(24)]),
                depth: (zeta && job.flags & 1 != 0).then_some(depth),
                stencil: if zeta && job.flags & 2 != 0 { stencil } else { None },
            },
        );
        let rect = (x0, y0, x1 - 1, y1 - 1);
        if color {
            self.dirty(ci, rect)?;
        }
        if zeta {
            self.dirty(zi, rect)?;
        }
        self.clears += 1;
        self.prepare += start.elapsed();
        Ok(true)
    }

    /// Submits the batch, if any, without waiting for it.
    fn submit_batch(&mut self) -> Result<(), Error> {
        let Some(batch) = self.batch.take() else { return Ok(()) };
        if batch.ops.is_empty() {
            return Ok(());
        }
        let start = Instant::now();
        // The states and vertices go after the uploads in staging, and to
        // the device first.
        let mut blob_at = None;
        if !batch.blob.is_empty() {
            let need = batch.blob.len() * 4;
            if self.data.as_ref().is_none_or(|d| (d.size() as usize) < need) {
                self.vulkan.wait()?;
                self.data = None;
                self.data = Some(
                    self.vulkan
                        .buffer(need.next_power_of_two().max(1 << 16) as u64, Memory::Device)?,
                );
            }
            // After the uploads if there is room, else in a buffer of its
            // own.
            let after = batch.used.next_multiple_of(256);
            let (staging, at) = match batch.staging {
                Some(s) if after + need <= self.staging[s].size() as usize => (s, after),
                taken => (self.staging_besides(need, taken)?, 0),
            };
            self.staging[staging].write_words(at, &batch.blob);
            blob_at = Some((staging, at as u64, need as u64));
        }
        // Scratch room for zeta conversions.
        let scratch_need = batch
            .ops
            .iter()
            .map(|op| match op {
                Op::Load(_, k, (_, _, w, h)) | Op::Store(_, k, (_, _, w, h)) if k.zeta => {
                    let n = u64::from(*w) * u64::from(*h);
                    n * 4 + n.div_ceil(4) * 4
                }
                _ => 0,
            })
            .max()
            .unwrap_or(0);
        if scratch_need > 0 && self.scratch.as_ref().is_none_or(|s| s.size() < scratch_need) {
            self.vulkan.wait()?;
            self.scratch = None;
            self.scratch =
                Some(self.vulkan.buffer(scratch_need.next_power_of_two(), Memory::Device)?);
        }
        let float_depth = u32::from(self.vulkan.depth_is_float());
        let Self {
            vulkan,
            pipelines,
            color_load,
            color_store,
            zeta_load,
            zeta_store,
            copy,
            staging,
            data,
            scratch,
            surfaces,
            dummies,
            ..
        } = self;
        let copy = copy.as_ref().expect("made by the first draw");
        let image = |r: ImageRef| -> &Image {
            match r {
                ImageRef::Surface(i) => &surfaces[i].image,
                ImageRef::Retired(i) => &batch.retired[i],
                ImageRef::Dummy(i) => &dummies[i],
            }
        };
        // Push constants and commands live as long as the steps.
        let mut pushes: Vec<[u8; SURFACE_IMMEDIATES as usize]> = Vec::new();
        let mut command_lists: Vec<Vec<RenderCommand>> = Vec::new();
        for op in &batch.ops {
            match op {
                Op::Load(_, key, rect) | Op::Store(_, key, rect) => {
                    let (x, y, w, h) = *rect;
                    let stencil = u64::from(w * h);
                    let words = [
                        key.base,
                        key.pitch,
                        key.format,
                        key.swizzle.0,
                        key.swizzle.1,
                        x,
                        y,
                        w,
                        h,
                        stencil as u32,
                        float_depth,
                    ];
                    let mut p = [0u8; SURFACE_IMMEDIATES as usize];
                    for (k, v) in words.iter().enumerate() {
                        p[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    pushes.push(p);
                }
                Op::Render { commands, .. } => {
                    command_lists.push(
                        commands
                            .iter()
                            .map(|c| match *c {
                                Command::Draw { pipeline, ref push, state, first, count } => {
                                    RenderCommand::Draw {
                                        pipeline: &pipelines[pipeline],
                                        immediates: push,
                                        state,
                                        first,
                                        count,
                                    }
                                }
                                Command::Clear { rect, color, depth, stencil } => {
                                    RenderCommand::Clear { rect, color, depth, stencil }
                                }
                            })
                            .collect(),
                    );
                }
                Op::Upload(_) => {}
            }
        }
        let data_buffer = data.as_ref();
        let just_copy: [&Buffer; 1] = [copy];
        let copy_scratch: [&Buffer; 2] = [copy, scratch.as_ref().unwrap_or(copy)];
        let color_images: Vec<[&Image; 1]> = batch
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::Load(r, k, _) | Op::Store(r, k, _) if !k.zeta => Some([image(*r)]),
                _ => None,
            })
            .collect();
        let mut color_at = 0;
        let mut steps: Vec<Step> = Vec::with_capacity(batch.ops.len() * 3 + 1);
        if let Some((s, at, size)) = blob_at {
            steps.push(Step::Copy {
                from: &staging[s],
                from_offset: at,
                to: data_buffer.expect("made above"),
                to_offset: 0,
                size,
            });
        }
        let (mut pi, mut ci) = (0, 0);
        let render_buffers: [&Buffer; 2] = [copy, data_buffer.unwrap_or(copy)];
        for op in &batch.ops {
            match op {
                Op::Upload(range) => {
                    let s = batch.staging.expect("uploads have staging");
                    steps.push(Step::Copies {
                        from: &staging[s],
                        to: copy,
                        regions: &batch.regions[range.clone()],
                    });
                }
                Op::Load(r, key, (_, _, w, h)) => {
                    let push = &pushes[pi];
                    pi += 1;
                    let img = image(*r);
                    if key.zeta {
                        let scratch = scratch.as_ref().expect("made above");
                        let n = u64::from(*w) * u64::from(*h);
                        steps.push(Step::Dispatch {
                            pipeline: zeta_load,
                            buffers: &copy_scratch,
                            immediates: push,
                            groups: n.div_ceil(4).div_ceil(64) as u32,
                        });
                        let (x, y) = pushes_xy(push);
                        steps.push(Step::BufferToImage {
                            from: scratch,
                            offset: 0,
                            to: img,
                            aspect: Aspect::Depth,
                            rect: (x, y, *w, *h),
                        });
                        steps.push(Step::BufferToImage {
                            from: scratch,
                            offset: n * 4,
                            to: img,
                            aspect: Aspect::Stencil,
                            rect: (x, y, *w, *h),
                        });
                    } else {
                        steps.push(Step::DispatchImages {
                            pipeline: color_load,
                            buffers: &just_copy,
                            images: &color_images[color_at],
                            immediates: push,
                            groups: (w.div_ceil(8), h.div_ceil(8)),
                        });
                        color_at += 1;
                    }
                }
                Op::Store(r, key, (_, _, w, h)) => {
                    let push = &pushes[pi];
                    pi += 1;
                    let img = image(*r);
                    if key.zeta {
                        let scratch = scratch.as_ref().expect("made above");
                        let n = u64::from(*w) * u64::from(*h);
                        let (x, y) = pushes_xy(push);
                        steps.push(Step::ImageToBuffer {
                            from: img,
                            aspect: Aspect::Depth,
                            rect: (x, y, *w, *h),
                            to: scratch,
                            offset: 0,
                        });
                        steps.push(Step::ImageToBuffer {
                            from: img,
                            aspect: Aspect::Stencil,
                            rect: (x, y, *w, *h),
                            to: scratch,
                            offset: n * 4,
                        });
                        steps.push(Step::Dispatch {
                            pipeline: zeta_store,
                            buffers: &copy_scratch,
                            immediates: push,
                            groups: n.div_ceil(4).div_ceil(64) as u32,
                        });
                    } else {
                        steps.push(Step::DispatchImages {
                            pipeline: color_store,
                            buffers: &just_copy,
                            images: &color_images[color_at],
                            immediates: push,
                            groups: (w.div_ceil(8), h.div_ceil(8)),
                        });
                        color_at += 1;
                    }
                }
                Op::Render { color, depth, .. } => {
                    let list = &command_lists[ci];
                    ci += 1;
                    steps.push(Step::Render {
                        color: image(*color),
                        depth: image(*depth),
                        buffers: &render_buffers,
                        commands: list,
                    });
                }
            }
        }
        let result = vulkan.submit_async(&steps);
        drop(steps);
        self.device += start.elapsed();
        self.submissions += 1;
        // Replaced images go once nothing uses them (their drop waits);
        // the vectors' room is kept for the next batch.
        let Batch { mut blob, mut regions, mut ops, .. } = batch;
        blob.clear();
        regions.clear();
        ops.clear();
        self.spare = (blob, regions, ops);
        result
    }

    /// Stores every surface with draws RAM lacks, waits for the device and
    /// reads back `ranges` (merged, from the front): their bytes.
    pub(crate) fn flush_pending(&mut self, ranges: &[(u32, u32)]) -> Result<Vec<Upload>, Error> {
        for i in 0..self.surfaces.len() {
            self.store(ImageRef::Surface(i))?;
        }
        self.submit_batch()?;
        if ranges.is_empty() || self.copy.is_none() {
            return Ok(Vec::new());
        }
        let start = Instant::now();
        let total: usize = ranges.iter().map(|&(_, n)| n as usize).sum();
        let readback = self.readback.as_ref().map_or(0, |b| b.size() as usize);
        if readback < total {
            self.vulkan.wait()?;
            self.readback = None;
            self.readback = Some(
                self.vulkan.buffer(total.next_power_of_two().max(PAGE) as u64, Memory::Readback)?,
            );
        }
        let mut regions = Vec::with_capacity(ranges.len());
        let mut back = 0u64;
        for &(a, n) in ranges {
            regions.push((u64::from(a), back, u64::from(n)));
            back += u64::from(n);
        }
        let (copy, readback) = (
            self.copy.as_ref().expect("checked above"),
            self.readback.as_ref().expect("made above"),
        );
        self.vulkan.submit(&[Step::Copies { from: copy, to: readback, regions: &regions }])?;
        let copying = Instant::now();
        self.device += copying - start;
        let mut out = Vec::with_capacity(ranges.len());
        let mut back = 0;
        for &(a, n) in ranges {
            let mut bytes = vec![0; n as usize];
            readback.read(back, &mut bytes);
            back += n as usize;
            out.push(Upload { addr: a, bytes });
        }
        self.read_back += copying.elapsed();
        self.downloaded += total as u64;
        self.flushes += 1;
        Ok(out)
    }

    /// Drops what an error left behind: draws not submitted.
    pub(crate) fn abandon(&mut self) {
        self.batch = None;
    }

    pub(crate) fn stats(&self) -> String {
        format!(
            "graphics pipeline: {} draws and {} clears in {} submissions, {} read-backs, {} shaders \
             (built in {:.2} s), {} surfaces; preparing {:.2} s, waiting for the device {:.2} s, \
             copying back {:.2} s; the device busy {:.2} s; {} MiB uploaded, {} MiB read back",
            self.draws,
            self.clears,
            self.submissions,
            self.flushes,
            self.pipelines.len(),
            self.compile.as_secs_f64(),
            self.surfaces.len(),
            self.prepare.as_secs_f64(),
            self.device.as_secs_f64(),
            self.read_back.as_secs_f64(),
            self.vulkan.busy(),
            self.uploaded >> 20,
            self.downloaded >> 20,
        )
    }
}

impl Surface {
    fn overlaps_range(&self, range: (u64, u64)) -> bool {
        self.key.overlaps(self.rows, range)
    }
}

/// The rectangle's corner a surface conversion's push constants hold.
fn pushes_xy(push: &[u8; SURFACE_IMMEDIATES as usize]) -> (u32, u32) {
    let w = |k: usize| u32::from_le_bytes(push[4 * k..4 * k + 4].try_into().expect("4 bytes"));
    (w(5), w(6))
}

/// A draw's fixed-function state: blending, the write mask, depth and
/// stencil, from its state words; `scissor` where it may draw; `zmax` its
/// zeta format's largest depth.
fn fixed_state(state: &[u32], scissor: Rect, zeta: bool, zmax: f32) -> FixedState {
    let fr = |i: usize| state[at::FRAGMENT + i];
    let factor = |f: u32| match f {
        0 => vk::BlendFactor::ZERO,
        0x300 => vk::BlendFactor::SRC_COLOR,
        0x301 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        0x302 => vk::BlendFactor::SRC_ALPHA,
        0x303 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        0x304 => vk::BlendFactor::DST_ALPHA,
        0x305 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        0x306 => vk::BlendFactor::DST_COLOR,
        0x307 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        0x308 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        0x8001 => vk::BlendFactor::CONSTANT_COLOR,
        0x8002 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        0x8003 => vk::BlendFactor::CONSTANT_ALPHA,
        0x8004 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        _ => vk::BlendFactor::ONE,
    };
    let op = match fr(7) {
        0x8007 => vk::BlendOp::MIN,
        0x8008 => vk::BlendOp::MAX,
        0x800A => vk::BlendOp::SUBTRACT,
        0x800B => vk::BlendOp::REVERSE_SUBTRACT,
        _ => vk::BlendOp::ADD,
    };
    let blend = (fr(3) != 0).then(|| {
        let (s, d) = (factor(fr(4)), factor(fr(5)));
        vk::ColorBlendEquationEXT {
            src_color_blend_factor: s,
            dst_color_blend_factor: d,
            color_blend_op: op,
            src_alpha_blend_factor: s,
            dst_alpha_blend_factor: d,
            alpha_blend_op: op,
        }
    });
    let c = fr(6);
    let unit = |shift: u32| ((c >> shift) & 0xFF) as f32 / 255.0;
    let m = fr(19);
    let mut write_mask = vk::ColorComponentFlags::empty();
    for (bit, flag) in [
        (0x1_0000, vk::ColorComponentFlags::R),
        (0x100, vk::ColorComponentFlags::G),
        (1, vk::ColorComponentFlags::B),
        (0x100_0000, vk::ColorComponentFlags::A),
    ] {
        if m & bit != 0 {
            write_mask |= flag;
        }
    }
    let compare = |f: u32| match f & 7 {
        0 => vk::CompareOp::NEVER,
        1 => vk::CompareOp::LESS,
        2 => vk::CompareOp::EQUAL,
        3 => vk::CompareOp::LESS_OR_EQUAL,
        4 => vk::CompareOp::GREATER,
        5 => vk::CompareOp::NOT_EQUAL,
        6 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::ALWAYS,
    };
    let stencil_op = |o: u32| match o {
        0 => vk::StencilOp::ZERO,
        0x1E01 => vk::StencilOp::REPLACE,
        0x1E02 => vk::StencilOp::INCREMENT_AND_CLAMP,
        0x1E03 => vk::StencilOp::DECREMENT_AND_CLAMP,
        0x150A => vk::StencilOp::INVERT,
        0x8507 => vk::StencilOp::INCREMENT_AND_WRAP,
        0x8508 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    };
    let depth_test = (zeta && fr(8) != 0).then(|| compare(fr(9)));
    let stencil = (zeta && fr(11) != 0).then(|| {
        (
            compare(fr(13)),
            [stencil_op(fr(16)), stencil_op(fr(17)), stencil_op(fr(18))],
            fr(15),
            fr(12),
            fr(14),
        )
    });
    // The clip range clamps depth: in the fragment shader where it is
    // narrower than the zeta format's (see `fragment::key`); the viewport
    // keeps depth as it is.
    let _ = zmax;
    FixedState {
        scissor,
        depth_range: (0.0, 1.0),
        blend,
        blend_constants: [unit(16), unit(8), unit(0), unit(24)],
        write_mask,
        depth_test,
        depth_write: depth_test.is_some() && fr(10) != 0,
        stencil,
        cull: vk::CullModeFlags::NONE,
        front: vk::FrontFace::COUNTER_CLOCKWISE,
    }
}

/// Samples across and down a pixel of a surface format's anti-aliasing mode
/// (bits 15-12).
fn samples(format: u32) -> (f32, f32) {
    match (format >> 12) & 0xF {
        1 => (2.0, 1.0),
        2 => (2.0, 2.0),
        _ => (1.0, 1.0),
    }
}

/// Culling for vertices the GPU transforms: from the state's words at
/// `SHADER + 12..15` (on, the face, the front face). A clockwise triangle
/// on the y-down screen has negative area for Vulkan, which calls it
/// clockwise too.
fn culling(state: &[u32]) -> (vk::CullModeFlags, vk::FrontFace) {
    let w = |i: usize| state[at::SHADER + i];
    let front =
        if w(14) == 0x900 { vk::FrontFace::CLOCKWISE } else { vk::FrontFace::COUNTER_CLOCKWISE };
    let cull = match (w(12) != 0, w(13)) {
        (false, _) => vk::CullModeFlags::NONE,
        (true, 0x404) => vk::CullModeFlags::FRONT,
        (true, 0x408) => vk::CullModeFlags::FRONT_AND_BACK,
        (true, _) => vk::CullModeFlags::BACK,
    };
    (cull, front)
}

const _: () = assert!(GRAPHICS_IMMEDIATES == 32, "the push constants above are 32 bytes");
