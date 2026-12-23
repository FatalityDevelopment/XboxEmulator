//! Drawing on another device: the boundary between the NV2A's geometry
//! path and a host renderer (`xbox-render`, Vulkan compute).
//!
//! The geometry path (vertex fetch, transform, primitive assembly and
//! triangle setup) stays here. A draw call's triangles, with the state the
//! pixel pipeline reads, are packed into a [`RasterJob`]: words laid out as
//! `shaders/draw.wgsl` reads them, the port of this crate's pixel pipeline
//! that the renderer runs on a GPU copy of RAM. The job also lists the
//! RAM it reads and writes, so the renderer moves only that.
//!
//! The software renderer stays the reference: a renderer may refuse any
//! job, and the draw is then done here as before.
//!
//! Layout (32-bit words; floats as their bits):
//!
//! | Words | Contents |
//! |---|---|
//! | 0–15 | triangle count; the box's x, y, width, height; its tiles across; where the bins start; at 7 the texture stages' setup, 9 words ([`crate::stages`]) |
//! | 16–31 | the colour surface (base, limit, offset, pitch, format, clip x0 y0 x1 y1), the zeta surface (base, limit, offset, pitch, format), a swizzled surface's width and height (0 for pitch-linear) |
//! | 32–47 | texture stage modes, shadow function, texture DMA bases A and B, fog on, mode, three parameters, clip min, clip max, whether clip max is set |
//! | 48–71 | the fragment tests and blending ([`crate::fragment`]) |
//! | 72–127 | the combiners ([`crate::combiner`]) |
//! | 128–383 | four texture units, 64 words each ([`crate::texture`]) |
//! | 384– | triangles, 96 words each: twice the area, the clipped box; at 8 the vertices' x and y (for the coverage test, as the software renderer does it); at 14 the planes, 27 of 3 words: depth, Q (1/w), and 1/w times colour (4), specular (4), fog and four texture coordinates (4 each), each as its gradient along x and y and its value at the first vertex (an attribute at a pixel is its plane over Q) |
//! | bins | for each tile of 8×8 pixels of the box (row-major), where its list starts, then where the last ends; then the lists: the triangles whose boxes touch the tile, in draw order |
//!
//! The shader runs a workgroup per tile, so each pixel looks only at the
//! triangles near it: a draw's pixels each tested every triangle before,
//! about five times the work of the boot's draws.

/// The SPIR-V of the pixel pipeline (`shaders/draw.wgsl`): three storage
/// buffers (RAM, the job, and RAM again, read only, for texture reads) and
/// 4 bytes of push constants (the first pixel of the dispatch).
pub const RASTER_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/draw.spv"));

/// The shared shader code (`shaders/lib/common.wgsl`): the job layout's
/// offsets, numeric conversions, swizzling.
pub const SHADER_COMMON: &str = include_str!("../shaders/lib/common.wgsl");

/// The texture units, fog and register combiners as WGSL
/// (`shaders/lib/shading.wgsl`), for renderers that build shaders at run
/// time; the includer defines `word`, `fword` and `rdt`.
pub const SHADER_SHADING: &str = include_str!("../shaders/lib/shading.wgsl");

/// The graphics renderer's fixed shaders, as SPIR-V words' bytes.
pub mod spirv {
    /// The vertex shader (`shaders/gfx_vertex.wgsl`).
    pub const VERTEX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gfx_vertex.spv"));
    /// RAM to a colour image and back, RAM to the depth-stencil scratch
    /// buffer and back (`shaders/surface_*.wgsl`).
    pub const COLOR_LOAD: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/surface_color_load.spv"));
    #[allow(missing_docs)]
    pub const COLOR_STORE: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/surface_color_store.spv"));
    #[allow(missing_docs)]
    pub const ZETA_LOAD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/surface_zeta_load.spv"));
    #[allow(missing_docs)]
    pub const ZETA_STORE: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/surface_zeta_store.spv"));
}

/// Invocations per workgroup of the shader: one per pixel of a tile.
pub const RASTER_WORKGROUP: u32 = 64;

/// A tile's side in pixels.
pub(crate) const TILE: i32 = 8;

/// Word offsets of the job's parts (mirrored by the shader).
pub(crate) mod at {
    pub(crate) const STAGES: usize = 7;
    pub(crate) const SURFACE: usize = 16;
    pub(crate) const SHADER: usize = 32;
    pub(crate) const FRAGMENT: usize = 48;
    pub(crate) const COMBINERS: usize = 72;
    pub(crate) const UNITS: usize = 128;
    pub(crate) const UNIT_WORDS: usize = 64;
    pub(crate) const TRIS: usize = 384;
    pub(crate) const TRI_WORDS: usize = 96;
    /// In a triangle: the vertices' x and y, then the planes.
    pub(crate) const POSITIONS: usize = 8;
    pub(crate) const PLANES: usize = 14;
}

/// The planes of a triangle in the job, in order (three words each).
pub(crate) mod plane {
    /// Depth, Q (1/w), then colour (4), specular (4), fog, and the four
    /// units' coordinates (4 each), each times 1/w.
    pub(crate) const COUNT: usize = 27;
}

/// The bins of a box at (`min_x`, `min_y`), `across` × `down` tiles, of
/// triangles with boxes `boxes` ((min x, max x, min y, max y), inside the
/// draw's box), appended to `w`: the tiles' list starts (relative to the
/// lists), the end, then the lists.
pub(crate) fn bins(
    w: &mut Vec<u32>,
    (min_x, min_y): (i32, i32),
    (across, down): (usize, usize),
    boxes: impl Iterator<Item = (i32, i32, i32, i32)> + Clone,
) {
    let tiles = across * down;
    let span =
        |lo: i32, hi: i32, at: i32| ((lo - at) / TILE) as usize..=((hi - at) / TILE) as usize;
    // Count, then place: the lists stay in draw order.
    let mut starts = vec![0u32; tiles + 1];
    for (x0, x1, y0, y1) in boxes.clone() {
        for ty in span(y0, y1, min_y) {
            for tx in span(x0, x1, min_x) {
                starts[ty * across + tx + 1] += 1;
            }
        }
    }
    for i in 0..tiles {
        starts[i + 1] += starts[i];
    }
    let lists = w.len() + tiles + 1;
    w.extend_from_slice(&starts);
    w.resize(lists + starts[tiles] as usize, 0);
    let mut next = starts;
    for (t, (x0, x1, y0, y1)) in boxes.enumerate() {
        for ty in span(y0, y1, min_y) {
            for tx in span(x0, x1, min_x) {
                let at = &mut next[ty * across + tx];
                w[lists + *at as usize] = t as u32;
                *at += 1;
            }
        }
    }
}

/// One draw call for a host renderer.
#[derive(Debug, Clone, Default)]
pub struct RasterJob {
    /// The job, as the shader reads it.
    pub words: Vec<u32>,
    /// Invocations of the shader: [`RASTER_WORKGROUP`] per tile of the box
    /// (one per pixel; those past the box's edges do nothing).
    pub invocations: u32,
    /// RAM the draw reads: (address, length) ranges, inside RAM.
    pub reads: Vec<(u32, u32)>,
    /// RAM it may write (also read): the colour and zeta surfaces under its
    /// box.
    pub writes: Vec<(u32, u32)>,
    /// For a renderer that [takes vertices](Raster::takes_vertices): the
    /// triangles' vertices, three a triangle, [`VERTEX_FLOATS`] floats
    /// each (screen x and y, depth, 1/w, colour, specular colour, fog, 3
    /// unused, the four units' texture coordinates). The words then hold
    /// only the state (up to the triangles), with no triangle or bin.
    pub vertices: Vec<f32>,
    /// For a renderer that [transforms](Raster::takes_transforms): the
    /// vertices untransformed, as the vertex program sees its
    /// [`ATTRIBUTES`] four-float inputs, and the triangles as indices into
    /// them, three a triangle. The attributes the vertices share come
    /// first, all [`ATTRIBUTES`] of the first vertex; then each vertex's
    /// own values of those in [`RasterJob::varying`], in order. The state
    /// words then also say at `SHADER + 12..16` whether culling is on,
    /// the cull face, the front face (the GL enums) and, in bit 0,
    /// whether a vertex program runs, bit 1 whether there is a secondary
    /// colour (else black), bit 2 whether it keeps its alpha (else 1).
    /// Positions come out in pixels: an anti-aliased surface (bits 15–12
    /// of its format) has more samples than that.
    pub attributes: Vec<f32>,
    /// A bit per attribute whose value differs between the vertices (see
    /// [`RasterJob::attributes`]).
    pub varying: u16,
    /// The vertices are in the vertex arrays, which the renderer reads
    /// from RAM (in [`RasterJob::reads`]) itself: the indices are into
    /// them, the attributes hold the sixteen current values, then for each
    /// attribute its array's RAM address, stride and format (the
    /// SET_VERTEX_DATA_ARRAY_FORMAT word) and a zero, as float bits; the
    /// arrays are those in [`RasterJob::varying`].
    pub arrays: bool,
    /// See [`RasterJob::attributes`].
    pub indices: Vec<u32>,
    /// The vertex program (its instructions from the start slot to the
    /// final one), if one runs; else the fixed-function transform (the
    /// composite matrix, constants 0 to 3).
    pub program: Option<std::sync::Arc<Vec<[u32; 4]>>>,
    /// The 192 constant vectors (shared while unchanged).
    pub constants: Option<std::sync::Arc<Vec<[f32; 4]>>>,
}

/// Attributes per vertex in [`RasterJob::attributes`] (four floats each).
pub const ATTRIBUTES: usize = 16;

/// Floats per vertex in [`RasterJob::vertices`].
pub const VERTEX_FLOATS: usize = 32;

/// A CLEAR_SURFACE for a renderer that [takes
/// vertices](Raster::takes_vertices).
#[derive(Debug, Clone, Default)]
pub struct ClearJob {
    /// The state as in a [`RasterJob`] (the surfaces at
    /// [`at::SURFACE`](crate::host)).
    pub words: Vec<u32>,
    /// The rectangle (x0, y0, x1, y1, inclusive), inside the clip.
    pub rect: (u32, u32, u32, u32),
    /// The method's flags: bit 0 depth, bit 1 stencil, bits 4 to 7 the
    /// colour's R, G, B and A.
    pub flags: u32,
    /// The colour clear value (A8R8G8B8).
    pub color: u32,
    /// The zeta clear value (Z24S8, or Z16 in the low bits).
    pub zeta: u32,
    /// The RAM it writes (rows of the surfaces).
    pub writes: Vec<(u32, u32)>,
}

/// A renderer on another device.
///
/// A draw may leave its results (the bytes of its job's `writes` it
/// changed) on the device: RAM has them after [`Raster::flush`]. The NV2A
/// flushes before anything else reads or writes bytes a renderer
/// [holds](Raster::holds) (its software drawing, clears, vertex fetch, a
/// semaphore release); after a push buffer run the console does, before
/// the CPU, a DMA, the display or a save state touches them (see
/// `Nv2a::holds`). Meanwhile the device draws while the CPU runs.
pub trait Raster: Send {
    /// Draws `job` into `ram` (reading and writing only its ranges); false
    /// if it cannot, and the software renderer draws it instead.
    fn draw(&mut self, job: RasterJob, ram: &mut [u8]) -> bool;

    /// Brings `ram` up to date with every draw so far.
    fn flush(&mut self, _ram: &mut [u8]) {}

    /// Brings back into RAM what draws wrote in `address..address +
    /// length` (at least: by default, everything), leaving the rest held.
    fn flush_range(&mut self, ram: &mut [u8], _address: u32, _length: u32) {
        self.flush(ram);
    }

    /// Whether draws may have changed `address..address + length` without
    /// RAM having it yet.
    fn holds(&self, _address: u32, _length: u32) -> bool {
        false
    }

    /// Whether draws may have changed any of RAM without RAM having it yet.
    fn holding(&self) -> bool {
        false
    }

    /// The RAM draws may have changed without RAM having it yet, as
    /// page-aligned (address, length) runs; by default all of it while
    /// [holding](Raster::holding).
    fn held(&self) -> Vec<(u32, u32)> {
        if self.holding() { vec![(0, !0xFFF)] } else { Vec::new() }
    }

    /// A push buffer run starts: the CPU may have written RAM since the
    /// last one (only pages the renderer holds are brought back first).
    fn begin_run(&mut self) {}

    /// Whether it takes draws as vertices ([`RasterJob::vertices`]) and
    /// clears ([`Raster::clear`]): a graphics pipeline, which also wants
    /// every draw, however small.
    fn takes_vertices(&self) -> bool {
        false
    }

    /// Whether it also transforms vertices ([`RasterJob::attributes`]):
    /// runs vertex programs, clips, culls and assembles triangles.
    fn takes_transforms(&self) -> bool {
        false
    }

    /// Clears; false if it cannot, and the NV2A clears RAM itself (after
    /// bringing back what the renderer holds there).
    fn clear(&mut self, _job: &ClearJob, _ram: &mut [u8]) -> bool {
        false
    }

    /// What it is, for reports: e.g. the device's name.
    fn name(&self) -> String;

    /// What it has done so far (draws, time spent), for reports.
    fn stats(&self) -> String {
        String::new()
    }
}

/// The geometry state's renderer, if any: not part of the console's state
/// (a clone or a loaded state has none until the host sets one again).
#[derive(Default)]
pub(crate) struct HostRaster(pub(crate) Option<Box<dyn Raster>>);

impl Clone for HostRaster {
    fn clone(&self) -> Self {
        Self(None)
    }
}

impl std::fmt::Debug for HostRaster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Some(r) => write!(f, "HostRaster({})", r.name()),
            None => f.write_str("HostRaster(none)"),
        }
    }
}

/// Clips `(address, length)` to RAM of `ram` bytes; `None` if nothing is
/// left.
pub(crate) fn clip(address: u64, length: u64, ram: usize) -> Option<(u32, u32)> {
    let end = (address + length).min(ram as u64);
    (address < end).then(|| (address as u32, (end - address) as u32))
}

#[cfg(test)]
mod tests {
    #[test]
    fn ranges_are_clipped_to_ram() {
        assert_eq!(super::clip(10, 20, 100), Some((10, 20)));
        assert_eq!(super::clip(90, 20, 100), Some((90, 10)));
        assert_eq!(super::clip(100, 20, 100), None);
        assert_eq!(super::clip(u64::from(u32::MAX), 8, 100), None);
    }

    #[test]
    fn bins_list_the_triangles_touching_each_tile_in_order() {
        let mut w = vec![7];
        // A 16×8 box at (8, 0): two tiles. Triangle 0 covers both, 1 only
        // the right one, 2 only the left one.
        let boxes = [(8, 23, 0, 7), (20, 21, 1, 2), (9, 15, 0, 7)];
        super::bins(&mut w, (8, 0), (2, 1), boxes.into_iter());
        assert_eq!(w, [7, 0, 2, 4, 0, 2, 0, 1]);
    }

    #[test]
    fn the_shader_is_built() {
        // SPIR-V's magic number.
        assert_eq!(&super::RASTER_SPIRV[..4], &0x0723_0203u32.to_le_bytes());
    }
}
