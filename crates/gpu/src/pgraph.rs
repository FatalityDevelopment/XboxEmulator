//! PGRAPH's geometry path for Kelvin: vertex attributes in, transformed
//! vertices assembled into primitives, triangles rasterized into the
//! colour surface.
//!
//! Vertices arrive through the immediate attribute methods, INLINE_ARRAY
//! (interleaved words decoded by the array formats) or DRAW_ARRAYS and
//! ARRAY_ELEMENT (fetched from vertex arrays through the vertex DMA
//! objects). Writing an attribute-0 (position) value that completes a
//! vertex emits it with the current values of the other attributes.
//!
//! Transform: in fixed-function mode [`crate::fixed`] lights the vertex,
//! generates its coordinates and multiplies its position by the composite
//! matrix (16 floats, row-major, column vector on the right), dividing by w
//! and adding the viewport offset, which gives screen coordinates. In program mode the vertex program ([`crate::vsh`]) runs
//! on the attributes; its oPos is already in screen space (XDK programs
//! end with their own viewport transform) and its w only weights
//! perspective correction; oD0 and oT0–oT3 give the colour and texture
//! coordinates. Either way the screen position keeps four bits of
//! fraction, the rest cut off, as the rasterizer's fixed point does.
//!
//! Anti-aliased surfaces (SET_SURFACE_FORMAT bits 15–12) have two or four
//! samples a pixel, as a buffer twice as wide, or as wide and as high. They
//! are drawn as such: every sample is shaded, and the game filters the
//! buffer down when it copies it to the screen.
//!
//! Rasterization: triangles, points (squares of the point size, 0x043C in
//! eighths, or per vertex) and one-pixel lines (strips and loops too), with
//! face culling, edge functions and the top-left fill rule, pixel centres
//! at +0.5; [`crate::setup`] has flat shading and polygon offset. The diffuse colour is interpolated perspective
//! correctly (through 1/w); depth linearly in screen space, in depth
//! buffer units as the Xbox's D3D composite matrix produces them, clamped
//! to the clip range. Fragments then go through [`crate::fragment`]: the
//! alpha, stencil and depth tests, blending and the colour write mask.
//!
//! Texture coordinates (attributes 9–12) and the secondary colour are
//! interpolated perspective correctly like the diffuse colour. Every
//! enabled texture unit is sampled and the register combiners
//! ([`crate::combiner`]) make the fragment's colour; until a driver
//! programs them, an enabled unit 0 modulates the diffuse colour (the D3D
//! default stage). Texture levels of detail come from the coordinates'
//! change across neighbouring pixel centres. Fog (0x029C mode, 0x02A4
//! enable, 0x09C0 parameters) turns the interpolated fog coordinate into a
//! factor the combiners read as the fog register's alpha; the unprogrammed
//! path mixes the fog colour in itself.
//!
//! Culling (0x0308 enable, 0x039C face, 0x03A0 front face: 0x900 CW, 0x901
//! CCW) judges winding in y-down screen space; check the convention
//! against xemu.
//!
//! Reference: NV097 method names from nxdk's and xemu's `nv2a_regs.h`;
//! envytools "NV20 3D"; the D3D8 vertex formats.

use crate::combiner::{Combiners, Inputs};
use crate::fixed::Fixed;
use crate::fragment::Fragment;
use crate::pfifo::DmaObject;
use crate::setup::Setup;
use crate::stages::{self, mode};
use crate::texture::{UNITS, Unit};
use crate::vsh::VertexProgram;
use std::cell::Cell;

/// Attribute slots.
pub(crate) mod attr {
    pub(crate) const POSITION: usize = 0;
    pub(crate) const WEIGHT: usize = 1;
    pub(crate) const NORMAL: usize = 2;
    pub(crate) const DIFFUSE: usize = 3;
    pub(crate) const SPECULAR: usize = 4;
    pub(crate) const FOG: usize = 5;
    pub(crate) const POINT_SIZE: usize = 6;
    pub(crate) const BACK_DIFFUSE: usize = 7;
    pub(crate) const BACK_SPECULAR: usize = 8;
    pub(crate) const TEXTURE0: usize = 9;
    pub(crate) const COUNT: usize = 16;
}

/// Primitive types (SET_BEGIN_END).
pub(crate) mod prim {
    pub(crate) const POINTS: u32 = 1;
    pub(crate) const LINES: u32 = 2;
    pub(crate) const LINE_LOOP: u32 = 3;
    pub(crate) const LINE_STRIP: u32 = 4;
    pub(crate) const TRIANGLES: u32 = 5;
    pub(crate) const TRIANGLE_STRIP: u32 = 6;
    pub(crate) const TRIANGLE_FAN: u32 = 7;
    pub(crate) const QUADS: u32 = 8;
    pub(crate) const QUAD_STRIP: u32 = 9;
    pub(crate) const POLYGON: u32 = 10;
}

/// The smallest w kept: triangles are cut where they cross it.
const NEAR_W: f32 = 1e-4;

/// Whether a vertex is in front of the camera (w above [`NEAR_W`]).
fn in_front(v: &Vertex) -> bool {
    v.w_inv.is_finite() && v.w_inv > 0.0 && v.w_inv < 1.0 / NEAR_W
}

/// `v`'s values that vary linearly across a triangle before the divide by
/// w: its position times w, w, and its attributes.
fn homogeneous(v: &Vertex) -> [f32; 4] {
    let w = 1.0 / v.w_inv;
    [v.x * w, v.y * w, v.z * w, w]
}

/// The vertex `t` of the way from `a` to `b`, interpolated before the
/// divide by w (as the hardware clips).
fn lerp_vertex(a: &Vertex, b: &Vertex, t: f32) -> Vertex {
    let (ha, hb) = (homogeneous(a), homogeneous(b));
    let h: [f32; 4] = std::array::from_fn(|i| ha[i] + (hb[i] - ha[i]) * t);
    let m = |p: f32, q: f32| p + (q - p) * t;
    let m4 = |p: [f32; 4], q: [f32; 4]| std::array::from_fn(|i| m(p[i], q[i]));
    Vertex {
        x: h[0] / h[3],
        y: h[1] / h[3],
        z: h[2] / h[3],
        w_inv: 1.0 / h[3],
        color: m4(a.color, b.color),
        specular: m4(a.specular, b.specular),
        tex: std::array::from_fn(|u| m4(a.tex[u], b.tex[u])),
        fog: m(a.fog, b.fog),
    }
}

/// Cuts triangle `t` (some of it behind the camera) at w = [`NEAR_W`],
/// appending what is in front as triangles (a fan). A vertex behind the
/// camera divided by its negative w lands on the wrong side of the screen,
/// so without this such triangles turn into huge ones across it.
fn clip_near(t: [Vertex; 3], out: &mut Vec<[Vertex; 3]>) {
    let w = |v: &Vertex| {
        if v.w_inv.is_finite() && v.w_inv != 0.0 { 1.0 / v.w_inv } else { f32::NEG_INFINITY }
    };
    let mut poly: Vec<Vertex> = Vec::with_capacity(4);
    for i in 0..3 {
        let (a, b) = (&t[i], &t[(i + 1) % 3]);
        let (wa, wb) = (w(a), w(b));
        let (ina, inb) = (wa >= NEAR_W, wb >= NEAR_W);
        if ina {
            poly.push(*a);
        }
        if ina != inb && wa.is_finite() && wb.is_finite() {
            poly.push(lerp_vertex(a, b, (NEAR_W - wa) / (wb - wa)));
        }
    }
    for i in 2..poly.len() {
        out.push([poly[0], poly[i - 1], poly[i]]);
    }
}

/// A transformed vertex: screen position and colour.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Vertex {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) z: f32,
    /// 1/w, for perspective-correct interpolation.
    pub(crate) w_inv: f32,
    /// RGBA, 0–1.
    pub(crate) color: [f32; 4],
    /// The secondary (specular) colour.
    pub(crate) specular: [f32; 4],
    /// Texture coordinates (s, t, r, q) per unit.
    pub(crate) tex: [[f32; 4]; UNITS],
    /// The fog coordinate.
    pub(crate) fog: f32,
}

/// What few draws need of a vertex: its colours on a back face (two-sided
/// lighting) and its size as a point.
#[derive(Debug, Clone, Copy)]
struct Extra {
    back: [[f32; 4]; 2],
    size: f32,
}

/// A screen coordinate as the rasterizer has it, in sixteenths of a pixel.
fn subpixel(v: f32) -> f32 {
    (v * 16.0).trunc() / 16.0
}

/// RAM a draw reads and RAM it may write: (address, length) ranges.
type Touched = (Vec<(u32, u32)>, Vec<(u32, u32)>);

/// Where and how to draw: the colour surface.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Surface {
    pub(crate) base: u32,
    pub(crate) limit: u32,
    pub(crate) offset: u32,
    pub(crate) pitch: u32,
    pub(crate) format: u32,
    /// Inclusive clip rectangle, in samples.
    pub(crate) x0: i32,
    pub(crate) y0: i32,
    pub(crate) x1: i32,
    pub(crate) y1: i32,
    /// The zeta (depth/stencil) surface: base, limit, offset, pitch, and
    /// format (0 none, 1 Z16, 2 Z24S8).
    pub(crate) z_base: u32,
    pub(crate) z_limit: u32,
    pub(crate) z_offset: u32,
    pub(crate) z_pitch: u32,
    pub(crate) z_format: u32,
    /// A swizzled surface's size (both buffers are laid out in Morton
    /// order, the pitches unused); `None` for a pitch-linear one.
    pub(crate) swizzle: Option<(u32, u32)>,
}

impl Surface {
    /// Samples across and down a pixel, by the surface format's
    /// anti-aliasing mode (bits 15–12).
    pub(crate) fn samples(format: u32) -> (u32, u32) {
        match (format >> 12) & 0xF {
            1 => (2, 1),
            2 => (2, 2),
            _ => (1, 1),
        }
    }

    /// Moves a vertex from pixels to samples.
    fn place(&self, v: &mut Vertex) {
        let (across, down) = Self::samples(self.format);
        v.x *= across as f32;
        v.y *= down as f32;
    }

    /// The largest depth value of the zeta format.
    pub(crate) fn depth_max(&self) -> u32 {
        if self.z_format == 1 { 0xFFFF } else { 0xFF_FFFF }
    }

    /// A pixel's byte offset in a buffer of `pitch` and `bpp` bytes per
    /// pixel.
    pub(crate) fn pixel_offset(&self, x: u32, y: u32, pitch: u32, bpp: u32) -> u32 {
        match self.swizzle {
            Some((w, h)) => crate::texture::swizzle(x, y, w, h) * bpp,
            None => y * pitch + x * bpp,
        }
    }

    /// A colour pixel's address and size, if it is inside the surface's
    /// limit.
    fn color_at(&self, x: i32, y: i32) -> Option<(usize, usize)> {
        let bpp = color_bpp(self.format) as u32;
        let off = self.offset + self.pixel_offset(x as u32, y as u32, self.pitch, bpp);
        if off.saturating_add(bpp - 1) > self.limit {
            return None;
        }
        Some((self.base.wrapping_add(off) as usize, bpp as usize))
    }

    /// Bytes per zeta pixel (`None` without a zeta surface).
    pub(crate) fn zeta_bpp(&self) -> Option<usize> {
        match self.z_format {
            1 => Some(2),
            2 => Some(4),
            _ => None,
        }
    }

    fn zeta_at(&self, x: i32, y: i32) -> Option<(usize, usize)> {
        let bpp = self.zeta_bpp()? as u32;
        let off = self.z_offset + self.pixel_offset(x as u32, y as u32, self.z_pitch, bpp);
        if off.saturating_add(bpp - 1) > self.z_limit {
            return None;
        }
        Some((self.z_base.wrapping_add(off) as usize, bpp as usize))
    }

    /// The depth and stencil at a pixel.
    pub(crate) fn read_zeta(&self, ram: &[u8], x: i32, y: i32) -> Option<(u32, u32)> {
        let (at, n) = self.zeta_at(x, y)?;
        ram.get(at..at + n).map(decode_zeta)
    }

    /// Writes depth and/or stencil at a pixel.
    pub(crate) fn write_zeta(
        &self,
        ram: &mut [u8],
        x: i32,
        y: i32,
        depth: Option<u32>,
        stencil: Option<u32>,
    ) {
        let Some((at, n)) = self.zeta_at(x, y) else { return };
        if let Some(b) = ram.get_mut(at..at + n) {
            encode_zeta(b, depth, stencil);
        }
    }
}

/// What the geometry path has done since power-on, for diagnostics: where
/// a draw's work went (see [`crate::Nv2a::draw_stats`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DrawStats {
    /// BEGIN_END pairs (primitives started).
    pub primitives: u64,
    /// Vertices emitted.
    pub vertices: u64,
    /// Triangles set up.
    pub triangles: u64,
    /// Triangles with no area (or a non-finite one).
    pub degenerate: u64,
    /// Triangles culled.
    pub culled: u64,
    /// Triangles whose bounding box misses the surface's clip.
    pub off_surface: u64,
    /// Pixels covered and shaded.
    pub fragments: u64,
    /// Fragments the alpha, depth or stencil test rejected.
    pub rejected: u64,
    /// Pixels written to the colour surface.
    pub written: u64,
    /// The last vertices emitted: x, y, z, 1/w.
    pub last_vertices: Vec<[f32; 4]>,
    /// Their input positions (attribute 0) and first texture coordinates.
    pub last_inputs: Vec<([f32; 4], [f32; 4])>,
    /// Primitives drawn per colour surface: (address, format) -> count.
    pub targets: std::collections::BTreeMap<(u32, u32), u64>,
    /// The colour surface as now set: its address in RAM (DMA base plus
    /// offset), pitch, format and clip (x, y, width, height).
    pub color_surface: (u32, u32, u32, [i32; 4]),
    /// The zeta surface: address, pitch and format (0 none).
    pub zeta_surface: (u32, u32, u32),
}

/// How many vertices [`DrawStats::last_vertices`] keeps.
const LAST_VERTICES: usize = 12;

/// Counters the rasterizer bumps through `&self`.
/// One write to a watched pixel, for diagnostics (a pixel history): the
/// primitive that made it, the colour there before, the fragment's inputs
/// and combiner output, and the colour after blending and the masks.
#[derive(Debug, Clone, PartialEq)]
pub struct PixelWrite {
    /// The primitive's number (DrawStats::primitives when it began).
    pub primitive: u64,
    /// The colour before the write.
    pub before: [f32; 4],
    /// The fragment's diffuse colour.
    pub primary: [f32; 4],
    /// The specular colour.
    pub secondary: [f32; 4],
    /// The four texture stages' coordinates (s, t, r, q).
    pub coords: [[f32; 4]; UNITS],
    /// The four texture stages' results.
    pub textures: [[f32; 4]; UNITS],
    /// The combiners' output, before blending.
    pub source: [f32; 4],
    /// The colour after the write.
    pub after: [f32; 4],
    /// The drawing state that made it, in words: the texture stages and
    /// the combiners.
    pub state: String,
    /// The vertex program that transformed it (empty in fixed function),
    /// from its start slot to its final instruction, and the constants.
    pub program: Vec<[u32; 4]>,
    /// The vertex program constants (empty in fixed function).
    pub constants: Vec<[f32; 4]>,
}

/// Draw calls whose triangles' bounding boxes add up to at least this many
/// pixels are drawn on all cores.
const PARALLEL_PIXELS: usize = 16 * 1024;

/// The most writes a pixel history keeps.
const HISTORY: usize = 512;

#[derive(Debug, Clone, Default)]
struct Counters {
    triangles: Cell<u64>,
    degenerate: Cell<u64>,
    culled: Cell<u64>,
    off_surface: Cell<u64>,
    fragments: Cell<u64>,
    rejected: Cell<u64>,
    written: Cell<u64>,
}

fn bump(c: &Cell<u64>) {
    c.set(c.get() + 1);
}

/// The geometry state.
#[derive(Debug, Clone)]
pub(crate) struct Geometry {
    stats: DrawStats,
    counters: Counters,
    /// The watched pixel's address and its writes.
    watch: Option<u32>,
    /// The draw size from which drawing uses all cores.
    parallel_pixels: usize,
    history: std::cell::RefCell<Vec<PixelWrite>>,
    attrs: [[f32; 4]; attr::COUNT],
    array_format: [u32; attr::COUNT],
    array_offset: [u32; attr::COUNT],
    pub(crate) dma_vertex: [DmaObject; 2],
    /// Unused: keeps the place of what older versions saved in states (the
    /// composite matrix is in the constants).
    composite: [f32; 16],
    program_mode: bool,
    primitive: u32,
    vertices: Vec<Vertex>,
    /// The vertices' extras, for draws that need them.
    extras: Vec<Extra>,
    inline: Vec<u32>,
    /// The current primitive's vertices untransformed, when the host
    /// renderer transforms them (`gpu`, decided at its start).
    raw: Vec<[[f32; 4]; attr::COUNT]>,
    gpu: bool,
    /// The current primitive's vertices as indices into the vertex
    /// arrays, while it has only those (DRAW_ARRAYS and ARRAY_ELEMENT) and
    /// the host renderer transforms them: the renderer then reads the
    /// arrays itself (see [`crate::host::RasterJob::arrays`]). Anything
    /// else a vertex comes from first fetches them as usual.
    indices: Vec<u32>,
    pub(crate) fragment: Fragment,
    combiners: Combiners,
    program: VertexProgram,
    fixed: Fixed,
    setup: Setup,
    units: [Unit; UNITS],
    /// The texture context DMA objects A and B.
    pub(crate) dma_texture: [DmaObject; 2],
    fog_enabled: bool,
    fog_mode: u32,
    fog_params: [f32; 3],
    point_size: f32,
    /// SET_SHADER_STAGE_PROGRAM: each texture stage's mode, 5 bits each.
    shader_stages: u32,
    /// The stages' setup beside their modes.
    stage_setup: stages::Setup,
    /// SET_SHADOW_DEPTH_FUNC: a shadow map's comparison.
    shadow_func: u32,
    cull: bool,
    cull_face: u32,
    front_face: u32,
    clip_min: f32,
    clip_max: Option<f32>,
    /// A renderer on another device for big draws, and small ones into
    /// what it holds (see [`crate::host`]).
    pub(crate) raster: crate::host::HostRaster,
}

impl Default for Geometry {
    fn default() -> Self {
        let mut attrs = [[0.0, 0.0, 0.0, 1.0]; attr::COUNT];
        attrs[attr::DIFFUSE] = [1.0; 4];
        Self {
            stats: DrawStats::default(),
            counters: Counters::default(),
            watch: None,
            parallel_pixels: PARALLEL_PIXELS,
            history: std::cell::RefCell::default(),
            attrs,
            array_format: [0; attr::COUNT],
            array_offset: [0; attr::COUNT],
            dma_vertex: [DmaObject::default(); 2],
            composite: [0.0; 16],
            program_mode: false,
            primitive: 0,
            vertices: Vec::new(),
            extras: Vec::new(),
            inline: Vec::new(),
            raw: Vec::new(),
            gpu: false,
            indices: Vec::new(),
            fragment: Fragment::default(),
            combiners: Combiners::default(),
            program: VertexProgram::default(),
            fixed: Fixed::default(),
            setup: Setup::default(),
            units: [Unit::default(); UNITS],
            dma_texture: [DmaObject::default(); 2],
            fog_enabled: false,
            fog_mode: 0x2601,
            fog_params: [0.0, 0.0, 0.0],
            point_size: 1.0,
            shader_stages: 0,
            stage_setup: stages::Setup::default(),
            shadow_func: 0,
            cull: false,
            cull_face: 0x405,
            front_face: 0x901,
            clip_min: 0.0,
            clip_max: None,
            raster: crate::host::HostRaster::default(),
        }
    }
}

/// Unpacks four bytes to 0–1 floats (byte 0 first).
fn unorm4(v: u32) -> [f32; 4] {
    std::array::from_fn(|i| ((v >> (8 * i)) & 0xFF) as f32 / 255.0)
}

/// Vertex attribute types (SET_VERTEX_DATA_ARRAY_FORMAT bits 3–0; size in
/// 7–4, 0 for an unused attribute; stride in 31–8).
mod vtype {
    /// A D3D colour: one dword, 0xAARRGGBB.
    pub(super) const UB_D3D: u32 = 0;
    /// Signed shorts, normalized to −1–1.
    pub(super) const S1: u32 = 1;
    /// Floats.
    pub(super) const F: u32 = 2;
    /// Unsigned bytes, R G B A in memory order.
    pub(super) const UB_OGL: u32 = 4;
    /// Signed shorts, not normalized.
    pub(super) const S32K: u32 = 5;
    /// A packed normal: one dword of signed 11:11:10 components.
    pub(super) const CMP: u32 = 6;
}

/// A packed normal (11:11:10 signed, x in the low bits) to xyz.
fn cmp_normal(v: u32) -> [f32; 4] {
    let field = |shift: u32, bits: u32| {
        let raw = ((v >> shift) << (32 - bits)) as i32 >> (32 - bits);
        raw as f32 / ((1 << (bits - 1)) - 1) as f32
    };
    [field(0, 11), field(11, 11), field(22, 10), 1.0]
}

/// A signed short in the low half of `v`.
fn short(v: u32) -> f32 {
    f32::from(v as u16 as i16)
}

/// A D3D colour (0xAARRGGBB) to RGBA.
fn d3d_color(v: u32) -> [f32; 4] {
    let [b, g, r, a] = unorm4(v);
    [r, g, b, a]
}

impl Geometry {
    /// A geometry method; `surface` is where triangles go.
    /// Brings RAM up to date with the host renderer's draws: all of them,
    /// or (with a range) only if they may have written there.
    pub(crate) fn settle(&mut self, ram: &mut [u8], range: Option<(u32, u32)>) {
        if let Some(r) = self.raster.0.as_mut()
            && range.is_none_or(|(a, n)| r.holds(a, n))
        {
            r.flush(ram);
        }
    }

    pub(crate) fn method(&mut self, method: u32, v: u32, ram: &mut [u8], surface: &Surface) {
        let f = f32::from_bits(v);
        // A vertex from elsewhere, or attributes or arrays changing, in a
        // primitive kept as indices: its vertices so far are fetched
        // first.
        if !self.indices.is_empty()
            && matches!(method, 0x1500..=0x1AFC)
            && !matches!(method, 0x17F8 | 0x181C..=0x1824 | 0x17FC | 0x1800 | 0x1808 | 0x1810)
        {
            self.fetch_indexed(ram);
        }
        if self.fragment.method(method, v)
            || self.program.method(method, v)
            || self.combiners.method(method, v)
            || self.stage_setup.method(method, v)
            || self.fixed.method(method, v)
            || self.setup.method(method, v)
        {
            return;
        }
        match method {
            0x1B00..=0x1BFC => {
                let unit = ((method - 0x1B00) / 0x40) as usize;
                self.units[unit].write((method - 0x1B00) % 0x40, v);
            }
            0x029C => self.fog_mode = v,
            0x02A4 => self.fog_enabled = v != 0,
            0x09C0..=0x09C8 => self.fog_params[((method - 0x09C0) / 4) as usize] = f,
            0x043C => self.point_size = (v as f32 / 8.0).max(1.0),
            0x1E70 => self.shader_stages = v,
            0x1E6C => self.shadow_func = v,
            0x0308 => self.cull = v != 0,
            0x039C => self.cull_face = v,
            0x03A0 => self.front_face = v,
            0x0394 => self.clip_min = f,
            0x0398 => self.clip_max = Some(f),
            0x1500..=0x1508 => {
                let c = ((method - 0x1500) / 4) as usize;
                self.attrs[attr::POSITION][c] = f;
                if c == 2 {
                    self.attrs[attr::POSITION][3] = 1.0;
                    self.emit();
                }
            }
            0x1518..=0x1524 => {
                let c = ((method - 0x1518) / 4) as usize;
                self.attrs[attr::POSITION][c] = f;
                if c == 3 {
                    self.emit();
                }
            }
            0x1530..=0x16CC => self.immediate(method, v),
            0x1720..=0x175C => self.array_offset[((method - 0x1720) / 4) as usize] = v,
            0x1760..=0x179C => self.array_format[((method - 0x1760) / 4) as usize] = v,
            0x17FC => self.begin_end(v, ram, surface),
            0x1800 => self.array_element16(v, ram),
            0x1808 => self.array_vertex(v, ram),
            0x1810 => {
                let start = v & 0x00FF_FFFF;
                if self.by_index() {
                    self.indices.extend(start..=start + (v >> 24));
                } else {
                    for i in 0..=(v >> 24) {
                        self.fetch(start + i, ram);
                    }
                }
            }
            0x1818 => self.inline.push(v),
            0x1880..=0x18FC => {
                let (a, c) =
                    (((method - 0x1880) / 8) as usize, ((method - 0x1880) / 4 % 2) as usize);
                self.attrs[a][c] = f;
                if c == 1 {
                    self.attrs[a][2] = 0.0;
                    self.attrs[a][3] = 1.0;
                    if a == attr::POSITION {
                        self.emit();
                    }
                }
            }
            0x1900..=0x193C => {
                let a = ((method - 0x1900) / 4) as usize;
                self.attrs[a] = [short(v), short(v >> 16), 0.0, 1.0];
                if a == attr::POSITION {
                    self.emit();
                }
            }
            0x1980..=0x19FC => {
                let (a, half) =
                    (((method - 0x1980) / 8) as usize, ((method - 0x1980) / 4 % 2) as usize);
                self.attrs[a][2 * half] = short(v);
                self.attrs[a][2 * half + 1] = short(v >> 16);
                if a == attr::POSITION && half == 1 {
                    self.emit();
                }
            }
            0x1940..=0x197C => {
                let a = ((method - 0x1940) / 4) as usize;
                self.attrs[a] = unorm4(v);
                if a == attr::POSITION {
                    self.emit();
                }
            }
            0x1A00..=0x1AFC => {
                let (a, c) =
                    (((method - 0x1A00) / 16) as usize, ((method - 0x1A00) / 4 % 4) as usize);
                self.attrs[a][c] = f;
                if a == attr::POSITION && c == 3 {
                    self.emit();
                }
            }
            0x1E94 => self.program_mode = v & 3 == 2,
            _ => {}
        }
    }

    /// The methods that set one attribute's current value, other than the
    /// position's (0x1530–0x16CC).
    fn immediate(&mut self, method: u32, v: u32) {
        /// How the words of a method group give an attribute.
        #[derive(Clone, Copy)]
        enum Kind {
            /// This many floats; the components after them 0, 0, 1.
            Floats(usize),
            /// Two or four signed shorts, whole or as −1 to 1.
            Shorts(usize),
            Normalized,
            /// Bytes, 0 to 1, red lowest.
            Bytes,
            /// The same float in every component.
            All,
        }
        use Kind::{All, Bytes, Floats, Normalized, Shorts};
        // A texture unit's four groups from its first method on.
        let texture = |unit: usize, base: u32| match method - base {
            0x00..=0x04 => (base, attr::TEXTURE0 + unit, Floats(2)),
            0x08 => (base + 0x08, attr::TEXTURE0 + unit, Shorts(2)),
            _ => (base, attr::TEXTURE0 + unit, Floats(4)),
        };
        let (base, a, kind) = match method {
            0x1530..=0x1538 => (0x1530, attr::NORMAL, Floats(3)),
            0x1540..=0x1544 => (0x1540, attr::NORMAL, Normalized),
            0x1550..=0x155C => (0x1550, attr::DIFFUSE, Floats(4)),
            0x1560..=0x1568 => (0x1560, attr::DIFFUSE, Floats(3)),
            0x156C => (0x156C, attr::DIFFUSE, Bytes),
            0x1570..=0x157C => (0x1570, attr::SPECULAR, Floats(4)),
            0x1580..=0x1588 => (0x1580, attr::SPECULAR, Floats(3)),
            0x158C => (0x158C, attr::SPECULAR, Bytes),
            0x1590..=0x1598 => texture(0, 0x1590),
            0x15A0..=0x15AC => (0x15A0, attr::TEXTURE0, Floats(4)),
            0x15B0..=0x15B4 => (0x15B0, attr::TEXTURE0, Shorts(4)),
            0x15B8..=0x15C0 => texture(1, 0x15B8),
            0x15C8..=0x15D4 => (0x15C8, attr::TEXTURE0 + 1, Floats(4)),
            0x15D8..=0x15DC => (0x15D8, attr::TEXTURE0 + 1, Shorts(4)),
            0x15E0..=0x15E8 => texture(2, 0x15E0),
            0x15F0..=0x15FC => (0x15F0, attr::TEXTURE0 + 2, Floats(4)),
            0x1600..=0x1604 => (0x1600, attr::TEXTURE0 + 2, Shorts(4)),
            0x1608..=0x1610 => texture(3, 0x1608),
            0x1620..=0x162C => (0x1620, attr::TEXTURE0 + 3, Floats(4)),
            0x1630..=0x1634 => (0x1630, attr::TEXTURE0 + 3, Shorts(4)),
            0x1698 => (0x1698, attr::FOG, All),
            0x169C => (0x169C, attr::WEIGHT, Floats(1)),
            0x16A0..=0x16A4 => (0x16A0, attr::WEIGHT, Floats(2)),
            0x16B0..=0x16B8 => (0x16B0, attr::WEIGHT, Floats(3)),
            0x16C0..=0x16CC => (0x16C0, attr::WEIGHT, Floats(4)),
            _ => return,
        };
        let i = ((method - base) / 4) as usize;
        let value = &mut self.attrs[a];
        match kind {
            Floats(n) => {
                value[i] = f32::from_bits(v);
                value[n..].copy_from_slice(&[0.0, 0.0, 0.0, 1.0][n..]);
            }
            Shorts(n) => {
                value[2 * i] = short(v);
                value[2 * i + 1] = short(v >> 16);
                value[n..].copy_from_slice(&[0.0, 0.0, 0.0, 1.0][n..]);
            }
            Normalized => {
                value[2 * i] = (short(v) / 32767.0).max(-1.0);
                value[2 * i + 1] = (short(v >> 16) / 32767.0).max(-1.0);
            }
            Bytes => *value = unorm4(v),
            All => *value = [f32::from_bits(v); 4],
        }
    }

    /// Whether this primitive's vertices need their [`Extra`].
    fn wants_extras(&self) -> bool {
        self.fixed.two_sided() || self.primitive == prim::POINTS && self.fixed.sizes_points()
    }

    /// The current attributes as a transformed vertex.
    fn emit(&mut self) {
        self.stats.vertices += 1;
        if self.gpu {
            // The host renderer transforms it.
            self.raw.push(self.attrs);
            return;
        }
        let attrs = self.attrs;
        let (vertex, extra) = self.transform(&attrs);
        if self.wants_extras() {
            self.extras.push(extra);
        }
        if self.stats.last_vertices.len() == LAST_VERTICES {
            self.stats.last_vertices.remove(0);
        }
        self.stats.last_vertices.push([vertex.x, vertex.y, vertex.z, vertex.w_inv]);
        if self.stats.last_inputs.len() == LAST_VERTICES {
            self.stats.last_inputs.remove(0);
        }
        self.stats.last_inputs.push((self.attrs[attr::POSITION], self.attrs[attr::TEXTURE0]));
        self.vertices.push(vertex);
    }

    /// A vertex's attributes, transformed: by the vertex program, or the
    /// fixed-function pipeline.
    fn transform(&mut self, attrs: &[[f32; 4]; attr::COUNT]) -> (Vertex, Extra) {
        if self.program_mode {
            let out = self.program.run(attrs);
            let p = out[attr::POSITION];
            let w_inv = if p[3] == 0.0 { 1.0 } else { 1.0 / p[3] };
            let [color, specular] = self.fixed.finish([out[attr::DIFFUSE], out[attr::SPECULAR]]);
            let vertex = Vertex {
                x: subpixel(p[0]),
                y: subpixel(p[1]),
                z: p[2],
                w_inv,
                color,
                specular,
                fog: out[attr::FOG][0],
                tex: std::array::from_fn(|u| out[attr::TEXTURE0 + u]),
            };
            let back = [out[attr::BACK_DIFFUSE], out[attr::BACK_SPECULAR]];
            let size = Some(out[attr::POINT_SIZE][0]);
            let size = self.fixed.point_size(self.point_size, size, attrs, &[]);
            (vertex, Extra { back: self.fixed.finish(back), size })
        } else {
            let constants = self.program.constants();
            let out = self.fixed.run(attrs, constants, self.fog_enabled);
            let [x, y, z, w] = out.position;
            let [[color, specular], back] = out.colors;
            let vertex = Vertex {
                x: subpixel(x),
                y: subpixel(y),
                z,
                w_inv: 1.0 / w,
                color,
                specular,
                fog: out.fog,
                tex: out.tex,
            };
            let size = self.fixed.point_size(self.point_size, None, attrs, constants);
            (vertex, Extra { back, size })
        }
    }

    /// Whether the host renderer transforms the vertices of a primitive
    /// of type `primitive` (triangles of any kind, a renderer that can,
    /// no pixel watched, and no vertex program writing its constants,
    /// which only runs one vertex at a time here).
    fn gpu_transforms(&mut self, primitive: u32) -> bool {
        matches!(primitive, prim::TRIANGLES..=prim::POLYGON)
            && self.watch.is_none()
            && self.raster.0.as_ref().is_some_and(|r| r.takes_transforms())
            // Two-sided colours, flat ones and polygon offset are worked out
            // here, and so is most of the fixed-function pipeline.
            && !self.fixed.two_sided()
            && !self.setup.flat()
            && !self.setup.offsets()
            && (self.program_mode || self.fixed.plain(self.fog_enabled))
            && !(self.program_mode && self.program.writes_constants())
    }

    /// A draw whose vertices the host renderer reads from the vertex
    /// arrays: `vertices` are the indices into them, `indices` the
    /// triangles'.
    fn arrays_job(
        &mut self,
        vertices: &[u32],
        indices: Vec<u32>,
        s: &Surface,
        ram: usize,
    ) -> crate::host::RasterJob {
        let mut job = self.transform_job(&[], indices, s, ram);
        let (lo, hi) = vertices.iter().fold((u32::MAX, 0), |(l, h), &i| (l.min(i), h.max(i)));
        let mut attributes: Vec<f32> = Vec::with_capacity(attr::COUNT * 8);
        attributes.extend(self.attrs.iter().flatten());
        let mut descriptors = [0u32; attr::COUNT * 4];
        let mut mask = 0u16;
        for (a, base, stride, format) in self.arrays() {
            mask |= 1 << a;
            descriptors[a * 4..a * 4 + 3].copy_from_slice(&[base, stride, format]);
            let start = u64::from(base) + u64::from(lo) * u64::from(stride);
            let end = u64::from(base) + u64::from(hi) * u64::from(stride) + 16;
            job.reads.extend(crate::host::clip(start, end - start, ram));
        }
        attributes.extend(descriptors.iter().map(|&w| f32::from_bits(w)));
        job.attributes = attributes;
        job.varying = mask;
        job.arrays = true;
        job
    }

    /// A draw of untransformed vertices for the host renderer.
    fn transform_job(
        &mut self,
        raw: &[[[f32; 4]; attr::COUNT]],
        indices: Vec<u32>,
        s: &Surface,
        ram: usize,
    ) -> crate::host::RasterJob {
        use crate::host::at;
        let mut words = self.state_words(s);
        words[at::SHADER + 12..at::SHADER + 16].copy_from_slice(&[
            u32::from(self.cull),
            self.cull_face,
            self.front_face,
            u32::from(self.program_mode) | self.fixed.secondary() << 1,
        ]);
        let (reads, writes) = self.touches((s.x0, s.x1, s.y0, s.y1), s, ram);
        let (attributes, varying) = pack_attributes(raw);
        crate::host::RasterJob {
            words,
            invocations: 0,
            reads,
            writes,
            vertices: Vec::new(),
            attributes,
            varying,
            indices,
            arrays: false,
            program: self.program_mode.then(|| self.program.code_shared()),
            constants: Some(self.program.constants_shared()),
        }
    }

    /// Texture stage `u`'s shader mode.
    fn stage_mode(&self, u: usize) -> u32 {
        (self.shader_stages >> (5 * u)) & 0x1F
    }

    /// The read-only shading state, which threads can share.
    fn shader(&self) -> Shader<'_> {
        let modes: [u32; UNITS] = std::array::from_fn(|u| self.stage_mode(u));
        let watched = self.watch.is_some();
        let sampled: [bool; UNITS] =
            std::array::from_fn(|u| stages::samples(modes[u]) && self.units[u].enabled());
        let needs = Needs {
            specular: watched || self.combiners.programmed,
            fog: watched || self.fog_enabled,
            coords: std::array::from_fn(|u| {
                // DOT_RFLCT_DIFF on stage 2 also takes stage 3's dot.
                watched || modes[u] != 0 || u == 3 && modes[2] == mode::DOT_RFLCT_DIFF
            }),
            sampled,
            lod: std::array::from_fn(|u| {
                sampled[u] && stages::follows_coordinates(modes[u]) && self.units[u].uses_lod()
            }),
            kills: (0..UNITS)
                .any(|u| modes[u] == mode::CLIPPLANE || sampled[u] && self.units[u].kills()),
        };
        Shader {
            needs,
            units: &self.units,
            stages: self.shader_stages,
            setup: &self.stage_setup,
            dma: self.dma_texture,
            shadow_func: self.shadow_func,
            combiners: self.combiners.programmed.then(|| self.combiners.program()),
            fog_color: self.combiners.fog_color(),
            fragment: &self.fragment,
            fog: self.fog_enabled.then_some((self.fog_mode, self.fog_params)),
            clip: (self.clip_min, self.clip_max),
        }
    }

    /// Commits a shaded fragment to RAM: the tests, blending, the write
    /// masks, the counters and the pixel history.
    fn commit(&self, x: i32, y: i32, shaded: &Shaded, ram: &mut [u8], s: &Surface) {
        let result = commit_to(&self.fragment, shaded, &mut RamPixels { ram, s }, x, y, s.format);
        bump(&self.counters.fragments);
        let Commit::Written { before, src } = result else {
            bump(&self.counters.rejected);
            return;
        };
        bump(&self.counters.written);
        if let Some(at) = self.watch
            && pixel_address(s, x, y) == at
            && let Some(lit) = &shaded.lit
        {
            let mut history = self.history.borrow_mut();
            if history.len() < HISTORY {
                let after = RamPixels { ram, s }
                    .color(x, y)
                    .map_or([0.0; 4], |b| decode_color(b, s.format));
                let (_, program, constants) = self.program.snapshot();
                history.push(PixelWrite {
                    primitive: self.stats.primitives,
                    before,
                    primary: lit.frag.color,
                    secondary: lit.frag.specular,
                    coords: lit.frag.tex,
                    textures: lit.textures,
                    source: src,
                    after,
                    state: self.describe(),
                    program: if self.program_mode { program } else { Vec::new() },
                    constants: if self.program_mode { constants } else { Vec::new() },
                });
            }
        }
    }

    /// Shades and commits one fragment with no level of detail (points
    /// and lines).
    fn shade(
        &self,
        shader: &Shader<'_>,
        (x, y): (i32, i32),
        f: &Frag,
        ram: &mut [u8],
        s: &Surface,
    ) {
        let zeta = s.read_zeta(ram, x, y);
        let shaded = shader.shade(f.z, || *f, |_| [0.0; UNITS], ram, zeta, s);
        self.commit(x, y, &shaded, ram, s);
    }

    /// The vertex program and constants, for diagnostics.
    pub(crate) fn program(&self) -> (usize, Vec<[u32; 4]>, Vec<[f32; 4]>) {
        self.program.snapshot()
    }

    /// Watches the pixel at physical address `at` (or nothing), clearing
    /// its history.
    pub(crate) fn watch(&mut self, at: Option<u32>) {
        self.watch = at;
        self.history.get_mut().clear();
    }

    /// The texture stages and combiners in words, for the pixel history.
    fn describe(&self) -> String {
        let stages: Vec<String> = (0..UNITS)
            .map(|u| format!("{}:{}", self.stage_mode(u), self.units[u].describe()))
            .collect();
        format!(
            "arrays {}; stages {}; shadow func {}; vertex program {}; {}",
            (0..attr::COUNT)
                .filter(|&a| (self.array_format[a] >> 4) & 0xF != 0)
                .map(|a| {
                    let o = self.array_offset[a];
                    let dma = self.dma_vertex[usize::from(o & 0x8000_0000 != 0)];
                    format!(
                        "{a}:{:x}@{:08x}",
                        self.array_format[a],
                        dma.base.wrapping_add(o & 0x7FFF_FFFF)
                    )
                })
                .collect::<Vec<_>>()
                .join(" "),
            stages.join(" "),
            self.shadow_func,
            self.program_mode,
            self.combiners.describe()
        )
    }

    /// The writes to the watched pixel since it was watched.
    pub(crate) fn history(&self) -> Vec<PixelWrite> {
        self.history.borrow().clone()
    }

    /// The statistics so far.
    pub(crate) fn stats(&self) -> DrawStats {
        let c = &self.counters;
        DrawStats {
            triangles: c.triangles.get(),
            degenerate: c.degenerate.get(),
            culled: c.culled.get(),
            off_surface: c.off_surface.get(),
            fragments: c.fragments.get(),
            rejected: c.rejected.get(),
            written: c.written.get(),
            ..self.stats.clone()
        }
    }

    /// Whether the next array vertex may be kept as an index: the host
    /// renderer transforms this primitive and has had no other vertex.
    fn by_index(&self) -> bool {
        self.gpu && self.raw.is_empty() && self.inline.is_empty()
    }

    /// Replays the methods a save state does not hold (the final
    /// combiner's constants, the texture stages' setup), from Kelvin's
    /// method record `state` (indexed by method / 4).
    pub(crate) fn replay(&mut self, state: &[u32]) {
        for method in stages::Setup::METHODS {
            if let Some(&v) = state.get(method as usize / 4) {
                self.stage_setup.method(method, v);
            }
        }
        let fixed = Fixed::METHODS.into_iter().flat_map(|r| r.step_by(4));
        for method in fixed.chain(Setup::METHODS) {
            if let Some(&v) = state.get(method as usize / 4) {
                let _ = self.fixed.method(method, v) || self.setup.method(method, v);
            }
        }
        for (u, unit) in self.units.iter_mut().enumerate() {
            for reg in Unit::BUMP.step_by(4) {
                if let Some(&v) = state.get((0x1B00 + 0x40 * u + reg as usize) / 4) {
                    unit.write(reg, v);
                }
            }
        }
        for method in [0x1E20u32, 0x1E24] {
            if let Some(&v) = state.get(method as usize / 4) {
                self.combiners.method(method, v);
            }
        }
    }

    /// ARRAY_ELEMENT16 (0x1800): vertices `v & 0xFFFF` and `v >> 16`.
    pub(crate) fn array_element16(&mut self, v: u32, ram: &mut [u8]) {
        self.array_elements16(&[v], ram);
    }

    /// A run of ARRAY_ELEMENT16 parameters.
    pub(crate) fn array_elements16(&mut self, words: &[u32], ram: &mut [u8]) {
        if self.by_index() {
            self.indices.reserve(2 * words.len());
            for &v in words {
                self.indices.extend([v & 0xFFFF, v >> 16]);
            }
        } else {
            for &v in words {
                self.fetch(v & 0xFFFF, ram);
                self.fetch(v >> 16, ram);
            }
        }
    }

    /// Vertex `index` of the vertex arrays: kept as an index, or fetched.
    fn array_vertex(&mut self, index: u32, ram: &mut [u8]) {
        if self.by_index() {
            self.indices.push(index);
        } else {
            self.fetch(index, ram);
        }
    }

    /// Fetches the vertices kept as indices.
    fn fetch_indexed(&mut self, ram: &mut [u8]) {
        let indices = std::mem::take(&mut self.indices);
        for &i in &indices {
            self.fetch(i, ram);
        }
        self.indices = indices;
        self.indices.clear();
    }

    /// The vertex arrays in use: (attribute, RAM address, stride, format).
    fn arrays(&self) -> impl Iterator<Item = (usize, u32, u32, u32)> + '_ {
        (0..attr::COUNT).filter_map(|a| {
            let format = self.array_format[a];
            if (format >> 4) & 0xF == 0 {
                return None;
            }
            let offset = self.array_offset[a];
            let dma = self.dma_vertex[usize::from(offset & 0x8000_0000 != 0)];
            Some((a, dma.base.wrapping_add(offset & 0x7FFF_FFFF), format >> 8, format))
        })
    }

    /// Fetches vertex `index` from the vertex arrays and emits it.
    fn fetch(&mut self, index: u32, ram: &mut [u8]) {
        for a in 0..attr::COUNT {
            let format = self.array_format[a];
            let size = ((format >> 4) & 0xF) as usize;
            if size == 0 {
                continue;
            }
            let stride = format >> 8;
            let offset = self.array_offset[a];
            let dma = self.dma_vertex[usize::from(offset & 0x8000_0000 != 0)];
            let at =
                dma.base.wrapping_add(offset & 0x7FFF_FFFF).wrapping_add(index * stride) as usize;
            // Vertices drawn into by the host renderer (render to vertex
            // buffer) are brought back first.
            self.settle(ram, Some((at as u32, 4 * size as u32)));
            let ram = &*ram;
            let bytes = |n: usize| ram.get(at..at + n);
            let mut value = [0.0, 0.0, 0.0, 1.0];
            match format & 0xF {
                vtype::F => {
                    if let Some(b) = bytes(4 * size) {
                        for (c, v) in value.iter_mut().enumerate().take(size.min(4)) {
                            *v = f32::from_le_bytes([
                                b[4 * c],
                                b[4 * c + 1],
                                b[4 * c + 2],
                                b[4 * c + 3],
                            ]);
                        }
                    }
                }
                vtype::UB_D3D | vtype::UB_OGL | vtype::CMP => {
                    if let Some(b) = bytes(4) {
                        let word = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        value = match format & 0xF {
                            vtype::UB_D3D => d3d_color(word),
                            vtype::UB_OGL => unorm4(word),
                            _ => cmp_normal(word),
                        };
                    }
                }
                vtype::S1 | vtype::S32K => {
                    if let Some(b) = bytes(2 * size) {
                        for (c, v) in value.iter_mut().enumerate().take(size.min(4)) {
                            let s = f32::from(i16::from_le_bytes([b[2 * c], b[2 * c + 1]]));
                            *v = if format & 0xF == vtype::S1 { s / 32767.0 } else { s };
                        }
                    }
                }
                _ => {}
            }
            self.attrs[a] = value;
        }
        self.emit();
    }

    /// Decodes INLINE_ARRAY's words by the array formats.
    fn decode_inline(&mut self) {
        let words = std::mem::take(&mut self.inline);
        let mut i = 0;
        while i < words.len() {
            let mut consumed = 0;
            for a in 0..attr::COUNT {
                let format = self.array_format[a];
                let size = ((format >> 4) & 0xF) as usize;
                if size == 0 {
                    continue;
                }
                let mut value = [0.0, 0.0, 0.0, 1.0];
                let word = |k: usize| words.get(i + consumed + k).copied().unwrap_or(0);
                let n = match format & 0xF {
                    vtype::F => {
                        for (c, v) in value.iter_mut().enumerate().take(size.min(4)) {
                            *v = f32::from_bits(word(c));
                        }
                        size
                    }
                    vtype::UB_D3D => {
                        value = d3d_color(word(0));
                        1
                    }
                    vtype::UB_OGL => {
                        value = unorm4(word(0));
                        1
                    }
                    vtype::CMP => {
                        value = cmp_normal(word(0));
                        1
                    }
                    vtype::S1 | vtype::S32K => {
                        for (c, v) in value.iter_mut().enumerate().take(size.min(4)) {
                            let s = f32::from((word(c / 2) >> (16 * (c % 2))) as u16 as i16);
                            *v = if format & 0xF == vtype::S1 { s / 32767.0 } else { s };
                        }
                        size.div_ceil(2)
                    }
                    _ => size,
                };
                self.attrs[a] = value;
                consumed += n;
            }
            if consumed == 0 {
                break;
            }
            self.emit();
            i += consumed;
        }
    }

    /// SET_BEGIN_END: starts a primitive, or ends it and draws.
    fn begin_end(&mut self, v: u32, ram: &mut [u8], surface: &Surface) {
        if v != 0 {
            self.stats.primitives += 1;
            let target = (surface.base.wrapping_add(surface.offset), surface.format);
            *self.stats.targets.entry(target).or_insert(0) += 1;
            self.primitive = v;
            self.vertices.clear();
            self.extras.clear();
            self.inline.clear();
            self.raw.clear();
            self.gpu = self.gpu_transforms(v);
            return;
        }
        if !self.inline.is_empty() {
            self.decode_inline();
        }
        if self.gpu && !self.indices.is_empty() {
            let vertices = std::mem::take(&mut self.indices);
            let mut done = triangle_count(self.primitive, vertices.len()) == 0;
            if !done {
                let indices = triangle_list(self.primitive, vertices.len(), |i| vertices[i]);
                let job = self.arrays_job(&vertices, indices, surface, ram.len());
                let mut raster = self.raster.0.take();
                done = raster.as_deref_mut().is_some_and(|r| r.draw(job, ram));
                self.raster.0 = raster;
            }
            self.indices = vertices;
            if done {
                self.indices.clear();
                self.gpu = false;
                self.primitive = 0;
                return;
            }
            // Refused: fetched and drawn as usual.
            self.fetch_indexed(ram);
        }
        if std::mem::take(&mut self.gpu) {
            let raw = std::mem::take(&mut self.raw);
            if triangle_count(self.primitive, raw.len()) > 0 {
                let indices = triangle_list(self.primitive, raw.len(), |i| i as u32);
                let job = self.transform_job(&raw, indices, surface, ram.len());
                let mut raster = self.raster.0.take();
                let done = raster.as_deref_mut().is_some_and(|r| r.draw(job, ram));
                self.raster.0 = raster;
                if !done {
                    // Refused: transformed and drawn here after all.
                    let tris = triangle_indices(self.primitive, raw.len());
                    let vs: Vec<Vertex> = raw.iter().map(|a| self.transform(a).0).collect();
                    let mut raster = self.raster.0.take();
                    self.triangles(&vs, &tris, ram, surface, raster.as_deref_mut());
                    self.raster.0 = raster;
                }
            }
            self.raw = raw;
            self.raw.clear();
            self.primitive = 0;
            return;
        }
        let vs = std::mem::take(&mut self.vertices);
        let n = vs.len();
        match self.primitive {
            prim::POINTS | prim::LINES | prim::LINE_STRIP | prim::LINE_LOOP => {
                // Drawn here: the host renderer's draws land first.
                self.settle(ram, None);
            }
            _ => {}
        }
        match self.primitive {
            prim::POINTS => {
                for (i, v) in vs.iter().enumerate() {
                    let size = self.extras.get(i).map_or(self.point_size, |e| e.size);
                    self.point(v, size, ram, surface);
                }
            }
            prim::LINES | prim::LINE_STRIP | prim::LINE_LOOP => {
                let mut segments: Vec<(usize, usize)> = if self.primitive == prim::LINES {
                    (0..n / 2).map(|i| (2 * i, 2 * i + 1)).collect()
                } else {
                    (1..n).map(|i| (i - 1, i)).collect()
                };
                if self.primitive == prim::LINE_LOOP && n > 2 {
                    segments.push((n - 1, 0));
                }
                for (a, b) in segments {
                    let (mut p, mut q) = (vs[a], vs[b]);
                    if self.setup.flat() {
                        let from = &vs[self.setup.line_provoking((a, b))];
                        for v in [&mut p, &mut q] {
                            (v.color, v.specular) = (from.color, from.specular);
                        }
                    }
                    self.line(&p, &q, ram, surface);
                }
            }
            _ => {
                let tris = triangle_indices(self.primitive, n);
                let mut raster = self.raster.0.take();
                self.triangles(&vs, &tris, ram, surface, raster.as_deref_mut());
                self.raster.0 = raster;
            }
        }
        self.primitive = 0;
    }
}

/// How many triangles a primitive of `n` vertices makes.
fn triangle_count(primitive: u32, n: usize) -> usize {
    match primitive {
        prim::TRIANGLES => n / 3,
        prim::TRIANGLE_STRIP | prim::TRIANGLE_FAN | prim::POLYGON => n.saturating_sub(2),
        prim::QUADS => n / 4 * 2,
        prim::QUAD_STRIP => n.saturating_sub(2) / 2 * 2,
        _ => 0,
    }
}

/// Calls `f` with each triangle (vertex indices) of a primitive of `n`
/// vertices, in order.
fn for_each_triangle(primitive: u32, n: usize, mut f: impl FnMut([usize; 3])) {
    match primitive {
        prim::TRIANGLES => {
            for t in 0..n / 3 {
                f([3 * t, 3 * t + 1, 3 * t + 2]);
            }
        }
        prim::TRIANGLE_STRIP => {
            for i in 2..n {
                f(if i % 2 == 0 { [i - 2, i - 1, i] } else { [i - 1, i - 2, i] });
            }
        }
        prim::TRIANGLE_FAN | prim::POLYGON => {
            for i in 2..n {
                f([0, i - 1, i]);
            }
        }
        prim::QUADS => {
            for q in 0..n / 4 {
                f([4 * q, 4 * q + 1, 4 * q + 2]);
                f([4 * q, 4 * q + 2, 4 * q + 3]);
            }
        }
        prim::QUAD_STRIP => {
            for q in 0..n.saturating_sub(2) / 2 {
                let b = 2 * q;
                f([b, b + 1, b + 2]);
                f([b + 2, b + 1, b + 3]);
            }
        }
        _ => {}
    }
}

/// The triangles (vertex indices) of a primitive of `n` vertices.
fn triangle_indices(primitive: u32, n: usize) -> Vec<[usize; 3]> {
    let mut out = Vec::with_capacity(triangle_count(primitive, n));
    for_each_triangle(primitive, n, |t| out.push(t));
    out
}

/// The triangles of a primitive of `n` vertices as a flat index list,
/// each vertex index mapped through `map`, allocated once.
fn triangle_list(primitive: u32, n: usize, map: impl Fn(usize) -> u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(triangle_count(primitive, n) * 3);
    for_each_triangle(primitive, n, |t| out.extend(t.map(&map)));
    out
}

/// A fragment's interpolated values.
#[derive(Debug, Clone, Copy)]
struct Frag {
    color: [f32; 4],
    specular: [f32; 4],
    tex: [[f32; 4]; UNITS],
    /// The level of detail per unit (0 for points and lines).
    lod: [f32; UNITS],
    fog: f32,
    z: f32,
}

/// A fragment after shading, waiting for its tests and write.
struct Shaded {
    z: u32,
    zeta: Option<(u32, u32)>,
    /// `None` when the stencil or depth test already rejected it.
    lit: Option<Lit>,
    /// A texture stage dropped it: nothing of it is written.
    killed: bool,
}

/// A shaded fragment's colour and what made it.
struct Lit {
    color: [f32; 4],
    textures: [[f32; 4]; UNITS],
    frag: Frag,
}

/// `x.round() as u32` (halves away from zero, clamped to 0 and up) without
/// a call into the maths library.
fn round_u32(x: f32) -> u32 {
    let whole = x as u32;
    whole + u32::from(x - whole as f32 >= 0.5)
}

/// The state shading reads (textures, combiners, fog, the depth and stencil
/// setup), decoded once a draw: shared by the threads that shade one
/// triangle's rows.
struct Shader<'a> {
    units: &'a [Unit; UNITS],
    stages: u32,
    setup: &'a stages::Setup,
    dma: [DmaObject; 2],
    shadow_func: u32,
    /// The combiners, once a driver has set them up.
    combiners: Option<crate::combiner::Program>,
    fog_color: [f32; 4],
    fragment: &'a Fragment,
    /// Fog's mode and parameters, when fog is on.
    fog: Option<(u32, [f32; 3])>,
    /// The depth clip range (min, max or the zeta format's).
    clip: (f32, Option<f32>),
    /// What shading reads, worked out once a draw.
    needs: Needs,
}

/// The interpolated values a draw's shading reads: the others are left at
/// zero (all are worked out for a watched pixel's history).
#[derive(Clone, Copy)]
struct Needs {
    specular: bool,
    fog: bool,
    /// The units whose texture coordinates are read.
    coords: [bool; UNITS],
    /// The units that sample a texture.
    sampled: [bool; UNITS],
    /// The units that need a level of detail for it.
    lod: [bool; UNITS],
    /// Whether a texture stage may drop a fragment.
    kills: bool,
}

impl Shader<'_> {
    /// Texture stage `u`'s shader mode.
    fn stage_mode(&self, u: usize) -> u32 {
        (self.stages >> (5 * u)) & 0x1F
    }

    /// Whether texture stage `u` samples its (enabled) texture.
    fn samples(&self, u: usize) -> bool {
        self.needs.sampled[u]
    }

    /// Shades a fragment at `depth` over the depth and stencil `zeta`:
    /// unless the stencil or depth test rejects it already, its values
    /// (`frag` interpolates them), textures (at the level of detail `lod`
    /// gives) and colour. Reads RAM only.
    #[allow(clippy::too_many_arguments)]
    fn shade(
        &self,
        depth: f32,
        frag: impl FnOnce() -> Frag,
        lod: impl FnOnce(&Frag) -> [f32; UNITS],
        ram: &[u8],
        zeta: Option<(u32, u32)>,
        s: &Surface,
    ) -> Shaded {
        let z_max = self.clip.1.unwrap_or(s.depth_max() as f32);
        let z = round_u32(depth.clamp(self.clip.0, z_max));
        // Most hidden fragments fail the depth test: skip their shading.
        if self.fragment.fails_early(z, zeta, self.needs.kills) == Some(true) {
            return Shaded { z, zeta, lit: None, killed: false };
        }
        let mut f = frag();
        f.lod = lod(&f);
        // Most untextured draws have no stage at all.
        let textures = if self.stages == 0 {
            Some([[0.0, 0.0, 0.0, 1.0]; UNITS])
        } else {
            self.textures(&f, ram)
        };
        let Some(textures) = textures else {
            return Shaded { z, zeta, lit: None, killed: true };
        };
        let fog = self.fog.map_or(1.0, |(mode, params)| fog_factor(mode, params, f.fog));
        let mut color = f.color;
        if let Some(combiners) = &self.combiners {
            color = combiners.run(&Inputs { primary: color, secondary: f.specular, textures, fog });
        } else {
            if self.samples(0) {
                for (c, t) in color.iter_mut().zip(textures[0]) {
                    *c *= t;
                }
            }
            let fog_color = self.fog_color;
            for i in 0..3 {
                color[i] = fog_color[i] + (color[i] - fog_color[i]) * fog;
            }
        }
        Shaded { z, zeta, lit: Some(Lit { color, textures, frag: f }), killed: false }
    }

    /// The texture stages' colours for a fragment (see [`crate::stages`]);
    /// `None` when one of them drops it.
    fn textures(&self, f: &Frag, ram: &[u8]) -> Option<[[f32; 4]; UNITS]> {
        let mut out = [[0.0, 0.0, 0.0, 1.0]; UNITS];
        let mut dots = [0.0f32; UNITS];
        for u in 0..UNITS {
            let mode = self.stage_mode(u);
            let [s, t, r, q] = f.tex[u];
            if stages::dots(mode) {
                dots[u] = self.dot(u, u, f, &out);
            }
            // What the stages before found, for the modes of stages 2 and 3.
            let (first, second) = (dots[u.saturating_sub(2)], dots[u.saturating_sub(1)]);
            let mut luminance = 1.0;
            let mut cube = false;
            let at = match mode {
                0 => continue,
                mode::PASSTHRU => {
                    out[u] = f.tex[u].map(|c| c.clamp(0.0, 1.0));
                    continue;
                }
                mode::CLIPPLANE => {
                    if self.setup.clips(u, f.tex[u]) {
                        return None;
                    }
                    out[u] = [0.0; 4];
                    continue;
                }
                mode if !stages::samples(mode) => {
                    out[u] = [0.0; 4];
                    continue;
                }
                _ if !self.samples(u) => continue,
                mode::PROJECT2D | mode::PROJECT3D if !self.units[u].cube() => {
                    let q = if q == 0.0 { 1.0 } else { q };
                    if mode == mode::PROJECT3D && self.units[u].depth() {
                        let (r, func) = (r / q, self.shadow_func);
                        let lit = self.units[u].shadow(ram, self.dma, s / q, t / q, r, func);
                        out[u] = [lit; 4];
                        continue;
                    }
                    // PROJECT2D takes a volume's first slice.
                    [s / q, t / q, if mode == mode::PROJECT3D { r / q } else { 0.0 }]
                }
                mode::PROJECT2D | mode::PROJECT3D | mode::CUBEMAP => {
                    cube = true;
                    [s, t, r]
                }
                mode::BUMPENVMAP | mode::BUMPENVMAP_LUM => {
                    let from = self.setup.input(u);
                    let c = out[from];
                    let signed = self.signed(from);
                    let of = |i: usize| if signed[i] { c[i] } else { stages::signed8(c[i]) };
                    let [ds, dt] = self.units[u].bump(of(2), of(1));
                    if mode == mode::BUMPENVMAP_LUM {
                        luminance = self.units[u].luminance(c[0]);
                    }
                    [s + ds, t + dt, r]
                }
                mode::DOT_ST => [second, dots[u], 0.0],
                mode::DPNDNT_AR => {
                    let c = out[self.setup.input(u)];
                    [c[3], c[0], 0.0]
                }
                mode::DPNDNT_GB => {
                    let c = out[self.setup.input(u)];
                    [c[1], c[2], 0.0]
                }
                mode::DOT_STR_3D => [first, second, dots[u]],
                _ => {
                    cube = true;
                    match mode {
                        mode::DOT_RFLCT_DIFF => {
                            [second, dots[u], self.dot((u + 1).min(UNITS - 1), u, f, &out)]
                        }
                        mode::DOT_STR_CUBE => [first, second, dots[u]],
                        _ => {
                            let e = if mode == mode::DOT_RFLCT_SPEC {
                                [u.saturating_sub(2), u.saturating_sub(1), u].map(|k| f.tex[k][3])
                            } else {
                                self.setup.eye()
                            };
                            stages::reflect([first, second, dots[u]], e)
                        }
                    }
                }
            };
            let unit = &self.units[u];
            out[u] = if cube {
                unit.sample_cube(ram, self.dma, at, f.lod[u])
            } else {
                unit.sample(ram, self.dma, at, f.lod[u])
            };
            if mode == mode::BUMPENVMAP_LUM {
                for c in &mut out[u][..3] {
                    *c *= luminance;
                }
            }
            if !unit.keep(&mut out[u], self.setup.keys[u]) {
                return None;
            }
        }
        Some(out)
    }

    /// Stage `u`'s dot product: its (s, t, r) · its input's colour, among
    /// those of the stages before `done`.
    fn dot(&self, u: usize, done: usize, f: &Frag, colors: &[[f32; 4]; UNITS]) -> f32 {
        let from = self.setup.input(u).min(done.saturating_sub(1));
        let [r, g, b, _] = self.signed(from);
        let [x, y, z] = self.setup.operand(u, colors[from], [r, g, b]);
        let [s, t, p, _] = f.tex[u];
        s * x + t * y + p * z
    }

    /// Which channels (R, G, B, A) of stage `u`'s colour are signed.
    fn signed(&self, u: usize) -> [bool; 4] {
        if self.samples(u) { self.units[u].signed() } else { [false; 4] }
    }
}

/// The fog factor (1 = no fog) at a fog distance `c`, from the two
/// parameters the driver computed (the third is unused):
///
/// - linear: p0 + c × p1 − 1, with p1 = −1 / (end − start) and
///   p0 = 1 − end × p1;
/// - exponential: 2^(16 × c × p1) + p0 − 1.5, with
///   p1 = −density / (2 ln 256) and p0 = 1.5, that is e^(−c × density);
/// - exponential squared: 2^(−32 × (c × p1)²) + p0 − 1.5, with
///   p1 = −density / (2 √ln 256), that is e^(−(c × density)²).
///
/// The absolute modes take the factor's absolute value (as xemu does).
fn fog_factor(mode: u32, params: [f32; 3], c: f32) -> f32 {
    let x = c * params[1];
    let f = match mode {
        0x800 | 0x802 => (16.0 * x).exp2() + params[0] - 1.5,
        0x801 | 0x803 => (-32.0 * x * x).exp2() + params[0] - 1.5,
        _ => params[0] + x - 1.0,
    };
    let f = if matches!(mode, 0x802..=0x804) { f.abs() } else { f };
    f.clamp(0.0, 1.0)
}

/// Four values at weights (w0, w1, w2) of three vertices.
fn mix4(a: &[f32; 4], b: &[f32; 4], c: &[f32; 4], w: [f32; 3]) -> [f32; 4] {
    std::array::from_fn(|i| a[i] * w[0] + b[i] * w[1] + c[i] * w[2])
}

/// The values at weights (w0, w1, w2) of three vertices.
fn blend3([a, b, c]: [&Vertex; 3], w: [f32; 3], needs: &Needs) -> Frag {
    let mut f = Frag {
        color: mix4(&a.color, &b.color, &c.color, w),
        specular: [0.0; 4],
        tex: [[0.0; 4]; UNITS],
        lod: [0.0; UNITS],
        fog: 0.0,
        z: 0.0,
    };
    if needs.specular {
        f.specular = mix4(&a.specular, &b.specular, &c.specular, w);
    }
    if needs.fog {
        f.fog = a.fog * w[0] + b.fog * w[1] + c.fog * w[2];
    }
    for u in 0..UNITS {
        if needs.coords[u] {
            f.tex[u] = mix4(&a.tex[u], &b.tex[u], &c.tex[u], w);
        }
    }
    f
}

impl Geometry {
    /// Whether a triangle of (twice the signed) `area` shows its front. A
    /// positive area is clockwise on a y-down screen.
    fn faces_front(&self, area: f32) -> bool {
        (area > 0.0) == (self.front_face == 0x900)
    }

    /// Sets a triangle up for rasterizing — `None` when it is degenerate,
    /// culled or off the surface (counted).
    fn setup(&self, a: &Vertex, b: &Vertex, c: &Vertex, s: &Surface) -> Option<Tri> {
        bump(&self.counters.triangles);
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area == 0.0 || !area.is_finite() {
            bump(&self.counters.degenerate);
            return None;
        }
        if self.cull {
            let front = self.faces_front(area);
            let culled = match self.cull_face {
                0x404 => front,
                0x408 => true,
                _ => !front,
            };
            if culled {
                bump(&self.counters.culled);
                return None;
            }
        }
        // Orient so edge functions are >= 0 inside.
        let (b, c, area) = if area < 0.0 { (c, b, -area) } else { (b, c, area) };
        let min_x = a.x.min(b.x).min(c.x).floor().max(s.x0 as f32) as i32;
        let max_x = a.x.max(b.x).max(c.x).ceil().min(s.x1 as f32) as i32;
        let min_y = a.y.min(b.y).min(c.y).floor().max(s.y0 as f32) as i32;
        let max_y = a.y.max(b.y).max(c.y).ceil().min(s.y1 as f32) as i32;
        if min_x > max_x || min_y > max_y {
            bump(&self.counters.off_surface);
            return None;
        }
        Some(Tri { v: [*a, *b, *c], area, min_x, max_x, min_y, max_y })
    }

    /// Draws a draw call's triangles. With a host renderer, big ones go
    /// there, and so do small ones that touch what it holds (else it would
    /// have to be waited for and read back). Big ones drawn here go to all
    /// cores: the
    /// surface is cut into bands of rows, each band renders every triangle
    /// that touches it, in order, into its own copy of those pixels, and
    /// the copies go back to RAM — the same result as drawing them one by
    /// one, since each pixel belongs to one band.
    fn triangles(
        &self,
        vs: &[Vertex],
        tris: &[[usize; 3]],
        ram: &mut [u8],
        s: &Surface,
        raster: Option<&mut (dyn crate::host::Raster + 'static)>,
    ) {
        let mut clipped = Vec::new();
        let mut set: Vec<Tri> = Vec::with_capacity(tris.len());
        let two_sided = self.fixed.two_sided();
        // Most draws have none of these: their vertices go in as they are.
        let special = two_sided
            || self.setup.flat()
            || self.setup.offsets()
            || Surface::samples(s.format) != (1, 1);
        for &[a, b, c] in tris {
            let mut t = [vs[a], vs[b], vs[c]];
            let whole = t.iter().all(in_front);
            if !special {
                if whole {
                    set.extend(self.setup(&t[0], &t[1], &t[2], s));
                    continue;
                }
                clip_near(t, &mut clipped);
                for [p, q, r] in clipped.drain(..) {
                    set.extend(self.setup(&p, &q, &r, s));
                }
                continue;
            }
            // Each side's own triangles, and of those the ones that show it.
            for back in [false, true] {
                if back && !two_sided {
                    break;
                }
                let from = |i: usize| {
                    if self.setup.flat() {
                        self.setup.provoking(self.primitive, [a, b, c])
                    } else {
                        i
                    }
                };
                for (v, i) in t.iter_mut().zip([a, b, c]) {
                    let i = from(i);
                    (v.color, v.specular) = match self.extras.get(i) {
                        Some(extra) if back => (extra.back[0], extra.back[1]),
                        _ => (vs[i].color, vs[i].specular),
                    };
                }
                if whole {
                    clipped.push(t);
                } else {
                    clip_near(t, &mut clipped);
                }
                for mut p in clipped.drain(..) {
                    let [a, b, c] = &p;
                    let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                    if two_sided && self.faces_front(area) == back {
                        continue;
                    }
                    let deeper =
                        if self.setup.offsets() { self.setup.depth_offset(&p) } else { 0.0 };
                    for v in &mut p {
                        v.z += deeper;
                        s.place(v);
                    }
                    set.extend(self.setup(&p[0], &p[1], &p[2], s));
                }
            }
        }
        let pixels: usize = set.iter().map(Tri::pixels).sum();
        if let Some(raster) = raster
            && !set.is_empty()
        {
            let bounds = (
                set.iter().map(|t| t.min_x).min().unwrap_or(0),
                set.iter().map(|t| t.max_x).max().unwrap_or(-1),
                set.iter().map(|t| t.min_y).min().unwrap_or(0),
                set.iter().map(|t| t.max_y).max().unwrap_or(-1),
            );
            if raster.takes_vertices() && self.watch.is_none() {
                let touched = self.touches(bounds, s, ram.len());
                if raster.draw(self.vertex_job(&set, s, touched), ram) {
                    return;
                }
            }
            let (reads, writes) = self.touches(bounds, s, ram.len());
            // A small draw goes there too when it looks at what the
            // renderer holds: cheaper than waiting for it and reading back.
            let held = reads.iter().chain(&writes).any(|&(a, n)| raster.holds(a, n));
            if (pixels >= self.parallel_pixels || held)
                && self.watch.is_none()
                && raster.draw(self.raster_job(&set, bounds, s, (reads, writes)), ram)
            {
                return;
            }
            // Drawing here: the renderer's draws land first.
            if held {
                raster.flush(ram);
            }
        }
        let shader = self.shader();
        if pixels < self.parallel_pixels || self.watch.is_some() {
            for tri in &set {
                for y in tri.min_y..=tri.max_y {
                    let Some((x0, x1)) = tri.span(y) else { continue };
                    for x in x0..=x1 {
                        let Some((depth, p)) = tri.cover(x, y) else { continue };
                        let zeta = s.read_zeta(ram, x, y);
                        let frag = || tri.frag(depth, p, &shader.needs);
                        let lod = |f: &Frag| tri.lod(&shader, x, y, f);
                        let shaded = shader.shade(depth, frag, lod, ram, zeta, s);
                        self.commit(x, y, &shaded, ram, s);
                    }
                }
            }
            return;
        }
        use rayon::prelude::*;
        let min_y = set.iter().map(|t| t.min_y).min().unwrap_or(0);
        let max_y = set.iter().map(|t| t.max_y).max().unwrap_or(-1);
        let min_x = set.iter().map(|t| t.min_x).min().unwrap_or(0);
        let max_x = set.iter().map(|t| t.max_x).max().unwrap_or(-1);
        // About four bands per core, so the busy ones can be shared out.
        let rows = (max_y - min_y + 1) as usize;
        let per_band = rows.div_ceil(4 * rayon::current_num_threads()).max(1) as i32;
        let bands: Vec<(i32, i32)> = (min_y..=max_y)
            .step_by(per_band as usize)
            .map(|y0| (y0, (y0 + per_band - 1).min(max_y)))
            .filter(|&(y0, y1)| set.iter().any(|t| t.min_y <= y1 && t.max_y >= y0))
            .collect();
        let fragment = &self.fragment;
        let shared: &[u8] = ram;
        let done: Vec<Band> = bands
            .par_iter()
            .map(|&(y0, y1)| {
                let mut band = Band::new(s, min_x, max_x, y0, y1);
                for tri in set.iter().filter(|t| t.min_y <= y1 && t.max_y >= y0) {
                    for y in tri.min_y.max(y0)..=tri.max_y.min(y1) {
                        let Some((x0, x1)) = tri.span(y) else { continue };
                        for x in x0..=x1 {
                            let Some((depth, p)) = tri.cover(x, y) else { continue };
                            let mut px = BandPixels { band: &mut band, ram: shared, s };
                            let zeta = px.zeta(x, y).map(|b| decode_zeta(b));
                            let frag = || tri.frag(depth, p, &shader.needs);
                            let lod = |f: &Frag| tri.lod(&shader, x, y, f);
                            let shaded = shader.shade(depth, frag, lod, shared, zeta, s);
                            let result = commit_to(fragment, &shaded, &mut px, x, y, s.format);
                            band.count(&result);
                        }
                    }
                }
                band
            })
            .collect();
        for band in done {
            let [fragments, rejected, written] = band.counts;
            let add = |c: &Cell<u64>, n: u64| c.set(c.get() + n);
            add(&self.counters.fragments, fragments);
            add(&self.counters.rejected, rejected);
            add(&self.counters.written, written);
            band.write_back(ram, s);
        }
    }

    /// The job for a host renderer to draw `set` on `s` (see
    /// [`crate::host`] for the layout).
    /// The job of drawing `set` (inside `bounds`: min x, max x, min y, max
    /// y) for a host renderer, with what it touches ([`Self::touches`]).
    fn raster_job(
        &self,
        set: &[Tri],
        (min_x, max_x, min_y, max_y): (i32, i32, i32, i32),
        s: &Surface,
        (reads, writes): Touched,
    ) -> crate::host::RasterJob {
        use crate::host::at;
        let (width, height) = ((max_x - min_x + 1) as u32, (max_y - min_y + 1) as u32);
        let tile = crate::host::TILE as u32;
        let (across, down) = (width.div_ceil(tile), height.div_ceil(tile));
        let bins = at::TRIS + set.len() * at::TRI_WORDS;
        let mut w = self.state_words(s);
        w.resize(bins, 0);
        w[..7].copy_from_slice(&[
            set.len() as u32,
            min_x as u32,
            min_y as u32,
            width,
            height,
            across,
            bins as u32,
        ]);
        crate::host::bins(
            &mut w,
            (min_x, min_y),
            (across as usize, down as usize),
            set.iter().map(|t| (t.min_x, t.max_x, t.min_y, t.max_y)),
        );
        let f = f32::to_bits;
        for (i, t) in set.iter().enumerate() {
            let b = at::TRIS + i * at::TRI_WORDS;
            w[b..b + 5].copy_from_slice(&[
                f(t.area),
                t.min_x as u32,
                t.max_x as u32,
                t.min_y as u32,
                t.max_y as u32,
            ]);
            for (k, v) in t.v.iter().enumerate() {
                w[b + at::POSITIONS + 2 * k] = f(v.x);
                w[b + at::POSITIONS + 2 * k + 1] = f(v.y);
            }
            for (k, plane) in t.planes().iter().enumerate() {
                let o = b + at::PLANES + 3 * k;
                w[o..o + 3].copy_from_slice(&plane.map(f));
            }
        }
        let invocations = across * down * crate::host::RASTER_WORKGROUP;
        crate::host::RasterJob { words: w, invocations, reads, writes, ..Default::default() }
    }

    /// The state a host renderer needs, as the words of a job up to its
    /// triangles: the surfaces, the texture stages and fog, the fragment
    /// tests and blending, the combiners and the texture units.
    pub(crate) fn state_words(&self, s: &Surface) -> Vec<u32> {
        use crate::host::at;
        let mut w = vec![0u32; at::TRIS];
        let (sw, sh) = s.swizzle.unwrap_or((0, 0));
        w[at::SURFACE..at::SURFACE + 16].copy_from_slice(&[
            s.base,
            s.limit,
            s.offset,
            s.pitch,
            s.format,
            s.x0 as u32,
            s.y0 as u32,
            s.x1 as u32,
            s.y1 as u32,
            s.z_base,
            s.z_limit,
            s.z_offset,
            s.z_pitch,
            s.z_format,
            sw,
            sh,
        ]);
        self.stage_setup.encode(&mut w[at::STAGES..]);
        let f = f32::to_bits;
        w[at::SHADER..at::SHADER + 12].copy_from_slice(&[
            self.shader_stages,
            self.shadow_func,
            self.dma_texture[0].base,
            self.dma_texture[1].base,
            u32::from(self.fog_enabled),
            self.fog_mode,
            f(self.fog_params[0]),
            f(self.fog_params[1]),
            f(self.fog_params[2]),
            f(self.clip_min),
            f(self.clip_max.unwrap_or(0.0)),
            u32::from(self.clip_max.is_some()),
        ]);
        self.fragment.encode(&mut w[at::FRAGMENT..]);
        self.combiners.encode(&mut w[at::COMBINERS..]);
        for (u, unit) in self.units.iter().enumerate() {
            unit.encode(&mut w[at::UNITS + u * at::UNIT_WORDS..]);
        }
        w
    }

    /// A draw for a renderer that takes vertices: the state, and the
    /// triangles' vertices (oriented and culled by `setup`).
    fn vertex_job(
        &self,
        set: &[Tri],
        s: &Surface,
        (reads, writes): Touched,
    ) -> crate::host::RasterJob {
        let mut vertices = Vec::with_capacity(set.len() * 3 * crate::host::VERTEX_FLOATS);
        for t in set {
            for v in &t.v {
                vertices.extend_from_slice(&[v.x, v.y, v.z, v.w_inv]);
                vertices.extend_from_slice(&v.color);
                vertices.extend_from_slice(&v.specular);
                vertices.extend_from_slice(&[v.fog, 0.0, 0.0, 0.0]);
                for tex in &v.tex {
                    vertices.extend_from_slice(tex);
                }
            }
        }
        crate::host::RasterJob {
            words: self.state_words(s),
            reads,
            writes,
            vertices,
            ..Default::default()
        }
    }

    /// What drawing into the box (`min_x`, `max_x`, `min_y`, `max_y`,
    /// inclusive) touches in RAM of `ram` bytes: (reads, writes). It may
    /// change the surfaces under the box and reads the sampled textures
    /// (and the zeta surface when it only tests it).
    fn touches(
        &self,
        (min_x, max_x, min_y, max_y): (i32, i32, i32, i32),
        s: &Surface,
        ram: usize,
    ) -> Touched {
        let (mut writes, mut zeta_reads) = (Vec::new(), Vec::new());
        let rows = |writes: &mut Vec<(u32, u32)>, base: u32, offset: u32, pitch: u32, bpp: u32| {
            let start = u64::from(base.wrapping_add(offset));
            let (pitch, bpp) = (u64::from(pitch), u64::from(bpp));
            let (y0, y1) = (min_y as u64, max_y as u64);
            let (x0, x1) = (min_x as u64 * bpp, (max_x + 1) as u64 * bpp);
            match s.swizzle {
                Some((sw, sh)) => {
                    writes.extend(crate::host::clip(start, u64::from(sw * sh) * bpp, ram));
                }
                // Much narrower than the surface: the box's part of each
                // row (most of the boot's draws are read back many times
                // over otherwise).
                None if 4 * (x1 - x0) < pitch => {
                    for y in y0..=y1 {
                        writes.extend(crate::host::clip(start + y * pitch + x0, x1 - x0, ram));
                    }
                }
                None => {
                    let first = start + y0 * pitch;
                    writes.extend(crate::host::clip(first, y1 * pitch + x1 - y0 * pitch, ram));
                }
            }
        };
        if self.fragment.writes().iter().any(|&w| w) {
            rows(&mut writes, s.base, s.offset, s.pitch, color_bpp(s.format) as u32);
        }
        if let Some(zbpp) = s.zeta_bpp() {
            if self.fragment.writes_zeta() {
                rows(&mut writes, s.z_base, s.z_offset, s.z_pitch, zbpp as u32);
            } else if self.fragment.reads_zeta() {
                rows(&mut zeta_reads, s.z_base, s.z_offset, s.z_pitch, zbpp as u32);
            }
        }
        let shader = self.shader();
        let reads = (0..UNITS)
            .filter(|&u| shader.samples(u))
            .flat_map(|u| self.units[u].extent(self.dma_texture))
            .filter_map(|(a, n)| crate::host::clip(a, n, ram))
            .chain(zeta_reads)
            .collect();
        (reads, writes)
    }

    /// Draws a point as a square of `size` pixels around its vertex; a point
    /// sprite's has coordinates from 0 to 1 on texture unit 3.
    fn point(&self, v: &Vertex, size: f32, ram: &mut [u8], s: &Surface) {
        let shader = self.shader();
        let mut v = *v;
        s.place(&mut v);
        let (across, down) = Surface::samples(s.format);
        let (w, h) = (size * across as f32, size * down as f32);
        let (left, top) = (v.x - w / 2.0, v.y - h / 2.0);
        let (x0, x1) = (left.round() as i32, (left + w).round() as i32 - 1);
        let (y0, y1) = (top.round() as i32, (top + h).round() as i32 - 1);
        let mut f = blend3([&v, &v, &v], [1.0, 0.0, 0.0], &shader.needs);
        f.z = v.z;
        for y in y0.max(s.y0)..=y1.min(s.y1) {
            for x in x0.max(s.x0)..=x1.min(s.x1) {
                if self.setup.sprites() {
                    let (across, down) = ((x as f32 + 0.5 - left) / w, (y as f32 + 0.5 - top) / h);
                    f.tex[UNITS - 1] = [across, down, 1.0, 1.0];
                }
                self.shade(&shader, (x, y), &f, ram, s);
            }
        }
    }

    /// Draws a one-pixel line from `a` to `b` (the end pixel excluded, so
    /// strips do not draw shared ends twice).
    fn line(&self, a: &Vertex, b: &Vertex, ram: &mut [u8], s: &Surface) {
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let steps = dx.abs().max(dy.abs()).round() as i32;
        let shader = self.shader();
        let (across, down) = Surface::samples(s.format);
        let (across, down) = (across as i32, down as i32);
        for i in 0..steps {
            let t = (i as f32 + 0.5) / steps as f32;
            let (x, y) = ((a.x + dx * t).floor() as i32, (a.y + dy * t).floor() as i32);
            if !(s.x0 / across..=s.x1 / across).contains(&x)
                || !(s.y0 / down..=s.y1 / down).contains(&y)
            {
                continue;
            }
            // Perspective-correct weight along the line.
            let q = (1.0 - t) * a.w_inv + t * b.w_inv;
            let pt = if q != 0.0 { t * b.w_inv / q } else { t };
            let mut f = blend3([a, b, a], [1.0 - pt, pt, 0.0], &shader.needs);
            f.z = a.z + (b.z - a.z) * t;
            // All of the pixel's samples.
            for y in (y * down).max(s.y0)..((y + 1) * down).min(s.y1 + 1) {
                for x in (x * across).max(s.x0)..((x + 1) * across).min(s.x1 + 1) {
                    self.shade(&shader, (x, y), &f, ram, s);
                }
            }
        }
    }
}

/// The physical address of a colour surface pixel.
fn pixel_address(s: &Surface, x: i32, y: i32) -> u32 {
    let bpp = color_bpp(s.format) as u32;
    s.base.wrapping_add(s.offset + s.pixel_offset(x as u32, y as u32, s.pitch, bpp))
}

/// Bytes per pixel of a colour surface format.
fn color_bpp(format: u32) -> usize {
    if matches!(format & 0xF, 1..=3) { 2 } else { 4 }
}

/// A colour surface pixel's bytes to RGBA.
fn decode_color(px: &[u8], format: u32) -> [f32; 4] {
    if px.len() == 4 {
        return crate::texture::argb(u32::from_le_bytes([px[0], px[1], px[2], px[3]]));
    }
    let v = u32::from(u16::from_le_bytes([px[0], px[1]]));
    if format & 0xF == 3 {
        [((v >> 11) & 31) as f32 / 31.0, ((v >> 5) & 63) as f32 / 63.0, (v & 31) as f32 / 31.0, 1.0]
    } else {
        [((v >> 10) & 31) as f32 / 31.0, ((v >> 5) & 31) as f32 / 31.0, (v & 31) as f32 / 31.0, 1.0]
    }
}

/// RGBA, clamped to 0–1, times `max` (at most 255) and rounded, halves up.
fn quantize(color: [f32; 4], max: [f32; 4]) -> [u32; 4] {
    // Adding 2^23 leaves no bits for a fraction: the sum is rounded, halves
    // to even, and holds the integer in its low bits. All in vectors, where
    // a cast to an integer has to check the range channel by channel.
    const WHOLE: f32 = 8_388_608.0;
    let v: [f32; 4] = std::array::from_fn(|i| color[i].clamp(0.0, 1.0) * max[i]);
    let even = v.map(|v| v + WHOLE - WHOLE);
    std::array::from_fn(|i| {
        let half_up = if v[i] - even[i] >= 0.5 { 1.0 } else { 0.0 };
        (even[i] + half_up + WHOLE).to_bits() & 0xFF
    })
}

/// RGBA to a colour surface pixel's bytes.
fn encode_color(px: &mut [u8], format: u32, color: [f32; 4]) {
    if px.len() == 4 {
        let [r, g, b, a] = quantize(color, [255.0; 4]);
        px.copy_from_slice(&(a << 24 | r << 16 | g << 8 | b).to_le_bytes());
    } else if format & 0xF == 3 {
        let [r, g, b, _] = quantize(color, [31.0, 63.0, 31.0, 1.0]);
        px.copy_from_slice(&((r << 11 | g << 5 | b) as u16).to_le_bytes());
    } else {
        let [r, g, b, _] = quantize(color, [31.0, 31.0, 31.0, 1.0]);
        px.copy_from_slice(&((r << 10 | g << 5 | b) as u16).to_le_bytes());
    }
}

/// A zeta pixel's bytes (Z16, or Z24S8 with the stencil in the low byte)
/// to depth and stencil.
fn decode_zeta(b: &[u8]) -> (u32, u32) {
    if b.len() == 2 {
        (u32::from(u16::from_le_bytes([b[0], b[1]])), 0)
    } else {
        let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        (v >> 8, v & 0xFF)
    }
}

/// Writes depth and/or stencil into a zeta pixel's bytes.
fn encode_zeta(b: &mut [u8], depth: Option<u32>, stencil: Option<u32>) {
    if b.len() == 2 {
        if let Some(d) = depth {
            b.copy_from_slice(&(d as u16).to_le_bytes());
        }
        return;
    }
    let old = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let d = depth.map_or(old >> 8, |d| d & 0xFF_FFFF);
    let s = stencil.map_or(old & 0xFF, |s| s & 0xFF);
    b.copy_from_slice(&(d << 8 | s).to_le_bytes());
}

/// Where fragments land: a pixel's colour and zeta bytes, if it has them.
trait Pixels {
    fn color(&mut self, x: i32, y: i32) -> Option<&mut [u8]>;
    fn zeta(&mut self, x: i32, y: i32) -> Option<&mut [u8]>;
}

/// The surfaces in RAM.
struct RamPixels<'a> {
    ram: &'a mut [u8],
    s: &'a Surface,
}

impl Pixels for RamPixels<'_> {
    fn color(&mut self, x: i32, y: i32) -> Option<&mut [u8]> {
        let (at, n) = self.s.color_at(x, y)?;
        self.ram.get_mut(at..at + n)
    }

    fn zeta(&mut self, x: i32, y: i32) -> Option<&mut [u8]> {
        let (at, n) = self.s.zeta_at(x, y)?;
        self.ram.get_mut(at..at + n)
    }
}

/// A band of rows' private copy of the surfaces, loaded pixel by pixel as
/// fragments reach them, then written back.
struct Band {
    x0: i32,
    y0: i32,
    width: usize,
    cbpp: usize,
    zbpp: usize,
    color: Vec<u8>,
    zeta: Vec<u8>,
    /// Per pixel: bit 0 colour loaded, bit 1 colour missing (off RAM or
    /// past the limit), bits 2 and 3 the same for zeta.
    state: Vec<u8>,
    /// Fragments, rejected, written.
    counts: [u64; 3],
}

impl Band {
    fn new(s: &Surface, x0: i32, x1: i32, y0: i32, y1: i32) -> Self {
        let width = (x1 - x0 + 1) as usize;
        let n = width * (y1 - y0 + 1) as usize;
        let (cbpp, zbpp) = (color_bpp(s.format), s.zeta_bpp().unwrap_or(0));
        Self {
            x0,
            y0,
            width,
            cbpp,
            zbpp,
            color: vec![0; n * cbpp],
            zeta: vec![0; n * zbpp],
            state: vec![0; n],
            counts: [0; 3],
        }
    }

    fn count(&mut self, result: &Commit) {
        self.counts[0] += 1;
        self.counts[if matches!(result, Commit::Written { .. }) { 2 } else { 1 }] += 1;
    }

    /// Writes the loaded pixels back.
    fn write_back(&self, ram: &mut [u8], s: &Surface) {
        for (i, &st) in self.state.iter().enumerate() {
            if st & 0b0101 == 0 {
                continue;
            }
            let (x, y) = (self.x0 + (i % self.width) as i32, self.y0 + (i / self.width) as i32);
            let mut px = RamPixels { ram, s };
            if st & 1 != 0
                && let Some(dst) = px.color(x, y)
            {
                copy_pixel(dst, &self.color[i * self.cbpp..(i + 1) * self.cbpp]);
            }
            if st & 4 != 0
                && let Some(dst) = px.zeta(x, y)
            {
                copy_pixel(dst, &self.zeta[i * self.zbpp..(i + 1) * self.zbpp]);
            }
        }
    }
}

/// A band with RAM to load its pixels from.
struct BandPixels<'a> {
    band: &'a mut Band,
    ram: &'a [u8],
    s: &'a Surface,
}

/// Copies a pixel (2 or 4 bytes) without a call to `memcpy`.
fn copy_pixel(to: &mut [u8], from: &[u8]) {
    match (to, from) {
        ([a, b, c, d], &[p, q, r, s]) => [*a, *b, *c, *d] = [p, q, r, s],
        ([a, b], &[p, q]) => [*a, *b] = [p, q],
        _ => {}
    }
}

impl Pixels for BandPixels<'_> {
    fn color(&mut self, x: i32, y: i32) -> Option<&mut [u8]> {
        let b = &mut *self.band;
        let i = (y - b.y0) as usize * b.width + (x - b.x0) as usize;
        if b.state[i] & 3 == 0 {
            let loaded = self.s.color_at(x, y).and_then(|(at, n)| self.ram.get(at..at + n));
            b.state[i] |= match loaded {
                Some(src) => {
                    copy_pixel(&mut b.color[i * b.cbpp..(i + 1) * b.cbpp], src);
                    1
                }
                None => 2,
            };
        }
        (b.state[i] & 1 != 0).then(|| &mut b.color[i * b.cbpp..(i + 1) * b.cbpp])
    }

    fn zeta(&mut self, x: i32, y: i32) -> Option<&mut [u8]> {
        let b = &mut *self.band;
        if b.zbpp == 0 {
            return None;
        }
        let i = (y - b.y0) as usize * b.width + (x - b.x0) as usize;
        if b.state[i] & 12 == 0 {
            let loaded = self.s.zeta_at(x, y).and_then(|(at, n)| self.ram.get(at..at + n));
            b.state[i] |= match loaded {
                Some(src) => {
                    copy_pixel(&mut b.zeta[i * b.zbpp..(i + 1) * b.zbpp], src);
                    4
                }
                None => 8,
            };
        }
        (b.state[i] & 4 != 0).then(|| &mut b.zeta[i * b.zbpp..(i + 1) * b.zbpp])
    }
}

/// What committing a fragment did.
enum Commit {
    /// A test rejected it (its stencil may have changed), or a texture
    /// stage dropped it.
    Rejected,
    /// It was written: the colour before, and the combiners' output.
    Written { before: [f32; 4], src: [f32; 4] },
}

/// Runs a shaded fragment through the stencil and depth tests, blending and
/// the write masks into `px`.
fn commit_to<P: Pixels>(
    fragment: &Fragment,
    shaded: &Shaded,
    px: &mut P,
    x: i32,
    y: i32,
    format: u32,
) -> Commit {
    if shaded.killed {
        return Commit::Rejected;
    }
    let (z, zeta) = (shaded.z, shaded.zeta);
    // Hidden fragments test with any colour: only the stencil may change.
    let color = shaded.lit.as_ref().map_or([0.0, 0.0, 0.0, 1.0], |l| l.color);
    let out = fragment.test(color, z, zeta);
    if (out.depth.is_some() || out.stencil.is_some())
        && let Some(b) = px.zeta(x, y)
    {
        encode_zeta(b, out.depth, out.stencil);
    }
    let (Some(src), Some(_)) = (out.color, &shaded.lit) else { return Commit::Rejected };
    let Some(b) = px.color(x, y) else {
        return Commit::Written { before: [0.0; 4], src };
    };
    let dst = decode_color(b, format);
    let blended = fragment.blend(src, dst);
    let writes = fragment.writes();
    let color = std::array::from_fn(|i| if writes[i] { blended[i] } else { dst[i] });
    encode_color(b, format, color);
    Commit::Written { before: dst, src }
}

/// A triangle set up for rasterizing: its vertices (oriented so the edge
/// functions are positive inside), twice its area and its clipped
/// bounding box.
struct Tri {
    v: [Vertex; 3],
    area: f32,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
}

impl Tri {
    /// The triangle's planes for a host renderer, each the value at vertex
    /// a and its gradient along x and y: (d/dx, d/dy, value at a). In order
    /// (see [`crate::host::plane`]): depth, the perspective denominator Q
    /// (1/w), then 1/w times each of colour, specular, fog and the four
    /// units' coordinates. An attribute at a pixel is its plane over Q's,
    /// as the barycentric weights give it (worked out in f64). When the
    /// three 1/w are equal, 1 takes their place: the same result, including
    /// where they are all 0 (no perspective correction).
    fn planes(&self) -> Vec<[f32; 3]> {
        let [a, b, c] = &self.v;
        let (d1x, d1y) = (f64::from(b.x) - f64::from(a.x), f64::from(b.y) - f64::from(a.y));
        let (d2x, d2y) = (f64::from(c.x) - f64::from(a.x), f64::from(c.y) - f64::from(a.y));
        let det = d1x * d2y - d2x * d1y;
        let plane = |fa: f64, fb: f64, fc: f64| -> [f32; 3] {
            if det == 0.0 {
                return [0.0, 0.0, fa as f32];
            }
            let (e1, e2) = (fb - fa, fc - fa);
            [((e1 * d2y - e2 * d1y) / det) as f32, ((e2 * d1x - e1 * d2x) / det) as f32, fa as f32]
        };
        let same = a.w_inv == b.w_inv && b.w_inv == c.w_inv;
        let w = |v: &Vertex| if same { 1.0 } else { f64::from(v.w_inv) };
        let attribute = |get: &dyn Fn(&Vertex) -> f32| {
            let value = |v: &Vertex| f64::from(get(v)) * w(v);
            plane(value(a), value(b), value(c))
        };
        let mut planes = Vec::with_capacity(crate::host::plane::COUNT);
        planes.push(plane(f64::from(a.z), f64::from(b.z), f64::from(c.z)));
        planes.push(plane(w(a), w(b), w(c)));
        for i in 0..4 {
            planes.push(attribute(&|v| v.color[i]));
        }
        for i in 0..4 {
            planes.push(attribute(&|v| v.specular[i]));
        }
        planes.push(attribute(&|v| v.fog));
        for u in 0..UNITS {
            for i in 0..4 {
                planes.push(attribute(&|v| v.tex[u][i]));
            }
        }
        planes
    }

    fn pixels(&self) -> usize {
        (self.max_x - self.min_x + 1) as usize * (self.max_y - self.min_y + 1) as usize
    }

    fn edge(p: &Vertex, q: &Vertex, x: f32, y: f32) -> f32 {
        (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x)
    }

    /// Screen-space and perspective-correct weights at a point.
    fn weights(&self, px: f32, py: f32) -> ([f32; 3], [f32; 3]) {
        self.weigh(self.edges(px, py))
    }

    /// The edge functions at a point, each opposite its vertex.
    fn edges(&self, px: f32, py: f32) -> [f32; 3] {
        let [a, b, c] = &self.v;
        [Self::edge(b, c, px, py), Self::edge(c, a, px, py), Self::edge(a, b, px, py)]
    }

    /// The weights the edge functions `e` give (see [`Self::weights`]).
    fn weigh(&self, e: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        let [a, b, c] = &self.v;
        let l = e.map(|e| e / self.area);
        let q = l[0] * a.w_inv + l[1] * b.w_inv + l[2] * c.w_inv;
        let p =
            if q != 0.0 { [l[0] * a.w_inv / q, l[1] * b.w_inv / q, l[2] * c.w_inv / q] } else { l };
        (l, p)
    }

    /// The columns of row `y` that may be inside: the bounding box narrowed
    /// to where all three edge functions can be non-negative at the pixel
    /// centres, a pixel wider each side for rounding ([`Self::cover`]
    /// still decides each pixel).
    fn span(&self, y: i32) -> Option<(i32, i32)> {
        let [a, b, c] = &self.v;
        let py = y as f32 + 0.5;
        let (mut lo, mut hi) = (self.min_x as f32 + 0.5, self.max_x as f32 + 0.5);
        for (p, q) in [(b, c), (c, a), (a, b)] {
            // The edge function along the row: slope × px + offset.
            let slope = -(q.y - p.y);
            let offset = (q.x - p.x) * (py - p.y) + (q.y - p.y) * p.x;
            if slope > 0.0 {
                lo = lo.max(-offset / slope);
            } else if slope < 0.0 {
                hi = hi.min(-offset / slope);
            } else if offset < 0.0 {
                return None;
            }
        }
        if lo.is_nan() || hi.is_nan() || lo > hi + 2.0 {
            return None;
        }
        let x0 = ((lo - 0.5).floor() as i32 - 1).max(self.min_x);
        let x1 = ((hi - 0.5).ceil() as i32 + 1).min(self.max_x);
        (x0 <= x1).then_some((x0, x1))
    }

    /// Whether pixel (x, y)'s centre is inside, and then its depth and its
    /// perspective-correct weights (for [`Self::frag`]). A pixel exactly on
    /// an edge belongs to the triangle only for top and left edges.
    fn cover(&self, x: i32, y: i32) -> Option<(f32, [f32; 3])> {
        let [a, b, c] = &self.v;
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        let top_left = |p: &Vertex, q: &Vertex| (p.y == q.y && q.x < p.x) || q.y < p.y;
        let e = self.edges(px, py);
        let inside = |w: f32, p: &Vertex, q: &Vertex| w > 0.0 || (w == 0.0 && top_left(p, q));
        if !(inside(e[0], b, c) && inside(e[1], c, a) && inside(e[2], a, b)) {
            return None;
        }
        let (l, p) = self.weigh(e);
        Some((a.z * l[0] + b.z * l[1] + c.z * l[2], p))
    }

    /// The fragment's values at perspective-correct weights `p`.
    fn frag(&self, depth: f32, p: [f32; 3], needs: &Needs) -> Frag {
        let [a, b, c] = &self.v;
        Frag { z: depth, ..blend3([a, b, c], p, needs) }
    }

    /// The level of detail per texture unit at pixel (x, y), from the
    /// coordinates one pixel across and one down.
    fn lod(&self, shader: &Shader<'_>, x: i32, y: i32, f: &Frag) -> [f32; UNITS] {
        if !shader.needs.lod.contains(&true) {
            return [0.0; UNITS];
        }
        let [a, b, c] = &self.v;
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        let (_, across) = self.weights(px + 1.0, py);
        let (_, down) = self.weights(px, py + 1.0);
        std::array::from_fn(|u| {
            if !shader.needs.lod[u] {
                return 0.0;
            }
            let at = |p: [f32; 3]| mix4(&a.tex[u], &b.tex[u], &c.tex[u], p);
            let (unit, mode) = (&shader.units[u], shader.stage_mode(u));
            let projects = matches!(mode, mode::PROJECT2D | mode::PROJECT3D);
            let cube = mode == mode::CUBEMAP || projects && unit.cube();
            unit.lod(f.tex[u], at(across), at(down), projects, cube)
        })
    }
}

xbox_state::fields!(Vertex { x, y, z, w_inv, color, specular, tex, fog });

// Statistics, the pixel history and the drawing threshold are the host's.
xbox_state::fields!(Geometry {
    attrs,
    array_format,
    array_offset,
    dma_vertex,
    composite,
    program_mode,
    primitive,
    vertices,
    inline,
    raw,
    gpu,
    indices,
    fragment,
    combiners,
    program,
    units,
    dma_texture,
    fog_enabled,
    fog_mode,
    fog_params,
    point_size,
    shader_stages,
    shadow_func,
    cull,
    cull_face,
    front_face,
    clip_min,
    clip_max,
});

/// The vertices' attributes as a [`RasterJob`](crate::host::RasterJob)
/// holds them: the first vertex's, then each vertex's values of those that
/// differ between them (most draws vary only a few of the sixteen); and
/// the mask of those.
fn pack_attributes(raw: &[[[f32; 4]; attr::COUNT]]) -> (Vec<f32>, u16) {
    let Some(first) = raw.first() else { return (Vec::new(), 0) };
    let bits = |v: &[f32; 4]| v.map(f32::to_bits);
    let mut varying = 0u16;
    for v in &raw[1..] {
        for (i, (a, b)) in v.iter().zip(first).enumerate() {
            if bits(a) != bits(b) {
                varying |= 1 << i;
            }
        }
        if varying == u16::MAX {
            break;
        }
    }
    let n = varying.count_ones() as usize;
    let mut out = Vec::with_capacity(attr::COUNT * 4 + raw.len() * n * 4);
    out.extend(first.iter().flatten());
    if n > 0 {
        for v in raw {
            for (i, a) in v.iter().enumerate() {
                if varying & (1 << i) != 0 {
                    out.extend_from_slice(a);
                }
            }
        }
    }
    (out, varying)
}

#[cfg(test)]
mod tests {
    #[test]
    fn colours_and_depths_round_as_the_library_does() {
        for i in 0..=200_000u32 {
            let c = i as f32 / 200_000.0;
            for max in [1.0f32, 31.0, 63.0, 255.0] {
                // On the value, and on the halves between two steps.
                for c in [c, ((c * max).floor() + 0.5) / max] {
                    let want = (c.clamp(0.0, 1.0) * max).round() as u32;
                    assert_eq!(super::quantize([c; 4], [max; 4]), [want; 4], "{c} x {max}");
                }
            }
            let z = c * 16_777_215.0;
            assert_eq!(super::round_u32(z), z.round() as u32);
        }
        assert_eq!(super::quantize([-1.0, 2.0, f32::NAN, 0.0], [255.0; 4]), [0, 255, 0, 0]);
        assert_eq!(super::round_u32(0.499_999_97), 0);
    }

    #[test]
    fn attributes_are_packed_by_what_varies() {
        use super::{attr, pack_attributes};
        let mut a = [[[0.5f32; 4]; attr::COUNT]; 3];
        for (k, v) in a.iter_mut().enumerate() {
            v[0] = [k as f32, 1.0, 2.0, 1.0];
            v[9] = [0.0, k as f32 * 0.5, 0.0, 0.0];
        }
        let (packed, varying) = pack_attributes(&a);
        assert_eq!(varying, 1 << 0 | 1 << 9);
        // The first vertex's sixteen, then two attributes a vertex.
        assert_eq!(packed.len(), attr::COUNT * 4 + 3 * 2 * 4);
        assert_eq!(packed[..attr::COUNT * 4], *a[0].as_flattened());
        assert_eq!(packed[64 + 8..64 + 16], [1.0, 1.0, 2.0, 1.0, 0.0, 0.5, 0.0, 0.0]);
        assert_eq!(pack_attributes(&a[..1]), (a[0].as_flattened().to_vec(), 0));
    }

    /// A vertex at screen (`x`, `y`) with depth `w`, its colour's red `r`.
    fn at_w(x: f32, y: f32, w: f32, r: f32) -> super::Vertex {
        super::Vertex {
            x,
            y,
            z: 0.5,
            w_inv: 1.0 / w,
            color: [r, 0.0, 0.0, 1.0],
            ..Default::default()
        }
    }

    #[test]
    fn triangles_behind_the_camera_are_cut_at_the_near_plane() {
        // One corner behind the camera: the part in front is a quad, two
        // triangles, each with w above the near plane.
        let mut out = Vec::new();
        super::clip_near(
            [at_w(0.0, 0.0, 1.0, 0.0), at_w(10.0, 0.0, 1.0, 0.0), at_w(5.0, 5.0, -1.0, 1.0)],
            &mut out,
        );
        assert_eq!(out.len(), 2);
        for v in out.iter().flatten() {
            assert!(1.0 / v.w_inv >= super::NEAR_W * 0.999, "{v:?}");
            // The new corners are halfway in w, so their colour is too.
            assert!((0.0..=0.5001).contains(&v.color[0]), "{v:?}");
        }
        // Wholly behind: nothing.
        out.clear();
        super::clip_near(
            [at_w(0.0, 0.0, -1.0, 0.0), at_w(1.0, 0.0, -2.0, 0.0), at_w(0.0, 1.0, -1.0, 0.0)],
            &mut out,
        );
        assert!(out.is_empty());
    }

    use super::{Geometry, Surface};
    use crate::vsh::encode::{C, Ins, NOP, V, encode};

    #[test]
    fn program_mode_runs_the_vertex_program() {
        let mut ram = vec![0u8; 0x1_0000];
        let s = Surface {
            base: 0x1000,
            limit: u32::MAX,
            offset: 0,
            pitch: 64,
            format: 8,
            x0: 0,
            y0: 0,
            x1: 15,
            y1: 7,
            z_base: 0,
            z_limit: 0,
            z_offset: 0,
            z_pitch: 0,
            z_format: 0,
            swizzle: None,
        };
        let mut g = Geometry::default();
        let mut m = |method: u32, v: u32, ram: &mut Vec<u8>| g.method(method, v, ram, &s);
        // mov oPos, v0; mov oD0, c0 (final).
        let program = [
            Ins { mac: 1, a: V, o_mask: 0xF, o_addr: 0, ..NOP },
            Ins { mac: 1, a: C, o_mask: 0xF, o_addr: 3, last: true, ..NOP },
        ];
        m(0x1E9C, 0, &mut ram);
        for ins in &program {
            for w in encode(ins) {
                m(0x0B00, w, &mut ram);
            }
        }
        m(0x1EA4, 0, &mut ram);
        for c in [0.0f32, 1.0, 0.0, 1.0] {
            m(0x0B80, c.to_bits(), &mut ram);
        }
        m(0x1E94, 2, &mut ram); // program mode
        m(0x17FC, 5, &mut ram);
        for (x, y) in [(0.0f32, 0.0f32), (16.0, 0.0), (0.0, 8.0)] {
            m(0x1500, x.to_bits(), &mut ram);
            m(0x1504, y.to_bits(), &mut ram);
            m(0x1508, 0.0f32.to_bits(), &mut ram);
        }
        m(0x17FC, 0, &mut ram);
        let px = u32::from_le_bytes(ram[0x1000 + 64 + 4..0x1000 + 64 + 8].try_into().unwrap());
        assert_eq!(px, 0xFF00_FF00, "the program's constant colour, not the white diffuse");
    }

    #[test]
    fn planes_interpolate_with_perspective() {
        let vertex = |x: f32, y: f32, z: f32, w_inv: f32, s: f32| super::Vertex {
            x,
            y,
            z,
            w_inv,
            color: [s, 1.0 - s, 0.5, 1.0],
            tex: [[s * 4.0, s, 0.0, 1.0]; super::UNITS],
            fog: s,
            ..super::Vertex::default()
        };
        let v = [
            vertex(10.0, 10.0, 100.0, 1.0, 0.0),
            vertex(90.0, 20.0, 200.0, 0.25, 1.0),
            vertex(30.0, 70.0, 300.0, 0.5, 0.5),
        ];
        let tri = super::Tri { v, area: 0.0, min_x: 0, max_x: 0, min_y: 0, max_y: 0 };
        let planes = tri.planes();
        assert_eq!(planes.len(), crate::host::plane::COUNT);
        let at = |k: usize, x: f32, y: f32| {
            let [a, b, c] = planes[k];
            a * (x - v[0].x) + b * (y - v[0].y) + c
        };
        // At each vertex: its own depth, and each attribute (plane over Q).
        for vx in &v {
            assert!((at(0, vx.x, vx.y) - vx.z).abs() < 1e-3, "depth");
            let q = at(1, vx.x, vx.y);
            assert!((at(2, vx.x, vx.y) / q - vx.color[0]).abs() < 1e-5, "colour");
            assert!((at(10, vx.x, vx.y) / q - vx.fog).abs() < 1e-5, "fog");
            assert!((at(11, vx.x, vx.y) / q - vx.tex[0][0]).abs() < 1e-4, "s");
        }
        // Inside: the perspective-correct blend of the barycentric weights.
        let (x, y) = (40.5, 30.5);
        let edge = |p: &super::Vertex, q: &super::Vertex| super::Tri::edge(p, q, x, y);
        let area = super::Tri::edge(&v[0], &v[1], v[2].x, v[2].y);
        let l = [edge(&v[1], &v[2]) / area, edge(&v[2], &v[0]) / area, edge(&v[0], &v[1]) / area];
        let q: f32 = (0..3).map(|i| l[i] * v[i].w_inv).sum();
        let fog: f32 = (0..3).map(|i| l[i] * v[i].w_inv * v[i].fog).sum::<f32>() / q;
        assert!((at(10, x, y) / at(1, x, y) - fog).abs() < 1e-5, "{fog}");
        // Equal 1/w: no perspective, and Q is 1.
        let flat = super::Tri { v: v.map(|p| super::Vertex { w_inv: 0.0, ..p }), ..tri };
        let planes = flat.planes();
        assert_eq!(planes[1], [0.0, 0.0, 1.0]);
    }

    #[test]
    fn packed_normals_unpack_to_signed_components() {
        // x = 1023 (1.0), y = -1023 (-1.0), z = 0.
        let v = 1023 | ((-1023i32 as u32) & 0x7FF) << 11;
        assert_eq!(super::cmp_normal(v), [1.0, -1.0, 0.0, 1.0]);
        assert_eq!(super::cmp_normal(511 << 22)[2], 1.0, "z has 10 bits");
    }

    /// Draws overlapping, depth-tested, blended triangles into a 64x48
    /// Z24S8 target, on all cores or one; returns the memory.
    fn draw_overlapping(parallel_pixels: usize) -> (Vec<u8>, [u64; 3]) {
        let mut ram = vec![0u8; 0x4_0000];
        ram[0x2_0000..0x2_0000 + 64 * 48 * 4].fill(0xFF); // depth: far
        let s = Surface {
            base: 0,
            limit: u32::MAX,
            offset: 0x1000,
            pitch: 256,
            format: 8,
            x0: 0,
            y0: 0,
            x1: 63,
            y1: 47,
            z_base: 0,
            z_limit: u32::MAX,
            z_offset: 0x2_0000,
            z_pitch: 256,
            z_format: 2,
            swizzle: None,
        };
        let mut g = Geometry { parallel_pixels, ..Geometry::default() };
        let mut m = |method: u32, v: u32, ram: &mut Vec<u8>| g.method(method, v, ram, &s);
        // oPos = v0; oD0 = v0 × c0 (the colour follows the position).
        let program = [
            Ins { mac: 1, a: V, o_mask: 0xF, o_addr: 0, ..NOP },
            Ins { mac: 2, a: V, b: C, o_mask: 0xF, o_addr: 3, last: true, ..NOP },
        ];
        m(0x1E9C, 0, &mut ram);
        for ins in &program {
            for w in encode(ins) {
                m(0x0B00, w, &mut ram);
            }
        }
        m(0x1EA4, 0, &mut ram);
        for c in [1.0f32 / 64.0, 1.0 / 48.0, 1.0 / 1000.0, 0.6] {
            m(0x0B80, c.to_bits(), &mut ram);
        }
        m(0x1E94, 2, &mut ram);
        m(0x030C, 1, &mut ram); // depth test, LESS, writing
        m(0x0354, 0x201, &mut ram);
        m(0x035C, 1, &mut ram);
        m(0x0304, 1, &mut ram); // blend: source alpha, one minus source alpha
        m(0x0344, 0x302, &mut ram);
        m(0x0348, 0x303, &mut ram);
        m(0x0358, 0x0101_0101, &mut ram);
        m(0x17FC, 5, &mut ram);
        let tris = [
            [(0.0, 0.0, 500.0), (64.0, 0.0, 500.0), (0.0, 48.0, 500.0)],
            [(64.0, 48.0, 100.0), (2.0, 5.0, 900.0), (60.0, 1.0, 300.0)],
            [(10.0, 40.0, 50.0), (50.0, 2.0, 700.0), (63.0, 47.0, 400.0)],
            [(0.0, 20.0, 200.0), (64.0, 30.0, 200.0), (30.0, 0.0, 800.0)],
        ];
        for (x, y, z) in tris.iter().flatten() {
            m(0x1500, (*x as f32).to_bits(), &mut ram);
            m(0x1504, (*y as f32).to_bits(), &mut ram);
            m(0x1508, (*z as f32).to_bits(), &mut ram);
        }
        m(0x17FC, 0, &mut ram);
        let st = g.stats();
        (ram, [st.fragments, st.rejected, st.written])
    }

    #[test]
    fn drawing_on_all_cores_matches_drawing_on_one() {
        let (serial, serial_counts) = draw_overlapping(usize::MAX);
        let (parallel, parallel_counts) = draw_overlapping(0);
        assert!(serial_counts[2] > 2000, "the triangles overlap a lot: {serial_counts:?}");
        assert!(serial_counts[1] > 100, "and hide each other: {serial_counts:?}");
        assert_eq!(serial_counts, parallel_counts);
        assert!(serial == parallel, "same colour and depth bytes");
    }

    /// Draws taken, flushes that brought something back, and the ranges
    /// held.
    type Log = (u32, u32, Vec<(u32, u32)>);

    /// A renderer that takes every draw and keeps its writes until a
    /// flush; it counts both.
    #[derive(Default)]
    struct Recorder {
        log: std::sync::Arc<std::sync::Mutex<Log>>,
    }

    impl crate::host::Raster for Recorder {
        fn draw(&mut self, job: crate::host::RasterJob, _ram: &mut [u8]) -> bool {
            let mut log = self.log.lock().unwrap();
            log.0 += 1;
            log.2.extend(&job.writes);
            true
        }

        fn flush(&mut self, _ram: &mut [u8]) {
            let mut log = self.log.lock().unwrap();
            if !log.2.is_empty() {
                log.1 += 1;
                log.2.clear();
            }
        }

        fn holds(&self, address: u32, length: u32) -> bool {
            let log = self.log.lock().unwrap();
            log.2.iter().any(|&(a, n)| address < a + n && a < address + length)
        }

        fn name(&self) -> String {
            "recorder".into()
        }
    }

    #[test]
    fn small_draws_follow_the_renderer_where_it_holds_the_surface() {
        let surface = |offset: u32| Surface {
            base: 0,
            limit: u32::MAX,
            offset,
            pitch: 256,
            format: 8,
            x0: 0,
            y0: 0,
            x1: 63,
            y1: 47,
            ..Surface::default()
        };
        let recorder = Recorder::default();
        let log = recorder.log.clone();
        let mut g = Geometry { parallel_pixels: 500, ..Geometry::default() };
        g.raster.0 = Some(Box::new(recorder));
        let mut ram = vec![0u8; 0x4_0000];
        // oPos = v0.
        let program = [Ins { mac: 1, a: V, o_mask: 0xF, o_addr: 0, last: true, ..NOP }];
        let s = surface(0x1000);
        g.method(0x1E9C, 0, &mut ram, &s);
        for w in encode(&program[0]) {
            g.method(0x0B00, w, &mut ram, &s);
        }
        g.method(0x1E94, 2, &mut ram, &s);
        let mut triangle = |size: f32, s: &Surface, ram: &mut Vec<u8>| {
            g.method(0x17FC, 5, ram, s);
            for (x, y) in [(0.0, 0.0), (size, 0.0), (0.0, size)] {
                g.method(0x1500, f32::to_bits(x), ram, s);
                g.method(0x1504, f32::to_bits(y), ram, s);
                g.method(0x1508, 0, ram, s);
            }
            g.method(0x17FC, 0, ram, s);
        };
        let counts = |log: &std::sync::Mutex<Log>| {
            let log = log.lock().unwrap();
            (log.0, log.1)
        };
        triangle(4.0, &s, &mut ram);
        assert_eq!(counts(&log), (0, 0), "small, and nothing held: drawn here");
        triangle(48.0, &s, &mut ram);
        assert_eq!(counts(&log), (1, 0), "big: the renderer's");
        triangle(4.0, &s, &mut ram);
        assert_eq!(counts(&log), (2, 0), "small, into what it holds: the renderer's");
        triangle(4.0, &surface(0x2_0000), &mut ram);
        assert_eq!(counts(&log), (2, 0), "small, elsewhere: drawn here, nothing waited for");
    }

    /// A renderer that transforms, keeping the draws it gets.
    #[derive(Default)]
    struct Transforms {
        jobs: std::sync::Arc<std::sync::Mutex<Vec<crate::host::RasterJob>>>,
    }

    impl crate::host::Raster for Transforms {
        fn draw(&mut self, job: crate::host::RasterJob, _ram: &mut [u8]) -> bool {
            self.jobs.lock().unwrap().push(job);
            true
        }

        fn flush(&mut self, _ram: &mut [u8]) {}

        fn holds(&self, _address: u32, _length: u32) -> bool {
            false
        }

        fn takes_vertices(&self) -> bool {
            true
        }

        fn takes_transforms(&self) -> bool {
            true
        }

        fn name(&self) -> String {
            "transforms".into()
        }
    }

    #[test]
    fn array_draws_leave_the_arrays_to_the_renderer() {
        let s = Surface {
            limit: u32::MAX,
            pitch: 256,
            format: 8,
            x1: 63,
            y1: 47,
            ..Surface::default()
        };
        let renderer = Transforms::default();
        let jobs = renderer.jobs.clone();
        let mut g = Geometry::default();
        g.raster.0 = Some(Box::new(renderer));
        let mut ram = vec![0u8; 0x1000];
        for (k, v) in [0.0f32, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 40.0, 0.0].iter().enumerate() {
            ram[0x100 + 4 * k..0x104 + 4 * k].copy_from_slice(&v.to_le_bytes());
        }
        // Positions: three floats, 12 bytes apart, at 0x100.
        let format = 12 << 8 | 3 << 4 | 2;
        g.method(0x1720, 0x100, &mut ram, &s);
        g.method(0x1760, format, &mut ram, &s);
        // A triangle from DRAW_ARRAYS: indices only.
        g.method(0x17FC, 5, &mut ram, &s);
        g.method(0x1810, 2 << 24, &mut ram, &s);
        g.method(0x17FC, 0, &mut ram, &s);
        // The same with a colour set after the first vertex: fetched.
        g.method(0x17FC, 5, &mut ram, &s);
        g.method(0x1808, 0, &mut ram, &s);
        g.method(0x156C, 0xFF00_00FF, &mut ram, &s);
        g.method(0x1800, 1 | 2 << 16, &mut ram, &s);
        g.method(0x17FC, 0, &mut ram, &s);
        let jobs = jobs.lock().unwrap();
        assert_eq!(jobs.len(), 2);
        let a = &jobs[0];
        assert!(a.arrays);
        assert_eq!((a.indices.as_slice(), a.varying), (&[0, 1, 2][..], 1));
        let word = |k: usize| a.attributes[k].to_bits();
        assert_eq!([word(64), word(65), word(66)], [0x100, 12, format]);
        assert!(a.reads.iter().any(|&(at, n)| at <= 0x100 && at + n >= 0x100 + 36));
        let b = &jobs[1];
        assert!(!b.arrays);
        // The first vertex had the old colour, the others blue: position
        // and colour vary.
        assert_eq!(b.varying, 1 << super::attr::POSITION | 1 << super::attr::DIFFUSE);
        assert_eq!(b.attributes[64..68], [0.0, 0.0, 0.0, 1.0]);
    }
}
