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
//! Transform: in fixed-function mode the position is multiplied by the
//! composite matrix (16 floats, row-major, column vector on the right;
//! check the layout against xemu) and divided by w, giving screen
//! coordinates. In program mode the vertex program ([`crate::vsh`]) runs
//! on the attributes; its oPos is already in screen space (XDK programs
//! end with their own viewport transform) and its w only weights
//! perspective correction; oD0 and oT0–oT3 give the colour and texture
//! coordinates.
//!
//! Rasterization: triangles, points (squares of the point size, 0x043C in
//! eighths) and one-pixel lines (strips and loops too), with face culling, edge functions and the top-left fill rule,
//! pixel centres at +0.5. The diffuse colour is interpolated perspective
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
use crate::fragment::Fragment;
use crate::pfifo::DmaObject;
use crate::texture::{UNITS, Unit};
use crate::vsh::VertexProgram;
use std::cell::Cell;

/// Attribute slots.
pub(crate) mod attr {
    pub(crate) const POSITION: usize = 0;
    pub(crate) const DIFFUSE: usize = 3;
    pub(crate) const SPECULAR: usize = 4;
    pub(crate) const FOG: usize = 5;
    pub(crate) const TEXTURE0: usize = 9;
    pub(crate) const COUNT: usize = 16;
}

/// Primitive types (SET_BEGIN_END).
mod prim {
    pub(super) const POINTS: u32 = 1;
    pub(super) const LINES: u32 = 2;
    pub(super) const LINE_LOOP: u32 = 3;
    pub(super) const LINE_STRIP: u32 = 4;
    pub(super) const TRIANGLES: u32 = 5;
    pub(super) const TRIANGLE_STRIP: u32 = 6;
    pub(super) const TRIANGLE_FAN: u32 = 7;
    pub(super) const QUADS: u32 = 8;
    pub(super) const QUAD_STRIP: u32 = 9;
    pub(super) const POLYGON: u32 = 10;
}

/// A transformed vertex: screen position and colour.
#[derive(Debug, Clone, Copy, PartialEq)]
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
    /// Texture coordinates (s, t) per unit.
    /// Texture coordinates (s, t, r, q) per unit.
    pub(crate) tex: [[f32; 4]; UNITS],
    /// The fog coordinate.
    pub(crate) fog: f32,
}

/// Where and how to draw: the colour surface.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Surface {
    pub(crate) base: u32,
    pub(crate) limit: u32,
    pub(crate) offset: u32,
    pub(crate) pitch: u32,
    pub(crate) format: u32,
    /// Inclusive clip rectangle.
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

    fn zeta_at(&self, x: i32, y: i32) -> Option<(usize, usize)> {
        let bpp = match self.z_format {
            1 => 2,
            2 => 4,
            _ => return None,
        };
        let off = self.z_offset + self.pixel_offset(x as u32, y as u32, self.z_pitch, bpp);
        if off.saturating_add(bpp - 1) > self.z_limit {
            return None;
        }
        Some((self.z_base.wrapping_add(off) as usize, bpp as usize))
    }

    /// The depth and stencil at a pixel.
    pub(crate) fn read_zeta(&self, ram: &[u8], x: i32, y: i32) -> Option<(u32, u32)> {
        let (at, n) = self.zeta_at(x, y)?;
        let b = ram.get(at..at + n)?;
        Some(if n == 2 {
            (u32::from(u16::from_le_bytes([b[0], b[1]])), 0)
        } else {
            let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            (v >> 8, v & 0xFF)
        })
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
        let Some(b) = ram.get_mut(at..at + n) else { return };
        if n == 2 {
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
}

/// Texture shader stage modes (SET_SHADER_STAGE_PROGRAM, 5 bits per
/// stage). A stage in NONE reads as (0, 0, 0, 1); PASSTHRU hands the
/// combiners its texture coordinates, clamped to 0–1, as a colour; the
/// dependent and dot-product modes are not done yet (they read as NONE).
pub(crate) mod stage {
    pub(crate) const PROJECT2D: u32 = 1;
    pub(crate) const PROJECT3D: u32 = 2;
    pub(crate) const CUBEMAP: u32 = 3;
    pub(crate) const PASSTHRU: u32 = 4;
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
}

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
    history: std::cell::RefCell<Vec<PixelWrite>>,
    attrs: [[f32; 4]; attr::COUNT],
    array_format: [u32; attr::COUNT],
    array_offset: [u32; attr::COUNT],
    pub(crate) dma_vertex: [DmaObject; 2],
    composite: [f32; 16],
    program_mode: bool,
    primitive: u32,
    vertices: Vec<Vertex>,
    inline: Vec<u32>,
    pub(crate) fragment: Fragment,
    combiners: Combiners,
    program: VertexProgram,
    units: [Unit; UNITS],
    /// The texture context DMA objects A and B.
    pub(crate) dma_texture: [DmaObject; 2],
    fog_enabled: bool,
    fog_mode: u32,
    fog_params: [f32; 3],
    point_size: f32,
    /// SET_SHADER_STAGE_PROGRAM: each texture stage's mode, 5 bits each.
    shader_stages: u32,
    /// SET_SHADOW_DEPTH_FUNC: a shadow map's comparison.
    shadow_func: u32,
    cull: bool,
    cull_face: u32,
    front_face: u32,
    clip_min: f32,
    clip_max: Option<f32>,
}

impl Default for Geometry {
    fn default() -> Self {
        let mut attrs = [[0.0, 0.0, 0.0, 1.0]; attr::COUNT];
        attrs[attr::DIFFUSE] = [1.0; 4];
        let mut composite = [0.0; 16];
        for i in 0..4 {
            composite[i * 5] = 1.0;
        }
        Self {
            stats: DrawStats::default(),
            counters: Counters::default(),
            watch: None,
            history: std::cell::RefCell::default(),
            attrs,
            array_format: [0; attr::COUNT],
            array_offset: [0; attr::COUNT],
            dma_vertex: [DmaObject::default(); 2],
            composite,
            program_mode: false,
            primitive: 0,
            vertices: Vec::new(),
            inline: Vec::new(),
            fragment: Fragment::default(),
            combiners: Combiners::default(),
            program: VertexProgram::default(),
            units: [Unit::default(); UNITS],
            dma_texture: [DmaObject::default(); 2],
            fog_enabled: false,
            fog_mode: 0x2601,
            fog_params: [0.0, 0.0, 0.0],
            point_size: 1.0,
            shader_stages: 0,
            shadow_func: 0,
            cull: false,
            cull_face: 0x405,
            front_face: 0x901,
            clip_min: 0.0,
            clip_max: None,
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

/// A D3D colour (0xAARRGGBB) to RGBA.
fn d3d_color(v: u32) -> [f32; 4] {
    let [b, g, r, a] = unorm4(v);
    [r, g, b, a]
}

impl Geometry {
    /// A geometry method; `surface` is where triangles go.
    pub(crate) fn method(&mut self, method: u32, v: u32, ram: &mut [u8], surface: &Surface) {
        let f = f32::from_bits(v);
        if self.fragment.method(method, v)
            || self.program.method(method, v)
            || self.combiners.method(method, v)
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
            0x0680..=0x06BC => self.composite[((method - 0x0680) / 4) as usize] = f,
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
            0x156C => self.attrs[attr::DIFFUSE] = d3d_color(v),
            0x1720..=0x175C => self.array_offset[((method - 0x1720) / 4) as usize] = v,
            0x1760..=0x179C => self.array_format[((method - 0x1760) / 4) as usize] = v,
            0x17FC => self.begin_end(v, ram, surface),
            0x1800 => {
                self.fetch(v & 0xFFFF, ram);
                self.fetch(v >> 16, ram);
            }
            0x1808 => self.fetch(v, ram),
            0x1810 => {
                let start = v & 0x00FF_FFFF;
                for i in 0..=(v >> 24) {
                    self.fetch(start + i, ram);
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

    /// The current attributes as a transformed vertex.
    fn emit(&mut self) {
        let vertex = if self.program_mode {
            let out = self.program.run(&self.attrs);
            let p = out[attr::POSITION];
            let w_inv = if p[3] == 0.0 { 1.0 } else { 1.0 / p[3] };
            Vertex {
                x: p[0],
                y: p[1],
                z: p[2],
                w_inv,
                color: out[attr::DIFFUSE],
                specular: out[attr::SPECULAR],
                fog: out[attr::FOG][0],
                tex: std::array::from_fn(|u| out[attr::TEXTURE0 + u]),
            }
        } else {
            let p = self.attrs[attr::POSITION];
            let m = &self.composite;
            let row = |r: usize| (0..4).map(|c| m[r * 4 + c] * p[c]).sum::<f32>();
            let w = row(3);
            let w = if w == 0.0 { 1.0 } else { w };
            Vertex {
                x: row(0) / w,
                y: row(1) / w,
                z: row(2) / w,
                w_inv: 1.0 / w,
                color: self.attrs[attr::DIFFUSE],
                specular: self.attrs[attr::SPECULAR],
                fog: self.attrs[attr::FOG][0],
                tex: std::array::from_fn(|u| self.attrs[attr::TEXTURE0 + u]),
            }
        };
        self.stats.vertices += 1;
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

    /// Texture stage `u`'s shader mode.
    fn stage_mode(&self, u: usize) -> u32 {
        (self.shader_stages >> (5 * u)) & 0x1F
    }

    /// Whether texture stage `u` samples its (enabled) texture.
    fn samples(&self, u: usize) -> bool {
        matches!(self.stage_mode(u), stage::PROJECT2D | stage::PROJECT3D | stage::CUBEMAP)
            && self.units[u].enabled()
    }

    /// The vertex program and constants, for diagnostics.
    pub(crate) fn program(&self) -> (usize, Vec<[u32; 4]>, Vec<[f32; 4]>) {
        self.program.snapshot()
    }

    /// The statistics so far.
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
            "stages {}; shadow func {}; vertex program {}; {}",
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

    /// Fetches vertex `index` from the vertex arrays and emits it.
    fn fetch(&mut self, index: u32, ram: &[u8]) {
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
            self.inline.clear();
            return;
        }
        if !self.inline.is_empty() {
            self.decode_inline();
        }
        let vs = std::mem::take(&mut self.vertices);
        let n = vs.len();
        match self.primitive {
            prim::POINTS => {
                for v in &vs {
                    self.point(v, ram, surface);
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
                    self.line(&vs[a], &vs[b], ram, surface);
                }
            }
            _ => {
                let tris: Vec<[usize; 3]> = match self.primitive {
                    prim::TRIANGLES => (0..n / 3).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect(),
                    prim::TRIANGLE_STRIP => (2..n)
                        .map(|i| if i % 2 == 0 { [i - 2, i - 1, i] } else { [i - 1, i - 2, i] })
                        .collect(),
                    prim::TRIANGLE_FAN | prim::POLYGON => (2..n).map(|i| [0, i - 1, i]).collect(),
                    prim::QUADS => (0..n / 4)
                        .flat_map(|q| {
                            [[4 * q, 4 * q + 1, 4 * q + 2], [4 * q, 4 * q + 2, 4 * q + 3]]
                        })
                        .collect(),
                    prim::QUAD_STRIP => (0..n.saturating_sub(2) / 2)
                        .flat_map(|q| {
                            let b = 2 * q;
                            [[b, b + 1, b + 3], [b, b + 3, b + 2]]
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                for [a, b, c] in tris {
                    self.triangle(&vs[a], &vs[b], &vs[c], ram, surface);
                }
            }
        }
        self.primitive = 0;
    }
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

/// The values at weights (w0, w1, w2) of three vertices.
fn blend3(v: [&Vertex; 3], w: [f32; 3]) -> Frag {
    let mix = |f: &dyn Fn(&Vertex) -> f32| f(v[0]) * w[0] + f(v[1]) * w[1] + f(v[2]) * w[2];
    Frag {
        color: std::array::from_fn(|i| mix(&|x| x.color[i])),
        specular: std::array::from_fn(|i| mix(&|x| x.specular[i])),
        tex: std::array::from_fn(|u| std::array::from_fn(|i| mix(&|x| x.tex[u][i]))),
        lod: [0.0; UNITS],
        fog: mix(&|x| x.fog),
        z: 0.0,
    }
}

impl Geometry {
    /// Rasterizes one triangle through the fragment pipeline.
    fn triangle(&self, a: &Vertex, b: &Vertex, c: &Vertex, ram: &mut [u8], s: &Surface) {
        bump(&self.counters.triangles);
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area == 0.0 || !area.is_finite() {
            bump(&self.counters.degenerate);
            return;
        }
        if self.cull {
            // A positive area is clockwise on a y-down screen.
            let clockwise = area > 0.0;
            let front = clockwise == (self.front_face == 0x900);
            let culled = match self.cull_face {
                0x404 => front,
                0x408 => true,
                _ => !front,
            };
            if culled {
                bump(&self.counters.culled);
                return;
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
            return;
        }
        let edge = |p: &Vertex, q: &Vertex, x: f32, y: f32| {
            (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x)
        };
        // Top-left rule: a pixel exactly on an edge belongs to the triangle
        // only for top and left edges.
        let top_left = |p: &Vertex, q: &Vertex| (p.y == q.y && q.x < p.x) || q.y < p.y;
        let inside = |w: f32, p: &Vertex, q: &Vertex| w > 0.0 || (w == 0.0 && top_left(p, q));
        // Screen-space and perspective-correct weights at a point.
        let weights = |px: f32, py: f32| {
            let l =
                [edge(b, c, px, py) / area, edge(c, a, px, py) / area, edge(a, b, px, py) / area];
            let q = l[0] * a.w_inv + l[1] * b.w_inv + l[2] * c.w_inv;
            let p = if q != 0.0 {
                [l[0] * a.w_inv / q, l[1] * b.w_inv / q, l[2] * c.w_inv / q]
            } else {
                l
            };
            (l, p)
        };
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                if !(inside(edge(b, c, px, py), b, c)
                    && inside(edge(c, a, px, py), c, a)
                    && inside(edge(a, b, px, py), a, b))
                {
                    continue;
                }
                let (l, p) = weights(px, py);
                let mut f = blend3([a, b, c], p);
                f.z = a.z * l[0] + b.z * l[1] + c.z * l[2];
                // The level of detail from the coordinates one pixel across
                // and one down.
                let (_, px1) = weights(px + 1.0, py);
                let (_, py1) = weights(px, py + 1.0);
                let (fx, fy) = (blend3([a, b, c], px1), blend3([a, b, c], py1));
                for u in 0..UNITS {
                    if self.samples(u) {
                        let (w, h) = self.units[u].scale();
                        let d = |g: &Frag| {
                            ((g.tex[u][0] - f.tex[u][0]) * w).hypot((g.tex[u][1] - f.tex[u][1]) * h)
                        };
                        f.lod[u] = d(&fx).max(d(&fy)).max(1e-12).log2();
                    }
                }
                self.shade(x, y, &f, ram, s);
            }
        }
    }

    /// Draws a point as a square of the point size around its vertex.
    fn point(&self, v: &Vertex, ram: &mut [u8], s: &Surface) {
        let half = self.point_size / 2.0;
        let (x0, x1) = ((v.x - half).round() as i32, (v.x + half).round() as i32 - 1);
        let (y0, y1) = ((v.y - half).round() as i32, (v.y + half).round() as i32 - 1);
        let mut f = blend3([v, v, v], [1.0, 0.0, 0.0]);
        f.z = v.z;
        for y in y0.max(s.y0)..=y1.min(s.y1) {
            for x in x0.max(s.x0)..=x1.min(s.x1) {
                self.shade(x, y, &f, ram, s);
            }
        }
    }

    /// Draws a one-pixel line from `a` to `b` (the end pixel excluded, so
    /// strips do not draw shared ends twice).
    fn line(&self, a: &Vertex, b: &Vertex, ram: &mut [u8], s: &Surface) {
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let steps = dx.abs().max(dy.abs()).round() as i32;
        for i in 0..steps {
            let t = (i as f32 + 0.5) / steps as f32;
            let (x, y) = ((a.x + dx * t).floor() as i32, (a.y + dy * t).floor() as i32);
            if x < s.x0 || x > s.x1 || y < s.y0 || y > s.y1 {
                continue;
            }
            // Perspective-correct weight along the line.
            let q = (1.0 - t) * a.w_inv + t * b.w_inv;
            let pt = if q != 0.0 { t * b.w_inv / q } else { t };
            let mut f = blend3([a, b, a], [1.0 - pt, pt, 0.0]);
            f.z = a.z + (b.z - a.z) * t;
            self.shade(x, y, &f, ram, s);
        }
    }

    /// The fog factor (1 = no fog) of a fog coordinate. Linear is
    /// p0 + c × p1; the exponential modes are exp2 of that (squared for
    /// EXP2); the _ABS modes use |c|. Check the exponential forms against
    /// xemu.
    fn fog_factor(&self, c: f32) -> f32 {
        let c = if matches!(self.fog_mode, 0x802..=0x804) { c.abs() } else { c };
        let x = self.fog_params[0] + c * self.fog_params[1];
        let f = match self.fog_mode {
            0x800 | 0x802 => x.exp2(),
            0x801 | 0x803 => (-(x * x)).exp2(),
            _ => x,
        };
        f.clamp(0.0, 1.0)
    }

    /// Texture stage `u`'s lookup for a fragment: projective (s/q, t/q),
    /// a cube map in direction (s, t, r), or a shadow map compared with r/q.
    fn sample(&self, u: usize, f: &Frag, ram: &[u8]) -> [f32; 4] {
        let unit = &self.units[u];
        let [s, t, r, q] = f.tex[u];
        let mode = self.stage_mode(u);
        if mode == stage::CUBEMAP || unit.cube() {
            // The level of detail of a direction is not tracked: level 0.
            return unit.sample_cube(ram, self.dma_texture, [s, t, r], 0.0);
        }
        let q = if q == 0.0 { 1.0 } else { q };
        if mode == stage::PROJECT3D && unit.depth() {
            let lit = unit.shadow(ram, self.dma_texture, s / q, t / q, r / q, self.shadow_func);
            return [lit; 4];
        }
        unit.sample(ram, self.dma_texture, s / q, t / q, f.lod[u])
    }

    /// Shades one fragment: textures, fog, the combiners, then the tests,
    /// blending and the write.
    fn shade(&self, x: i32, y: i32, f: &Frag, ram: &mut [u8], s: &Surface) {
        bump(&self.counters.fragments);
        let textures: [[f32; 4]; UNITS] = std::array::from_fn(|u| {
            if self.stage_mode(u) == stage::PASSTHRU {
                f.tex[u].map(|c| c.clamp(0.0, 1.0))
            } else if self.samples(u) {
                self.sample(u, f, ram)
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        });
        let fog = if self.fog_enabled { self.fog_factor(f.fog) } else { 1.0 };
        let mut color = f.color;
        if self.combiners.programmed {
            color = self.combiners.run(&Inputs {
                primary: color,
                secondary: f.specular,
                textures,
                fog,
            });
        } else {
            if self.samples(0) {
                for (c, t) in color.iter_mut().zip(textures[0]) {
                    *c *= t;
                }
            }
            let fog_color = self.combiners.fog_color();
            for i in 0..3 {
                color[i] = fog_color[i] + (color[i] - fog_color[i]) * fog;
            }
        }
        let z_max = self.clip_max.unwrap_or(s.depth_max() as f32);
        let z = f.z.clamp(self.clip_min, z_max).round() as u32;
        let zeta = s.read_zeta(ram, x, y);
        let out = self.fragment.test(color, z, zeta);
        if out.depth.is_some() || out.stencil.is_some() {
            s.write_zeta(ram, x, y, out.depth, out.stencil);
        }
        let Some(src) = out.color else {
            bump(&self.counters.rejected);
            return;
        };
        bump(&self.counters.written);
        let dst = read_pixel(ram, s, x, y);
        let blended = self.fragment.blend(src, dst);
        let writes = self.fragment.writes();
        let color = std::array::from_fn(|i| if writes[i] { blended[i] } else { dst[i] });
        write_pixel(ram, s, x, y, color);
        if let Some(at) = self.watch
            && pixel_address(s, x, y) == at
        {
            let mut history = self.history.borrow_mut();
            if history.len() < HISTORY {
                history.push(PixelWrite {
                    primitive: self.stats.primitives,
                    before: dst,
                    primary: f.color,
                    secondary: f.specular,
                    coords: f.tex,
                    textures,
                    source: src,
                    after: read_pixel(ram, s, x, y),
                    state: self.describe(),
                });
            }
        }
    }
}

/// Reads a pixel as RGBA 0–1.
/// The physical address of a colour surface pixel.
fn pixel_address(s: &Surface, x: i32, y: i32) -> u32 {
    let bpp: u32 = if matches!(s.format & 0xF, 1..=3) { 2 } else { 4 };
    s.base.wrapping_add(s.offset + s.pixel_offset(x as u32, y as u32, s.pitch, bpp))
}

fn read_pixel(ram: &[u8], s: &Surface, x: i32, y: i32) -> [f32; 4] {
    let bpp: u32 = if matches!(s.format & 0xF, 1..=3) { 2 } else { 4 };
    let at = pixel_address(s, x, y) as usize;
    let Some(px) = ram.get(at..at + bpp as usize) else { return [0.0; 4] };
    if bpp == 4 {
        let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
        let ch = |shift: u32| ((v >> shift) & 0xFF) as f32 / 255.0;
        return [ch(16), ch(8), ch(0), ch(24)];
    }
    let v = u32::from(u16::from_le_bytes([px[0], px[1]]));
    if s.format & 0xF == 3 {
        [((v >> 11) & 31) as f32 / 31.0, ((v >> 5) & 63) as f32 / 63.0, (v & 31) as f32 / 31.0, 1.0]
    } else {
        [((v >> 10) & 31) as f32 / 31.0, ((v >> 5) & 31) as f32 / 31.0, (v & 31) as f32 / 31.0, 1.0]
    }
}

/// Writes a pixel in the surface's format.
fn write_pixel(ram: &mut [u8], s: &Surface, x: i32, y: i32, color: [f32; 4]) {
    let bpp: u32 = if matches!(s.format & 0xF, 1..=3) { 2 } else { 4 };
    let off = s.offset + s.pixel_offset(x as u32, y as u32, s.pitch, bpp);
    if off.saturating_add(bpp - 1) > s.limit {
        return;
    }
    let at = s.base.wrapping_add(off) as usize;
    let Some(px) = ram.get_mut(at..at + bpp as usize) else { return };
    let q = |v: f32, max: f32| (v.clamp(0.0, 1.0) * max).round() as u32;
    let [r, g, b, a] = color;
    if bpp == 4 {
        let v = q(a, 255.0) << 24 | q(r, 255.0) << 16 | q(g, 255.0) << 8 | q(b, 255.0);
        px.copy_from_slice(&v.to_le_bytes());
    } else if s.format & 0xF == 3 {
        let v = q(r, 31.0) << 11 | q(g, 63.0) << 5 | q(b, 31.0);
        px.copy_from_slice(&(v as u16).to_le_bytes());
    } else {
        let v = q(r, 31.0) << 10 | q(g, 31.0) << 5 | q(b, 31.0);
        px.copy_from_slice(&(v as u16).to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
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
    fn packed_normals_unpack_to_signed_components() {
        // x = 1023 (1.0), y = -1023 (-1.0), z = 0.
        let v = 1023 | ((-1023i32 as u32) & 0x7FF) << 11;
        assert_eq!(super::cmp_normal(v), [1.0, -1.0, 0.0, 1.0]);
        assert_eq!(super::cmp_normal(511 << 22)[2], 1.0, "z has 10 bits");
    }
}
