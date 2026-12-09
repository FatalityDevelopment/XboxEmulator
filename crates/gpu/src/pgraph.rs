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
//! Rasterization: triangles only (points and lines are recorded and
//! skipped), with face culling, edge functions and the top-left fill rule,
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
//! default stage).
//!
//! Culling (0x0308 enable, 0x039C face, 0x03A0 front face: 0x900 CW, 0x901
//! CCW) judges winding in y-down screen space; check the convention
//! against xemu.
//!
//! Reference: NV097 method names from nxdk's and xemu's `nv2a_regs.h`;
//! envytools "NV20 3D"; the D3D8 vertex formats.

use crate::combiner::{Combiners, Inputs};
use crate::fragment::Fragment;
use crate::pfifo::dma_object;
use crate::texture::{UNITS, Unit};
use crate::vsh::VertexProgram;

/// Attribute slots.
pub(crate) mod attr {
    pub(crate) const POSITION: usize = 0;
    pub(crate) const DIFFUSE: usize = 3;
    pub(crate) const SPECULAR: usize = 4;
    pub(crate) const TEXTURE0: usize = 9;
    pub(crate) const COUNT: usize = 16;
}

/// Primitive types (SET_BEGIN_END).
mod prim {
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
    pub(crate) tex: [[f32; 2]; UNITS],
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
}

impl Surface {
    /// The largest depth value of the zeta format.
    pub(crate) fn depth_max(&self) -> u32 {
        if self.z_format == 1 { 0xFFFF } else { 0xFF_FFFF }
    }

    fn zeta_at(&self, x: i32, y: i32) -> Option<(usize, usize)> {
        let bpp = match self.z_format {
            1 => 2,
            2 => 4,
            _ => return None,
        };
        let off = self.z_offset + y as u32 * self.z_pitch + x as u32 * bpp;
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

/// The geometry state.
#[derive(Debug, Clone)]
pub(crate) struct Geometry {
    attrs: [[f32; 4]; attr::COUNT],
    array_format: [u32; attr::COUNT],
    array_offset: [u32; attr::COUNT],
    pub(crate) dma_vertex: [u32; 2],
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
    pub(crate) dma_texture: [u32; 2],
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
            attrs,
            array_format: [0; attr::COUNT],
            array_offset: [0; attr::COUNT],
            dma_vertex: [0; 2],
            composite,
            program_mode: false,
            primitive: 0,
            vertices: Vec::new(),
            inline: Vec::new(),
            fragment: Fragment::default(),
            combiners: Combiners::default(),
            program: VertexProgram::default(),
            units: [Unit::default(); UNITS],
            dma_texture: [0; 2],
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
                tex: std::array::from_fn(|u| {
                    let t = out[attr::TEXTURE0 + u];
                    [t[0], t[1]]
                }),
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
                tex: std::array::from_fn(|u| {
                    let t = self.attrs[attr::TEXTURE0 + u];
                    [t[0], t[1]]
                }),
            }
        };
        self.vertices.push(vertex);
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
            let dma = dma_object(ram, self.dma_vertex[usize::from(offset & 0x8000_0000 != 0)]);
            let at =
                dma.base.wrapping_add(offset & 0x7FFF_FFFF).wrapping_add(index * stride) as usize;
            let bytes = |n: usize| ram.get(at..at + n);
            let mut value = [0.0, 0.0, 0.0, 1.0];
            match format & 0xF {
                3 => {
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
                1 | 4 => {
                    if let Some(b) = bytes(4) {
                        let word = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        value = if format & 0xF == 1 { d3d_color(word) } else { unorm4(word) };
                    }
                }
                2 | 5 => {
                    if let Some(b) = bytes(2 * size) {
                        for (c, v) in value.iter_mut().enumerate().take(size.min(4)) {
                            let s = f32::from(i16::from_le_bytes([b[2 * c], b[2 * c + 1]]));
                            *v = if format & 0xF == 2 { s / 32767.0 } else { s };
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
                    3 => {
                        for (c, v) in value.iter_mut().enumerate().take(size.min(4)) {
                            *v = f32::from_bits(word(c));
                        }
                        size
                    }
                    1 => {
                        value = d3d_color(word(0));
                        1
                    }
                    4 => {
                        value = unorm4(word(0));
                        1
                    }
                    2 | 5 => {
                        for (c, v) in value.iter_mut().enumerate().take(size.min(4)) {
                            let s = f32::from((word(c / 2) >> (16 * (c % 2))) as u16 as i16);
                            *v = if format & 0xF == 2 { s / 32767.0 } else { s };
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
            self.primitive = v;
            self.vertices.clear();
            self.inline.clear();
            return;
        }
        if !self.inline.is_empty() {
            self.decode_inline();
        }
        let vs = std::mem::take(&mut self.vertices);
        let tris: Vec<[usize; 3]> = match self.primitive {
            prim::TRIANGLES => (0..vs.len() / 3).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect(),
            prim::TRIANGLE_STRIP => (2..vs.len())
                .map(|i| if i % 2 == 0 { [i - 2, i - 1, i] } else { [i - 1, i - 2, i] })
                .collect(),
            prim::TRIANGLE_FAN | prim::POLYGON => (2..vs.len()).map(|i| [0, i - 1, i]).collect(),
            prim::QUADS => (0..vs.len() / 4)
                .flat_map(|q| [[4 * q, 4 * q + 1, 4 * q + 2], [4 * q, 4 * q + 2, 4 * q + 3]])
                .collect(),
            prim::QUAD_STRIP => (0..vs.len().saturating_sub(2) / 2)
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
        self.primitive = 0;
    }
}

impl Geometry {
    /// Rasterizes one triangle through the fragment pipeline.
    fn triangle(&self, a: &Vertex, b: &Vertex, c: &Vertex, ram: &mut [u8], s: &Surface) {
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area == 0.0 || !area.is_finite() {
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
                return;
            }
        }
        // Orient so edge functions are >= 0 inside.
        let (b, c, area) = if area < 0.0 { (c, b, -area) } else { (b, c, area) };
        let min_x = a.x.min(b.x).min(c.x).floor().max(s.x0 as f32) as i32;
        let max_x = a.x.max(b.x).max(c.x).ceil().min(s.x1 as f32) as i32;
        let min_y = a.y.min(b.y).min(c.y).floor().max(s.y0 as f32) as i32;
        let max_y = a.y.max(b.y).max(c.y).ceil().min(s.y1 as f32) as i32;
        let edge = |p: &Vertex, q: &Vertex, x: f32, y: f32| {
            (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x)
        };
        // Top-left rule: a pixel exactly on an edge belongs to the triangle
        // only for top and left edges.
        let top_left = |p: &Vertex, q: &Vertex| (p.y == q.y && q.x < p.x) || q.y < p.y;
        let inside = |w: f32, p: &Vertex, q: &Vertex| w > 0.0 || (w == 0.0 && top_left(p, q));
        let z_max = self.clip_max.unwrap_or(s.depth_max() as f32);
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = edge(b, c, px, py);
                let w1 = edge(c, a, px, py);
                let w2 = edge(a, b, px, py);
                if !(inside(w0, b, c) && inside(w1, c, a) && inside(w2, a, b)) {
                    continue;
                }
                let (l0, l1, l2) = (w0 / area, w1 / area, w2 / area);
                // Perspective-correct weights for the colour.
                let q = l0 * a.w_inv + l1 * b.w_inv + l2 * c.w_inv;
                let (p0, p1, p2) = if q != 0.0 {
                    (l0 * a.w_inv / q, l1 * b.w_inv / q, l2 * c.w_inv / q)
                } else {
                    (l0, l1, l2)
                };
                let mut color: [f32; 4] =
                    std::array::from_fn(|i| a.color[i] * p0 + b.color[i] * p1 + c.color[i] * p2);
                let lerp = |f: &dyn Fn(&Vertex) -> f32| f(a) * p0 + f(b) * p1 + f(c) * p2;
                let textures: [[f32; 4]; UNITS] = std::array::from_fn(|u| {
                    if self.units[u].enabled() {
                        let (s0, t0) = (lerp(&|v| v.tex[u][0]), lerp(&|v| v.tex[u][1]));
                        self.units[u].sample(ram, self.dma_texture, s0, t0)
                    } else {
                        [0.0, 0.0, 0.0, 1.0]
                    }
                });
                if self.combiners.programmed {
                    let specular = std::array::from_fn(|i| lerp(&|v| v.specular[i]));
                    color = self.combiners.run(&Inputs {
                        primary: color,
                        secondary: specular,
                        textures,
                    });
                } else if self.units[0].enabled() {
                    for (c, t) in color.iter_mut().zip(textures[0]) {
                        *c *= t;
                    }
                }
                let z = (a.z * l0 + b.z * l1 + c.z * l2).clamp(self.clip_min, z_max).round() as u32;
                let zeta = s.read_zeta(ram, x, y);
                let out = self.fragment.test(color, z, zeta);
                if out.depth.is_some() || out.stencil.is_some() {
                    s.write_zeta(ram, x, y, out.depth, out.stencil);
                }
                let Some(src) = out.color else { continue };
                let dst = read_pixel(ram, s, x, y);
                let blended = self.fragment.blend(src, dst);
                let writes = self.fragment.writes();
                let color = std::array::from_fn(|i| if writes[i] { blended[i] } else { dst[i] });
                write_pixel(ram, s, x, y, color);
            }
        }
    }
}

/// Reads a pixel as RGBA 0–1.
fn read_pixel(ram: &[u8], s: &Surface, x: i32, y: i32) -> [f32; 4] {
    let bpp: u32 = if matches!(s.format & 0xF, 1..=3) { 2 } else { 4 };
    let at = s.base.wrapping_add(s.offset + y as u32 * s.pitch + x as u32 * bpp) as usize;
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
    let off = s.offset + y as u32 * s.pitch + x as u32 * bpp;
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
}
