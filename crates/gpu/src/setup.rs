//! Primitive setup beyond the vertices: flat shading, polygon offset and
//! point sprites.
//!
//! | method | state |
//! |--------|-------|
//! | 0x031C | point sprites: a point's square has coordinates 0 to 1 on texture unit 3 |
//! | 0x0338 | offset filled polygons in depth |
//! | 0x037C | shade mode: 0x1D00 flat, 0x1D01 smooth |
//! | 0x0384, 0x0388 | the offset's slope factor and bias |
//! | 0x09FC | which vertex gives a flat polygon its colour: 0 the last, 1 the first |
//!
//! Not in save states: replayed from Kelvin's method record.

use crate::pgraph::{Vertex, prim};

/// The setup registers.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Setup {
    flat: bool,
    first: bool,
    sprites: bool,
    offset: bool,
    scale: f32,
    bias: f32,
}

impl Setup {
    /// The methods held here, for replaying them.
    pub(crate) const METHODS: [u32; 6] = [0x031C, 0x0338, 0x037C, 0x0384, 0x0388, 0x09FC];

    /// A method; false if it is not one of these.
    pub(crate) fn method(&mut self, method: u32, v: u32) -> bool {
        match method {
            0x031C => self.sprites = v != 0,
            0x0338 => self.offset = v != 0,
            0x037C => self.flat = v == 0x1D00,
            0x0384 => self.scale = f32::from_bits(v),
            0x0388 => self.bias = f32::from_bits(v),
            0x09FC => self.first = v & 1 != 0,
            _ => return false,
        }
        true
    }

    /// Whether colours are flat.
    pub(crate) fn flat(&self) -> bool {
        self.flat
    }

    /// Whether points are sprites.
    pub(crate) fn sprites(&self) -> bool {
        self.sprites
    }

    /// Whether filled polygons are offset in depth.
    pub(crate) fn offsets(&self) -> bool {
        self.offset && (self.scale != 0.0 || self.bias != 0.0)
    }

    /// Of the triangle `t` (vertex numbers, in the order the primitive makes
    /// them), the vertex whose colours a flat one takes. Quads and quad
    /// strips take their last whatever the setting, polygons their first.
    pub(crate) fn provoking(&self, primitive: u32, t: [usize; 3]) -> usize {
        let newest = t[0].max(t[1]).max(t[2]);
        let oldest = t[0].min(t[1]).min(t[2]);
        match primitive {
            prim::QUADS | prim::QUAD_STRIP => {
                let per = if primitive == prim::QUADS { 4 } else { 2 };
                // The newest vertex is the quad's third or fourth.
                newest / per * per + per - 1
            }
            prim::POLYGON => 0,
            // A fan's first is not its centre.
            prim::TRIANGLE_FAN if self.first => newest - 1,
            _ if self.first => oldest,
            _ => newest,
        }
    }

    /// The first or the last vertex of a line.
    pub(crate) fn line_provoking(&self, (a, b): (usize, usize)) -> usize {
        if self.first { a } else { b }
    }

    /// How much deeper a triangle is drawn: the bias, plus the factor times
    /// its steepest slope in depth per pixel (its vertices unscaled).
    pub(crate) fn depth_offset(&self, [a, b, c]: &[Vertex; 3]) -> f32 {
        let (x1, y1, z1) = (b.x - a.x, b.y - a.y, b.z - a.z);
        let (x2, y2, z2) = (c.x - a.x, c.y - a.y, c.z - a.z);
        let area = x1 * y2 - x2 * y1;
        let (dx, dy) = ((z1 * y2 - z2 * y1) / area, (z2 * x1 - z1 * x2) / area);
        let slope = dx.abs().max(dy.abs());
        self.bias + if slope.is_finite() { self.scale * slope } else { 0.0 }
    }
}
