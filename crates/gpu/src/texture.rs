//! Kelvin's four texture units: their state, texel decoding and sampling.
//!
//! Each unit's registers are at 0x1B00 + unit × 0x40:
//!
//! | Offset | Register |
//! |---|---|
//! | 0x00 | OFFSET: the texture's address in its DMA object |
//! | 0x04 | FORMAT: context DMA (bits 1–0: 1 A, 2 B), cube map (2), colour format (15–8), mip levels (19–16), log2 width (23–20) and height (27–24) |
//! | 0x08 | ADDRESS: U mode (3–0), V mode (11–8): 1 wrap, 2 mirror, 3 clamp to edge, 4 border, 5 clamp |
//! | 0x0C | CONTROL0: enable (bit 30) |
//! | 0x10 | CONTROL1: the linear pitch (31–16) |
//! | 0x14 | FILTER: LOD bias (12–0, signed, 1/256), minify (23–16): 1 box and 2 tent on level 0, 3/4 box/tent on the nearest level, 5/6 box/tent blending two levels; magnify (27–24): 1 box, 2 tent |
//! | 0x1C | IMAGE_RECT: a linear texture's width (31–16) and height (15–0) |
//! | 0x20 | PALETTE: DMA (bit 0) and address (31–6) |
//! | 0x24 | BORDER_COLOR (A8R8G8B8) |
//!
//! Swizzled formats store texels in Morton order (the bits of x and y
//! interleaved, x first); linear (LU_IMAGE) ones are rows at the pitch and
//! take unnormalized coordinates and have no mip levels; DXT ones are 4×4
//! blocks in rows. Mip levels follow each other, each half the size (at
//! least one texel, or one DXT block).
//!
//! A cube map is six swizzled faces in the order +X, −X, +Y, −Y, +Z, −Z,
//! each with its mip chain, each starting at a multiple of 128 bytes. A
//! direction picks the face of its largest component, as in OpenGL.
//!
//! Depth formats (Y16 and X8Y24, fixed point) hold a depth texture: a
//! shadow map when a PROJECT3D stage samples it, which compares the stored
//! depth with r/q (in the format's depth units) by the function of
//! SET_SHADOW_DEPTH_FUNC and returns 1 or 0 in every channel; bilinear
//! filtering blends the four texels' results (percentage-closer).
//!
//! Reference: NV097 method and format names from nxdk's and xemu's
//! `nv2a_regs.h`; the S3TC (DXT) block formats.

use crate::pfifo::DmaObject;

/// Texture units.
pub(crate) const UNITS: usize = 4;

/// How a colour format stores texels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    Swizzled,
    Linear,
    Compressed,
}

/// A colour format's layout and bytes per texel (0 for DXT).
fn layout(color: u32) -> Option<(Layout, u32)> {
    Some(match color {
        0x00 | 0x01 | 0x0B | 0x19 => (Layout::Swizzled, 1),
        0x02..=0x05 | 0x1A => (Layout::Swizzled, 2),
        0x06 | 0x07 => (Layout::Swizzled, 4),
        0x0C | 0x0E | 0x0F => (Layout::Compressed, 0),
        0x13 | 0x1B | 0x1F => (Layout::Linear, 1),
        0x10 | 0x11 | 0x1C | 0x1D | 0x20 => (Layout::Linear, 2),
        0x12 | 0x1E => (Layout::Linear, 4),
        // Depth: Y16 swizzled; X8Y24 and Y16 linear (fixed point only).
        depth::Y16_SWIZZLED => (Layout::Swizzled, 2),
        depth::X8Y24 => (Layout::Linear, 4),
        depth::Y16 => (Layout::Linear, 2),
        _ => return None,
    })
}

/// The depth texture formats (fixed point).
mod depth {
    pub(super) const Y16_SWIZZLED: u32 = 0x2C;
    pub(super) const X8Y24: u32 = 0x2E;
    pub(super) const Y16: u32 = 0x30;
}

/// A stored depth texel and the largest depth of its format.
fn stored_depth(color: u32, raw: u32) -> Option<(f32, f32)> {
    match color {
        depth::X8Y24 => Some(((raw >> 8) as f32, 0xFF_FFFF as f32)),
        depth::Y16 | depth::Y16_SWIZZLED => Some(((raw & 0xFFFF) as f32, 0xFFFF as f32)),
        _ => None,
    }
}

/// Whether `stored` passes a shadow depth function (NEVER 0, LESS,
/// EQUAL, LEQUAL, GREATER, NOTEQUAL, GEQUAL, ALWAYS 7) against `reference`.
fn shadow_passes(func: u32, stored: f32, reference: f32) -> bool {
    match func & 7 {
        0 => false,
        1 => stored < reference,
        2 => stored == reference,
        3 => stored <= reference,
        4 => stored > reference,
        5 => stored != reference,
        6 => stored >= reference,
        _ => true,
    }
}

/// The cube face a direction points at and its 0–1 coordinates on it.
fn cube_face(d: [f32; 3]) -> (u32, f32, f32) {
    let [x, y, z] = d;
    let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
    let (face, sc, tc, ma) = if ax >= ay && ax >= az {
        if x >= 0.0 { (0, -z, -y, ax) } else { (1, z, -y, ax) }
    } else if ay >= az {
        if y >= 0.0 { (2, x, z, ay) } else { (3, x, -z, ay) }
    } else if z >= 0.0 {
        (4, x, -y, az)
    } else {
        (5, -x, -y, az)
    };
    if ma == 0.0 {
        return (face, 0.5, 0.5);
    }
    (face, (sc / ma + 1.0) / 2.0, (tc / ma + 1.0) / 2.0)
}

/// Four channels of `raw`, each its (shift, largest value), to 0–1. All
/// four at once: a colour put together channel by channel in memory and
/// then read as a vector waits for the stores.
#[inline(always)]
fn channels(raw: u32, shift: [u32; 4], max: [u32; 4]) -> [f32; 4] {
    let v: [i32; 4] = std::array::from_fn(|i| (raw >> shift[i] & max[i]) as i32);
    std::array::from_fn(|i| v[i] as f32 / max[i] as f32)
}

/// An A8R8G8B8 colour to RGBA 0–1.
#[inline(always)]
pub(crate) fn argb(raw: u32) -> [f32; 4] {
    channels(raw, [16, 8, 0, 24], [255; 4])
}

/// `rgba` with alpha 1.
#[inline(always)]
fn opaque([r, g, b, _]: [f32; 4]) -> [f32; 4] {
    [r, g, b, 1.0]
}

/// `x.floor()` without a call into the maths library (the baseline x86-64
/// has no instruction for it).
fn floor(x: f32) -> f32 {
    if x.abs() < 8_388_608.0 {
        let t = x as i32 as f32;
        if t > x { t - 1.0 } else { t }
    } else {
        // Whole already, or not a number.
        x
    }
}

/// Decodes one texel of a non-compressed, non-palette format to RGBA.
#[inline(always)]
fn decode(color: u32, raw: u32) -> [f32; 4] {
    let byte = |s: u32| (raw >> s & 0xFF) as f32 / 255.0;
    match color {
        // Y8, AY8.
        0x00 | 0x13 => opaque([byte(0); 4]),
        0x01 | 0x1B => [byte(0); 4],
        // A1R5G5B5, X1R5G5B5.
        0x02 | 0x10 => channels(raw, [10, 5, 0, 15], [31, 31, 31, 1]),
        0x03 | 0x1C => opaque(channels(raw, [10, 5, 0, 15], [31, 31, 31, 1])),
        // A4R4G4B4.
        0x04 | 0x1D => channels(raw, [8, 4, 0, 12], [15; 4]),
        // R5G6B5.
        0x05 | 0x11 => rgb565(raw),
        // A8R8G8B8, X8R8G8B8.
        0x06 | 0x12 => argb(raw),
        0x07 | 0x1E => opaque(argb(raw)),
        // A8.
        0x19 | 0x1F => [0.0, 0.0, 0.0, byte(0)],
        // A8Y8: luminance in the low byte.
        0x1A | 0x20 => channels(raw, [0, 0, 0, 8], [255; 4]),
        // A depth texture read as a colour: the depth in every channel.
        _ => stored_depth(color, raw).map_or([0.0, 0.0, 0.0, 1.0], |(d, max)| [d / max; 4]),
    }
}

/// An R5G6B5 colour to RGB 0–1 (and an opaque alpha).
#[inline(always)]
fn rgb565(v: u32) -> [f32; 4] {
    opaque(channels(v, [11, 5, 0, 0], [31, 63, 31, 1]))
}

/// Texel `i` (row-major) of the DXT block at `at`.
fn dxt(ram: &[u8], at: usize, color: u32, i: u32) -> [f32; 4] {
    let dxt1 = color == 0x0C;
    let Some(b) = ram.get(at..at + if dxt1 { 8 } else { 16 }) else { return [0.0; 4] };
    let colors = if dxt1 { b } else { &b[8..] };
    let (c0, c1) =
        (u16::from_le_bytes([colors[0], colors[1]]), u16::from_le_bytes([colors[2], colors[3]]));
    let (a, bb) = (rgb565(u32::from(c0)), rgb565(u32::from(c1)));
    let index = (u32::from_le_bytes([colors[4], colors[5], colors[6], colors[7]]) >> (2 * i)) & 3;
    let mix = |p: f32, q: f32, t: f32| p + (q - p) * t;
    let lerp = |t: f32| -> [f32; 4] { std::array::from_fn(|k| mix(a[k], bb[k], t)) };
    // The block's four colours (the indices are as good as random: no
    // branch on them).
    let palette = if dxt1 && c0 <= c1 {
        [a, bb, lerp(0.5), [0.0; 4]]
    } else {
        [a, bb, lerp(1.0 / 3.0), lerp(2.0 / 3.0)]
    };
    let mut out = palette[index as usize];
    match color {
        0x0E => {
            let row =
                u32::from(u16::from_le_bytes([b[i as usize / 4 * 2], b[i as usize / 4 * 2 + 1]]));
            out[3] = (row >> (4 * (i % 4)) & 15) as f32 / 15.0;
        }
        0x0F => {
            let (a0, a1) = (f32::from(b[0]) / 255.0, f32::from(b[1]) / 255.0);
            let bits = u64::from_le_bytes([b[2], b[3], b[4], b[5], b[6], b[7], 0, 0]);
            let k = (bits >> (3 * i)) & 7;
            out[3] = match k {
                0 => a0,
                1 => a1,
                _ if b[0] > b[1] => mix(a0, a1, (k - 1) as f32 / 7.0),
                6 => 0.0,
                7 => 1.0,
                _ => mix(a0, a1, (k - 1) as f32 / 5.0),
            };
        }
        _ => {}
    }
    out
}

/// The low 16 bits of `v` moved to the even bits.
fn spread(v: u32) -> u32 {
    let v = (v | v << 8) & 0x00FF_00FF;
    let v = (v | v << 4) & 0x0F0F_0F0F;
    let v = (v | v << 2) & 0x3333_3333;
    (v | v << 1) & 0x5555_5555
}

/// The bits x contributes to a Morton offset (see [`swizzle`]).
fn swizzle_x(x: u32, w: u32, h: u32) -> u32 {
    let side = w.min(h);
    let bits = side.trailing_zeros();
    let x = x & (w - 1);
    spread(x & (side - 1)) | x >> bits << (2 * bits)
}

/// The bits y contributes to a Morton offset.
fn swizzle_y(y: u32, w: u32, h: u32) -> u32 {
    let side = w.min(h);
    let bits = side.trailing_zeros();
    let y = y & (h - 1);
    spread(y & (side - 1)) << 1 | y >> bits << (2 * bits)
}

/// The bit-interleaved (Morton) offset of texel (x, y), x first, in a
/// texture of `w` × `h` texels (powers of two): the bits both sizes have
/// alternate, and the longer side's others follow.
pub(crate) fn swizzle(x: u32, y: u32, w: u32, h: u32) -> u32 {
    swizzle_x(x, w, h) | swizzle_y(y, w, h)
}

/// What one coordinate contributes to a texel's place: bytes, and (DXT)
/// its index in a block. The parts of a texel's coordinates add up.
#[derive(Clone, Copy)]
struct Part {
    offset: u32,
    index: u32,
}

impl Part {
    /// Off the texture: the border colour.
    const BORDER: Self = Self { offset: 0, index: u32::MAX };

    fn border(self) -> bool {
        self.index == u32::MAX
    }
}

/// One texture unit's state.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Unit {
    offset: u32,
    format: u32,
    address: u32,
    control0: u32,
    control1: u32,
    filter: u32,
    rect: u32,
    palette: u32,
    border: u32,
    /// Derived when a register changes: each level's size and byte offset
    /// (level 16 is the whole chain), and a cube face's stride.
    levels: [(u32, u32, usize); 17],
    face_stride: usize,
    /// The colour format's layout and bytes per texel.
    kind: Option<(Layout, u32)>,
}

impl Unit {
    /// A register write (`reg` is the offset within the unit's block).
    pub(crate) fn write(&mut self, reg: u32, v: u32) {
        match reg {
            0x00 => self.offset = v,
            0x04 => self.format = v,
            0x08 => self.address = v,
            0x0C => self.control0 = v,
            0x10 => self.control1 = v,
            0x14 => self.filter = v,
            0x1C => self.rect = v,
            0x20 => self.palette = v,
            0x24 => self.border = v,
            _ => return,
        }
        self.derive();
    }

    /// Recomputes the level table and the face stride.
    fn derive(&mut self) {
        self.kind = layout(self.color());
        let (w, h) = self.size();
        let layout = self.kind;
        let compressed_block = self.block_bytes() as usize;
        let bytes = |w: u32, h: u32| -> usize {
            match layout {
                Some((Layout::Compressed, _)) => {
                    (w.div_ceil(4) * h.div_ceil(4)) as usize * compressed_block
                }
                Some((_, bpp)) => (w * h * bpp) as usize,
                None => 0,
            }
        };
        let (mut lw, mut lh, mut offset) = (w, h, 0);
        for level in &mut self.levels {
            *level = (lw, lh, offset);
            offset += bytes(lw, lh);
            lw = (lw / 2).max(1);
            lh = (lh / 2).max(1);
        }
        let chain = self.levels[self.levels() as usize].2;
        self.face_stride = chain.next_multiple_of(128);
    }

    /// The state as the host renderer's job holds it (`crate::host`): 61
    /// words (the registers, the face stride and the level table).
    pub(crate) fn encode(&self, out: &mut [u32]) {
        out[..10].copy_from_slice(&[
            self.offset,
            self.format,
            self.address,
            self.control0,
            self.control1,
            self.filter,
            self.rect,
            self.palette,
            self.border,
            self.face_stride as u32,
        ]);
        for (i, &(w, h, offset)) in self.levels.iter().enumerate() {
            out[10 + 3 * i..13 + 3 * i].copy_from_slice(&[w, h, offset as u32]);
        }
    }

    /// The RAM a sampled unit reads: its texels (every level, every face),
    /// and its palette; (address, length) pairs.
    pub(crate) fn extent(&self, dma: [DmaObject; 2]) -> Vec<(u64, u64)> {
        let d = dma[usize::from(self.format & 3 == 2)];
        let base = u64::from(d.base.wrapping_add(self.offset));
        let chain = self.levels[self.levels() as usize].2 as u64;
        let bytes = match self.kind {
            Some((Layout::Linear, bpp)) => {
                let (w, h) = self.size();
                u64::from((self.control1 >> 16) * (h - 1) + w * bpp)
            }
            _ if self.cube() => 6 * self.face_stride as u64,
            _ => chain,
        };
        let mut out = vec![(base, bytes)];
        if self.color() == 0x0B {
            let pal = dma[(self.palette & 1) as usize].base.wrapping_add(self.palette & !0x3F);
            out.push((u64::from(pal), 1024));
        }
        out
    }

    /// Whether sampling depends on the level of detail: not when there is
    /// one level and it is filtered the same enlarged and reduced.
    pub(crate) fn uses_lod(&self) -> bool {
        self.levels() > 1 || self.enlarges_smoothly() != self.reduces_smoothly()
    }

    /// Whether the magnification filter is bilinear.
    fn enlarges_smoothly(&self) -> bool {
        (self.filter >> 24) & 0xF == 2
    }

    /// Whether the minification filter is bilinear within a level.
    fn reduces_smoothly(&self) -> bool {
        matches!((self.filter >> 16) & 0xFF, 2 | 4 | 6 | 7)
    }

    /// Whether the unit is enabled with a format it can sample.
    pub(crate) fn enabled(&self) -> bool {
        self.control0 & (1 << 30) != 0 && self.kind.is_some()
    }

    fn color(&self) -> u32 {
        (self.format >> 8) & 0xFF
    }

    /// Width and height in texels.
    fn size(&self) -> (u32, u32) {
        match self.kind {
            Some((Layout::Linear, _)) => ((self.rect >> 16).max(1), (self.rect & 0xFFFF).max(1)),
            _ => (1 << ((self.format >> 20) & 0xF), 1 << ((self.format >> 24) & 0xF)),
        }
    }

    /// Whether coordinates are in texels rather than 0–1.
    pub(crate) fn unnormalized(&self) -> bool {
        matches!(self.kind, Some((Layout::Linear, _)))
    }

    /// Applies an address mode to a texel coordinate; `None` means the
    /// border colour.
    #[inline(always)]
    fn address(mode: u32, c: i64, size: u32) -> Option<u32> {
        let n = i64::from(size);
        // Swizzled and compressed textures: no division.
        if size & (size - 1) == 0 && matches!(mode, 1 | 2) {
            let m = c & (2 * n - 1);
            let mirrored = mode == 2 && m >= n;
            return Some((if mirrored { 2 * n - 1 - m } else { m & (n - 1) }) as u32);
        }
        Some(match mode {
            1 => c.rem_euclid(n) as u32,
            2 => {
                let m = c.rem_euclid(2 * n);
                (if m < n { m } else { 2 * n - 1 - m }) as u32
            }
            4 if c < 0 || c >= n => return None,
            _ => c.clamp(0, n - 1) as u32,
        })
    }

    /// The number of mip levels.
    fn levels(&self) -> u32 {
        if self.unnormalized() { 1 } else { ((self.format >> 16) & 0xF).max(1) }
    }

    /// The unit's offset and format, for diagnostics.
    pub(crate) fn describe(&self) -> String {
        format!("{:08x}/{:08x}", self.offset, self.format)
    }

    /// Whether the texture is a cube map.
    pub(crate) fn cube(&self) -> bool {
        self.format & 4 != 0
    }

    /// Whether the texture holds depths.
    pub(crate) fn depth(&self) -> bool {
        stored_depth(self.color(), 0).is_some()
    }

    /// The bytes from one cube face to the next: its mip chain, rounded up
    /// to 128 bytes.
    fn face_stride(&self) -> usize {
        self.face_stride
    }

    /// The size of a level, and its byte offset from level 0.
    fn level(&self, level: u32) -> (u32, u32, usize) {
        self.levels[(level as usize).min(16)]
    }

    /// Level 0's size, the scale from coordinates to texels (1 for linear
    /// textures, whose coordinates are texels already).
    pub(crate) fn scale(&self) -> (f32, f32) {
        if self.unnormalized() {
            return (1.0, 1.0);
        }
        let (w, h) = self.size();
        (w as f32, h as f32)
    }

    /// Where a face's level starts in RAM.
    fn level_base(&self, dma: [DmaObject; 2], face: u32, level: u32) -> usize {
        let d = dma[usize::from(self.format & 3 == 2)];
        d.base.wrapping_add(self.offset) as usize
            + face as usize * self.face_stride()
            + self.level(level).2
    }

    /// Column `x` of a level `w` × `h` large after the address mode, as
    /// its part of a texel's place.
    #[inline(always)]
    fn column(&self, (w, h): (u32, u32), x: i64) -> Part {
        // Cube faces clamp to their edges.
        let mode = if self.cube() { 3 } else { self.address & 0xF };
        let Some(x) = Self::address(mode, x, w) else { return Part::BORDER };
        let (offset, index) = match self.kind {
            Some((Layout::Swizzled, bpp)) => (swizzle_x(x, w, h) * bpp, 0),
            Some((Layout::Linear, bpp)) => (x * bpp, 0),
            _ => (x / 4 * self.block_bytes(), x % 4),
        };
        Part { offset, index }
    }

    /// Row `y`, as [`Self::column`].
    #[inline(always)]
    fn row(&self, (w, h): (u32, u32), y: i64) -> Part {
        let mode = if self.cube() { 3 } else { (self.address >> 8) & 0xF };
        let Some(y) = Self::address(mode, y, h) else { return Part::BORDER };
        let (offset, index) = match self.kind {
            Some((Layout::Swizzled, bpp)) => (swizzle_y(y, w, h) * bpp, 0),
            Some((Layout::Linear, _)) => (y * (self.control1 >> 16), 0),
            _ => (y / 4 * w.div_ceil(4) * self.block_bytes(), y % 4 * 4),
        };
        Part { offset, index }
    }

    /// The bytes of a DXT block.
    fn block_bytes(&self) -> u32 {
        if self.color() == 0x0C { 8 } else { 16 }
    }

    /// The raw bits of the texel at `at` (not for DXT).
    fn raw(&self, ram: &[u8], at: usize) -> Option<u32> {
        let (_, bpp) = self.kind?;
        Some(match *ram.get(at..at + bpp as usize)? {
            [a] => u32::from(a),
            [a, b] => u32::from(u16::from_le_bytes([a, b])),
            [a, b, c, d] => u32::from_le_bytes([a, b, c, d]),
            _ => return None,
        })
    }

    /// The texel at a column and a row of the level at `base`.
    #[inline(always)]
    fn texel(&self, ram: &[u8], dma: [DmaObject; 2], base: usize, x: Part, y: Part) -> [f32; 4] {
        if x.border() || y.border() {
            return argb(self.border);
        }
        let at = base + (x.offset + y.offset) as usize;
        let color = self.color();
        if matches!(self.kind, Some((Layout::Compressed, _))) {
            return dxt(ram, at, color, x.index + y.index);
        }
        let Some(raw) = self.raw(ram, at) else { return [0.0; 4] };
        if color == 0x0B {
            let pal = dma[(self.palette & 1) as usize].base.wrapping_add(self.palette & !0x3F)
                as usize
                + raw as usize * 4;
            let Some(p) = ram.get(pal..pal + 4) else { return [0.0; 4] };
            return argb(u32::from_le_bytes([p[0], p[1], p[2], p[3]]));
        }
        decode(color, raw)
    }

    /// Samples one level, nearest (box) or bilinear (tent).
    #[allow(clippy::too_many_arguments)]
    fn sample_level(
        &self,
        ram: &[u8],
        dma: [DmaObject; 2],
        face: u32,
        level: u32,
        s: f32,
        t: f32,
        tent: bool,
    ) -> [f32; 4] {
        let (w, h, _) = self.level(level);
        let base = self.level_base(dma, face, level);
        let (u, v) = if self.unnormalized() { (s, t) } else { (s * w as f32, t * h as f32) };
        if !tent {
            let (x, y) = (floor(u) as i64, floor(v) as i64);
            return self.texel(ram, dma, base, self.column((w, h), x), self.row((w, h), y));
        }
        let (u, v) = (u - 0.5, v - 0.5);
        let (x0, y0) = (floor(u), floor(v));
        let (fx, fy) = (u - x0, v - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (xs, ys) = (
            [x0, x0 + 1].map(|x| self.column((w, h), x)),
            [y0, y0 + 1].map(|y| self.row((w, h), y)),
        );
        // In the order `bilerp` takes them.
        let texels = std::array::from_fn(|i| self.texel(ram, dma, base, xs[i & 1], ys[i >> 1]));
        bilerp(texels, fx, fy)
    }

    /// Samples at (s, t) — normalized, or in texels for linear formats —
    /// at level of detail `lod` (log2 of texels per pixel).
    pub(crate) fn sample(
        &self,
        ram: &[u8],
        dma: [DmaObject; 2],
        s: f32,
        t: f32,
        lod: f32,
    ) -> [f32; 4] {
        self.sample_face(ram, dma, 0, s, t, lod)
    }

    /// Samples a cube map in direction `d`.
    pub(crate) fn sample_cube(
        &self,
        ram: &[u8],
        dma: [DmaObject; 2],
        d: [f32; 3],
        lod: f32,
    ) -> [f32; 4] {
        let (face, s, t) = cube_face(d);
        self.sample_face(ram, dma, face, s, t, lod)
    }

    /// A shadow map lookup at (s, t): 1 where the stored depth passes
    /// `func` against `reference` (in depth units, as stored), else 0; tent
    /// filtering blends the four nearest texels' results.
    pub(crate) fn shadow(
        &self,
        ram: &[u8],
        dma: [DmaObject; 2],
        s: f32,
        t: f32,
        reference: f32,
        func: u32,
    ) -> f32 {
        let (w, h, _) = self.level(0);
        let (u, v) = if self.unnormalized() { (s, t) } else { (s * w as f32, t * h as f32) };
        let color = self.color();
        let base = self.level_base(dma, 0, 0);
        let test = |x: i64, y: i64| -> f32 {
            let (x, y) = (self.column((w, h), x), self.row((w, h), y));
            if x.border() || y.border() {
                return 1.0;
            }
            let raw = self.raw(ram, base + (x.offset + y.offset) as usize);
            let Some((stored, max)) = raw.and_then(|r| stored_depth(color, r)) else {
                return 1.0;
            };
            let reference = reference.clamp(0.0, max);
            f32::from(u8::from(shadow_passes(func, stored, reference)))
        };
        if !self.enlarges_smoothly() {
            return test(u.floor() as i64, v.floor() as i64);
        }
        let (u, v) = (u - 0.5, v - 0.5);
        let (x0, y0) = (u.floor(), v.floor());
        let (fx, fy) = (u - x0, v - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let c = |x, y| [test(x, y); 4];
        bilerp([c(x0, y0), c(x0 + 1, y0), c(x0, y0 + 1), c(x0 + 1, y0 + 1)], fx, fy)[0]
    }

    fn sample_face(
        &self,
        ram: &[u8],
        dma: [DmaObject; 2],
        face: u32,
        s: f32,
        t: f32,
        lod: f32,
    ) -> [f32; 4] {
        let bias = ((self.filter & 0x1FFF) << 19) as i32 >> 19;
        let lod = lod + bias as f32 / 256.0;
        if lod <= 0.0 {
            return self.sample_level(ram, dma, face, 0, s, t, self.enlarges_smoothly());
        }
        let last = self.levels() - 1;
        let min = (self.filter >> 16) & 0xFF;
        let tent = self.reduces_smoothly();
        match min {
            3 | 4 => {
                let level = (lod.round() as u32).min(last);
                self.sample_level(ram, dma, face, level, s, t, tent)
            }
            5 | 6 => {
                let l0 = (lod.floor() as u32).min(last);
                let l1 = (l0 + 1).min(last);
                let a = self.sample_level(ram, dma, face, l0, s, t, tent);
                if l0 == l1 {
                    return a;
                }
                let frac = lod - floor(lod);
                let b = self.sample_level(ram, dma, face, l1, s, t, tent);
                std::array::from_fn(|i| a[i] + (b[i] - a[i]) * frac)
            }
            _ => self.sample_level(ram, dma, face, 0, s, t, tent),
        }
    }
}

/// Blends four texels (x0y0, x1y0, x0y1, x1y1) by the fractions.
#[inline(always)]
fn bilerp(t: [[f32; 4]; 4], fx: f32, fy: f32) -> [f32; 4] {
    let [t00, t10, t01, t11] = t;
    std::array::from_fn(|i| {
        let top = t00[i] + (t10[i] - t00[i]) * fx;
        let bottom = t01[i] + (t11[i] - t01[i]) * fx;
        top + (bottom - top) * fy
    })
}

/// The registers; the level table is derived from them again.
impl xbox_state::State for Unit {
    fn save(&self, w: &mut xbox_state::Writer) {
        let regs = [
            self.offset,
            self.format,
            self.address,
            self.control0,
            self.control1,
            self.filter,
            self.rect,
            self.palette,
            self.border,
        ];
        regs.save(w);
    }

    fn load(&mut self, r: &mut xbox_state::Reader<'_>) -> Result<(), xbox_state::Error> {
        let mut regs = [0u32; 9];
        regs.load(r)?;
        [
            self.offset,
            self.format,
            self.address,
            self.control0,
            self.control1,
            self.filter,
            self.rect,
            self.palette,
            self.border,
        ] = regs;
        self.derive();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Unit, cube_face, dxt, swizzle};
    use crate::pfifo::DmaObject;

    /// A unit with FORMAT `format`, enabled, at offset 0, nearest filtering.
    fn unit(format: u32) -> Unit {
        let mut u = Unit::default();
        u.write(0x04, format);
        u.write(0x0C, 1 << 30);
        u.write(0x14, 0x0101_0000);
        u
    }

    #[test]
    fn swizzle_interleaves_x_first() {
        assert_eq!(swizzle(1, 0, 4, 4), 1);
        assert_eq!(swizzle(0, 1, 4, 4), 2);
        assert_eq!(swizzle(3, 3, 4, 4), 15);
        // Wider than tall: the extra x bits follow.
        assert_eq!(swizzle(4, 0, 8, 2), 8, "bits: x0, y0, x1, x2");
        assert_eq!(swizzle(0, 1, 8, 2), 2);
    }

    /// The definition of the Morton order, bit by bit.
    fn swizzle_by_bits(x: u32, y: u32, w: u32, h: u32) -> u32 {
        let (mut offset, mut bit, mut mask) = (0, 0, 1);
        while mask < w || mask < h {
            for (size, v) in [(w, x), (h, y)] {
                if mask < size {
                    offset |= u32::from(v & mask != 0) << bit;
                    bit += 1;
                }
            }
            mask <<= 1;
        }
        offset
    }

    #[test]
    fn swizzle_matches_its_definition_at_every_size() {
        for (lw, lh) in (0..=12).flat_map(|w| (0..=12).map(move |h| (w, h))) {
            let (w, h) = (1u32 << lw, 1u32 << lh);
            for k in 0..64u32 {
                let (x, y) = (k.wrapping_mul(0x9E37_79B1) >> 7, k.wrapping_mul(0x85EB_CA77) >> 9);
                // Coordinates past the size wrap, as each has only its bits.
                assert_eq!(swizzle(x, y, w, h), swizzle_by_bits(x, y, w, h), "{x},{y} {w}x{h}");
            }
            assert_eq!(swizzle(w - 1, h - 1, w, h), w * h - 1);
        }
    }

    #[test]
    fn floor_and_address_modes_match_the_plain_forms() {
        for x in [0.0f32, -0.0, 0.5, -0.5, 1.0, -1.0, -1.25, 8e6, -8388607.5, 1e10, -1e10] {
            assert_eq!(super::floor(x), x.floor(), "{x}");
        }
        assert!(super::floor(f32::NAN).is_nan());
        for n in [1u32, 2, 8, 6] {
            for c in -40i64..40 {
                let size = i64::from(n);
                assert_eq!(Unit::address(1, c, n), Some(c.rem_euclid(size) as u32));
                let m = c.rem_euclid(2 * size);
                let mirrored = if m < size { m } else { 2 * size - 1 - m };
                assert_eq!(Unit::address(2, c, n), Some(mirrored as u32));
            }
        }
    }

    #[test]
    fn dxt1_decodes_endpoints_and_punch_through() {
        // c0 = white, c1 = black (c0 > c1: four colours); indices: texel 0
        // is c0, texel 1 is c1, texel 2 a third of the way.
        let block = [0xFF, 0xFF, 0x00, 0x00, 0b10_01_00, 0, 0, 0];
        assert_eq!(dxt(&block, 0, 0x0C, 0), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(dxt(&block, 0, 0x0C, 1), [0.0, 0.0, 0.0, 1.0]);
        let third = dxt(&block, 0, 0x0C, 2);
        assert!((third[0] - 2.0 / 3.0).abs() < 1e-6);
        // c0 <= c1: index 3 is transparent black.
        let block = [0x00, 0x00, 0xFF, 0xFF, 0b11, 0, 0, 0];
        assert_eq!(dxt(&block, 0, 0x0C, 0), [0.0; 4]);
    }

    #[test]
    fn cube_faces_follow_the_major_axis() {
        assert_eq!(cube_face([1.0, 0.0, 0.0]), (0, 0.5, 0.5));
        assert_eq!(cube_face([-1.0, 0.0, 0.0]).0, 1);
        assert_eq!(cube_face([0.0, 2.0, 0.0]).0, 2);
        assert_eq!(cube_face([0.0, -2.0, 0.0]).0, 3);
        assert_eq!(cube_face([0.0, 0.0, 3.0]).0, 4);
        assert_eq!(cube_face([0.0, 0.0, -3.0]).0, 5);
        // +X: s runs along −z, t along −y.
        assert_eq!(cube_face([1.0, -1.0, -1.0]), (0, 1.0, 1.0));
        // +Y: s along x, t along z.
        assert_eq!(cube_face([-0.5, 1.0, 1.0]), (2, 0.25, 1.0));
    }

    #[test]
    fn cube_faces_each_hold_a_mip_chain_aligned_to_128_bytes() {
        // A8R8G8B8 (6), cube, 2 levels, 4x4: 64 + 16 bytes = 80 → 128.
        let u = unit(4 | 6 << 8 | 2 << 16 | 2 << 20 | 2 << 24);
        let mut ram = vec![0u8; 6 * 128];
        for face in 0..6 {
            // Texel (0, 0) of each face is red scaled by the face number.
            ram[face * 128 + 2] = face as u8 * 50;
            ram[face * 128 + 3] = 0xFF;
        }
        let dma = [DmaObject::default(); 2];
        // Directions near each face's top-left texel.
        for (face, d) in [(0u8, [1.0, 0.9, 0.9]), (1, [-1.0, 0.9, -0.9]), (5, [0.9, 0.9, -1.0])] {
            let got = u.sample_cube(&ram, dma, d, 0.0);
            assert_eq!(got[0], f32::from(face * 50) / 255.0, "face {face}");
        }
    }

    #[test]
    fn shadow_maps_compare_depths() {
        // Linear Y16 (0x30), 2x1 at pitch 4: depths 0x4000 and 0xC000.
        let mut u = unit(0x30 << 8);
        u.write(0x10, 4 << 16);
        u.write(0x1C, 2 << 16 | 1);
        let ram = [0x00, 0x40, 0x00, 0xC0];
        let dma = [DmaObject::default(); 2];
        let less = 1;
        // Reference 0x8000: the stored 0x4000 is less, 0xC000 is not.
        let half = 32768.0;
        assert_eq!(u.shadow(&ram, dma, 0.5, 0.5, half, less), 1.0);
        assert_eq!(u.shadow(&ram, dma, 1.5, 0.5, half, less), 0.0);
        // GREATER flips them; NEVER and ALWAYS ignore the depths.
        assert_eq!(u.shadow(&ram, dma, 1.5, 0.5, half, 4), 1.0);
        assert_eq!(u.shadow(&ram, dma, 0.5, 0.5, half, 0), 0.0);
        assert_eq!(u.shadow(&ram, dma, 1.5, 0.5, half, 7), 1.0);
        // The reference clamps to the format's range.
        assert_eq!(u.shadow(&ram, dma, 1.5, 0.5, 1e9, 3), 1.0, "0xC000 <= 0xFFFF");
        // Bilinear: halfway between the two texels gives half.
        u.write(0x14, 0x0202_0000);
        assert_eq!(u.shadow(&ram, dma, 1.0, 0.5, half, less), 0.5);
    }
}
