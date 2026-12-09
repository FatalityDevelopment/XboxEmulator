//! Kelvin's four texture units: their state, texel decoding and sampling.
//!
//! Each unit's registers are at 0x1B00 + unit × 0x40:
//!
//! | Offset | Register |
//! |---|---|
//! | 0x00 | OFFSET: the texture's address in its DMA object |
//! | 0x04 | FORMAT: context DMA (bits 1–0: 1 A, 2 B), colour format (15–8), mip levels (19–16), log2 width (23–20) and height (27–24) |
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
//! Reference: NV097 method and format names from nxdk's and xemu's
//! `nv2a_regs.h`; the S3TC (DXT) block formats.

use crate::pfifo::{DmaObject, dma_object};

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
        _ => return None,
    })
}

/// Expands an n-bit channel to 0–1.
fn ch(v: u32, bits: u32) -> f32 {
    v as f32 / ((1u32 << bits) - 1) as f32
}

/// Decodes one texel of a non-compressed, non-palette format to RGBA.
fn decode(color: u32, raw: u32) -> [f32; 4] {
    let byte = |s: u32| ch((raw >> s) & 0xFF, 8);
    match color {
        // Y8, AY8.
        0x00 | 0x13 => [byte(0), byte(0), byte(0), 1.0],
        0x01 | 0x1B => [byte(0); 4],
        // A1R5G5B5, X1R5G5B5.
        0x02 | 0x10 | 0x03 | 0x1C => {
            let a = if matches!(color, 0x02 | 0x10) { ch(raw >> 15 & 1, 1) } else { 1.0 };
            [ch(raw >> 10 & 31, 5), ch(raw >> 5 & 31, 5), ch(raw & 31, 5), a]
        }
        // A4R4G4B4.
        0x04 | 0x1D => {
            [ch(raw >> 8 & 15, 4), ch(raw >> 4 & 15, 4), ch(raw & 15, 4), ch(raw >> 12 & 15, 4)]
        }
        // R5G6B5.
        0x05 | 0x11 => [ch(raw >> 11 & 31, 5), ch(raw >> 5 & 63, 6), ch(raw & 31, 5), 1.0],
        // A8R8G8B8, X8R8G8B8.
        0x06 | 0x12 => [byte(16), byte(8), byte(0), byte(24)],
        0x07 | 0x1E => [byte(16), byte(8), byte(0), 1.0],
        // A8.
        0x19 | 0x1F => [0.0, 0.0, 0.0, byte(0)],
        // A8Y8: luminance in the low byte.
        0x1A | 0x20 => [byte(0), byte(0), byte(0), byte(8)],
        _ => [0.0, 0.0, 0.0, 1.0],
    }
}

/// An R5G6B5 colour to RGB 0–1.
fn rgb565(v: u16) -> [f32; 3] {
    let v = u32::from(v);
    [ch(v >> 11 & 31, 5), ch(v >> 5 & 63, 6), ch(v & 31, 5)]
}

/// The texel (x, y) of a DXT-compressed texture of width `w` at `base`.
fn dxt(ram: &[u8], base: usize, color: u32, w: u32, x: u32, y: u32) -> [f32; 4] {
    let block_bytes = if color == 0x0C { 8 } else { 16 };
    let blocks_per_row = w.div_ceil(4) as usize;
    let at = base + ((y / 4) as usize * blocks_per_row + (x / 4) as usize) * block_bytes;
    let Some(b) = ram.get(at..at + block_bytes) else { return [0.0; 4] };
    let i = (y % 4 * 4 + x % 4) as usize;
    let colors = if color == 0x0C { b } else { &b[8..] };
    let (c0, c1) =
        (u16::from_le_bytes([colors[0], colors[1]]), u16::from_le_bytes([colors[2], colors[3]]));
    let (a, bb) = (rgb565(c0), rgb565(c1));
    let index = (u32::from_le_bytes([colors[4], colors[5], colors[6], colors[7]]) >> (2 * i)) & 3;
    let mix = |p: f32, q: f32, t: f32| p + (q - p) * t;
    let lerp = |t: f32| -> [f32; 3] { std::array::from_fn(|k| mix(a[k], bb[k], t)) };
    let punch_through = color == 0x0C && c0 <= c1;
    let (rgb, alpha) = match (index, punch_through) {
        (0, _) => (a, 1.0),
        (1, _) => (bb, 1.0),
        (2, false) => (lerp(1.0 / 3.0), 1.0),
        (3, false) => (lerp(2.0 / 3.0), 1.0),
        (2, true) => (lerp(0.5), 1.0),
        _ => ([0.0; 3], 0.0),
    };
    let alpha = match color {
        0x0E => {
            let bits = u64::from_le_bytes(b[..8].try_into().expect("8 bytes"));
            ch((bits >> (4 * i)) as u32 & 15, 4)
        }
        0x0F => {
            let (a0, a1) = (f32::from(b[0]) / 255.0, f32::from(b[1]) / 255.0);
            let bits = u64::from_le_bytes([b[2], b[3], b[4], b[5], b[6], b[7], 0, 0]);
            let k = (bits >> (3 * i)) & 7;
            match k {
                0 => a0,
                1 => a1,
                _ if b[0] > b[1] => mix(a0, a1, (k - 1) as f32 / 7.0),
                6 => 0.0,
                7 => 1.0,
                _ => mix(a0, a1, (k - 1) as f32 / 5.0),
            }
        }
        _ => alpha,
    };
    [rgb[0], rgb[1], rgb[2], alpha]
}

/// The bit-interleaved (Morton) offset of texel (x, y), x first.
fn swizzle(x: u32, y: u32, w: u32, h: u32) -> u32 {
    let (mut offset, mut bit, mut mask) = (0, 0, 1);
    while mask < w || mask < h {
        if mask < w {
            if x & mask != 0 {
                offset |= 1 << bit;
            }
            bit += 1;
        }
        if mask < h {
            if y & mask != 0 {
                offset |= 1 << bit;
            }
            bit += 1;
        }
        mask <<= 1;
    }
    offset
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
            _ => {}
        }
    }

    /// Whether the unit is enabled with a format it can sample.
    pub(crate) fn enabled(&self) -> bool {
        self.control0 & (1 << 30) != 0 && layout(self.color()).is_some()
    }

    fn color(&self) -> u32 {
        (self.format >> 8) & 0xFF
    }

    /// Width and height in texels.
    fn size(&self) -> (u32, u32) {
        match layout(self.color()) {
            Some((Layout::Linear, _)) => ((self.rect >> 16).max(1), (self.rect & 0xFFFF).max(1)),
            _ => (1 << ((self.format >> 20) & 0xF), 1 << ((self.format >> 24) & 0xF)),
        }
    }

    /// Whether coordinates are in texels rather than 0–1.
    pub(crate) fn unnormalized(&self) -> bool {
        matches!(layout(self.color()), Some((Layout::Linear, _)))
    }

    /// Applies an address mode to a texel coordinate; `None` means the
    /// border colour.
    fn address(mode: u32, c: i64, size: u32) -> Option<u32> {
        let n = i64::from(size);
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

    /// The size of a level, and its byte offset from level 0.
    fn level(&self, level: u32) -> (u32, u32, usize) {
        let (w, h) = self.size();
        let Some((kind, bpp)) = layout(self.color()) else { return (w, h, 0) };
        let bytes = |w: u32, h: u32| -> usize {
            if kind == Layout::Compressed {
                let block = if self.color() == 0x0C { 8 } else { 16 };
                (w.div_ceil(4) * h.div_ceil(4)) as usize * block
            } else {
                (w * h * bpp) as usize
            }
        };
        let mut offset = 0;
        let (mut lw, mut lh) = (w, h);
        for _ in 0..level {
            offset += bytes(lw, lh);
            lw = (lw / 2).max(1);
            lh = (lh / 2).max(1);
        }
        (lw, lh, offset)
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

    /// The texel at integer coordinates of a level, after the address modes.
    fn texel(&self, ram: &[u8], dma: [DmaObject; 2], level: u32, x: i64, y: i64) -> [f32; 4] {
        let (w, h, level_offset) = self.level(level);
        let (Some(x), Some(y)) = (
            Self::address(self.address & 0xF, x, w),
            Self::address((self.address >> 8) & 0xF, y, h),
        ) else {
            return border(self.border);
        };
        let d = dma[usize::from(self.format & 3 == 2)];
        let base = d.base.wrapping_add(self.offset) as usize + level_offset;
        let color = self.color();
        let Some((kind, bpp)) = layout(color) else { return [0.0; 4] };
        if kind == Layout::Compressed {
            return dxt(ram, base, color, w, x, y);
        }
        let index = match kind {
            Layout::Swizzled => swizzle(x, y, w, h) * bpp,
            _ => y * (self.control1 >> 16) + x * bpp,
        } as usize;
        let at = base + index;
        let Some(b) = ram.get(at..at + bpp as usize) else { return [0.0; 4] };
        let raw = b.iter().rev().fold(0u32, |v, &x| v << 8 | u32::from(x));
        if color == 0x0B {
            let pal = dma[(self.palette & 1) as usize].base.wrapping_add(self.palette & !0x3F)
                as usize
                + raw as usize * 4;
            let Some(p) = ram.get(pal..pal + 4) else { return [0.0; 4] };
            return decode(0x06, u32::from_le_bytes([p[0], p[1], p[2], p[3]]));
        }
        decode(color, raw)
    }

    /// Samples one level, nearest (box) or bilinear (tent).
    fn sample_level(
        &self,
        ram: &[u8],
        dma: [DmaObject; 2],
        level: u32,
        s: f32,
        t: f32,
        tent: bool,
    ) -> [f32; 4] {
        let (w, h, _) = self.level(level);
        let (u, v) = if self.unnormalized() { (s, t) } else { (s * w as f32, t * h as f32) };
        if !tent {
            return self.texel(ram, dma, level, u.floor() as i64, v.floor() as i64);
        }
        let (u, v) = (u - 0.5, v - 0.5);
        let (x0, y0) = (u.floor(), v.floor());
        let (fx, fy) = (u - x0, v - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let t00 = self.texel(ram, dma, level, x0, y0);
        let t10 = self.texel(ram, dma, level, x0 + 1, y0);
        let t01 = self.texel(ram, dma, level, x0, y0 + 1);
        let t11 = self.texel(ram, dma, level, x0 + 1, y0 + 1);
        std::array::from_fn(|i| {
            let top = t00[i] + (t10[i] - t00[i]) * fx;
            let bottom = t01[i] + (t11[i] - t01[i]) * fx;
            top + (bottom - top) * fy
        })
    }

    /// Samples at (s, t) — normalized, or in texels for linear formats —
    /// at level of detail `lod` (log2 of texels per pixel).
    pub(crate) fn sample(
        &self,
        ram: &[u8],
        dma_handles: [u32; 2],
        s: f32,
        t: f32,
        lod: f32,
    ) -> [f32; 4] {
        let dma = [dma_object(ram, dma_handles[0]), dma_object(ram, dma_handles[1])];
        let bias = ((self.filter & 0x1FFF) << 19) as i32 >> 19;
        let lod = lod + bias as f32 / 256.0;
        if lod <= 0.0 {
            return self.sample_level(ram, dma, 0, s, t, (self.filter >> 24) & 0xF == 2);
        }
        let last = self.levels() - 1;
        let min = (self.filter >> 16) & 0xFF;
        let tent = matches!(min, 2 | 4 | 6 | 7);
        match min {
            3 | 4 => {
                let level = (lod.round() as u32).min(last);
                self.sample_level(ram, dma, level, s, t, tent)
            }
            5 | 6 => {
                let l0 = (lod.floor() as u32).min(last);
                let l1 = (l0 + 1).min(last);
                let frac = if l0 == l1 { 0.0 } else { lod - lod.floor() };
                let a = self.sample_level(ram, dma, l0, s, t, tent);
                let b = self.sample_level(ram, dma, l1, s, t, tent);
                std::array::from_fn(|i| a[i] + (b[i] - a[i]) * frac)
            }
            _ => self.sample_level(ram, dma, 0, s, t, tent),
        }
    }
}

/// The border colour (A8R8G8B8) to RGBA.
fn border(v: u32) -> [f32; 4] {
    decode(0x06, v)
}

#[cfg(test)]
mod tests {
    use super::{dxt, swizzle};

    #[test]
    fn swizzle_interleaves_x_first() {
        assert_eq!(swizzle(1, 0, 4, 4), 1);
        assert_eq!(swizzle(0, 1, 4, 4), 2);
        assert_eq!(swizzle(3, 3, 4, 4), 15);
        // Wider than tall: the extra x bits follow.
        assert_eq!(swizzle(4, 0, 8, 2), 8, "bits: x0, y0, x1, x2");
        assert_eq!(swizzle(0, 1, 8, 2), 2);
    }

    #[test]
    fn dxt1_decodes_endpoints_and_punch_through() {
        // c0 = white, c1 = black (c0 > c1: four colours); indices: texel 0
        // is c0, texel 1 is c1, texel 2 a third of the way.
        let block = [0xFF, 0xFF, 0x00, 0x00, 0b10_01_00, 0, 0, 0];
        assert_eq!(dxt(&block, 0, 0x0C, 4, 0, 0), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(dxt(&block, 0, 0x0C, 4, 1, 0), [0.0, 0.0, 0.0, 1.0]);
        let third = dxt(&block, 0, 0x0C, 4, 2, 0);
        assert!((third[0] - 2.0 / 3.0).abs() < 1e-6);
        // c0 <= c1: index 3 is transparent black.
        let block = [0x00, 0x00, 0xFF, 0xFF, 0b11, 0, 0, 0];
        assert_eq!(dxt(&block, 0, 0x0C, 4, 0, 0), [0.0; 4]);
    }
}
