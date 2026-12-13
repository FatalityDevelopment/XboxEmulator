//! Kelvin (class 0x97), the NV2A's 3D object: its colour surface setup,
//! CLEAR_SURFACE, and the geometry methods, which go to PGRAPH's geometry
//! path ([`crate::pgraph`]). Methods neither handles are recorded and
//! otherwise ignored.
//!
//! | Method | Name |
//! |---|---|
//! | 0x0184 / 0x0188 | SET_CONTEXT_DMA_A / B (textures) |
//! | 0x0194 | SET_CONTEXT_DMA_COLOR (an instance, after the puller's lookup) |
//! | 0x0198 | SET_CONTEXT_DMA_ZETA |
//! | 0x019C / 0x01A0 | SET_CONTEXT_DMA_VERTEX_A / B |
//! | 0x01A4 | SET_CONTEXT_DMA_SEMAPHORE |
//! | 0x01A8 | SET_CONTEXT_DMA_REPORT (kept in the method record, read by GET_REPORT) |
//! | 0x0200 / 0x0204 | SET_SURFACE_CLIP_HORIZONTAL / VERTICAL: x or y \| size << 16 |
//! | 0x0208 | SET_SURFACE_FORMAT: colour format in bits 3–0, zeta (1 Z16, 2 Z24S8) in bits 7–4, type in 11–8 (1 pitch-linear, 2 swizzled: Morton order, x bit first), log2 width and height in 23–16 and 31–24 (a swizzled surface's size) |
//! | 0x020C | SET_SURFACE_PITCH: colour pitch in bits 15–0, zeta pitch in 31–16 |
//! | 0x0210 / 0x0214 | SET_SURFACE_COLOR_OFFSET / ZETA_OFFSET |
//! | 0x17C8 / 0x17CC | CLEAR_REPORT_VALUE / SET_ZPASS_PIXEL_COUNT_ENABLE: nothing to do (pixels are not counted) |
//! | 0x17D0 | GET_REPORT: offset in bits 23–0, type in 31–24 (1: Z-pass pixels); see [`Kelvin::get_report`] |
//! | 0x1D6C | SET_SEMAPHORE_OFFSET |
//! | 0x1D70 | BACK_END_WRITE_SEMAPHORE_RELEASE: writes the dword at the semaphore (drivers wait on it as a fence) |
//! | 0x1D8C | SET_ZSTENCIL_CLEAR_VALUE (depth << 8 \| stencil for Z24S8) |
//! | 0x1D90 | SET_COLOR_CLEAR_VALUE (A8R8G8B8) |
//! | 0x1D94 | CLEAR_SURFACE: bits 7–4 select A, B, G, R; bit 0 depth, bit 1 stencil |
//! | 0x1D98 / 0x1D9C | SET_CLEAR_RECT_HORIZONTAL / VERTICAL: min \| max << 16, inclusive |
//!
//! Reference: nxdk's and xemu's `nv2a_regs.h` method names (names only);
//! envytools "NV20 3D".

use crate::pfifo::{DmaObject, dma_object};
use crate::pgraph::{Geometry, Surface};

/// Kelvin's class.
pub const KELVIN: u32 = 0x97;

/// The pixel count a Z-pass report gives while pixels are not counted: a
/// small visible object's worth.
pub const ZPASS_VISIBLE: u32 = 0x400;

/// Kelvin's surface and clear state.
#[derive(Debug, Clone, Default)]
pub(crate) struct Kelvin {
    // Context DMA objects, read from PRAMIN when bound (they do not change
    // while bound).
    dma_color: DmaObject,
    dma_zeta: DmaObject,
    zeta_offset: u32,
    zeta_pitch: u32,
    zstencil_clear: u32,
    clip_h: u32,
    clip_v: u32,
    format: u32,
    pitch: u32,
    color_offset: u32,
    clear_value: u32,
    clear_h: u32,
    clear_v: u32,
    dma_semaphore: DmaObject,
    semaphore_offset: u32,
    geometry: Geometry,
}

impl Kelvin {
    /// A method with its (translated) parameter.
    /// ARRAY_ELEMENT16 parameters, two vertices each from the vertex
    /// arrays (see `Nv2a::push_methods`, which calls it directly).
    pub(crate) fn array_elements16(&mut self, words: &[u32], ram: &mut [u8]) {
        self.geometry.array_elements16(words, ram);
    }

    /// Restores what a save state leaves out from Kelvin's method record.
    pub(crate) fn replay(&mut self, state: &[u32]) {
        self.geometry.replay_combiners(state);
    }

    pub(crate) fn method(&mut self, method: u32, v: u32, ram: &mut [u8], pramin: &[u8]) {
        match method {
            0x0194 => self.dma_color = dma_object(pramin, v),
            0x0198 => self.dma_zeta = dma_object(pramin, v),
            0x0214 => self.zeta_offset = v,
            0x1D8C => self.zstencil_clear = v,
            0x0200 => self.clip_h = v,
            0x0204 => self.clip_v = v,
            0x0208 => self.format = v,
            0x020C => {
                self.pitch = v & 0xFFFF;
                self.zeta_pitch = v >> 16;
            }
            0x0210 => self.color_offset = v,
            0x01A4 => self.dma_semaphore = dma_object(pramin, v),
            0x1D6C => self.semaphore_offset = v,
            0x1D70 => {
                let at = self.semaphore_at();
                self.geometry.settle(ram, at.map(|a| (a, 4)));
                self.release_semaphore(v, ram);
            }
            0x1D90 => self.clear_value = v,
            0x1D94 => {
                if self.clear_on_raster(v, ram) {
                    return;
                }
                // Cleared here: the host renderer's draws land first
                // where it writes.
                for range in self.clear_ranges(v, ram.len()) {
                    self.geometry.settle(ram, Some(range));
                }
                self.clear(v, ram);
            }
            0x1D98 => self.clear_h = v,
            0x1D9C => self.clear_v = v,
            0x0184 => self.geometry.dma_texture[0] = dma_object(pramin, v),
            0x0188 => self.geometry.dma_texture[1] = dma_object(pramin, v),
            0x019C => self.geometry.dma_vertex[0] = dma_object(pramin, v),
            0x01A0 => self.geometry.dma_vertex[1] = dma_object(pramin, v),
            _ => {
                let surface = self.surface();
                self.geometry.method(method, v, ram, &surface);
            }
        }
    }

    /// Clears depth (flag bit 0) and/or stencil (bit 1) in the clear
    /// rectangle.
    fn clear_zeta(&self, flags: u32, ram: &mut [u8]) {
        let s = self.surface();
        if s.z_format == 0 {
            return;
        }
        let v = self.zstencil_clear;
        let (depth, stencil) = if s.z_format == 1 { (v & 0xFFFF, 0) } else { (v >> 8, v & 0xFF) };
        let span = |clip: u32, rect: u32| {
            let (lo, size) = (clip & 0xFFFF, clip >> 16);
            let (a, b) = (rect & 0xFFFF, rect >> 16);
            let hi = if size == 0 { b } else { (lo + size).saturating_sub(1) };
            (a.max(lo) as i32, b.min(hi) as i32)
        };
        let (x0, x1) = span(self.clip_h, self.clear_h);
        let (y0, y1) = span(self.clip_v, self.clear_v);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let d = (flags & 1 != 0).then_some(depth);
                let st = (flags & 2 != 0).then_some(stencil);
                s.write_zeta(ram, x, y, d, st);
            }
        }
    }

    /// The RAM a CLEAR_SURFACE with `flags` may write: the rows of the
    /// clear rectangle in the colour and zeta surfaces (all of a swizzled
    /// surface).
    fn clear_ranges(&self, flags: u32, ram: usize) -> Vec<(u32, u32)> {
        let s = self.surface();
        let span = |clip: u32, rect: u32| {
            let (lo, size) = (clip & 0xFFFF, clip >> 16);
            let (a, b) = (rect & 0xFFFF, rect >> 16);
            let hi = if size == 0 { b } else { (lo + size).saturating_sub(1) };
            (u64::from(a.max(lo)), u64::from(b.min(hi)))
        };
        let (x0, x1) = span(self.clip_h, self.clear_h);
        let (y0, y1) = span(self.clip_v, self.clear_v);
        let rows = |base: u32, offset: u32, pitch: u32, bpp: u32| {
            let start = u64::from(base.wrapping_add(offset));
            let (pitch, bpp) = (u64::from(pitch), u64::from(bpp));
            match s.swizzle {
                Some((w, h)) => crate::host::clip(start, u64::from(w * h) * bpp, ram),
                None if x0 <= x1 && y0 <= y1 => {
                    // Whole rows, and past them if the rectangle is wider
                    // than the pitch.
                    let length = ((y1 - y0 + 1) * pitch).max((y1 - y0) * pitch + (x1 + 1) * bpp);
                    crate::host::clip(start + y0 * pitch, length, ram)
                }
                None => None,
            }
        };
        let mut ranges = Vec::with_capacity(2);
        if (flags >> 4) & 0xF != 0 {
            ranges.extend(rows(s.base, s.offset, s.pitch, self.bytes_per_pixel()));
        }
        if flags & 3 != 0
            && let Some(bpp) = s.zeta_bpp()
        {
            ranges.extend(rows(s.z_base, s.z_offset, s.z_pitch, bpp as u32));
        }
        ranges
    }

    /// The semaphore's address, if inside its DMA object.
    fn semaphore_at(&self) -> Option<u32> {
        let dma = self.dma_semaphore;
        (self.semaphore_offset.saturating_add(3) <= dma.limit)
            .then(|| dma.base.wrapping_add(self.semaphore_offset))
    }

    /// GET_REPORT (0x17D0): writes the 16-byte report at `offset` (bits
    /// 23–0 of `v`) in the report DMA object `dma`: a timestamp (u64), the
    /// value (u32), then 0, which tells the driver it is done (D3D fills
    /// the report with -1 first and polls for it: Halo waits on its
    /// visibility tests before drawing a frame). Pixels passing the depth
    /// test are not counted yet: a Z-pass report (type 1) says
    /// [`ZPASS_VISIBLE`] pixels, so every test finds its object visible.
    pub(crate) fn get_report(v: u32, dma: DmaObject, ram: &mut [u8]) {
        let offset = v & 0x00FF_FFFF;
        if offset.saturating_add(15) > dma.limit {
            return;
        }
        let value = if v >> 24 == 1 { ZPASS_VISIBLE } else { 0 };
        let at = dma.base.wrapping_add(offset) as usize;
        if let Some(d) = ram.get_mut(at..at + 16) {
            d[..8].copy_from_slice(&0u64.to_le_bytes());
            d[8..12].copy_from_slice(&value.to_le_bytes());
            d[12..].copy_from_slice(&0u32.to_le_bytes());
        }
    }

    /// Writes `v` at the semaphore: drawing is done by the time a method
    /// runs, so the release happens at once.
    fn release_semaphore(&self, v: u32, ram: &mut [u8]) {
        let dma = self.dma_semaphore;
        if self.semaphore_offset.saturating_add(3) > dma.limit {
            return;
        }
        let at = dma.base.wrapping_add(self.semaphore_offset) as usize;
        if let Some(d) = ram.get_mut(at..at + 4) {
            d.copy_from_slice(&v.to_le_bytes());
        }
    }

    /// The vertex program and constants.
    pub(crate) fn vertex_program(&self) -> (usize, Vec<[u32; 4]>, Vec<[f32; 4]>) {
        self.geometry.program()
    }

    /// The renderer big draws go to (see [`crate::host`]).
    pub(crate) fn raster(&mut self) -> &mut Option<Box<dyn crate::Raster>> {
        &mut self.geometry.raster.0
    }

    /// Watches a pixel's writes (see [`crate::PixelWrite`]).
    pub(crate) fn watch_pixel(&mut self, at: Option<u32>) {
        self.geometry.watch(at);
    }

    /// The watched pixel's writes.
    pub(crate) fn pixel_history(&self) -> Vec<crate::PixelWrite> {
        self.geometry.history()
    }

    /// The geometry path's statistics.
    pub(crate) fn draw_stats(&self) -> crate::pgraph::DrawStats {
        let s = self.surface();
        crate::pgraph::DrawStats {
            color_surface: (
                s.base.wrapping_add(s.offset),
                s.pitch,
                s.format,
                [s.x0, s.y0, s.x1 - s.x0 + 1, s.y1 - s.y0 + 1],
            ),
            zeta_surface: (s.z_base.wrapping_add(s.z_offset), s.z_pitch, s.z_format),
            ..self.geometry.stats()
        }
    }

    /// The colour surface as the rasterizer sees it.
    fn surface(&self) -> Surface {
        let dma = self.dma_color;
        let range = |clip: u32| {
            let (lo, size) = (clip & 0xFFFF, clip >> 16);
            (lo as i32, (lo + size) as i32 - 1)
        };
        let (x0, x1) = range(self.clip_h);
        let (y0, y1) = range(self.clip_v);
        let zeta = self.dma_zeta;
        Surface {
            z_base: zeta.base,
            z_limit: zeta.limit,
            z_offset: self.zeta_offset,
            z_pitch: self.zeta_pitch,
            z_format: if self.zeta_pitch == 0 { 0 } else { (self.format >> 4) & 0xF },
            base: dma.base,
            limit: dma.limit,
            offset: self.color_offset,
            pitch: self.pitch,
            format: self.format,
            swizzle: ((self.format >> 8) & 0xF == 2)
                .then(|| (1 << ((self.format >> 16) & 0x1F), 1 << ((self.format >> 24) & 0x1F))),
            x0,
            y0,
            x1,
            y1,
        }
    }

    /// The colour surface's bytes per pixel.
    fn bytes_per_pixel(&self) -> u32 {
        match self.format & 0xF {
            1..=3 => 2,
            _ => 4,
        }
    }

    /// CLEAR_SURFACE on a renderer that takes vertices (and clears);
    /// false if there is none or it refused.
    fn clear_on_raster(&mut self, flags: u32, ram: &mut [u8]) -> bool {
        let takes = self.geometry.raster.0.as_ref().is_some_and(|r| r.takes_vertices());
        if !takes {
            return false;
        }
        let s = self.surface();
        let span = |clip: u32, rect: u32| {
            let (lo, size) = (clip & 0xFFFF, clip >> 16);
            let (a, b) = (rect & 0xFFFF, rect >> 16);
            let hi = if size == 0 { b } else { (lo + size).saturating_sub(1) };
            (a.max(lo), b.min(hi))
        };
        let (x0, x1) = span(self.clip_h, self.clear_h);
        let (y0, y1) = span(self.clip_v, self.clear_v);
        let job = crate::host::ClearJob {
            words: self.geometry.state_words(&s),
            rect: (x0, y0, x1, y1),
            flags,
            color: self.clear_value,
            zeta: self.zstencil_clear,
            writes: self.clear_ranges(flags, ram.len()),
        };
        let mut raster = self.geometry.raster.0.take();
        let done = raster.as_mut().is_some_and(|r| r.clear(&job, ram));
        self.geometry.raster.0 = raster;
        done
    }

    /// CLEAR_SURFACE: fills the clear rectangle (within the clip) of the
    /// colour surface with the clear value, in the selected channels.
    fn clear(&self, flags: u32, ram: &mut [u8]) {
        if flags & 3 != 0 {
            self.clear_zeta(flags, ram);
        }
        let channels = (flags >> 4) & 0xF; // R, G, B, A in bits 0-3
        let s = self.surface();
        if channels == 0 || (self.pitch == 0 && s.swizzle.is_none()) {
            return;
        }
        let dma = self.dma_color;
        let span = |clip: u32, rect: u32| {
            let (lo, size) = (clip & 0xFFFF, clip >> 16);
            let (a, b) = (rect & 0xFFFF, rect >> 16);
            let hi = if size == 0 { b } else { (lo + size).saturating_sub(1) };
            (a.max(lo), b.min(hi))
        };
        let (x0, x1) = span(self.clip_h, self.clear_h);
        let (y0, y1) = span(self.clip_v, self.clear_v);
        let bpp = self.bytes_per_pixel();
        let v = self.clear_value;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let off = self.color_offset + s.pixel_offset(x, y, self.pitch, bpp);
                if off.saturating_add(bpp - 1) > dma.limit {
                    continue;
                }
                let at = dma.base.wrapping_add(off) as usize;
                let Some(px) = ram.get_mut(at..at + bpp as usize) else { continue };
                if bpp == 4 {
                    // Bytes B, G, R, A against channel bits B=2, G=1, R=0, A=3.
                    for (i, bit) in [(0, 2), (1, 1), (2, 0), (3, 3)] {
                        if channels & (1 << bit) != 0 {
                            px[i] = (v >> (8 * i)) as u8;
                        }
                    }
                } else {
                    let (r, g, b) = ((v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF);
                    let p = if self.format & 0xF == 3 {
                        (r >> 3) << 11 | (g >> 2) << 5 | b >> 3
                    } else {
                        (r >> 3) << 10 | (g >> 3) << 5 | b >> 3
                    };
                    px.copy_from_slice(&(p as u16).to_le_bytes());
                }
            }
        }
    }
}

xbox_state::fields!(Kelvin {
    dma_color,
    dma_zeta,
    zeta_offset,
    zeta_pitch,
    zstencil_clear,
    clip_h,
    clip_v,
    format,
    pitch,
    color_offset,
    clear_value,
    clear_h,
    clear_v,
    dma_semaphore,
    semaphore_offset,
    geometry,
});
