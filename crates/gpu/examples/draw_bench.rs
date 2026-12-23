//! The software renderer's speed on fixed scenes: a push buffer of draws
//! into a 640×480 surface, run through the NV2A as a game's would be.
//! Prints megapixels a second (the best of the runs) and a checksum of the
//! picture, so a change that should only be faster can be seen to be.
//!
//! `cargo run --release -p xbox-gpu --example draw_bench [seconds a scene]`
//! (`RAYON_NUM_THREADS=1` for one core, which varies less).

use std::time::{Duration, Instant};

use xbox_gpu::{KELVIN, Nv2a};

const MIB: usize = 1 << 20;
const PRAMIN: u32 = 0x70_0000;
const PUSHBUF: usize = 0x10_0000;
const COLOR: u32 = 0x40_0000;
const ZETA: u32 = 0x60_0000;
const TEXTURE: u32 = 0x80_0000;
const WIDTH: u32 = 640;
const HEIGHT: u32 = 480;
/// Quads a frame.
const LAYERS: u32 = 4;

/// The words of a push buffer.
#[derive(Default)]
struct Push(Vec<u32>);

impl Push {
    /// `method` and the ones after it.
    fn m(&mut self, method: u32, params: &[u32]) -> &mut Self {
        self.0.push((params.len() as u32) << 18 | method);
        self.0.extend_from_slice(params);
        self
    }

    fn vertex(&mut self, x: f32, y: f32, z: f32, s: f32, t: f32) {
        let f = f32::to_bits;
        for unit in 0..4 {
            self.m(0x18C8 + 8 * unit, &[f(s), f(t)]);
        }
        self.m(0x1500, &[f(x), f(y), f(z)]);
    }

    /// Full-surface quads, each nearer than the one before.
    fn layers(&mut self, s: f32, t: f32) {
        for layer in 0..LAYERS {
            let (z, w, h) = (1000.0 - layer as f32, WIDTH as f32, HEIGHT as f32);
            self.m(0x17FC, &[8]);
            for (color, x, y) in [
                (0xFFFF_8040u32, 0.0, 0.0),
                (0xFF40_FF80, w, 0.0),
                (0xC080_40FF, w, h),
                (0x80FF_FFFF, 0.0, h),
            ] {
                self.m(0x156C, &[rgba(color.rotate_left(8 * layer))]);
                self.vertex(x, y, z, s * x / w, t * y / h);
            }
            self.m(0x17FC, &[0]);
        }
    }

    /// A grid of small triangles over the surface.
    fn grid(&mut self, step: u32) {
        for y in (0..HEIGHT).step_by(step as usize) {
            self.m(0x17FC, &[6]);
            for x in (0..=WIDTH).step_by(step as usize) {
                self.m(0x156C, &[rgba(0xFF00_0000 | ((x * 97 + y * 31) * 0x1357))]);
                for y in [y, y + step] {
                    let (s, t) = (x as f32 / 128.0, y as f32 / 128.0);
                    self.vertex(x as f32, y as f32, 500.0, s, t);
                }
            }
            self.m(0x17FC, &[0]);
        }
    }

    /// Texture unit `unit`: a 256×256 texture with its mip levels, wrapped,
    /// trilinear.
    fn texture(&mut self, unit: u32, color: u32) {
        let format = 1 | color << 8 | 9 << 16 | 8 << 20 | 8 << 24;
        // Every level: the largest level of detail is 15.
        let control = 1 << 30 | 0xF00 << 6;
        self.m(0x1B00 + 0x40 * unit, &[TEXTURE, format, 0x0101, control, 0, 0x0206_0000]);
    }

    /// Three combiner stages: texture × colour, + the second texture, × 2.
    fn combiners(&mut self) {
        self.m(0x0AC0, &[0x0804_0000, 0x0C20_0920, 0x0C04_0000]);
        self.m(0x1E40, &[0x0_00C0, 0x0_0C00, 0x1_00C0]);
        self.m(0x0260, &[0x1814_0000, 0x1C30_1930, 0x1C14_0000]);
        self.m(0x0AA0, &[0x0_00C0, 0x0_0C00, 0x0_00C0]);
        self.m(0x1E60, &[3]);
        self.m(0x0288, &[0x0000_000C, 0x0000_1C00]);
    }
}

/// The scenes: a name and what each frame draws.
fn scenes() -> Vec<(&'static str, Push)> {
    let mut out = Vec::new();
    let mut p = Push::default();
    p.m(0x1E70, &[0]).layers(0.0, 0.0);
    out.push(("gouraud quads", p));
    for (name, format) in [("trilinear swizzled", 0x06), ("trilinear dxt1", 0x0C)] {
        let mut p = Push::default();
        p.texture(0, format);
        p.m(0x1E70, &[1]).layers(5.0, 5.0);
        out.push((name, p));
    }
    let mut p = Push::default();
    p.texture(0, 0x06);
    p.texture(1, 0x0C);
    p.combiners();
    p.m(0x1E70, &[1 | 1 << 5]).layers(2.0, 2.0);
    out.push(("2 textures, 3 combiners", p));
    let mut p = Push::default();
    p.texture(0, 0x06);
    p.m(0x1E70, &[1]).grid(10);
    out.push(("small textured triangles", p));
    out
}

/// An 0xAARRGGBB colour as SET_DIFFUSE_COLOR4UB takes it, red lowest.
fn rgba(argb: u32) -> u32 {
    argb & 0xFF00_FF00 | argb >> 16 & 0xFF | (argb & 0xFF) << 16
}

fn main() {
    let seconds: f64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    for (name, scene) in scenes() {
        let mut ram = vec![0u8; 16 * MIB];
        let mut noise = 0x1234_5678u32;
        for b in &mut ram[TEXTURE as usize..TEXTURE as usize + MIB] {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (noise >> 24) as u8;
        }
        let mut gpu = Nv2a::new(16 * MIB);
        let mut pramin = |at: u32, v: u32| gpu.write32(PRAMIN + at, v, 0, &mut ram);
        pramin(0x1000, KELVIN);
        for (at, base) in [(0x2000, PUSHBUF as u32), (0x2010, 0)] {
            pramin(at, 0x3D);
            pramin(at + 4, 0x00FF_FFFF);
            pramin(at + 8, base);
        }
        for (handle, instance) in [(1u32, 0x1000u32), (2, 0x2010)] {
            pramin(handle * 8, handle);
            pramin(handle * 8 + 4, 0x8000_0000 | instance >> 4);
        }
        for (r, v) in [(0x2210, 0), (0x3200, 1), (0x3220, 1), (0x322C, 0x200), (0x3244, 0)] {
            gpu.write32(r, v, 0, &mut ram);
        }
        let mut frame = Push::default();
        frame.m(0, &[1]).m(0x0184, &[2]).m(0x0194, &[2, 2]);
        // A8R8G8B8 with Z24S8.
        let pitch = WIDTH * 4;
        frame.m(0x0200, &[WIDTH << 16, HEIGHT << 16, 0x28, pitch << 16 | pitch, COLOR, ZETA]);
        frame.m(0x1D98, &[(WIDTH - 1) << 16, (HEIGHT - 1) << 16]);
        frame.m(0x1D8C, &[0xFFFF_FF00, 0]).m(0x1D94, &[0xF3]);
        frame.m(0x030C, &[1]).m(0x0354, &[0x203]);
        frame.0.extend_from_slice(&scene.0);
        for (i, w) in frame.0.iter().enumerate() {
            ram[PUSHBUF + 4 * i..PUSHBUF + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        // Each run starts again at the top of the push buffer.
        let mut best = Duration::MAX;
        let start = Instant::now();
        let mut fragments = 0;
        while start.elapsed().as_secs_f64() < seconds {
            let before = gpu.draw_stats().written;
            gpu.write32(0x3244, 0, 0, &mut ram);
            gpu.write32(0x3240, 0, 0, &mut ram);
            let t = Instant::now();
            gpu.write32(0x80_0040, 4 * frame.0.len() as u32, 0, &mut ram);
            best = best.min(t.elapsed());
            fragments = gpu.draw_stats().written - before;
        }
        let sum = ram[COLOR as usize..ZETA as usize + MIB * 2]
            .iter()
            .fold(0xCBF2_9CE4_8422_2325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3)
            });
        let rate = fragments as f64 / best.as_secs_f64() / 1e6;
        println!("{name:26} {rate:8.1} Mpixel/s  ({fragments} pixels, picture {sum:016x})");
    }
}
