//! The texture shader stages and texture formats drawn by software, by the
//! compute shader and by the graphics pipeline: the same push buffer, the
//! same picture but for rounding. Skipped where no Vulkan device is usable.

use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};
use std::time::{Duration, Instant};

use xbox_gpu::{ClearJob, KELVIN, Nv2a, Raster, RasterJob};
use xbox_render::VulkanRaster;

const MIB: usize = 1 << 20;
const PRAMIN: u32 = 0x70_0000;
const PUSHBUF: usize = 0x1_0000;
const COLOR: usize = 0x10_0000;
const ZETA: usize = 0x18_0000;
const TEXTURE: u32 = 0x20_0000;
const WIDTH: u32 = 256;
const HEIGHT: u32 = 128;

/// A renderer that waits for its pipelines and counts what it drew.
struct Patient(VulkanRaster, Arc<AtomicU32>);

impl Raster for Patient {
    fn draw(&mut self, job: RasterJob, ram: &mut [u8]) -> bool {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(20) {
            if self.0.draw(job.clone(), ram) {
                self.1.fetch_add(1, Ordering::Relaxed);
                return true;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        false
    }
    fn flush(&mut self, ram: &mut [u8]) {
        self.0.flush(ram);
    }
    fn holds(&self, address: u32, length: u32) -> bool {
        self.0.holds(address, length)
    }
    fn holding(&self) -> bool {
        self.0.holding()
    }
    fn begin_run(&mut self) {
        self.0.begin_run();
    }
    fn takes_vertices(&self) -> bool {
        self.0.takes_vertices()
    }
    fn takes_transforms(&self) -> bool {
        self.0.takes_transforms()
    }
    fn clear(&mut self, job: &ClearJob, ram: &mut [u8]) -> bool {
        self.0.clear(job, ram)
    }
    fn name(&self) -> String {
        self.0.name()
    }
}

/// The words of a push buffer.
#[derive(Default, Clone)]
struct Push(Vec<u32>);

impl Push {
    /// `method` and the ones after it.
    fn m(mut self, method: u32, params: &[u32]) -> Self {
        self.0.push((params.len() as u32) << 18 | method);
        self.0.extend_from_slice(params);
        self
    }

    /// Texture unit `u`: FORMAT (without its DMA), CONTROL0's low bits and
    /// FILTER over a texture with every level allowed, wrapped.
    fn unit(self, u: u32, format: u32, control: u32, filter: u32) -> Self {
        let control = 1 << 30 | 0xFFF << 6 | control;
        self.m(0x1B00 + 0x40 * u, &[TEXTURE, format | 1, 0x01_0101, control])
            .m(0x1B14 + 0x40 * u, &[filter])
    }

    /// The bump environment of unit `u`: matrix (00, 01, 11, 10), scale and
    /// offset.
    fn bump(self, u: u32, env: [f32; 6]) -> Self {
        self.m(0x1B28 + 0x40 * u, &env.map(f32::to_bits))
    }

    /// The stages' modes, the picture stage `shown`'s colour.
    fn stages(self, modes: [u32; 4], shown: u32) -> Self {
        let word = (0..4).map(|u| modes[u as usize] << (5 * u)).sum();
        self.m(0x1E70, &[word]).m(0x1E60, &[1]).m(0x0288, &[8 + shown, (0x18 + shown) << 8])
    }

    /// A quad over the surface with the units' coordinates at its corners:
    /// `tex[u]` is the value at the top left and what a step right and a
    /// step down add.
    fn quad(mut self, tex: [[[f32; 4]; 3]; 4]) -> Self {
        let f = f32::to_bits;
        self = self.m(0x17FC, &[8]).m(0x156C, &[0xFFFF_FFFF]);
        for (i, j) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            for (u, [at, right, down]) in tex.iter().enumerate() {
                let c: [f32; 4] = std::array::from_fn(|k| at[k] + right[k] * i + down[k] * j);
                self = self.m(0x1A90 + 16 * u as u32, &c.map(f));
            }
            self = self.m(0x1500, &[f(i * WIDTH as f32), f(j * HEIGHT as f32), f(100.0)]);
        }
        self.m(0x17FC, &[0])
    }
}

/// Coordinates (s, t) from 0 to `n` across and down, with r and q = 1.
fn flat(n: f32) -> [[f32; 4]; 3] {
    [[0.01, 0.02, 0.3, 1.0], [n, 0.0, 0.0, 0.0], [0.0, n, 0.0, 0.0]]
}

/// Smooth bytes: slow waves, so that a rounding difference in a coordinate
/// stays a small difference in colour.
fn texture() -> Vec<u8> {
    (0..MIB / 2)
        .map(|i| {
            let (channel, texel) = (i % 4, i / 4);
            let wave = (texel as f32 * 0.01 * (channel + 1) as f32).sin();
            (128.0 + 100.0 * wave) as u8
        })
        .collect()
}

/// A console's graphics: the NV2A and its RAM.
struct Console {
    gpu: Nv2a,
    ram: Vec<u8>,
    /// Bytes of push buffer used.
    put: usize,
}

impl Console {
    fn new(raster: Option<Patient>) -> Self {
        let mut ram = vec![0u8; 4 * MIB];
        let pixels = texture();
        ram[TEXTURE as usize..][..pixels.len()].copy_from_slice(&pixels);
        let mut gpu = Nv2a::new(4 * MIB);
        if let Some(r) = raster {
            gpu.set_raster(Some(Box::new(r)));
        }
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
        let pitch = WIDTH * 4;
        let mut console = Self { gpu, ram, put: 0 };
        console.run(
            &Push::default()
                .m(0, &[1])
                .m(0x0184, &[2])
                .m(0x0194, &[2, 2])
                .m(0x0200, &[WIDTH << 16, HEIGHT << 16, 0x28, pitch << 16 | pitch])
                .m(0x0210, &[COLOR as u32, ZETA as u32])
                .m(0x0394, &[0, 16_777_215.0f32.to_bits()])
                // The composite matrix: the identity (vertices are in
                // pixels).
                .m(
                    0x0680,
                    &std::array::from_fn::<u32, 16, _>(|i| {
                        if i % 5 == 0 { 1.0f32.to_bits() } else { 0 }
                    }),
                ),
        );
        console
    }

    fn run(&mut self, words: &Push) {
        for w in &words.0 {
            self.ram[PUSHBUF + self.put..][..4].copy_from_slice(&w.to_le_bytes());
            self.put += 4;
        }
        assert!(PUSHBUF + self.put <= COLOR, "the push buffer is full");
        self.gpu.write32(0x80_0040, self.put as u32, 0, &mut self.ram);
    }

    /// The surface after `scene`, over black, the furthest zeta and
    /// stencil 0. (The setup of the scenes before stays where this one
    /// does not change it.)
    fn draw(&mut self, scene: &Push) -> Vec<u8> {
        self.run(
            &Push::default()
                .m(0x1D8C, &[0xFFFF_FF00, 0xFF00_0000])
                .m(0x1D98, &[(WIDTH - 1) << 16, (HEIGHT - 1) << 16])
                .m(0x1D94, &[0xF3]),
        );
        self.run(scene);
        self.gpu.settle(&mut self.ram);
        self.ram[COLOR..COLOR + (WIDTH * HEIGHT * 4) as usize].to_vec()
    }
}

/// Every scene: a name and its push buffer.
fn scenes() -> Vec<(String, Push)> {
    let new = Push::default;
    // Tent filters; trilinear; log2 64 × 64 textures of 7 levels, A8R8G8B8.
    let (tent, trilinear) = (0x0202_0000, 0x0206_0000);
    let square = |color: u32, levels: u32| color << 8 | levels << 16 | 6 << 20 | 6 << 24;
    let argb = square(6, 7);
    let cube = argb | 4;
    let volume = |color: u32| color << 8 | 3 << 4 | 4 << 16 | 4 << 20 | 4 << 24 | 3 << 28;
    let mut out: Vec<(String, Push)> = Vec::new();
    let mut add = |name: &str, p: Push| out.push((name.to_string(), p));

    // Formats, swizzled and compressed, then linear (64 × 32, coordinates
    // in texels).
    for color in
        [0x06, 0x07, 0x19, 0x1A, 0x0C, 0x0F, 0x27, 0x28, 0x29, 0x32, 0x33, 0x3A, 0x3B, 0x3C]
    {
        let p = new().unit(0, square(color, 1), 0, tent).stages([1, 0, 0, 0], 0);
        add(&format!("format {color:#x}"), p.quad([flat(1.0); 4]));
    }
    for color in [0x12, 0x17, 0x1F, 0x24, 0x25, 0x2F, 0x35, 0x36, 0x3F, 0x40, 0x41] {
        let p = new()
            .unit(0, color << 8, 0, tent)
            .m(0x1B10, &[256 << 16])
            .m(0x1B1C, &[64 << 16 | 32])
            .stages([1, 0, 0, 0], 0);
        add(&format!("format {color:#x}"), p.quad([flat(30.0); 4]));
    }
    // Signed channels.
    let p = new().unit(0, square(6, 1), 0, tent | 0xF << 28).stages([1, 0, 0, 0], 0);
    add("signed channels", p.quad([flat(1.0); 4]));

    // Volumes: through the depth, by PROJECT3D (2); mip levels.
    let through = [[0.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.9, 0.0], [0.0, 1.0, 0.7, 0.0]];
    for (name, color) in [("argb", 6), ("dxt1", 0x0C), ("dxt5", 0x0F)] {
        let p = new().unit(0, volume(color), 0, trilinear).stages([2, 0, 0, 0], 0);
        add(&format!("volume {name}"), p.quad([through; 4]));
    }
    // Projection, with levels of detail between the limits.
    let projected = [[0.0, 0.0, 0.0, 1.0], [12.0, 0.0, 0.0, 2.0], [0.0, 20.0, 0.0, 1.0]];
    let p = new().unit(0, argb, 0, trilinear).stages([1, 0, 0, 0], 0);
    add("projection", p.quad([projected; 4]));
    let limits = 1 << 30 | 0x280 << 18 | 0x300 << 6;
    let p = new().unit(0, argb, 0, trilinear).m(0x1B0C, &[limits]).stages([1, 0, 0, 0], 0);
    add("lod limits", p.quad([projected; 4]));
    // Cube maps: a face at a slant, reduced.
    let around = [[-9.0, -9.0, 10.0, 1.0], [18.0, 0.0, 0.0, 0.0], [0.0, 18.0, 0.0, 0.0]];
    let p = new().unit(0, cube, 0, trilinear).stages([3, 0, 0, 0], 0);
    add("cube map", p.quad([around; 4]));

    // Clip planes: s from −1 to 1, either side.
    let clip = [[-1.0, 0.5, 0.5, 1.0], [2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]];
    for (name, side) in [("clip plane", 0), ("clip plane, other side", 1 << 4)] {
        let p = new().unit(0, argb, 0, tent).stages([1, 5, 0, 0], 0).m(0x17F8, &[side]).quad([
            flat(1.0),
            clip,
            flat(1.0),
            flat(1.0),
        ]);
        add(name, p);
    }
    // Bump maps: signed or not in the unit.
    for (name, mode, signed) in [("bump", 6, 0), ("bump, signed", 6, 0xF << 28), ("bump lum", 7, 0)]
    {
        let p = new()
            .unit(0, square(6, 1), 0, tent | signed)
            .unit(1, square(6, 1), 0, tent)
            .bump(1, [0.2, 0.1, 0.15, -0.1, 0.8, 0.1])
            .stages([1, mode, 0, 0], 1);
        add(name, p.quad([flat(1.0); 4]));
    }
    // Dependent reads, from a stage further back too.
    for (name, mode) in [("dependent ar", 15), ("dependent gb", 16)] {
        let p = new()
            .unit(0, square(6, 1), 0, tent)
            .unit(2, square(6, 1), 0, tent)
            .m(0x1E78, &[0])
            .stages([1, 4, mode, 0], 2);
        add(name, p.quad([flat(1.0); 4]));
    }
    // Dot products, by every mapping.
    let row = |a: f32, b: f32| [[a, b, 0.2, 0.5], [0.3, 0.1, 0.4, 0.2], [0.1, 0.4, -0.2, 0.3]];
    let rows = [flat(1.0), row(0.8, 0.1), row(0.1, 0.9), row(0.2, 0.3)];
    for mapping in 0..8 {
        let p = new()
            .unit(0, square(6, 1), 0, tent)
            .unit(2, square(6, 1), 0, tent)
            .m(0x1E74, &[mapping * 0x111])
            .stages([1, 17, 9, 0], 2);
        add(&format!("dot st, mapping {mapping}"), p.quad(rows));
    }
    for (name, modes, shown, format) in [
        ("dot zw", [1, 17, 10, 1], 3, argb),
        ("dot str 3d", [1, 17, 17, 13], 3, volume(6)),
        ("dot str cube", [1, 17, 17, 14], 3, square(6, 1) | 4),
        ("reflect diffuse", [1, 17, 11, 0], 2, square(6, 1) | 4),
        ("reflect specular", [1, 17, 11, 12], 3, square(6, 1) | 4),
        ("reflect constant eye", [1, 17, 17, 18], 3, square(6, 1) | 4),
    ] {
        let p = new()
            .unit(0, square(6, 1), 0, tent)
            .unit(2, format, 0, tent)
            .unit(3, format, 0, tent)
            .m(0x1E74, &[0x111])
            .m(0x181C, &[0.2, 0.5, 1.0].map(f32::to_bits))
            .stages(modes, shown);
        add(name, p.quad(rows));
    }
    // Alpha kill and colour keys: A1R5G5B5, whose waves cross alpha's bit;
    // the key is a texel there is.
    let bytes = texture();
    let texel = u32::from(u16::from_le_bytes([bytes[2], bytes[3]]));
    let wide = |v: u32| (v * 255 + 15) / 31;
    let key = ((texel >> 15) * 0xFF00_0000)
        | wide(texel >> 10 & 31) << 16
        | wide(texel >> 5 & 31) << 8
        | wide(texel & 31);
    for (name, control) in
        [("key 1", 1), ("key 2", 2), ("key 3", 3), ("alpha kill", 4), ("key 1, alpha kill", 5)]
    {
        let p = new().unit(0, square(2, 1), control, 0).m(0x0AE0, &[key]).stages([1, 0, 0, 0], 0);
        if control < 3 {
            add(name, p.quad([flat(1.0); 4]));
            continue;
        }
        // The stencil counts what is not killed; then white where it did.
        let p = p
            .m(0x032C, &[1])
            .m(0x0360, &[0xFF, 0x207, 0, 0xFF, 0x1E00, 0x1E00, 0x1E02])
            .quad([flat(1.0); 4])
            .m(0x0360, &[0xFF, 0x202, 1, 0xFF, 0x1E00, 0x1E00, 0x1E00])
            .m(0x1E70, &[4])
            .quad([[[1.0, 0.5, 1.0, 1.0], [0.0; 4], [0.0; 4]]; 4])
            .m(0x032C, &[0]);
        add(name, p);
    }
    out
}

/// Draws every scene in software and with `raster` and compares.
fn compare(kind: &str, raster: Option<VulkanRaster>) {
    let Some(raster) = raster else {
        eprintln!("no {kind} renderer on this device: skipped");
        return;
    };
    let drawn = Arc::new(AtomicU32::new(0));
    let (mut software, mut host) =
        (Console::new(None), Console::new(Some(Patient(raster, drawn.clone()))));
    let mut failed = Vec::new();
    for (name, scene) in scenes() {
        drawn.store(0, Ordering::Relaxed);
        let (want, got) = (software.draw(&scene), host.draw(&scene));
        let drawn = drawn.load(Ordering::Relaxed);
        let mut colors: Vec<&[u8]> = want.chunks(4).collect();
        colors.sort_unstable();
        colors.dedup();
        // Rounding on another device may move a lookup to the next texel:
        // a few pixels may differ.
        let pairs = want.chunks(4).zip(got.chunks(4));
        let off = pairs.filter(|(a, b)| a.iter().zip(*b).any(|(x, y)| x.abs_diff(*y) > 3)).count();
        eprintln!("{kind} {name}: {} colours, {off} pixels off, {drawn} drawn", colors.len());
        if colors.len() < 2 || drawn == 0 || off > want.len() / 4 / 100 {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "{kind}: {failed:?}");
}

#[test]
fn the_compute_shader_draws_stages_as_software_does() {
    compare("compute", VulkanRaster::compute(None).ok());
}

#[test]
fn the_graphics_pipeline_draws_stages_as_software_does() {
    compare("graphics", VulkanRaster::new(None).ok().filter(VulkanRaster::is_graphics));
}
