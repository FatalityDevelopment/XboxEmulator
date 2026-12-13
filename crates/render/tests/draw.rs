//! The Vulkan renderer on a hand-built job (layout in `xbox_gpu`'s
//! `host.rs`). Skipped where no Vulkan device is usable. The boot's
//! pictures are compared with the software renderer's by hand (see
//! `docs/gpu-host.md`).

use xbox_gpu::{Raster, RasterJob};
use xbox_render::VulkanRaster;

const WIDTH: u32 = 16;

/// One triangle, (0, 0), (16, 0), (0, 16), of colour `color`, over a 16×16
/// A8R8G8B8 surface at 0, the fragment state at its defaults.
fn job(color: [f32; 4]) -> RasterJob {
    let mut w = vec![0u32; 384 + 96];
    // One triangle; the box; 2 tiles across; the bins after the triangle.
    w[..7].copy_from_slice(&[1, 0, 0, WIDTH, WIDTH, 2, 384 + 96]);
    // Surface: base, limit, offset, pitch, format (A8R8G8B8), clip.
    w[16..25].copy_from_slice(&[0, 0xFFFF, 0, WIDTH * 4, 8, 0, 0, WIDTH - 1, WIDTH - 1]);
    // Fragment: alpha func ALWAYS, blend factors ONE/ZERO, equation ADD,
    // depth func LESS, depth write, stencil write/func/mask, KEEP ×3,
    // colour mask all.
    w[48..68].copy_from_slice(&[
        0,
        0x207,
        0,
        0,
        1,
        0,
        0,
        0x8006,
        0,
        0x201,
        1,
        0,
        0xFF,
        0x207,
        0,
        0xFF,
        0x1E00,
        0x1E00,
        0x1E00,
        0x0101_0101,
    ]);
    let f = f32::to_bits;
    // The triangle: twice its area and its box, the vertices' positions,
    // then its planes (gradients along x and y, value at the first vertex):
    // depth 0, Q 1, the colour flat.
    w[384..389].copy_from_slice(&[f(256.0), 0, WIDTH - 1, 0, WIDTH - 1]);
    for (k, (x, y)) in [(0.0, 0.0), (16.0, 0.0), (0.0, 16.0)].into_iter().enumerate() {
        w[384 + 8 + 2 * k..384 + 10 + 2 * k].copy_from_slice(&[f(x), f(y)]);
    }
    let planes = 384 + 14;
    w[planes + 5] = f(1.0);
    for c in 0..4 {
        w[planes + 3 * (2 + c) + 2] = f(color[c]);
    }
    // The bins: each of the four tiles lists the triangle.
    w.extend_from_slice(&[0, 1, 2, 3, 4, 0, 0, 0, 0]);
    RasterJob {
        words: w,
        invocations: 4 * 64,
        reads: Vec::new(),
        writes: vec![(0, 1024)],
        ..RasterJob::default()
    }
}

#[test]
fn a_triangle_lands_where_the_software_renderer_puts_it() {
    let Ok(mut r) = VulkanRaster::compute(None) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let mut ram = vec![0x11u8; 64 << 10];
    assert!(r.draw(job([1.0, 0.0, 0.5, 1.0]), &mut ram));
    // A draw's results come back on a flush (the NV2A's, at the end of a
    // push buffer run).
    assert!(r.holds(0, 1024));
    r.flush(&mut ram);
    assert!(!r.holds(0, 1024));
    let pixel = |x: u32, y: u32| {
        let a = ((y * WIDTH + x) * 4) as usize;
        u32::from_le_bytes([ram[a], ram[a + 1], ram[a + 2], ram[a + 3]])
    };
    // Inside: red, half blue (0.5 × 255 rounds half away from zero).
    assert_eq!(pixel(1, 1), 0xFFFF_0080);
    assert_eq!(pixel(10, 3), 0xFFFF_0080);
    // Outside: untouched, and nothing past the surface.
    assert_eq!(pixel(15, 15), 0x1111_1111);
    assert_eq!(pixel(9, 9), 0x1111_1111, "x + y = 18 > 16");
    assert!(ram[1024..].iter().all(|&b| b == 0x11));
    // The edge x + y = 16 belongs to the triangle only where it is a top
    // or left edge: the hypotenuse is neither, so (7, 8)'s centre (on it)
    // stays out.
    assert_eq!(pixel(7, 8), 0x1111_1111);
}

/// The bit-interleaved offset of (x, y) in a `w` × `h` swizzled surface.
fn swizzle(x: u32, y: u32, w: u32, h: u32) -> u32 {
    let (mut offset, mut bit, mut mask) = (0, 0, 1);
    while mask < w || mask < h {
        if mask < w {
            offset |= u32::from(x & mask != 0) << bit;
            bit += 1;
        }
        if mask < h {
            offset |= u32::from(y & mask != 0) << bit;
            bit += 1;
        }
        mask <<= 1;
    }
    offset
}

/// The graphics renderer's job for the triangle (0, 0), (16, 0), (0, 16)
/// in `color`, over a 16×16 A8R8G8B8 surface at 0, swizzled or not.
fn vertex_job(color: [f32; 4], swizzled: bool) -> RasterJob {
    let mut w = job(color).words;
    w.truncate(384);
    if swizzled {
        // SET_SURFACE_FORMAT: swizzled, 16 × 16.
        w[20] = 8 | 2 << 8 | 4 << 16 | 4 << 24;
        w[30] = WIDTH;
        w[31] = WIDTH;
    }
    let mut vertices = Vec::new();
    for (x, y) in [(0.0, 0.0), (16.0, 0.0), (0.0, 16.0)] {
        vertices.extend_from_slice(&[x, y, 0.0, 1.0]);
        vertices.extend_from_slice(&color);
        vertices.extend_from_slice(&[0.0; 24]);
    }
    RasterJob { words: w, writes: vec![(0, 1024)], vertices, ..RasterJob::default() }
}

#[test]
fn the_graphics_pipeline_puts_pixels_where_software_does() {
    let Ok(mut r) = VulkanRaster::new(None) else {
        eprintln!("no usable Vulkan device: skipped");
        return;
    };
    if !r.is_graphics() {
        eprintln!("no graphics pipeline on this device: skipped");
        return;
    }
    for swizzled in [false, true] {
        let mut ram = vec![0u8; 1 << 16];
        assert!(draw_when_ready(&mut r, &vertex_job([1.0, 0.0, 0.0, 1.0], swizzled), &mut ram));
        r.flush(&mut ram);
        eprintln!("{}", r.stats());
        eprintln!("first bytes {:02x?}", &ram[..16]);
        let at = |x: u32, y: u32| {
            let o = if swizzled { swizzle(x, y, WIDTH, WIDTH) } else { y * WIDTH + x } * 4;
            u32::from_le_bytes(ram[o as usize..o as usize + 4].try_into().unwrap())
        };
        // Inside (top-left) red; outside (bottom-right) untouched.
        assert_eq!(at(1, 1), 0xFFFF_0000, "swizzled {swizzled}: top left");
        assert_eq!(at(2, 12), 0xFFFF_0000, "swizzled {swizzled}: left, low");
        assert_eq!(at(14, 14), 0, "swizzled {swizzled}: bottom right");
        assert_eq!(at(12, 2), 0xFFFF_0000, "swizzled {swizzled}: right, high");
    }
}

#[test]
fn the_graphics_pipeline_clears_into_ram() {
    let Ok(mut r) = VulkanRaster::new(None) else { return };
    if !r.is_graphics() {
        return;
    }
    let mut ram = vec![0u8; 1 << 16];
    let job = xbox_gpu::ClearJob {
        words: vertex_job([0.0; 4], false).words,
        rect: (0, 0, 15, 15),
        flags: 0xF0,
        color: 0xFFFF_0000,
        zeta: 0,
        writes: vec![(0, 1024)],
    };
    assert!(r.clear(&job, &mut ram));
    r.flush(&mut ram);
    eprintln!("{}", r.stats());
    assert_eq!(&ram[..8], &[0, 0, 0xFF, 0xFF, 0, 0, 0xFF, 0xFF]);
}

#[test]
fn the_graphics_pipeline_reads_vertex_arrays_from_ram() {
    let Ok(mut r) = VulkanRaster::new(None) else { return };
    if !r.is_graphics() {
        return;
    }
    let mut ram = vec![0u8; 1 << 16];
    // Positions as signed shorts (S32K, two of them, 8 bytes apart) at
    // 0x8000; colours as D3D colours (4 bytes apart) at 0x9000.
    for (k, (x, y)) in [(0i16, 0i16), (16, 0), (0, 16)].into_iter().enumerate() {
        let at = 0x8000 + 8 * k;
        ram[at..at + 2].copy_from_slice(&x.to_le_bytes());
        ram[at + 2..at + 4].copy_from_slice(&y.to_le_bytes());
        ram[0x9000 + 4 * k..0x9004 + 4 * k].copy_from_slice(&0xFF00_FF00u32.to_le_bytes());
    }
    let mut words = vertex_job([0.0; 4], false).words;
    // No culling, the fixed-function transform.
    words[44..48].copy_from_slice(&[0, 0x405, 0x901, 0]);
    // The composite matrix: x and y through, w = 1.
    let mut constants = vec![[0.0f32; 4]; 192];
    constants[0] = [1.0, 0.0, 0.0, 0.0];
    constants[1] = [0.0, 1.0, 0.0, 0.0];
    constants[3] = [0.0, 0.0, 0.0, 1.0];
    // The current values (white), then position and diffuse arrays.
    let mut attributes = vec![1.0f32; 64];
    let mut descriptors = [0u32; 64];
    descriptors[..3].copy_from_slice(&[0x8000, 8, 8 << 8 | 2 << 4 | 5]);
    descriptors[12..15].copy_from_slice(&[0x9000, 4, 4 << 8 | 4 << 4]);
    attributes.extend(descriptors.map(f32::from_bits));
    let job = RasterJob {
        words,
        writes: vec![(0, 1024)],
        reads: vec![(0x8000, 0x1010)],
        attributes,
        varying: 1 | 1 << 3,
        arrays: true,
        indices: vec![0, 1, 2],
        constants: Some(std::sync::Arc::new(constants)),
        ..RasterJob::default()
    };
    assert!(draw_when_ready(&mut r, &job, &mut ram));
    r.flush(&mut ram);
    let at = |x: usize, y: usize| {
        let o = (y * WIDTH as usize + x) * 4;
        u32::from_le_bytes(ram[o..o + 4].try_into().unwrap())
    };
    // Green from the colour array, where the positions put the triangle.
    assert_eq!(at(1, 1), 0xFF00_FF00);
    assert_eq!(at(12, 2), 0xFF00_FF00);
    assert_eq!(at(14, 14), 0);
}

/// Draws `job` once its pipeline is built: the renderer refuses a draw
/// (software would draw it) while its pipeline builds in the background.
fn draw_when_ready(r: &mut VulkanRaster, job: &RasterJob, ram: &mut [u8]) -> bool {
    let start = std::time::Instant::now();
    while start.elapsed() < std::time::Duration::from_secs(10) {
        if r.draw(job.clone(), ram) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    false
}
