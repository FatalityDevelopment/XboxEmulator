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
    RasterJob { words: w, invocations: 4 * 64, reads: Vec::new(), writes: vec![(0, 1024)] }
}

#[test]
fn a_triangle_lands_where_the_software_renderer_puts_it() {
    let Ok(mut r) = VulkanRaster::new(None) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let mut ram = vec![0x11u8; 64 << 10];
    assert!(r.draw(&job([1.0, 0.0, 0.5, 1.0]), &mut ram));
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
