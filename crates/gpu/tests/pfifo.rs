//! PFIFO and the push buffer, set up in RAM as a driver would: RAMHT, DMA
//! objects and a Kelvin object in PRAMIN, then command words.

use xbox_gpu::{KELVIN, Nv2a};

const MIB: usize = 1 << 20;
/// PRAMIN, the NV2A's own instance memory, through its register window.
const PRAMIN: u32 = 0x70_0000;
/// The push buffer, through its DMA object.
const PUSHBUF: usize = 0x10_0000;
/// The colour surface.
const SURFACE: usize = 0x20_0000;
const PITCH: usize = 64;

fn put(ram: &mut [u8], at: usize, v: u32) {
    ram[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// RAM with RAMHT (4 KiB at PRAMIN 0), a Kelvin object (handle 1), the
/// push buffer's DMA object and a colour DMA object (handle 2).
fn setup() -> (Nv2a, Vec<u8>) {
    let mut ram = vec![0; 4 * MIB];
    let mut gpu = Nv2a::new(4 * MIB);
    let mut pramin = |at: u32, v: u32| gpu.write32(PRAMIN + at, v, 0, &mut ram);
    // Objects.
    pramin(0x1000, KELVIN);
    for (at, base) in [(0x2000, PUSHBUF as u32), (0x2010, 0)] {
        pramin(at, 0x3D | ((base & 0xFFF) << 20));
        pramin(at + 4, 0x00FF_FFFF);
        pramin(at + 8, base & 0xFFFF_F000);
    }
    // RAMHT: 512 entries, so the hash of a small handle is the handle.
    for (handle, instance) in [(1u32, 0x1000u32), (2, 0x2010)] {
        pramin(handle * 8, handle);
        pramin(handle * 8 + 4, 0x8000_0000 | (instance >> 4));
    }
    for (r, v) in [(0x2210, 0), (0x3200, 1), (0x3220, 1), (0x322C, 0x2000 >> 4), (0x3244, 0)] {
        gpu.write32(r, v, 0, &mut ram);
    }
    (gpu, ram)
}

/// A method header: `count` parameters for `method` on `sub`.
fn header(sub: u32, method: u32, count: u32) -> u32 {
    count << 18 | sub << 13 | method
}

/// An 0xAARRGGBB colour as SET_DIFFUSE_COLOR4UB takes it, red lowest.
fn rgba(argb: u32) -> u32 {
    argb & 0xFF00_FF00 | argb >> 16 & 0xFF | (argb & 0xFF) << 16
}

/// Writes words into the push buffer at `offset` and moves PUT past them.
fn push(gpu: &mut Nv2a, ram: &mut [u8], offset: usize, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        put(ram, PUSHBUF + offset + 4 * i, *w);
    }
    gpu.write32(0x80_0040, (offset + 4 * words.len()) as u32, 0, ram);
}

#[test]
fn binds_kelvin_and_clears_a_rectangle() {
    let (mut gpu, mut ram) = setup();
    let words = [
        header(0, 0x0000, 1),
        1, // bind Kelvin
        header(0, 0x0194, 1),
        2, // the colour DMA object, by handle
        header(0, 0x0200, 5),
        16 << 16,       // clip: x 0, width 16
        8 << 16,        // clip: y 0, height 8
        0x8,            // A8R8G8B8
        PITCH as u32,   // pitch
        SURFACE as u32, // colour offset
        header(0, 0x1D90, 1),
        0xFF33_6699,
        header(0, 0x1D98, 2),
        2 | 5 << 16, // x 2..=5
        1 | 3 << 16, // y 1..=3
        header(0, 0x1D94, 1),
        0xF0,
        header(0, 0x0050, 1),
        0x1234,
    ];
    push(&mut gpu, &mut ram, 0, &words);
    let px = |x: usize, y: usize| &ram[SURFACE + y * PITCH + x * 4..][..4];
    assert_eq!(px(2, 1), &[0x99, 0x66, 0x33, 0xFF]);
    assert_eq!(px(5, 3), &[0x99, 0x66, 0x33, 0xFF]);
    assert_eq!(px(1, 1), &[0; 4]);
    assert_eq!(px(6, 3), &[0; 4]);
    assert_eq!(px(2, 4), &[0; 4]);
    assert_eq!(gpu.read32(0x80_0044, 0, &ram), gpu.read32(0x80_0040, 0, &ram), "GET caught up");
    assert_eq!(gpu.read32(0x80_0048, 0, &ram), 0x1234, "the reference");
    let (log, _) = gpu.methods();
    let ctx = log.iter().find(|m| m.method == 0x0194).unwrap();
    assert_eq!((ctx.class, ctx.param), (KELVIN, 0x2010), "the handle became an instance");
}

#[test]
fn a_swizzled_surface_is_written_in_morton_order() {
    let (mut gpu, mut ram) = setup();
    let words = [
        header(0, 0x0000, 1),
        1,
        header(0, 0x0194, 1),
        2,
        header(0, 0x0200, 5),
        16 << 16,
        8 << 16,
        0x8 | 2 << 8 | 4 << 16 | 3 << 24, // A8R8G8B8, swizzled, 16x8
        0,                                // the pitch is not used
        SURFACE as u32,
        header(0, 0x1D90, 1),
        0xFF11_2233,
        header(0, 0x1D98, 2),
        3 | 3 << 16, // x 3
        2 | 2 << 16, // y 2
        header(0, 0x1D94, 1),
        0xF0,
    ];
    push(&mut gpu, &mut ram, 0, &words);
    // x 3 = 0b11, y 2 = 0b10: bits x0 y0 x1 y1 -> 0b1101 = 13.
    let at = SURFACE + 13 * 4;
    assert_eq!(&ram[at..at + 4], &[0x33, 0x22, 0x11, 0xFF]);
    let linear = SURFACE + 2 * 64 + 3 * 4;
    assert_eq!(&ram[linear..linear + 4], &[0; 4], "not where a linear surface would put it");
}

#[test]
fn a_no_operation_with_a_parameter_traps_until_acknowledged() {
    let (mut gpu, mut ram) = setup();
    let words = [
        header(0, 0x0000, 1),
        1,
        header(0, 0x1D8C, 1),
        0x0362_8000, // the zeta clear value carries a callback's argument
        header(0, 0x0100, 1),
        0x1234, // trap
        header(0, 0x0050, 1),
        0x55, // SET_REFERENCE, held back
    ];
    push(&mut gpu, &mut ram, 0, &words);
    assert_eq!(gpu.read32(0x80_0044, 0, &ram), 24, "GET stops after the trapped method");
    assert_eq!(gpu.read32(0x40_1A88, 0, &ram), 0x0362_8000, "PGRAPH shows the clear value");
    assert_eq!(gpu.read32(0x40_0100, 0, &ram), 1 << 20, "PGRAPH ERROR");
    assert_eq!(gpu.read32(0x40_0704, 0, &ram), 0x0100, "the method");
    assert_eq!(gpu.read32(0x40_0708, 0, &ram), 0x1234, "its parameter");
    assert_eq!(gpu.read32(0x80_0048, 0, &ram), 0, "the reference is not set yet");
    gpu.write32(0x40_0100, 1 << 20, 0, &mut ram);
    assert_eq!(gpu.read32(0x80_0048, 0, &ram), 0x55, "acknowledged: the FIFO went on");
    assert_eq!(gpu.read32(0x80_0044, 0, &ram), 32);
}

#[test]
fn flip_stall_waits_for_the_read_counter() {
    let (mut gpu, mut ram) = setup();
    let words = [
        header(0, 0x0000, 1),
        1,
        header(0, 0x0128, 1),
        2, // modulo 2
        header(0, 0x012C, 1),
        0, // write 0 -> 1
        header(0, 0x0130, 1),
        0, // stall: read 0 != write 1, so no wait
        header(0, 0x012C, 1),
        0, // write 1 -> 0, now equal to read 0
        header(0, 0x0130, 1),
        0, // stall
        header(0, 0x0050, 1),
        0x77,
    ];
    push(&mut gpu, &mut ram, 0, &words);
    assert_eq!(gpu.read32(0x80_0048, 0, &ram), 0, "stalled");
    gpu.write32(0x40_071C, 2, 0, &mut ram); // vblank: read 0 -> 1
    assert_eq!(gpu.read32(0x80_0048, 0, &ram), 0x77, "the flip came: on it goes");
    assert_eq!(gpu.read32(0x40_0710, 0, &ram), 2 << 28 | 1 << 24, "modulo 2, read 1, write 0");
}

#[test]
fn a_semaphore_release_writes_its_value() {
    let (mut gpu, mut ram) = setup();
    // Handle 2's DMA object covers RAM from 0 with a limit of 0xFFFFFF.
    let words = [
        header(0, 0x0000, 1),
        1,
        header(0, 0x01A4, 1),
        2,
        header(0, 0x1D6C, 1),
        0x30_0010,
        header(0, 0x1D70, 1),
        7,
        header(0, 0x1D6C, 1),
        0x0100_0000, // past the limit: ignored
        header(0, 0x1D70, 1),
        9,
    ];
    push(&mut gpu, &mut ram, 0, &words);
    assert_eq!(&ram[0x30_0010..0x30_0014], &7u32.to_le_bytes());
}

#[test]
fn a_report_is_written_done() {
    let (mut gpu, mut ram) = setup();
    ram[0x30_0100..0x30_0110].fill(0xFF); // as D3D leaves it: not done
    let words = [
        header(0, 0x0000, 1),
        1,
        header(0, 0x01A8, 1),
        2, // the report DMA object: RAM from 0
        header(0, 0x17D0, 1),
        1 << 24 | 0x30_0100, // a Z-pass pixel count
    ];
    push(&mut gpu, &mut ram, 0, &words);
    let word = |at: usize| u32::from_le_bytes(ram[at..at + 4].try_into().unwrap());
    assert_eq!(word(0x30_010C), 0, "done");
    assert_eq!(word(0x30_0108), xbox_gpu::ZPASS_VISIBLE, "visible");
}

#[test]
fn jumps_calls_and_returns() {
    let (mut gpu, mut ram) = setup();
    put(&mut ram, PUSHBUF, 0x100 | 1); // jump to 0x100
    put(&mut ram, PUSHBUF + 0x100, 0x200 | 2); // call 0x200
    put(&mut ram, PUSHBUF + 0x200, header(1, 0x0100, 1));
    put(&mut ram, PUSHBUF + 0x204, 0xAAAA);
    put(&mut ram, PUSHBUF + 0x208, 0x0002_0000); // return
    push(&mut gpu, &mut ram, 0x104, &[header(1, 0x0104, 1), 0xBBBB]);
    let (log, count) = gpu.methods();
    assert_eq!(count, 2);
    assert_eq!((log[0].method, log[0].param), (0x100, 0xAAAA));
    assert_eq!((log[1].method, log[1].param), (0x104, 0xBBBB));
}

#[test]
fn non_incrementing_methods_repeat() {
    let (mut gpu, mut ram) = setup();
    push(&mut gpu, &mut ram, 0, &[0x4000_0000 | header(2, 0x1800, 3), 1, 2, 3]);
    let (log, _) = gpu.methods();
    let got: Vec<(u32, u32)> = log.iter().map(|m| (m.method, m.param)).collect();
    assert_eq!(got, [(0x1800, 1), (0x1800, 2), (0x1800, 3)]);
}

#[test]
fn a_disabled_pusher_waits() {
    let (mut gpu, mut ram) = setup();
    gpu.write32(0x3220, 0, 0, &mut ram); // DMA_PUSH access off
    push(&mut gpu, &mut ram, 0, &[header(0, 0x0100, 1), 0]);
    assert_eq!(gpu.read32(0x80_0044, 0, &ram), 0);
    gpu.write32(0x3220, 1, 0, &mut ram);
    gpu.write32(0x80_0040, 8, 0, &mut ram);
    assert_eq!(gpu.read32(0x80_0044, 0, &ram), 8);
}

#[test]
fn a_looping_buffer_stops() {
    let (mut gpu, mut ram) = setup();
    // A jump to itself never reaches PUT; the pusher gives up.
    put(&mut ram, PUSHBUF, 1);
    gpu.write32(0x80_0040, 0x40, 0, &mut ram);
    assert_ne!(gpu.read32(0x80_0044, 0, &ram), 0x40);
}

// ---- rendering ----

fn f(x: f32) -> u32 {
    x.to_bits()
}

/// Binds Kelvin and points it at the 16x8 32-bit surface; vertex arrays
/// go through DMA object 2 (base 0).
fn kelvin_setup() -> Vec<u32> {
    vec![
        header(0, 0x0000, 1),
        1,
        header(0, 0x0194, 1),
        2,
        header(0, 0x019C, 1),
        2,
        header(0, 0x0200, 5),
        16 << 16,
        8 << 16,
        0x8,
        PITCH as u32,
        SURFACE as u32,
    ]
}

fn draw(words: &[u32]) -> Vec<u8> {
    let (mut gpu, mut ram) = setup();
    let mut all = kelvin_setup();
    all.extend_from_slice(words);
    push(&mut gpu, &mut ram, 0, &all);
    ram
}

fn pixel(ram: &[u8], x: usize, y: usize) -> u32 {
    let at = SURFACE + y * PITCH + x * 4;
    u32::from_le_bytes(ram[at..at + 4].try_into().unwrap())
}

/// BEGIN(primitive), the vertex words, END.
fn primitive(kind: u32, body: &[u32]) -> Vec<u32> {
    let mut w = vec![header(0, 0x17FC, 1), kind];
    w.extend_from_slice(body);
    w.extend([header(0, 0x17FC, 1), 0]);
    w
}

fn vertex3f(x: f32, y: f32) -> [u32; 4] {
    [header(0, 0x1500, 3), f(x), f(y), f(0.0)]
}

#[test]
fn an_immediate_triangle() {
    let mut body = vec![header(0, 0x156C, 1), rgba(0xFFFF_0000)];
    for (x, y) in [(0.0, 0.0), (8.0, 0.0), (0.0, 8.0)] {
        body.extend(vertex3f(x, y));
    }
    let ram = draw(&primitive(5, &body));
    assert_eq!(pixel(&ram, 1, 1), 0xFFFF_0000);
    assert_eq!(pixel(&ram, 5, 1), 0xFFFF_0000);
    assert_eq!(pixel(&ram, 7, 7), 0, "beyond the hypotenuse");
}

#[test]
fn a_quad_covers_every_pixel_once_split() {
    let mut body = vec![header(0, 0x156C, 1), rgba(0xFF00_FF00)];
    for (x, y) in [(0.0, 0.0), (16.0, 0.0), (16.0, 8.0), (0.0, 8.0)] {
        body.extend(vertex3f(x, y));
    }
    let ram = draw(&primitive(8, &body));
    let filled = (0..8)
        .flat_map(|y| (0..16).map(move |x| (x, y)))
        .filter(|&(x, y)| pixel(&ram, x, y) != 0)
        .count();
    assert_eq!(filled, 128, "no gaps along the diagonal");
    assert_eq!(&ram[SURFACE + 8 * PITCH..][..4], &[0; 4], "nothing below the surface");
}

#[test]
fn colours_are_interpolated() {
    let mut body = Vec::new();
    for (c, (x, y)) in [0xFFFF_0000u32, 0xFF00_FF00, 0xFF00_00FF].iter().zip([
        (0.0, 0.0),
        (15.0, 0.0),
        (0.0, 15.0),
    ]) {
        body.extend([header(0, 0x156C, 1), rgba(*c)]);
        body.extend(vertex3f(x, y));
    }
    let ram = draw(&primitive(5, &body));
    let p = pixel(&ram, 4, 4); // near the centroid (5, 5)
    let (r, g, b) = ((p >> 16) & 0xFF, (p >> 8) & 0xFF, p & 0xFF);
    for c in [r, g, b] {
        assert!((60..=110).contains(&c), "{r} {g} {b}");
    }
}

#[test]
fn the_composite_matrix_transforms_positions() {
    let mut words = vec![header(0, 0x0680, 16)];
    // Scale x and y by 2.
    for i in 0..16 {
        words.push(f(match i {
            0 | 5 => 2.0,
            10 | 15 => 1.0,
            _ => 0.0,
        }));
    }
    let mut body = Vec::new();
    for (x, y) in [(0.0, 0.0), (4.0, 0.0), (0.0, 4.0)] {
        body.extend(vertex3f(x, y));
    }
    words.extend(primitive(5, &body));
    let ram = draw(&words);
    assert_ne!(pixel(&ram, 5, 1), 0, "inside the scaled triangle");
    assert_eq!(pixel(&ram, 9, 1), 0);
}

#[test]
fn inline_arrays_follow_the_array_formats() {
    // Position: 3 floats; diffuse: a D3D colour. Stride is unused inline.
    let mut words = vec![header(0, 0x1760, 4), 0x0000_0032, 0, 0, 0x0000_0040];
    let mut body = Vec::new();
    for (x, y) in [(0.0, 0.0), (16.0, 0.0), (0.0, 8.0), (16.0, 8.0)] {
        // INLINE_ARRAY takes its words without incrementing the method.
        body.extend([0x4000_0000 | header(0, 0x1818, 4), f(x), f(y), f(0.0), 0xFF12_3456]);
    }
    words.extend(primitive(6, &body));
    let ram = draw(&words);
    assert_eq!(pixel(&ram, 0, 0), 0xFF12_3456);
    assert_eq!(pixel(&ram, 15, 7), 0xFF12_3456);
}

#[test]
fn draw_arrays_and_indexed_elements_fetch_from_memory() {
    // Positions (x, y, z floats, stride 12) at 0x30000, colours at 0x31000.
    let (mut gpu, mut ram) = setup();
    for (i, (x, y)) in [(0.0f32, 0.0f32), (16.0, 0.0), (16.0, 8.0), (0.0, 8.0)].iter().enumerate() {
        put(&mut ram, 0x3_0000 + 12 * i, x.to_bits());
        put(&mut ram, 0x3_0000 + 12 * i + 4, y.to_bits());
        put(&mut ram, 0x3_1000 + 4 * i, 0xFF80_4020);
    }
    let mut words = kelvin_setup();
    words.extend([header(0, 0x1720, 4), 0x3_0000, 0, 0, 0x3_1000]);
    words.extend([header(0, 0x1760, 4), 12 << 8 | 0x32, 0, 0, 4 << 8 | 0x40]);
    // A fan over all four by DRAW_ARRAYS: start 0, count 4.
    words.extend(primitive(7, &[header(0, 0x1810, 1), 3 << 24]));
    push(&mut gpu, &mut ram, 0, &words);
    assert_eq!(pixel(&ram, 8, 4), 0xFF80_4020);

    // The same quad by indices, in a fresh surface.
    let (mut gpu, mut ram2) = setup();
    ram2[0x3_0000..0x3_2000].copy_from_slice(&ram[0x3_0000..0x3_2000]);
    let mut words = kelvin_setup();
    words.extend([header(0, 0x1720, 4), 0x3_0000, 0, 0, 0x3_1000]);
    words.extend([header(0, 0x1760, 4), 12 << 8 | 0x32, 0, 0, 4 << 8 | 0x40]);
    words.extend(primitive(8, &[0x4000_0000 | header(0, 0x1800, 2), 1 << 16, 3 << 16 | 2]));
    push(&mut gpu, &mut ram2, 0, &words);
    assert_eq!(pixel(&ram2, 15, 7), 0xFF80_4020);
}

#[test]
fn triangles_are_clipped_to_the_surface() {
    let mut body = Vec::new();
    for (x, y) in [(-50.0, -50.0), (200.0, -50.0), (-50.0, 200.0)] {
        body.extend(vertex3f(x, y));
    }
    let ram = draw(&primitive(5, &body));
    assert_eq!(pixel(&ram, 15, 7), 0xFFFF_FFFF, "the default diffuse is white");
    assert_eq!(&ram[SURFACE + 8 * PITCH..][..PITCH], &[0; PITCH][..], "row 8 untouched");
}

// ---- depth, stencil, blending ----

/// The zeta surface: Z24S8, the same pitch as the colour surface.
const ZETA: usize = 0x28_0000;

/// Kelvin with a 32-bit colour surface and a Z24S8 zeta surface, depth
/// cleared to the far plane, stencil to 0, colour to `clear`.
fn depth_setup(clear: u32) -> Vec<u32> {
    vec![
        header(0, 0x0000, 1),
        1,
        header(0, 0x0194, 2),
        2,
        2, // colour and zeta through DMA object 2
        header(0, 0x0200, 6),
        16 << 16,
        8 << 16,
        0x28, // A8R8G8B8, Z24S8
        (PITCH as u32) << 16 | PITCH as u32,
        SURFACE as u32,
        ZETA as u32,
        header(0, 0x1D98, 2), // the clear rectangle: the whole surface
        15 << 16,
        7 << 16,
        header(0, 0x1D8C, 3),
        0xFFFF_FF00, // depth max, stencil 0
        clear,
        0xF3, // clear colour, depth and stencil
    ]
}

fn draw_with(setup: Vec<u32>, words: &[u32]) -> Vec<u8> {
    let (mut gpu, mut ram) = self::setup();
    let mut all = setup;
    all.extend_from_slice(words);
    push(&mut gpu, &mut ram, 0, &all);
    ram
}

/// A full-surface quad at depth `z` in colour `argb`.
fn quad(z: f32, argb: u32) -> Vec<u32> {
    let mut body = vec![header(0, 0x156C, 1), rgba(argb)];
    for (x, y) in [(0.0, 0.0), (16.0, 0.0), (16.0, 8.0), (0.0, 8.0)] {
        body.extend([header(0, 0x1500, 3), f(x), f(y), f(z)]);
    }
    primitive(8, &body)
}

fn depth_at(ram: &[u8], x: usize, y: usize) -> u32 {
    let at = ZETA + y * PITCH + x * 4;
    u32::from_le_bytes(ram[at..at + 4].try_into().unwrap())
}

#[test]
fn the_depth_test_keeps_the_nearest() {
    let mut w = vec![header(0, 0x030C, 1), 1, header(0, 0x0354, 1), 0x201]; // LESS
    w.extend(quad(100.0, 0xFFFF_0000));
    w.extend(quad(1000.0, 0xFF00_FF00));
    let ram = draw_with(depth_setup(0), &w);
    assert_eq!(pixel(&ram, 3, 3), 0xFFFF_0000, "the far quad lost");
    assert_eq!(depth_at(&ram, 3, 3), 100 << 8);
    let mut w2 = w.clone();
    w2.extend(quad(50.0, 0xFF00_00FF));
    let ram = draw_with(depth_setup(0), &w2);
    assert_eq!(pixel(&ram, 3, 3), 0xFF00_00FF, "the nearer quad won");
}

#[test]
fn the_depth_mask_stops_depth_writes() {
    let mut w = vec![header(0, 0x030C, 1), 1, header(0, 0x0354, 1), 0x201, header(0, 0x035C, 1), 0];
    w.extend(quad(100.0, 0xFFFF_0000));
    w.extend(quad(1000.0, 0xFF00_FF00));
    let ram = draw_with(depth_setup(0), &w);
    assert_eq!(pixel(&ram, 3, 3), 0xFF00_FF00, "nothing nearer was recorded");
    assert_eq!(depth_at(&ram, 3, 3) >> 8, 0xFF_FFFF);
}

#[test]
fn the_stencil_masks_a_region() {
    // Mark the left half with stencil 1, then draw only where it is 1.
    let mut w = vec![
        header(0, 0x032C, 1),
        1,
        header(0, 0x0364, 3),
        0x207, // ALWAYS
        1,
        0xFF,
        header(0, 0x0378, 1),
        0x1E01, // REPLACE on pass
        header(0, 0x0358, 1),
        0, // no colour writes while marking
    ];
    let mut half = vec![header(0, 0x156C, 1), rgba(0xFFFF_FFFF)];
    for (x, y) in [(0.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0)] {
        half.extend([header(0, 0x1500, 3), f(x), f(y), f(0.0)]);
    }
    w.extend(primitive(8, &half));
    w.extend([
        header(0, 0x0358, 1),
        0x0101_0101,
        header(0, 0x0364, 1),
        0x202,
        header(0, 0x0378, 1),
        0x1E00,
    ]);
    w.extend(quad(0.0, 0xFF00_FF00));
    let ram = draw_with(depth_setup(0), &w);
    assert_eq!(pixel(&ram, 2, 2), 0xFF00_FF00);
    assert_eq!(pixel(&ram, 12, 2), 0, "stencil 0 there");
    assert_eq!(depth_at(&ram, 2, 2) & 0xFF, 1);
}

#[test]
fn the_alpha_test_discards() {
    let mut w = vec![header(0, 0x0300, 1), 1, header(0, 0x033C, 2), 0x204, 0x80]; // GREATER 0x80
    w.extend(quad(0.0, 0x40FF_0000));
    let ram = draw_with(depth_setup(0), &w);
    assert_eq!(pixel(&ram, 3, 3), 0);
}

#[test]
fn alpha_blending_mixes_with_the_surface() {
    let mut w = vec![header(0, 0x0304, 1), 1, header(0, 0x0344, 2), 0x302, 0x303];
    w.extend(quad(0.0, 0x80FF_0000));
    let ram = draw_with(depth_setup(0xFF00_00FF), &w);
    let p = pixel(&ram, 3, 3);
    let (r, b) = ((p >> 16) & 0xFF, p & 0xFF);
    assert!((0x7F..=0x81).contains(&r) && (0x7E..=0x80).contains(&b), "{p:#010x}");
}

#[test]
fn the_colour_mask_limits_channels() {
    let mut w = vec![header(0, 0x0358, 1), 0x100]; // green only
    w.extend(quad(0.0, 0xFFFF_FFFF));
    let ram = draw_with(depth_setup(0xFF00_0000), &w);
    assert_eq!(pixel(&ram, 3, 3), 0xFF00_FF00);
}

#[test]
fn back_faces_are_culled() {
    let tri = |ccw: bool| {
        let pts: [(f32, f32); 3] = if ccw {
            [(0.0, 0.0), (0.0, 8.0), (8.0, 0.0)]
        } else {
            [(0.0, 0.0), (8.0, 0.0), (0.0, 8.0)]
        };
        let mut body = vec![header(0, 0x156C, 1), rgba(0xFFFF_0000)];
        for (x, y) in pts {
            body.extend([header(0, 0x1500, 3), f(x), f(y), f(0.0)]);
        }
        primitive(5, &body)
    };
    // Cull back faces; clockwise is front.
    let cull = [header(0, 0x0308, 1), 1, header(0, 0x039C, 2), 0x405, 0x900];
    let mut w = cull.to_vec();
    w.extend(tri(true));
    assert_eq!(pixel(&draw_with(depth_setup(0), &w), 1, 1), 0, "counter-clockwise: culled");
    let mut w = cull.to_vec();
    w.extend(tri(false));
    assert_eq!(pixel(&draw_with(depth_setup(0), &w), 1, 1), 0xFFFF_0000, "clockwise: drawn");
}

#[test]
fn colour_is_perspective_correct() {
    // Red at w = 1 on the left, green at w = 2 on the right: halfway across
    // the screen, the nearer red weighs twice as much.
    let mut body = Vec::new();
    for (c, (x, y, w)) in [0xFFFF_0000u32, 0xFF00_FF00, 0xFFFF_0000].iter().zip([
        (0.0, 0.0, 1.0),
        (32.0, 0.0, 2.0),
        (0.0, 8.0, 1.0),
    ]) {
        body.extend([header(0, 0x156C, 1), rgba(*c)]);
        body.extend([header(0, 0x1518, 4), f(x), f(y), f(0.0), f(w)]);
    }
    let ram = draw_with(depth_setup(0), &primitive(5, &body));
    let p = pixel(&ram, 7, 0); // x = 7.5 of 16
    let (r, g) = ((p >> 16) & 0xFF, (p >> 8) & 0xFF);
    assert!(r > 150 && g < 100, "red {r}, green {g}");
}

// ---- textures ----

/// Texture data, through context DMA A (object 2, base 0); below PRAMIN.
const TEX: usize = 0x18_0000;

/// Texture unit 0: `format` (colour format, log2 sizes, DMA A), `address`
/// modes, `filter`, and for linear textures the pitch and rect.
fn texture_unit(format: u32, address: u32, filter: u32, pitch: u32, rect: u32) -> Vec<u32> {
    vec![
        header(0, 0x0184, 1),
        2, // SET_CONTEXT_DMA_A
        header(0, 0x1B00, 8),
        TEX as u32,
        format | 1,
        address,
        1 << 30 | 0xFFF << 6, // enable, every level
        pitch << 16,
        filter,
        0,
        rect,
        header(0, 0x1E70, 1),
        1, // SET_SHADER_STAGE_PROGRAM: stage 0 samples a 2D texture
    ]
}

/// A full-surface quad with texture coordinates from (s0, t0) to (s1, t1).
fn textured_quad(diffuse: u32, s1: f32, t1: f32) -> Vec<u32> {
    let mut body = vec![header(0, 0x156C, 1), rgba(diffuse)];
    for (x, y, s, t) in
        [(0.0, 0.0, 0.0, 0.0), (16.0, 0.0, s1, 0.0), (16.0, 8.0, s1, t1), (0.0, 8.0, 0.0, t1)]
    {
        body.extend([header(0, 0x18C8, 2), f(s), f(t)]); // texture coordinate 0
        body.extend([header(0, 0x1500, 3), f(x), f(y), f(0.0)]);
    }
    primitive(8, &body)
}

fn draw_textured(texels: &[u8], words: &[u32]) -> Vec<u8> {
    let (mut gpu, mut ram) = setup();
    ram[TEX..TEX + texels.len()].copy_from_slice(texels);
    let mut all = kelvin_setup();
    all.extend_from_slice(words);
    push(&mut gpu, &mut ram, 0, &all);
    ram
}

/// log2 sizes in FORMAT.
fn size(w: u32, h: u32) -> u32 {
    w.trailing_zeros() << 20 | h.trailing_zeros() << 24
}

#[test]
fn swizzled_textures_are_addressed_in_morton_order() {
    // A 4x4 A8R8G8B8 texture whose texel at swizzled offset k is 0xFF0000kk.
    let texels: Vec<u8> = (0..16u32).flat_map(|k| (0xFF00_0000 | k).to_le_bytes()).collect();
    let mut w = texture_unit(0x06 << 8 | size(4, 4), 0x0303, 0, 0, 0);
    w.extend(textured_quad(0xFFFF_FFFF, 1.0, 1.0));
    let ram = draw_textured(&texels, &w);
    // Pixel (9, 0) samples texel (2, 0), which is at swizzled offset 4.
    assert_eq!(pixel(&ram, 9, 0), 0xFF00_0004);
    // Pixel (15, 7) samples texel (3, 3): offset 15.
    assert_eq!(pixel(&ram, 15, 7), 0xFF00_000F);
}

#[test]
fn linear_textures_take_texel_coordinates() {
    // A 4x2 R5G6B5 texture, pitch 8: texel (x, y) is pure red when x == 3.
    let mut texels = vec![0u8; 16];
    texels[6..8].copy_from_slice(&0xF800u16.to_le_bytes());
    texels[14..16].copy_from_slice(&0xF800u16.to_le_bytes());
    let mut w = texture_unit(0x11 << 8, 0x0303, 0, 8, 4 << 16 | 2);
    w.extend(textured_quad(0xFFFF_FFFF, 4.0, 2.0));
    let ram = draw_textured(&texels, &w);
    assert_eq!(pixel(&ram, 13, 1), 0xFFFF_0000, "texel (3, 0)");
    assert_eq!(pixel(&ram, 9, 1) & 0x00FF_FFFF, 0, "texel (2, 0)");
}

#[test]
fn wrap_and_clamp() {
    // A 4x1 texture: texel x is 0xFF0000xx.
    let texels: Vec<u8> = (0..4u32).flat_map(|k| (0xFF00_0000 | k).to_le_bytes()).collect();
    let run = |address: u32| {
        let mut w = texture_unit(0x06 << 8 | size(4, 1), address, 0, 0, 0);
        w.extend(textured_quad(0xFFFF_FFFF, 2.0, 1.0));
        pixel(&draw_textured(&texels, &w), 12, 0) & 0xFF
    };
    // s = 12.5 / 16 * 2 = 1.5625 → texel 6.25: wraps to 2, clamps to 3.
    assert_eq!(run(0x0101), 2);
    assert_eq!(run(0x0303), 3);
}

#[test]
fn bilinear_filtering_blends_neighbours() {
    // A 2x1 texture: black, white. With wrap, sample at the middle.
    let texels = [0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
    let mut w = texture_unit(0x06 << 8 | size(2, 1), 0x0303, 2 << 24, 0, 0);
    w.extend(textured_quad(0xFFFF_FFFF, 1.0, 1.0));
    let ram = draw_textured(&texels, &w);
    // Pixel 7 (s = 7.5/16) lies between the two texel centres.
    let g = (pixel(&ram, 7, 0) >> 8) & 0xFF;
    assert!((100..=150).contains(&g), "{g}");
}

#[test]
fn dxt1_and_palette_textures() {
    // DXT1: one 4x4 block, every texel colour 0 = pure red.
    let block = [0x00, 0xF8, 0x00, 0x00, 0, 0, 0, 0];
    let mut w = texture_unit(0x0C << 8 | size(4, 4), 0x0303, 0, 0, 0);
    w.extend(textured_quad(0xFFFF_FFFF, 1.0, 1.0));
    assert_eq!(pixel(&draw_textured(&block, &w), 5, 5), 0xFFFF_0000);

    // I8 with a palette 0x100 bytes after the indices: index 1 is green.
    let mut texels = vec![1u8; 4];
    texels.resize(0x100, 0);
    texels.extend(0xFF00_0000u32.to_le_bytes());
    texels.extend(0xFF00_FF00u32.to_le_bytes());
    let mut w = texture_unit(0x0B << 8 | size(2, 2), 0x0303, 0, 0, 0);
    w.extend([header(0, 0x1B20, 1), (TEX + 0x100) as u32]); // palette, DMA A
    w.extend(textured_quad(0xFFFF_FFFF, 1.0, 1.0));
    assert_eq!(pixel(&draw_textured(&texels, &w), 5, 5), 0xFF00_FF00);
}

#[test]
fn textures_modulate_the_diffuse_colour() {
    let texels = 0xFFFF_FFFFu32.to_le_bytes();
    let mut w = texture_unit(0x06 << 8 | size(1, 1), 0x0303, 0, 0, 0);
    w.extend(textured_quad(0xFF80_4020, 1.0, 1.0));
    assert_eq!(pixel(&draw_textured(&texels, &w), 3, 3), 0xFF80_4020);
}

#[test]
fn a_passthru_stage_hands_the_combiners_its_texture_coordinates() {
    // No texture at all: stage 0 in PASSTHRU, the final combiner shows T0.
    let mut w = vec![
        header(0, 0x1E70, 1),
        4, // stage 0: PASSTHRU
        header(0, 0x1E60, 1),
        1,
        header(0, 0x0288, 2),
        8,                  // D = T0
        8 << 8 | 0x10 << 8, // G = T0's alpha (q = 1)
    ];
    w.extend(textured_quad(0xFFFF_FFFF, 1.0, 2.0));
    let ram = draw_textured(&[], &w);
    // Pixel (8, 2): s = 8.5 / 16, t = 2 * 2.5 / 8 = 0.625 (red, green).
    let p = pixel(&ram, 8, 2);
    let (r, g, b) = ((p >> 16) & 0xFF, (p >> 8) & 0xFF, p & 0xFF);
    assert!((r as f32 - 0.531 * 255.0).abs() < 2.0, "s as red: {p:08x}");
    assert!((g as f32 - 0.625 * 255.0).abs() < 2.0, "t as green: {p:08x}");
    assert_eq!(b, 0, "r = 0");
    // Pixel (8, 6): t = 1.625, clamped to 1.
    assert_eq!((pixel(&ram, 8, 6) >> 8) & 0xFF, 0xFF);
    // With stage 0 in NONE, T0 reads as black.
    w[1] = 0;
    assert_eq!(pixel(&draw_textured(&[], &w), 8, 2) & 0x00FF_FFFF, 0);
}

#[test]
fn programmed_combiners_make_the_colour() {
    // One stage that does nothing; the final combiner outputs its own
    // constant 0 (D = register 1), alpha from it too (G).
    let mut w = vec![
        header(0, 0x1E60, 1),
        1,
        header(0, 0x1E20, 1),
        0xFF12_3456,
        header(0, 0x0288, 2),
        1,                  // D = constant 0
        1 << 8 | 0x10 << 8, // G = constant 0's alpha
    ];
    w.extend(quad_plain(0xFFFF_FFFF));
    let ram = draw(&w);
    assert_eq!(pixel(&ram, 3, 3), 0xFF12_3456);
}

/// A full-surface quad with no zeta setup.
fn quad_plain(argb: u32) -> Vec<u32> {
    let mut body = vec![header(0, 0x156C, 1), rgba(argb)];
    for (x, y) in [(0.0, 0.0), (16.0, 0.0), (16.0, 8.0), (0.0, 8.0)] {
        body.extend([header(0, 0x1500, 3), f(x), f(y), f(0.0)]);
    }
    primitive(8, &body)
}

// ---- mipmaps, fog, points, lines ----

/// A 4x4 A8R8G8B8 texture with three levels: red, then green (2x2), then
/// blue (1x1).
fn mip_texels() -> Vec<u8> {
    let mut t = Vec::new();
    t.extend((0..16).flat_map(|_| 0xFFFF_0000u32.to_le_bytes()));
    t.extend((0..4).flat_map(|_| 0xFF00_FF00u32.to_le_bytes()));
    t.extend(0xFF00_00FFu32.to_le_bytes());
    t
}

fn mip_draw(min_filter: u32, s1: f32) -> u32 {
    let format = 0x06 << 8 | size(4, 4) | 3 << 16;
    let mut w = texture_unit(format, 0x0101, min_filter << 16, 0, 0);
    w.extend(textured_quad(0xFFFF_FFFF, s1, s1 / 2.0));
    pixel(&draw_textured(&mip_texels(), &w), 6, 3)
}

#[test]
fn mip_levels_follow_the_texel_density() {
    // 4 texels over 16 pixels: magnified, level 0.
    assert_eq!(mip_draw(3, 1.0), 0xFFFF_0000);
    // 2 texels per pixel: level 1; 4 texels per pixel: level 2.
    assert_eq!(mip_draw(3, 8.0), 0xFF00_FF00);
    assert_eq!(mip_draw(3, 16.0), 0xFF00_00FF);
}

#[test]
fn trilinear_blends_two_levels() {
    // 2^1.5 texels per pixel: halfway between levels 1 and 2.
    let p = mip_draw(5, 2f32.powf(1.5) * 4.0);
    let (g, b) = ((p >> 8) & 0xFF, p & 0xFF);
    assert!((100..=155).contains(&g) && (100..=155).contains(&b), "{p:#010x}");
}

/// The blue of a black quad at fog distance 0.5 under white fog: how much
/// fog there is, out of 255.
fn fog(mode: u32, params: [f32; 2]) -> u32 {
    let mut w = vec![
        header(0, 0x029C, 2),
        mode,
        6, // the distance is the fog coordinate
        header(0, 0x02A4, 2),
        1,           // enable
        0xFFFF_FFFF, // fog colour: white
        header(0, 0x09C0, 2),
        f(params[0]),
        f(params[1]),
        header(0, 0x1A50, 4),
        f(0.5),
        0,
        0,
        f(1.0),
    ];
    w.extend(quad_plain(0xFF00_0000));
    pixel(&draw(&w), 3, 3) & 0xFF
}

#[test]
fn fog_follows_the_distance() {
    // Linear from 0.25 to 1.25, with the parameters a driver computes:
    // three quarters of the colour left.
    let p1 = -1.0 / (1.25 - 0.25);
    assert!(fog(0x2601, [1.0 - 1.25 * p1, p1]).abs_diff(64) <= 1);
    // Before the start: none; past the end: only fog.
    assert_eq!(fog(0x2601, [1.0 + 2.0 / (2.0 - 0.6), -1.0 / (2.0 - 0.6)]), 0);
    assert_eq!(fog(0x2601, [1.0 + 0.4 / 0.3, -1.0 / 0.3]), 255);
    // Exponential, density 2: e^-1 left; squared, density 3: e^-2.25.
    let ln256 = 256.0f32.ln();
    let left = |x: f32| (255.0 * (1.0 - x.exp())).round() as u32;
    assert!(fog(0x800, [1.5, -2.0 / (2.0 * ln256)]).abs_diff(left(-1.0)) <= 1);
    assert!(fog(0x801, [1.5, -3.0 / (2.0 * ln256.sqrt())]).abs_diff(left(-2.25)) <= 1);
}

#[test]
fn points_are_squares_of_the_point_size() {
    let mut w = vec![header(0, 0x043C, 1), 16, header(0, 0x156C, 1), rgba(0xFFFF_0000)]; // 2 pixels
    w.extend(primitive(1, &vertex3f(5.0, 5.0)));
    let ram = draw(&w);
    for (x, y) in [(4, 4), (5, 4), (4, 5), (5, 5)] {
        assert_eq!(pixel(&ram, x, y), 0xFFFF_0000, "({x}, {y})");
    }
    assert_eq!(pixel(&ram, 6, 5), 0);
    assert_eq!(pixel(&ram, 3, 4), 0);
}

#[test]
fn line_strips_draw_connected_segments() {
    let mut body = vec![header(0, 0x156C, 1), rgba(0xFF00_FF00)];
    for (x, y) in [(0.0, 0.5), (8.0, 0.5), (8.5, 6.0)] {
        body.extend(vertex3f(x, y));
    }
    let ram = draw(&primitive(4, &body));
    assert_eq!(pixel(&ram, 0, 0), 0xFF00_FF00);
    assert_eq!(pixel(&ram, 7, 0), 0xFF00_FF00);
    assert_eq!(pixel(&ram, 8, 3), 0xFF00_FF00);
    assert_eq!(pixel(&ram, 3, 3), 0, "nothing off the line");
}

// ---- texture shader stages ----

/// Units 0 and `unit` textured (A8R8G8B8, 1 × 1 and 4 × 1 texels, the
/// second right after the first), the stages' `modes`, and the final
/// combiner showing stage `unit`'s colour.
fn two_units(unit: u32, modes: [u32; 4]) -> Vec<u32> {
    let mut w = texture_unit(0x06 << 8 | size(1, 1), 0x0101, 0, 0, 0);
    let control = 1 << 30 | 0xFFF << 6;
    w.extend([
        header(0, 0x1B00 + 0x40 * unit, 4),
        TEX as u32 + 4,
        0x06 << 8 | size(4, 1) | 1,
        0x0101,
        control,
        header(0, 0x1E70, 1),
        modes[0] | modes[1] << 5 | modes[2] << 10 | modes[3] << 15,
        header(0, 0x1E60, 1),
        1,
        header(0, 0x0288, 2),
        8 + unit,           // D = the stage's colour
        (0x18 + unit) << 8, // G = its alpha
    ]);
    w
}

/// `first`, then four texels whose blue is 1 to 4.
fn texels(first: u32) -> Vec<u8> {
    let rest = (1..=4).map(|k| 0xFF00_0000 | k);
    std::iter::once(first).chain(rest).flat_map(u32::to_le_bytes).collect()
}

/// A quad whose every vertex has the four units' coordinates `tex`.
fn constant_quad(tex: [[f32; 4]; 4]) -> Vec<u32> {
    let mut body = Vec::new();
    for (x, y) in [(0.0, 0.0), (16.0, 0.0), (16.0, 8.0), (0.0, 8.0)] {
        for (u, c) in tex.iter().enumerate() {
            body.push(header(0, 0x1A90 + 16 * u as u32, 4));
            body.extend(c.map(f));
        }
        body.extend(vertex3f(x, y));
    }
    primitive(8, &body)
}

#[test]
fn bump_maps_move_the_next_stages_coordinates() {
    // The bump map: du = +1 (blue 0x7F), dv = −1 (green 0x81).
    let run = |matrix: [f32; 4]| {
        let mut w = two_units(1, [1, 6, 0, 0]);
        w.push(header(0, 0x1B68, 4));
        w.extend(matrix.map(f));
        w.extend(constant_quad([[0.125, 0.5, 0.0, 1.0]; 4]));
        pixel(&draw_textured(&texels(0xFF00_817F), &w), 3, 3) & 0xFF
    };
    assert_eq!(run([0.0; 4]), 1, "s = 1/8: texel 0");
    // The matrix is given as 00, 01, 11, 10; s takes du by 00, dv by 10.
    assert_eq!(run([0.25, 0.0, 0.0, 0.0]), 2);
    assert_eq!(run([0.0, 0.0, 0.0, -0.5]), 3);
    assert_eq!(run([0.0, 0.25, 0.25, 0.0]), 1, "t only");
}

#[test]
fn dependent_reads_take_an_earlier_stages_colour() {
    // Alpha 0xA0 (0.627, texel 2), red 0, green 0xE0 (texel 3).
    let run = |mode: u32| {
        let mut w = two_units(1, [1, mode, 0, 0]);
        w.extend(constant_quad([[0.0, 0.0, 0.0, 1.0]; 4]));
        pixel(&draw_textured(&texels(0xA000_E000), &w), 3, 3) & 0xFF
    };
    assert_eq!(run(15), 3, "by alpha and red");
    assert_eq!(run(16), 4, "by green and blue");
}

#[test]
fn dot_products_look_a_texture_up() {
    // The normal (1, 0, 1) by mapping 0: stage 1's dot is s + r, stage 2's
    // too; the texture at (0.375, 0.9).
    let mut w = two_units(2, [1, 17, 9, 0]);
    w.extend(constant_quad([
        [0.0, 0.0, 0.0, 1.0],
        [0.25, 9.0, 0.125, 1.0],
        [0.5, 9.0, 0.4, 1.0],
        [0.0; 4],
    ]));
    let p = pixel(&draw_textured(&texels(0xFFFF_00FF), &w), 3, 3);
    assert_eq!(p & 0xFF, 2, "{p:08x}");
}

#[test]
fn a_loaded_state_keeps_the_texture_stages_setup() {
    // The bump matrix and a colour key are not in the state themselves:
    // they come back from the record of Kelvin's methods.
    let mut w = two_units(1, [1, 6, 0, 0]);
    w.extend([header(0, 0x1B68, 4), f(0.25), 0, 0, 0]);
    w.extend([header(0, 0x0AE4, 1), 0xFF00_0002]);
    w.extend([header(0, 0x1B4C, 1), 1 << 30 | 0xFFF << 6 | 1]); // key: alpha 0
    let (mut gpu, mut ram) = setup();
    let texels = texels(0xFF00_817F);
    ram[TEX..TEX + texels.len()].copy_from_slice(&texels);
    let mut all = kelvin_setup();
    all.extend(w);
    push(&mut gpu, &mut ram, 0, &all);
    let mut writer = xbox_state::Writer::new();
    xbox_state::State::save(&gpu, &mut writer);
    let mut loaded = Nv2a::new(4 * MIB);
    xbox_state::State::load(&mut loaded, &mut xbox_state::Reader::new(&writer.into_bytes()))
        .unwrap();
    loaded.after_load();
    push(&mut loaded, &mut ram, 4 * all.len(), &constant_quad([[0.125, 0.5, 0.0, 1.0]; 4]));
    assert_eq!(pixel(&ram, 3, 3), 0x0000_0002);
}

// ---- anti-aliasing, primitive setup, immediate attributes ----

/// The colours of the first `n` pixels of row `y`.
fn row(ram: &[u8], y: usize, n: usize) -> Vec<u32> {
    (0..n).map(|x| pixel(ram, x, y)).collect()
}

#[test]
fn anti_aliased_surfaces_have_several_samples_a_pixel() {
    // 8 × 4 pixels in the 16 × 8 surface; the quad covers pixels 1 and 2
    // of rows 1 and 2, the clear pixel 0 of row 0.
    for (mode, across, down) in [(0u32, 1, 1), (1, 2, 1), (2, 2, 2)] {
        let mut w = vec![header(0, 0x0200, 3), 8 << 16, 4 << 16, 0x8 | mode << 12];
        w.extend([header(0, 0x1D90, 1), 0xFF00_00FF]);
        w.extend([header(0, 0x1D98, 2), 0, 0, header(0, 0x1D94, 1), 0xF0]);
        let mut body = vec![header(0, 0x156C, 1), rgba(0xFFFF_0000)];
        for (x, y) in [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)] {
            body.extend(vertex3f(x, y));
        }
        w.extend(primitive(8, &body));
        let ram = draw(&w);
        for y in 0..8 {
            for x in 0..16 {
                let want = match (x / across, y / down) {
                    (0, 0) => 0xFF00_00FF,
                    (1..=2, 1..=2) => 0xFFFF_0000,
                    _ => 0,
                };
                assert_eq!(pixel(&ram, x, y), want, "mode {mode}, sample {x}, {y}");
            }
        }
    }
}

#[test]
fn anti_aliased_points_and_lines_fill_whole_pixels() {
    let mut w = vec![header(0, 0x0200, 3), 8 << 16, 4 << 16, 0x2008];
    w.extend(primitive(1, &vertex3f(2.5, 1.5)));
    let mut line = Vec::new();
    line.extend(vertex3f(4.0, 1.5));
    line.extend(vertex3f(6.0, 1.5));
    w.extend(primitive(2, &line));
    let ram = draw(&w);
    let want: Vec<u32> =
        (0..16).map(|x| if [4, 5, 8, 9, 10, 11].contains(&x) { 0xFFFF_FFFF } else { 0 }).collect();
    for y in [2, 3] {
        assert_eq!(row(&ram, y, 16), want);
    }
    assert_eq!((row(&ram, 1, 16), row(&ram, 4, 16)), (vec![0; 16], vec![0; 16]));
}

#[test]
fn flat_shading_takes_the_provoking_vertex() {
    // (Primitive, first vertex provokes, the pixels' colours at (1, 1) and
    // (14, 6)): vertex i is coloured i + 1.
    let corners = [(0.0, 0.0), (0.0, 8.0), (16.0, 0.0), (16.0, 8.0)];
    let around = [(0.0, 0.0), (16.0, 0.0), (16.0, 8.0), (0.0, 8.0)];
    for (kind, first, at, want) in [
        (6, 0, corners, [3, 4]), // a strip: 0 1 2, 1 2 3
        (6, 1, corners, [1, 2]),
        (9, 0, corners, [4, 4]), // a quad strip: its last
        (8, 0, around, [4, 4]),  // a quad
        (10, 0, around, [1, 1]), // a polygon: its first
    ] {
        let mut w = vec![header(0, 0x037C, 1), 0x1D00, header(0, 0x09FC, 1), first];
        let mut body = Vec::new();
        for (i, (x, y)) in at.into_iter().enumerate() {
            body.extend([header(0, 0x156C, 1), rgba(0xFF00_0001 + i as u32)]);
            body.extend(vertex3f(x, y));
        }
        w.extend(primitive(kind, &body));
        let ram = draw(&w);
        let got = [pixel(&ram, 1, 1), pixel(&ram, 14, 6)].map(|p| p & 0xFF);
        assert_eq!(got, want, "primitive {kind}, first {first}");
    }
}

#[test]
fn polygon_offset_moves_the_depth() {
    // A flat quad at 1000 offset by its bias alone; then a slope of 10 a
    // pixel across, twice over.
    let depth = |ram: &[u8], x: usize| {
        u32::from_le_bytes(ram[ZETA + x * 4..][..4].try_into().unwrap()) >> 8
    };
    let offset = |on: u32, scale: f32, bias: f32| {
        vec![
            header(0, 0x0338, 1),
            on,
            header(0, 0x0384, 2),
            f(scale),
            f(bias),
            // The depth test, written, always passing.
            header(0, 0x030C, 1),
            1,
            header(0, 0x0354, 1),
            0x207,
            header(0, 0x035C, 1),
            1,
        ]
    };
    for (on, want) in [(1, 990), (0, 1000)] {
        let mut w = offset(on, 0.0, -10.0);
        w.extend(quad(1000.0, 0xFFFF_FFFF));
        assert_eq!(depth(&draw_with(depth_setup(0), &w), 3), want);
    }
    let mut w = offset(1, 2.0, 3.0);
    let mut body = Vec::new();
    for (x, y) in [(0.0, 0.0), (16.0, 0.0), (16.0, 8.0), (0.0, 8.0)] {
        body.extend([header(0, 0x1500, 3), f(x), f(y), f(1000.0 + 10.0 * x)]);
    }
    w.extend(primitive(8, &body));
    let ram = draw_with(depth_setup(0), &w);
    assert_eq!((depth(&ram, 0), depth(&ram, 4)), (1005 + 23, 1045 + 23));
}

#[test]
fn two_sided_lighting_colours_the_back_faces() {
    // Two triangles, wound opposite ways, lit only by the scene's ambient:
    // red in front, green behind.
    let mut w = vec![
        header(0, 0x0314, 1),
        1,
        header(0, 0x17C4, 1),
        1,
        header(0, 0x0A10, 3),
        f(1.0),
        0,
        0,
        header(0, 0x17A0, 4),
        0,
        f(1.0),
        0,
        f(1.0), // the back's alpha
        header(0, 0x03B4, 1),
        f(1.0),
        header(0, 0x03A0, 1),
        0x900, // clockwise is the front
    ];
    let mut body = Vec::new();
    for (x, y) in [(0.0, 0.0), (8.0, 0.0), (0.0, 8.0), (8.0, 0.0), (8.0, 8.0), (16.0, 0.0)] {
        body.extend(vertex3f(x, y));
    }
    w.extend(primitive(5, &body));
    let ram = draw(&w);
    assert_eq!((pixel(&ram, 1, 1), pixel(&ram, 9, 1)), (0xFFFF_0000, 0xFF00_FF00));
}

#[test]
fn point_parameters_shrink_points_with_distance() {
    // Eye distance = the position's length (an identity model-view), here
    // 5: size = 4 × 1 / sqrt(0.04 × 25) = 4.
    let mut w = vec![header(0, 0x0480, 16)];
    w.extend((0..16).map(|i| if i % 5 == 0 { f(1.0) } else { 0 }));
    w.extend([header(0, 0x0318, 1), 1, header(0, 0x0A30, 8)]);
    w.extend([0.0, 0.0, 0.04, 4.0, 4.0, 4.0, 0.0, 0.0].map(f));
    w.extend(primitive(1, &vertex3f(4.0, 3.0)));
    let ram = draw(&w);
    let lit: Vec<usize> = (0..16).filter(|&x| pixel(&ram, x, 3) != 0).collect();
    assert_eq!(lit, [2, 3, 4, 5]);
    assert_eq!((pixel(&ram, 3, 0), pixel(&ram, 3, 1), pixel(&ram, 3, 5)), (0, 0xFFFF_FFFF, 0));
}

#[test]
fn immediate_attributes_in_every_format() {
    // The diffuse colour, by each method that gives one.
    for (words, want) in [
        (vec![header(0, 0x1550, 4), f(1.0), 0, 0, f(0.0)], 0x00FF_0000),
        (vec![header(0, 0x1560, 3), 0, f(1.0), 0], 0xFF00_FF00),
        (vec![header(0, 0x156C, 1), 0x4400_00FF], 0x44FF_0000),
        (vec![header(0, 0x190C, 1), 1 << 16], 0xFF00_FF00),
        (vec![header(0, 0x1998, 2), 1, 1 << 16 | 1], 0xFFFF_00FF),
        (vec![header(0, 0x194C, 1), 0x4400_00FF], 0x44FF_0000),
    ] {
        let mut body = words.clone();
        for (x, y) in [(0.0, 0.0), (16.0, 0.0), (16.0, 8.0), (0.0, 8.0)] {
            body.extend(vertex3f(x, y));
        }
        assert_eq!(pixel(&draw(&primitive(8, &body)), 3, 3), want, "{words:x?}");
    }
    // The fog coordinate (attribute 5), from the start of linear fog to its
    // end: all fog.
    let mut w = vec![header(0, 0x029C, 4), 0x2601, 6, 1, 0xFF33_6699];
    w.extend([header(0, 0x09C0, 2), f(2.0), f(-1.0), header(0, 0x1698, 1), f(1.0)]);
    w.extend(quad_plain(0xFF00_0000));
    assert_eq!(pixel(&draw(&w), 3, 3) & 0xFF_FFFF, 0x33_6699);
    // Texture coordinates: the texel at (s, t) of a 4 × 4 texture whose
    // texels are their numbers in Morton order.
    let texels: Vec<u8> = (0..16u32).flat_map(|i| (0xFF00_0000 | i).to_le_bytes()).collect();
    let format = 0x06 << 8 | size(4, 4) | 1 << 16;
    let at = |words: &[u32]| {
        let mut w = texture_unit(format, 0x0101, 0x0101_0000, 0, 0);
        let mut body = words.to_vec();
        for (x, y) in [(0.0, 0.0), (16.0, 0.0), (16.0, 8.0), (0.0, 8.0)] {
            body.extend(vertex3f(x, y));
        }
        w.extend(primitive(8, &body));
        pixel(&draw_textured(&texels, &w), 3, 3) & 0xFF
    };
    // (3/8, 5/8): texel (1, 2) = 0b1001.
    let (s, t) = (f(0.375), f(0.625));
    assert_eq!(at(&[header(0, 0x1590, 2), s, t]), 9);
    assert_eq!(at(&[header(0, 0x15A0, 4), s, t, 0, f(1.0)]), 9);
    // Shorts: 3 / 8 and 5 / 8 through q.
    assert_eq!(at(&[header(0, 0x15B0, 2), 5 << 16 | 3, 8 << 16]), 9);
    assert_eq!(at(&[header(0, 0x15A0, 4), 0, 0, 0, f(8.0), header(0, 0x1598, 1), 0]), 0);
}

#[test]
fn a_save_state_brings_the_lighting_back() {
    let (mut gpu, mut ram) = setup();
    let mut words = kelvin_setup();
    words.extend([header(0, 0x0314, 1), 1, header(0, 0x0A10, 3), f(1.0), 0, 0]);
    words.extend([header(0, 0x03B4, 1), f(1.0)]);
    push(&mut gpu, &mut ram, 0, &words);
    let mut w = xbox_state::Writer::new();
    xbox_state::State::save(&gpu, &mut w);
    let saved = w.into_bytes();
    let mut again = Nv2a::new(4 * MIB);
    xbox_state::State::load(&mut again, &mut xbox_state::Reader::new(&saved)).unwrap();
    again.after_load();
    let mut body = Vec::new();
    for (x, y) in [(0.0, 0.0), (16.0, 0.0), (16.0, 8.0), (0.0, 8.0)] {
        body.extend(vertex3f(x, y));
    }
    push(&mut again, &mut ram, 4 * words.len(), &primitive(8, &body));
    assert_eq!(pixel(&ram, 3, 3), 0xFFFF_0000);
}
