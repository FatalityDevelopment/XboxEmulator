//! PFIFO and the push buffer, set up in RAM as a driver would: RAMHT, DMA
//! objects and a Kelvin object in PRAMIN, then command words.

use xbox_gpu::{KELVIN, Nv2a};

const MIB: usize = 1 << 20;
/// PRAMIN is the last megabyte of the 4 MiB of RAM.
const PRAMIN: usize = 3 * MIB;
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
    // Objects.
    put(&mut ram, PRAMIN + 0x1000, KELVIN);
    for (at, base) in [(0x2000, PUSHBUF), (0x2010, 0)] {
        put(&mut ram, PRAMIN + at, 0x3D | ((base as u32 & 0xFFF) << 20));
        put(&mut ram, PRAMIN + at + 4, 0x00FF_FFFF);
        put(&mut ram, PRAMIN + at + 8, base as u32 & 0xFFFF_F000);
    }
    // RAMHT: 512 entries, so the hash of a small handle is the handle.
    for (handle, instance) in [(1u32, 0x1000u32), (2, 0x2010)] {
        put(&mut ram, PRAMIN + handle as usize * 8, handle);
        put(&mut ram, PRAMIN + handle as usize * 8 + 4, 0x8000_0000 | (instance >> 4));
    }
    let mut gpu = Nv2a::new(4 * MIB);
    for (r, v) in [(0x2210, 0), (0x3200, 1), (0x3220, 1), (0x322C, 0x2000 >> 4), (0x3244, 0)] {
        gpu.write32(r, v, 0, &mut ram);
    }
    (gpu, ram)
}

/// A method header: `count` parameters for `method` on `sub`.
fn header(sub: u32, method: u32, count: u32) -> u32 {
    count << 18 | sub << 13 | method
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
