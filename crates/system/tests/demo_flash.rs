//! Our own demo flash image (`tests/flash/demo.bin`, from
//! `tools/testflash/demo.S`) boots without a BIOS: protected mode, a
//! 640x480 display, and its colour pattern in the framebuffer.

use xbox_system::{CPU_HZ, Machine, Xbox};

#[test]
fn the_demo_flash_sets_up_the_display_and_draws() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/flash/demo.bin");
    let flash = std::fs::read(path).expect("tests/flash/demo.bin (tools/testflash/build.py)");
    let mut x = Xbox::new(Machine::new(64, flash, None));
    x.run(CPU_HZ / 500).unwrap(); // 2 ms
    let mode = x.machine.gpu.get().mode().expect("a display mode");
    assert_eq!((mode.width, mode.height, mode.depth), (640, 480, 32));
    // Frame 0, pixel (10, 1): blue x = 10, green y = 1, red x ^ y = 11.
    let at = 0x1_0000 + 2560 + 10 * 4;
    assert_eq!(&x.machine.ram()[at..at + 4], &[10, 1, 11, 0]);
    let picture = x.machine.picture().unwrap();
    assert_eq!(&picture.rgb[(640 + 10) * 3..][..3], &[11, 1, 10]);
}

#[test]
fn the_demo_flash_draws_with_the_nv2a_on_its_thread() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/flash/demo.bin");
    let flash = std::fs::read(path).expect("tests/flash/demo.bin (tools/testflash/build.py)");
    let mut x = Xbox::new(Machine::new(64, flash, None));
    x.machine.set_gpu_thread(true);
    x.run(CPU_HZ / 500).unwrap(); // 2 ms
    let picture = x.machine.picture().unwrap();
    assert_eq!(&picture.rgb[(640 + 10) * 3..][..3], &[11, 1, 10]);
    // A save state waits for the chip too.
    assert!(!x.save_state().is_empty());
}
