//! The NV2A's registers: identification, PTIMER, interrupts, PRAMIN and
//! scan-out.

use xbox_gpu::{CPU_HZ, Mode, Nv2a};

const MIB: usize = 1 << 20;

#[test]
fn identifies_itself_and_the_memory() {
    let mut gpu = Nv2a::new(64 * MIB);
    let ram = vec![0; 64 * MIB];
    assert_eq!(gpu.read32(0, 0, &ram), 0x02A0_00A3);
    assert_eq!(gpu.read32(0x10_020C, 0, &ram), 64 << 20);
    assert_eq!(gpu.core_hz(), 233_333_324);
}

#[test]
fn pfifo_and_pgraph_interrupts_are_acknowledged_by_writing_ones() {
    let mut gpu = Nv2a::new(MIB);
    let mut ram = vec![0; MIB];
    // Drivers clear everything at start-up by writing all ones.
    gpu.write32(0x40_0100, 0xFFFF_FFFF, 0, &mut ram);
    assert_eq!(gpu.read32(0x40_0100, 0, &ram), 0, "nothing pending");
    gpu.write32(0x40_0140, 0x1000, 0, &mut ram);
    assert_eq!(gpu.read32(0x40_0140, 0, &ram), 0x1000);
    assert_eq!(gpu.read32(0x00_0100, 0, &ram) & (1 << 12), 0, "PMC: PGRAPH quiet");
    gpu.write32(0x00_2100, 0xFFFF_FFFF, 0, &mut ram);
    assert_eq!(gpu.read32(0x00_2100, 0, &ram), 0, "PFIFO too");
    gpu.write32(0x00_2140, 0x0100_0000, 0, &mut ram);
    assert_eq!(gpu.read32(0x00_2140, 0, &ram), 0x0100_0000);
}

#[test]
fn vga_input_status_shows_vertical_retrace_at_the_start_of_each_frame() {
    let mut gpu = Nv2a::new(MIB);
    let ram = vec![0; MIB];
    let frame = CPU_HZ / 60;
    for f in [0, 1, 7] {
        let at = f * frame + 100;
        assert_eq!(gpu.read8(0x60_13DA, at, &ram) & 0x09, 0x09, "retrace and blank in frame {f}");
    }
    let mid = frame / 2;
    assert_eq!(gpu.read8(0x60_13DA, mid, &ram) & 0x08, 0, "no retrace mid-frame");
    let line = frame / 525;
    let visible = 300 * line;
    assert_eq!(gpu.read8(0x60_13DA, visible, &ram) & 1, 0, "drawing a line");
    assert_eq!(gpu.read8(0x60_13DA, visible + line - 10, &ram) & 1, 1, "horizontal blank");
    assert_eq!(gpu.read32(0x60_13D8, 100, &ram) >> 16 & 0x08, 0x08, "the dword holds it in byte 2");
}

#[test]
fn a_write_back_cache_flush_finishes_at_once() {
    let mut gpu = Nv2a::new(MIB);
    let mut ram = vec![0; MIB];
    gpu.write32(0x10_0410, 0x0001_0003, 0, &mut ram);
    assert_eq!(gpu.read32(0x10_0410, 0, &ram), 0x3, "not busy; the other bits stay");
    assert_eq!(gpu.read32(0x00_3214, 0, &ram) & 0x10, 0x10, "the command cache is empty");
    assert_eq!(gpu.read32(0x00_2400, 0, &ram) & 0x10, 0x10, "and the runout FIFO");
}

#[test]
fn ptimer_counts_at_the_core_clock_times_the_ratio() {
    let mut gpu = Nv2a::new(MIB);
    let mut ram = vec![0; MIB];
    gpu.write32(0x9200, 1, 0, &mut ram); // numerator
    gpu.write32(0x9210, 2, 0, &mut ram); // denominator
    let at = |gpu: &mut Nv2a, ram: &[u8], now| {
        let lo = u64::from(gpu.read32(0x9400, now, ram));
        let hi = u64::from(gpu.read32(0x9410, now, ram));
        (hi << 32 | lo) >> 5
    };
    let one_second = at(&mut gpu, &ram, CPU_HZ);
    assert!((116_666_600..=116_666_700).contains(&one_second), "{one_second}");
    gpu.write32(0x9400, 0, CPU_HZ, &mut ram);
    assert!(at(&mut gpu, &ram, CPU_HZ) < 0x800_0000, "TIME_0 writes the low bits");
}

#[test]
fn vblank_drives_the_interrupt_line() {
    let mut gpu = Nv2a::new(MIB);
    let mut ram = vec![0; MIB];
    gpu.vblank();
    assert!(!gpu.irq(), "disabled");
    gpu.write32(0x60_0140, 1, 0, &mut ram); // PCRTC_INTR_EN_0
    gpu.write32(0x140, 1, 0, &mut ram); // PMC_INTR_EN_0: hardware
    assert!(gpu.irq());
    assert_eq!(gpu.read32(0x100, 0, &ram), 1 << 24, "PMC_INTR_0: PCRTC");
    gpu.write32(0x60_0100, 1, 0, &mut ram); // acknowledge
    assert!(!gpu.irq());
}

#[test]
fn the_alarm_fires_once() {
    let mut gpu = Nv2a::new(MIB);
    let mut ram = vec![0; MIB];
    gpu.write32(0x9140, 1, 0, &mut ram);
    gpu.write32(0x140, 1, 0, &mut ram);
    gpu.write32(0x9420, 1000 << 5, 0, &mut ram);
    assert!(!gpu.check_alarm(100));
    assert!(gpu.check_alarm(CPU_HZ));
    assert!(gpu.irq());
    assert!(!gpu.check_alarm(2 * CPU_HZ), "one-shot");
}

#[test]
fn pramin_is_the_chips_own_memory() {
    let mut gpu = Nv2a::new(4 * MIB);
    let mut ram = vec![0; 4 * MIB];
    gpu.write32(0x70_0010, 0xCAFE_F00D, 0, &mut ram);
    assert_eq!(gpu.read32(0x70_0010, 0, &ram), 0xCAFE_F00D);
    assert!(
        ram.iter().all(|&b| b == 0),
        "system RAM untouched (the kernel's push buffer lives there)"
    );
    gpu.write32(0x7F_FFFC, 7, 0, &mut ram);
    assert_eq!(gpu.read32(0x7F_FFFC, 0, &ram), 7, "all of its megabyte");
}

#[test]
fn scans_out_the_framebuffer() {
    let mut gpu = Nv2a::new(4 * MIB);
    let mut ram = vec![0; 4 * MIB];
    // 640x480, 32 bpp, pitch 2560, at 0x10000.
    let crtc = [(0x01, 79), (0x12, 0xDF), (0x07, 0x02), (0x13, 0x40), (0x19, 0x20), (0x28, 3)];
    for (i, v) in crtc {
        gpu.write8(0x60_13D4, i, 0, &mut ram);
        gpu.write8(0x60_13D5, v, 0, &mut ram);
    }
    gpu.write32(0x60_0800, 0x1_0000, 0, &mut ram);
    assert_eq!(gpu.mode(), Some(Mode { width: 640, height: 480, pitch: 2560, depth: 32 }));
    let px = 0x1_0000 + 2560 + 4; // (1, 1)
    ram[px..px + 4].copy_from_slice(&[0x30, 0x20, 0x10, 0]);
    let pic = gpu.picture(&ram).unwrap();
    assert_eq!(&pic.rgb[(641 * 3)..(641 * 3 + 3)], &[0x10, 0x20, 0x30]);
    assert!(pic.to_png().len() > 640 * 480 * 3);
}
