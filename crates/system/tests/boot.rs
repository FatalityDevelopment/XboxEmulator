//! Booting images built here (never real firmware): the reset vector,
//! POST codes, PCI, the MCPX ROM hiding itself, and the PIC and PIT
//! delivering timer interrupts.

use xbox_system::cpu::{Bus, reg};
use xbox_system::{APERTURE_BASE, CPU_HZ, Machine, Xbox};

/// The flash size used by the tests.
const FLASH: usize = 256 << 10;

/// Flash with `code` at real-mode `F000:0000`-relative IP 0 of the top
/// 64 KiB (linear 0xFFFF_0000) and a reset vector jumping to it.
fn flash(code: &[&[u8]]) -> Vec<u8> {
    let mut f = vec![0xF4; FLASH]; // hlt everywhere else
    let code = code.concat();
    let start = FLASH - 0x1_0000;
    f[start..start + code.len()].copy_from_slice(&code);
    let reset: &[u8] = &[0xeb, 0x0e]; // jmp $+0x10 (IP 0xFFF0 wraps to 0x0000)
    f[FLASH - 16..FLASH - 16 + reset.len()].copy_from_slice(reset);
    f
}

fn xbox(flash: Vec<u8>, mcpx: Option<Vec<u8>>) -> Xbox {
    Xbox::new(Machine::new(64, flash, mcpx))
}

#[test]
fn boots_from_the_reset_vector_and_reads_pci() {
    let mut x = xbox(
        flash(&[
            &[0xb0, 0x11],                         // mov al, 0x11
            &[0xe6, 0x80],                         // out 0x80, al
            &[0x66, 0xb8, 0x00, 0x00, 0x00, 0x80], // mov eax, 0x80000000
            &[0xba, 0xf8, 0x0c],                   // mov dx, 0xcf8
            &[0x66, 0xef],                         // out dx, eax
            &[0xba, 0xfc, 0x0c],                   // mov dx, 0xcfc
            &[0x66, 0xed],                         // in eax, dx
            &[0x66, 0x89, 0xc3],                   // mov ebx, eax
            &[0xb0, 0x22],                         // mov al, 0x22
            &[0xe6, 0x80],                         // out 0x80, al
            &[0xf4],                               // hlt
        ]),
        None,
    );
    x.run(1000).unwrap();
    assert!(x.cpu.is_halted());
    assert_eq!(x.machine.post_codes, [0x11, 0x22]);
    assert_eq!(x.cpu.reg(reg::EBX), 0x02A5_10DE, "the nForce host bridge");
}

#[test]
fn the_mcpx_rom_hides_itself() {
    let mut mcpx = vec![0xF4; 512];
    let code: &[&[u8]] = &[
        &[0x66, 0xb8, 0x80, 0x08, 0x00, 0x80], // mov eax, 0x80000880
        &[0xba, 0xf8, 0x0c],                   // mov dx, 0xcf8
        &[0x66, 0xef],                         // out dx, eax
        &[0xb2, 0xfc],                         // mov dl, 0xfc
        &[0xb0, 0x02],                         // mov al, 2
        &[0xee],                               // out dx, al
    ];
    let code = code.concat();
    assert_eq!(code.len(), 0x10);
    mcpx[..0x10].copy_from_slice(&code);
    mcpx[0x10..0x12].copy_from_slice(&[0xb3, 0xaa]); // mov bl, 0xaa (never runs)
    mcpx[0x1F0..0x1F3].copy_from_slice(&[0xe9, 0x0d, 0xfe]); // jmp $-0x1f0
    let mut f = flash(&[]);
    // The same address in flash, reached once the ROM is gone.
    f[FLASH - 0x200 + 0x10..FLASH - 0x200 + 0x12].copy_from_slice(&[0xb3, 0x55]); // mov bl, 0x55
    let mut x = xbox(f, Some(mcpx));
    assert!(x.machine.mcpx_visible());
    x.run(100).unwrap();
    assert!(!x.machine.mcpx_visible());
    assert_eq!(x.cpu.reg(reg::EBX) & 0xFF, 0x55);
}

#[test]
fn the_pit_interrupts_through_the_pic() {
    let mut x = xbox(
        flash(&[
            &[0xb0, 0x11], // mov al, 0x11
            &[0xe6, 0x20], // out 0x20, al
            &[0xb0, 0x08], // mov al, 0x08
            &[0xe6, 0x21], // out 0x21, al
            &[0xb0, 0x04], // mov al, 0x04
            &[0xe6, 0x21], // out 0x21, al
            &[0xb0, 0x01], // mov al, 0x01
            &[0xe6, 0x21], // out 0x21, al
            &[0xb0, 0xfe], // mov al, 0xfe
            &[0xe6, 0x21], // out 0x21, al
            &[0xb0, 0x34], // mov al, 0x34
            &[0xe6, 0x43], // out 0x43, al
            &[0xb0, 0x65], // mov al, 0x65
            &[0xe6, 0x40], // out 0x40, al
            &[0xb0, 0x04], // mov al, 0x04
            &[0xe6, 0x40], // out 0x40, al
            &[0xfb],       // sti
            &[0xf4],       // hlt
            &[0xeb, 0xfd], // jmp $-1
        ]),
        None,
    );
    // The IRQ 0 handler, as a loader would place it: count, EOI, return.
    let handler: &[&[u8]] = &[
        &[0xff, 0x06, 0x00, 0x06], // inc word ptr [0x600]
        &[0xb0, 0x20],             // mov al, 0x20
        &[0xe6, 0x20],             // out 0x20, al
        &[0xcf],                   // iret
    ];
    let handler = handler.concat();
    let ram = x.machine.ram_mut();
    ram[0x500..0x500 + handler.len()].copy_from_slice(&handler);
    ram[0x20..0x24].copy_from_slice(&[0x00, 0x05, 0x00, 0x00]); // vector 8 -> 0000:0500
    x.run(CPU_HZ / 100).unwrap(); // 10 ms
    let ticks = u16::from_le_bytes([x.machine.ram()[0x600], x.machine.ram()[0x601]]);
    assert!((9..=10).contains(&ticks), "{ticks} timer interrupts in 10 ms at 1 kHz");
}

#[test]
fn the_memory_map() {
    let mut m = Machine::new(64, vec![0x5A; FLASH], None);
    m.write32(0x100, 0x1234_5678);
    assert_eq!(m.read32(APERTURE_BASE + 0x100), 0x1234_5678, "the NV2A aperture mirrors RAM");
    assert_eq!(m.read8(0xFF00_0000), 0x5A, "flash is mirrored over 16 MiB");
    assert_eq!(m.read8(0xFFFF_FFFF), 0x5A);
    assert_eq!(m.read32(0xFD00_0000), 0x02A0_00A3, "the NV2A's chip ID");
    m.write32(0xFE80_202C, 0x55AA);
    assert_eq!(m.read32(0xFE80_202C), 0x55AA, "the APU's registers");
    assert_eq!(m.read32(0xFE82_0010), 0x80, "its voice processor's FIFO is free");
    m.write32(0xFEC0_012C, 2);
    assert_eq!(m.read32(0xFEC0_0130) & 0x100, 0x100, "the AC'97 codec comes up");
    assert_eq!(m.read32(0xFEF0_0000), 0, "the NIC: not modelled yet");
    assert_eq!(m.unhandled.memory, 4);
    assert_eq!(m.unhandled.first.first(), Some(&(false, 0xFEF0_0000)));
}

#[test]
fn the_nv2a_registers_follow_its_bar0() {
    let mut m = Machine::new(64, vec![0; FLASH], None);
    // The MCPX's init table moves them to 0x0F000000 for a while.
    m.io_write32(0xCF8, 0x8001_0010); // bus 1, device 0 (NV2A), BAR0
    m.io_write32(0xCFC, 0x0F00_0000);
    m.io_write32(0xCF8, 0x8001_0010);
    assert_eq!(m.io_read32(0xCFC), 0x0F00_0000);
    assert_eq!(m.read32(0x0F00_0000), 0x02A0_00A3, "the chip ID at the new base");
    assert_eq!(m.read32(0xFD00_0000), 0, "nothing at the old one");
    m.io_write32(0xCF8, 0x8001_0010);
    m.io_write32(0xCFC, 0xFD00_0000);
    assert_eq!(m.read32(0xFD00_0000), 0x02A0_00A3, "and back");
}

#[test]
fn unhandled_accesses_are_listed_once_per_port_and_page() {
    let mut m = Machine::new(64, vec![0; FLASH], None);
    for a in [0xFEF0_0000, 0xFEF0_0004, 0xFEF0_1000, 0xFEF0_0008] {
        m.read32(a);
    }
    m.io_read8(0x2E);
    m.io_read8(0x2E);
    assert_eq!(m.unhandled.first, [(false, 0xFEF0_0000), (false, 0xFEF0_1000), (true, 0x2E)]);
}

#[test]
fn smbus_reads_the_smc_and_the_acpi_timer_counts() {
    let mut x = xbox(
        flash(&[
            &[0xba, 0x04, 0xc0], // mov dx, 0xc004
            &[0xb0, 0x21],       // mov al, 0x21
            &[0xee],             // out dx, al
            &[0xb2, 0x08],       // mov dl, 0x08
            &[0xb0, 0x01],       // mov al, 0x01
            &[0xee],             // out dx, al
            &[0xb2, 0x02],       // mov dl, 0x02
            &[0xb0, 0x0a],       // mov al, 0x0a
            &[0xee],             // out dx, al
            &[0xb2, 0x00],       // mov dl, 0x00
            &[0xec],             // in al, dx
            &[0x88, 0xc3],       // mov bl, al
            &[0xb2, 0x06],       // mov dl, 0x06
            &[0xec],             // in al, dx
            &[0x88, 0xc7],       // mov bh, al
            &[0xba, 0x08, 0x80], // mov dx, 0x8008
            &[0x66, 0xed],       // in eax, dx
            &[0x66, 0x89, 0xc6], // mov esi, eax
            &[0xb9, 0x60, 0xea], // mov cx, 60000
            &[0xe2, 0xfe],       // loop $
            &[0x66, 0xed],       // in eax, dx
            &[0x66, 0x89, 0xc7], // mov edi, eax
            &[0xf4],             // hlt
        ]),
        None,
    );
    x.run(100_000).unwrap();
    assert!(x.cpu.is_halted());
    assert_eq!(x.cpu.reg(reg::EBX) & 0xFFFF, u32::from(b'P') << 8 | 0x10, "done, then 'P'");
    let elapsed = x.cpu.reg(reg::EDI) - x.cpu.reg(reg::ESI);
    // 16-bit code: LOOP counts CX.
    assert!((270..=282).contains(&elapsed), "{elapsed} ACPI ticks in 60 000 cycles");
}

#[test]
fn the_smc_resets_the_console() {
    let mut x = xbox(
        flash(&[
            &[0xb0, 0x11],       // mov al, 0x11
            &[0xe6, 0x80],       // out 0x80, al
            &[0xba, 0x04, 0xc0], // mov dx, 0xc004
            &[0xb0, 0x20],       // mov al, 0x20
            &[0xee],             // out dx, al
            &[0xb2, 0x08],       // mov dl, 0x08
            &[0xb0, 0x02],       // mov al, 0x02
            &[0xee],             // out dx, al
            &[0xb2, 0x06],       // mov dl, 0x06
            &[0xb0, 0x01],       // mov al, 0x01
            &[0xee],             // out dx, al
            &[0xb2, 0x02],       // mov dl, 0x02
            &[0xb0, 0x0a],       // mov al, 0x0a
            &[0xee],             // out dx, al
            &[0xf4],             // hlt
        ]),
        None,
    );
    x.run(60).unwrap();
    assert!(x.machine.post_codes.len() >= 2, "the program ran again after the reset");
    assert!(!x.cpu.is_halted());
}

#[test]
fn rep_insw_reads_identify_data() {
    let mut x = Xbox::new(
        Machine::new(
            64,
            flash(&[
                &[0xba, 0xf6, 0x01], // mov dx, 0x1f6
                &[0xb0, 0xa0],       // mov al, 0xa0
                &[0xee],             // out dx, al
                &[0xb2, 0xf7],       // mov dl, 0xf7
                &[0xb0, 0xec],       // mov al, 0xec
                &[0xee],             // out dx, al
                &[0xb2, 0xf0],       // mov dl, 0xf0
                &[0xbf, 0x00, 0x06], // mov di, 0x600
                &[0xb9, 0x00, 0x01], // mov cx, 256
                &[0xfc],             // cld
                &[0xf3, 0x6d],       // rep insw
                &[0xf4],             // hlt
            ]),
            None,
        )
        .with_disk(Box::new(xbox_system::disk::MemoryDisk::new(1000))),
    );
    x.run(2000).unwrap();
    assert!(x.cpu.is_halted());
    let w60 = u16::from_le_bytes([x.machine.ram()[0x600 + 120], x.machine.ram()[0x600 + 121]]);
    assert_eq!(w60, 1000, "IDENTIFY word 60: the sector count");
}

#[test]
fn vblank_raises_irq_3() {
    let mut x = xbox(flash(&[]), None);
    x.machine.write32(0xFD60_0140, 1); // PCRTC_INTR_EN_0
    x.machine.write32(0xFD00_0140, 1); // PMC_INTR_EN_0
    x.run(CPU_HZ / 50).unwrap(); // 20 ms: at least one vblank
    assert_ne!(x.machine.io_read8(0x20) & 0x08, 0, "IRQ 3 requested at the master PIC");
}
