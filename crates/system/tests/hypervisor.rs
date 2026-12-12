//! The hypervisor backend runs a paged protected-mode program as the
//! interpreter does: the same RAM, POST code and registers at the end.
//! Skipped where there is no hypervisor.
#![cfg(windows)]

use xbox_cpu::{Seg, Segment, cr0, reg};
use xbox_system::{CPU_HZ, Machine, Xbox};

/// Sums 1 to 1000 into EAX, keeping the running sum at 0x8000 (through a
/// page mapped at 0x40_0000 onto physical 0x8000), posts AL, then stops.
fn console() -> Xbox {
    let mut x = Xbox::new(Machine::new(64, vec![0xFF; 0x1000], None));
    let ram = x.machine.ram_mut();
    // Page directory at 0x1000: entry 0 to the table at 0x2000 (identity,
    // the first 4 MiB), entry 1 to the table at 0x3000 (0x40_0000 →
    // 0x8000).
    ram[0x1000..0x1004].copy_from_slice(&0x2003u32.to_le_bytes());
    ram[0x1004..0x1008].copy_from_slice(&0x3003u32.to_le_bytes());
    for p in 0..1024u32 {
        let at = 0x2000 + 4 * p as usize;
        ram[at..at + 4].copy_from_slice(&((p << 12) | 3).to_le_bytes());
    }
    ram[0x3000..0x3004].copy_from_slice(&0x8003u32.to_le_bytes());
    let code = [
        0xB9, 0xE8, 0x03, 0x00, 0x00, // mov ecx, 1000
        0x31, 0xC0, // xor eax, eax
        0x01, 0xC8, // loop: add eax, ecx
        0xA3, 0x00, 0x00, 0x40, 0x00, // mov [0x400000], eax
        0x49, // dec ecx
        0x75, 0xF6, // jnz loop
        0xE6, 0x80, // out 0x80, al
        0xFA, // cli
        0xF4, // hlt
        0xEB, 0xFD, // jmp hlt
    ];
    ram[0x5000..0x5000 + code.len()].copy_from_slice(&code);
    let flat = |selector, access| Segment {
        selector,
        base: 0,
        limit: u32::MAX,
        access,
        big: true,
        usable: true,
    };
    let cpu = &mut x.cpu;
    cpu.set_cr3(0x1000);
    cpu.set_cr0(cr0::PE | cr0::PG);
    cpu.set_segment(Seg::Cs, flat(8, 0x9B));
    for seg in [Seg::Ds, Seg::Es, Seg::Ss] {
        cpu.set_segment(seg, flat(0x10, 0x93));
    }
    cpu.set_reg(reg::ESP, 0x7000);
    cpu.set_eip(0x5000);
    x
}

#[test]
fn a_paged_program_runs_as_on_the_interpreter() {
    let mut interpreted = console();
    interpreted.run(CPU_HZ / 1000).unwrap();
    let mut native = console();
    if native.set_hypervisor(true).is_err() {
        eprintln!("no hypervisor: skipped");
        return;
    }
    native.run(CPU_HZ / 1000).unwrap();
    let sum = (1..=1000u32).sum::<u32>();
    for x in [&interpreted, &native] {
        assert_eq!(x.cpu.reg(reg::EAX), sum);
        assert_eq!(&x.machine.ram()[0x8000..0x8004], &sum.to_le_bytes());
        assert_eq!(x.machine.post_codes, [sum as u8]);
        assert!(x.cpu.is_halted());
    }
    assert!(native.hypervisor_stats().unwrap().contains("ports 1"));
}
