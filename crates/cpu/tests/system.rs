//! Modes, paging, system registers, CPUID, MSRs, ports and interrupts.

mod common;
use common::*;
use xbox_cpu::{DescriptorTable, Seg, cr0, cr4, eflags, reg, vector};

#[test]
fn starts_at_the_reset_vector() {
    let cpu = xbox_cpu::Cpu::new();
    let cs = cpu.segment(Seg::Cs);
    assert_eq!(cs.base.wrapping_add(cpu.eip()), 0xFFFF_FFF0);
    assert_eq!(cpu.cr0() & cr0::PE, 0);
    assert_eq!(cpu.eflags(), eflags::FIXED);
}

#[test]
fn switches_from_real_to_protected_mode() {
    // 16-bit code at CODE switches; 32-bit code follows at CODE + 0x20.
    let (mut cpu, mut bus) = real(&[
        &[0x0f, 0x01, 0x16, 0x00, 0x09], // lgdt [0x900]
        &[0x0f, 0x20, 0xc0],             // mov eax, cr0
        &[0x0c, 0x01],                   // or al, 1
        &[0x0f, 0x22, 0xc0],             // mov cr0, eax
        &[0xea, 0x20, 0x10, 0x08, 0x00], // ljmp 0x8, 0x1020
    ]);
    bus.load(
        CODE + 0x20,
        &assemble(&[
            &[0x66, 0xb8, 0x10, 0x00],       // mov ax, 0x10
            &[0x66, 0x8e, 0xd8],             // mov ds, ax
            &[0x66, 0x8e, 0xd0],             // mov ss, ax
            &[0xa1, 0x00, 0x80, 0x00, 0x00], // mov eax, dword ptr [0x8000]
        ]),
    );
    for (i, d) in [0u64, 0x00CF_9A00_0000_FFFF, 0x00CF_9200_0000_FFFF].iter().enumerate() {
        bus.set_qword(GDT + 8 * i as u32, *d);
    }
    bus.load(0x900, &23u16.to_le_bytes());
    bus.set_dword(0x902, GDT);
    bus.set_dword(DATA, 0x1234_5678);
    run(&mut cpu, &mut bus, 9);
    assert_eq!(cpu.cr0() & cr0::PE, cr0::PE);
    assert!(cpu.segment(Seg::Cs).big, "32-bit code segment");
    assert_eq!(cpu.reg(reg::EAX), 0x1234_5678);
    assert_eq!(bus.byte(GDT + 8 + 5) & 1, 1, "loading CS set the accessed bit");
    assert_eq!(bus.byte(GDT + 16 + 5) & 1, 1, "loading DS set the accessed bit");
}

#[test]
fn segment_limits_are_checked() {
    let (mut cpu, mut bus) = pm(&[
        &[0x66, 0xb8, 0x28, 0x00],             // mov ax, 0x28
        &[0x66, 0x8e, 0xc0],                   // mov es, ax
        &[0x26, 0xa1, 0xfc, 0x0f, 0x00, 0x00], // mov eax, dword ptr es:[0xffc]
        &[0x26, 0xa1, 0xfd, 0x0f, 0x00, 0x00], // mov eax, dword ptr es:[0xffd]
    ]);
    bus.set_gate(vector::GP, 0x3000, false);
    run(&mut cpu, &mut bus, 4);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(bus.dword(STACK - 12), CODE + 4 + 3 + 6, "the second load faults");
}

#[test]
fn null_data_segments_fault_on_use() {
    let (mut cpu, mut bus) = pm(&[
        &[0x31, 0xc0],                         // xor eax, eax
        &[0x66, 0x8e, 0xc0],                   // mov es, ax
        &[0x26, 0xa1, 0x00, 0x00, 0x00, 0x00], // mov eax, dword ptr es:[0]
    ]);
    bus.set_gate(vector::GP, 0x3000, false);
    run(&mut cpu, &mut bus, 3);
    assert_eq!(bus.dword(STACK - 12), CODE + 2 + 3);
}

/// Page tables at 1 MiB: linear 0–4 MiB identity-mapped by a 4 MiB page,
/// linear 4–8 MiB by a page table whose first page is physical DATA.
fn paged(program: &[&[u8]]) -> (xbox_cpu::Cpu, TestBus) {
    const DIR: u32 = 0x10_0000;
    const TABLE: u32 = 0x10_1000;
    let (mut cpu, mut bus) = pm(program);
    bus.set_dword(DIR, 0x83); // 4 MiB, writable, present
    bus.set_dword(DIR + 4, TABLE | 0x03);
    bus.set_dword(TABLE, DATA | 0x03);
    bus.set_dword(TABLE + 4, (DATA + 0x1000) | 0x01); // read-only
    cpu.set_cr4(cr4::PSE);
    cpu.set_cr3(DIR);
    cpu.set_cr0(cr0::PE | cr0::PG);
    (cpu, bus)
}

#[test]
fn paging_translates_and_sets_accessed_and_dirty() {
    let (mut cpu, mut bus) = paged(&[
        &[0xa1, 0x10, 0x00, 0x40, 0x00], // mov eax, dword ptr [0x400010]
        &[0x89, 0x1d, 0x20, 0x00, 0x40, 0x00], // mov dword ptr [0x400020], ebx
    ]);
    bus.set_dword(DATA + 0x10, 0xCAFE);
    cpu.set_reg(reg::EBX, 0xBEEF);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.reg(reg::EAX), 0xCAFE);
    assert_eq!(bus.dword(DATA + 0x20), 0xBEEF);
    assert_eq!(bus.dword(0x10_1000) & 0x60, 0x60, "PTE accessed and dirty");
    assert_eq!(bus.dword(0x10_0004) & 0x20, 0x20, "PDE accessed");
    assert_eq!(bus.dword(0x10_0000) & 0x20, 0x20, "the 4 MiB page holding the code");
}

#[test]
fn page_faults_report_cr2_and_an_error_code_and_restart() {
    let (mut cpu, mut bus) = paged(&[
        &[0xa1, 0x04, 0x00, 0x80, 0x00], // mov eax, dword ptr [0x800004]
    ]);
    bus.set_gate(vector::PF, 0x3000, false);
    cpu.set_reg(reg::EAX, 99);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(cpu.cr2(), 0x80_0004);
    assert_eq!(bus.dword(STACK - 16), 0, "read, not present, supervisor");
    assert_eq!(bus.dword(STACK - 12), CODE);
    assert_eq!(cpu.reg(reg::EAX), 99);
}

#[test]
fn write_protect_applies_to_ring0() {
    let program: &[&[u8]] = &[
        &[0xc7, 0x05, 0x00, 0x10, 0x40, 0x00, 0x01, 0x00, 0x00, 0x00], // mov dword ptr [0x401000], 1
    ];
    let (mut cpu, mut bus) = paged(program);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(bus.dword(DATA + 0x1000), 1, "without WP ring 0 writes read-only pages");

    let (mut cpu, mut bus) = paged(program);
    cpu.set_cr0(cr0::PE | cr0::PG | cr0::WP);
    bus.set_gate(vector::PF, 0x3000, false);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(bus.dword(STACK - 16), 3, "write to a present page");
    assert_eq!(bus.dword(DATA + 0x1000), 0);
}

#[test]
fn the_tlb_keeps_stale_entries_until_invlpg() {
    let (mut cpu, mut bus) = paged(&[
        &[0xa1, 0x00, 0x00, 0x40, 0x00], // mov eax, dword ptr [0x400000]
        &[0x8b, 0x1d, 0x00, 0x00, 0x40, 0x00], // mov ebx, dword ptr [0x400000]
        &[0x0f, 0x01, 0x39],             // invlpg [ecx]
        &[0x8b, 0x15, 0x00, 0x00, 0x40, 0x00], // mov edx, dword ptr [0x400000]
    ]);
    bus.set_dword(DATA, 1);
    bus.set_dword(DATA + 0x2000, 2);
    cpu.set_reg(reg::ECX, 0x40_0000);
    run(&mut cpu, &mut bus, 1);
    bus.set_dword(0x10_1000, (DATA + 0x2000) | 0x03);
    run(&mut cpu, &mut bus, 3);
    assert_eq!((cpu.reg(reg::EAX), cpu.reg(reg::EBX), cpu.reg(reg::EDX)), (1, 1, 2));
}

#[test]
fn control_register_moves() {
    let (cpu, _) = pm_exec(
        &[
            &[0x0f, 0x20, 0xc0],             // mov eax, cr0
            &[0x0d, 0x00, 0x00, 0x01, 0x00], // or eax, 0x10000
            &[0x0f, 0x22, 0xc0],             // mov cr0, eax
            &[0xbb, 0x90, 0x00, 0x00, 0x00], // mov ebx, 0x90
            &[0x0f, 0x22, 0xe3],             // mov cr4, ebx
            &[0x0f, 0x20, 0xe1],             // mov ecx, cr4
        ],
        |_, _| {},
    );
    assert_ne!(cpu.cr0() & cr0::WP, 0);
    assert_ne!(cpu.cr0() & cr0::ET, 0, "ET is hardwired");
    assert_eq!(cpu.reg(reg::ECX), cr4::PSE | cr4::PGE);
}

#[test]
fn descriptor_table_registers_round_trip() {
    let (cpu, bus) = pm_exec(
        &[
            &[0x0f, 0x01, 0x1d, 0x00, 0x80, 0x00, 0x00], // lidt [0x8000]
            &[0x0f, 0x01, 0x0d, 0x10, 0x80, 0x00, 0x00], // sidt [0x8010]
            &[0x0f, 0x01, 0x05, 0x20, 0x80, 0x00, 0x00], // sgdt [0x8020]
        ],
        |_, bus| {
            bus.load(DATA, &0x7FFu16.to_le_bytes());
            bus.set_dword(DATA + 2, 0x0003_0000);
        },
    );
    assert_eq!(cpu.idtr(), DescriptorTable { base: 0x3_0000, limit: 0x7FF });
    assert_eq!(bus.word(DATA + 0x10), 0x7FF);
    assert_eq!(bus.dword(DATA + 0x12), 0x3_0000);
    assert_eq!(bus.dword(DATA + 0x22), GDT);
}

#[test]
fn cpuid_reports_a_pentium_iii_with_sse() {
    let (cpu, _) = pm_exec(
        &[
            &[0x31, 0xc0],                   // xor eax, eax
            &[0x0f, 0xa2],                   // cpuid
            &[0x89, 0xde],                   // mov esi, ebx
            &[0xb8, 0x01, 0x00, 0x00, 0x00], // mov eax, 1
            &[0x0f, 0xa2],                   // cpuid
        ],
        |_, _| {},
    );
    assert_eq!(&cpu.reg(reg::ESI).to_le_bytes(), b"Genu");
    assert_eq!(cpu.reg(reg::EAX) >> 8 & 0xF, 6, "family 6");
    assert_ne!(cpu.reg(reg::EDX) & (1 << 25), 0, "SSE");
    assert_eq!(cpu.reg(reg::EDX) & (1 << 26), 0, "no SSE2");
}

#[test]
fn msrs_and_the_time_stamp_counter() {
    let (mut cpu, mut bus) = pm(&[
        &[0x0f, 0x31],                   // rdtsc
        &[0x89, 0xc6],                   // mov esi, eax
        &[0x0f, 0x31],                   // rdtsc
        &[0xb9, 0x77, 0x02, 0x00, 0x00], // mov ecx, 0x277
        &[0xb8, 0x06, 0x06, 0x06, 0x06], // mov eax, 0x06060606
        &[0x31, 0xd2],                   // xor edx, edx
        &[0x0f, 0x30],                   // wrmsr
        &[0x31, 0xc0],                   // xor eax, eax
        &[0x0f, 0x32],                   // rdmsr
        &[0xb9, 0x45, 0x23, 0x01, 0x00], // mov ecx, 0x12345
        &[0x0f, 0x32],                   // rdmsr
    ]);
    bus.set_gate(vector::GP, 0x3000, false);
    run(&mut cpu, &mut bus, 3);
    assert!(cpu.reg(reg::EAX) > cpu.reg(reg::ESI), "the TSC counts up");
    run(&mut cpu, &mut bus, 6);
    assert_eq!(cpu.reg(reg::EAX), 0x0606_0606, "PAT reads back");
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.eip(), 0x3000, "an MSR the Pentium III lacks raises #GP");
}

#[test]
fn port_io() {
    let (cpu, bus) = pm_exec(
        &[
            &[0xb0, 0x55],             // mov al, 0x55
            &[0xe6, 0x80],             // out 0x80, al
            &[0x66, 0xba, 0x00, 0xc0], // mov dx, 0xc000
            &[0x66, 0xed],             // in ax, dx
            &[0xef],                   // out dx, eax
        ],
        |_, bus| {
            bus.port_values.insert(0xC000, 0xABCD);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0xABCD);
    assert_eq!(bus.port_writes, [(0x80, 0x55), (0xC000, 0xABCD)]);
}

#[test]
fn hlt_waits_for_an_interrupt() {
    let (mut cpu, mut bus) = pm(&[
        &[0xfb],                         // sti
        &[0xf4],                         // hlt
        &[0xbb, 0x01, 0x00, 0x00, 0x00], // mov ebx, 1
    ]);
    bus.set_gate(0x40, 0x3000, false);
    bus.load(
        0x3000,
        &assemble(&[
            &[0xb8, 0x07, 0x00, 0x00, 0x00], // mov eax, 7
            &[0xcf],                         // iretd
        ]),
    );
    assert_eq!(cpu.run(&mut bus, 100), Ok(2), "stops once halted");
    assert!(cpu.is_halted());
    bus.irq = Some(0x40);
    run(&mut cpu, &mut bus, 4);
    assert!(!cpu.is_halted());
    assert_eq!((cpu.reg(reg::EAX), cpu.reg(reg::EBX)), (7, 1));
}

#[test]
fn sti_holds_interrupts_off_for_one_instruction() {
    let (mut cpu, mut bus) = pm(&[
        &[0xfb], // sti
        &[0x90], // nop
        &[0x90], // nop
    ]);
    bus.set_gate(0x40, 0x3000, false);
    bus.irq = Some(0x40);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.eip(), CODE + 2, "the instruction after STI runs first");
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(bus.dword(STACK - 12), CODE + 2);
}

#[test]
fn lock_needs_a_memory_destination() {
    let (mut cpu, mut bus) = pm(&[
        &[0xf0, 0x83, 0x00, 0x01], // lock add dword ptr [eax], 1
        &[0xf0, 0x90],             // lock nop
    ]);
    bus.set_gate(vector::UD, 0x3000, false);
    cpu.set_reg(reg::EAX, DATA);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(bus.dword(DATA), 1);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(bus.dword(STACK - 12), CODE + 4);
}

#[test]
fn privileged_instructions_fault_outside_ring_0() {
    let (mut cpu, mut bus) = pm(&[
        &[0xf4], // hlt
    ]);
    bus.set_gate(vector::GP, 0x3000, false);
    // Ring 3 can only be entered through an IRET to an outer ring, which is
    // not implemented; set the state directly.
    let mut cs = *cpu.segment(Seg::Cs);
    cs.selector |= 3;
    cs.access |= 0x60;
    cpu.set_segment(Seg::Cs, cs);
    assert_eq!(cpu.cpl(), 3);
    assert!(cpu.step(&mut bus).is_err(), "delivering to ring 0 from ring 3 is unimplemented");
    assert_eq!(cpu.eip(), CODE);
}

#[test]
fn code_that_patches_its_next_instruction_runs_the_patch() {
    let (mut cpu, mut bus) = pm(&[
        // The next instruction becomes 0x40, inc eax.
        &[0xc6, 0x05, 0x07, 0x10, 0x00, 0x00, 0x40], // mov byte ptr [0x1007], 0x40
        &[0x41],                                     // inc ecx, until patched
    ]);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.reg(reg::EAX), 1, "the patched byte ran");
    assert_eq!(cpu.reg(reg::ECX), 0);
}

#[test]
fn a_new_page_directory_remaps_the_running_code() {
    // Code at linear 0x400000: "mov cr3, ebx", then at 0x400003 "inc ecx"
    // through the first directory, "inc eax" through the second.
    const DIR2: u32 = 0x10_3000;
    const TABLE2: u32 = 0x10_2000;
    let (mut cpu, mut bus) = paged(&[]);
    bus.load(DATA, &[0x0f, 0x22, 0xdb, 0x41]); // mov cr3, ebx; inc ecx
    bus.load(DATA + 0x2003, &[0x40]); // inc eax
    bus.set_dword(DIR2, 0x83);
    bus.set_dword(DIR2 + 4, TABLE2 | 0x03);
    bus.set_dword(TABLE2, (DATA + 0x2000) | 0x03);
    cpu.set_eip(0x40_0000);
    cpu.set_reg(reg::EBX, DIR2);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.reg(reg::EAX), 1, "fetched through the new mapping");
    assert_eq!(cpu.reg(reg::ECX), 0);
}

#[test]
fn a_far_jump_to_another_code_base_fetches_from_it() {
    // CS base 0 → 0x800, landing at offset 0x1005: inside the old base's
    // run of offsets 0x1000–0x1FFF, but linear 0x1805.
    let (mut cpu, mut bus) = real(&[
        // jmp 0x80:0x1005 (16-bit)
        &[0xea, 0x05, 0x10, 0x80, 0x00],
        // inc cx; inc cx, at offset 0x1005 of the old base
        &[0x41, 0x41],
    ]);
    bus.load(0x1805, &[0x40, 0x40]); // inc ax; inc ax
    run(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.reg(reg::EAX) & 0xFFFF, 2);
    assert_eq!(cpu.reg(reg::ECX) & 0xFFFF, 0);
}
