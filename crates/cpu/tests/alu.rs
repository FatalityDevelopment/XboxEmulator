//! Arithmetic and logic: results and every flag at each size.

mod common;
use common::*;
use xbox_cpu::{eflags, reg, vector};

const ARITH: u32 = eflags::ARITH;

fn flags(cpu: &xbox_cpu::Cpu) -> u32 {
    cpu.eflags() & ARITH
}

#[test]
fn add_sets_carry_zero_and_parity() {
    let (cpu, _) = pm_exec(
        &[
            &[0x01, 0xd8], // add eax, ebx
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0xFFFF_FFFF);
            cpu.set_reg(reg::EBX, 1);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0);
    assert_eq!(flags(&cpu), eflags::CF | eflags::ZF | eflags::PF | eflags::AF);
}

#[test]
fn add_byte_overflows_into_the_sign() {
    let (cpu, _) = pm_exec(
        &[
            &[0x04, 0x01], // add al, 1
        ],
        |cpu, _| cpu.set_reg(reg::EAX, 0x1234_567F),
    );
    assert_eq!(cpu.reg(reg::EAX), 0x1234_5680);
    assert_eq!(flags(&cpu), eflags::OF | eflags::SF | eflags::AF);
}

#[test]
fn word_ops_keep_the_high_half() {
    let (cpu, _) = pm_exec(
        &[
            &[0x66, 0x83, 0xe8, 0x01], // sub ax, 1
        ],
        |cpu, _| cpu.set_reg(reg::EAX, 0xABCD_0000),
    );
    assert_eq!(cpu.reg(reg::EAX), 0xABCD_FFFF);
    assert_eq!(flags(&cpu), eflags::CF | eflags::SF | eflags::AF | eflags::PF);
}

#[test]
fn high_byte_registers() {
    let (cpu, _) = pm_exec(
        &[
            &[0xb4, 0x12], // mov ah, 0x12
            &[0x00, 0xfc], // add ah, bh
            &[0x88, 0xe5], // mov ch, ah
        ],
        |cpu, _| cpu.set_reg(reg::EBX, 0x0000_0100),
    );
    assert_eq!(cpu.reg(reg::EAX), 0x1300);
    assert_eq!(cpu.reg(reg::ECX), 0x1300);
}

#[test]
fn adc_and_sbb_chain_a_64_bit_add_and_subtract() {
    let (cpu, _) = pm_exec(
        &[
            &[0x01, 0xc8], // add eax, ecx
            &[0x11, 0xda], // adc edx, ebx
            &[0x29, 0xc8], // sub eax, ecx
            &[0x19, 0xda], // sbb edx, ebx
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0xFFFF_FFFF);
            cpu.set_reg(reg::EDX, 1);
            cpu.set_reg(reg::ECX, 2);
            cpu.set_reg(reg::EBX, 0x10);
        },
    );
    assert_eq!((cpu.reg(reg::EDX), cpu.reg(reg::EAX)), (1, 0xFFFF_FFFF));
    assert_eq!(flags(&cpu) & eflags::CF, 0);
}

#[test]
fn adc_with_carry_in_carries_out_on_equal() {
    let (cpu, _) = pm_exec(
        &[
            &[0xf9],       // stc
            &[0x14, 0xff], // adc al, 0xff
        ],
        |_, _| {},
    );
    assert_eq!(cpu.reg(reg::EAX) & 0xFF, 0);
    assert_eq!(flags(&cpu), eflags::CF | eflags::ZF | eflags::PF | eflags::AF);
}

#[test]
fn cmp_signed_and_unsigned_conditions() {
    let (cpu, _) = pm_exec(
        &[
            &[0x39, 0xd8],       // cmp eax, ebx
            &[0x0f, 0x92, 0xc1], // setb cl
            &[0x0f, 0x9c, 0xc5], // setl ch
            &[0x0f, 0x9f, 0xc2], // setg dl
            &[0x0f, 0x97, 0xc6], // seta dh
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0xFFFF_FFFF);
            cpu.set_reg(reg::EBX, 1);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0xFFFF_FFFF, "cmp writes nothing");
    assert_eq!(cpu.reg(reg::ECX) & 0xFFFF, 0x0100, "not below, less");
    assert_eq!(cpu.reg(reg::EDX) & 0xFFFF, 0x0100, "not greater, above");
}

#[test]
fn logic_clears_carry_and_overflow() {
    let (cpu, _) = pm_exec(
        &[
            &[0xf9],                         // stc
            &[0x25, 0x00, 0x00, 0x00, 0x80], // and eax, 0x80000000
        ],
        |cpu, _| cpu.set_reg(reg::EAX, 0xF000_0000),
    );
    assert_eq!(cpu.reg(reg::EAX), 0x8000_0000);
    assert_eq!(flags(&cpu), eflags::SF | eflags::PF);
}

#[test]
fn inc_and_dec_keep_carry() {
    let (cpu, _) = pm_exec(
        &[
            &[0xf9], // stc
            &[0x40], // inc eax
            &[0x4b], // dec ebx
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0x7FFF_FFFF);
            cpu.set_reg(reg::EBX, 0);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0x8000_0000);
    assert_eq!(cpu.reg(reg::EBX), 0xFFFF_FFFF);
    assert_eq!(flags(&cpu), eflags::CF | eflags::SF | eflags::AF | eflags::PF);
}

#[test]
fn neg_sets_carry_unless_zero() {
    let (cpu, _) = pm_exec(
        &[
            &[0xf7, 0xd8],       // neg eax
            &[0x0f, 0x92, 0xc3], // setc bl
            &[0xf7, 0xd9],       // neg ecx
            &[0x0f, 0x92, 0xc7], // setc bh
        ],
        |cpu, _| cpu.set_reg(reg::EAX, 5),
    );
    assert_eq!(cpu.reg(reg::EAX), (-5i32) as u32);
    assert_eq!(cpu.reg(reg::EBX) & 0xFFFF, 0x0001);
}

#[test]
fn memory_operands_read_modify_write() {
    let (_, bus) = pm_exec(
        &[
            &[0x83, 0x44, 0x8b, 0x08, 0x10], // add dword ptr [ebx + 4*ecx + 8], 0x10
            &[0x80, 0x33, 0xff],             // xor byte ptr [ebx], 0xff
            &[0x66, 0xf7, 0x53, 0x02],       // not word ptr [ebx + 2]
        ],
        |cpu, bus| {
            cpu.set_reg(reg::EBX, DATA);
            cpu.set_reg(reg::ECX, 2);
            bus.set_dword(DATA + 16, 0x100);
            bus.set_dword(DATA, 0x0000_000F);
        },
    );
    assert_eq!(bus.dword(DATA + 16), 0x110);
    assert_eq!(bus.dword(DATA), 0xFFFF_00F0);
}

#[test]
fn mul_widens_and_flags_the_high_half() {
    let (cpu, _) = pm_exec(
        &[
            &[0xf7, 0xe3], // mul ebx
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0x8000_0000);
            cpu.set_reg(reg::EBX, 4);
        },
    );
    assert_eq!((cpu.reg(reg::EDX), cpu.reg(reg::EAX)), (2, 0));
    assert_eq!(flags(&cpu) & (eflags::CF | eflags::OF), eflags::CF | eflags::OF);
}

#[test]
fn byte_mul_writes_ax() {
    let (cpu, _) = pm_exec(
        &[
            &[0xf6, 0xe3], // mul bl
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0xFFFF_0010);
            cpu.set_reg(reg::EBX, 0x10);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0xFFFF_0100);
}

#[test]
fn imul_forms() {
    let (cpu, _) = pm_exec(
        &[
            &[0xf7, 0xe9],       // imul ecx
            &[0x6b, 0xde, 0xfd], // imul ebx, esi, -3
            &[0x0f, 0xaf, 0xfb], // imul edi, ebx
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, (-4i32) as u32);
            cpu.set_reg(reg::ECX, 5);
            cpu.set_reg(reg::ESI, 7);
            cpu.set_reg(reg::EDI, 0x4000_0000);
        },
    );
    assert_eq!((cpu.reg(reg::EDX), cpu.reg(reg::EAX)), (0xFFFF_FFFF, (-20i32) as u32));
    assert_eq!(cpu.reg(reg::EBX), (-21i32) as u32);
    assert_eq!(cpu.reg(reg::EDI), 0xC000_0000);
    assert_eq!(flags(&cpu) & eflags::OF, eflags::OF, "-21 * 2^30 overflows");
}

#[test]
fn div_and_idiv() {
    let (cpu, _) = pm_exec(
        &[
            &[0xf7, 0xf1],                   // div ecx
            &[0x89, 0xc6],                   // mov esi, eax
            &[0x89, 0xd7],                   // mov edi, edx
            &[0xb8, 0xf9, 0xff, 0xff, 0xff], // mov eax, -7
            &[0x99],                         // cdq
            &[0xf7, 0xf9],                   // idiv ecx
        ],
        |cpu, _| {
            cpu.set_reg(reg::EDX, 1);
            cpu.set_reg(reg::EAX, 5);
            cpu.set_reg(reg::ECX, 2);
        },
    );
    assert_eq!((cpu.reg(reg::ESI), cpu.reg(reg::EDI)), (0x8000_0002, 1));
    assert_eq!((cpu.reg(reg::EAX), cpu.reg(reg::EDX)), ((-3i32) as u32, (-1i32) as u32));
}

/// Runs one instruction that should fault, with a handler for `vector` at
/// 0x3000; returns the CPU after delivery.
fn faults(program: &[&[u8]], vector: u8, setup: impl FnOnce(&mut xbox_cpu::Cpu)) -> xbox_cpu::Cpu {
    let (mut cpu, mut bus) = pm(program);
    bus.set_gate(vector, 0x3000, false);
    setup(&mut cpu);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000, "the handler runs");
    assert_eq!(bus.dword(cpu.reg(reg::ESP)), CODE, "the faulting instruction is pushed");
    cpu
}

#[test]
fn divide_by_zero_and_overflow_fault() {
    let cpu = faults(
        &[
            &[0xf7, 0xf1], // div ecx
        ],
        vector::DE,
        |cpu| cpu.set_reg(reg::EAX, 9),
    );
    assert_eq!(cpu.reg(reg::EAX), 9, "nothing written");
    faults(
        &[
            &[0xf7, 0xf9], // idiv ecx
        ],
        vector::DE,
        |cpu| {
            cpu.set_reg(reg::EDX, 0xFFFF_FFFF);
            cpu.set_reg(reg::EAX, 0x8000_0000);
            cpu.set_reg(reg::ECX, 0xFFFF_FFFF);
        },
    );
    faults(
        &[
            &[0xf6, 0xf1], // div cl
        ],
        vector::DE,
        |cpu| {
            cpu.set_reg(reg::EAX, 0x200);
            cpu.set_reg(reg::ECX, 2);
        },
    );
}

#[test]
fn daa_adjusts_packed_bcd() {
    let (cpu, _) = pm_exec(
        &[
            &[0x00, 0xd8], // add al, bl
            &[0x27],       // daa
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0x79);
            cpu.set_reg(reg::EBX, 0x35);
        },
    );
    assert_eq!(cpu.reg(reg::EAX) & 0xFF, 0x14);
    assert_eq!(flags(&cpu) & eflags::CF, eflags::CF);
}

#[test]
fn aam_and_aad() {
    let (cpu, _) = pm_exec(
        &[
            &[0xd4, 0x0a], // aam
            &[0x89, 0xc3], // mov ebx, eax
            &[0xd5, 0x0a], // aad
        ],
        |cpu, _| cpu.set_reg(reg::EAX, 47),
    );
    assert_eq!(cpu.reg(reg::EBX), 0x0407);
    assert_eq!(cpu.reg(reg::EAX), 47);
}

#[test]
fn cbw_cwde_cwd_cdq() {
    let (cpu, _) = pm_exec(
        &[
            &[0x98],       // cwde
            &[0x99],       // cdq
            &[0xb3, 0x80], // mov bl, 0x80
            &[0x93],       // xchg eax, ebx
            &[0x66, 0x98], // cbw
        ],
        |cpu, _| cpu.set_reg(reg::EAX, 0x8000),
    );
    assert_eq!(cpu.reg(reg::EBX), 0xFFFF_8000);
    assert_eq!(cpu.reg(reg::EDX), 0xFFFF_FFFF);
    assert_eq!(cpu.reg(reg::EAX) & 0xFFFF, 0xFF80);
}
