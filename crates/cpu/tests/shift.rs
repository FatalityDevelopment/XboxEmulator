//! Shifts and rotates: results, CF/OF, masked and zero counts.

mod common;
use common::*;
use xbox_cpu::{eflags, reg};

fn cf(cpu: &xbox_cpu::Cpu) -> bool {
    cpu.eflags() & eflags::CF != 0
}

fn of(cpu: &xbox_cpu::Cpu) -> bool {
    cpu.eflags() & eflags::OF != 0
}

#[test]
fn shl_by_one_sets_overflow_on_a_sign_change() {
    let (cpu, _) = pm_exec(
        &[
            &[0xd1, 0xe0], // shl eax, 1
        ],
        |cpu, _| cpu.set_reg(reg::EAX, 0x4000_0000),
    );
    assert_eq!(cpu.reg(reg::EAX), 0x8000_0000);
    assert!(!cf(&cpu) && of(&cpu));
}

#[test]
fn counts_are_masked_to_five_bits() {
    let (cpu, _) = pm_exec(
        &[
            &[0xd3, 0xe0], // shl eax, cl
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0x8000_0001);
            cpu.set_reg(reg::ECX, 33);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 2);
    assert!(cf(&cpu));
}

#[test]
fn a_zero_count_changes_nothing() {
    let (cpu, _) = pm_exec(
        &[
            &[0xf9],       // stc
            &[0xd2, 0xe0], // shl al, cl
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0x80);
            cpu.set_reg(reg::ECX, 32);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0x80);
    assert!(cf(&cpu));
}

#[test]
fn shr_and_sar() {
    let (cpu, _) = pm_exec(
        &[
            &[0xc1, 0xe8, 0x04], // shr eax, 4
            &[0x0f, 0x92, 0xc2], // setc dl
            &[0xc1, 0xfb, 0x1f], // sar ebx, 31
            &[0x0f, 0x92, 0xc6], // setc dh
            &[0xc0, 0xf9, 0x08], // sar cl, 8
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0x1234_567F);
            cpu.set_reg(reg::EBX, 0x8000_0000);
            cpu.set_reg(reg::ECX, 0x80);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0x0123_4567);
    assert_eq!(cpu.reg(reg::EBX), 0xFFFF_FFFF);
    assert_eq!(cpu.reg(reg::EDX) & 0xFFFF, 0x0001);
    assert_eq!(cpu.reg(reg::ECX) & 0xFF, 0xFF);
    assert!(cf(&cpu), "the last bit shifted out of 0x80 by 8 is the sign");
}

#[test]
fn rol_and_ror() {
    let (cpu, _) = pm_exec(
        &[
            &[0xc1, 0xc0, 0x04], // rol eax, 4
            &[0x0f, 0x92, 0xc2], // setc dl
            &[0xd0, 0xcb],       // ror bl, 1
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0x1234_5678);
            cpu.set_reg(reg::EBX, 0x01);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0x2345_6781);
    assert_eq!(cpu.reg(reg::EDX) & 0xFF, 1);
    assert_eq!(cpu.reg(reg::EBX), 0x80);
    assert!(cf(&cpu) && of(&cpu));
}

#[test]
fn rotates_keep_the_zero_flag() {
    let (cpu, _) = pm_exec(
        &[
            &[0x31, 0xc0], // xor eax, eax
            &[0xd1, 0xc3], // rol ebx, 1
        ],
        |cpu, _| cpu.set_reg(reg::EBX, 0x8000_0000),
    );
    assert_eq!(cpu.reg(reg::EBX), 1);
    assert!(cpu.eflags() & eflags::ZF != 0);
}

#[test]
fn rcl_and_rcr_go_through_carry() {
    let (cpu, _) = pm_exec(
        &[
            &[0xf9],             // stc
            &[0xd1, 0xd0],       // rcl eax, 1
            &[0x0f, 0x92, 0xc2], // setc dl
            &[0xc0, 0xdb, 0x09], // rcr bl, 9
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0x8000_0000);
            cpu.set_reg(reg::EBX, 0x5A);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 1);
    assert_eq!(cpu.reg(reg::EDX) & 0xFF, 1);
    assert_eq!(cpu.reg(reg::EBX), 0x5A, "a 9-bit rotate of a byte is a full turn");
    assert!(cf(&cpu));
}

#[test]
fn shld_and_shrd() {
    let (cpu, _) = pm_exec(
        &[
            &[0x0f, 0xa4, 0xd8, 0x08], // shld eax, ebx, 8
            &[0x0f, 0x92, 0xc2],       // setc dl
            &[0x0f, 0xad, 0xfe],       // shrd esi, edi, cl
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0x1122_3344);
            cpu.set_reg(reg::EBX, 0xAABB_CCDD);
            cpu.set_reg(reg::ESI, 0x1122_3344);
            cpu.set_reg(reg::EDI, 0x0000_000F);
            cpu.set_reg(reg::ECX, 4);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0x2233_44AA);
    assert_eq!(cpu.reg(reg::EDX) & 0xFF, 1);
    assert_eq!(cpu.reg(reg::ESI), 0xF112_2334);
    assert!(!cf(&cpu));
}
