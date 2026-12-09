//! Jumps, calls, loops, software interrupts, exceptions and IRET.

mod common;
use common::*;
use xbox_cpu::{CpuError, eflags, reg, vector};

#[test]
fn loop_counts_down() {
    let (cpu, _) = pm_exec(
        &[
            &[0xb9, 0x05, 0x00, 0x00, 0x00], // mov ecx, 5
            &[0x31, 0xc0],                   // xor eax, eax
            &[0x01, 0xc8],                   // add eax, ecx
            &[0xe2, 0xfc],                   // loop $-2
        ],
        |_, _| {},
    );
    assert_eq!(cpu.reg(reg::EAX), 15);
    assert_eq!(cpu.reg(reg::ECX), 0);
}

#[test]
fn conditional_jumps_and_jecxz() {
    let (cpu, _) = pm_exec(
        &[
            &[0x83, 0xf8, 0x03],             // cmp eax, 3
            &[0x75, 0x05],                   // jne $+7
            &[0xbb, 0x01, 0x00, 0x00, 0x00], // mov ebx, 1
            &[0xe3, 0x05],                   // jecxz $+7
            &[0xba, 0x01, 0x00, 0x00, 0x00], // mov edx, 1
            &[0x90],                         // nop
        ],
        |cpu, _| cpu.set_reg(reg::EAX, 3),
    );
    assert_eq!(cpu.reg(reg::EBX), 1, "jne not taken");
    assert_eq!(cpu.reg(reg::EDX), 0, "jecxz taken");
}

#[test]
fn call_and_ret() {
    let (cpu, _) = pm_exec(
        &[
            &[0xe8, 0x02, 0x00, 0x00, 0x00], // call $+7
            &[0xeb, 0x06],                   // jmp $+8
            &[0xb8, 0x2a, 0x00, 0x00, 0x00], // mov eax, 42
            &[0xc3],                         // ret
        ],
        |_, _| {},
    );
    assert_eq!(cpu.reg(reg::EAX), 42);
    assert_eq!(cpu.reg(reg::ESP), STACK);
}

#[test]
fn indirect_call_and_ret_imm() {
    let (cpu, _) = pm_exec(
        &[
            &[0x6a, 0x01],                   // push 1
            &[0x6a, 0x02],                   // push 2
            &[0xff, 0xd3],                   // call ebx
            &[0xeb, 0x08],                   // jmp $+10
            &[0xb8, 0x07, 0x00, 0x00, 0x00], // mov eax, 7
            &[0xc2, 0x08, 0x00],             // ret 8
        ],
        |cpu, _| cpu.set_reg(reg::EBX, CODE + 8),
    );
    assert_eq!(cpu.reg(reg::EAX), 7);
    assert_eq!(cpu.reg(reg::ESP), STACK, "ret 8 released both pushes");
}

#[test]
fn sixteen_bit_push_and_pop() {
    let (cpu, _) = pm_exec(
        &[
            &[0x66, 0x50], // push ax
            &[0x66, 0x5b], // pop bx
        ],
        |cpu, _| {
            cpu.set_reg(reg::EAX, 0x1234_5678);
            cpu.set_reg(reg::EBX, 0xAAAA_0000);
        },
    );
    assert_eq!(cpu.reg(reg::EBX), 0xAAAA_5678);
    assert_eq!(cpu.reg(reg::ESP), STACK);
}

#[test]
fn enter_and_leave() {
    let (cpu, bus) = pm_exec(
        &[
            &[0xc8, 0x10, 0x00, 0x00],                   // enter 16, 0
            &[0xc7, 0x45, 0xfc, 0x09, 0x00, 0x00, 0x00], // mov dword ptr [ebp - 4], 9
            &[0x89, 0xe0],                               // mov eax, esp
            &[0xc9],                                     // leave
        ],
        |cpu, _| cpu.set_reg(reg::EBP, 0x1111),
    );
    assert_eq!(cpu.reg(reg::EAX), STACK - 4 - 16);
    assert_eq!(bus.dword(STACK - 8), 9);
    assert_eq!((cpu.reg(reg::ESP), cpu.reg(reg::EBP)), (STACK, 0x1111));
}

#[test]
fn int_and_iret_through_an_interrupt_gate() {
    let (mut cpu, mut bus) = pm(&[
        &[0xcd, 0x30],                   // int 0x30
        &[0xbb, 0x01, 0x00, 0x00, 0x00], // mov ebx, 1
    ]);
    bus.set_gate(0x30, 0x3000, false);
    bus.load(
        0x3000,
        &assemble(&[
            &[0x9c], // pushfd
            &[0x58], // pop eax
            &[0xcf], // iretd
        ]),
    );
    cpu.set_eflags(eflags::IF);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(bus.dword(STACK - 12), CODE + 2, "the return address is the next instruction");
    assert_eq!(bus.dword(STACK - 8), 0x08);
    run(&mut cpu, &mut bus, 4);
    assert_eq!(cpu.reg(reg::EAX) & eflags::IF, 0, "the handler runs with IF clear");
    assert_ne!(cpu.eflags() & eflags::IF, 0, "IRET restores IF");
    assert_eq!((cpu.reg(reg::EBX), cpu.reg(reg::ESP)), (1, STACK));
}

#[test]
fn real_mode_int_uses_the_ivt() {
    let (mut cpu, mut bus) = real(&[
        &[0xcd, 0x21],       // int 0x21
        &[0xbb, 0x01, 0x00], // mov bx, 1
    ]);
    bus.set_vector(0x21, 0x0200, 0x1000);
    bus.load(
        0x3000,
        &assemble(&[
            &[0x8c, 0xc8], // mov ax, cs
            &[0xcf],       // iret
        ]),
    );
    run(&mut cpu, &mut bus, 1);
    assert_eq!((cpu.segment(xbox_cpu::Seg::Cs).base, cpu.eip()), (0x2000, 0x1000));
    assert_eq!(bus.word(STACK - 6), (CODE + 2) as u16);
    run(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.reg(reg::EAX), 0x0200);
    assert_eq!((cpu.reg(reg::EBX), cpu.reg(reg::ESP)), (1, STACK));
}

#[test]
fn faults_push_the_faulting_instruction_and_an_error_code() {
    let (mut cpu, mut bus) = pm(&[
        &[0xb8, 0x33, 0x00, 0x00, 0x00], // mov eax, 0x33
        &[0x66, 0x8e, 0xd8],             // mov ds, ax
    ]);
    bus.set_gate(vector::GP, 0x3000, false);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(bus.dword(STACK - 16), 0x30, "the selector is outside the GDT");
    assert_eq!(bus.dword(STACK - 12), CODE + 5);
}

#[test]
fn undefined_opcodes_raise_ud() {
    let (mut cpu, mut bus) = pm(&[
        &[0x0f, 0x0b], // ud2
    ]);
    bus.set_gate(vector::UD, 0x3000, false);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(bus.dword(STACK - 12), CODE);
}

#[test]
fn single_step_traps_after_the_instruction() {
    let (mut cpu, mut bus) = pm(&[
        &[0x90], // nop
    ]);
    bus.set_gate(vector::DB, 0x3000, false);
    cpu.set_eflags(eflags::TF);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(bus.dword(STACK - 12), CODE + 1);
    assert_eq!(cpu.eflags() & eflags::TF, 0, "the handler runs without TF");
}

#[test]
fn a_fault_with_no_handler_escalates_to_a_triple_fault() {
    let (mut cpu, mut bus) = pm(&[
        &[0xcc], // int3
    ]);
    cpu.set_idtr(xbox_cpu::DescriptorTable { base: IDT, limit: 0 });
    assert_eq!(cpu.step(&mut bus), Err(CpuError::TripleFault { eip: CODE }));
}

#[test]
fn unimplemented_instructions_stop_before_running() {
    let (mut cpu, mut bus) = pm(&[
        &[0x0f, 0x34], // sysenter
    ]);
    assert!(matches!(cpu.step(&mut bus), Err(CpuError::Unimplemented { eip: CODE, .. })));
    assert_eq!(cpu.eip(), CODE);
}
