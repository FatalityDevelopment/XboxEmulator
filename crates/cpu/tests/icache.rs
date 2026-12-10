//! The decoded-instruction cache: instructions that run again come from
//! the cache, and changed code is decoded again.

mod common;
use common::*;
use xbox_cpu::reg;

#[test]
fn a_loop_runs_from_the_cache() {
    let (mut cpu, mut bus) = pm(&[
        &[0xb9, 0x64, 0x00, 0x00, 0x00], // mov ecx, 100
        &[0x01, 0xc8],                   // L: add eax, ecx
        &[0x49],                         // dec ecx
        &[0x75, 0xfb],                   // jnz L
    ]);
    run(&mut cpu, &mut bus, 1 + 3 * 100);
    assert_eq!(cpu.reg(reg::EAX), 5050);
    assert_eq!(cpu.reg(reg::ECX), 0);
    assert_eq!(cpu.eip(), CODE + 10);
}

#[test]
fn code_patched_between_runs_is_decoded_again() {
    // call X; mov byte ptr [X], 0x41; call X — X: inc eax / inc ecx; ret
    let x = CODE + 0x100;
    let (mut cpu, mut bus) = pm(&[
        &[0xe8, 0xfb, 0x00, 0x00, 0x00],             // call X
        &[0xc6, 0x05, 0x00, 0x11, 0x00, 0x00, 0x41], // mov byte ptr [0x1100], 0x41
        &[0xe8, 0xef, 0x00, 0x00, 0x00],             // call X
    ]);
    bus.load(x, &[0x40, 0xc3]); // inc eax; ret
    run(&mut cpu, &mut bus, 7);
    assert_eq!(cpu.reg(reg::EAX), 1, "the first call ran the original");
    assert_eq!(cpu.reg(reg::ECX), 1, "the second ran the patch");
    assert_eq!(cpu.eip(), CODE + 17);
}

#[test]
fn code_changed_outside_the_cpu_is_decoded_again() {
    // A device (disk DMA, say) rewrites code the CPU has run.
    let (mut cpu, mut bus) = pm(&[
        &[0x83, 0xc0, 0x05], // add eax, 5
    ]);
    run(&mut cpu, &mut bus, 1);
    bus.load(CODE, &[0x83, 0xe8, 0x02]); // sub eax, 2
    cpu.set_eip(CODE);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.reg(reg::EAX), 3);
}

#[test]
fn the_same_bytes_decode_by_the_code_segments_size() {
    // B8 is MOV eAX, imm32 in 32-bit code and MOV AX, imm16 in 16-bit
    // code: run it in one, then (after another instruction in the same
    // page, so the fetch window is in place) in the other.
    let (mut cpu, mut bus) = pm(&[
        &[0xb8, 0x11, 0x22, 0x33, 0x44], // mov eax, 0x44332211
    ]);
    bus.load(CODE + 0x10, &[0xeb, 0xee]); // jmp short CODE (16-bit)
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.reg(reg::EAX), 0x4433_2211);
    cpu.set_segment(xbox_cpu::Seg::Cs, xbox_cpu::Segment::real(0));
    cpu.set_eip(CODE + 0x10);
    cpu.set_reg(reg::EAX, 0);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.reg(reg::EAX), 0x2211, "decoded again as 16-bit");
    assert_eq!(cpu.eip(), CODE + 3);
}
