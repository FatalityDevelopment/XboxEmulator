//! MMX and SSE: lane arithmetic, moves and shuffles, conversions,
//! compares, MXCSR and its exceptions, the x87 aliasing, FXSAVE/FXRSTOR,
//! and the encodings the Pentium III does not have.

mod common;
use common::*;
use xbox_cpu::{Cpu, cr0, cr4, eflags, reg, vector};

fn f32s(bus: &TestBus, addr: u32) -> [f32; 4] {
    std::array::from_fn(|i| f32::from_bits(bus.dword(addr + 4 * i as u32)))
}

fn set_f32s(bus: &mut TestBus, addr: u32, v: [f32; 4]) {
    for (i, f) in v.iter().enumerate() {
        bus.set_dword(addr + 4 * i as u32, f.to_bits());
    }
}

/// Protected mode with SSE enabled (CR4.OSFXSR and OSXMMEXCPT).
fn sse(cpu: &mut Cpu) {
    cpu.set_cr4(cr4::OSFXSR | cr4::OSXMMEXCPT);
}

#[test]
fn mmx_lane_arithmetic() {
    let (_, bus) = pm_exec(
        &[
            &[0x0f, 0x6f, 0x05, 0x00, 0x80, 0x00, 0x00], // movq mm0, qword ptr [0x8000]
            &[0x0f, 0x6f, 0x0d, 0x08, 0x80, 0x00, 0x00], // movq mm1, qword ptr [0x8008]
            &[0x0f, 0xfd, 0xc1],                         // paddw mm0, mm1
            &[0x0f, 0x7f, 0x05, 0x10, 0x80, 0x00, 0x00], // movq qword ptr [0x8010], mm0
            &[0x0f, 0x6f, 0x15, 0x00, 0x80, 0x00, 0x00], // movq mm2, qword ptr [0x8000]
            &[0x0f, 0xd8, 0xd1],                         // psubusb mm2, mm1
            &[0x0f, 0x7f, 0x15, 0x18, 0x80, 0x00, 0x00], // movq qword ptr [0x8018], mm2
            &[0x0f, 0x77],                               // emms
        ],
        |_, bus| {
            bus.set_qword(DATA, 0x0001_0002_7FFF_FFFF);
            bus.set_qword(DATA + 8, 0x0001_0001_0001_0001);
        },
    );
    assert_eq!(bus.dword(DATA + 0x10), 0x8000_0000, "words wrap");
    assert_eq!(bus.dword(DATA + 0x14), 0x0002_0003);
    assert_eq!(bus.dword(DATA + 0x18), 0x7FFE_FFFE);
    assert_eq!(bus.dword(DATA + 0x1C), 0x0000_0001, "bytes saturate at 0");
}

#[test]
fn mmx_aliases_the_x87_registers() {
    let (cpu, _) = pm_exec(
        &[
            &[0xdb, 0xe3],       // fninit
            &[0xd9, 0xe8],       // fld1
            &[0x0f, 0x6e, 0xc0], // movd mm0, eax
            &[0xdf, 0xe0],       // fnstsw ax
            &[0x89, 0xc3],       // mov ebx, eax
            &[0x0f, 0x77],       // emms
            &[0xd9, 0xe8],       // fld1
            &[0xdf, 0xe0],       // fnstsw ax
        ],
        |cpu, _| cpu.set_reg(reg::EAX, 5),
    );
    assert_eq!(cpu.reg(reg::EBX) & 0x3800, 0, "MMX sets TOP to 0");
    assert_eq!(cpu.reg(reg::EAX) & 0x41, 0, "after EMMS a push does not overflow");
}

#[test]
fn mmx_shifts_packs_and_shuffles() {
    let (cpu, bus) = pm_exec(
        &[
            &[0x0f, 0x6f, 0x05, 0x00, 0x80, 0x00, 0x00], // movq mm0, qword ptr [0x8000]
            &[0x0f, 0x73, 0xf0, 0x08],                   // psllq mm0, 8
            &[0x0f, 0x7f, 0x05, 0x10, 0x80, 0x00, 0x00], // movq qword ptr [0x8010], mm0
            &[0x0f, 0x6f, 0x0d, 0x08, 0x80, 0x00, 0x00], // movq mm1, qword ptr [0x8008]
            &[0x0f, 0x63, 0xc9],                         // packsswb mm1, mm1
            &[0x0f, 0x7e, 0x0d, 0x18, 0x80, 0x00, 0x00], // movd dword ptr [0x8018], mm1
            &[0x0f, 0x70, 0x15, 0x00, 0x80, 0x00, 0x00, 0x1b], // pshufw mm2, qword ptr [0x8000], 0x1b
            &[0x0f, 0x7f, 0x15, 0x20, 0x80, 0x00, 0x00],       // movq qword ptr [0x8020], mm2
            &[0x0f, 0xc5, 0xca, 0x00],                         // pextrw ecx, mm2, 0
            &[0x0f, 0xd7, 0xd1],                               // pmovmskb edx, mm1
            &[0x0f, 0x77],                                     // emms
        ],
        |_, bus| {
            bus.set_qword(DATA, 0x0011_2233_4455_6677);
            bus.set_qword(DATA + 8, 0xFFFB_0005_FED4_012C);
        },
    );
    assert_eq!(bus.dword(DATA + 0x10), 0x5566_7700);
    assert_eq!(bus.dword(DATA + 0x18), 0xFB05_807F);
    assert_eq!(bus.dword(DATA + 0x20), 0x2233_0011, "words reversed");
    assert_eq!(cpu.reg(reg::ECX), 0x0011);
    assert_eq!(cpu.reg(reg::EDX), 0xAA, "sign bits of FB 05 80 7F twice");
}

#[test]
fn maskmovq_stores_selected_bytes() {
    let (_, bus) = pm_exec(
        &[
            &[0x0f, 0x6f, 0x05, 0x00, 0x80, 0x00, 0x00], // movq mm0, qword ptr [0x8000]
            &[0x0f, 0x6f, 0x0d, 0x08, 0x80, 0x00, 0x00], // movq mm1, qword ptr [0x8008]
            &[0x0f, 0xf7, 0xc1],                         // maskmovq mm0, mm1
            &[0x0f, 0x77],                               // emms
        ],
        |cpu, bus| {
            cpu.set_reg(reg::EDI, DATA + 0x10);
            bus.set_qword(DATA, 0x8877_6655_4433_2211);
            bus.set_qword(DATA + 8, 0x0080_0000_8000_0080);
        },
    );
    assert_eq!(bus.dword(DATA + 0x10), 0x4400_0011);
    assert_eq!(bus.dword(DATA + 0x14), 0x0077_0000);
}

#[test]
fn packed_and_scalar_arithmetic() {
    let (_, bus) = pm_exec(
        &[
            &[0x0f, 0x28, 0x05, 0x00, 0x80, 0x00, 0x00], // movaps xmm0, xmmword ptr [0x8000]
            &[0x0f, 0x28, 0x0d, 0x10, 0x80, 0x00, 0x00], // movaps xmm1, xmmword ptr [0x8010]
            &[0x0f, 0x58, 0xc1],                         // addps xmm0, xmm1
            &[0x0f, 0x59, 0xc1],                         // mulps xmm0, xmm1
            &[0x0f, 0x11, 0x05, 0x21, 0x80, 0x00, 0x00], // movups xmmword ptr [0x8021], xmm0
            &[0x0f, 0x28, 0x15, 0x00, 0x80, 0x00, 0x00], // movaps xmm2, xmmword ptr [0x8000]
            &[0xf3, 0x0f, 0x51, 0x15, 0x10, 0x80, 0x00, 0x00], // sqrtss xmm2, dword ptr [0x8010]
            &[0x0f, 0x29, 0x15, 0x40, 0x80, 0x00, 0x00], // movaps xmmword ptr [0x8040], xmm2
            &[0xf3, 0x0f, 0x10, 0x1d, 0x14, 0x80, 0x00, 0x00], // movss xmm3, dword ptr [0x8014]
            &[0x0f, 0x29, 0x1d, 0x50, 0x80, 0x00, 0x00], // movaps xmmword ptr [0x8050], xmm3
        ],
        |cpu, bus| {
            sse(cpu);
            set_f32s(bus, DATA, [1.0, 2.0, 3.0, 4.0]);
            set_f32s(bus, DATA + 0x10, [4.0, 0.5, -1.0, 2.0]);
        },
    );
    assert_eq!(f32s(&bus, DATA + 0x21), [20.0, 1.25, -2.0, 12.0]);
    assert_eq!(f32s(&bus, DATA + 0x40), [2.0, 2.0, 3.0, 4.0], "scalar keeps the upper lanes");
    assert_eq!(f32s(&bus, DATA + 0x50), [0.5, 0.0, 0.0, 0.0], "movss from memory zeroes them");
}

#[test]
fn shuffles_unpacks_and_half_moves() {
    let (_, bus) = pm_exec(
        &[
            &[0x0f, 0x28, 0x05, 0x00, 0x80, 0x00, 0x00], // movaps xmm0, xmmword ptr [0x8000]
            &[0x0f, 0x28, 0x0d, 0x10, 0x80, 0x00, 0x00], // movaps xmm1, xmmword ptr [0x8010]
            &[0x0f, 0x28, 0xd0],                         // movaps xmm2, xmm0
            &[0x0f, 0xc6, 0xd1, 0x1b],                   // shufps xmm2, xmm1, 0x1b
            &[0x0f, 0x29, 0x15, 0x20, 0x80, 0x00, 0x00], // movaps xmmword ptr [0x8020], xmm2
            &[0x0f, 0x28, 0xd8],                         // movaps xmm3, xmm0
            &[0x0f, 0x14, 0xd9],                         // unpcklps xmm3, xmm1
            &[0x0f, 0x29, 0x1d, 0x30, 0x80, 0x00, 0x00], // movaps xmmword ptr [0x8030], xmm3
            &[0x0f, 0x12, 0xc1],                         // movhlps xmm0, xmm1
            &[0x0f, 0x29, 0x05, 0x40, 0x80, 0x00, 0x00], // movaps xmmword ptr [0x8040], xmm0
        ],
        |cpu, bus| {
            sse(cpu);
            set_f32s(bus, DATA, [1.0, 2.0, 3.0, 4.0]);
            set_f32s(bus, DATA + 0x10, [5.0, 6.0, 7.0, 8.0]);
        },
    );
    assert_eq!(f32s(&bus, DATA + 0x20), [4.0, 3.0, 6.0, 5.0]);
    assert_eq!(f32s(&bus, DATA + 0x30), [1.0, 5.0, 2.0, 6.0]);
    assert_eq!(f32s(&bus, DATA + 0x40), [7.0, 8.0, 3.0, 4.0]);
}

#[test]
fn compares_masks_and_comiss() {
    let (cpu, _) = pm_exec(
        &[
            &[0x0f, 0x28, 0x05, 0x00, 0x80, 0x00, 0x00], // movaps xmm0, xmmword ptr [0x8000]
            &[0x0f, 0x28, 0x0d, 0x10, 0x80, 0x00, 0x00], // movaps xmm1, xmmword ptr [0x8010]
            &[0x0f, 0xc2, 0xc1, 0x01],                   // cmpltps xmm0, xmm1
            &[0x0f, 0x50, 0xc0],                         // movmskps eax, xmm0
            &[0xf3, 0x0f, 0x10, 0x15, 0x00, 0x80, 0x00, 0x00], // movss xmm2, dword ptr [0x8000]
            &[0x0f, 0x2f, 0x15, 0x10, 0x80, 0x00, 0x00], // comiss xmm2, dword ptr [0x8010]
            &[0x0f, 0x92, 0xc3],                         // setb bl
        ],
        |cpu, bus| {
            sse(cpu);
            set_f32s(bus, DATA, [1.0, 5.0, f32::NAN, -1.0]);
            set_f32s(bus, DATA + 0x10, [2.0, 4.0, 1.0, 0.0]);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0b1001);
    assert_eq!(cpu.reg(reg::EBX) & 0xFF, 1, "1 < 2");
}

#[test]
fn conversions_follow_mxcsr_rounding() {
    let (cpu, bus) = pm_exec(
        &[
            &[0xf3, 0x0f, 0x2a, 0xc0],                         // cvtsi2ss xmm0, eax
            &[0xf3, 0x0f, 0x11, 0x05, 0x00, 0x80, 0x00, 0x00], // movss dword ptr [0x8000], xmm0
            &[0xf3, 0x0f, 0x10, 0x0d, 0x10, 0x80, 0x00, 0x00], // movss xmm1, dword ptr [0x8010]
            &[0xf3, 0x0f, 0x2d, 0xd9],                         // cvtss2si ebx, xmm1
            &[0xf3, 0x0f, 0x2c, 0xc9],                         // cvttss2si ecx, xmm1
            &[0x0f, 0xae, 0x15, 0x20, 0x80, 0x00, 0x00],       // ldmxcsr dword ptr [0x8020]
            &[0xf3, 0x0f, 0x2d, 0xd1],                         // cvtss2si edx, xmm1
        ],
        |cpu, bus| {
            sse(cpu);
            cpu.set_reg(reg::EAX, (-7i32) as u32);
            bus.set_dword(DATA + 0x10, (-2.5f32).to_bits());
            bus.set_dword(DATA + 0x20, 0x1F80 | (1 << 13)); // round down
        },
    );
    assert_eq!(f32::from_bits(bus.dword(DATA)), -7.0);
    assert_eq!(cpu.reg(reg::EBX), (-2i32) as u32, "nearest even");
    assert_eq!(cpu.reg(reg::ECX), (-2i32) as u32, "truncate");
    assert_eq!(cpu.reg(reg::EDX), (-3i32) as u32, "round down");
}

#[test]
fn masked_exceptions_set_mxcsr_flags() {
    let (_, bus) = pm_exec(
        &[
            &[0x0f, 0x28, 0x05, 0x00, 0x80, 0x00, 0x00], // movaps xmm0, xmmword ptr [0x8000]
            &[0x0f, 0x5e, 0x05, 0x10, 0x80, 0x00, 0x00], // divps xmm0, xmmword ptr [0x8010]
            &[0x0f, 0x29, 0x05, 0x20, 0x80, 0x00, 0x00], // movaps xmmword ptr [0x8020], xmm0
            &[0x0f, 0xae, 0x1d, 0x30, 0x80, 0x00, 0x00], // stmxcsr dword ptr [0x8030]
        ],
        |cpu, bus| {
            sse(cpu);
            set_f32s(bus, DATA, [1.0, 0.0, 6.0, 1.0]);
            set_f32s(bus, DATA + 0x10, [0.0, 0.0, 3.0, 3.0]);
        },
    );
    let r = f32s(&bus, DATA + 0x20);
    assert_eq!(r[0], f32::INFINITY);
    assert!(r[1].is_nan());
    assert_eq!(r[2], 2.0);
    assert_eq!(bus.dword(DATA + 0x30), 0x1F80 | 0b10_0101, "ZE, IE and PE");
}

#[test]
fn unmasked_exceptions_raise_xm_and_write_nothing() {
    let (mut cpu, mut bus) = pm(&[
        &[0x0f, 0xae, 0x15, 0x20, 0x80, 0x00, 0x00], // ldmxcsr dword ptr [0x8020]
        &[0x0f, 0x28, 0x05, 0x00, 0x80, 0x00, 0x00], // movaps xmm0, xmmword ptr [0x8000]
        &[0x0f, 0x5e, 0x05, 0x10, 0x80, 0x00, 0x00], // divps xmm0, xmmword ptr [0x8010]
    ]);
    sse(&mut cpu);
    set_f32s(&mut bus, DATA, [1.0, 2.0, 3.0, 4.0]);
    set_f32s(&mut bus, DATA + 0x10, [1.0, 0.0, 1.0, 1.0]);
    bus.set_dword(DATA + 0x20, 0x1F80 & !(1 << 9)); // ZM clear
    bus.set_gate(vector::XM, 0x3000, false);
    run(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(bus.dword(STACK - 12), CODE + 7 + 7);
}

#[test]
fn misaligned_packed_operands_fault() {
    let (mut cpu, mut bus) = pm(&[
        &[0x0f, 0x28, 0x05, 0x04, 0x80, 0x00, 0x00], // movaps xmm0, xmmword ptr [0x8004]
    ]);
    sse(&mut cpu);
    bus.set_gate(vector::GP, 0x3000, false);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000);
}

#[test]
fn sse_needs_osfxsr_and_has_no_sse2() {
    let (mut cpu, mut bus) = pm(&[
        &[0x0f, 0x58, 0xc1], // addps xmm0, xmm1
    ]);
    bus.set_gate(vector::UD, 0x3000, false);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000, "CR4.OSFXSR clear");

    let (mut cpu, mut bus) = pm(&[
        &[0x66, 0x0f, 0x58, 0xc1], // addpd xmm0, xmm1
    ]);
    sse(&mut cpu);
    bus.set_gate(vector::UD, 0x3000, false);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000, "an SSE2 instruction");
}

#[test]
fn fxsave_and_fxrstor_round_trip() {
    let (cpu, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                               // fninit
            &[0xd9, 0xe8],                               // fld1
            &[0x0f, 0x28, 0x2d, 0x00, 0x80, 0x00, 0x00], // movaps xmm5, xmmword ptr [0x8000]
            &[0x0f, 0xae, 0x05, 0x00, 0x82, 0x00, 0x00], // fxsave [0x8200]
            &[0xdb, 0xe3],                               // fninit
            &[0x0f, 0x57, 0xed],                         // xorps xmm5, xmm5
            &[0x0f, 0xae, 0x0d, 0x00, 0x82, 0x00, 0x00], // fxrstor [0x8200]
            &[0x0f, 0x29, 0x2d, 0x10, 0x80, 0x00, 0x00], // movaps xmmword ptr [0x8010], xmm5
            &[0xdd, 0x1d, 0x20, 0x80, 0x00, 0x00],       // fstp qword ptr [0x8020]
            &[0xdf, 0xe0],                               // fnstsw ax
        ],
        |cpu, bus| {
            sse(cpu);
            set_f32s(bus, DATA, [9.0, 8.0, 7.0, 6.0]);
        },
    );
    assert_eq!(f32s(&bus, DATA + 0x10), [9.0, 8.0, 7.0, 6.0]);
    assert_eq!(
        f64::from_bits(
            u64::from(bus.dword(DATA + 0x20)) | (u64::from(bus.dword(DATA + 0x24)) << 32)
        ),
        1.0
    );
    assert_eq!(bus.dword(DATA + 0x200 + 24), 0x1F80, "MXCSR in the image");
    assert_eq!(cpu.reg(reg::EAX) & 0x3841, 0, "balanced stack, no fault");
    assert_eq!(cpu.eflags() & eflags::IF, 0);
}

#[test]
fn ts_and_em_gate_mmx() {
    let (mut cpu, mut bus) = pm(&[
        &[0x0f, 0x77], // emms
    ]);
    bus.set_gate(vector::NM, 0x3000, false);
    cpu.set_cr0(cr0::PE | cr0::TS);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000);
}
