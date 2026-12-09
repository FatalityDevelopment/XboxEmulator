//! The x87 FPU: loads and stores, arithmetic, compares, rounding, the
//! stack, exceptions and the environment.

mod common;
use common::*;
use xbox_cpu::{cr0, eflags, reg, vector};

fn f64_at(bus: &TestBus, addr: u32) -> f64 {
    f64::from_bits(u64::from(bus.dword(addr)) | (u64::from(bus.dword(addr + 4)) << 32))
}

fn set_f64(bus: &mut TestBus, addr: u32, v: f64) {
    bus.set_qword(addr, v.to_bits());
}

#[test]
fn load_add_store_double() {
    let (_, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                         // fninit
            &[0xdd, 0x05, 0x00, 0x80, 0x00, 0x00], // fld qword ptr [0x8000]
            &[0xdc, 0x05, 0x08, 0x80, 0x00, 0x00], // fadd qword ptr [0x8008]
            &[0xdd, 0x1d, 0x10, 0x80, 0x00, 0x00], // fstp qword ptr [0x8010]
        ],
        |_, bus| {
            set_f64(bus, DATA, 1.5);
            set_f64(bus, DATA + 8, 2.25);
        },
    );
    assert_eq!(f64_at(&bus, DATA + 0x10), 3.75);
}

#[test]
fn integer_and_extended_round_trips_are_exact() {
    let (cpu, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                         // fninit
            &[0xdf, 0x2d, 0x00, 0x80, 0x00, 0x00], // fild qword ptr [0x8000]
            &[0xdf, 0x3d, 0x10, 0x80, 0x00, 0x00], // fistp qword ptr [0x8010]
            &[0xdb, 0x2d, 0x20, 0x80, 0x00, 0x00], // fld tbyte ptr [0x8020]
            &[0xdb, 0x3d, 0x30, 0x80, 0x00, 0x00], // fstp tbyte ptr [0x8030]
            &[0xdf, 0xe0],                         // fnstsw ax
        ],
        |_, bus| {
            bus.set_qword(DATA, 0x1234_5678_9ABC_DEF1);
            bus.set_qword(DATA + 0x20, 0xC90F_DAA2_2168_C235);
            bus.load(DATA + 0x28, &0x4000u16.to_le_bytes());
        },
    );
    assert_eq!(bus.dword(DATA + 0x10), 0x9ABC_DEF1);
    assert_eq!(bus.dword(DATA + 0x14), 0x1234_5678);
    assert_eq!(&bus.ram[DATA as usize + 0x30..][..10], &bus.ram[DATA as usize + 0x20..][..10]);
    assert_eq!(cpu.reg(reg::EAX) & 0x3800, 0, "the stack is balanced (TOP = 0)");
}

#[test]
fn fist_honours_the_rounding_control() {
    let (_, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                         // fninit
            &[0xdd, 0x05, 0x00, 0x80, 0x00, 0x00], // fld qword ptr [0x8000]
            &[0xdb, 0x15, 0x10, 0x80, 0x00, 0x00], // fist dword ptr [0x8010]
            &[0xd9, 0x2d, 0x08, 0x80, 0x00, 0x00], // fldcw word ptr [0x8008]
            &[0xdb, 0x1d, 0x14, 0x80, 0x00, 0x00], // fistp dword ptr [0x8014]
        ],
        |_, bus| {
            set_f64(bus, DATA, -2.5);
            bus.load(DATA + 8, &0x077Fu16.to_le_bytes()); // round down
        },
    );
    assert_eq!(bus.dword(DATA + 0x10) as i32, -2, "nearest even");
    assert_eq!(bus.dword(DATA + 0x14) as i32, -3, "toward -infinity");
}

#[test]
fn fcom_fnstsw_sahf_branches() {
    let (cpu, _) = pm_exec(
        &[
            &[0xdb, 0xe3],       // fninit
            &[0xd9, 0xe8],       // fld1
            &[0xd9, 0xee],       // fldz
            &[0xde, 0xd9],       // fcompp
            &[0xdf, 0xe0],       // fnstsw ax
            &[0x9e],             // sahf
            &[0x0f, 0x92, 0xc3], // setb bl
            &[0xd9, 0xe8],       // fld1
            &[0xd9, 0xeb],       // fldpi
            &[0xdf, 0xf1],       // fcomip st, st(1)
            &[0x0f, 0x97, 0xc7], // seta bh
        ],
        |_, _| {},
    );
    assert_eq!(cpu.reg(reg::EBX) & 0xFFFF, 0x0101, "0 < 1, and pi > 1");
}

#[test]
fn reversed_register_forms() {
    let (_, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                         // fninit
            &[0xdd, 0x05, 0x00, 0x80, 0x00, 0x00], // fld qword ptr [0x8000]
            &[0xdd, 0x05, 0x08, 0x80, 0x00, 0x00], // fld qword ptr [0x8008]
            &[0xdc, 0xf9],                         // fdiv st(1), st
            &[0xdd, 0x1d, 0x10, 0x80, 0x00, 0x00], // fstp qword ptr [0x8010]
            &[0xdd, 0x1d, 0x18, 0x80, 0x00, 0x00], // fstp qword ptr [0x8018]
            &[0xdd, 0x05, 0x00, 0x80, 0x00, 0x00], // fld qword ptr [0x8000]
            &[0xdd, 0x05, 0x08, 0x80, 0x00, 0x00], // fld qword ptr [0x8008]
            &[0xde, 0xe1],                         // fsubrp st(1), st
            &[0xdd, 0x1d, 0x20, 0x80, 0x00, 0x00], // fstp qword ptr [0x8020]
        ],
        |_, bus| {
            set_f64(bus, DATA, 12.0);
            set_f64(bus, DATA + 8, 4.0);
        },
    );
    assert_eq!(f64_at(&bus, DATA + 0x10), 4.0, "ST(0) is untouched");
    assert_eq!(f64_at(&bus, DATA + 0x18), 3.0, "fdiv st(1), st: ST(1) = 12 / 4");
    assert_eq!(f64_at(&bus, DATA + 0x20), -8.0, "fsubrp: ST(1) = ST(0) - ST(1) = 4 - 12");
}

#[test]
fn unary_ops_and_constants() {
    let (_, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                         // fninit
            &[0xdd, 0x05, 0x00, 0x80, 0x00, 0x00], // fld qword ptr [0x8000]
            &[0xd9, 0xe0],                         // fchs
            &[0xd9, 0xe1],                         // fabs
            &[0xd9, 0xfa],                         // fsqrt
            &[0xdd, 0x1d, 0x10, 0x80, 0x00, 0x00], // fstp qword ptr [0x8010]
            &[0xd9, 0xeb],                         // fldpi
            &[0xdb, 0x3d, 0x20, 0x80, 0x00, 0x00], // fstp tbyte ptr [0x8020]
            &[0xdd, 0x05, 0x08, 0x80, 0x00, 0x00], // fld qword ptr [0x8008]
            &[0xd9, 0xfc],                         // frndint
            &[0xdd, 0x1d, 0x30, 0x80, 0x00, 0x00], // fstp qword ptr [0x8030]
        ],
        |_, bus| {
            set_f64(bus, DATA, 16.0);
            set_f64(bus, DATA + 8, 2.5);
        },
    );
    assert_eq!(f64_at(&bus, DATA + 0x10), 4.0);
    assert_eq!(bus.dword(DATA + 0x24), 0xC90F_DAA2, "pi to 64 bits");
    assert_eq!(f64_at(&bus, DATA + 0x30), 2.0, "frndint rounds to even");
}

#[test]
fn trigonometry_and_partial_remainder() {
    let (_, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                         // fninit
            &[0xd9, 0xee],                         // fldz
            &[0xd9, 0xf2],                         // fptan
            &[0xdd, 0x1d, 0x10, 0x80, 0x00, 0x00], // fstp qword ptr [0x8010]
            &[0xdd, 0x1d, 0x18, 0x80, 0x00, 0x00], // fstp qword ptr [0x8018]
            &[0xdd, 0x05, 0x08, 0x80, 0x00, 0x00], // fld qword ptr [0x8008]
            &[0xdd, 0x05, 0x00, 0x80, 0x00, 0x00], // fld qword ptr [0x8000]
            &[0xd9, 0xf8],                         // fprem
            &[0xdd, 0x1d, 0x20, 0x80, 0x00, 0x00], // fstp qword ptr [0x8020]
        ],
        |_, bus| {
            set_f64(bus, DATA, 7.5);
            set_f64(bus, DATA + 8, 2.0);
        },
    );
    assert_eq!(f64_at(&bus, DATA + 0x10), 1.0, "fptan pushes 1");
    assert_eq!(f64_at(&bus, DATA + 0x18), 0.0);
    assert_eq!(f64_at(&bus, DATA + 0x20), 1.5);
}

#[test]
fn stack_overflow_pushes_the_indefinite() {
    let (cpu, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                         // fninit
            &[0xd9, 0xe8],                         // fld1
            &[0xd9, 0xe8],                         // fld1
            &[0xd9, 0xe8],                         // fld1
            &[0xd9, 0xe8],                         // fld1
            &[0xd9, 0xe8],                         // fld1
            &[0xd9, 0xe8],                         // fld1
            &[0xd9, 0xe8],                         // fld1
            &[0xd9, 0xe8],                         // fld1
            &[0xd9, 0xe8],                         // fld1
            &[0xdf, 0xe0],                         // fnstsw ax
            &[0xdd, 0x1d, 0x00, 0x80, 0x00, 0x00], // fstp qword ptr [0x8000]
        ],
        |_, _| {},
    );
    let status = cpu.reg(reg::EAX);
    assert_eq!(status & 0x41, 0x41, "IE and SF");
    assert_ne!(status & 0x200, 0, "C1: overflow");
    assert!(f64_at(&bus, DATA).is_nan());
}

#[test]
fn integer_overflow_stores_the_integer_indefinite() {
    let (_, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                         // fninit
            &[0xdd, 0x05, 0x00, 0x80, 0x00, 0x00], // fld qword ptr [0x8000]
            &[0xdf, 0x1d, 0x10, 0x80, 0x00, 0x00], // fistp word ptr [0x8010]
        ],
        |_, bus| set_f64(bus, DATA, 40000.0),
    );
    assert_eq!(bus.word(DATA + 0x10), 0x8000);
}

#[test]
fn unmasked_exceptions_fault_on_the_next_instruction() {
    let (mut cpu, mut bus) = pm(&[
        &[0xdb, 0xe3],                         // fninit
        &[0xd9, 0x2d, 0x00, 0x80, 0x00, 0x00], // fldcw word ptr [0x8000]
        &[0xd9, 0xe8],                         // fld1
        &[0xd9, 0xee],                         // fldz
        &[0xde, 0xf9],                         // fdivp st(1), st
        &[0xd9, 0xe8],                         // fld1
    ]);
    bus.load(DATA, &0x037Bu16.to_le_bytes()); // zero divide unmasked
    bus.set_gate(vector::MF, 0x3000, false);
    cpu.set_cr0(cr0::PE | cr0::NE);
    run(&mut cpu, &mut bus, 6);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(bus.dword(STACK - 12), CODE + 2 + 6 + 2 + 2 + 2, "the fld1 after fdivp faults");
}

#[test]
fn fnsave_and_frstor_round_trip() {
    let (_, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                         // fninit
            &[0xdd, 0x05, 0x00, 0x80, 0x00, 0x00], // fld qword ptr [0x8000]
            &[0xdd, 0x35, 0x00, 0x81, 0x00, 0x00], // fnsave [0x8100]
            &[0xd9, 0xe8],                         // fld1
            &[0xdd, 0x25, 0x00, 0x81, 0x00, 0x00], // frstor [0x8100]
            &[0xdd, 0x1d, 0x10, 0x80, 0x00, 0x00], // fstp qword ptr [0x8010]
        ],
        |_, bus| set_f64(bus, DATA, 6.25),
    );
    assert_eq!(f64_at(&bus, DATA + 0x10), 6.25);
    assert_eq!(bus.word(DATA + 0x100), 0x037F, "the saved control word");
}

#[test]
fn packed_bcd_round_trips() {
    let (_, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                         // fninit
            &[0xdf, 0x25, 0x00, 0x80, 0x00, 0x00], // fbld tbyte ptr [0x8000]
            &[0xdf, 0x35, 0x10, 0x80, 0x00, 0x00], // fbstp tbyte ptr [0x8010]
        ],
        |_, bus| bus.load(DATA, &[0x89, 0x67, 0x45, 0x23, 0x01, 0, 0, 0, 0, 0x80]),
    );
    assert_eq!(
        &bus.ram[DATA as usize + 0x10..][..10],
        &[0x89, 0x67, 0x45, 0x23, 0x01, 0, 0, 0, 0, 0x80]
    );
}

#[test]
fn fcmov_and_fxam() {
    let (cpu, bus) = pm_exec(
        &[
            &[0xdb, 0xe3],                         // fninit
            &[0xd9, 0xe8],                         // fld1
            &[0xd9, 0xee],                         // fldz
            &[0xf9],                               // stc
            &[0xda, 0xc1],                         // fcmovb st, st(1)
            &[0xdd, 0x1d, 0x00, 0x80, 0x00, 0x00], // fstp qword ptr [0x8000]
            &[0xdd, 0xd8],                         // fstp st(0)
            &[0xd9, 0xe5],                         // fxam
            &[0xdf, 0xe0],                         // fnstsw ax
        ],
        |_, _| {},
    );
    assert_eq!(f64_at(&bus, DATA), 1.0);
    assert_eq!(cpu.reg(reg::EAX) & 0x4500, 0x4100, "C3 C0 = empty");
}

#[test]
fn ts_makes_fpu_instructions_fault_with_nm() {
    let (mut cpu, mut bus) = pm(&[
        &[0xd9, 0xe8], // fld1
    ]);
    bus.set_gate(vector::NM, 0x3000, false);
    cpu.set_cr0(cr0::PE | cr0::TS);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), 0x3000);
    assert_eq!(cpu.eflags() & eflags::IF, 0);
}
