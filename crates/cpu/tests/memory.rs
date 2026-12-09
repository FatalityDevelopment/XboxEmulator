//! Addressing, segments, the stack, string instructions and the
//! data-movement and bit instructions.

mod common;
use common::*;
use xbox_cpu::{Seg, Segment, eflags, reg};

#[test]
fn sixteen_bit_addressing_in_real_mode() {
    let (cpu, _) = real_exec(
        &[
            &[0x8b, 0x40, 0x04], // mov ax, word ptr [bx+si+4]
            &[0x8b, 0x4e, 0x02], // mov cx, word ptr [bp+2]
        ],
        |cpu, bus| {
            cpu.set_reg(reg::EBX, 0x8000);
            cpu.set_reg(reg::ESI, 0x10);
            cpu.set_reg(reg::EBP, 0x100);
            cpu.set_segment(Seg::Ss, Segment::real(0x0800));
            bus.load(0x8014, &[0x34, 0x12]);
            bus.load(0x8102, &[0x78, 0x56]);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0x1234);
    assert_eq!(cpu.reg(reg::ECX), 0x5678, "BP-based addresses use SS");
}

#[test]
fn segment_overrides_and_the_ss_default() {
    let (cpu, _) = pm_exec(
        &[
            &[0x64, 0xa1, 0x10, 0x00, 0x00, 0x00], // mov eax, dword ptr fs:[0x10]
            &[0x8b, 0x5d, 0x00],                   // mov ebx, dword ptr [ebp]
            &[0x8b, 0x4c, 0x24, 0x04],             // mov ecx, dword ptr [esp + 4]
        ],
        |cpu, bus| {
            cpu.set_segment(Seg::Fs, Segment { base: DATA, ..Segment::flat_data(0x10) });
            cpu.set_segment(Seg::Ss, Segment { base: 0x100, ..Segment::flat_data(0x10) });
            cpu.set_reg(reg::EBP, DATA);
            cpu.set_reg(reg::ESP, DATA);
            bus.set_dword(DATA + 0x10, 11);
            bus.set_dword(DATA + 0x100, 22);
            bus.set_dword(DATA + 0x104, 33);
        },
    );
    assert_eq!((cpu.reg(reg::EAX), cpu.reg(reg::EBX), cpu.reg(reg::ECX)), (11, 22, 33));
}

#[test]
fn lea_with_sib_and_no_base() {
    let (cpu, _) = pm_exec(
        &[
            &[0x8d, 0x44, 0xcb, 0xfc],                   // lea eax, [ebx + 8*ecx - 4]
            &[0x8d, 0x14, 0xb5, 0x00, 0x01, 0x00, 0x00], // lea edx, [4*esi + 0x100]
        ],
        |cpu, _| {
            cpu.set_reg(reg::EBX, 0x1000);
            cpu.set_reg(reg::ECX, 3);
            cpu.set_reg(reg::ESI, 5);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0x1014);
    assert_eq!(cpu.reg(reg::EDX), 0x114);
}

#[test]
fn moffs_and_xlat() {
    let (cpu, _) = pm_exec(
        &[
            &[0xa1, 0x00, 0x80, 0x00, 0x00], // mov eax, dword ptr [0x8000]
            &[0xa2, 0x04, 0x80, 0x00, 0x00], // mov byte ptr [0x8004], al
            &[0xb0, 0x02],                   // mov al, 2
            &[0xd7],                         // xlatb
        ],
        |cpu, bus| {
            bus.set_dword(DATA, 0x4433_2211);
            cpu.set_reg(reg::EBX, DATA);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0x4433_2233);
}

#[test]
fn pop_into_memory_addressed_by_esp_uses_the_new_esp() {
    let (cpu, bus) = pm_exec(
        &[
            &[0x6a, 0x01],       // push 1
            &[0x6a, 0x02],       // push 2
            &[0x8f, 0x04, 0x24], // pop dword ptr [esp]
        ],
        |_, _| {},
    );
    assert_eq!(cpu.reg(reg::ESP), STACK - 4);
    assert_eq!(bus.dword(STACK - 4), 2);
}

#[test]
fn pusha_and_popa_skip_esp() {
    let (cpu, _) = pm_exec(
        &[
            &[0x60],                         // pushad
            &[0xb8, 0x00, 0x00, 0x00, 0x00], // mov eax, 0
            &[0xbe, 0x00, 0x00, 0x00, 0x00], // mov esi, 0
            &[0x61],                         // popad
        ],
        |cpu, _| {
            for r in 0..8 {
                if r != reg::ESP {
                    cpu.set_reg(r, 0x100 + r as u32);
                }
            }
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0x100);
    assert_eq!(cpu.reg(reg::ESI), 0x106);
    assert_eq!(cpu.reg(reg::ESP), STACK);
}

#[test]
fn rep_movsb_and_rep_stosd() {
    let (cpu, bus) = pm_exec(
        &[
            &[0xf3, 0xa4],                   // rep movsb
            &[0xb9, 0x03, 0x00, 0x00, 0x00], // mov ecx, 3
            &[0xb8, 0xef, 0xbe, 0xad, 0xde], // mov eax, 0xdeadbeef
            &[0xf3, 0xab],                   // rep stosd
        ],
        |cpu, bus| {
            cpu.set_reg(reg::ESI, DATA);
            cpu.set_reg(reg::EDI, DATA + 0x100);
            cpu.set_reg(reg::ECX, 10);
            bus.load(DATA, b"0123456789");
        },
    );
    assert_eq!(&bus.ram[DATA as usize + 0x100..][..10], b"0123456789");
    assert_eq!(bus.dword(DATA + 0x10A), 0xDEAD_BEEF);
    assert_eq!(bus.dword(DATA + 0x112), 0xDEAD_BEEF);
    assert_eq!((cpu.reg(reg::EDI), cpu.reg(reg::ECX)), (DATA + 0x116, 0));
}

#[test]
fn repne_scasb_finds_the_terminator() {
    let (cpu, _) = pm_exec(
        &[
            &[0x31, 0xc0],                   // xor eax, eax
            &[0xb9, 0xff, 0xff, 0xff, 0xff], // mov ecx, -1
            &[0xf2, 0xae],                   // repne scasb
            &[0xf7, 0xd1],                   // not ecx
            &[0x49],                         // dec ecx
        ],
        |cpu, bus| {
            cpu.set_reg(reg::EDI, DATA);
            bus.load(DATA, b"xbox\0");
        },
    );
    assert_eq!(cpu.reg(reg::ECX), 4, "strlen");
}

#[test]
fn repe_cmpsb_stops_at_a_difference() {
    let (cpu, _) = pm_exec(
        &[
            &[0xf3, 0xa6], // repe cmpsb
        ],
        |cpu, bus| {
            cpu.set_reg(reg::ESI, DATA);
            cpu.set_reg(reg::EDI, DATA + 0x10);
            cpu.set_reg(reg::ECX, 8);
            bus.load(DATA, b"abcdefgh");
            bus.load(DATA + 0x10, b"abcXefgh");
        },
    );
    assert_eq!(cpu.reg(reg::ECX), 4);
    assert_eq!(cpu.reg(reg::ESI), DATA + 4);
    assert_eq!(cpu.eflags() & eflags::ZF, 0);
}

#[test]
fn long_rep_loops_resume_across_steps() {
    let (mut cpu, mut bus) = pm(&[
        &[0xf3, 0xaa], // rep stosb
    ]);
    cpu.set_reg(reg::EDI, 0x10_0000);
    cpu.set_reg(reg::ECX, 10_000);
    cpu.set_reg(reg::EAX, 0x55);
    run(&mut cpu, &mut bus, 1);
    assert_eq!(cpu.eip(), CODE, "interrupted mid-loop");
    assert!(cpu.reg(reg::ECX) > 0);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.reg(reg::ECX), 0);
    assert_eq!(cpu.eip(), CODE + 2);
    assert_eq!(bus.byte(0x10_0000 + 9_999), 0x55);
}

#[test]
fn backwards_string_ops_with_df() {
    let (cpu, _) = pm_exec(
        &[
            &[0xfd], // std
            &[0xad], // lodsd
            &[0xad], // lodsd
            &[0xfc], // cld
        ],
        |cpu, bus| {
            cpu.set_reg(reg::ESI, DATA + 4);
            bus.set_dword(DATA, 1);
            bus.set_dword(DATA + 4, 2);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 1);
    assert_eq!(cpu.reg(reg::ESI), DATA - 4);
}

#[test]
fn movzx_and_movsx() {
    let (cpu, _) = pm_exec(
        &[
            &[0x0f, 0xb6, 0xc3],                         // movzx eax, bl
            &[0x0f, 0xbe, 0xcb],                         // movsx ecx, bl
            &[0x0f, 0xbf, 0x15, 0x00, 0x80, 0x00, 0x00], // movsx edx, word ptr [0x8000]
        ],
        |cpu, bus| {
            cpu.set_reg(reg::EBX, 0x1234_56F0);
            bus.set_dword(DATA, 0x8001);
        },
    );
    assert_eq!(cpu.reg(reg::EAX), 0xF0);
    assert_eq!(cpu.reg(reg::ECX), 0xFFFF_FFF0);
    assert_eq!(cpu.reg(reg::EDX), 0xFFFF_8001);
}

#[test]
fn xchg_cmpxchg_and_xadd() {
    let (cpu, bus) = pm_exec(
        &[
            &[0x87, 0x1d, 0x00, 0x80, 0x00, 0x00], // xchg dword ptr [0x8000], ebx
            &[0xb8, 0x05, 0x00, 0x00, 0x00],       // mov eax, 5
            &[0xb9, 0x09, 0x00, 0x00, 0x00],       // mov ecx, 9
            &[0xf0, 0x0f, 0xb1, 0x0d, 0x00, 0x80, 0x00, 0x00], // lock cmpxchg dword ptr [0x8000], ecx
            &[0x0f, 0x94, 0xc2],                               // setz dl
            &[0xf0, 0x0f, 0xb1, 0x0d, 0x00, 0x80, 0x00, 0x00], // lock cmpxchg dword ptr [0x8000], ecx
            &[0x0f, 0x94, 0xc6],                               // setz dh
            &[0xbe, 0x01, 0x00, 0x00, 0x00],                   // mov esi, 1
            &[0xf0, 0x0f, 0xc1, 0x35, 0x04, 0x80, 0x00, 0x00], // lock xadd dword ptr [0x8004], esi
        ],
        |cpu, bus| {
            cpu.set_reg(reg::EBX, 5);
            bus.set_dword(DATA, 3);
            bus.set_dword(DATA + 4, 40);
        },
    );
    assert_eq!(cpu.reg(reg::EBX), 3);
    assert_eq!(bus.dword(DATA), 9);
    assert_eq!(cpu.reg(reg::EDX) & 0xFFFF, 0x0001, "first swaps, second fails");
    assert_eq!(cpu.reg(reg::EAX), 9, "a failed compare loads the accumulator");
    assert_eq!((cpu.reg(reg::ESI), bus.dword(DATA + 4)), (40, 41));
}

#[test]
fn cmpxchg8b() {
    let (cpu, bus) = pm_exec(
        &[
            &[0x0f, 0xc7, 0x0e], // cmpxchg8b qword ptr [esi]
        ],
        |cpu, bus| {
            cpu.set_reg(reg::ESI, DATA);
            bus.set_qword(DATA, 0x1111_2222_3333_4444);
            cpu.set_reg(reg::EDX, 0x1111_2222);
            cpu.set_reg(reg::EAX, 0x3333_4444);
            cpu.set_reg(reg::ECX, 0xAAAA_BBBB);
            cpu.set_reg(reg::EBX, 0xCCCC_DDDD);
        },
    );
    assert_eq!(bus.dword(DATA), 0xCCCC_DDDD);
    assert_eq!(bus.dword(DATA + 4), 0xAAAA_BBBB);
    assert_ne!(cpu.eflags() & eflags::ZF, 0);
}

#[test]
fn bit_tests_address_memory_by_signed_offset() {
    let (cpu, bus) = pm_exec(
        &[
            &[0x0f, 0xa3, 0x0b],       // bt dword ptr [ebx], ecx
            &[0x0f, 0x92, 0xc2],       // setc dl
            &[0x0f, 0xba, 0x2b, 0x23], // bts dword ptr [ebx], 35
            &[0x0f, 0xba, 0xf0, 0x00], // btr eax, 0
            &[0x0f, 0x92, 0xc6],       // setc dh
            &[0x0f, 0xbb, 0x3b],       // btc dword ptr [ebx], edi
        ],
        |cpu, bus| {
            cpu.set_reg(reg::EBX, DATA);
            cpu.set_reg(reg::ECX, (-1i32) as u32);
            cpu.set_reg(reg::EAX, 1);
            cpu.set_reg(reg::EDI, 40);
            bus.set_dword(DATA - 4, 0x8000_0000);
        },
    );
    assert_eq!(cpu.reg(reg::EDX) & 0xFFFF, 0x0101, "bit -1 is bit 31 of the dword below");
    assert_eq!(bus.dword(DATA), 0x0000_0008, "immediate offsets wrap within the operand");
    assert_eq!(bus.dword(DATA + 4), 0x0000_0100, "register offsets reach the next dword");
    assert_eq!(cpu.reg(reg::EAX), 0);
}

#[test]
fn bit_scans_and_bswap() {
    let (cpu, _) = pm_exec(
        &[
            &[0x0f, 0xbc, 0xc3], // bsf eax, ebx
            &[0x0f, 0xbd, 0xcb], // bsr ecx, ebx
            &[0x0f, 0xbc, 0xd6], // bsf edx, esi
            &[0x0f, 0xcb],       // bswap ebx
        ],
        |cpu, _| {
            cpu.set_reg(reg::EBX, 0x0010_0100);
            cpu.set_reg(reg::EDX, 77);
        },
    );
    assert_eq!((cpu.reg(reg::EAX), cpu.reg(reg::ECX)), (8, 20));
    assert_eq!(cpu.reg(reg::EDX), 77, "a zero source leaves the destination");
    assert_ne!(cpu.eflags() & eflags::ZF, 0);
    assert_eq!(cpu.reg(reg::EBX), 0x0001_1000);
}

#[test]
fn cmov_reads_its_source_either_way() {
    let (cpu, _) = pm_exec(
        &[
            &[0x39, 0xc0],       // cmp eax, eax
            &[0x0f, 0x44, 0xd9], // cmove ebx, ecx
            &[0x0f, 0x45, 0xd1], // cmovne edx, ecx
        ],
        |cpu, _| cpu.set_reg(reg::ECX, 9),
    );
    assert_eq!((cpu.reg(reg::EBX), cpu.reg(reg::EDX)), (9, 0));
}

#[test]
fn lahf_sahf_pushf_popf() {
    let (cpu, _) = pm_exec(
        &[
            &[0xb4, 0xd5], // mov ah, 0xd5
            &[0x9e],       // sahf
            &[0x9f],       // lahf
            &[0x9c],       // pushfd
            &[0x5b],       // pop ebx
            &[0x6a, 0x00], // push 0
            &[0x9d],       // popfd
        ],
        |_, _| {},
    );
    assert_eq!(cpu.reg(reg::EAX) >> 8 & 0xFF, 0xD7, "bit 1 always reads as set");
    assert_eq!(cpu.reg(reg::EBX) & 0xFF, 0xD7);
    assert_eq!(cpu.eflags(), eflags::FIXED);
}

#[test]
fn far_pointer_loads() {
    let (cpu, _) = pm_exec(
        &[
            &[0x0f, 0xb5, 0x35, 0x00, 0x80, 0x00, 0x00], // lgs esi, fword ptr [0x8000]
        ],
        |_, bus| {
            bus.set_dword(DATA, 0x1234);
            bus.load(DATA + 4, &sel::DATA16.to_le_bytes());
        },
    );
    assert_eq!(cpu.reg(reg::ESI), 0x1234);
    assert_eq!(cpu.segment(Seg::Gs).selector, sel::DATA16);
    assert_eq!(cpu.segment(Seg::Gs).limit, 0xFFFF);
}
