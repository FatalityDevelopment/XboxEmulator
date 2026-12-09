//! The debugger engine on a console booting test programs from flash.

use xbox_debug::{
    Debugger, Flow, PauseReason, disassemble, pc, read, read_register, write, write_register,
};
use xbox_system::{Machine, Xbox};

const FLASH: usize = 256 << 10;
/// Where the program starts (real mode, CS base 0xFFFF0000, IP 0).
const CODE: u32 = 0xFFFF_0000;

fn xbox(code: &[&[u8]]) -> Xbox {
    let mut f = vec![0xF4; FLASH];
    let code = code.concat();
    f[FLASH - 0x1_0000..FLASH - 0x1_0000 + code.len()].copy_from_slice(&code);
    f[FLASH - 16..FLASH - 14].copy_from_slice(&[0xeb, 0x0e]); // jmp $+0x10: to IP 0
    Xbox::new(Machine::new(64, f, None))
}

/// mov ax, 0; then forever: inc ax; inc ax.
fn counting() -> Xbox {
    xbox(&[
        &[0xb8, 0x00, 0x00], // mov ax, 0
        &[0x40],             // inc ax
        &[0x40],             // inc ax
        &[0xeb, 0xfc],       // jmp $-2
    ])
}

#[test]
fn breakpoints_pause_before_the_instruction_and_count_hits() {
    let mut x = counting();
    let mut d = Debugger::new();
    let b = d.set_breakpoint(CODE + 4, false, 0, "second inc".into());
    d.run(&mut x, 10_000);
    let p = d.paused().expect("paused").clone();
    assert_eq!((p.reason, p.breakpoint, p.pc), (PauseReason::Breakpoint, Some(b.id), CODE + 4));
    assert_eq!(x.cpu.reg(0) & 0xFFFF, 1);
    d.resume();
    d.run(&mut x, 10_000);
    assert_eq!(x.cpu.reg(0) & 0xFFFF, 3, "one more lap");
    assert_eq!(d.breakpoints()[0].hits, 2);
    assert!(d.remove_breakpoint(b.id));
    d.resume();
    d.run(&mut x, 1000);
    assert!(d.paused().is_none(), "nothing left to stop at");
}

#[test]
fn hit_targets_and_temporary_breakpoints() {
    let mut x = counting();
    let mut d = Debugger::new();
    d.set_breakpoint(CODE + 4, true, 3, String::new());
    d.run(&mut x, 10_000);
    assert_eq!(x.cpu.reg(0) & 0xFFFF, 5, "the third hit");
    assert!(d.breakpoints().is_empty(), "removed after stopping");
}

#[test]
fn stepping_runs_one_instruction() {
    let mut x = counting();
    let mut d = Debugger::new();
    d.set_breakpoint(CODE + 4, false, 0, String::new());
    d.run(&mut x, 10_000);
    d.step(&mut x, 1, false);
    let p = d.paused().unwrap();
    assert_eq!((p.reason, p.pc), (PauseReason::Step, CODE + 5));
    assert_eq!(x.cpu.reg(0) & 0xFFFF, 2);
    d.step(&mut x, 2, false);
    assert_eq!(pc(&x), CODE + 4, "jmp, then inc at 3");
}

#[test]
fn step_over_runs_the_whole_call() {
    // In 16-bit code LLVM makes this a 6-byte call (66 e8), and `ret` a
    // 32-bit return to match.
    let mut x = xbox(&[
        &[0x66, 0xe8, 0x03, 0x00, 0x00, 0x00], // call $+9
        &[0x43],                               // inc bx
        &[0xeb, 0xfe],                         // jmp $
        &[0x41],                               // inc cx
        &[0x66, 0xc3],                         // ret
    ]);
    let mut d = Debugger::new();
    d.run_to(CODE);
    d.run(&mut x, 1000);
    d.step(&mut x, 1, true);
    d.run(&mut x, 1000);
    let p = d.paused().unwrap();
    assert_eq!((p.reason, p.pc), (PauseReason::Step, CODE + 6));
    assert_eq!(x.cpu.reg(1) & 0xFFFF, 1, "the call ran");
    assert_eq!(x.cpu.reg(3) & 0xFFFF, 0, "the next instruction did not");
}

#[test]
fn run_to_and_frame_advance() {
    let mut x = counting();
    let mut d = Debugger::new();
    d.run_to(CODE + 5);
    d.run(&mut x, 10_000);
    assert_eq!(d.paused().unwrap().reason, PauseReason::RunTo);

    let mut x = xbox(&[
        &[0xf4], // hlt
    ]);
    let mut d = Debugger::new();
    d.frame_advance(&x, 2);
    d.run(&mut x, u64::MAX / 2);
    assert_eq!(d.paused().unwrap().reason, PauseReason::FrameAdvance);
    assert_eq!(x.frames(), 2);
}

#[test]
fn cpu_errors_pause_with_an_exception() {
    let mut x = xbox(&[
        &[0x0f, 0x34], // sysenter
    ]);
    let mut d = Debugger::new();
    d.run(&mut x, 1000);
    let p = d.paused().unwrap();
    assert_eq!(p.reason, PauseReason::Exception);
    assert!(p.message.contains("SYSENTER"), "{}", p.message);
}

#[test]
fn memory_spaces() {
    let mut x = counting();
    let (flash, holes) = read(&mut x, "flash", 0xFF_0000, 3).unwrap();
    assert_eq!((flash.as_slice(), holes.len()), (&[0xb8, 0x00, 0x00][..], 0));
    assert_eq!(write(&mut x, "ram", 0x100, &[1, 2, 3]), Some(3));
    assert_eq!(read(&mut x, "physical", 0x100, 3).unwrap().0, [1, 2, 3]);
    assert_eq!(
        read(&mut x, "x86", 0x100, 3).unwrap().0,
        [1, 2, 3],
        "paging off: linear is physical"
    );
    assert_eq!(write(&mut x, "flash", 0, &[0]), Some(0), "flash is read-only");
    let (_, holes) = read(&mut x, "physical", 0xFEF0_0000, 4).unwrap();
    assert_eq!(holes, [(0, 4)], "the NIC: unreadable");
    assert_eq!(read(&mut x, "eeprom", 0, 256).unwrap().0.len(), 256);
    assert!(read(&mut x, "nowhere", 0, 1).is_none());
}

#[test]
fn registers_and_disassembly() {
    let mut x = counting();
    assert!(write_register(&mut x, "ebx", 0x1234));
    assert_eq!(read_register(&x, "ebx"), Some(0x1234));
    assert_eq!(read_register(&x, "cs"), Some(0xF000));
    assert!(read_register(&x, "xmm9").is_none());
    let mut d = Debugger::new();
    d.run_to(CODE);
    d.run(&mut x, 1000);
    let code = disassemble(&mut x, CODE, 4);
    let texts: Vec<&str> = code.iter().map(|i| i.text.as_str()).collect();
    assert_eq!(texts, ["mov ax, 0x0", "inc ax", "inc ax", "jmp 0x3"]);
    assert_eq!((code[3].flow, code[3].target), (Flow::Jump, Some(3)));
}
