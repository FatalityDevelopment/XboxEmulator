//! The debugger engine on a console booting test programs from flash.

use xbox_debug::{
    Access, Debugger, Flow, PauseReason, PointKind, PointSpec, disassemble, pc, read,
    read_register, write, write_register,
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
    assert!(write_register(&mut x, "ebx", &[0x34, 0x12]));
    assert_eq!(read_register(&x, "ebx"), Some(vec![0x34, 0x12, 0, 0]));
    assert_eq!(read_register(&x, "cs"), Some(vec![0x00, 0xF0]));
    assert!(read_register(&x, "xmm9").is_none());
    assert!(!write_register(&mut x, "cr2", &[1]), "read-only");
    // The wide ones: XMM (128 bits) and ST0 (80 bits).
    let xmm: Vec<u8> = (1..=16).collect();
    assert!(write_register(&mut x, "xmm3", &xmm));
    assert_eq!(read_register(&x, "xmm3"), Some(xmm));
    let st = [1, 2, 3, 4, 5, 6, 7, 0x80, 0xFF, 0x3F];
    assert!(write_register(&mut x, "st0", &st));
    assert_eq!(read_register(&x, "st0").as_deref(), Some(&st[..]));
    assert!(write_register(&mut x, "dr7", &[0x55]));
    assert_eq!(read_register(&x, "dr7"), Some(vec![0x55, 0, 0, 0]));
    let mut d = Debugger::new();
    d.run_to(CODE);
    d.run(&mut x, 1000);
    let code = disassemble(&mut x, CODE, 4);
    let texts: Vec<&str> = code.iter().map(|i| i.text.as_str()).collect();
    assert_eq!(texts, ["mov ax, 0x0", "inc ax", "inc ax", "jmp 0x3"]);
    assert_eq!((code[3].flow, code[3].target), (Flow::Jump, Some(3)));
}

/// A flat protected-mode loop in RAM at 0x1_0000 (inc eax; inc ebx; jmp
/// back), with the JIT on or off.
fn protected_loop(jit: bool) -> Xbox {
    use xbox_cpu::{Seg, Segment, cr0, reg};
    let mut x = Xbox::new(Machine::new(64, vec![0xF4; FLASH], None));
    x.machine.ram_mut()[0x1_0000..0x1_0004].copy_from_slice(&[0x40, 0x43, 0xEB, 0xFC]);
    x.cpu.set_cr0(cr0::PE);
    x.cpu.set_segment(Seg::Cs, Segment::flat_code(8));
    for seg in [Seg::Ds, Seg::Es, Seg::Ss, Seg::Fs, Seg::Gs] {
        x.cpu.set_segment(seg, Segment::flat_data(0x10));
    }
    x.cpu.set_eip(0x1_0000);
    x.cpu.set_reg(reg::ESP, 0x8000);
    x.cpu.set_jit(jit);
    x
}

#[test]
fn with_the_jit_breakpoints_stop_where_the_interpreter_does() {
    let stop = |jit: bool| {
        let mut x = protected_loop(jit);
        let mut d = Debugger::new();
        // Free running: blocks compile and run.
        d.run(&mut x, 100_000);
        // Armed: the interpreter runs to the breakpoint.
        let b = d.set_breakpoint(0x1_0001, false, 0, String::new());
        d.run(&mut x, 100_000);
        let p = d.paused().expect("paused").clone();
        assert_eq!((p.reason, p.breakpoint, p.pc), (PauseReason::Breakpoint, Some(b.id), 0x1_0001));
        // Disarmed, free again.
        assert!(d.remove_breakpoint(b.id));
        d.resume();
        d.run(&mut x, 50_000);
        (x.cpu.reg(0), x.cpu.reg(3), x.cycles(), x.cpu.eip(), x.cpu.jit_blocks())
    };
    let (interpreted, compiled) = (stop(false), stop(true));
    let state = |s: (u32, u32, u64, u32, usize)| (s.0, s.1, s.2, s.3);
    assert_eq!(state(interpreted), state(compiled));
    assert!(compiled.4 > 0, "blocks ran");
    assert_eq!(interpreted.4, 0);
}

/// mov ax, 0; then forever: inc ax; mov [0x500], ax.
fn storing() -> Xbox {
    xbox(&[
        &[0xb8, 0x00, 0x00], // mov ax, 0
        &[0x40],             // inc ax
        &[0xa3, 0x00, 0x05], // mov word ptr [0x500], ax
        &[0xeb, 0xfa],       // jmp to the inc
    ])
}

fn point(kind: PointKind, address: u32, length: u32, condition: &str) -> PointSpec {
    PointSpec {
        kind,
        address,
        length,
        temporary: false,
        hit_target: 0,
        condition: condition.into(),
        log: None,
        label: String::new(),
    }
}

#[test]
fn watchpoints_pause_after_the_access() {
    let mut x = storing();
    let mut d = Debugger::new();
    let w = d.set_point(point(PointKind::Write, 0x500, 2, "")).unwrap();
    d.run(&mut x, 10_000);
    let p = d.paused().expect("paused").clone();
    assert_eq!((p.reason, p.breakpoint), (PauseReason::Watchpoint, Some(w.id)));
    assert_eq!(
        p.access,
        Some(Access { address: 0x500, size: 2, value: 1, write: true, pc: CODE + 4 })
    );
    assert_eq!(p.pc, CODE + 7, "after the store");
    // A read watchpoint on it sees nothing: the program only writes.
    d.remove_breakpoint(w.id);
    d.set_point(point(PointKind::Read, 0x500, 2, "")).unwrap();
    d.resume();
    d.run(&mut x, 2_000);
    assert!(d.paused().is_none());
}

#[test]
fn conditions_pick_the_hit() {
    let mut x = storing();
    let mut d = Debugger::new();
    d.set_point(point(PointKind::Write, 0x500, 2, "value == 5")).unwrap();
    d.run(&mut x, 10_000);
    assert_eq!(d.paused().unwrap().access.unwrap().value, 5);
    let mut x = storing();
    let mut d = Debugger::new();
    let b = d.set_point(point(PointKind::Execute, CODE + 4, 1, "(eax & 0xFFFF) == 3")).unwrap();
    d.run(&mut x, 10_000);
    let p = d.paused().unwrap();
    assert_eq!((p.reason, p.breakpoint), (PauseReason::Breakpoint, Some(b.id)));
    assert_eq!(x.cpu.reg(0) & 0xFFFF, 3);
    assert_eq!(d.breakpoints()[0].hits, 1, "the false ones are not hits");
    assert!(d.set_point(point(PointKind::Execute, 0, 1, "r0 == 1")).is_err());
    assert!(d.set_point(point(PointKind::Execute, 0, 1, "u8[vram:0] == 1")).is_err());
    assert!(
        d.set_point(point(PointKind::Execute, 0, 1, "value == 1")).is_err(),
        "watchpoints only"
    );
}

#[test]
fn log_points_log_and_run_on() {
    let mut x = storing();
    let mut d = Debugger::new();
    let spec = PointSpec {
        log: Some("ax={eax & 0xFFFF}".into()),
        ..point(PointKind::Write, 0x500, 2, "")
    };
    let w = d.set_point(spec).unwrap();
    d.run(&mut x, 200);
    assert!(d.paused().is_none(), "log points do not stop");
    let logs: Vec<String> = d
        .take_events()
        .into_iter()
        .filter_map(|e| match e {
            xbox_debug::Event::Logged { id, message, access, .. } if id == w.id => {
                assert!(access.is_some());
                Some(message)
            }
            _ => None,
        })
        .collect();
    assert!(logs.len() > 2, "{logs:?}");
    assert_eq!(&logs[..2], ["ax=0x1", "ax=0x2"]);
    assert_eq!(d.breakpoints()[0].hits, logs.len() as u64);
}

#[test]
fn traces_record_without_stopping() {
    use xbox_debug::trace::TraceKind;
    let mut x = storing();
    let mut d = Debugger::new();
    let id = d.start_trace(TraceKind::Access, vec![(0x500, 0x502)], 3);
    d.run(&mut x, 300);
    assert!(d.paused().is_none());
    let t = d.trace(id).unwrap();
    assert_eq!(t.records.len(), 3, "the limit");
    assert_eq!(t.records[1].access.unwrap().value, 2);
    assert_eq!(t.records[1].pc, CODE + 4);
    assert_eq!(d.stop_trace(id), Some(3));

    let id = d.start_trace(TraceKind::Execution, vec![(CODE + 3, CODE + 7)], 0);
    d.run(&mut x, 100);
    let t = d.trace(id).unwrap();
    assert!(t.records.iter().all(|r| r.pc == CODE + 3 || r.pc == CODE + 4), "only the range");
    let (inc, store) = (t.coverage[&(CODE + 3)], t.coverage[&(CODE + 4)]);
    assert!(inc > 10 && inc.abs_diff(store) <= 1, "{inc} {store}");
}
