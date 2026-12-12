//! Lowering decoded x86 instructions to the backend's operations.
//!
//! Each instruction becomes a run of [`Op`]s on the state slots (see
//! [`super::slot`]): registers are loaded from their slots, computed in
//! 64-bit temporaries holding zero-extended values and stored back. An
//! instruction keeps the interpreter's order: every memory access comes
//! before anything it commits, and at most one access writes memory, the
//! last. So when an access faults, the state is exactly as before the
//! instruction and the block leaves for the runtime to deliver the fault.
//!
//! Memory (the softmmu): segments are flat, which the block's entry
//! checks, so an operand's offset is its linear address. It is looked up
//! inline in the TLB's fast entries (the second memory); a hit gives a
//! physical address in RAM (the memory). An access whose last byte is on
//! another page misses, as the compared tag is that of its last byte. A
//! miss calls a helper ([`super::helper`]), which walks the page tables,
//! reaches devices, fills the fast entry, or reports a fault. A helper
//! that wrote code, or whose device access raised an interrupt or asked
//! for the run loop, makes the block stop after the instruction, so the
//! run loop sees it as after an interpreted one.
//!
//! Instructions the lowering does not spell out but the interpreter's
//! decoded-instruction path runs ([`crate::icache`]) call the `EXEC`
//! helper, which runs that one instruction on the CPU.
//!
//! Flags: the arithmetic flags stay in the interpreter's lazy form (see
//! [`crate::flags`]): an instruction stores its operands and result in
//! four slots, and the mode it leaves them in is known here at compile
//! time (as QEMU's translator knows `cc_op`), so a condition becomes a few
//! operations on those slots. The mode is written to its two slots only
//! where the block leaves or calls `EXEC`. A block that reads flags before
//! setting any (their mode then known only when it runs) first turns them
//! into their explicit form itself ([`Lower::materialize`]).
//!
//! Time: a block subtracts its length from the budget slot on entry and
//! refuses to start if that goes negative; an exit before its end gives
//! back what did not run. So chained blocks never pass a device deadline.

mod x87;

use xbox_jit::{Label, Op, Region, Temp, Width};

use super::{helper, slot};
use crate::decode::{Form, Mem, NO_REG, Size};
use crate::flags::lazy;
use crate::icache::{Decoded, Kind};
use crate::mmu::TLB_SIZE;

/// The result a block returns: the next EIP in bits 0–31 and what kind
/// of exit it was in bits 40–43 (bits 44–63 are the backend's link index
/// of an unlinked exit).
pub(super) mod exit {
    /// Go on: the next block may run.
    pub(crate) const NEXT: u64 = 0;
    /// Stop after the instruction: it wrote code, or a device it touched
    /// raised an interrupt or wants the run loop.
    pub(crate) const STOP: u64 = 1 << 40;
    /// The instruction at the EIP faulted: the runtime delivers the fault
    /// the helper noted.
    pub(crate) const FAULT: u64 = 2 << 40;
    /// The block did not start: too little budget.
    pub(crate) const REFUSED: u64 = 3 << 40;
    /// The instruction at the EIP needs the interpreter (it jumps past
    /// the code segment's limit and faults there); none of it ran.
    pub(crate) const REDO: u64 = 4 << 40;
    /// The kind bits.
    pub(crate) const KIND: u64 = 0xF << 40;
}

/// An instruction to compile.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Insn {
    pub(crate) d: Decoded,
    /// Its EIP.
    pub(crate) eip: u32,
}

impl Insn {
    pub(crate) fn next(&self) -> u32 {
        self.eip.wrapping_add(u32::from(self.d.len))
    }
}

/// An instruction as compiled: inline, or through `EXEC` as entry `exec`
/// of the runtime's table.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Compiled {
    pub(crate) insn: Insn,
    pub(crate) exec: Option<u32>,
    /// The `EXEC` helper may decline to run it (it runs on into a page
    /// mapped elsewhere now): the block then leaves before it.
    pub(crate) redo: bool,
    /// A REP string instruction: when the helper says its loop is not
    /// done, the block leaves at it (counted as run).
    pub(crate) repeat: bool,
}

/// How the front end compiles an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum How {
    /// Spelled out in operations.
    Inline,
    /// Through the `EXEC` helper.
    Exec,
    /// Not at all: the block ends before it, and the interpreter runs it.
    Not,
}

/// Whether `d` changes EIP other than by falling through.
pub(super) fn ends_block(d: &Decoded) -> bool {
    matches!(d.kind, Kind::Jcc(_) | Kind::Jmp | Kind::Call | Kind::Ret | Kind::CallRm | Kind::JmpRm)
}

/// How the front end compiles `d` (in a flat 32-bit code segment).
pub(super) fn how(d: &Decoded) -> How {
    let p = &d.p;
    if p.lock || d.kind == Kind::Ud {
        return How::Not;
    }
    if ends_block(d) {
        // Control flow is always inline, so the block knows its exits.
        let flat = match &d.rm {
            Form::Mem(m) => flat_memory(m),
            Form::Reg(_) => true,
        };
        return if p.opsize32 && p.addr32 && flat { How::Inline } else { How::Not };
    }
    if let Form::Mem(m) = &d.rm
        && (!p.addr32 || !flat_memory(m))
    {
        return How::Exec;
    }
    match d.kind {
        Kind::Shift if !matches!(d.reg, 4..=7) => How::Exec,
        Kind::ShiftCl | Kind::X87(_) | Kind::MovQ(_) => How::Exec,
        Kind::Group3 if d.reg > 3 => How::Exec,
        Kind::Push | Kind::PushImm | Kind::Pop if d.size == Size::Byte => How::Not,
        Kind::Leave if d.size != Size::Dword => How::Exec,
        _ => How::Inline,
    }
}

/// Whether a memory operand goes through a segment the block's entry
/// checks to be flat.
fn flat_memory(m: &Mem) -> bool {
    m.addr32 && matches!(m.seg, crate::Seg::Ds | crate::Seg::Es | crate::Seg::Ss)
}

// Temporaries, by role. Calls clobber those below `KEPT`.
/// TLB lookup scratch.
const TLB_A: Temp = Temp(0);
const TLB_B: Temp = Temp(1);
/// The physical address of an access.
const PHYS: Temp = Temp(2);
/// Scratch.
const X: Temp = Temp(3);
const Y: Temp = Temp(4);
const Z: Temp = Temp(5);
/// The first operand.
const A: Temp = Temp(6);
/// The second operand.
const B: Temp = Temp(7);
/// The result.
const R: Temp = Temp(8);
/// The linear address of an access.
const LIN: Temp = Temp(9);

/// How the arithmetic flags are held at a point of the block, as the
/// interpreter's lazy modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// As on entry: in the slots as the CPU or the previous block left
    /// them, in a mode known only at run time. Read only through the
    /// explicit form the block makes first.
    Entry,
    /// A [`lazy`] code and the operand size.
    Lazy(u8, Size),
}

/// The lowered block.
pub(super) struct Lowered {
    pub(super) ops: Vec<Op>,
}

/// An exit stub, emitted after the code.
struct Exit {
    label: Label,
    mode: Mode,
    /// The result, kind included.
    value: u64,
    /// Instructions of the block that did not run, given back to the
    /// budget.
    unrun: usize,
    /// A link exit (a constant target on the block's page).
    chain: bool,
}

struct Lower {
    ops: Vec<Op>,
    /// Slow paths, placed after the block's instructions so the paths
    /// they leave are dense in the host's instruction cache (see
    /// [`Lower::cold`]).
    cold: Vec<Op>,
    mode: Mode,
    entry_flags: bool,
    exits: Vec<Exit>,
    next_label: u16,
    /// The block's first EIP and length.
    start: u32,
    count: usize,
    /// The code segment's limit.
    limit: u32,
    /// The current instruction: its index, the flags before it, its
    /// fault exit (made on first use) and whether it called a helper.
    index: usize,
    mode_before: Mode,
    fault: Option<Label>,
    called: bool,
    /// The block may write memory (a store or an `EXEC`).
    stores: bool,
    /// No exit chains (the block ends after an STI's next instruction:
    /// the dispatch loop must look at interrupts).
    unchained: bool,
}

/// Lowers the block `insns`, for a code segment of limit `limit`; with
/// `unchained`, none of its exits are linked to other blocks.
pub(super) fn lower(insns: &[Compiled], limit: u32, unchained: bool) -> Lowered {
    let start = insns.first().map_or(0, |i| i.insn.eip);
    let mut l = Lower {
        ops: Vec::with_capacity(insns.len() * 40),
        cold: Vec::new(),
        mode: Mode::Entry,
        entry_flags: false,
        exits: Vec::new(),
        next_label: 0,
        start,
        count: insns.len(),
        limit,
        index: 0,
        mode_before: Mode::Entry,
        fault: None,
        called: false,
        stores: false,
        unchained,
    };
    l.prologue();
    let body = l.ops.len();
    for (i, insn) in insns.iter().enumerate() {
        l.index = i;
        l.mode_before = l.mode;
        l.fault = None;
        l.called = false;
        l.instruction(insn);
        if !ends_block(&insn.insn.d) {
            let next = insn.insn.next();
            if l.called {
                let stop = l.exit(next, exit::STOP, i + 1, false);
                l.push(Op::Load(X, slot::END));
                l.push(Op::JumpIfNotZero(X, stop));
            }
            if i + 1 == insns.len() {
                let chain = l.same_page(next);
                let out = l.exit(next, exit::NEXT, i + 1, chain);
                l.push(Op::Jump(out));
            }
        }
    }
    // The slow paths, after the last instruction (which never falls
    // through: it jumps to an exit).
    let cold = std::mem::take(&mut l.cold);
    l.ops.extend(cold);
    // The registers the block writes (state slots below 8).
    let mut written = [false; 8];
    for op in &l.ops {
        if let Op::Store(s, _) = *op
            && s < slot::REGS + 8
        {
            written[s - slot::REGS] = true;
        }
    }
    let written: Vec<usize> = (0..8).filter(|&r| written[r]).collect();
    if !l.stores && l.exits.iter().any(|e| e.chain && e.value as u32 == start) {
        // A loop back to itself that writes no memory: note the registers
        // it writes, to compare on the way back.
        let save: Vec<Op> = written
            .iter()
            .flat_map(|&r| [Op::Load(X, slot::REGS + r), Op::Store(slot::SAVED + r, X)])
            .collect();
        l.ops.splice(body..body, save);
    }
    for e in std::mem::take(&mut l.exits) {
        l.push(Op::Label(e.label));
        l.flag_stores(e.mode);
        if e.unrun != 0 {
            l.push(Op::Load(X, slot::BUDGET));
            l.push(Op::AddConst(X, e.unrun as i32));
            l.push(Op::Store(slot::BUDGET, X));
        }
        if e.chain && !l.unchained {
            if !l.stores && e.value as u32 == start {
                // Back to itself, having written no memory: if no register
                // changed either, the iteration changed nothing and the
                // loop is spinning; return so the dispatch loop sees it.
                let back = l.label();
                l.push(Op::Const(Z, 0));
                for &r in &written {
                    l.push(Op::Load(X, slot::REGS + r));
                    l.push(Op::Load(Y, slot::SAVED + r));
                    l.push(Op::Xor(X, Y));
                    l.push(Op::Or(Z, X));
                }
                l.push(Op::JumpIfZero(Z, back));
                l.push(Op::Link(e.value));
                l.push(Op::Label(back));
                l.push(Op::Const(X, e.value));
                l.push(Op::Return(X));
            } else if !l.stores {
                // A block that writes nothing and read a device returns
                // rather than chaining: it may be spinning on the device,
                // which the dispatch loop watches for.
                let back = l.label();
                l.push(Op::Load(X, slot::DEVICE));
                l.push(Op::JumpIfNotZero(X, back));
                l.push(Op::Link(e.value));
                l.push(Op::Label(back));
                l.push(Op::Const(X, e.value));
                l.push(Op::Return(X));
            } else {
                l.push(Op::Link(e.value));
            }
        } else if e.value & exit::KIND == exit::NEXT && !l.unchained {
            // To another page: through the dispatch table.
            l.push(Op::Const(X, e.value));
            l.push(Op::Dispatch(X));
        } else {
            l.push(Op::Const(X, e.value));
            l.push(Op::Return(X));
        }
    }
    if l.entry_flags {
        // The block reads flags it has not set: make them explicit first.
        let ops = l.materialize();
        l.ops.splice(body..body, ops);
    }
    Lowered { ops: l.ops }
}

/// The access width of an operand size.
fn width(size: Size) -> Width {
    match size {
        Size::Byte => Width::Byte,
        Size::Word => Width::Half,
        Size::Dword => Width::Word,
    }
}

impl Lower {
    fn label(&mut self) -> Label {
        // Labels from 0x8000 are the exits'.
        self.next_label += 1;
        Label(self.next_label)
    }

    fn push(&mut self, op: Op) {
        self.ops.push(op);
    }

    fn same_page(&self, eip: u32) -> bool {
        (eip ^ self.start) & !0xFFF == 0
    }

    /// An exit to `eip` of `kind` after `done` instructions, with the flags
    /// as they are now (emitted after the code).
    fn exit(&mut self, eip: u32, kind: u64, done: usize, chain: bool) -> Label {
        let label = Label(0x8000 + self.exits.len() as u16);
        let value = u64::from(eip) | kind;
        let unrun = self.count - done;
        self.exits.push(Exit { label, mode: self.mode, value, unrun, chain });
        label
    }

    /// The current instruction's fault exit: before it, the flags as they
    /// were.
    fn fault_exit(&mut self, eip: u32) -> Label {
        if let Some(label) = self.fault {
            return label;
        }
        let mode = std::mem::replace(&mut self.mode, self.mode_before);
        let label = self.exit(eip, exit::FAULT, self.index, false);
        self.mode = mode;
        self.fault = Some(label);
        label
    }

    /// Leaves for the interpreter, before the instruction at `eip`, if the
    /// jump target in `t` (kept by calls) is past the code segment's limit.
    fn check_target(&mut self, t: Temp, eip: u32) {
        if self.limit == u32::MAX {
            return;
        }
        let mode = std::mem::replace(&mut self.mode, self.mode_before);
        let redo = self.exit(eip, exit::REDO, self.index, false);
        self.mode = mode;
        self.push(Op::Const(X, u64::from(self.limit)));
        self.push(Op::SetLessUnsigned(X, t));
        self.push(Op::JumpIfNotZero(X, redo));
    }

    /// The budget check: subtract the block's length, or refuse.
    fn prologue(&mut self) {
        let refused = Label(0x7FFF);
        self.push(Op::Load(X, slot::BUDGET));
        self.push(Op::AddConst(X, -(self.count as i32)));
        self.push(Op::Const(Y, 0));
        self.push(Op::Move(Z, X));
        self.push(Op::SetLess(Z, Y));
        let go = self.label();
        self.push(Op::JumpIfZero(Z, go));
        self.push(Op::Label(refused));
        self.push(Op::Const(X, u64::from(self.start) | exit::REFUSED));
        self.push(Op::Return(X));
        self.push(Op::Label(go));
        self.push(Op::Store(slot::BUDGET, X));
    }

    /// Writes the flag mode to its slots, if the block changed it.
    fn flag_stores(&mut self, mode: Mode) {
        if let Mode::Lazy(code, size) = mode {
            self.push(Op::Const(Y, u64::from(code)));
            self.push(Op::Store(slot::FLAG_OP, Y));
            self.push(Op::Const(Y, u64::from(size.bytes())));
            self.push(Op::Store(slot::FLAG_SIZE, Y));
        }
    }

    /// Masks `t` to `size`.
    fn mask(&mut self, t: Temp, size: Size) {
        match size {
            Size::Byte => self.push(Op::AndConst(t, 0xFF)),
            Size::Word => self.push(Op::AndConst(t, 0xFFFF)),
            Size::Dword => self.push(Op::ZeroExtend32(t)),
        }
    }

    /// Sign-extends `t` (masked to `size`) to 64 bits.
    fn sext(&mut self, t: Temp, size: Size) {
        let shift = 64 - size.bits() as u8;
        self.push(Op::ShiftLeft(t, shift));
        self.push(Op::ShiftRightArithmetic(t, shift));
    }

    /// `t` = register `r` of `size` (as [`crate::Cpu::get`]).
    fn read_reg(&mut self, t: Temp, size: Size, r: u8) {
        let r = usize::from(r);
        match size {
            Size::Byte if r >= 4 => {
                self.push(Op::Load(t, slot::REGS + r - 4));
                self.push(Op::ShiftRight(t, 8));
                self.push(Op::AndConst(t, 0xFF));
            }
            _ => {
                self.push(Op::Load(t, slot::REGS + r));
                if size != Size::Dword {
                    self.mask(t, size);
                }
            }
        }
    }

    /// Register `r` of `size` = `t` (as [`crate::Cpu::set`]); uses `X`
    /// and `Y`.
    fn write_reg(&mut self, size: Size, r: u8, t: Temp) {
        let r = usize::from(r);
        if size == Size::Dword {
            self.push(Op::Move(X, t));
            self.push(Op::ZeroExtend32(X));
            self.push(Op::Store(slot::REGS + r, X));
            return;
        }
        let (r, keep, shift) = match size {
            Size::Byte if r >= 4 => (r - 4, !0xFF00, 8),
            Size::Byte => (r, !0xFF, 0),
            _ => (r, !0xFFFF, 0),
        };
        self.push(Op::Load(X, slot::REGS + r));
        self.push(Op::AndConst(X, keep));
        self.push(Op::Move(Y, t));
        self.mask(Y, size);
        if shift != 0 {
            self.push(Op::ShiftLeft(Y, shift));
        }
        self.push(Op::Or(X, Y));
        self.push(Op::Store(slot::REGS + r, X));
    }

    /// `LIN` = the offset (and, segments being flat, the linear address)
    /// of `m`.
    fn address(&mut self, m: &Mem) {
        if m.base == NO_REG {
            self.push(Op::Const(LIN, u64::from(m.disp)));
        } else {
            self.push(Op::Load(LIN, slot::REGS + usize::from(m.base)));
            if m.disp != 0 {
                self.push(Op::AddConst(LIN, m.disp as i32));
            }
        }
        if m.index != NO_REG {
            self.push(Op::Load(X, slot::REGS + usize::from(m.index)));
            if m.scale != 0 {
                self.push(Op::ShiftLeft(X, m.scale));
            }
            self.push(Op::Add(LIN, X));
        }
        self.push(Op::ZeroExtend32(LIN));
    }

    /// The inline TLB lookup: `PHYS` = the RAM address of a `size` access
    /// at `LIN`, or a jump to `miss`.
    fn lookup(&mut self, size: Size, write: bool, miss: Label) {
        self.lookup_bytes(size.bytes() as usize, write, miss);
    }

    /// [`Self::lookup`] for an access of `bytes` (1 to 8).
    fn lookup_bytes(&mut self, bytes: usize, write: bool, miss: Label) {
        // The entry for LIN's page.
        self.push(Op::Move(TLB_A, LIN));
        self.push(Op::ShiftRight(TLB_A, 12));
        self.push(Op::AndConst(TLB_A, TLB_SIZE as i32 - 1));
        self.push(Op::ShiftLeft(TLB_A, 3));
        if write {
            self.push(Op::AddConst(TLB_A, TLB_SIZE as i32 * 8));
        }
        self.push(Op::LoadMemory {
            temp: TLB_A,
            address: TLB_A,
            width: Width::Double,
            signed: false,
            region: Region::Second,
        });
        // The tag of the access's last byte (bit 32 set when it wraps).
        self.push(Op::Move(TLB_B, LIN));
        if bytes > 1 {
            self.push(Op::AddConst(TLB_B, bytes as i32 - 1));
        }
        self.push(Op::AndConst(TLB_B, -0x1000));
        self.push(Op::AddConst(TLB_B, 1));
        self.push(Op::Move(PHYS, TLB_A));
        self.push(Op::ZeroExtend32(PHYS));
        self.push(Op::Xor(PHYS, TLB_B));
        self.push(Op::JumpIfNotZero(PHYS, miss));
        self.push(Op::Move(PHYS, TLB_A));
        self.push(Op::ShiftRight(PHYS, 32));
        self.push(Op::Move(TLB_B, LIN));
        self.push(Op::AndConst(TLB_B, 0xFFF));
        self.push(Op::Add(PHYS, TLB_B));
    }

    /// The meta argument of a helper call (see [`helper`]).
    fn meta(&self, bytes: u32) -> u64 {
        u64::from(bytes) | ((self.index as u64) << 8) | ((self.count as u64) << 16)
    }

    /// After a helper call returning `t` (not `X` or `Y`): leave on a
    /// fault, note a stop.
    fn status(&mut self, t: Temp, eip: u32) {
        debug_assert!(t != X && t != Y);
        self.called = true;
        let fault = self.fault_exit(eip);
        self.push(Op::Move(X, t));
        self.push(Op::ShiftRight(X, 33));
        self.push(Op::JumpIfNotZero(X, fault));
        self.push(Op::Move(X, t));
        self.push(Op::ShiftRight(X, 32));
        self.push(Op::Load(Y, slot::END));
        self.push(Op::Or(Y, X));
        self.push(Op::Store(slot::END, Y));
    }

    /// `t` (kept by calls) = the `size` bytes at `LIN`.
    fn load(&mut self, t: Temp, size: Size, eip: u32) {
        let (slow, done) = (self.label(), self.label());
        self.lookup(size, false, slow);
        self.push(Op::LoadChecked {
            temp: t,
            address: PHYS,
            width: width(size),
            region: Region::Main,
            outside: slow,
        });
        self.push(Op::Label(done));
        self.cold(|l| {
            l.push(Op::Label(slow));
            l.push(Op::Const(X, l.meta(size.bytes())));
            l.push(Op::Call { helper: helper::LOAD, args: [LIN, X, X], result: t });
            l.status(t, eip);
            l.push(Op::ZeroExtend32(t));
            l.push(Op::Jump(done));
        });
    }

    /// Emits `f`'s operations among the slow paths, after the block's
    /// instructions: a path the fast one jumps to and that jumps back.
    fn cold(&mut self, f: impl FnOnce(&mut Self)) {
        std::mem::swap(&mut self.ops, &mut self.cold);
        f(self);
        std::mem::swap(&mut self.ops, &mut self.cold);
    }

    /// The `size` bytes at `LIN` = `t`.
    fn store(&mut self, size: Size, t: Temp, eip: u32) {
        // Noted for the spin detection (see `slot::WROTE`).
        self.stores = true;
        self.push(Op::Const(X, 1));
        self.push(Op::Store(slot::WROTE, X));
        let (slow, done) = (self.label(), self.label());
        self.lookup(size, true, slow);
        self.push(Op::StoreChecked {
            value: t,
            address: PHYS,
            width: width(size),
            region: Region::Main,
            outside: slow,
        });
        self.push(Op::Label(done));
        self.cold(|l| {
            l.push(Op::Label(slow));
            l.push(Op::Const(X, l.meta(size.bytes())));
            l.push(Op::Call { helper: helper::STORE, args: [LIN, t, X], result: Z });
            l.status(Z, eip);
            l.push(Op::Jump(done));
        });
    }

    /// `t` = the `r/m` operand.
    fn read_rm(&mut self, t: Temp, size: Size, rm: &Form, eip: u32) {
        match rm {
            Form::Reg(r) => self.read_reg(t, size, *r),
            Form::Mem(m) => {
                self.address(m);
                self.load(t, size, eip);
            }
        }
    }

    /// Writes `t` to the `r/m` operand; a memory operand's address is in
    /// `LIN` already when `addressed`.
    fn write_rm(&mut self, size: Size, rm: &Form, t: Temp, addressed: bool, eip: u32) {
        match rm {
            Form::Reg(r) => self.write_reg(size, *r, t),
            Form::Mem(m) => {
                if !addressed {
                    self.address(m);
                }
                self.store(size, t, eip);
            }
        }
    }

    /// Stores the lazy fields (`R` is the result); the mode becomes `code`
    /// of `size`.
    fn set_flags(&mut self, code: u8, size: Size, ab: bool, aux: Option<Temp>) {
        self.push(Op::Store(slot::FLAG_RES, R));
        if ab {
            self.push(Op::Store(slot::FLAG_A, A));
            self.push(Op::Store(slot::FLAG_B, B));
        }
        if let Some(aux) = aux {
            self.push(Op::Store(slot::FLAG_AUX, aux));
        }
        self.mode = Mode::Lazy(code, size);
    }

    /// Operations that turn the lazy flags in the slots, whatever their
    /// mode (known only when the block runs), into the explicit form, as
    /// `Flags::arith` computes it. Spliced at the start of a block that
    /// reads flags before setting any: nothing before that read changed
    /// them, so they are the same flags in another form.
    fn materialize(&mut self) -> Vec<Op> {
        use crate::eflags::{AF, ARITH, CF, OF};
        let (op, res, t, u, v, w) = (TLB_A, TLB_B, PHYS, X, Y, Z);
        let (acc, shift) = (A, B);
        let (not_explicit, arith, sub, add_cf, sub_cf, done) =
            (self.label(), self.label(), self.label(), self.label(), self.label(), self.label());
        let mut o = vec![
            Op::Load(op, slot::FLAG_OP),
            Op::Const(t, u64::from(lazy::EXPLICIT)),
            Op::Move(u, op),
            Op::Xor(u, t),
            Op::JumpIfNotZero(u, not_explicit),
            Op::Load(acc, slot::FLAG_AUX),
            Op::AndConst(acc, ARITH as i32),
            Op::Jump(done),
            Op::Label(not_explicit),
            // The sign bit's position: size × 8 − 1.
            Op::Load(shift, slot::FLAG_SIZE),
            Op::ShiftLeft(shift, 3),
            Op::AddConst(shift, -1),
            Op::Load(res, slot::FLAG_RES),
            // ZF, SF.
            Op::Move(u, res),
            Op::Const(v, 1),
            Op::SetLessUnsigned(u, v),
            Op::ShiftLeft(u, 6),
            Op::Move(acc, u),
            Op::Move(u, res),
            Op::ShiftRightBy(u, shift),
            Op::AndConst(u, 1),
            Op::ShiftLeft(u, 7),
            Op::Or(acc, u),
            // PF: even parity of the low byte.
            Op::Move(u, res),
            Op::AndConst(u, 0xFF),
        ];
        for s in [4, 2, 1] {
            o.extend([Op::Move(v, u), Op::ShiftRight(v, s), Op::Xor(u, v)]);
        }
        o.extend([
            Op::AndConst(u, 1),
            Op::Const(v, 1),
            Op::Xor(u, v),
            Op::ShiftLeft(u, 2),
            Op::Or(acc, u),
            // STORED: CF, OF and AF are in aux.
            Op::Const(t, u64::from(lazy::STORED)),
            Op::Move(u, op),
            Op::Xor(u, t),
            Op::JumpIfNotZero(u, arith),
            Op::Load(u, slot::FLAG_AUX),
            Op::AndConst(u, (CF | OF | AF) as i32),
            Op::Or(acc, u),
            Op::Jump(done),
            Op::Label(arith),
            Op::Load(v, slot::FLAG_A),
            Op::Load(w, slot::FLAG_B),
            // AF: bit 4 of a ^ b ^ res.
            Op::Move(u, v),
            Op::Xor(u, w),
            Op::Xor(u, res),
            Op::AndConst(u, 0x10),
            Op::Or(acc, u),
            // SUB and SBB have bit 1 of the code set.
            Op::Move(u, op),
            Op::AndConst(u, 2),
            Op::JumpIfNotZero(u, sub),
            // ADD, ADC: OF from (a ^ res) & (b ^ res); CF: res < a, or
            // res == a with a carry in.
            Op::Move(u, v),
            Op::Xor(u, res),
            Op::Move(t, w),
            Op::Xor(t, res),
            Op::And(u, t),
            Op::ShiftRightBy(u, shift),
            Op::AndConst(u, 1),
            Op::ShiftLeft(u, 11),
            Op::Or(acc, u),
            Op::Move(u, res),
            Op::SetLessUnsigned(u, v),
            Op::Move(t, op),
            Op::AndConst(t, 1),
            Op::JumpIfZero(t, add_cf),
            Op::Move(t, res),
            Op::Xor(t, v),
            Op::Const(w, 1),
            Op::SetLessUnsigned(t, w),
            Op::Load(w, slot::FLAG_AUX),
            Op::And(t, w),
            Op::Or(u, t),
            Op::Label(add_cf),
            Op::Or(acc, u),
            Op::Jump(done),
            // SUB, SBB: OF from (a ^ b) & (a ^ res); CF: a < b, or a == b
            // with a borrow in.
            Op::Label(sub),
            Op::Move(u, v),
            Op::Xor(u, w),
            Op::Move(t, v),
            Op::Xor(t, res),
            Op::And(u, t),
            Op::ShiftRightBy(u, shift),
            Op::AndConst(u, 1),
            Op::ShiftLeft(u, 11),
            Op::Or(acc, u),
            Op::Move(u, v),
            Op::SetLessUnsigned(u, w),
            Op::Move(t, op),
            Op::AndConst(t, 1),
            Op::JumpIfZero(t, sub_cf),
            Op::Move(t, v),
            Op::Xor(t, w),
            Op::Const(w, 1),
            Op::SetLessUnsigned(t, w),
            Op::Load(w, slot::FLAG_AUX),
            Op::And(t, w),
            Op::Or(u, t),
            Op::Label(sub_cf),
            Op::Or(acc, u),
            Op::Label(done),
            Op::Store(slot::FLAG_AUX, acc),
            Op::Const(t, u64::from(lazy::EXPLICIT)),
            Op::Store(slot::FLAG_OP, t),
        ]);
        o
    }

    /// The mode the flags are read in: reading the entry flags makes the
    /// block put them in explicit form first (see [`Lower::materialize`]).
    fn reading(&mut self) -> (u8, Size) {
        match self.mode {
            Mode::Entry => {
                self.entry_flags = true;
                (lazy::EXPLICIT, Size::Dword)
            }
            Mode::Lazy(code, size) => (code, size),
        }
    }

    /// `t` = the bit `bit` (an EFLAGS mask) of the explicit flags.
    fn aux_bit(&mut self, t: Temp, bit: u32) {
        self.push(Op::Load(t, slot::FLAG_AUX));
        if bit != 1 {
            self.push(Op::ShiftRight(t, bit.trailing_zeros() as u8));
        }
        self.push(Op::AndConst(t, 1));
    }

    /// `t` = `t == 0` (0 or 1); uses `s`.
    fn is_zero(&mut self, t: Temp, s: Temp) {
        self.push(Op::Const(s, 1));
        self.push(Op::SetLessUnsigned(t, s));
    }

    /// `t` = CF; uses `s` and `u`.
    fn cf(&mut self, t: Temp, s: Temp, u: Temp) {
        let (code, _) = self.reading();
        let (x, y) = match code {
            lazy::ADD | lazy::ADC => (slot::FLAG_RES, slot::FLAG_A),
            lazy::SUB | lazy::SBB => (slot::FLAG_A, slot::FLAG_B),
            _ => return self.aux_bit(t, crate::eflags::CF),
        };
        // x < y, or x == y with a carry in.
        self.push(Op::Load(t, x));
        self.push(Op::Load(s, y));
        self.push(Op::SetLessUnsigned(t, s));
        if matches!(code, lazy::ADC | lazy::SBB) {
            self.push(Op::Load(u, x));
            self.push(Op::Xor(u, s));
            self.is_zero(u, s);
            self.push(Op::Load(s, slot::FLAG_AUX));
            self.push(Op::And(u, s));
            self.push(Op::Or(t, u));
        }
    }

    /// `t` = ZF; uses `s`.
    fn zf(&mut self, t: Temp, s: Temp) {
        if self.reading().0 == lazy::EXPLICIT {
            return self.aux_bit(t, crate::eflags::ZF);
        }
        self.push(Op::Load(t, slot::FLAG_RES));
        self.is_zero(t, s);
    }

    /// `t` = SF.
    fn sf(&mut self, t: Temp) {
        let (code, size) = self.reading();
        if code == lazy::EXPLICIT {
            return self.aux_bit(t, crate::eflags::SF);
        }
        self.push(Op::Load(t, slot::FLAG_RES));
        self.push(Op::ShiftRight(t, size.bits() as u8 - 1));
        self.push(Op::AndConst(t, 1));
    }

    /// `t` = OF; uses `s` and `u`.
    fn of(&mut self, t: Temp, s: Temp, u: Temp) {
        let (code, size) = self.reading();
        // ADD: (a ^ res) & (b ^ res); SUB: (a ^ b) & (a ^ res).
        let (p, q, r, w) = match code {
            lazy::ADD | lazy::ADC => (slot::FLAG_A, slot::FLAG_RES, slot::FLAG_B, slot::FLAG_RES),
            lazy::SUB | lazy::SBB => (slot::FLAG_A, slot::FLAG_B, slot::FLAG_A, slot::FLAG_RES),
            _ => return self.aux_bit(t, crate::eflags::OF),
        };
        self.push(Op::Load(t, p));
        self.push(Op::Load(s, q));
        self.push(Op::Xor(t, s));
        self.push(Op::Load(s, r));
        self.push(Op::Load(u, w));
        self.push(Op::Xor(s, u));
        self.push(Op::And(t, s));
        self.push(Op::ShiftRight(t, size.bits() as u8 - 1));
        self.push(Op::AndConst(t, 1));
    }

    /// `t` = PF; uses `s`.
    fn pf(&mut self, t: Temp, s: Temp) {
        if self.reading().0 == lazy::EXPLICIT {
            return self.aux_bit(t, crate::eflags::PF);
        }
        self.push(Op::Load(t, slot::FLAG_RES));
        self.push(Op::AndConst(t, 0xFF));
        for shift in [4, 2, 1] {
            self.push(Op::Move(s, t));
            self.push(Op::ShiftRight(s, shift));
            self.push(Op::Xor(t, s));
        }
        self.push(Op::AndConst(t, 1));
        self.push(Op::Const(s, 1));
        self.push(Op::Xor(t, s));
    }

    /// `t` = condition `cc` (0 or 1); uses `s`, `u` and `v`.
    fn cond(&mut self, cc: u8, t: Temp, s: Temp, u: Temp, v: Temp) {
        match cc >> 1 {
            0 => self.of(t, s, u),
            1 => self.cf(t, s, u),
            2 => self.zf(t, s),
            3 => {
                self.cf(t, s, u);
                self.zf(u, s);
                self.push(Op::Or(t, u));
            }
            4 => self.sf(t),
            5 => self.pf(t, s),
            6 => {
                self.sf(t);
                self.of(u, s, v);
                self.push(Op::Xor(t, u));
            }
            _ => {
                self.sf(t);
                self.of(u, s, v);
                self.push(Op::Xor(t, u));
                self.zf(v, s);
                self.push(Op::Or(t, v));
            }
        }
        if cc & 1 != 0 {
            self.push(Op::Const(s, 1));
            self.push(Op::Xor(t, s));
        }
    }

    /// `R` = ALU operation `k` of `A` and `B` (both masked).
    fn alu(&mut self, k: u8, size: Size) {
        self.push(Op::Move(R, A));
        match k {
            0 => self.push(Op::Add(R, B)),
            1 => self.push(Op::Or(R, B)),
            2 | 3 => {
                // The carry in.
                self.cf(Y, X, Z);
                if k == 2 {
                    self.push(Op::Add(R, B));
                    self.push(Op::Add(R, Y));
                } else {
                    self.push(Op::Sub(R, B));
                    self.push(Op::Sub(R, Y));
                }
            }
            4 => self.push(Op::And(R, B)),
            6 => self.push(Op::Xor(R, B)),
            _ => self.push(Op::Sub(R, B)),
        }
        self.mask(R, size);
    }

    /// Stores the flags of ALU operation `k` (after [`Lower::alu`] and the
    /// write of its result; the flags are unchanged so far, so ADC's and
    /// SBB's carry in reads the same again).
    fn alu_flags(&mut self, k: u8, size: Size) {
        match k {
            0 => self.set_flags(lazy::ADD, size, true, None),
            2 | 3 => {
                self.cf(Y, X, Z);
                let code = if k == 2 { lazy::ADC } else { lazy::SBB };
                self.set_flags(code, size, true, Some(Y));
            }
            5 | 7 => self.set_flags(lazy::SUB, size, true, None),
            _ => self.logic_flags(size),
        }
    }

    /// The flags of a logical result in `R`: CF, OF, AF clear.
    fn logic_flags(&mut self, size: Size) {
        self.push(Op::Const(X, 0));
        self.set_flags(lazy::STORED, size, false, Some(X));
    }

    /// `B` = the immediate, masked.
    fn imm(&mut self, size: Size, imm: u32) {
        self.push(Op::Const(B, u64::from(imm & size.mask())));
    }

    /// The new ESP, `ESP - n`, in `LIN` (the stack is 32-bit and flat).
    fn push_address(&mut self, size: Size) {
        self.push(Op::Load(LIN, slot::REGS + crate::reg::ESP));
        self.push(Op::AddConst(LIN, -(size.bytes() as i32)));
        self.push(Op::ZeroExtend32(LIN));
    }

    /// Leaves for the EIP in `t` (kept by calls) after this, the last
    /// instruction: a stop if a helper asked for one.
    fn exit_to(&mut self, t: Temp) {
        self.flag_stores(self.mode);
        self.push(Op::Move(X, t));
        if self.called {
            // A stop returns: exit::STOP is the END slot's 1 moved to bit 40.
            let go = self.label();
            self.push(Op::Load(Y, slot::END));
            self.push(Op::JumpIfZero(Y, go));
            self.push(Op::ShiftLeft(Y, 40));
            self.push(Op::Or(X, Y));
            self.push(Op::Return(X));
            self.push(Op::Label(go));
        }
        if self.unchained {
            self.push(Op::Return(X));
        } else {
            // On through the dispatch table, which returns on a miss.
            self.push(Op::Dispatch(X));
        }
    }

    /// Leaves for `eip` after this, the last instruction.
    fn exit_const(&mut self, eip: u32) {
        if self.called {
            let stop = self.exit(eip, exit::STOP, self.count, false);
            self.push(Op::Load(X, slot::END));
            self.push(Op::JumpIfNotZero(X, stop));
        }
        let chain = self.same_page(eip);
        let label = self.exit(eip, exit::NEXT, self.count, chain);
        self.push(Op::Jump(label));
    }

    /// Runs the instruction through the `EXEC` helper.
    fn exec(&mut self, id: u32, eip: u32, redo: bool, repeat: bool) {
        // The helper notes what it writes itself.
        self.stores = true;
        // The helper reads the flags from the slots in the mode they are in.
        self.flag_stores(self.mode);
        self.push(Op::Const(X, u64::from(id)));
        self.push(Op::Const(Y, self.meta(0)));
        self.push(Op::Call { helper: helper::EXEC, args: [X, X, Y], result: A });
        if redo {
            // Declined: nothing ran, the flags are in the slots as above.
            let out = self.exit(eip, exit::REDO, self.index, false);
            self.push(Op::Move(X, A));
            self.push(Op::ShiftRight(X, 34));
            self.push(Op::JumpIfNotZero(X, out));
        }
        if repeat {
            // Not done: leave at it, with the flags as the helper left
            // them, for the run loop (which looks at interrupts first).
            let mode = std::mem::replace(&mut self.mode, Mode::Lazy(lazy::EXPLICIT, Size::Dword));
            let out = self.exit(eip, exit::STOP, self.index + 1, false);
            self.mode = mode;
            self.push(Op::Move(X, A));
            self.push(Op::ShiftRight(X, 35));
            self.push(Op::JumpIfNotZero(X, out));
        }
        self.status(A, eip);
        // It leaves them in explicit form.
        self.mode = Mode::Lazy(lazy::EXPLICIT, Size::Dword);
    }

    fn instruction(&mut self, insn: &Compiled) {
        let (insn, exec, redo, repeat) = (insn.insn, insn.exec, insn.redo, insn.repeat);
        if let Some(id) = exec {
            if let Kind::X87(op) = insn.d.kind
                && let Some(form) = x87::Form87::of(op, &insn.d)
            {
                return self.x87(op, form, &insn, id);
            }
            if let Kind::MovQ(op) = insn.d.kind {
                return self.mmx_move(op, &insn, id);
            }
            return self.exec(id, insn.eip, redo, repeat);
        }
        let d = &insn.d;
        let size = d.size;
        let next = insn.next();
        let eip = insn.eip;
        match d.kind {
            Kind::AluRmReg(k) | Kind::AluRmImm(k) => {
                self.read_rm(A, size, &d.rm, eip);
                if matches!(d.kind, Kind::AluRmReg(_)) {
                    self.read_reg(B, size, d.reg);
                } else {
                    self.imm(size, d.imm);
                }
                self.alu(k, size);
                if k != 7 {
                    self.write_rm(size, &d.rm, R, true, eip);
                }
                self.alu_flags(k, size);
            }
            Kind::AluRegRm(k) => {
                self.read_rm(B, size, &d.rm, eip);
                self.read_reg(A, size, d.reg);
                self.alu(k, size);
                if k != 7 {
                    self.write_reg(size, d.reg, R);
                }
                self.alu_flags(k, size);
            }
            Kind::TestRmReg | Kind::TestRmImm => {
                self.read_rm(A, size, &d.rm, eip);
                if d.kind == Kind::TestRmReg {
                    self.read_reg(B, size, d.reg);
                } else {
                    self.imm(size, d.imm);
                }
                self.push(Op::Move(R, A));
                self.push(Op::And(R, B));
                self.logic_flags(size);
            }
            Kind::MovRmReg => {
                self.read_reg(R, size, d.reg);
                self.write_rm(size, &d.rm, R, false, eip);
            }
            Kind::MovRegRm => {
                self.read_rm(R, size, &d.rm, eip);
                self.write_reg(size, d.reg, R);
            }
            Kind::MovRmImm => {
                self.push(Op::Const(R, u64::from(d.imm & size.mask())));
                self.write_rm(size, &d.rm, R, false, eip);
            }
            Kind::Lea => {
                if let Form::Mem(m) = &d.rm {
                    self.address(m);
                    self.write_reg(size, d.reg, LIN);
                }
            }
            Kind::Inc | Kind::Dec => {
                self.read_rm(A, size, &d.rm, eip);
                self.push(Op::Move(R, A));
                let inc = d.kind == Kind::Inc;
                self.push(Op::AddConst(R, if inc { 1 } else { -1 }));
                self.mask(R, size);
                self.write_rm(size, &d.rm, R, true, eip);
                // CF stays; OF: the result (INC) or operand (DEC) is the
                // sign bit alone; AF: its low nibble is zero.
                self.cf(B, X, Y);
                let v = if inc { R } else { A };
                self.push(Op::Move(X, v));
                self.push(Op::Const(Y, u64::from(size.sign())));
                self.push(Op::Xor(X, Y));
                self.is_zero(X, Y);
                self.push(Op::ShiftLeft(X, 11));
                self.push(Op::Or(B, X));
                self.push(Op::Move(X, v));
                self.push(Op::AndConst(X, 0xF));
                self.is_zero(X, Y);
                self.push(Op::ShiftLeft(X, 4));
                self.push(Op::Or(B, X));
                self.set_flags(lazy::STORED, size, false, Some(B));
            }
            Kind::Push | Kind::PushImm => {
                if d.kind == Kind::Push {
                    self.read_rm(R, size, &d.rm, eip);
                } else {
                    self.push(Op::Const(R, u64::from(d.imm & size.mask())));
                }
                self.push_address(size);
                self.store(size, R, eip);
                self.push(Op::Store(slot::REGS + crate::reg::ESP, LIN));
            }
            Kind::Leave => {
                // ESP = EBP, then POP EBP (SS is flat and 32-bit here).
                self.push(Op::Load(LIN, slot::REGS + crate::reg::EBP));
                self.load(R, Size::Dword, eip);
                self.push(Op::Load(A, slot::REGS + crate::reg::EBP));
                self.push(Op::AddConst(A, 4));
                self.push(Op::ZeroExtend32(A));
                self.push(Op::Store(slot::REGS + crate::reg::ESP, A));
                self.write_reg(Size::Dword, crate::reg::EBP as u8, R);
            }
            Kind::Pop => {
                self.push(Op::Load(LIN, slot::REGS + crate::reg::ESP));
                self.load(R, size, eip);
                self.push(Op::Load(A, slot::REGS + crate::reg::ESP));
                self.push(Op::AddConst(A, size.bytes() as i32));
                self.push(Op::ZeroExtend32(A));
                self.push(Op::Store(slot::REGS + crate::reg::ESP, A));
                self.write_reg(size, d.reg, R);
            }
            Kind::Jcc(cc) => {
                self.cond(cc, A, X, Y, Z);
                let target = next.wrapping_add(d.imm);
                let chain = self.same_page(target);
                let taken = self.exit(target, exit::NEXT, self.count, chain);
                self.push(Op::JumpIfNotZero(A, taken));
                self.exit_const(next);
            }
            Kind::Jmp => self.exit_const(next.wrapping_add(d.imm)),
            Kind::Call => {
                self.push(Op::Const(R, u64::from(next)));
                self.push_address(Size::Dword);
                self.store(Size::Dword, R, eip);
                self.push(Op::Store(slot::REGS + crate::reg::ESP, LIN));
                self.exit_const(next.wrapping_add(d.imm));
            }
            Kind::Ret => {
                self.push(Op::Load(LIN, slot::REGS + crate::reg::ESP));
                self.load(R, Size::Dword, eip);
                self.check_target(R, eip);
                self.push(Op::Load(A, slot::REGS + crate::reg::ESP));
                self.push(Op::AddConst(A, 4 + d.imm as i32));
                self.push(Op::ZeroExtend32(A));
                self.push(Op::Store(slot::REGS + crate::reg::ESP, A));
                self.exit_to(R);
            }
            Kind::CallRm => {
                self.read_rm(A, size, &d.rm, eip);
                self.check_target(A, eip);
                self.push(Op::Const(R, u64::from(next)));
                self.push_address(Size::Dword);
                self.store(Size::Dword, R, eip);
                self.push(Op::Store(slot::REGS + crate::reg::ESP, LIN));
                self.exit_to(A);
            }
            Kind::JmpRm => {
                self.read_rm(A, size, &d.rm, eip);
                self.check_target(A, eip);
                self.exit_to(A);
            }
            Kind::Movx { from, signed } => {
                self.read_rm(R, from, &d.rm, eip);
                if signed {
                    self.sext(R, from);
                }
                self.write_reg(size, d.reg, R);
            }
            Kind::Setcc(cc) => {
                self.cond(cc, R, X, Y, Z);
                self.write_rm(Size::Byte, &d.rm, R, false, eip);
            }
            Kind::Cmov(cc) => {
                // The source is read whether or not the move happens.
                self.read_rm(R, size, &d.rm, eip);
                self.cond(cc, A, X, Y, Z);
                let skip = self.label();
                self.push(Op::JumpIfZero(A, skip));
                self.write_reg(size, d.reg, R);
                self.push(Op::Label(skip));
            }
            Kind::Shift => {
                let count = d.imm & 31;
                self.read_rm(A, size, &d.rm, eip);
                if count != 0 {
                    self.shift(d.reg, size, count);
                    self.write_rm(size, &d.rm, R, true, eip);
                    self.set_flags(lazy::STORED, size, false, Some(B));
                }
            }
            Kind::Group3 => {
                self.read_rm(A, size, &d.rm, eip);
                match d.reg {
                    0 | 1 => {
                        self.imm(size, d.imm);
                        self.push(Op::Move(R, A));
                        self.push(Op::And(R, B));
                        self.logic_flags(size);
                    }
                    2 => {
                        self.push(Op::Const(R, u64::from(size.mask())));
                        self.push(Op::Xor(R, A));
                        self.write_rm(size, &d.rm, R, true, eip);
                    }
                    _ => {
                        // NEG: 0 - a.
                        self.push(Op::Move(B, A));
                        self.push(Op::Const(A, 0));
                        self.alu(5, size);
                        self.write_rm(size, &d.rm, R, true, eip);
                        self.alu_flags(5, size);
                    }
                }
            }
            Kind::Imul2 | Kind::Imul3 => {
                self.read_rm(B, size, &d.rm, eip);
                if d.kind == Kind::Imul2 {
                    self.read_reg(A, size, d.reg);
                } else {
                    self.push(Op::Const(A, u64::from(d.imm & size.mask())));
                }
                self.sext(A, size);
                self.sext(B, size);
                self.push(Op::Move(R, A));
                self.push(Op::Mul(R, B));
                // Overflow: the product differs from its truncation
                // sign-extended. CF = OF = overflow.
                self.push(Op::Move(X, R));
                self.mask(X, size);
                self.sext(X, size);
                self.push(Op::Xor(X, R));
                self.push(Op::Const(B, 0));
                self.push(Op::SetLessUnsigned(B, X));
                self.push(Op::Move(X, B));
                self.push(Op::ShiftLeft(X, 11));
                self.push(Op::Or(B, X));
                self.mask(R, size);
                self.write_reg(size, d.reg, R);
                self.set_flags(lazy::STORED, size, false, Some(B));
            }
            Kind::Nop => {}
            Kind::Ud | Kind::ShiftCl | Kind::X87(_) | Kind::MovQ(_) => {
                unreachable!("not compiled inline")
            }
        }
    }

    /// `R` = SHL/SHR/SAR (`op` 4–7) of `A` by `count` (1–31); `B` = the CF
    /// and OF bits.
    fn shift(&mut self, op: u8, size: Size, count: u32) {
        let bits = size.bits() as u8;
        let count = count as u8;
        self.push(Op::Move(R, A));
        match op {
            4 | 6 => {
                self.push(Op::ShiftLeft(R, count));
                // CF: bit `bits` of the wide result.
                self.push(Op::Move(B, R));
                self.push(Op::ShiftRight(B, bits));
                self.push(Op::AndConst(B, 1));
                self.mask(R, size);
                // OF = msb(r) != CF.
                self.push(Op::Move(X, R));
                self.push(Op::ShiftRight(X, bits - 1));
                self.push(Op::Xor(X, B));
            }
            5 => {
                self.push(Op::Move(B, A));
                self.push(Op::ShiftRight(B, count - 1));
                self.push(Op::AndConst(B, 1));
                self.push(Op::ShiftRight(R, count));
                // OF = msb(a).
                self.push(Op::Move(X, A));
                self.push(Op::ShiftRight(X, bits - 1));
            }
            _ => {
                self.sext(R, size);
                self.push(Op::Move(B, R));
                self.push(Op::ShiftRightArithmetic(B, count - 1));
                self.push(Op::AndConst(B, 1));
                self.push(Op::ShiftRightArithmetic(R, count));
                self.mask(R, size);
                self.push(Op::Const(X, 0));
            }
        }
        self.push(Op::AndConst(X, 1));
        self.push(Op::ShiftLeft(X, 11));
        self.push(Op::Or(B, X));
    }
}
