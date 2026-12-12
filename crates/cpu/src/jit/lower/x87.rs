//! x87 instructions inline: the common loads, stores, arithmetic,
//! compares and stack moves.
//!
//! While blocks run, the physical registers are also kept as doubles in
//! slots (`slot::FPU_D`), which the inline instructions work on: a load
//! from memory widens to a double, arithmetic is one host SSE2
//! operation, a store narrows. The runtime turns the 80-bit registers into
//! doubles when a block is entered, and takes back the doubles a block
//! changed (a bit each in `slot::FPU_D_DIRTY`), so a register no inline
//! instruction wrote keeps all 80 bits. The interpreter computes in
//! doubles too, rounding to nearest, so the values are the same.
//!
//! The fast path runs when x87 instructions may (CR0.EM and TS clear), no
//! exception is pending and all are masked (`slot::FPU_FAST`, worked out
//! on entry and after every `EXEC`). It keeps what programs look at: the
//! stack, its tags and TOP, the values, and C0, C2 and C3 of compares. It
//! does not check the tags (a program reading an empty register gets its
//! old value, not the indefinite NaN), nor set the exception flags, C1 or
//! the last-instruction pointers: speed over exactness, as the owner
//! asked. A NaN compared, or memory not in RAM through the fast TLB, goes
//! through `EXEC`, which runs the instruction from scratch.

use xbox_jit::{Float, Label, Op, Region, Temp, Width};

use super::{A, B, LIN, Lower, PHYS, R, X, Y, Z, flat_memory, helper, slot};
use crate::decode::Form;
use crate::icache::Decoded;
use crate::jit::lower::Insn;
use crate::x87::sw;

/// Arithmetic: the operation and whether its operands are reversed
/// (`src op dst`).
#[derive(Debug, Clone, Copy)]
pub(super) struct Arith {
    op: Float,
    reversed: bool,
}

impl Arith {
    /// From the `reg` field of D8 and the memory forms of DC (0 add, 1
    /// mul, 4 sub, 5 subr, 6 div, 7 divr); `None` for the compares.
    fn of(reg: u8) -> Option<Self> {
        let (op, reversed) = match reg {
            0 => (Float::Add, false),
            1 => (Float::Mul, false),
            4 => (Float::Sub, false),
            5 => (Float::Sub, true),
            6 => (Float::Div, false),
            7 => (Float::Div, true),
            _ => return None,
        };
        Some(Self { op, reversed })
    }

    /// The register forms of DC and DE (ST(i) = ST(i) op ST(0)), where 4/5
    /// and 6/7 swap meaning.
    fn of_sti(reg: u8) -> Option<Self> {
        let a = Self::of(reg)?;
        Some(match reg {
            4..=7 => Self { reversed: !a.reversed, ..a },
            _ => a,
        })
    }
}

/// An x87 instruction the fast path covers.
#[derive(Debug, Clone, Copy)]
pub(super) enum Form87 {
    /// FLD m32/m64.
    Load { bytes: usize },
    /// FST/FSTP m32/m64.
    Store { bytes: usize, pop: bool },
    /// ST(0) = ST(0) op m32/m64.
    ArithMem { bytes: usize, arith: Arith },
    /// ST(0) = ST(0) op ST(i).
    ArithSt0 { i: u8, arith: Arith },
    /// ST(i) = ST(i) op ST(0), popping after (DE).
    ArithSti { i: u8, arith: Arith, pop: bool },
    /// FLD ST(i).
    LoadReg { i: u8 },
    /// FXCH ST(i).
    Exchange { i: u8 },
    /// FST/FSTP ST(i).
    StoreReg { i: u8, pop: bool },
    /// FCOM/FCOMP/FCOMPP: ST(0) against m32/m64 (`bytes`) or ST(i)
    /// (`bytes` 0), into C3/C2/C0, popping `pops` times after.
    Compare { bytes: usize, i: u8, pops: u8 },
    /// FCHS, or FABS (`abs`).
    Sign { abs: bool },
    /// FLD1, or FLDZ (not `one`).
    Constant { one: bool },
    /// FNSTSW AX.
    StatusAx,
}

impl Form87 {
    /// The form of `d` (opcode `op`), if the fast path covers it.
    pub(super) fn of(op: u8, d: &Decoded) -> Option<Self> {
        let r = d.reg;
        match d.rm {
            Form::Mem(m) => {
                if !d.p.addr32 || !flat_memory(&m) {
                    return None;
                }
                Some(match (op, r) {
                    (0xD8 | 0xDC, 2 | 3) => {
                        Self::Compare { bytes: if op == 0xD8 { 4 } else { 8 }, i: 0, pops: r - 2 }
                    }
                    (0xD9, 0) => Self::Load { bytes: 4 },
                    (0xDD, 0) => Self::Load { bytes: 8 },
                    (0xD9, 2 | 3) => Self::Store { bytes: 4, pop: r == 3 },
                    (0xDD, 2 | 3) => Self::Store { bytes: 8, pop: r == 3 },
                    (0xD8, _) => Self::ArithMem { bytes: 4, arith: Arith::of(r)? },
                    (0xDC, _) => Self::ArithMem { bytes: 8, arith: Arith::of(r)? },
                    _ => return None,
                })
            }
            Form::Reg(i) => Some(match (op, r) {
                (0xD8, 2 | 3) => Self::Compare { bytes: 0, i, pops: r - 2 },
                (0xDE, 3) if i == 1 => Self::Compare { bytes: 0, i, pops: 2 },
                (0xD9, 4) if i <= 1 => Self::Sign { abs: i == 1 },
                (0xD9, 5) if i == 0 || i == 6 => Self::Constant { one: i == 0 },
                (0xDF, 4) if i == 0 => Self::StatusAx,
                (0xD8, _) => Self::ArithSt0 { i, arith: Arith::of(r)? },
                (0xDC | 0xDE, _) => Self::ArithSti { i, arith: Arith::of_sti(r)?, pop: op == 0xDE },
                (0xD9, 0) => Self::LoadReg { i },
                (0xD9, 1) => Self::Exchange { i },
                (0xDD, 2 | 3) => Self::StoreReg { i, pop: r == 3 },
                _ => return None,
            }),
        }
    }
}

impl Lower {
    /// An x87 instruction (opcode `op`) in form `form`: the fast path,
    /// and `EXEC` entry `id` when it does not apply.
    pub(super) fn x87(&mut self, op: u8, form: Form87, insn: &Insn, id: u32) {
        let _ = op;
        let d = &insn.d;
        let eip = insn.eip;
        let (bail, done) = (self.label(), self.label());
        if let Form87::StatusAx = form {
            // No wait: only CR0.EM/TS stop it.
            self.push(Op::Load(X, slot::FPU_OK));
            self.push(Op::JumpIfZero(X, bail));
            self.push(Op::Load(R, slot::FPU_SW));
            self.push(Op::Load(Y, slot::FPU_TOP));
            self.push(Op::ShiftLeft(Y, 11));
            self.push(Op::Or(R, Y));
            self.write_reg(crate::decode::Size::Word, 0, R);
            self.slow_x87(bail, done, id, eip);
            return;
        }
        // The spin detection does not compare the x87 state: a loop that
        // changes it is not idle.
        self.stores = true;
        self.push(Op::Const(X, 1));
        self.push(Op::Store(slot::WROTE, X));
        self.push(Op::Load(X, slot::FPU_FAST));
        self.push(Op::JumpIfZero(X, bail));
        if let Form::Mem(m) = d.rm {
            self.address(&m);
        }
        match form {
            Form87::Load { bytes } => {
                self.read_value(bytes, B, bail);
                self.fpush(B);
            }
            Form87::Store { bytes, pop } => {
                self.phys(A, 0);
                self.push(Op::LoadIndexed { temp: B, base: slot::FPU_D, index: A });
                if bytes == 4 {
                    self.push(Op::DoubleToSingle(B));
                }
                self.lookup_bytes(bytes, true, bail);
                let width = if bytes == 4 { Width::Word } else { Width::Double };
                self.push(Op::StoreChecked {
                    address: PHYS,
                    value: B,
                    width,
                    region: Region::Main,
                    outside: bail,
                });
                if pop {
                    self.fpop(A);
                }
            }
            Form87::ArithMem { bytes, arith } => {
                self.read_value(bytes, Z, bail);
                self.phys(A, 0);
                self.arith_into(A, Z, arith);
            }
            Form87::ArithSt0 { i, arith } => {
                self.phys(LIN, i);
                self.push(Op::LoadIndexed { temp: Z, base: slot::FPU_D, index: LIN });
                self.phys(A, 0);
                self.arith_into(A, Z, arith);
            }
            Form87::ArithSti { i, arith, pop } => {
                self.phys(LIN, 0);
                self.push(Op::LoadIndexed { temp: Z, base: slot::FPU_D, index: LIN });
                self.phys(A, i);
                self.arith_into(A, Z, arith);
                if pop {
                    self.fpop(LIN);
                }
            }
            Form87::LoadReg { i } => {
                self.phys(A, i);
                self.push(Op::LoadIndexed { temp: B, base: slot::FPU_D, index: A });
                self.fpush(B);
            }
            Form87::Exchange { i } => {
                self.phys(A, 0);
                self.phys(LIN, i);
                self.push(Op::LoadIndexed { temp: R, base: slot::FPU_D, index: A });
                self.push(Op::LoadIndexed { temp: B, base: slot::FPU_D, index: LIN });
                self.set_double(A, B);
                self.set_double(LIN, R);
            }
            Form87::StoreReg { i, pop } => {
                self.phys(A, 0);
                self.push(Op::LoadIndexed { temp: B, base: slot::FPU_D, index: A });
                self.phys(LIN, i);
                self.set_double(LIN, B);
                self.fill(LIN);
                if pop {
                    self.fpop(A);
                }
            }
            Form87::Compare { bytes, i, pops } => {
                if bytes > 0 {
                    self.read_value(bytes, Z, bail);
                } else {
                    self.phys(LIN, i);
                    self.push(Op::LoadIndexed { temp: Z, base: slot::FPU_D, index: LIN });
                }
                self.phys(A, 0);
                self.push(Op::LoadIndexed { temp: B, base: slot::FPU_D, index: A });
                // Unordered (a NaN): the CPU's business.
                self.not_nan(B, bail);
                self.not_nan(Z, bail);
                self.order_key(B, R);
                self.order_key(Z, PHYS);
                // C0 for less, C3 for equal, C1 and C2 clear.
                let unequal = self.label();
                self.push(Op::Move(Y, R));
                self.push(Op::SetLess(Y, PHYS));
                self.push(Op::ShiftLeft(Y, 8));
                self.push(Op::Load(X, slot::FPU_SW));
                self.push(Op::AndConst(X, !i32::from(sw::C0 | sw::C1 | sw::C2 | sw::C3)));
                self.push(Op::Or(X, Y));
                self.push(Op::Xor(R, PHYS));
                self.push(Op::JumpIfNotZero(R, unequal));
                self.push(Op::Const(Y, u64::from(sw::C3)));
                self.push(Op::Or(X, Y));
                self.push(Op::Label(unequal));
                self.push(Op::Store(slot::FPU_SW, X));
                for _ in 0..pops {
                    self.phys(A, 0);
                    self.fpop(A);
                }
            }
            Form87::Sign { abs } => {
                self.phys(A, 0);
                self.push(Op::LoadIndexed { temp: B, base: slot::FPU_D, index: A });
                if abs {
                    self.push(Op::ShiftLeft(B, 1));
                    self.push(Op::ShiftRight(B, 1));
                } else {
                    self.push(Op::Const(Y, 1 << 63));
                    self.push(Op::Xor(B, Y));
                }
                self.set_double(A, B);
            }
            Form87::Constant { one } => {
                self.push(Op::Const(B, if one { 1.0f64.to_bits() } else { 0 }));
                self.fpush(B);
            }
            Form87::StatusAx => unreachable!("done above"),
        }
        self.push(Op::Const(X, 1));
        self.push(Op::Store(slot::FPU_DIRTY, X));
        self.slow_x87(bail, done, id, eip);
    }

    /// Ends a fast path at `done`, with `bail` among the slow paths:
    /// `EXEC` entry `id`, then back to `done`.
    fn slow_x87(&mut self, bail: Label, done: Label, id: u32, eip: u32) {
        self.push(Op::Label(done));
        self.cold(|l| {
            l.push(Op::Label(bail));
            l.x87_fallback(id, eip);
            l.push(Op::Jump(done));
        });
    }

    /// MOVQ or MOVNTQ (opcode `op`): the fast path, and `EXEC` entry `id`
    /// when it does not apply. The fast path needs CR0.EM and TS clear
    /// and no x87 exception pending, and memory in RAM through the fast
    /// TLB; it moves the 64 bits, sets the written register's exponent
    /// and sign to all ones, then TOP to 0 and every tag valid, as the CPU
    /// does (MMX instructions leave the x87 pointers alone).
    pub(super) fn mmx_move(&mut self, op: u8, insn: &Insn, id: u32) {
        let d = &insn.d;
        let (bail, done) = (self.label(), self.label());
        self.stores = true;
        self.push(Op::Const(X, 1));
        self.push(Op::Store(slot::WROTE, X));
        self.push(Op::Load(X, slot::FPU_OK));
        self.push(Op::JumpIfZero(X, bail));
        self.push(Op::Load(X, slot::FPU_SW));
        self.push(Op::AndConst(X, i32::from(sw::ES)));
        self.push(Op::JumpIfNotZero(X, bail));
        // The register's 80-bit form is now newer than its double.
        let ones = |l: &mut Self, r: u8| {
            l.push(Op::Const(X, 0xFFFF));
            l.push(Op::Store(slot::FPU_SE + usize::from(r), X));
            l.push(Op::Load(X, slot::FPU_D_DIRTY));
            l.push(Op::AndConst(X, !(1 << r)));
            l.push(Op::Store(slot::FPU_D_DIRTY, X));
        };
        match (op, d.rm) {
            (0x6F, Form::Mem(m)) => {
                self.address(&m);
                self.lookup_bytes(8, false, bail);
                self.push(Op::LoadChecked {
                    temp: R,
                    address: PHYS,
                    width: Width::Double,
                    region: Region::Main,
                    outside: bail,
                });
                self.push(Op::Store(slot::FPU_M + usize::from(d.reg), R));
                ones(self, d.reg);
            }
            (_, Form::Mem(m)) => {
                self.address(&m);
                self.push(Op::Load(R, slot::FPU_M + usize::from(d.reg)));
                self.lookup_bytes(8, true, bail);
                self.push(Op::StoreChecked {
                    address: PHYS,
                    value: R,
                    width: Width::Double,
                    region: Region::Main,
                    outside: bail,
                });
            }
            (_, Form::Reg(r)) => {
                let (from, to) = if op == 0x6F { (r, d.reg) } else { (d.reg, r) };
                self.push(Op::Load(R, slot::FPU_M + usize::from(from)));
                self.push(Op::Store(slot::FPU_M + usize::from(to), R));
                ones(self, to);
            }
        }
        self.push(Op::Const(X, 0));
        self.push(Op::Store(slot::FPU_TOP, X));
        self.push(Op::Store(slot::FPU_EMPTY, X));
        self.push(Op::Const(X, 1));
        self.push(Op::Store(slot::FPU_DIRTY, X));
        self.slow_x87(bail, done, id, insn.eip);
    }

    /// Runs the instruction through `EXEC`, keeping the flags as they are
    /// in the block's mode (x87 instructions of the fast path do not
    /// change them, and `EXEC` would leave them in explicit form, which
    /// the other path does not).
    fn x87_fallback(&mut self, id: u32, eip: u32) {
        self.flag_stores(self.mode);
        self.push(Op::Load(B, slot::FLAG_OP));
        self.push(Op::Load(R, slot::FLAG_SIZE));
        self.push(Op::Load(LIN, slot::FLAG_AUX));
        self.push(Op::Const(X, u64::from(id)));
        self.push(Op::Const(Y, self.meta(0)));
        self.push(Op::Call { helper: helper::EXEC, args: [X, X, Y], result: A });
        self.status(A, eip);
        self.push(Op::Store(slot::FLAG_OP, B));
        self.push(Op::Store(slot::FLAG_SIZE, R));
        self.push(Op::Store(slot::FLAG_AUX, LIN));
    }

    /// `key` = the double `f` (not a NaN) as a signed integer in the same
    /// order, both zeros 0. Uses `X`.
    fn order_key(&mut self, f: Temp, key: Temp) {
        self.push(Op::Move(key, f));
        self.push(Op::ShiftLeft(key, 1));
        self.push(Op::ShiftRight(key, 1));
        self.push(Op::Move(X, f));
        self.push(Op::ShiftRightArithmetic(X, 63));
        self.push(Op::Xor(key, X));
        self.push(Op::Sub(key, X));
    }

    /// `t` = the physical register of ST(`i`).
    fn phys(&mut self, t: Temp, i: u8) {
        self.push(Op::Load(t, slot::FPU_TOP));
        if i != 0 {
            self.push(Op::AddConst(t, i32::from(i)));
        }
        self.push(Op::AndConst(t, 7));
    }

    /// Physical register `p`'s double = `v`, newer than its 80-bit form.
    fn set_double(&mut self, p: Temp, v: Temp) {
        self.push(Op::StoreIndexed { base: slot::FPU_D, index: p, value: v });
        self.push(Op::Const(X, 1));
        self.push(Op::ShiftLeftBy(X, p));
        self.push(Op::Load(Y, slot::FPU_D_DIRTY));
        self.push(Op::Or(Y, X));
        self.push(Op::Store(slot::FPU_D_DIRTY, Y));
    }

    /// Clears physical register `p`'s empty bit.
    fn fill(&mut self, p: Temp) {
        self.push(Op::Const(X, 1));
        self.push(Op::ShiftLeftBy(X, p));
        self.push(Op::Const(Y, u64::MAX));
        self.push(Op::Xor(X, Y));
        self.push(Op::Load(Y, slot::FPU_EMPTY));
        self.push(Op::And(Y, X));
        self.push(Op::Store(slot::FPU_EMPTY, Y));
    }

    /// Pushes the double `v`. Uses `A`.
    fn fpush(&mut self, v: Temp) {
        self.phys(A, 7);
        self.push(Op::Store(slot::FPU_TOP, A));
        self.set_double(A, v);
        self.fill(A);
    }

    /// Pops ST(0), physical register `p`.
    fn fpop(&mut self, p: Temp) {
        self.push(Op::Const(X, 1));
        self.push(Op::ShiftLeftBy(X, p));
        self.push(Op::Load(Y, slot::FPU_EMPTY));
        self.push(Op::Or(Y, X));
        self.push(Op::Store(slot::FPU_EMPTY, Y));
        self.push(Op::Move(X, p));
        self.push(Op::AddConst(X, 1));
        self.push(Op::AndConst(X, 7));
        self.push(Op::Store(slot::FPU_TOP, X));
    }

    /// `out` = the m32 (`bytes` 4) or m64 at `LIN` as a double. Uses the
    /// TLB temporaries.
    fn read_value(&mut self, bytes: usize, out: Temp, bail: Label) {
        self.lookup_bytes(bytes, false, bail);
        let width = if bytes == 4 { Width::Word } else { Width::Double };
        self.push(Op::LoadChecked {
            temp: out,
            address: PHYS,
            width,
            region: Region::Main,
            outside: bail,
        });
        if bytes == 4 {
            self.push(Op::SingleToDouble(out));
        }
    }

    /// Physical register `p` = itself `arith` the double `src`; uses `B`.
    fn arith_into(&mut self, p: Temp, src: Temp, arith: Arith) {
        self.push(Op::LoadIndexed { temp: B, base: slot::FPU_D, index: p });
        if arith.reversed {
            self.push(Op::Float(arith.op, src, B));
            self.set_double(p, src);
        } else {
            self.push(Op::Float(arith.op, B, src));
            self.set_double(p, B);
        }
    }

    /// Goes to `bail` if the double `f` is a NaN. Uses `X` and `Y`.
    fn not_nan(&mut self, f: Temp, bail: Label) {
        // NaNs are the magnitudes above infinity's.
        self.push(Op::Move(X, f));
        self.push(Op::ShiftLeft(X, 1));
        self.push(Op::ShiftRight(X, 1));
        self.push(Op::Const(Y, 0x7FF0_0000_0000_0000));
        self.push(Op::SetLessUnsigned(Y, X));
        self.push(Op::JumpIfNotZero(Y, bail));
    }
}
