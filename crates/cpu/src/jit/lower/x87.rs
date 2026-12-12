//! x87 instructions inline: the common loads, stores, arithmetic and stack
//! moves, on the x87 state the runtime keeps in slots while blocks run.
//!
//! Each runs a fast path for the plain case, the one the interpreter
//! handles without raising anything: CR0.EM and TS clear, no exception
//! pending, the registers it reads full (and the one a push fills empty),
//! values normal or zero that convert exactly between the 80-bit format
//! and doubles (the interpreter computes in doubles, rounding to nearest
//! whatever the control word says), results normal or zero, and memory
//! in RAM through the fast TLB. Then nothing but the stack, C1 and the
//! last-instruction pointers changes, and that is what the fast path
//! writes, after every check. Anything else goes through `EXEC` instead,
//! which runs the instruction on the CPU from scratch; none of the fast
//! path's work is committed by then.

use xbox_jit::{Float, Label, Op, Region, Temp, Width};

use super::{A, B, LIN, Lower, PHYS, R, TLB_A, X, Y, Z, flat_memory, helper, slot};
use crate::decode::Form;
use crate::icache::Decoded;
use crate::jit::lower::Insn;
use crate::x87::sw;

/// A third scratch temporary for the conversions (the TLB lookup's, free
/// outside it).
const W: Temp = TLB_A;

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
        let d = &insn.d;
        let eip = insn.eip;
        let (bail, done) = (self.label(), self.label());
        if let Form87::StatusAx = form {
            // No wait and no pointers: only CR0.EM/TS stop it.
            self.push(Op::Load(X, slot::FPU_OK));
            self.push(Op::JumpIfZero(X, bail));
            self.push(Op::Load(R, slot::FPU_SW));
            self.push(Op::Load(Y, slot::FPU_TOP));
            self.push(Op::ShiftLeft(Y, 11));
            self.push(Op::Or(R, Y));
            self.write_reg(crate::decode::Size::Word, 0, R);
            self.push(Op::Jump(done));
            self.push(Op::Label(bail));
            self.x87_fallback(id, eip);
            self.push(Op::Label(done));
            return;
        }
        // The spin detection does not compare the x87 state: a loop that
        // changes it is not idle.
        self.stores = true;
        self.push(Op::Const(X, 1));
        self.push(Op::Store(slot::WROTE, X));
        // CR0.EM/TS (#NM) and a pending exception (#MF): the CPU's business.
        self.push(Op::Load(X, slot::FPU_OK));
        self.push(Op::JumpIfZero(X, bail));
        self.push(Op::Load(X, slot::FPU_SW));
        self.push(Op::AndConst(X, i32::from(sw::ES)));
        self.push(Op::JumpIfNotZero(X, bail));
        let memory = match d.rm {
            Form::Mem(m) => {
                self.address(&m);
                Some(m.seg)
            }
            Form::Reg(_) => None,
        };
        match form {
            Form87::Load { bytes } => {
                self.read_double(bytes, B, bail);
                self.double_to_f80(B, R, Z, bail);
                self.fpush(R, Z, bail);
            }
            Form87::Store { bytes, pop } => {
                self.phys(A, 0);
                self.require_full(A, bail);
                self.push(Op::LoadIndexed { temp: R, base: slot::FPU_M, index: A });
                self.push(Op::LoadIndexed { temp: Z, base: slot::FPU_SE, index: A });
                self.f80_to_double(R, Z, B, bail);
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
                self.read_double(bytes, Z, bail);
                self.phys(A, 0);
                self.require_full(A, bail);
                self.arith_into(A, PHYS, Z, arith, bail);
            }
            Form87::ArithSt0 { i, arith } => {
                self.phys(LIN, i);
                self.require_full(LIN, bail);
                self.read_double_reg(LIN, Z, bail);
                self.phys(A, 0);
                self.require_full(A, bail);
                self.arith_into(A, PHYS, Z, arith, bail);
            }
            Form87::ArithSti { i, arith, pop } => {
                self.phys(LIN, 0);
                self.require_full(LIN, bail);
                self.read_double_reg(LIN, Z, bail);
                self.phys(A, i);
                self.require_full(A, bail);
                self.arith_into(A, PHYS, Z, arith, bail);
                if pop {
                    self.phys(A, 0);
                    self.fpop(A);
                }
            }
            Form87::LoadReg { i } => {
                self.phys(A, i);
                self.require_full(A, bail);
                self.push(Op::LoadIndexed { temp: R, base: slot::FPU_M, index: A });
                self.push(Op::LoadIndexed { temp: Z, base: slot::FPU_SE, index: A });
                self.fpush(R, Z, bail);
            }
            Form87::Exchange { i } => {
                self.phys(A, 0);
                self.require_full(A, bail);
                self.phys(LIN, i);
                self.require_full(LIN, bail);
                self.push(Op::LoadIndexed { temp: R, base: slot::FPU_M, index: A });
                self.push(Op::LoadIndexed { temp: Z, base: slot::FPU_SE, index: A });
                self.push(Op::LoadIndexed { temp: B, base: slot::FPU_M, index: LIN });
                self.push(Op::LoadIndexed { temp: PHYS, base: slot::FPU_SE, index: LIN });
                self.set_reg(A, B, PHYS);
                self.set_reg(LIN, R, Z);
                self.clear_c1();
            }
            Form87::Compare { bytes, i, pops } => {
                if bytes > 0 {
                    self.read_double(bytes, Z, bail);
                } else {
                    self.phys(LIN, i);
                    self.require_full(LIN, bail);
                    self.read_double_reg(LIN, Z, bail);
                }
                self.phys(A, 0);
                self.require_full(A, bail);
                self.read_double_reg(A, PHYS, bail);
                self.order_key(PHYS, R);
                self.order_key(Z, B);
                // C0 for less, C3 for equal, C1 and C2 clear.
                let unequal = self.label();
                self.push(Op::Move(Y, R));
                self.push(Op::SetLess(Y, B));
                self.push(Op::ShiftLeft(Y, 8));
                self.push(Op::Load(X, slot::FPU_SW));
                self.push(Op::AndConst(X, !i32::from(sw::C0 | sw::C1 | sw::C2 | sw::C3)));
                self.push(Op::Or(X, Y));
                self.push(Op::Xor(R, B));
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
                self.require_full(A, bail);
                self.push(Op::LoadIndexed { temp: Z, base: slot::FPU_SE, index: A });
                if abs {
                    self.push(Op::AndConst(Z, 0x7FFF));
                } else {
                    self.push(Op::Const(Y, 0x8000));
                    self.push(Op::Xor(Z, Y));
                }
                self.push(Op::StoreIndexed { base: slot::FPU_SE, index: A, value: Z });
                self.clear_c1();
            }
            Form87::Constant { one } => {
                let (m, se) = if one { (1 << 63, 0x3FFF) } else { (0, 0) };
                self.push(Op::Const(R, m));
                self.push(Op::Const(Z, se));
                self.fpush(R, Z, bail);
            }
            Form87::StatusAx => unreachable!("done above"),
            Form87::StoreReg { i, pop } => {
                self.phys(A, 0);
                self.require_full(A, bail);
                self.push(Op::LoadIndexed { temp: R, base: slot::FPU_M, index: A });
                self.push(Op::LoadIndexed { temp: Z, base: slot::FPU_SE, index: A });
                self.phys(LIN, i);
                self.set_reg(LIN, R, Z);
                self.fill(LIN);
                if pop {
                    self.fpop(A);
                }
            }
        }
        // The last-instruction pointers, as the CPU sets them.
        self.push(Op::Const(X, u64::from(eip)));
        self.push(Op::Store(slot::FPU_FIP, X));
        let modrm = d.imm as u16 & 0xFF;
        self.push(Op::Const(X, u64::from((u16::from(op & 7) << 8) | modrm)));
        self.push(Op::Store(slot::FPU_FOP, X));
        self.push(Op::Const(X, slot::FPU_SEG | crate::Seg::Cs as u64));
        self.push(Op::Store(slot::FPU_FCS, X));
        if let Some(seg) = memory {
            self.push(Op::Store(slot::FPU_FDP, LIN));
            self.push(Op::Const(X, slot::FPU_SEG | seg as u64));
            self.push(Op::Store(slot::FPU_FDS, X));
        }
        self.push(Op::Const(X, 1));
        self.push(Op::Store(slot::FPU_DIRTY, X));
        self.push(Op::Jump(done));

        self.push(Op::Label(bail));
        self.x87_fallback(id, eip);
        self.push(Op::Label(done));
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
        let ones = |l: &mut Self, r: u8| {
            l.push(Op::Const(X, 0xFFFF));
            l.push(Op::Store(slot::FPU_SE + usize::from(r), X));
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
        self.push(Op::Jump(done));
        self.push(Op::Label(bail));
        self.x87_fallback(id, insn.eip);
        self.push(Op::Label(done));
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

    /// Goes to `bail` if physical register `p` is empty.
    fn require_full(&mut self, p: Temp, bail: Label) {
        self.push(Op::Load(X, slot::FPU_EMPTY));
        self.push(Op::ShiftRightBy(X, p));
        self.push(Op::AndConst(X, 1));
        self.push(Op::JumpIfNotZero(X, bail));
    }

    /// Physical register `p` = (`m`, `se`); its empty bit is left as it
    /// is.
    fn set_reg(&mut self, p: Temp, m: Temp, se: Temp) {
        self.push(Op::StoreIndexed { base: slot::FPU_M, index: p, value: m });
        self.push(Op::StoreIndexed { base: slot::FPU_SE, index: p, value: se });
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

    fn clear_c1(&mut self) {
        self.push(Op::Load(X, slot::FPU_SW));
        self.push(Op::AndConst(X, !i32::from(sw::C1)));
        self.push(Op::Store(slot::FPU_SW, X));
    }

    /// Pushes (`m`, `se`), or goes to `bail` if ST(7) is full (stack
    /// overflow). Uses `A`.
    fn fpush(&mut self, m: Temp, se: Temp, bail: Label) {
        self.phys(A, 7);
        self.push(Op::Load(X, slot::FPU_EMPTY));
        self.push(Op::ShiftRightBy(X, A));
        self.push(Op::AndConst(X, 1));
        self.push(Op::JumpIfZero(X, bail));
        self.push(Op::Store(slot::FPU_TOP, A));
        self.set_reg(A, m, se);
        self.fill(A);
        self.clear_c1();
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

    /// `out` = the double at `LIN`, an m32 (`bytes` 4, normal or zero) or
    /// an m64 (not an infinity or NaN). Uses the TLB temporaries.
    fn read_double(&mut self, bytes: usize, out: Temp, bail: Label) {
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
            self.single_to_double(out, bail);
        } else {
            self.push(Op::Move(X, out));
            self.push(Op::ShiftRight(X, 52));
            self.push(Op::AndConst(X, 0x7FF));
            self.push(Op::AddConst(X, -0x7FF));
            self.push(Op::JumpIfZero(X, bail));
        }
    }

    /// `out` = physical register `p` as a double (see [`Self::f80_to_double`]).
    fn read_double_reg(&mut self, p: Temp, out: Temp, bail: Label) {
        self.push(Op::LoadIndexed { temp: R, base: slot::FPU_M, index: p });
        self.push(Op::LoadIndexed { temp: B, base: slot::FPU_SE, index: p });
        self.f80_to_double(R, B, out, bail);
    }

    /// Physical register `p` = itself `arith` the double `src`; uses
    /// `dst` (not `src` or `p`), `R` and `B`.
    fn arith_into(&mut self, p: Temp, dst: Temp, src: Temp, arith: Arith, bail: Label) {
        self.read_double_reg(p, dst, bail);
        if arith.reversed {
            self.push(Op::Float(arith.op, src, dst));
            self.push(Op::Move(dst, src));
        } else {
            self.push(Op::Float(arith.op, dst, src));
        }
        self.double_to_f80(dst, R, B, bail);
        self.set_reg(p, R, B);
    }

    /// The f32 bits in `t` (zero-extended) become the f64's bits, if
    /// normal or zero.
    fn single_to_double(&mut self, t: Temp, bail: Label) {
        let (zero, sign) = (self.label(), self.label());
        // The sign, kept in W.
        self.push(Op::Move(W, t));
        self.push(Op::ShiftRight(W, 31));
        self.push(Op::AndConst(W, 1));
        self.push(Op::ShiftLeft(W, 63));
        self.push(Op::Move(Y, t));
        self.push(Op::ShiftRight(Y, 23));
        self.push(Op::AndConst(Y, 0xFF));
        self.push(Op::JumpIfZero(Y, zero));
        self.push(Op::Move(X, Y));
        self.push(Op::AddConst(X, -0xFF));
        self.push(Op::JumpIfZero(X, bail));
        // Rebiased: 1023 − 127.
        self.push(Op::AddConst(Y, 896));
        self.push(Op::ShiftLeft(Y, 52));
        self.push(Op::AndConst(t, 0x7F_FFFF));
        self.push(Op::ShiftLeft(t, 29));
        self.push(Op::Or(t, Y));
        self.push(Op::Jump(sign));
        self.push(Op::Label(zero));
        self.push(Op::AndConst(t, 0x7FFF_FFFF));
        self.push(Op::JumpIfNotZero(t, bail));
        self.push(Op::Label(sign));
        self.push(Op::Or(t, W));
    }

    /// `out` = the 80-bit value (`m`, `se`) as a double, if it is zero or
    /// a normal number the double holds exactly.
    fn f80_to_double(&mut self, m: Temp, se: Temp, out: Temp, bail: Label) {
        let (zero, sign) = (self.label(), self.label());
        self.push(Op::Move(Y, se));
        self.push(Op::AndConst(Y, 0x7FFF));
        self.push(Op::JumpIfZero(Y, zero));
        // The integer bit set, nothing in the 11 bits a double drops.
        self.push(Op::Move(X, m));
        self.push(Op::ShiftRight(X, 63));
        self.push(Op::JumpIfZero(X, bail));
        self.push(Op::Move(X, m));
        self.push(Op::AndConst(X, 0x7FF));
        self.push(Op::JumpIfNotZero(X, bail));
        // The double's biased exponent, e − 16383 + 1023, from 1 to 2046.
        self.push(Op::AddConst(Y, -15361));
        self.push(Op::Move(W, Y));
        self.push(Op::Const(X, 2046));
        self.push(Op::SetLessUnsigned(W, X));
        self.push(Op::JumpIfZero(W, bail));
        self.push(Op::AddConst(Y, 1));
        self.push(Op::Move(out, Y));
        self.push(Op::ShiftLeft(out, 52));
        self.push(Op::Move(X, m));
        self.push(Op::ShiftLeft(X, 1));
        self.push(Op::ShiftRight(X, 12));
        self.push(Op::Or(out, X));
        self.push(Op::Jump(sign));
        self.push(Op::Label(zero));
        self.push(Op::JumpIfNotZero(m, bail));
        self.push(Op::Const(out, 0));
        self.push(Op::Label(sign));
        self.push(Op::Move(X, se));
        self.push(Op::ShiftRight(X, 15));
        self.push(Op::AndConst(X, 1));
        self.push(Op::ShiftLeft(X, 63));
        self.push(Op::Or(out, X));
    }

    /// (`m`, `se`) = the double `f` as an 80-bit value, if it is zero or
    /// normal.
    fn double_to_f80(&mut self, f: Temp, m: Temp, se: Temp, bail: Label) {
        let (zero, sign) = (self.label(), self.label());
        self.push(Op::Move(se, f));
        self.push(Op::ShiftRight(se, 52));
        self.push(Op::AndConst(se, 0x7FF));
        self.push(Op::JumpIfZero(se, zero));
        self.push(Op::Move(X, se));
        self.push(Op::AddConst(X, -0x7FF));
        self.push(Op::JumpIfZero(X, bail));
        // Rebiased: 16383 − 1023.
        self.push(Op::AddConst(se, 15360));
        self.push(Op::Move(m, f));
        self.push(Op::ShiftLeft(m, 12));
        self.push(Op::ShiftRight(m, 1));
        self.push(Op::Const(X, 1 << 63));
        self.push(Op::Or(m, X));
        self.push(Op::Jump(sign));
        self.push(Op::Label(zero));
        self.push(Op::Move(X, f));
        self.push(Op::ShiftLeft(X, 1));
        self.push(Op::JumpIfNotZero(X, bail));
        self.push(Op::Const(m, 0));
        self.push(Op::Label(sign));
        self.push(Op::Move(X, f));
        self.push(Op::ShiftRight(X, 63));
        self.push(Op::ShiftLeft(X, 15));
        self.push(Op::Or(se, X));
    }
}
