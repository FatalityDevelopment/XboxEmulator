//! The x87 floating-point unit: eight 80-bit registers used as a stack,
//! the control, status and tag words, the last-instruction pointers, and
//! the D8–DF instructions.
//!
//! Values are stored exactly as 80-bit numbers (see [`f80`]). Arithmetic
//! and transcendental functions are computed in f64 and rounded back, so
//! they carry 53 significant bits rather than 64 whatever the precision
//! control says, and the precision (inexact) flag is never raised: a known
//! divergence until a soft-float core replaces it. Loads, stores, integer
//! conversions, comparisons, FXTRACT, FSCALE, FRNDINT and the rounding of
//! FIST are exact and honour the rounding control.
//!
//! Masked exceptions produce the default results (QNaN indefinite, integer
//! indefinite, infinities). An unmasked exception sets ES and leaves the
//! destination unchanged; the next waiting x87 instruction then raises #MF
//! when CR0.NE is set. The legacy FERR#/IRQ 13 path is not wired yet.
//!
//! Reference: Intel SDM volume 1, chapter 8 "Programming with the x87 FPU";
//! volume 2 for each instruction.

pub(crate) mod f80;

use std::cmp::Ordering;

use crate::cpu::{cr0, reg};
use crate::decode::{Operand, Size};
use crate::error::{Fault, Result, ud};
use crate::flags::eflags;
use crate::segment::Seg;
use crate::{Bus, Cpu, vector};
use f80::{F80, Rounding};

/// Status word bits.
pub(crate) mod sw {
    /// Invalid operation.
    pub(crate) const IE: u16 = 1 << 0;
    /// Zero divide.
    pub(crate) const ZE: u16 = 1 << 2;
    /// Overflow.
    pub(crate) const OE: u16 = 1 << 3;
    /// Stack fault (with IE; C1 tells overflow from underflow).
    pub(crate) const SF: u16 = 1 << 6;
    /// Error summary: an unmasked exception is pending.
    pub(crate) const ES: u16 = 1 << 7;
    /// Condition code C0.
    pub(crate) const C0: u16 = 1 << 8;
    /// Condition code C1.
    pub(crate) const C1: u16 = 1 << 9;
    /// Condition code C2.
    pub(crate) const C2: u16 = 1 << 10;
    /// Top of stack (3 bits).
    pub(crate) const TOP: u16 = 7 << 11;
    /// Condition code C3.
    pub(crate) const C3: u16 = 1 << 14;
    /// Busy (mirrors ES).
    pub(crate) const B: u16 = 1 << 15;
    /// The exception flags.
    pub(crate) const EXCEPTIONS: u16 = 0x3F;
}

/// The x87 state.
#[derive(Debug, Clone)]
pub(crate) struct Fpu {
    /// Physical registers R0–R7; ST(i) is `regs[(top + i) & 7]`.
    pub(crate) regs: [F80; 8],
    /// Which physical registers are empty (bit per register).
    pub(crate) empty: u8,
    pub(crate) top: u8,
    /// The status word without TOP.
    pub(crate) sw: u16,
    pub(crate) cw: u16,
    /// Last instruction: CS:EIP, opcode (11 bits), data pointer DS:offset.
    pub(crate) fip: u32,
    pub(crate) fcs: u16,
    pub(crate) fop: u16,
    pub(crate) fdp: u32,
    pub(crate) fds: u16,
}

impl Fpu {
    /// The state after RESET: everything zero, all tags valid (0x5555),
    /// control word 0x0040.
    pub(crate) fn new() -> Self {
        Self {
            regs: [F80::ZERO; 8],
            empty: 0,
            top: 0,
            sw: 0,
            cw: 0x0040,
            fip: 0,
            fcs: 0,
            fop: 0,
            fdp: 0,
            fds: 0,
        }
    }

    /// FNINIT.
    fn init(&mut self) {
        *self = Self { cw: 0x037F, empty: 0xFF, ..Self::new() };
    }

    /// The full status word.
    pub(crate) fn status(&self) -> u16 {
        (self.sw & !sw::TOP) | (u16::from(self.top) << 11)
    }

    fn set_status(&mut self, v: u16) {
        self.top = ((v >> 11) & 7) as u8;
        self.sw = v & !sw::TOP;
        self.update_es();
    }

    /// Sets ES and B from the unmasked pending exceptions.
    fn update_es(&mut self) {
        if self.sw & !self.cw & sw::EXCEPTIONS != 0 {
            self.sw |= sw::ES | sw::B;
        } else {
            self.sw &= !(sw::ES | sw::B);
        }
    }

    fn phys(&self, i: u8) -> usize {
        usize::from((self.top + i) & 7)
    }

    /// ST(i), or `None` if empty.
    fn st(&self, i: u8) -> Option<F80> {
        let p = self.phys(i);
        (self.empty & (1 << p) == 0).then_some(self.regs[p])
    }

    fn set_st(&mut self, i: u8, v: F80) {
        let p = self.phys(i);
        self.regs[p] = v;
        self.empty &= !(1 << p);
    }

    fn pop(&mut self) {
        let p = self.phys(0);
        self.empty |= 1 << p;
        self.top = (self.top + 1) & 7;
    }

    fn rounding(&self) -> Rounding {
        Rounding::from_bits(self.cw >> 10)
    }

    /// Raises exception flags; returns true if all of them are masked (the
    /// operation goes on with its default result).
    fn raise(&mut self, flags: u16) -> bool {
        self.sw |= flags;
        self.update_es();
        flags & !self.cw & sw::EXCEPTIONS == 0
    }

    /// Sets C3–C0 (bits 3–0 of `c` = C3, C2, C1, C0).
    fn set_cc(&mut self, c3: bool, c2: bool, c1: bool, c0: bool) {
        self.sw &= !(sw::C0 | sw::C1 | sw::C2 | sw::C3);
        for (set, bit) in [(c3, sw::C3), (c2, sw::C2), (c1, sw::C1), (c0, sw::C0)] {
            if set {
                self.sw |= bit;
            }
        }
    }

    /// The 2-bit tag of physical register `p`.
    fn tag(&self, p: usize) -> u16 {
        if self.empty & (1 << p) != 0 {
            return 3;
        }
        let v = self.regs[p];
        if v.is_zero() {
            1
        } else if v.exp() == 0x7FFF || v.exp() == 0 || v.is_unsupported() {
            2
        } else {
            0
        }
    }

    /// The full tag word.
    pub(crate) fn tag_word(&self) -> u16 {
        (0..8).map(|p| self.tag(p) << (2 * p)).fold(0, |a, b| a | b)
    }

    fn set_tag_word(&mut self, tw: u16) {
        self.empty = (0..8).filter(|p| (tw >> (2 * p)) & 3 == 3).fold(0, |a, p| a | (1 << p));
    }

    /// The abridged tag (one bit per physical register, set = valid)
    /// FXSAVE stores.
    pub(crate) fn abridged_tag(&self) -> u8 {
        !self.empty
    }

    /// Sets the tags from FXRSTOR's abridged tag.
    pub(crate) fn set_abridged_tag(&mut self, tag: u8) {
        self.empty = !tag;
    }

    /// The last-instruction pointers FXSAVE stores: FOP, FIP, FCS, FDP, FDS.
    pub(crate) fn pointers(&self) -> (u16, u32, u16, u32, u16) {
        (self.fop, self.fip, self.fcs, self.fdp, self.fds)
    }

    /// Restores the pointers and the control and status words (FXRSTOR).
    pub(crate) fn restore_fx(&mut self, cw: u16, status: u16, pointers: (u16, u32, u16, u32, u16)) {
        let (fop, fip, fcs, fdp, fds) = pointers;
        (self.fop, self.fip, self.fcs, self.fdp, self.fds) = (fop & 0x7FF, fip, fcs, fdp, fds);
        self.cw = cw;
        self.set_status(status);
    }

    /// Enters MMX mode (every MMX instruction but EMMS): TOP = 0, all tags
    /// valid.
    pub(crate) fn mmx_enter(&mut self) {
        self.top = 0;
        self.empty = 0;
    }

    /// EMMS: every tag empty.
    pub(crate) fn emms(&mut self) {
        self.empty = 0xFF;
    }

    /// MMn: the significand of physical register n.
    pub(crate) fn mm(&self, n: u8) -> u64 {
        self.regs[usize::from(n & 7)].m
    }

    /// Writes MMn; the exponent and sign become all ones.
    pub(crate) fn set_mm(&mut self, n: u8, v: u64) {
        self.regs[usize::from(n & 7)] = F80 { se: 0xFFFF, m: v };
    }

    /// ST(i) whatever its tag (FSAVE, FXAM of an empty register).
    pub(crate) fn st_raw(&self, i: u8) -> F80 {
        self.regs[self.phys(i)]
    }

    /// Sets ST(i) without touching its tag (FRSTOR, which loads the tags
    /// from the image).
    pub(crate) fn set_st_raw(&mut self, i: u8, v: F80) {
        let p = self.phys(i);
        self.regs[p] = v;
    }
}

/// What a two-operand arithmetic op does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arith {
    Add,
    Mul,
    Sub,
    SubR,
    Div,
    DivR,
}

impl Arith {
    /// From the `reg` field of D8/DC/DA/DE (0 add, 1 mul, 4 sub, 5 subr,
    /// 6 div, 7 divr; 2 and 3 are compares).
    fn from_reg(r: u8) -> Option<Self> {
        Some(match r {
            0 => Self::Add,
            1 => Self::Mul,
            4 => Self::Sub,
            5 => Self::SubR,
            6 => Self::Div,
            7 => Self::DivR,
            _ => return None,
        })
    }
}

/// Memory operand formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mem {
    F32,
    F64,
    F80,
    I16,
    I32,
    I64,
}

impl Cpu {
    /// Forgets the x87 bookkeeping the JIT's fast path does not keep: the
    /// exception flags, C1 and the last-instruction pointers. For tests
    /// comparing the JIT with the interpreter.
    #[doc(hidden)]
    pub fn forget_x87_bookkeeping(&mut self) {
        let f = &mut self.fpu;
        f.sw &= !(sw::EXCEPTIONS | sw::SF | sw::ES | sw::B | sw::C1);
        (f.fip, f.fop, f.fdp, f.fcs, f.fds) = (0, 0, 0, 0, 0);
    }
}

impl Cpu {
    /// D8–DF. CR0.EM/TS have been checked.
    pub(crate) fn x87<B: Bus>(&mut self, bus: &mut B, op: u8) -> Result<()> {
        let m = self.modrm(bus)?;
        self.x87_decoded(bus, op, m.reg, m.op, self.last_modrm)
    }

    /// D8–DF with the ModRM byte `modrm_byte` decoded: its `reg` field and
    /// the `r/m` operand (the decoded-instruction path's entry).
    pub(crate) fn x87_decoded<B: Bus>(
        &mut self,
        bus: &mut B,
        op: u8,
        reg: u8,
        operand: Operand,
        modrm_byte: u8,
    ) -> Result<()> {
        let m = crate::decode::ModRm { reg, op: operand };
        if !no_wait(op, m.reg, m.op) {
            self.x87_pending()?;
        }
        if !control(op, m.reg, m.op) {
            let cs = self.segs[Seg::Cs as usize].selector;
            self.fpu.fip = self.start_eip;
            self.fpu.fcs = cs;
            self.fpu.fop = (u16::from(op & 7) << 8) | u16::from(modrm_byte);
            if let Operand::Mem(seg, offset) = m.op {
                self.fpu.fdp = offset;
                self.fpu.fds = self.segs[seg as usize].selector;
            }
        }
        match m.op {
            Operand::Mem(seg, offset) => self.x87_memory(bus, op, m.reg, seg, offset),
            Operand::Reg(i) => self.x87_register(op, m.reg, i),
        }
    }

    /// FWAIT: raises a pending unmasked exception.
    pub(crate) fn x87_pending(&mut self) -> Result<()> {
        if self.fpu.sw & sw::ES != 0 && self.cr0 & cr0::NE != 0 {
            return Err(Fault::Exception(vector::MF, None));
        }
        Ok(())
    }

    fn read_mem<B: Bus>(&mut self, bus: &mut B, seg: Seg, off: u32, kind: Mem) -> Result<F80> {
        let dword = |cpu: &mut Self, bus: &mut B, at: u32| {
            cpu.read(bus, seg, off.wrapping_add(at), Size::Dword)
        };
        Ok(match kind {
            Mem::F32 => F80::from_f32(f32::from_bits(dword(self, bus, 0)?)),
            Mem::F64 => {
                let lo = dword(self, bus, 0)?;
                let hi = dword(self, bus, 4)?;
                F80::from_f64(f64::from_bits(u64::from(lo) | (u64::from(hi) << 32)))
            }
            Mem::F80 => {
                let lo = dword(self, bus, 0)?;
                let hi = dword(self, bus, 4)?;
                let se = self.read(bus, seg, off.wrapping_add(8), Size::Word)? as u16;
                F80 { se, m: u64::from(lo) | (u64::from(hi) << 32) }
            }
            Mem::I16 => F80::from_i64(i64::from(self.read(bus, seg, off, Size::Word)? as i16)),
            Mem::I32 => F80::from_i64(i64::from(dword(self, bus, 0)? as i32)),
            Mem::I64 => {
                let lo = dword(self, bus, 0)?;
                let hi = dword(self, bus, 4)?;
                F80::from_i64((u64::from(lo) | (u64::from(hi) << 32)) as i64)
            }
        })
    }

    /// Writes a 64-bit value.
    fn write_u64<B: Bus>(&mut self, bus: &mut B, seg: Seg, off: u32, v: u64) -> Result<()> {
        // Check both halves before writing either.
        self.linear(seg, off.wrapping_add(4), Size::Dword, true)?;
        self.write(bus, seg, off, Size::Dword, v as u32)?;
        self.write(bus, seg, off.wrapping_add(4), Size::Dword, (v >> 32) as u32)
    }

    /// Writes an 80-bit value.
    fn write_f80<B: Bus>(&mut self, bus: &mut B, seg: Seg, off: u32, v: F80) -> Result<()> {
        self.linear(seg, off.wrapping_add(8), Size::Word, true)?;
        self.write_u64(bus, seg, off, v.m)?;
        self.write(bus, seg, off.wrapping_add(8), Size::Word, u32::from(v.se))
    }

    /// Stores ST(0) in a memory format, rounding with RC for integers.
    /// Returns false (nothing written) on an unmasked exception.
    fn store<B: Bus>(&mut self, bus: &mut B, seg: Seg, off: u32, kind: Mem) -> Result<bool> {
        let Some(v) = self.fpu.st(0) else {
            if !self.fpu.raise(sw::IE | sw::SF) {
                return Ok(false);
            }
            self.fpu.sw &= !sw::C1;
            return self.store_value(bus, seg, off, kind, F80::INDEFINITE).map(|()| true);
        };
        if matches!(kind, Mem::I16 | Mem::I32 | Mem::I64) {
            let (bits, max) = match kind {
                Mem::I16 => (16, i128::from(i16::MAX)),
                Mem::I32 => (32, i128::from(i32::MAX)),
                _ => (64, i128::from(i64::MAX)),
            };
            let int = match v.round_int(self.fpu.rounding()) {
                Some((i, _)) if i <= max && i >= -max - 1 => i,
                _ => {
                    if !self.fpu.raise(sw::IE) {
                        return Ok(false);
                    }
                    // The integer indefinite: the most negative value.
                    -max - 1
                }
            };
            let raw = (int as u64) & (u64::MAX >> (64 - bits));
            match kind {
                Mem::I16 => self.write(bus, seg, off, Size::Word, raw as u32)?,
                Mem::I32 => self.write(bus, seg, off, Size::Dword, raw as u32)?,
                _ => self.write_u64(bus, seg, off, raw)?,
            }
            return Ok(true);
        }
        if v.is_snan() && !self.fpu.raise(sw::IE) {
            return Ok(false);
        }
        self.store_value(bus, seg, off, kind, v).map(|()| true)
    }

    fn store_value<B: Bus>(
        &mut self,
        bus: &mut B,
        seg: Seg,
        off: u32,
        kind: Mem,
        v: F80,
    ) -> Result<()> {
        match kind {
            Mem::F32 => {
                let f = v.to_f32();
                let f = if v.is_nan() { quiet32(f) } else { f };
                self.write(bus, seg, off, Size::Dword, f.to_bits())
            }
            Mem::F64 => {
                let f = v.to_f64();
                self.write_u64(bus, seg, off, f.to_bits())
            }
            Mem::F80 => self.write_f80(bus, seg, off, v),
            Mem::I16 => self.write(bus, seg, off, Size::Word, 0x8000),
            Mem::I32 => self.write(bus, seg, off, Size::Dword, 0x8000_0000),
            Mem::I64 => self.write_u64(bus, seg, off, 1 << 63),
        }
    }

    /// Pushes a value; on stack overflow (ST(7) in use) raises IE|SF with
    /// C1 set and pushes the indefinite if masked.
    fn fpush(&mut self, v: F80) {
        let top = (self.fpu.top + 7) & 7;
        if self.fpu.empty & (1 << top) == 0 {
            if !self.fpu.raise(sw::IE | sw::SF) {
                self.fpu.sw |= sw::C1;
                return;
            }
            self.fpu.sw |= sw::C1;
            self.fpu.top = top;
            self.fpu.set_st(0, F80::INDEFINITE);
            return;
        }
        self.fpu.sw &= !sw::C1;
        self.fpu.top = top;
        self.fpu.set_st(0, v);
    }

    /// ST(i) for reading; on underflow (empty) raises IE|SF and returns the
    /// indefinite if masked, `None` if unmasked (the instruction stops).
    fn fread(&mut self, i: u8) -> Option<F80> {
        match self.fpu.st(i) {
            Some(v) => Some(v),
            None => {
                let masked = self.fpu.raise(sw::IE | sw::SF);
                self.fpu.sw &= !sw::C1;
                masked.then_some(F80::INDEFINITE)
            }
        }
    }

    /// The memory forms.
    fn x87_memory<B: Bus>(&mut self, bus: &mut B, op: u8, r: u8, seg: Seg, off: u32) -> Result<()> {
        let float = |op: u8| match op {
            0xD8 => Mem::F32,
            0xDA => Mem::I32,
            0xDC => Mem::F64,
            _ => Mem::I16,
        };
        match op {
            0xD8 | 0xDA | 0xDC | 0xDE => {
                let src = self.read_mem(bus, seg, off, float(op))?;
                match Arith::from_reg(r) {
                    Some(a) => self.arith_st0(a, src),
                    None => self.compare(src, r == 3, false),
                }
            }
            0xD9 => match r {
                0 => {
                    let v = self.read_mem(bus, seg, off, Mem::F32)?;
                    self.load(v);
                }
                2 | 3 => {
                    if self.store(bus, seg, off, Mem::F32)? && r == 3 {
                        self.fpu.pop();
                    }
                }
                4 => self.fldenv(bus, seg, off)?,
                5 => {
                    self.fpu.cw = self.read(bus, seg, off, Size::Word)? as u16;
                    self.fpu.update_es();
                }
                6 => self.fnstenv(bus, seg, off)?,
                7 => self.write(bus, seg, off, Size::Word, u32::from(self.fpu.cw))?,
                _ => return ud(),
            },
            0xDB => match r {
                0 => {
                    let v = self.read_mem(bus, seg, off, Mem::I32)?;
                    self.fpush(v);
                }
                2 | 3 => {
                    if self.store(bus, seg, off, Mem::I32)? && r == 3 {
                        self.fpu.pop();
                    }
                }
                5 => {
                    let v = self.read_mem(bus, seg, off, Mem::F80)?;
                    self.fpush(v);
                }
                7 => {
                    if self.store(bus, seg, off, Mem::F80)? {
                        self.fpu.pop();
                    }
                }
                _ => return ud(),
            },
            0xDD => match r {
                0 => {
                    let v = self.read_mem(bus, seg, off, Mem::F64)?;
                    self.load(v);
                }
                2 | 3 => {
                    if self.store(bus, seg, off, Mem::F64)? && r == 3 {
                        self.fpu.pop();
                    }
                }
                4 => {
                    self.fldenv(bus, seg, off)?;
                    let env = self.env_size();
                    for i in 0..8u8 {
                        let v = self.read_mem(
                            bus,
                            seg,
                            off.wrapping_add(env + 10 * u32::from(i)),
                            Mem::F80,
                        )?;
                        self.fpu.set_st_raw(i, v);
                    }
                }
                6 => {
                    self.fnstenv(bus, seg, off)?;
                    let env = self.env_size();
                    for i in 0..8u8 {
                        let v = self.fpu.st_raw(i);
                        self.write_f80(bus, seg, off.wrapping_add(env + 10 * u32::from(i)), v)?;
                    }
                    self.fpu.init();
                }
                7 => self.write(bus, seg, off, Size::Word, u32::from(self.fpu.status()))?,
                _ => return ud(),
            },
            _ => match r {
                0 => {
                    let v = self.read_mem(bus, seg, off, Mem::I16)?;
                    self.fpush(v);
                }
                2 | 3 => {
                    if self.store(bus, seg, off, Mem::I16)? && r == 3 {
                        self.fpu.pop();
                    }
                }
                4 => {
                    let v = self.fbld(bus, seg, off)?;
                    self.fpush(v);
                }
                5 => {
                    let v = self.read_mem(bus, seg, off, Mem::I64)?;
                    self.fpush(v);
                }
                6 => {
                    if self.fbstp(bus, seg, off)? {
                        self.fpu.pop();
                    }
                }
                7 => {
                    if self.store(bus, seg, off, Mem::I64)? {
                        self.fpu.pop();
                    }
                }
                _ => return ud(),
            },
        }
        Ok(())
    }

    /// FLD from memory: an SNaN raises IE and loads as a QNaN.
    fn load(&mut self, v: F80) {
        if v.is_snan() && !self.fpu.raise(sw::IE) {
            return;
        }
        self.fpush(if v.is_snan() { quiet(v) } else { v });
    }

    /// The register forms.
    fn x87_register(&mut self, op: u8, r: u8, i: u8) -> Result<()> {
        match (op, r) {
            (0xD8, _) => match Arith::from_reg(r) {
                Some(a) => {
                    if let Some(src) = self.fread(i) {
                        self.arith_st0(a, src);
                    }
                }
                None => {
                    if let Some(src) = self.fread(i) {
                        self.compare(src, r == 3, false);
                    }
                }
            },
            (0xDC | 0xDE, _) => {
                // ST(i) = ST(i) op ST(0); here 4/5 and 6/7 swap meaning.
                let a = match r {
                    0 => Some(Arith::Add),
                    1 => Some(Arith::Mul),
                    4 => Some(Arith::SubR),
                    5 => Some(Arith::Sub),
                    6 => Some(Arith::DivR),
                    7 => Some(Arith::Div),
                    _ => None,
                };
                match a {
                    Some(a) => {
                        self.arith_sti(a, i);
                        if op == 0xDE {
                            self.fpu.pop();
                        }
                    }
                    // DC D0/D8 and DE D0: compare aliases; DE D9: FCOMPP.
                    None if op == 0xDE && r == 3 && i == 1 => {
                        if let Some(src) = self.fread(1) {
                            self.compare(src, true, false);
                            self.fpu.pop();
                        }
                    }
                    None if op == 0xDE && r == 3 => return ud(),
                    None => {
                        if let Some(src) = self.fread(i) {
                            self.compare(src, r == 3 || op == 0xDE, false);
                        }
                    }
                }
            }
            (0xD9, 0) => {
                if let Some(v) = self.fread(i) {
                    self.fpush(v);
                }
            }
            (0xD9, 1) | (0xDD, 1) | (0xDF, 1) => self.fxch(i),
            (0xD9, 2) if i == 0 => {}
            (0xD9, 3) | (0xDF, 2) | (0xDF, 3) => self.fst_reg(i, true),
            (0xD9, 4) => self.d9_e0(i)?,
            (0xD9, 5) => self.load_constant(i)?,
            (0xD9, 6) => self.d9_f0(i),
            (0xD9, 7) => self.d9_f8(i),
            (0xDA, 0..=3) | (0xDB, 0..=3) => self.fcmov(op, r, i),
            (0xDA, 5) if i == 1 => {
                if let Some(src) = self.fread(1) {
                    self.compare(src, true, true);
                    self.fpu.pop();
                }
            }
            (0xDB, 4) => match i {
                // FENI, FDISI, FSETPM: no-ops after the 287.
                0 | 1 | 4 => {}
                2 => {
                    self.fpu.sw &= !(sw::EXCEPTIONS | sw::SF | sw::ES | sw::B);
                }
                3 => self.fpu.init(),
                _ => return ud(),
            },
            (0xDB, 5) | (0xDB, 6) | (0xDF, 5) | (0xDF, 6) => {
                if let Some(src) = self.fread(i) {
                    self.compare_eflags(src, r == 5);
                    if op == 0xDF {
                        self.fpu.pop();
                    }
                }
            }
            (0xDD, 0) | (0xDF, 0) => {
                let p = self.fpu.phys(i);
                self.fpu.empty |= 1 << p;
                if op == 0xDF {
                    self.fpu.pop();
                }
            }
            (0xDD, 2) | (0xDD, 3) => self.fst_reg(i, r == 3),
            (0xDD, 4) | (0xDD, 5) => {
                if let Some(src) = self.fread(i) {
                    self.compare(src, r == 5, true);
                }
            }
            (0xDF, 4) if i == 0 => {
                let status = u32::from(self.fpu.status());
                self.set(Size::Word, reg::EAX as u8, status);
            }
            _ => return ud(),
        }
        Ok(())
    }

    /// ST(0) = ST(0) op src.
    fn arith_st0(&mut self, a: Arith, src: F80) {
        let Some(dst) = self.fread(0) else { return };
        if let Some(r) = self.compute(a, dst, src) {
            self.fpu.set_st(0, r);
        }
    }

    /// ST(i) = ST(i) op ST(0) (with SubR/DivR reversing).
    fn arith_sti(&mut self, a: Arith, i: u8) {
        let (Some(dst), Some(src)) = (self.fread(i), self.fread(0)) else { return };
        if let Some(r) = self.compute(a, dst, src) {
            self.fpu.set_st(i, r);
        }
    }

    /// `dst op src`, with the exception rules; `None` when an unmasked
    /// exception leaves the destination alone.
    fn compute(&mut self, a: Arith, dst: F80, src: F80) -> Option<F80> {
        if dst.is_nan() || src.is_nan() {
            let invalid = dst.is_snan() || src.is_snan();
            if invalid && !self.fpu.raise(sw::IE) {
                return None;
            }
            return Some(propagate_nan(dst, src));
        }
        if dst.is_unsupported() || src.is_unsupported() {
            return self.fpu.raise(sw::IE).then_some(F80::INDEFINITE);
        }
        let (x, y) = (dst.to_f64(), src.to_f64());
        let r = match a {
            Arith::Add => x + y,
            Arith::Mul => x * y,
            Arith::Sub => x - y,
            Arith::SubR => y - x,
            Arith::Div | Arith::DivR => {
                let (n, d) = if a == Arith::Div { (x, y) } else { (y, x) };
                if d == 0.0 && n != 0.0 && n.is_finite() && !self.fpu.raise(sw::ZE) {
                    return None;
                }
                n / d
            }
        };
        if r.is_nan() {
            return self.fpu.raise(sw::IE).then_some(F80::INDEFINITE);
        }
        let overflow = r.is_infinite()
            && x.is_finite()
            && y.is_finite()
            && !matches!(a, Arith::Div | Arith::DivR);
        if overflow && !self.fpu.raise(sw::OE) {
            return None;
        }
        Some(F80::from_f64(r))
    }

    /// FCOM/FCOMP/FUCOM/FUCOMP family: ST(0) against `src`, into C3/C2/C0.
    fn compare(&mut self, src: F80, pop: bool, unordered_ok: bool) {
        let Some(st0) = self.fread(0) else { return };
        let ord = st0.compare(src);
        let invalid = match ord {
            None => !unordered_ok || st0.is_snan() || src.is_snan(),
            Some(_) => st0.is_unsupported() || src.is_unsupported(),
        };
        if invalid && !self.fpu.raise(sw::IE) {
            return;
        }
        let (c3, c2, c0) = match ord {
            Some(Ordering::Greater) => (false, false, false),
            Some(Ordering::Less) => (false, false, true),
            Some(Ordering::Equal) => (true, false, false),
            None => (true, true, true),
        };
        self.fpu.set_cc(c3, c2, false, c0);
        if pop {
            self.fpu.pop();
        }
    }

    /// FCOMI/FUCOMI(P): ST(0) against ST(i), into ZF, PF, CF.
    fn compare_eflags(&mut self, src: F80, unordered_ok: bool) {
        let Some(st0) = self.fread(0) else { return };
        let ord = st0.compare(src);
        if ord.is_none()
            && (!unordered_ok || st0.is_snan() || src.is_snan())
            && !self.fpu.raise(sw::IE)
        {
            return;
        }
        let bits = match ord {
            Some(Ordering::Greater) => 0,
            Some(Ordering::Less) => eflags::CF,
            Some(Ordering::Equal) => eflags::ZF,
            None => eflags::ZF | eflags::PF | eflags::CF,
        };
        self.flags.set_arith(bits);
        self.fpu.sw &= !sw::C1;
    }

    fn fxch(&mut self, i: u8) {
        let (a, b) = (self.fread(0), self.fread(i));
        let (Some(a), Some(b)) = (a, b) else { return };
        self.fpu.set_st(0, b);
        self.fpu.set_st(i, a);
        self.fpu.sw &= !sw::C1;
    }

    /// FST/FSTP ST(i).
    fn fst_reg(&mut self, i: u8, pop: bool) {
        let Some(v) = self.fread(0) else { return };
        self.fpu.set_st(i, v);
        if pop {
            self.fpu.pop();
        }
    }

    /// FCMOVcc.
    fn fcmov(&mut self, op: u8, r: u8, i: u8) {
        let cond = match r {
            0 => self.flags.cf(),
            1 => self.flags.zf(),
            2 => self.flags.cf() || self.flags.zf(),
            _ => self.flags.pf(),
        };
        let cond = if op == 0xDB { !cond } else { cond };
        let Some(src) = self.fread(i) else { return };
        if cond {
            self.fpu.set_st(0, src);
        }
    }

    /// D9 E0–E7: FCHS, FABS, FTST, FXAM.
    fn d9_e0(&mut self, i: u8) -> Result<()> {
        match i {
            0 | 1 => {
                let Some(v) = self.fread(0) else { return Ok(()) };
                self.fpu.set_st(0, if i == 0 { v.neg() } else { v.abs() });
                self.fpu.sw &= !sw::C1;
            }
            4 => self.compare(F80::ZERO, false, false),
            5 => {
                let (class, sign) = match self.fpu.st(0) {
                    Some(v) => (v.class(), v.negative()),
                    None => (0b101, self.fpu.st_raw(0).negative()),
                };
                self.fpu.set_cc(class & 4 != 0, class & 2 != 0, sign, class & 1 != 0);
            }
            _ => return ud(),
        }
        Ok(())
    }

    /// D9 E8–EE: FLD1, FLDL2T, FLDL2E, FLDPI, FLDLG2, FLDLN2, FLDZ (the
    /// 64-bit constants, rounded to nearest).
    fn load_constant(&mut self, i: u8) -> Result<()> {
        let m: u64 = match i {
            0 => {
                self.fpush(F80::ONE);
                return Ok(());
            }
            1 => 0xD49A_784B_CD1B_8AFE,
            2 => 0xB8AA_3B29_5C17_F0BC,
            3 => 0xC90F_DAA2_2168_C235,
            4 => 0x9A20_9A84_FBCF_F799,
            5 => 0xB172_17F7_D1CF_79AC,
            6 => {
                self.fpush(F80::ZERO);
                return Ok(());
            }
            _ => return ud(),
        };
        let se = match i {
            1 => 0x4000,
            2 | 3 => 0x3FFF,
            4 => 0x3FFD,
            _ => 0x3FFE,
        };
        self.fpush(F80 { se, m });
        Ok(())
    }

    /// D9 F0–F7: F2XM1, FYL2X, FPTAN, FPATAN, FXTRACT, FPREM1, FDECSTP,
    /// FINCSTP.
    fn d9_f0(&mut self, i: u8) {
        match i {
            0 => self.unary(|x| (x * std::f64::consts::LN_2).exp_m1()),
            1 => self.binary_pop(|x, y| y * x.log2()),
            2 => {
                let Some(v) = self.fread(0) else { return };
                let x = v.to_f64();
                if x.abs() >= 2f64.powi(63) {
                    self.fpu.sw |= sw::C2;
                    return;
                }
                self.fpu.set_st(0, F80::from_f64(x.tan()));
                self.fpu.sw &= !sw::C2;
                self.fpush(F80::ONE);
            }
            3 => self.binary_pop(|x, y| y.atan2(x)),
            4 => {
                let Some(v) = self.fread(0) else { return };
                match v.extract() {
                    Some((e, s)) if !v.is_nan() && !v.is_inf() => {
                        self.fpu.set_st(0, e);
                        self.fpush(s);
                    }
                    _ if v.is_zero() => {
                        if self.fpu.raise(sw::ZE) {
                            self.fpu.set_st(0, F80::from_f64(f64::NEG_INFINITY));
                            self.fpush(v);
                        }
                    }
                    _ => {
                        let e = if v.is_inf() { F80::from_f64(f64::INFINITY) } else { v };
                        self.fpu.set_st(0, e);
                        self.fpush(v);
                    }
                }
            }
            5 => self.prem(true),
            6 => {
                self.fpu.top = (self.fpu.top + 7) & 7;
                self.fpu.sw &= !sw::C1;
            }
            _ => {
                self.fpu.top = (self.fpu.top + 1) & 7;
                self.fpu.sw &= !sw::C1;
            }
        }
    }

    /// D9 F8–FF: FPREM, FYL2XP1, FSQRT, FSINCOS, FRNDINT, FSCALE, FSIN,
    /// FCOS.
    fn d9_f8(&mut self, i: u8) {
        match i {
            0 => self.prem(false),
            1 => self.binary_pop(|x, y| y * x.ln_1p() / std::f64::consts::LN_2),
            2 => self.unary(f64::sqrt),
            3 => {
                let Some(v) = self.fread(0) else { return };
                let x = v.to_f64();
                if x.abs() >= 2f64.powi(63) {
                    self.fpu.sw |= sw::C2;
                    return;
                }
                self.fpu.sw &= !sw::C2;
                self.fpu.set_st(0, F80::from_f64(x.sin()));
                self.fpush(F80::from_f64(x.cos()));
            }
            4 => {
                let Some(v) = self.fread(0) else { return };
                let (r, _) = v.round(self.fpu.rounding());
                self.fpu.set_st(0, r);
            }
            5 => {
                let (Some(x), Some(n)) = (self.fread(0), self.fread(1)) else { return };
                let n = n.round_int(Rounding::Truncate).map_or(i32::MAX, |(n, _)| {
                    n.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32
                });
                self.fpu.set_st(0, x.scale(n));
            }
            6 | 7 => {
                let Some(v) = self.fread(0) else { return };
                let x = v.to_f64();
                if x.abs() >= 2f64.powi(63) {
                    self.fpu.sw |= sw::C2;
                    return;
                }
                self.fpu.sw &= !sw::C2;
                self.fpu.set_st(0, F80::from_f64(if i == 6 { x.sin() } else { x.cos() }));
            }
            _ => unreachable!("i is 0-7"),
        }
    }

    /// ST(0) = f(ST(0)).
    fn unary(&mut self, f: impl Fn(f64) -> f64) {
        let Some(v) = self.fread(0) else { return };
        let r = f(v.to_f64());
        if r.is_nan() && !v.is_nan() && !self.fpu.raise(sw::IE) {
            return;
        }
        self.fpu
            .set_st(0, if r.is_nan() && !v.is_nan() { F80::INDEFINITE } else { F80::from_f64(r) });
    }

    /// ST(1) = f(ST(0), ST(1)), then pop.
    fn binary_pop(&mut self, f: impl Fn(f64, f64) -> f64) {
        let (Some(x), Some(y)) = (self.fread(0), self.fread(1)) else { return };
        let r = f(x.to_f64(), y.to_f64());
        if r.is_nan() && !x.is_nan() && !y.is_nan() && !self.fpu.raise(sw::IE) {
            return;
        }
        self.fpu.set_st(1, F80::from_f64(r));
        self.fpu.pop();
    }

    /// FPREM (truncating quotient) and FPREM1 (nearest): one complete
    /// reduction; C0, C3, C1 get the low three quotient bits.
    fn prem(&mut self, ieee: bool) {
        let (Some(x), Some(y)) = (self.fread(0), self.fread(1)) else { return };
        let (a, b) = (x.to_f64(), y.to_f64());
        if b == 0.0 || a.is_infinite() || a.is_nan() || b.is_nan() {
            if self.fpu.raise(sw::IE) {
                self.fpu.set_st(0, F80::INDEFINITE);
            }
            return;
        }
        let q = a / b;
        let q = if ieee { q.round_ties_even() } else { q.trunc() };
        let r = if ieee { a - q * b } else { a % b };
        let qi = q.abs() as u64;
        self.fpu.set_cc(qi & 2 != 0, false, qi & 1 != 0, qi & 4 != 0);
        self.fpu.set_st(0, F80::from_f64(r));
    }

    /// The size of the FSTENV image: 28 bytes with 32-bit operands, 14
    /// with 16-bit.
    fn env_size(&self) -> u32 {
        if self.p.opsize32 { 28 } else { 14 }
    }

    /// FNSTENV: stores the environment, then masks every exception.
    fn fnstenv<B: Bus>(&mut self, bus: &mut B, seg: Seg, off: u32) -> Result<()> {
        let f = &self.fpu;
        let (cw, status, tw) = (u32::from(f.cw), u32::from(f.status()), u32::from(f.tag_word()));
        let (fip, fcs, fop, fdp, fds) =
            (f.fip, u32::from(f.fcs), u32::from(f.fop), f.fdp, u32::from(f.fds));
        let real = !self.protected();
        let words: Vec<(Size, u32)> = if self.p.opsize32 {
            let (w4, w5, w6, w7) = if real {
                (fip & 0xFFFF, ((fip >> 16) << 12) | fop, fdp & 0xFFFF, (fdp >> 16) << 12)
            } else {
                (fip, fcs | (fop << 16), fdp, fds)
            };
            vec![
                (Size::Dword, 0xFFFF_0000 | cw),
                (Size::Dword, 0xFFFF_0000 | status),
                (Size::Dword, 0xFFFF_0000 | tw),
                (Size::Dword, w4),
                (Size::Dword, w5),
                (Size::Dword, w6),
                (Size::Dword, w7),
            ]
        } else {
            let (w3, w4, w5, w6) = if real {
                (fip & 0xFFFF, ((fip >> 16) << 12) | fop, fdp & 0xFFFF, (fdp >> 16) << 12)
            } else {
                (fip, fcs, fdp, fds)
            };
            [cw, status, tw, w3, w4, w5, w6].into_iter().map(|v| (Size::Word, v)).collect()
        };
        let mut at = off;
        for (size, v) in words {
            self.write(bus, seg, at, size, v)?;
            at = at.wrapping_add(size.bytes());
        }
        self.fpu.cw |= sw::EXCEPTIONS;
        self.fpu.update_es();
        Ok(())
    }

    /// FLDENV.
    fn fldenv<B: Bus>(&mut self, bus: &mut B, seg: Seg, off: u32) -> Result<()> {
        let (size, n) = if self.p.opsize32 { (Size::Dword, 7) } else { (Size::Word, 7) };
        let mut v = [0u32; 7];
        for (i, w) in v.iter_mut().enumerate().take(n) {
            *w = self.read(bus, seg, off.wrapping_add(i as u32 * size.bytes()), size)?;
        }
        let real = !self.protected();
        let f = &mut self.fpu;
        f.cw = v[0] as u16;
        f.set_tag_word(v[2] as u16);
        if size == Size::Dword {
            if real {
                f.fip = (v[3] & 0xFFFF) | ((v[4] >> 12) << 16);
                f.fop = (v[4] & 0x7FF) as u16;
                f.fdp = (v[5] & 0xFFFF) | ((v[6] >> 12) << 16);
            } else {
                (f.fip, f.fcs, f.fop, f.fdp, f.fds) =
                    (v[3], v[4] as u16, ((v[4] >> 16) & 0x7FF) as u16, v[5], v[6] as u16);
            }
        } else if real {
            f.fip = (v[3] & 0xFFFF) | ((v[4] >> 12) << 16);
            f.fop = (v[4] & 0x7FF) as u16;
            f.fdp = (v[5] & 0xFFFF) | ((v[6] >> 12) << 16);
        } else {
            (f.fip, f.fcs, f.fdp, f.fds) = (v[3], v[4] as u16, v[5], v[6] as u16);
        }
        f.set_status(v[1] as u16);
        Ok(())
    }

    /// FBLD: 18 packed BCD digits and a sign byte.
    fn fbld<B: Bus>(&mut self, bus: &mut B, seg: Seg, off: u32) -> Result<F80> {
        let mut value: i64 = 0;
        for i in (0..9).rev() {
            let b = self.read(bus, seg, off.wrapping_add(i), Size::Byte)?;
            value = value * 100 + i64::from((b >> 4) * 10 + (b & 0xF));
        }
        let sign = self.read(bus, seg, off.wrapping_add(9), Size::Byte)?;
        let v = F80::from_i64(value);
        Ok(if sign & 0x80 != 0 { v.neg() } else { v })
    }

    /// FBSTP: ST(0) rounded to 18 BCD digits. Returns false on an unmasked
    /// exception.
    fn fbstp<B: Bus>(&mut self, bus: &mut B, seg: Seg, off: u32) -> Result<bool> {
        let Some(v) = self.fread(0) else { return Ok(false) };
        let int = match v.round_int(self.fpu.rounding()) {
            Some((i, _)) if i.unsigned_abs() < 1_000_000_000_000_000_000 => Some(i),
            _ => None,
        };
        let mut bytes = [0u8; 10];
        match int {
            Some(i) => {
                let mut n = i.unsigned_abs();
                for b in bytes.iter_mut().take(9) {
                    *b = ((n % 10) | ((n / 10 % 10) << 4)) as u8;
                    n /= 100;
                }
                bytes[9] = if v.negative() { 0x80 } else { 0 };
            }
            None => {
                if !self.fpu.raise(sw::IE) {
                    return Ok(false);
                }
                // The packed BCD indefinite.
                bytes = [0, 0, 0, 0, 0, 0, 0, 0xC0, 0xFF, 0xFF];
            }
        }
        self.linear(seg, off.wrapping_add(9), Size::Byte, true)?;
        for (i, b) in bytes.iter().enumerate() {
            self.write(bus, seg, off.wrapping_add(i as u32), Size::Byte, u32::from(*b))?;
        }
        Ok(true)
    }
}

/// FNINIT, FNCLEX, FNSTSW, FNSTCW, FNSTENV, FNSAVE: the instructions that
/// do not check for a pending unmasked exception.
fn no_wait(op: u8, reg: u8, operand: Operand) -> bool {
    match (op, operand) {
        (0xD9 | 0xDD, Operand::Mem(..)) => matches!(reg, 6 | 7),
        (0xDB, Operand::Reg(i)) => reg == 4 && matches!(i, 2 | 3),
        (0xDF, Operand::Reg(0)) => reg == 4,
        _ => false,
    }
}

/// The control instructions, which leave the last-instruction pointers
/// alone: FLDCW, FSTCW, FSTSW, FLDENV, FSTENV, FRSTOR, FSAVE, FCLEX, FINIT
/// (and the no-ops beside them).
fn control(op: u8, reg: u8, operand: Operand) -> bool {
    match (op, operand) {
        (0xD9, Operand::Mem(..)) => matches!(reg, 4..=7),
        (0xDD, Operand::Mem(..)) => matches!(reg, 4 | 6 | 7),
        (0xDB, Operand::Reg(i)) => reg == 4 && matches!(i, 0..=4),
        (0xDF, Operand::Reg(0)) => reg == 4,
        _ => false,
    }
}

/// A NaN with its quiet bit set.
fn quiet(v: F80) -> F80 {
    F80 { m: v.m | (1 << 62), ..v }
}

fn quiet32(f: f32) -> f32 {
    f32::from_bits(f.to_bits() | 0x0040_0000)
}

/// The NaN an operation with a NaN operand returns: the one with the
/// larger significand when both are NaNs, quieted.
fn propagate_nan(a: F80, b: F80) -> F80 {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => quiet(if (a.m << 1) >= (b.m << 1) { a } else { b }),
        (true, false) => quiet(a),
        _ => quiet(b),
    }
}

xbox_state::fields!(Fpu { regs, empty, top, sw, cw, fip, fcs, fop, fdp, fds });
