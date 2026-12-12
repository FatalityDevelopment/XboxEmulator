//! MMX and SSE as the Pentium III has them: MMX with the SSE integer
//! additions on the MMX registers, and SSE (single precision) on XMM0–7
//! with MXCSR. SSE2 and later encodings (most `66`- and `F2`-prefixed
//! forms) raise #UD, as on the real chip.
//!
//! The MMX registers are the significands of the x87 physical registers:
//! every MMX instruction but EMMS sets TOP to 0 and marks all tags valid,
//! and a write sets that register's sign and exponent to all ones.
//!
//! SSE arithmetic is done in f32, which is IEEE single precision rounded
//! to nearest, as the hardware does by default; the other MXCSR rounding
//! modes are honoured by conversions to integers but not yet by
//! arithmetic. MXCSR's exception flags are derived by comparing with the
//! f64 result. Exceptions are precise: an unmasked one raises #XM (or #UD
//! when CR4.OSXMMEXCPT is clear) before any destination is written.
//! RCPPS/RSQRTPS return exact results where the hardware's are 12-bit
//! approximations.
//!
//! Reference: Intel SDM volume 1, chapters 9 and 10; volume 2 for each
//! instruction.

mod mmx;
mod sse;

use crate::cpu::{cr0, cr4};
use crate::decode::{ModRm, Operand, Rep, Size};
use crate::error::{Fault, Result, gp, ud};
use crate::segment::Seg;
use crate::x87::f80::F80;
use crate::{Bus, Cpu, vector};

/// MXCSR bits.
pub(crate) mod mxcsr {
    /// Invalid operation.
    pub(crate) const IE: u32 = 1 << 0;
    /// Denormal operand.
    pub(crate) const DE: u32 = 1 << 1;
    /// Divide by zero.
    pub(crate) const ZE: u32 = 1 << 2;
    /// Overflow.
    pub(crate) const OE: u32 = 1 << 3;
    /// Underflow.
    pub(crate) const UE: u32 = 1 << 4;
    /// Precision.
    pub(crate) const PE: u32 = 1 << 5;
    /// The exception masks start here (bits 12–7).
    pub(crate) const MASK_SHIFT: u32 = 7;
    /// Flush to zero.
    pub(crate) const FZ: u32 = 1 << 15;
    /// The value after reset: every exception masked.
    pub(crate) const RESET: u32 = 0x1F80;
    /// The writable bits on the Pentium III (no DAZ, bit 6).
    pub(crate) const WRITABLE: u32 = 0xFFBF;
}

/// The SSE register file.
#[derive(Debug, Clone)]
pub(crate) struct Sse {
    pub(crate) xmm: [u128; 8],
    pub(crate) mxcsr: u32,
}

impl Sse {
    pub(crate) fn new() -> Self {
        Self { xmm: [0; 8], mxcsr: mxcsr::RESET }
    }
}

impl Cpu {
    /// The MMX and SSE part of the `0F` map.
    pub(crate) fn simd<B: Bus>(&mut self, bus: &mut B, op: u8) -> Result<()> {
        // No Pentium III instruction here takes 66 or F2.
        if self.p.has66 || self.p.rep == Rep::Repne {
            return ud();
        }
        match op {
            0x10..=0x17 | 0x28..=0x2F | 0x50..=0x5F | 0xC2 | 0xC6 => {
                self.sse_available()?;
                self.sse(bus, op)
            }
            0xAE => self.group15(bus),
            _ if self.p.rep == Rep::Repe => ud(),
            _ => {
                self.mmx_available()?;
                self.mmx(bus, op)
            }
        }
    }

    /// MMX instructions: #UD with CR0.EM, #NM with CR0.TS, then a pending
    /// x87 exception.
    pub(crate) fn mmx_available(&mut self) -> Result<()> {
        if self.cr0 & cr0::EM != 0 {
            return ud();
        }
        if self.cr0 & cr0::TS != 0 {
            return Err(Fault::Exception(vector::NM, None));
        }
        self.x87_pending()
    }

    /// SSE instructions: #UD with CR0.EM or without CR4.OSFXSR, #NM with
    /// CR0.TS.
    fn sse_available(&self) -> Result<()> {
        if self.cr0 & cr0::EM != 0 || self.cr4 & cr4::OSFXSR == 0 {
            return ud();
        }
        if self.cr0 & cr0::TS != 0 {
            return Err(Fault::Exception(vector::NM, None));
        }
        Ok(())
    }

    /// Reads 64 bits of memory.
    pub(crate) fn read_u64<B: Bus>(&mut self, bus: &mut B, seg: Seg, off: u32) -> Result<u64> {
        let lo = self.read(bus, seg, off, Size::Dword)?;
        let hi = self.read(bus, seg, off.wrapping_add(4), Size::Dword)?;
        Ok(u64::from(lo) | (u64::from(hi) << 32))
    }

    /// Writes 64 bits of memory, checking both halves first.
    pub(crate) fn write_mem64<B: Bus>(
        &mut self,
        bus: &mut B,
        seg: Seg,
        off: u32,
        v: u64,
    ) -> Result<()> {
        self.linear(seg, off.wrapping_add(4), Size::Dword, true)?;
        self.write(bus, seg, off, Size::Dword, v as u32)?;
        self.write(bus, seg, off.wrapping_add(4), Size::Dword, (v >> 32) as u32)
    }

    /// #GP(0) unless the operand is 16-byte aligned.
    fn check_aligned(&self, seg: Seg, off: u32) -> Result<()> {
        if self.segs[seg as usize].base.wrapping_add(off) & 15 != 0 {
            return gp(0);
        }
        Ok(())
    }

    /// Reads 128 bits of memory.
    fn read_u128<B: Bus>(
        &mut self,
        bus: &mut B,
        seg: Seg,
        off: u32,
        aligned: bool,
    ) -> Result<u128> {
        if aligned {
            self.check_aligned(seg, off)?;
        }
        let lo = self.read_u64(bus, seg, off)?;
        let hi = self.read_u64(bus, seg, off.wrapping_add(8))?;
        Ok(u128::from(lo) | (u128::from(hi) << 64))
    }

    /// Writes 128 bits of memory, checking every part first.
    fn write_u128<B: Bus>(
        &mut self,
        bus: &mut B,
        seg: Seg,
        off: u32,
        v: u128,
        aligned: bool,
    ) -> Result<()> {
        if aligned {
            self.check_aligned(seg, off)?;
        }
        self.linear(seg, off.wrapping_add(12), Size::Dword, true)?;
        self.write_mem64(bus, seg, off, v as u64)?;
        self.write_mem64(bus, seg, off.wrapping_add(8), (v >> 64) as u64)
    }

    /// An MMX source operand: MMn or 64 bits of memory.
    fn mm_source<B: Bus>(&mut self, bus: &mut B, m: ModRm) -> Result<u64> {
        match m.op {
            Operand::Reg(r) => Ok(self.fpu.mm(r)),
            Operand::Mem(seg, off) => self.read_u64(bus, seg, off),
        }
    }

    /// An XMM source operand: XMMn or 128 bits of memory.
    fn xmm_source<B: Bus>(&mut self, bus: &mut B, m: ModRm, aligned: bool) -> Result<u128> {
        match m.op {
            Operand::Reg(r) => Ok(self.sse.xmm[usize::from(r)]),
            Operand::Mem(seg, off) => self.read_u128(bus, seg, off, aligned),
        }
    }

    /// Records SIMD floating-point exception flags; faults if any is
    /// unmasked (the flags are set either way, the destination is not
    /// written).
    fn simd_exceptions(&mut self, flags: u32) -> Result<()> {
        self.sse.mxcsr |= flags;
        let unmasked = flags & !(self.sse.mxcsr >> mxcsr::MASK_SHIFT) & 0x3F;
        if unmasked == 0 {
            return Ok(());
        }
        if self.cr4 & cr4::OSXMMEXCPT != 0 { Err(Fault::Exception(vector::XM, None)) } else { ud() }
    }

    /// `0F AE`: FXSAVE, FXRSTOR, LDMXCSR, STMXCSR, SFENCE.
    fn group15<B: Bus>(&mut self, bus: &mut B) -> Result<()> {
        let m = self.modrm(bus)?;
        if self.p.rep != Rep::None {
            return ud();
        }
        match (m.reg, m.op) {
            (0 | 1, Operand::Mem(seg, off)) => {
                if self.cr0 & (cr0::EM | cr0::TS) != 0 {
                    return Err(Fault::Exception(vector::NM, None));
                }
                self.check_aligned(seg, off)?;
                if m.reg == 0 { self.fxsave(bus, seg, off) } else { self.fxrstor(bus, seg, off) }
            }
            (2, Operand::Mem(seg, off)) => {
                self.sse_available()?;
                let v = self.read(bus, seg, off, Size::Dword)?;
                if v & !mxcsr::WRITABLE != 0 {
                    return gp(0);
                }
                self.sse.mxcsr = v;
                Ok(())
            }
            (3, Operand::Mem(seg, off)) => {
                self.sse_available()?;
                self.write(bus, seg, off, Size::Dword, self.sse.mxcsr)
            }
            // SFENCE: memory is already ordered here.
            (7, Operand::Reg(_)) => Ok(()),
            _ => ud(),
        }
    }

    /// FXSAVE: the 512-byte x87, MMX and SSE image.
    fn fxsave<B: Bus>(&mut self, bus: &mut B, seg: Seg, off: u32) -> Result<()> {
        self.linear(seg, off.wrapping_add(508), Size::Dword, true)?;
        let at = |n: u32| off.wrapping_add(n);
        let (fop, fip, fcs, fdp, fds) = self.fpu.pointers();
        let status = self.fpu.status();
        let words = [
            (0, Size::Word, u32::from(self.fpu.cw)),
            (2, Size::Word, u32::from(status)),
            (4, Size::Word, u32::from(self.fpu.abridged_tag())),
            (6, Size::Word, u32::from(fop)),
            (8, Size::Dword, fip),
            (12, Size::Dword, u32::from(fcs)),
            (16, Size::Dword, fdp),
            (20, Size::Dword, u32::from(fds)),
            (24, Size::Dword, self.sse.mxcsr),
            (28, Size::Dword, mxcsr::WRITABLE),
        ];
        for (o, size, v) in words {
            self.write(bus, seg, at(o), size, v)?;
        }
        for i in 0..8u8 {
            let v = self.fpu.st_raw(i);
            let base = 32 + 16 * u32::from(i);
            self.write_mem64(bus, seg, at(base), v.m)?;
            self.write(bus, seg, at(base + 8), Size::Dword, u32::from(v.se))?;
            self.write(bus, seg, at(base + 12), Size::Dword, 0)?;
        }
        if self.cr4 & cr4::OSFXSR != 0 {
            for i in 0..8 {
                let v = self.sse.xmm[i];
                self.write_u128(bus, seg, at(160 + 16 * i as u32), v, false)?;
            }
        }
        Ok(())
    }

    /// FXRSTOR.
    fn fxrstor<B: Bus>(&mut self, bus: &mut B, seg: Seg, off: u32) -> Result<()> {
        let at = |n: u32| off.wrapping_add(n);
        let csr = self.read(bus, seg, at(24), Size::Dword)?;
        if csr & !mxcsr::WRITABLE != 0 {
            return gp(0);
        }
        let cw = self.read(bus, seg, at(0), Size::Word)? as u16;
        let status = self.read(bus, seg, at(2), Size::Word)? as u16;
        let tag = self.read(bus, seg, at(4), Size::Byte)? as u8;
        let fop = self.read(bus, seg, at(6), Size::Word)? as u16;
        let fip = self.read(bus, seg, at(8), Size::Dword)?;
        let fcs = self.read(bus, seg, at(12), Size::Word)? as u16;
        let fdp = self.read(bus, seg, at(16), Size::Dword)?;
        let fds = self.read(bus, seg, at(20), Size::Word)? as u16;
        let mut regs = [F80::ZERO; 8];
        for (i, r) in regs.iter_mut().enumerate() {
            let base = 32 + 16 * i as u32;
            let m = self.read_u64(bus, seg, at(base))?;
            let se = self.read(bus, seg, at(base + 8), Size::Word)? as u16;
            *r = F80 { se, m };
        }
        let mut xmm = self.sse.xmm;
        if self.cr4 & cr4::OSFXSR != 0 {
            for (i, x) in xmm.iter_mut().enumerate() {
                *x = self.read_u128(bus, seg, at(160 + 16 * i as u32), false)?;
            }
            self.sse.mxcsr = csr;
        }
        self.sse.xmm = xmm;
        // TOP must be in place before ST(i) is addressed.
        self.fpu.restore_fx(cw, status, (fop, fip, fcs, fdp, fds));
        for (i, r) in regs.into_iter().enumerate() {
            self.fpu.set_st_raw(i as u8, r);
        }
        self.fpu.set_abridged_tag(tag);
        Ok(())
    }
}

xbox_state::fields!(Sse { xmm, mxcsr });
