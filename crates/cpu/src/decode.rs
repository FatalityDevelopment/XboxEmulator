//! Instruction fetch, prefixes, operand sizes and ModRM/SIB addressing.
//!
//! Reference: Intel SDM volume 2, "Instruction Format".

use crate::cpu::FetchWindow;
use crate::error::{Result, gp};
use crate::segment::Seg;
use crate::{Bus, Cpu, reg};

/// An operand size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Size {
    /// 8 bits.
    Byte,
    /// 16 bits.
    Word,
    /// 32 bits.
    Dword,
}

impl Size {
    /// The value mask.
    #[inline]
    pub(crate) const fn mask(self) -> u32 {
        match self {
            Self::Byte => 0xFF,
            Self::Word => 0xFFFF,
            Self::Dword => u32::MAX,
        }
    }

    /// The sign bit.
    #[inline]
    pub(crate) const fn sign(self) -> u32 {
        match self {
            Self::Byte => 0x80,
            Self::Word => 0x8000,
            Self::Dword => 0x8000_0000,
        }
    }

    /// The width in bytes.
    #[inline]
    pub(crate) const fn bytes(self) -> u32 {
        match self {
            Self::Byte => 1,
            Self::Word => 2,
            Self::Dword => 4,
        }
    }

    /// The width in bits.
    #[inline]
    pub(crate) const fn bits(self) -> u32 {
        self.bytes() * 8
    }

    /// Sign-extends a value of this size to 32 bits.
    #[inline]
    pub(crate) const fn sext(self, v: u32) -> u32 {
        match self {
            Self::Byte => v as u8 as i8 as u32,
            Self::Word => v as u16 as i16 as u32,
            Self::Dword => v,
        }
    }
}

/// A REP prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Rep {
    /// None.
    #[default]
    None,
    /// `F3`: REP / REPE.
    Repe,
    /// `F2`: REPNE.
    Repne,
}

/// The prefixes of the current instruction, resolved against the code
/// segment's default size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Prefixes {
    /// A segment override.
    pub(crate) seg: Option<Seg>,
    /// 32-bit operands.
    pub(crate) opsize32: bool,
    /// 32-bit addressing.
    pub(crate) addr32: bool,
    /// REP/REPE/REPNE.
    pub(crate) rep: Rep,
    /// LOCK.
    pub(crate) lock: bool,
    /// An explicit `66` prefix (SSE uses it to select other instructions).
    pub(crate) has66: bool,
}

/// A register or memory operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Operand {
    /// A register number (its meaning depends on the operand size).
    Reg(u8),
    /// A segment and offset.
    Mem(Seg, u32),
}

/// No register (in [`Mem`]).
pub(crate) const NO_REG: u8 = 8;

/// A memory operand's addressing form, before the registers are read: the
/// segment, base + index × 2^scale + displacement, at the address size.
/// 16-bit forms use the same fields (BX+SI is base BX, index SI).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mem {
    pub(crate) seg: Seg,
    pub(crate) base: u8,
    pub(crate) index: u8,
    pub(crate) scale: u8,
    pub(crate) disp: u32,
    pub(crate) addr32: bool,
}

/// A ModRM `r/m` operand before its address is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Form {
    /// A register.
    Reg(u8),
    /// Memory.
    Mem(Mem),
}

/// A decoded ModRM byte (with its SIB byte and displacement).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModRm {
    /// The `reg` field: a register or an opcode extension.
    pub(crate) reg: u8,
    /// The `r/m` operand.
    pub(crate) op: Operand,
}

impl Cpu {
    /// Fetches a byte at CS:EIP.
    #[inline]
    pub(crate) fn fetch8<B: Bus>(&mut self, bus: &mut B) -> Result<u8> {
        if self.ilen >= 15 {
            return gp(0);
        }
        let byte = self.peek8(bus)?;
        self.ilen += 1;
        self.eip = self.eip.wrapping_add(1);
        if !self.segs[Seg::Cs as usize].big {
            self.eip &= 0xFFFF;
        }
        Ok(byte)
    }

    /// The byte at CS:EIP, without consuming it.
    #[inline]
    pub(crate) fn peek8<B: Bus>(&mut self, bus: &mut B) -> Result<u8> {
        if self.eip.wrapping_sub(self.fetch.start) < self.fetch.len {
            return Ok(bus.read8(self.eip.wrapping_add(self.fetch.delta)));
        }
        self.peek8_slow(bus)
    }

    /// [`Cpu::peek8`] outside the fetch window: the limit check and the
    /// translation, then a new window around EIP — the rest of its page
    /// before and after, within the limit (and 64 KiB for a 16-bit code
    /// segment).
    #[inline(never)]
    fn peek8_slow<B: Bus>(&mut self, bus: &mut B) -> Result<u8> {
        let cs = &self.segs[Seg::Cs as usize];
        let (base, limit, big) = (cs.base, cs.limit, cs.big);
        if self.eip > limit {
            return gp(0);
        }
        let linear = base.wrapping_add(self.eip);
        let user = self.cpl == 3;
        let phys = self.translate(bus, linear, false, user)?;
        let offset = linear & 0xFFF;
        let start = self.eip - offset.min(self.eip);
        let last = u64::from(self.eip) + u64::from(0xFFF - offset);
        let last = last.min(u64::from(limit)).min(if big { u64::from(u32::MAX) } else { 0xFFFF });
        self.fetch = FetchWindow {
            start,
            len: (last - u64::from(start) + 1).min(u64::from(u32::MAX)) as u32,
            delta: phys.wrapping_sub(self.eip),
            key: self.code_key(),
        };
        Ok(bus.read8(phys))
    }

    /// Fetches 16 bits.
    pub(crate) fn fetch16<B: Bus>(&mut self, bus: &mut B) -> Result<u16> {
        let lo = self.fetch8(bus)?;
        let hi = self.fetch8(bus)?;
        Ok(u16::from_le_bytes([lo, hi]))
    }

    /// Fetches 32 bits.
    pub(crate) fn fetch32<B: Bus>(&mut self, bus: &mut B) -> Result<u32> {
        let lo = self.fetch16(bus)?;
        let hi = self.fetch16(bus)?;
        Ok(u32::from(lo) | (u32::from(hi) << 16))
    }

    /// Fetches an immediate of `size`.
    pub(crate) fn fetch_imm<B: Bus>(&mut self, bus: &mut B, size: Size) -> Result<u32> {
        match size {
            Size::Byte => self.fetch8(bus).map(u32::from),
            Size::Word => self.fetch16(bus).map(u32::from),
            Size::Dword => self.fetch32(bus),
        }
    }

    /// Fetches an 8-bit immediate and sign-extends it.
    pub(crate) fn fetch_simm8<B: Bus>(&mut self, bus: &mut B) -> Result<u32> {
        Ok(self.fetch8(bus)? as i8 as u32)
    }

    /// Fetches a ModRM byte and whatever addressing bytes follow it.
    pub(crate) fn modrm<B: Bus>(&mut self, bus: &mut B) -> Result<ModRm> {
        let (reg, form) = self.modrm_form(bus)?;
        Ok(ModRm { reg, op: self.operand(form) })
    }

    /// Fetches a ModRM byte and its addressing bytes: the `reg` field and
    /// the `r/m` operand's form (the segment override applied).
    pub(crate) fn modrm_form<B: Bus>(&mut self, bus: &mut B) -> Result<(u8, Form)> {
        let byte = self.fetch8(bus)?;
        self.last_modrm = byte;
        let md = byte >> 6;
        let reg = (byte >> 3) & 7;
        let rm = byte & 7;
        if md == 3 {
            return Ok((reg, Form::Reg(rm)));
        }
        let mut mem =
            if self.p.addr32 { self.form32(bus, md, rm)? } else { self.form16(bus, md, rm)? };
        if let Some(seg) = self.p.seg {
            mem.seg = seg;
        }
        Ok((reg, Form::Mem(mem)))
    }

    /// An operand from its form: a memory operand's offset is computed from
    /// the registers now.
    #[inline]
    pub(crate) fn operand(&self, form: Form) -> Operand {
        match form {
            Form::Reg(r) => Operand::Reg(r),
            Form::Mem(m) => Operand::Mem(m.seg, self.effective(&m)),
        }
    }

    /// A memory operand's offset.
    #[inline]
    pub(crate) fn effective(&self, m: &Mem) -> u32 {
        let reg = |r: u8| if r == NO_REG { 0 } else { self.regs[usize::from(r)] };
        if m.addr32 {
            reg(m.base).wrapping_add(reg(m.index) << m.scale).wrapping_add(m.disp)
        } else {
            (reg(m.base) & 0xFFFF).wrapping_add(reg(m.index) & 0xFFFF).wrapping_add(m.disp) & 0xFFFF
        }
    }

    fn form32<B: Bus>(&mut self, bus: &mut B, md: u8, rm: u8) -> Result<Mem> {
        let mut m =
            Mem { seg: Seg::Ds, base: NO_REG, index: NO_REG, scale: 0, disp: 0, addr32: true };
        if rm == 4 {
            let sib = self.fetch8(bus)?;
            let (scale, index, base) = (sib >> 6, (sib >> 3) & 7, sib & 7);
            if index != reg::ESP as u8 {
                (m.index, m.scale) = (index, scale);
            }
            if base == reg::EBP as u8 && md == 0 {
                m.disp = self.fetch32(bus)?;
            } else {
                m.base = base;
                if base == reg::ESP as u8 || base == reg::EBP as u8 {
                    m.seg = Seg::Ss;
                }
            }
        } else if rm == 5 && md == 0 {
            m.disp = self.fetch32(bus)?;
            return Ok(m);
        } else {
            m.base = rm;
            if rm == reg::EBP as u8 {
                m.seg = Seg::Ss;
            }
        }
        m.disp = m.disp.wrapping_add(match md {
            1 => self.fetch_simm8(bus)?,
            2 => self.fetch32(bus)?,
            _ => 0,
        });
        Ok(m)
    }

    fn form16<B: Bus>(&mut self, bus: &mut B, md: u8, rm: u8) -> Result<Mem> {
        let (bx, bp, si, di) = (reg::EBX as u8, reg::EBP as u8, reg::ESI as u8, reg::EDI as u8);
        let (base, index, seg) = match rm {
            0 => (bx, si, Seg::Ds),
            1 => (bx, di, Seg::Ds),
            2 => (bp, si, Seg::Ss),
            3 => (bp, di, Seg::Ss),
            4 => (si, NO_REG, Seg::Ds),
            5 => (di, NO_REG, Seg::Ds),
            6 if md == 0 => (NO_REG, NO_REG, Seg::Ds),
            6 => (bp, NO_REG, Seg::Ss),
            _ => (bx, NO_REG, Seg::Ds),
        };
        let disp = match md {
            0 if rm == 6 => u32::from(self.fetch16(bus)?),
            1 => self.fetch_simm8(bus)?,
            2 => u32::from(self.fetch16(bus)?),
            _ => 0,
        };
        Ok(Mem { seg, base, index, scale: 0, disp, addr32: false })
    }

    /// A register of `size`: for bytes, 0–3 are AL..BL and 4–7 AH..BH.
    #[inline]
    pub(crate) fn get(&self, size: Size, r: u8) -> u32 {
        let r = usize::from(r);
        match size {
            Size::Byte if r < 4 => self.regs[r] & 0xFF,
            Size::Byte => (self.regs[r - 4] >> 8) & 0xFF,
            Size::Word => self.regs[r] & 0xFFFF,
            Size::Dword => self.regs[r],
        }
    }

    /// Writes a register of `size`, keeping the rest of the 32-bit register.
    #[inline]
    pub(crate) fn set(&mut self, size: Size, r: u8, value: u32) {
        let r = usize::from(r);
        match size {
            Size::Byte if r < 4 => self.regs[r] = (self.regs[r] & !0xFF) | (value & 0xFF),
            Size::Byte => {
                self.regs[r - 4] = (self.regs[r - 4] & !0xFF00) | ((value & 0xFF) << 8);
            }
            Size::Word => self.regs[r] = (self.regs[r] & !0xFFFF) | (value & 0xFFFF),
            Size::Dword => self.regs[r] = value,
        }
    }

    /// Reads an operand.
    #[inline]
    pub(crate) fn read_op<B: Bus>(&mut self, bus: &mut B, size: Size, op: Operand) -> Result<u32> {
        match op {
            Operand::Reg(r) => Ok(self.get(size, r)),
            Operand::Mem(seg, offset) => self.read(bus, seg, offset, size),
        }
    }

    /// Writes an operand.
    #[inline]
    pub(crate) fn write_op<B: Bus>(
        &mut self,
        bus: &mut B,
        size: Size,
        op: Operand,
        value: u32,
    ) -> Result<()> {
        match op {
            Operand::Reg(r) => {
                self.set(size, r, value);
                Ok(())
            }
            Operand::Mem(seg, offset) => self.write(bus, seg, offset, size, value),
        }
    }

    /// Masks an offset to the address size (string and stack-free helpers).
    #[inline]
    pub(crate) fn addr_mask(&self) -> u32 {
        if self.p.addr32 { u32::MAX } else { 0xFFFF }
    }
}

xbox_state::unit_enum!(Size { Size::Byte, Size::Word, Size::Dword });
