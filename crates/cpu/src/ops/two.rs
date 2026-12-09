//! The two-byte (`0F xx`) opcode map.
//!
//! Reference: Intel SDM volume 2, appendix A "Opcode Map", table A-3.

use crate::cpu::{cr0, reg};
use crate::decode::{Operand, Size};
use crate::error::{Fault, Result, ud, unimplemented};
use crate::mmu::require_ring0;
use crate::segment::Seg;
use crate::{Bus, Cpu, vector};

impl Cpu {
    /// The `0F xx` opcode map.
    pub(super) fn op_0f<B: Bus>(&mut self, bus: &mut B, op: u8) -> Result<()> {
        let os = self.osize();
        match op {
            0x00 => {
                let m = self.modrm(bus)?;
                self.group6(bus, m.reg, m.op)?;
            }
            0x01 => {
                let m = self.modrm(bus)?;
                self.group7(bus, m.reg, m.op)?;
            }
            0x02 | 0x03 => return unimplemented("LAR/LSL"),
            0x06 => {
                require_ring0(self)?;
                self.cr0 &= !cr0::TS;
            }
            0x08 | 0x09 => require_ring0(self)?,
            0x0B => return ud(),
            // PREFETCHh (SSE) and the hint NOPs: decode the operand, touch
            // nothing.
            0x18..=0x1F => {
                self.modrm(bus)?;
            }
            0x20..=0x23 => {
                // The r/m field always names a register, whatever `mod` says.
                let byte = self.fetch8(bus)?;
                let (n, r) = ((byte >> 3) & 7, usize::from(byte & 7));
                match op {
                    0x20 => self.regs[r] = self.read_cr(n)?,
                    0x21 => self.regs[r] = self.read_dr(n)?,
                    0x22 => self.write_cr(n, self.regs[r])?,
                    _ => self.write_dr(n, self.regs[r])?,
                }
            }
            0x30 => self.wrmsr()?,
            0x31 => self.rdtsc()?,
            0x32 => self.rdmsr()?,
            0x33 => return unimplemented("RDPMC"),
            0x34 | 0x35 => return unimplemented("SYSENTER/SYSEXIT"),
            0x40..=0x4F => {
                let m = self.modrm(bus)?;
                // The source is read whether or not the move happens.
                let v = self.read_op(bus, os, m.op)?;
                if self.flags.cond(op & 0xF) {
                    self.set(os, m.reg, v);
                }
            }
            0x80..=0x8F => {
                let disp = self.fetch_imm(bus, os)?;
                if self.flags.cond(op & 0xF) {
                    self.jump_relative(os.sext(disp))?;
                }
            }
            0x90..=0x9F => {
                let m = self.modrm(bus)?;
                let v = u32::from(self.flags.cond(op & 0xF));
                self.write_op(bus, Size::Byte, m.op, v)?;
            }
            0xA0 | 0xA8 => {
                let seg = if op == 0xA0 { Seg::Fs } else { Seg::Gs };
                self.push(bus, os, u32::from(self.segs[seg as usize].selector))?;
            }
            0xA1 | 0xA9 => {
                let seg = if op == 0xA1 { Seg::Fs } else { Seg::Gs };
                let selector = self.peek_stack(bus, 0, os)? as u16;
                self.load_segment(bus, seg, selector)?;
                self.set_sp(self.sp().wrapping_add(os.bytes()));
            }
            0xA2 => self.cpuid(),
            0xA3 | 0xAB | 0xB3 | 0xBB => {
                let m = self.modrm(bus)?;
                let bit = self.get(os, m.reg);
                let kind = (op >> 3) & 3;
                self.bit_op(bus, kind, m.op, bit, true)?;
            }
            0xBA => {
                let m = self.modrm(bus)?;
                let bit = u32::from(self.fetch8(bus)?);
                if m.reg < 4 {
                    return ud();
                }
                self.bit_op(bus, m.reg - 4, m.op, bit, false)?;
            }
            0xA4 | 0xA5 | 0xAC | 0xAD => {
                let m = self.modrm(bus)?;
                let count =
                    if op & 1 == 0 { u32::from(self.fetch8(bus)?) } else { self.regs[reg::ECX] }
                        & 31;
                let a = self.read_op(bus, os, m.op)?;
                let b = self.get(os, m.reg);
                if let Some(r) = self.double_shift(op < 0xA8, os, a, b, count) {
                    self.write_op(bus, os, m.op, r)?;
                }
            }
            0xAA => return ud(),
            0xAF => {
                let m = self.modrm(bus)?;
                let b = self.read_op(bus, os, m.op)?;
                let r = self.imul(os, self.get(os, m.reg), b);
                self.set(os, m.reg, r);
            }
            0xB0 | 0xB1 => {
                let size = if op == 0xB0 { Size::Byte } else { os };
                let m = self.modrm(bus)?;
                let dest = self.read_op(bus, size, m.op)?;
                let acc = self.get(size, 0);
                self.alu(7, size, acc, dest);
                if acc == dest {
                    self.write_op(bus, size, m.op, self.get(size, m.reg))?;
                } else {
                    // The destination is written back either way (the bus
                    // sees a locked read-modify-write).
                    self.write_op(bus, size, m.op, dest)?;
                    self.set(size, 0, dest);
                }
            }
            0xB2 => self.load_far_pointer(bus, Seg::Ss)?,
            0xB4 => self.load_far_pointer(bus, Seg::Fs)?,
            0xB5 => self.load_far_pointer(bus, Seg::Gs)?,
            0xB6 | 0xB7 | 0xBE | 0xBF => {
                let size = if op & 1 == 0 { Size::Byte } else { Size::Word };
                let m = self.modrm(bus)?;
                let v = self.read_op(bus, size, m.op)?;
                let v = if op >= 0xBE { size.sext(v) } else { v };
                self.set(os, m.reg, v);
            }
            0xBC | 0xBD => {
                let m = self.modrm(bus)?;
                let v = self.read_op(bus, os, m.op)?;
                if let Some(index) = self.bit_scan(op == 0xBC, os, v) {
                    self.set(os, m.reg, index);
                }
            }
            0xC0 | 0xC1 => {
                let size = if op == 0xC0 { Size::Byte } else { os };
                let m = self.modrm(bus)?;
                let dest = self.read_op(bus, size, m.op)?;
                let src = self.get(size, m.reg);
                let sum = self.alu(0, size, dest, src);
                self.write_op(bus, size, m.op, sum)?;
                self.set(size, m.reg, dest);
            }
            0xC7 => {
                let m = self.modrm(bus)?;
                let Operand::Mem(seg, offset) = m.op else { return ud() };
                if m.reg != 1 {
                    return ud();
                }
                let lo = self.read(bus, seg, offset, Size::Dword)?;
                let hi = self.read(bus, seg, offset.wrapping_add(4), Size::Dword)?;
                if lo == self.regs[reg::EAX] && hi == self.regs[reg::EDX] {
                    self.write(bus, seg, offset, Size::Dword, self.regs[reg::EBX])?;
                    self.write(bus, seg, offset.wrapping_add(4), Size::Dword, self.regs[reg::ECX])?;
                    self.set_zf(true);
                } else {
                    self.write(bus, seg, offset, Size::Dword, lo)?;
                    self.write(bus, seg, offset.wrapping_add(4), Size::Dword, hi)?;
                    self.regs[reg::EAX] = lo;
                    self.regs[reg::EDX] = hi;
                    self.set_zf(false);
                }
            }
            0xC8..=0xCF => {
                let r = usize::from(op & 7);
                self.regs[r] = self.regs[r].swap_bytes();
            }
            // MMX and SSE.
            0x10..=0x17 | 0x28..=0x2F | 0x50..=0x7F | 0xAE | 0xC2..=0xC6 | 0xD1..=0xFE => {
                if self.cr0 & cr0::EM != 0 {
                    return ud();
                }
                if self.cr0 & cr0::TS != 0 {
                    return Err(Fault::Exception(vector::NM, None));
                }
                return unimplemented("MMX/SSE instruction");
            }
            _ => return ud(),
        }
        Ok(())
    }

    /// BT, BTS, BTR, BTC (`kind` 0–3). A register bit offset addresses
    /// memory beyond the operand (signed); an immediate one is masked.
    fn bit_op<B: Bus>(
        &mut self,
        bus: &mut B,
        kind: u8,
        op: Operand,
        bit: u32,
        register_offset: bool,
    ) -> Result<()> {
        let os = self.osize();
        let bits = os.bits();
        let (op, bit) = match op {
            Operand::Mem(seg, offset) if register_offset => {
                let signed = os.sext(bit) as i32;
                let unit = signed >> bits.trailing_zeros();
                let offset = offset.wrapping_add((unit as u32).wrapping_mul(os.bytes()));
                (Operand::Mem(seg, offset), signed as u32 & (bits - 1))
            }
            _ => (op, bit & (bits - 1)),
        };
        let v = self.read_op(bus, os, op)?;
        let mask = 1 << bit;
        let new = match kind {
            1 => v | mask,
            2 => v & !mask,
            3 => v ^ mask,
            _ => v,
        };
        if kind != 0 {
            self.write_op(bus, os, op, new)?;
        }
        self.set_cf(v & mask != 0);
        Ok(())
    }
}
