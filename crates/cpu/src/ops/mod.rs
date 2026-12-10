//! Prefix decoding and the one-byte opcode map.
//!
//! Reference: Intel SDM volume 2, appendix A "Opcode Map".

mod two;

use crate::cpu::{cr0, reg};
use crate::decode::{ModRm, Operand, Prefixes, Rep, Size};
use crate::error::{Result, gp, ud, unimplemented};
use crate::flags::eflags;
use crate::mmu::require_ring0;
use crate::segment::Seg;
use crate::{Bus, Cpu, vector};

impl Cpu {
    /// Decodes the prefixes and runs one instruction.
    pub(crate) fn execute<B: Bus>(&mut self, bus: &mut B) -> Result<()> {
        let code32 = self.segs[Seg::Cs as usize].big;
        self.p = Prefixes { opsize32: code32, addr32: code32, ..Prefixes::default() };
        self.ilen = 0;
        loop {
            let byte = self.fetch8(bus)?;
            match byte {
                0x26 => self.p.seg = Some(Seg::Es),
                0x2E => self.p.seg = Some(Seg::Cs),
                0x36 => self.p.seg = Some(Seg::Ss),
                0x3E => self.p.seg = Some(Seg::Ds),
                0x64 => self.p.seg = Some(Seg::Fs),
                0x65 => self.p.seg = Some(Seg::Gs),
                0x66 => {
                    self.p.opsize32 = !code32;
                    self.p.has66 = true;
                }
                0x67 => self.p.addr32 = !code32,
                0xF0 => self.p.lock = true,
                0xF2 => self.p.rep = Rep::Repne,
                0xF3 => self.p.rep = Rep::Repe,
                0x0F => {
                    let op = self.fetch8(bus)?;
                    if self.p.lock && !self.lockable(bus, true, op)? {
                        return ud();
                    }
                    if let Some(d) = self.decode_op(bus, true, op)? {
                        self.remember(bus, &d);
                        return self.run_decoded(bus, &d);
                    }
                    return self.op_0f(bus, op);
                }
                _ => {
                    if self.p.lock && !self.lockable(bus, false, byte)? {
                        return ud();
                    }
                    if let Some(d) = self.decode_op(bus, false, byte)? {
                        self.remember(bus, &d);
                        return self.run_decoded(bus, &d);
                    }
                    return self.op(bus, byte);
                }
            }
        }
    }

    /// Whether LOCK is allowed: a read-modify-write instruction with a
    /// memory destination.
    fn lockable<B: Bus>(&mut self, bus: &mut B, two_byte: bool, op: u8) -> Result<bool> {
        let modrm = self.peek8(bus)?;
        let reg = (modrm >> 3) & 7;
        if modrm >> 6 == 3 {
            return Ok(false);
        }
        Ok(if two_byte {
            match op {
                0xAB | 0xB3 | 0xBB | 0xB0 | 0xB1 | 0xC0 | 0xC1 => true,
                0xBA => reg >= 5,
                0xC7 => reg == 1,
                _ => false,
            }
        } else {
            match op {
                0x00..=0x33 => op & 7 <= 1 && op & 0x38 != 0x38,
                0x80..=0x83 => reg != 7,
                0x86 | 0x87 => true,
                0xF6 | 0xF7 => reg == 2 || reg == 3,
                0xFE | 0xFF => reg <= 1,
                _ => false,
            }
        })
    }

    /// A near jump to `target` (masked to the operand size).
    pub(crate) fn jump(&mut self, target: u32) -> Result<()> {
        let target = if self.p.opsize32 { target } else { target & 0xFFFF };
        if target > self.segs[Seg::Cs as usize].limit {
            return gp(0);
        }
        self.eip = target;
        Ok(())
    }

    /// A relative jump by `disp` from the next instruction.
    pub(crate) fn jump_relative(&mut self, disp: u32) -> Result<()> {
        self.jump(self.eip.wrapping_add(disp))
    }

    /// x87 instructions and WAIT check CR0.EM/TS first.
    pub(crate) fn fpu_available(&self) -> Result<()> {
        if self.cr0 & (cr0::EM | cr0::TS) != 0 {
            return Err(crate::error::Fault::Exception(vector::NM, None));
        }
        Ok(())
    }

    /// A ModRM whose operand must be memory (LEA, LDS, BOUND...).
    fn memory(m: ModRm) -> Result<(Seg, u32)> {
        match m.op {
            Operand::Mem(seg, offset) => Ok((seg, offset)),
            Operand::Reg(_) => ud(),
        }
    }

    /// The one-byte opcode map.
    fn op<B: Bus>(&mut self, bus: &mut B, op: u8) -> Result<()> {
        let os = self.osize();
        match op {
            0x06 | 0x0E | 0x16 | 0x1E => {
                let seg = Seg::from_index(op >> 3).expect("ES, CS, SS, DS");
                let selector = u32::from(self.segs[seg as usize].selector);
                self.push(bus, os, selector)?;
            }
            0x07 | 0x17 | 0x1F => {
                let seg = Seg::from_index(op >> 3).expect("ES, SS, DS");
                let selector = self.peek_stack(bus, 0, os)? as u16;
                self.load_segment(bus, seg, selector)?;
                self.set_sp(self.sp().wrapping_add(os.bytes()));
                if seg == Seg::Ss {
                    self.shadow = true;
                }
            }
            0x27 => self.decimal_adjust(false),
            0x2F => self.decimal_adjust(true),
            0x37 => self.ascii_adjust(false),
            0x3F => self.ascii_adjust(true),
            0x60 => {
                let sp = self.get(os, reg::ESP as u8);
                for r in 0..8 {
                    let v = if r == reg::ESP as u8 { sp } else { self.get(os, r) };
                    self.push(bus, os, v)?;
                }
            }
            0x61 => {
                let mut values = [0; 8];
                for (i, v) in values.iter_mut().enumerate() {
                    *v = self.peek_stack(bus, i as u32 * os.bytes(), os)?;
                }
                for (i, &v) in values.iter().enumerate() {
                    let r = 7 - i as u8;
                    if r != reg::ESP as u8 {
                        self.set(os, r, v);
                    }
                }
                self.set_sp(self.sp().wrapping_add(8 * os.bytes()));
            }
            0x62 => {
                let m = self.modrm(bus)?;
                let (seg, offset) = Self::memory(m)?;
                let lower = os.sext(self.read(bus, seg, offset, os)?) as i32;
                let upper =
                    os.sext(self.read(bus, seg, offset.wrapping_add(os.bytes()), os)?) as i32;
                let index = os.sext(self.get(os, m.reg)) as i32;
                if index < lower || index > upper {
                    return Err(crate::error::Fault::Exception(vector::BR, None));
                }
            }
            0x63 => {
                if !self.protected() || self.flags.other & eflags::VM != 0 {
                    return ud();
                }
                let m = self.modrm(bus)?;
                let dest = self.read_op(bus, Size::Word, m.op)?;
                let src = self.get(Size::Word, m.reg);
                if dest & 3 < src & 3 {
                    self.write_op(bus, Size::Word, m.op, (dest & !3) | (src & 3))?;
                    self.set_zf(true);
                } else {
                    self.set_zf(false);
                }
            }
            0x6C..=0x6F | 0xA4..=0xA7 | 0xAA..=0xAF => self.string_op(bus, op)?,
            0x86 | 0x87 => {
                let size = if op == 0x86 { Size::Byte } else { os };
                let m = self.modrm(bus)?;
                let a = self.read_op(bus, size, m.op)?;
                self.write_op(bus, size, m.op, self.get(size, m.reg))?;
                self.set(size, m.reg, a);
            }
            0x8C => {
                let m = self.modrm(bus)?;
                let Some(seg) = Seg::from_index(m.reg) else { return ud() };
                let v = u32::from(self.segs[seg as usize].selector);
                // A register destination takes the operand size, zero-extended.
                let size = if matches!(m.op, Operand::Reg(_)) { os } else { Size::Word };
                self.write_op(bus, size, m.op, v)?;
            }
            0x8E => {
                let m = self.modrm(bus)?;
                let seg = match Seg::from_index(m.reg) {
                    Some(Seg::Cs) | None => return ud(),
                    Some(seg) => seg,
                };
                let selector = self.read_op(bus, Size::Word, m.op)? as u16;
                self.load_segment(bus, seg, selector)?;
                if seg == Seg::Ss {
                    self.shadow = true;
                }
            }
            0x8F => {
                // The address is computed after ESP is incremented.
                let v = self.peek_stack(bus, 0, os)?;
                self.set_sp(self.sp().wrapping_add(os.bytes()));
                let m = self.modrm(bus)?;
                if m.reg != 0 {
                    return ud();
                }
                self.write_op(bus, os, m.op, v)?;
            }
            0x91..=0x97 => {
                let a = self.get(os, 0);
                self.set(os, 0, self.get(os, op & 7));
                self.set(os, op & 7, a);
            }
            0x98 => {
                let v = if self.p.opsize32 {
                    Size::Word.sext(self.get(Size::Word, 0))
                } else {
                    Size::Byte.sext(self.get(Size::Byte, 0))
                };
                self.set(os, 0, v);
            }
            0x99 => {
                let negative = self.get(os, 0) & os.sign() != 0;
                self.set(os, reg::EDX as u8, if negative { u32::MAX } else { 0 });
            }
            0x9A => {
                let offset = self.fetch_imm(bus, os)?;
                let selector = self.fetch16(bus)?;
                self.far_call(bus, selector, offset)?;
            }
            0x9B => {
                if self.cr0 & (cr0::TS | cr0::MP) == cr0::TS | cr0::MP {
                    return Err(crate::error::Fault::Exception(vector::NM, None));
                }
                self.x87_pending()?;
            }
            0x9C => {
                let v = self.flags.get() & !(eflags::VM | eflags::RF);
                self.push(bus, os, v)?;
            }
            0x9D => {
                if self.flags.other & eflags::VM != 0 {
                    return unimplemented("virtual-8086 mode");
                }
                let v = self.pop(bus, os)?;
                let mask = self.flags_mask(os);
                self.write_flags(v, mask);
            }
            0x9E => {
                let ah = self.get(Size::Byte, 4);
                let mask = eflags::SF | eflags::ZF | eflags::AF | eflags::PF | eflags::CF;
                self.write_flags(ah, mask);
            }
            0x9F => {
                let v = self.flags.get() & 0xFF;
                self.set(Size::Byte, 4, v);
            }
            0xC4 | 0xC5 => {
                let seg = if op == 0xC4 { Seg::Es } else { Seg::Ds };
                self.load_far_pointer(bus, seg)?;
            }
            0xC8 => {
                let frame = u32::from(self.fetch16(bus)?);
                let level = u32::from(self.fetch8(bus)?) & 31;
                self.enter(bus, frame, level)?;
            }
            0xC9 => {
                let bp = self.regs[reg::EBP];
                let sp = if self.segs[Seg::Ss as usize].big { bp } else { bp & 0xFFFF };
                let v = self.read(bus, Seg::Ss, sp, os)?;
                self.set_sp(sp.wrapping_add(os.bytes()));
                self.set(os, reg::EBP as u8, v);
            }
            0xCA | 0xCB => {
                let release = if op == 0xCA { u32::from(self.fetch16(bus)?) } else { 0 };
                self.far_return(bus, release)?;
            }
            0xCC => self.software_interrupt(bus, vector::BP)?,
            0xCD => {
                let v = self.fetch8(bus)?;
                self.software_interrupt(bus, v)?;
            }
            0xCE => {
                if self.flags.of() {
                    self.software_interrupt(bus, vector::OF)?;
                }
            }
            0xCF => self.iret(bus)?,
            0xD4 => {
                let base = self.fetch8(bus)?;
                self.aam(base)?;
            }
            0xD5 => {
                let base = self.fetch8(bus)?;
                self.aad(base);
            }
            0xD6 => {
                let v = if self.flags.cf() { 0xFF } else { 0 };
                self.set(Size::Byte, 0, v);
            }
            0xD7 => {
                let offset =
                    self.regs[reg::EBX].wrapping_add(self.get(Size::Byte, 0)) & self.addr_mask();
                let seg = self.p.seg.unwrap_or(Seg::Ds);
                let v = self.read(bus, seg, offset, Size::Byte)?;
                self.set(Size::Byte, 0, v);
            }
            0xD8..=0xDF => {
                self.fpu_available()?;
                self.x87(bus, op)?;
            }
            0xE0..=0xE2 => {
                let disp = self.fetch_simm8(bus)?;
                let m = self.addr_mask();
                let count = self.regs[reg::ECX].wrapping_sub(1) & m;
                let taken = count != 0
                    && match op {
                        0xE0 => !self.flags.zf(),
                        0xE1 => self.flags.zf(),
                        _ => true,
                    };
                if taken {
                    self.jump_relative(disp)?;
                }
                self.regs[reg::ECX] = (self.regs[reg::ECX] & !m) | count;
            }
            0xE3 => {
                let disp = self.fetch_simm8(bus)?;
                if self.regs[reg::ECX] & self.addr_mask() == 0 {
                    self.jump_relative(disp)?;
                }
            }
            0xE4 | 0xE5 | 0xEC | 0xED => {
                let size = if op & 1 == 0 { Size::Byte } else { os };
                let port = if op < 0xE8 {
                    u16::from(self.fetch8(bus)?)
                } else {
                    self.regs[reg::EDX] as u16
                };
                let v = self.port_in(bus, size, port)?;
                self.set(size, 0, v);
            }
            0xE6 | 0xE7 | 0xEE | 0xEF => {
                let size = if op & 1 == 0 { Size::Byte } else { os };
                let port = if op < 0xE8 {
                    u16::from(self.fetch8(bus)?)
                } else {
                    self.regs[reg::EDX] as u16
                };
                self.port_out(bus, size, port, self.get(size, 0))?;
            }
            0xEA => {
                let offset = self.fetch_imm(bus, os)?;
                let selector = self.fetch16(bus)?;
                self.far_jump(bus, selector, offset)?;
            }
            0xF1 => {
                // ICEBP: a debug trap without the gate privilege check.
                self.icebp(bus)?;
            }
            0xF4 => {
                require_ring0(self)?;
                self.halted = true;
            }
            0xF5 => self.set_cf(!self.flags.cf()),
            0xF8 => self.set_cf(false),
            0xF9 => self.set_cf(true),
            0xFA | 0xFB => {
                if !self.io_allowed() {
                    return gp(0);
                }
                if op == 0xFA {
                    self.flags.other &= !eflags::IF;
                } else {
                    if self.flags.other & eflags::IF == 0 {
                        self.shadow = true;
                    }
                    self.flags.other |= eflags::IF;
                }
            }
            0xFC => self.flags.other &= !eflags::DF,
            0xFD => self.flags.other |= eflags::DF,
            0xFF => self.group5(bus)?,
            // Prefixes (handled by `execute`) and 0F never get here.
            _ => return ud(),
        }
        Ok(())
    }

    /// F6/F7: TEST, NOT, NEG, MUL, IMUL, DIV, IDIV.
    /// FF: INC, DEC, CALL, CALL far, JMP, JMP far, PUSH.
    /// Group 5's far forms (CALL m16:32, JMP m16:32); the others are in
    /// the decoded-instruction set.
    fn group5<B: Bus>(&mut self, bus: &mut B) -> Result<()> {
        let os = self.osize();
        let m = self.modrm(bus)?;
        match m.reg {
            3 | 5 => {
                let (seg, offset) = Self::memory(m)?;
                let target = self.read(bus, seg, offset, os)?;
                let selector =
                    self.read(bus, seg, offset.wrapping_add(os.bytes()), Size::Word)? as u16;
                if m.reg == 3 {
                    self.far_call(bus, selector, target)?;
                } else {
                    self.far_jump(bus, selector, target)?;
                }
            }
            _ => return ud(),
        }
        Ok(())
    }

    /// LDS, LES, LSS, LFS, LGS: a far pointer from memory.
    pub(crate) fn load_far_pointer<B: Bus>(&mut self, bus: &mut B, seg: Seg) -> Result<()> {
        let os = self.osize();
        let m = self.modrm(bus)?;
        let (mseg, offset) = Self::memory(m)?;
        let value = self.read(bus, mseg, offset, os)?;
        let selector = self.read(bus, mseg, offset.wrapping_add(os.bytes()), Size::Word)? as u16;
        self.load_segment(bus, seg, selector)?;
        if seg == Seg::Ss {
            self.shadow = true;
        }
        self.set(os, m.reg, value);
        Ok(())
    }

    /// ENTER: builds a stack frame, copying `level - 1` outer frame
    /// pointers.
    fn enter<B: Bus>(&mut self, bus: &mut B, frame: u32, level: u32) -> Result<()> {
        let os = self.osize();
        let big = self.segs[Seg::Ss as usize].big;
        let bp_mask = if big { u32::MAX } else { 0xFFFF };
        self.push(bus, os, self.get(os, reg::EBP as u8))?;
        let frame_ptr = self.sp();
        if level > 0 {
            let mut bp = self.regs[reg::EBP];
            for _ in 1..level {
                bp = bp.wrapping_sub(os.bytes());
                let v = self.read(bus, Seg::Ss, bp & bp_mask, os)?;
                self.push(bus, os, v)?;
            }
            self.push(bus, os, frame_ptr)?;
        }
        let sp = self.sp().wrapping_sub(frame);
        // Check the new top of stack is writable, as the hardware does.
        self.linear(Seg::Ss, sp & bp_mask, Size::Byte, true)?;
        self.set(os, reg::EBP as u8, frame_ptr);
        self.set_sp(sp);
        Ok(())
    }
}
