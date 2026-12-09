//! Segment loading, far transfers, IRET, and the system instructions:
//! control and debug registers, descriptor tables, MSRs, CPUID, RDTSC.
//!
//! Far transfers and returns are implemented within one privilege level
//! (the Xbox runs everything in ring 0): call gates, task switches and
//! returns to an outer ring stop with an unimplemented error.
//!
//! Reference: Intel SDM volume 3, "Protection"; volume 2 for each
//! instruction.

use crate::cpu::{cr0, cr4, reg};
use crate::decode::{Operand, Size};
use crate::error::{Result, fault, gp, ud, unimplemented};
use crate::flags::eflags;
use crate::mmu::require_ring0;
use crate::segment::{Descriptor, DescriptorTable, Seg, Segment, access};
use crate::{Bus, Cpu, cpuid, msr, vector};

/// System descriptor types.
mod sys {
    pub(super) const TSS16_AVAILABLE: u8 = 0x1;
    pub(super) const LDT: u8 = 0x2;
    pub(super) const TSS32_AVAILABLE: u8 = 0x9;
    /// Busy bit of a TSS type.
    pub(super) const BUSY: u8 = 0x2;
}

impl Cpu {
    /// Reads the descriptor `selector` names from the GDT or LDT.
    pub(crate) fn read_descriptor<B: Bus>(
        &mut self,
        bus: &mut B,
        selector: u16,
    ) -> Result<Descriptor> {
        let error = u32::from(selector & 0xFFFC);
        let (base, limit) = if selector & 4 != 0 {
            if !self.ldtr.usable {
                return gp(error);
            }
            (self.ldtr.base, self.ldtr.limit)
        } else {
            (self.gdtr.base, u32::from(self.gdtr.limit))
        };
        let offset = u32::from(selector & !7);
        if offset + 7 > limit {
            return gp(error);
        }
        let lo = self.read_linear(bus, base.wrapping_add(offset), Size::Dword, false)?;
        let hi = self.read_linear(bus, base.wrapping_add(offset + 4), Size::Dword, false)?;
        Ok(Descriptor(u64::from(lo) | (u64::from(hi) << 32)))
    }

    /// Sets a descriptor's accessed bit in its table, if it is clear.
    pub(crate) fn set_accessed<B: Bus>(
        &mut self,
        bus: &mut B,
        selector: u16,
        desc: Descriptor,
    ) -> Result<()> {
        if desc.access() & access::ACCESSED != 0 {
            return Ok(());
        }
        let base = if selector & 4 != 0 { self.ldtr.base } else { self.gdtr.base };
        let addr = base.wrapping_add(u32::from(selector & !7) + 5);
        self.write_linear(bus, addr, Size::Byte, u32::from(desc.access() | access::ACCESSED), false)
    }

    /// Loads a segment register in real mode: only the selector and base
    /// change; the cached limit and rights stay (which "unreal mode"
    /// relies on).
    pub(crate) fn load_real_segment(&mut self, seg: Seg, selector: u16) {
        let s = &mut self.segs[seg as usize];
        s.selector = selector;
        s.base = u32::from(selector) << 4;
        s.usable = true;
    }

    /// MOV/POP/LDS... into DS, ES, FS, GS or SS (never CS).
    pub(crate) fn load_segment<B: Bus>(
        &mut self,
        bus: &mut B,
        seg: Seg,
        selector: u16,
    ) -> Result<()> {
        if !self.protected() {
            self.load_real_segment(seg, selector);
            return Ok(());
        }
        if self.flags.other & eflags::VM != 0 {
            return unimplemented("virtual-8086 mode");
        }
        let error = u32::from(selector & 0xFFFC);
        let rpl = (selector & 3) as u8;
        if selector & !3 == 0 {
            if seg == Seg::Ss {
                return gp(0);
            }
            let s = &mut self.segs[seg as usize];
            *s = Segment { selector, usable: false, ..*s };
            return Ok(());
        }
        let desc = self.read_descriptor(bus, selector)?;
        let segment = desc.segment(selector);
        if !desc.is_segment() {
            return gp(error);
        }
        if seg == Seg::Ss {
            if segment.is_code() || !segment.writable() || rpl != self.cpl || desc.dpl() != self.cpl
            {
                return gp(error);
            }
            if !desc.present() {
                return fault(vector::SS, error);
            }
        } else {
            if !segment.readable() {
                return gp(error);
            }
            let conforming = segment.is_code() && desc.access() & access::DC != 0;
            if !conforming && (rpl > desc.dpl() || self.cpl > desc.dpl()) {
                return gp(error);
            }
            if !desc.present() {
                return fault(vector::NP, error);
            }
        }
        self.set_accessed(bus, selector, desc)?;
        self.segs[seg as usize] = Segment { access: segment.access | access::ACCESSED, ..segment };
        Ok(())
    }

    /// Checks a far transfer's target code segment (same privilege only)
    /// and returns the CS to load, its RPL set to the CPL.
    fn code_segment<B: Bus>(&mut self, bus: &mut B, selector: u16) -> Result<Segment> {
        let error = u32::from(selector & 0xFFFC);
        if selector & !3 == 0 {
            return gp(0);
        }
        let desc = self.read_descriptor(bus, selector)?;
        if !desc.is_segment() {
            return match desc.system_type() {
                0x4 | 0xC => unimplemented("call gate"),
                0x5 | 0x1 | 0x9 => unimplemented("task switch"),
                _ => gp(error),
            };
        }
        let segment = desc.segment(selector);
        if !segment.is_code() {
            return gp(error);
        }
        let rpl = (selector & 3) as u8;
        if desc.access() & access::DC != 0 {
            if desc.dpl() > self.cpl {
                return gp(error);
            }
        } else if rpl > self.cpl || desc.dpl() != self.cpl {
            return gp(error);
        }
        if !desc.present() {
            return fault(vector::NP, error);
        }
        self.set_accessed(bus, selector, desc)?;
        Ok(Segment {
            selector: (selector & !3) | u16::from(self.cpl),
            access: segment.access | access::ACCESSED,
            ..segment
        })
    }

    /// The new CS for a far JMP/CALL/RET, checked against the target
    /// offset. In real mode only the selector and base change.
    fn far_target<B: Bus>(&mut self, bus: &mut B, selector: u16, offset: u32) -> Result<Segment> {
        let cs = if self.protected() {
            if self.flags.other & eflags::VM != 0 {
                return unimplemented("virtual-8086 mode");
            }
            self.code_segment(bus, selector)?
        } else {
            Segment { selector, base: u32::from(selector) << 4, ..self.segs[Seg::Cs as usize] }
        };
        if offset > cs.limit {
            return gp(0);
        }
        Ok(cs)
    }

    /// JMP far.
    pub(crate) fn far_jump<B: Bus>(
        &mut self,
        bus: &mut B,
        selector: u16,
        offset: u32,
    ) -> Result<()> {
        let cs = self.far_target(bus, selector, offset)?;
        self.segs[Seg::Cs as usize] = cs;
        self.eip = offset;
        Ok(())
    }

    /// CALL far: pushes CS and EIP at the operand size.
    pub(crate) fn far_call<B: Bus>(
        &mut self,
        bus: &mut B,
        selector: u16,
        offset: u32,
    ) -> Result<()> {
        let cs = self.far_target(bus, selector, offset)?;
        let size = self.osize();
        let old_cs = u32::from(self.segs[Seg::Cs as usize].selector);
        self.push(bus, size, old_cs)?;
        self.push(bus, size, self.eip)?;
        self.segs[Seg::Cs as usize] = cs;
        self.eip = offset;
        Ok(())
    }

    /// RETF, then releases `release` bytes of parameters.
    pub(crate) fn far_return<B: Bus>(&mut self, bus: &mut B, release: u32) -> Result<()> {
        let size = self.osize();
        let offset = self.peek_stack(bus, 0, size)?;
        let selector = self.peek_stack(bus, size.bytes(), size)? as u16;
        if self.protected() && (selector & 3) as u8 > self.cpl {
            return unimplemented("return to an outer ring");
        }
        let cs = self.far_target(bus, selector, offset)?;
        let sp = self.sp().wrapping_add(2 * size.bytes()).wrapping_add(release);
        self.set_sp(sp);
        self.segs[Seg::Cs as usize] = cs;
        self.eip = offset;
        Ok(())
    }

    /// IRET.
    pub(crate) fn iret<B: Bus>(&mut self, bus: &mut B) -> Result<()> {
        let size = self.osize();
        if self.protected() && self.flags.other & eflags::NT != 0 {
            return unimplemented("task return (IRET with NT)");
        }
        if self.flags.other & eflags::VM != 0 {
            return unimplemented("virtual-8086 mode");
        }
        let offset = self.peek_stack(bus, 0, size)?;
        let selector = self.peek_stack(bus, size.bytes(), size)? as u16;
        let flags = self.peek_stack(bus, 2 * size.bytes(), size)?;
        if self.protected() {
            if (selector & 3) as u8 > self.cpl {
                return unimplemented("return to an outer ring");
            }
            if size == Size::Dword && flags & eflags::VM != 0 && self.cpl == 0 {
                return unimplemented("return to virtual-8086 mode");
            }
        }
        let cs = self.far_target(bus, selector, offset)?;
        self.set_sp(self.sp().wrapping_add(3 * size.bytes()));
        self.segs[Seg::Cs as usize] = cs;
        self.eip = offset;
        let mut mask = self.flags_mask(size) | eflags::RF;
        if size == Size::Word {
            mask &= 0xFFFF;
        }
        self.write_flags(flags, mask);
        Ok(())
    }

    /// The EFLAGS bits POPF and IRET may change at the current privilege.
    pub(crate) fn flags_mask(&self, size: Size) -> u32 {
        let mut mask =
            eflags::ARITH | eflags::TF | eflags::DF | eflags::NT | eflags::AC | eflags::ID;
        if !self.protected() || self.cpl <= self.iopl() {
            mask |= eflags::IF;
        }
        if !self.protected() || self.cpl == 0 {
            mask |= eflags::IOPL;
        }
        if size == Size::Word { mask & 0xFFFF } else { mask }
    }

    /// Writes the EFLAGS bits in `mask`.
    pub(crate) fn write_flags(&mut self, value: u32, mask: u32) {
        let current = self.flags.get();
        self.flags.set((current & !mask) | (value & mask));
    }

    /// MOV CRn, r32.
    pub(crate) fn write_cr(&mut self, n: u8, value: u32) -> Result<()> {
        require_ring0(self)?;
        match n {
            0 => {
                if (value & cr0::PG != 0 && value & cr0::PE == 0)
                    || (value & cr0::NW != 0 && value & cr0::CD == 0)
                {
                    return gp(0);
                }
                let new = (value & cr0::WRITABLE) | cr0::ET;
                if (new ^ self.cr0) & (cr0::PG | cr0::WP | cr0::PE) != 0 {
                    self.tlb.flush(false);
                }
                self.cr0 = new;
                if !self.protected() {
                    self.cpl = 0;
                }
            }
            2 => self.cr2 = value,
            3 => {
                self.cr3 = value & 0xFFFF_F018;
                self.tlb.flush(true);
            }
            4 => {
                if value & !cr4::VALID != 0 {
                    return gp(0);
                }
                if (value ^ self.cr4) & (cr4::PSE | cr4::PGE | cr4::PAE) != 0 {
                    self.tlb.flush(false);
                }
                self.cr4 = value;
            }
            _ => return ud(),
        }
        Ok(())
    }

    /// MOV r32, CRn.
    pub(crate) fn read_cr(&self, n: u8) -> Result<u32> {
        require_ring0(self)?;
        match n {
            0 => Ok(self.cr0),
            2 => Ok(self.cr2),
            3 => Ok(self.cr3),
            4 => Ok(self.cr4),
            _ => ud(),
        }
    }

    /// The debug register MOV DRn names: DR4/DR5 alias DR6/DR7 unless
    /// CR4.DE makes them reserved.
    fn dr_index(&self, n: u8) -> Result<usize> {
        require_ring0(self)?;
        match n {
            4 | 5 if self.cr4 & cr4::DE != 0 => ud(),
            4 | 5 => Ok(usize::from(n) + 2),
            _ => Ok(usize::from(n)),
        }
    }

    /// MOV r32, DRn.
    pub(crate) fn read_dr(&self, n: u8) -> Result<u32> {
        Ok(self.dr[self.dr_index(n)?])
    }

    /// MOV DRn, r32. Breakpoints are stored, not yet acted on.
    pub(crate) fn write_dr(&mut self, n: u8, value: u32) -> Result<()> {
        let i = self.dr_index(n)?;
        self.dr[i] = match i {
            6 => value | 0xFFFF_0FF0,
            7 => (value | 0x400) & !0x0000_D000,
            _ => value,
        };
        Ok(())
    }

    /// The `0F 00` group: SLDT, STR, LLDT, LTR, VERR, VERW.
    pub(crate) fn group6<B: Bus>(&mut self, bus: &mut B, reg: u8, op: Operand) -> Result<()> {
        if !self.protected() || self.flags.other & eflags::VM != 0 {
            return ud();
        }
        match reg {
            0 | 1 => {
                let selector = if reg == 0 { self.ldtr.selector } else { self.tr.selector };
                let size = if matches!(op, Operand::Reg(_)) { self.osize() } else { Size::Word };
                self.write_op(bus, size, op, u32::from(selector))
            }
            2 => {
                require_ring0(self)?;
                let selector = self.read_op(bus, Size::Word, op)? as u16;
                self.load_ldt(bus, selector)
            }
            3 => {
                require_ring0(self)?;
                let selector = self.read_op(bus, Size::Word, op)? as u16;
                self.load_tr(bus, selector)
            }
            4 | 5 => unimplemented("VERR/VERW"),
            _ => ud(),
        }
    }

    fn load_ldt<B: Bus>(&mut self, bus: &mut B, selector: u16) -> Result<()> {
        if selector & !3 == 0 {
            self.ldtr = Segment { selector, usable: false, ..self.ldtr };
            return Ok(());
        }
        let error = u32::from(selector & 0xFFFC);
        if selector & 4 != 0 {
            return gp(error);
        }
        let desc = self.read_descriptor(bus, selector)?;
        if desc.is_segment() || desc.system_type() != sys::LDT {
            return gp(error);
        }
        if !desc.present() {
            return fault(vector::NP, error);
        }
        self.ldtr = desc.segment(selector);
        Ok(())
    }

    fn load_tr<B: Bus>(&mut self, bus: &mut B, selector: u16) -> Result<()> {
        let error = u32::from(selector & 0xFFFC);
        if selector & !3 == 0 || selector & 4 != 0 {
            return gp(error);
        }
        let desc = self.read_descriptor(bus, selector)?;
        if desc.is_segment()
            || !matches!(desc.system_type(), sys::TSS16_AVAILABLE | sys::TSS32_AVAILABLE)
        {
            return gp(error);
        }
        if !desc.present() {
            return fault(vector::NP, error);
        }
        let busy = desc.access() | sys::BUSY;
        let addr = self.gdtr.base.wrapping_add(u32::from(selector & !7) + 5);
        self.write_linear(bus, addr, Size::Byte, u32::from(busy), false)?;
        self.tr = Segment { access: busy, ..desc.segment(selector) };
        Ok(())
    }

    /// The `0F 01` group: SGDT, SIDT, LGDT, LIDT, SMSW, LMSW, INVLPG.
    pub(crate) fn group7<B: Bus>(&mut self, bus: &mut B, reg: u8, op: Operand) -> Result<()> {
        let mem = match op {
            Operand::Mem(seg, offset) => Some((seg, offset)),
            Operand::Reg(_) => None,
        };
        let base_mask = if self.p.opsize32 { u32::MAX } else { 0x00FF_FFFF };
        match (reg, mem) {
            (0 | 1, Some((seg, offset))) => {
                let table = if reg == 0 { self.gdtr } else { self.idtr };
                self.write(bus, seg, offset, Size::Word, u32::from(table.limit))?;
                self.write(bus, seg, offset.wrapping_add(2), Size::Dword, table.base & base_mask)
            }
            (2 | 3, Some((seg, offset))) => {
                require_ring0(self)?;
                let limit = self.read(bus, seg, offset, Size::Word)? as u16;
                let base = self.read(bus, seg, offset.wrapping_add(2), Size::Dword)? & base_mask;
                let table = DescriptorTable { base, limit };
                if reg == 2 {
                    self.gdtr = table;
                } else {
                    self.idtr = table;
                }
                Ok(())
            }
            (4, _) => {
                let size = if mem.is_none() { self.osize() } else { Size::Word };
                self.write_op(bus, size, op, self.cr0)
            }
            (6, _) => {
                require_ring0(self)?;
                let value = self.read_op(bus, Size::Word, op)?;
                // LMSW sets PE, MP, EM, TS; it cannot clear PE.
                let new = (self.cr0 & !0xE) | (value & 0xF) | (self.cr0 & cr0::PE);
                self.write_cr(0, new)
            }
            (7, Some((seg, offset))) => {
                require_ring0(self)?;
                let linear = self.segs[seg as usize].base.wrapping_add(offset);
                self.tlb.invalidate(linear);
                Ok(())
            }
            _ => ud(),
        }
    }

    /// CPUID.
    pub(crate) fn cpuid(&mut self) {
        let [a, b, c, d] = cpuid::cpuid(self.regs[reg::EAX]);
        self.regs[reg::EAX] = a;
        self.regs[reg::EBX] = b;
        self.regs[reg::ECX] = c;
        self.regs[reg::EDX] = d;
    }

    /// The time-stamp counter.
    pub(crate) fn tsc(&self) -> u64 {
        self.cycles.wrapping_add(self.msrs.tsc_offset)
    }

    /// RDTSC.
    pub(crate) fn rdtsc(&mut self) -> Result<()> {
        if self.cr4 & cr4::TSD != 0 {
            require_ring0(self)?;
        }
        let tsc = self.tsc();
        self.regs[reg::EAX] = tsc as u32;
        self.regs[reg::EDX] = (tsc >> 32) as u32;
        Ok(())
    }

    /// RDMSR.
    pub(crate) fn rdmsr(&mut self) -> Result<()> {
        require_ring0(self)?;
        let msr = self.regs[reg::ECX];
        let value = if msr == msr::TSC {
            self.tsc()
        } else {
            match self.msrs.read(msr) {
                Some(v) => v,
                None => return gp(0),
            }
        };
        self.regs[reg::EAX] = value as u32;
        self.regs[reg::EDX] = (value >> 32) as u32;
        Ok(())
    }

    /// WRMSR.
    pub(crate) fn wrmsr(&mut self) -> Result<()> {
        require_ring0(self)?;
        let msr = self.regs[reg::ECX];
        let value = u64::from(self.regs[reg::EAX]) | (u64::from(self.regs[reg::EDX]) << 32);
        if msr == msr::TSC {
            self.msrs.tsc_offset = value.wrapping_sub(self.cycles);
        } else if !self.msrs.write(msr, value) {
            return gp(0);
        }
        Ok(())
    }

    /// IN from `port`.
    pub(crate) fn port_in<B: Bus>(&mut self, bus: &mut B, size: Size, port: u16) -> Result<u32> {
        if !self.io_allowed() {
            return gp(0);
        }
        Ok(match size {
            Size::Byte => u32::from(bus.io_read8(port)),
            Size::Word => u32::from(bus.io_read16(port)),
            Size::Dword => bus.io_read32(port),
        })
    }

    /// OUT to `port`.
    pub(crate) fn port_out<B: Bus>(
        &mut self,
        bus: &mut B,
        size: Size,
        port: u16,
        value: u32,
    ) -> Result<()> {
        if !self.io_allowed() {
            return gp(0);
        }
        match size {
            Size::Byte => bus.io_write8(port, value as u8),
            Size::Word => bus.io_write16(port, value as u16),
            Size::Dword => bus.io_write32(port, value),
        }
        Ok(())
    }
}
