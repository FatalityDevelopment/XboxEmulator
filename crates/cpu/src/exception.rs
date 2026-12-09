//! Exception and interrupt delivery.
//!
//! In real mode an event jumps through the interrupt vector table (4-byte
//! `IP:CS` entries at IDTR.base), pushing FLAGS, CS and IP. In protected
//! mode it goes through an interrupt or trap gate in the IDT, pushing
//! EFLAGS, CS, EIP and, for some exceptions, an error code. An exception
//! while delivering another becomes a double fault when both are
//! contributory (or the first is a page fault); one while delivering a
//! double fault is a triple fault.
//!
//! Only same-privilege delivery is implemented (the Xbox runs in ring 0):
//! a gate into a more privileged ring, a task gate or an event in
//! virtual-8086 mode stops with [`CpuError::Unimplemented`].
//!
//! Reference: Intel SDM volume 3, "Interrupt and Exception Handling".

use crate::cpu::{Event, reg};
use crate::decode::Size;
use crate::error::{Fault, Result, fault, gp, unimplemented};
use crate::flags::eflags;
use crate::segment::{Descriptor, Seg, Segment};
use crate::{Bus, Cpu, CpuError};

/// Exception vectors.
pub mod vector {
    /// Divide error.
    pub const DE: u8 = 0;
    /// Debug.
    pub const DB: u8 = 1;
    /// Non-maskable interrupt.
    pub const NMI: u8 = 2;
    /// Breakpoint (INT3).
    pub const BP: u8 = 3;
    /// Overflow (INTO).
    pub const OF: u8 = 4;
    /// BOUND range exceeded.
    pub const BR: u8 = 5;
    /// Invalid opcode.
    pub const UD: u8 = 6;
    /// Device not available (x87/MMX/SSE with CR0.TS or EM).
    pub const NM: u8 = 7;
    /// Double fault.
    pub const DF: u8 = 8;
    /// Invalid TSS.
    pub const TS: u8 = 10;
    /// Segment not present.
    pub const NP: u8 = 11;
    /// Stack-segment fault.
    pub const SS: u8 = 12;
    /// General protection.
    pub const GP: u8 = 13;
    /// Page fault.
    pub const PF: u8 = 14;
    /// x87 floating-point error.
    pub const MF: u8 = 16;
    /// Alignment check.
    pub const AC: u8 = 17;
    /// Machine check.
    pub const MC: u8 = 18;
    /// SIMD floating-point exception.
    pub const XM: u8 = 19;
}

/// Gate types (the descriptor's system type).
mod gate {
    pub(super) const TASK: u8 = 0x5;
    pub(super) const INTERRUPT16: u8 = 0x6;
    pub(super) const TRAP16: u8 = 0x7;
    pub(super) const INTERRUPT32: u8 = 0xE;
    pub(super) const TRAP32: u8 = 0xF;
}

/// Whether an exception belongs to the contributory class.
fn contributory(v: u8) -> bool {
    matches!(v, vector::DE | vector::TS | vector::NP | vector::SS | vector::GP)
}

impl Cpu {
    /// Delivers an event, turning nested faults into a double fault or a
    /// triple fault. EIP must already be the address to push.
    pub(crate) fn deliver_event<B: Bus>(
        &mut self,
        bus: &mut B,
        vector: u8,
        code: Option<u32>,
        event: Event,
    ) -> std::result::Result<(), CpuError> {
        let (mut vector, mut code, mut event) = (vector, code, event);
        loop {
            let saved = (self.eip, self.regs[reg::ESP], self.flags, self.segs, self.cpl);
            match self.deliver(bus, vector, code, event) {
                Ok(()) => return Ok(()),
                Err(Fault::Unimplemented(what)) => {
                    (self.eip, self.regs[reg::ESP], self.flags, self.segs, self.cpl) = saved;
                    return Err(CpuError::Unimplemented { eip: self.start_eip, what });
                }
                Err(Fault::Exception(second, second_code)) => {
                    (self.eip, self.regs[reg::ESP], self.flags, self.segs, self.cpl) = saved;
                    if vector == vector::DF {
                        return Err(CpuError::TripleFault { eip: self.start_eip });
                    }
                    let double = (contributory(vector) || vector == vector::PF)
                        && (contributory(second) || (vector == vector::PF && second == vector::PF));
                    (vector, code) =
                        if double { (vector::DF, Some(0)) } else { (second, second_code) };
                    // The new exception is reported at the same instruction.
                    event = Event::Fault;
                }
            }
        }
    }

    /// INT n, INT3 and INTO: delivered from inside the instruction, with
    /// EIP already past it.
    pub(crate) fn software_interrupt<B: Bus>(&mut self, bus: &mut B, vector: u8) -> Result<()> {
        self.deliver(bus, vector, None, Event::Software)
    }

    /// ICEBP (`F1`): a debug trap, delivered like a hardware event (no
    /// gate privilege check).
    pub(crate) fn icebp<B: Bus>(&mut self, bus: &mut B) -> Result<()> {
        self.deliver(bus, vector::DB, None, Event::Trap)
    }

    /// One delivery attempt.
    fn deliver<B: Bus>(
        &mut self,
        bus: &mut B,
        vector: u8,
        code: Option<u32>,
        event: Event,
    ) -> Result<()> {
        self.halted = false;
        if !self.protected() {
            return self.deliver_real(bus, vector);
        }
        if self.flags.other & eflags::VM != 0 {
            return unimplemented("interrupt in virtual-8086 mode");
        }
        let ext = u32::from(matches!(event, Event::External | Event::Trap));
        let idt_code = u32::from(vector) * 8 + 2 + ext;
        let offset = u32::from(vector) * 8;
        if offset + 7 > u32::from(self.idtr.limit) {
            return gp(idt_code);
        }
        let lo = self.read_linear(bus, self.idtr.base.wrapping_add(offset), Size::Dword, false)?;
        let hi =
            self.read_linear(bus, self.idtr.base.wrapping_add(offset + 4), Size::Dword, false)?;
        let gate = Descriptor(u64::from(lo) | (u64::from(hi) << 32));
        if gate.is_segment() {
            return gp(idt_code);
        }
        let (size, trap) = match gate.system_type() {
            gate::INTERRUPT32 => (Size::Dword, false),
            gate::TRAP32 => (Size::Dword, true),
            gate::INTERRUPT16 => (Size::Word, false),
            gate::TRAP16 => (Size::Word, true),
            gate::TASK => return unimplemented("task gate"),
            _ => return gp(idt_code),
        };
        if event == Event::Software && gate.dpl() < self.cpl {
            return gp(idt_code);
        }
        if !gate.present() {
            return fault(vector::NP, idt_code);
        }

        let selector = gate.gate_selector();
        if selector & !3 == 0 {
            return gp(ext);
        }
        let desc = self.read_descriptor(bus, selector)?;
        if !Segment::is_code(&desc.segment(selector)) || desc.dpl() > self.cpl {
            return gp(u32::from(selector & !3) + ext);
        }
        if !desc.present() {
            return fault(vector::NP, u32::from(selector & !3) + ext);
        }
        let conforming = desc.access() & crate::access::DC != 0;
        if !conforming && desc.dpl() < self.cpl {
            return unimplemented("interrupt to a more privileged ring");
        }
        let target = gate.gate_offset() & size.mask();
        let cs =
            Segment { selector: (selector & !3) | u16::from(self.cpl), ..desc.segment(selector) };
        if target > cs.limit {
            return gp(0);
        }

        let old_cs = u32::from(self.segs[Seg::Cs as usize].selector);
        let old_flags = self.flags.get();
        self.push(bus, size, old_flags)?;
        self.push(bus, size, old_cs)?;
        self.push(bus, size, self.eip)?;
        if let Some(code) = code {
            self.push(bus, size, code)?;
        }
        self.set_accessed(bus, selector, desc)?;
        self.segs[Seg::Cs as usize] = cs;
        self.eip = target;
        let mut clear = eflags::TF | eflags::NT | eflags::RF | eflags::VM;
        if !trap {
            clear |= eflags::IF;
        }
        self.flags.other &= !clear;
        Ok(())
    }

    fn deliver_real<B: Bus>(&mut self, bus: &mut B, vector: u8) -> Result<()> {
        let offset = u32::from(vector) * 4;
        if offset + 3 > u32::from(self.idtr.limit) {
            return gp(0);
        }
        let entry =
            self.read_linear(bus, self.idtr.base.wrapping_add(offset), Size::Dword, false)?;
        let flags = self.flags.get();
        let cs = u32::from(self.segs[Seg::Cs as usize].selector);
        self.push(bus, Size::Word, flags)?;
        self.push(bus, Size::Word, cs)?;
        self.push(bus, Size::Word, self.eip)?;
        self.load_real_segment(Seg::Cs, (entry >> 16) as u16);
        self.eip = entry & 0xFFFF;
        self.flags.other &= !(eflags::IF | eflags::TF | eflags::AC | eflags::RF);
        Ok(())
    }
}
