//! String instructions: MOVS, CMPS, STOS, LODS, SCAS, INS, OUTS, with
//! REP/REPE/REPNE.
//!
//! The source is DS:(E)SI (segment override allowed), the destination
//! ES:(E)DI (never overridden); the address size picks SI/DI/CX or
//! ESI/EDI/ECX. A REP loop runs up to a budget per step and then resumes,
//! as if an interrupt had arrived between iterations; a fault mid-loop
//! leaves the registers at the faulting iteration, so it restarts there.
//!
//! Reference: Intel SDM volume 2, "REP/REPE/REPZ/REPNE/REPNZ".

use crate::decode::{Rep, Size};
use crate::error::Result;
use crate::flags::eflags;
use crate::segment::Seg;
use crate::{Bus, Cpu, reg};

/// What one iteration does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Movs,
    Cmps,
    Stos,
    Lods,
    Scas,
    Ins,
    Outs,
}

impl Cpu {
    /// A string instruction (`opcode` is A4–A7, AA–AF or 6C–6F).
    pub(crate) fn string_op<B: Bus>(&mut self, bus: &mut B, opcode: u8) -> Result<()> {
        let size = if opcode & 1 == 0 { Size::Byte } else { self.osize() };
        let kind = match opcode {
            0xA4 | 0xA5 => Kind::Movs,
            0xA6 | 0xA7 => Kind::Cmps,
            0xAA | 0xAB => Kind::Stos,
            0xAC | 0xAD => Kind::Lods,
            0xAE | 0xAF => Kind::Scas,
            0x6C | 0x6D => Kind::Ins,
            _ => Kind::Outs,
        };
        if matches!(kind, Kind::Ins | Kind::Outs) && !self.io_allowed() {
            return crate::error::gp(0);
        }
        if self.p.rep == Rep::None {
            return self.string_once(bus, kind, size);
        }
        let compares = matches!(kind, Kind::Cmps | Kind::Scas);
        let mut done = 0;
        while self.index(reg::ECX) != 0 {
            if !self.rep_continue(done) {
                return Ok(());
            }
            self.string_once(bus, kind, size)?;
            self.advance(reg::ECX, u32::MAX);
            done += 1;
            if compares && self.flags.zf() != (self.p.rep == Rep::Repe) {
                break;
            }
        }
        Ok(())
    }

    fn string_once<B: Bus>(&mut self, bus: &mut B, kind: Kind, size: Size) -> Result<()> {
        let src = self.p.seg.unwrap_or(Seg::Ds);
        let si = self.index(reg::ESI);
        let di = self.index(reg::EDI);
        let step = if self.flags.other & eflags::DF != 0 {
            size.bytes().wrapping_neg()
        } else {
            size.bytes()
        };
        match kind {
            Kind::Movs => {
                let v = self.read(bus, src, si, size)?;
                self.write(bus, Seg::Es, di, size, v)?;
                self.advance(reg::ESI, step);
                self.advance(reg::EDI, step);
            }
            Kind::Cmps => {
                let a = self.read(bus, src, si, size)?;
                let b = self.read(bus, Seg::Es, di, size)?;
                self.alu(7, size, a, b);
                self.advance(reg::ESI, step);
                self.advance(reg::EDI, step);
            }
            Kind::Stos => {
                let v = self.get(size, reg::EAX as u8);
                self.write(bus, Seg::Es, di, size, v)?;
                self.advance(reg::EDI, step);
            }
            Kind::Lods => {
                let v = self.read(bus, src, si, size)?;
                self.set(size, reg::EAX as u8, v);
                self.advance(reg::ESI, step);
            }
            Kind::Scas => {
                let a = self.get(size, reg::EAX as u8);
                let b = self.read(bus, Seg::Es, di, size)?;
                self.alu(7, size, a, b);
                self.advance(reg::EDI, step);
            }
            Kind::Ins => {
                // Check the destination before the port read, which may
                // have side effects.
                self.linear(Seg::Es, di, size, true)?;
                let port = self.regs[reg::EDX] as u16;
                let v = self.port_in(bus, size, port)?;
                self.write(bus, Seg::Es, di, size, v)?;
                self.advance(reg::EDI, step);
            }
            Kind::Outs => {
                let v = self.read(bus, src, si, size)?;
                let port = self.regs[reg::EDX] as u16;
                self.port_out(bus, size, port, v)?;
                self.advance(reg::ESI, step);
            }
        }
        Ok(())
    }

    /// SI, DI or CX at the address size.
    #[inline]
    fn index(&self, r: usize) -> u32 {
        self.regs[r] & self.addr_mask()
    }

    /// Adds `delta` to SI, DI or CX at the address size.
    #[inline]
    fn advance(&mut self, r: usize, delta: u32) {
        let m = self.addr_mask();
        self.regs[r] = (self.regs[r] & !m) | (self.regs[r].wrapping_add(delta) & m);
    }
}
