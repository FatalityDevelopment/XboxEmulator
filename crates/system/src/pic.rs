//! The two 8259A programmable interrupt controllers in the MCPX: a master
//! at ports 0x20/0x21 and a slave at 0xA0/0xA1 cascaded on master input 2.
//! Inputs are edge triggered, but for the PCI devices' (the NV2A on IRQ 3,
//! the APU on IRQ 5), which are level triggered, as the chipset's ELCR has
//! them: the request stands while the line is high and comes again after
//! the EOI, so an event raised while the line is already high is not lost.
//! (The ELCR's ports are not modelled: these are fixed.)
//!
//! Reference: Intel 8259A datasheet; xboxdevwiki "PIC" (the 8259s, not the
//! SMC).

/// One 8259A.
#[derive(Debug, Clone, Default)]
struct Chip {
    irr: u8,
    isr: u8,
    imr: u8,
    /// Input lines, for edge detection.
    lines: u8,
    base: u8,
    /// Which initialization word comes next on the data port (0 = none).
    init_step: u8,
    needs_icw4: bool,
    single: bool,
    auto_eoi: bool,
    /// OCW3 read-register select: ISR when set, else IRR.
    read_isr: bool,
}

impl Chip {
    fn write_command(&mut self, v: u8) {
        if v & 0x10 != 0 {
            // ICW1.
            *self = Self {
                lines: self.lines,
                init_step: 2,
                needs_icw4: v & 1 != 0,
                single: v & 2 != 0,
                ..Self::default()
            };
        } else if v & 0x08 == 0 {
            // OCW2: end of interrupt.
            match v >> 5 {
                // Non-specific: the highest-priority (lowest) bit in service.
                1 => self.isr &= self.isr.wrapping_sub(1),
                3 => self.isr &= !(1 << (v & 7)),
                _ => {}
            }
        } else if v & 2 != 0 {
            // OCW3.
            self.read_isr = v & 1 != 0;
        }
    }

    fn write_data(&mut self, v: u8) {
        match self.init_step {
            2 => {
                self.base = v & 0xF8;
                self.init_step = if !self.single {
                    3
                } else if self.needs_icw4 {
                    4
                } else {
                    0
                };
            }
            3 => self.init_step = if self.needs_icw4 { 4 } else { 0 },
            4 => {
                self.auto_eoi = v & 2 != 0;
                self.init_step = 0;
            }
            _ => self.imr = v,
        }
    }

    fn read_command(&self) -> u8 {
        if self.read_isr { self.isr } else { self.irr }
    }

    fn set_line(&mut self, n: u8, level: bool) {
        self.set_line_mode(n, level, false);
    }

    /// As [`Chip::set_line`]; a level-triggered input's request follows
    /// its line.
    fn set_line_mode(&mut self, n: u8, level: bool, level_triggered: bool) {
        let bit = 1 << n;
        if level && (level_triggered || self.lines & bit == 0) {
            self.irr |= bit;
        } else if !level && level_triggered {
            self.irr &= !bit;
        }
        if level {
            self.lines |= bit;
        } else {
            self.lines &= !bit;
        }
    }

    /// The input to serve next, if it outranks everything in service
    /// (input 0 has the highest priority).
    fn pending(&self) -> Option<u8> {
        let ready = self.irr & !self.imr;
        if ready == 0 {
            return None;
        }
        let n = ready.trailing_zeros() as u8;
        let in_service = if self.isr == 0 { 8 } else { self.isr.trailing_zeros() as u8 };
        (n < in_service).then_some(n)
    }

    fn acknowledge(&mut self, n: u8) {
        self.irr &= !(1 << n);
        if !self.auto_eoi {
            self.isr |= 1 << n;
        }
    }
}

/// The master's level-triggered inputs: IRQ 3 (the NV2A) and IRQ 5 (the
/// APU).
const LEVEL_TRIGGERED: u8 = 1 << 1 | 1 << 3 | 1 << 5;

/// The cascaded pair.
#[derive(Debug, Clone, Default)]
pub struct Pic {
    master: Chip,
    slave: Chip,
}

impl Pic {
    /// Sets interrupt input `irq` (0–15) high or low; a rising edge
    /// requests the interrupt.
    pub fn set_irq(&mut self, irq: u8, level: bool) {
        if irq < 8 {
            self.master.set_line_mode(irq, level, LEVEL_TRIGGERED & (1 << irq) != 0);
        } else {
            self.slave.set_line(irq - 8, level);
            self.update_cascade();
        }
    }

    /// Pulses an interrupt input (rising then falling edge).
    pub fn pulse(&mut self, irq: u8) {
        self.set_irq(irq, true);
        self.set_irq(irq, false);
    }

    fn update_cascade(&mut self) {
        let level = self.slave.pending().is_some();
        self.master.set_line(2, level);
    }

    /// Whether INTR is asserted.
    #[must_use]
    pub fn intr(&self) -> bool {
        self.master.pending().is_some()
    }

    /// The interrupt acknowledge cycle: the vector to deliver (IRQ 7's, the
    /// spurious vector, when nothing is pending any more).
    pub fn acknowledge(&mut self) -> u8 {
        let Some(n) = self.master.pending() else { return self.master.base | 7 };
        self.master.acknowledge(n);
        // A level-triggered request stands while its line is high (the
        // in-service bit holds it back until the EOI).
        if LEVEL_TRIGGERED & self.master.lines & (1 << n) != 0 {
            self.master.irr |= 1 << n;
        }
        if n != 2 {
            return self.master.base | n;
        }
        let vector = match self.slave.pending() {
            Some(s) => {
                self.slave.acknowledge(s);
                self.slave.base | s
            }
            None => self.slave.base | 7,
        };
        self.update_cascade();
        vector
    }

    /// A port read (0x20, 0x21, 0xA0, 0xA1).
    #[must_use]
    pub fn read(&self, port: u16) -> u8 {
        let chip = if port & 0x80 != 0 { &self.slave } else { &self.master };
        if port & 1 == 0 { chip.read_command() } else { chip.imr }
    }

    /// A port write.
    pub fn write(&mut self, port: u16, v: u8) {
        let chip = if port & 0x80 != 0 { &mut self.slave } else { &mut self.master };
        if port & 1 == 0 {
            chip.write_command(v);
        } else {
            chip.write_data(v);
        }
        self.update_cascade();
    }
}

xbox_state::fields!(Chip {
    irr,
    isr,
    imr,
    lines,
    base,
    init_step,
    needs_icw4,
    single,
    auto_eoi,
    read_isr,
});
xbox_state::fields!(Pic { master, slave });

#[cfg(test)]
mod tests {
    use super::Pic;

    /// The master and slave set up as the kernel does: vectors 0x30 and
    /// 0x38, nothing masked.
    fn pic() -> Pic {
        let mut p = Pic::default();
        for (port, v) in [(0x20, 0x11), (0x21, 0x30), (0x21, 4), (0x21, 1), (0x21, 0)] {
            p.write(port, v);
        }
        for (port, v) in [(0xA0, 0x11), (0xA1, 0x38), (0xA1, 2), (0xA1, 1), (0xA1, 0)] {
            p.write(port, v);
        }
        p
    }

    #[test]
    fn a_level_triggered_line_still_high_after_the_eoi_interrupts_again() {
        let mut p = pic();
        p.set_irq(3, true);
        assert_eq!(p.acknowledge(), 0x33);
        // Another event while the line stays high, then the EOI.
        p.set_irq(3, true);
        assert!(!p.intr(), "held back while in service");
        p.write(0x20, 0x20);
        assert!(p.intr());
        assert_eq!(p.acknowledge(), 0x33);
        // The line drops: the request goes with it.
        p.write(0x20, 0x20);
        p.set_irq(3, false);
        assert!(!p.intr());
    }

    #[test]
    fn an_edge_triggered_line_wants_a_new_edge() {
        let mut p = pic();
        p.set_irq(4, true);
        assert_eq!(p.acknowledge(), 0x34);
        p.set_irq(4, true);
        p.write(0x20, 0x20);
        assert!(!p.intr(), "no new edge");
    }
}
