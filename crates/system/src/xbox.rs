//! The console: the CPU on the machine's bus, and the run loop that
//! keeps devices on time.
//!
//! Time is the CPU's cycle count (one per instruction for now) at
//! 733.33 MHz. Before each instruction the loop compares the time with the
//! next device deadline (one comparison); a halted CPU skips straight to
//! the deadline.

use xbox_cpu::{Cpu, CpuError};

use crate::machine::Machine;
use crate::pit::PIT_HZ;

/// The CPU clock: 133.33 MHz × 5.5.
pub const CPU_HZ: u64 = 733_333_333;

/// IRQ lines.
pub mod irq {
    /// The PIT's channel 0.
    pub const TIMER: u8 = 0;
}

/// CPU cycles to PIT ticks.
fn to_pit(cycles: u64) -> u64 {
    (u128::from(cycles) * u128::from(PIT_HZ) / u128::from(CPU_HZ)) as u64
}

/// The first CPU cycle at or after PIT tick `t`.
fn from_pit(t: u64) -> u64 {
    (u128::from(t) * u128::from(CPU_HZ)).div_ceil(u128::from(PIT_HZ)) as u64
}

/// An Xbox.
pub struct Xbox {
    /// The CPU.
    pub cpu: Cpu,
    /// Everything else.
    pub machine: Machine,
    /// The PIT tick of the last IRQ 0 raised.
    timer_seen: u64,
}

impl Xbox {
    /// A console in its reset state.
    #[must_use]
    pub fn new(machine: Machine) -> Self {
        Self { cpu: Cpu::new(), machine, timer_seen: 0 }
    }

    /// The time in CPU cycles.
    #[must_use]
    pub fn cycles(&self) -> u64 {
        self.cpu.cycles()
    }

    /// The next device deadline, in CPU cycles.
    fn next_deadline(&self) -> u64 {
        self.machine.pit.next_irq0(self.timer_seen).map_or(u64::MAX, from_pit)
    }

    /// Fires the device events that are due. Missed timer periods collapse
    /// into one edge, as a real PIC would see them.
    fn fire_events(&mut self) {
        let now = to_pit(self.cpu.cycles());
        if self.machine.pit.next_irq0(self.timer_seen).is_some_and(|t| t <= now) {
            self.machine.pic.pulse(irq::TIMER);
            self.timer_seen = now;
        }
    }

    /// Runs for `cycles` CPU cycles.
    ///
    /// # Errors
    ///
    /// A [`CpuError`]: something the CPU cannot do yet, or a triple fault.
    pub fn run(&mut self, cycles: u64) -> Result<(), CpuError> {
        let end = self.cpu.cycles().saturating_add(cycles);
        let mut deadline = self.next_deadline();
        while self.cpu.cycles() < end {
            if self.cpu.cycles() >= deadline {
                self.fire_events();
                deadline = self.next_deadline();
            }
            if self.cpu.is_halted() && !self.machine.pic.intr() {
                // Nothing to do until the next event.
                self.cpu.advance_to(deadline.min(end));
                continue;
            }
            self.machine.pit_now = to_pit(self.cpu.cycles());
            self.cpu.step(&mut self.machine)?;
            if self.machine.reschedule {
                self.machine.reschedule = false;
                self.timer_seen = self.machine.pit_now;
                deadline = self.next_deadline();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{from_pit, to_pit};

    #[test]
    fn clock_conversions_round_trip() {
        for t in [0, 1, 1125, 1_125_000, 987_654_321] {
            assert_eq!(to_pit(from_pit(t)), t);
        }
    }
}
