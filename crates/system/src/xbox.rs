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
use crate::smbus::SmcRequest;

/// The CPU clock: 133.33 MHz × 5.5.
pub const CPU_HZ: u64 = 733_333_333;

/// IRQ lines.
pub mod irq {
    /// The PIT's channel 0.
    pub const TIMER: u8 = 0;
    /// The SMBus controller.
    pub const SMBUS: u8 = 11;
    /// The primary IDE channel.
    pub const IDE: u8 = 14;
    /// The NV2A.
    pub const GPU: u8 = 3;
    /// The APU.
    pub const APU: u8 = 5;
    /// USB0 (the controller ports).
    pub const USB0: u8 = 1;
    /// USB1.
    pub const USB1: u8 = 9;
}

/// CPU cycles to PIT ticks.
pub(crate) fn to_pit(cycles: u64) -> u64 {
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
    pub(crate) timer_seen: u64,
    /// The SMC switched the console off.
    pub(crate) powered_off: bool,
    /// The next vblank, in CPU cycles.
    pub(crate) next_vblank: u64,
    /// The next APU audio frame, in CPU cycles.
    pub(crate) next_apu_frame: u64,
    /// Vblanks so far: video frames.
    pub(crate) frames: u64,
    /// The hypervisor backend, when on (see `hv.rs`).
    #[cfg(windows)]
    pub(crate) hv: Option<Box<crate::hv::Hypervisor>>,
}

/// The time between vblanks (60 Hz): one video frame.
pub const FRAME_CYCLES: u64 = CPU_HZ / 60;
const VBLANK_CYCLES: u64 = FRAME_CYCLES;
/// The APU's audio frame.
const APU_FRAME_CYCLES: u64 = xbox_apu::FRAME_CYCLES;
/// A USB frame: a millisecond.
pub(crate) const USB_FRAME_CYCLES: u64 = CPU_HZ / 1000;

impl Xbox {
    /// A console in its reset state.
    #[must_use]
    pub fn new(machine: Machine) -> Self {
        Self {
            cpu: Cpu::new(),
            machine,
            timer_seen: 0,
            powered_off: false,
            next_vblank: VBLANK_CYCLES,
            next_apu_frame: APU_FRAME_CYCLES,
            frames: 0,
            #[cfg(windows)]
            hv: None,
        }
    }

    /// Video frames (vblanks) since power-on.
    #[must_use]
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Whether the SMC has switched the console off.
    #[must_use]
    pub fn powered_off(&self) -> bool {
        self.powered_off
    }

    /// RESET: the CPU and the devices go back to their power-on state
    /// (RAM keeps its contents, as on the hardware); time goes on.
    pub fn reset(&mut self) {
        let cycles = self.cpu.cycles();
        self.cpu.reset();
        self.cpu.advance_to(cycles);
        self.machine.reset_devices();
        self.timer_seen = to_pit(cycles);
    }

    /// The time in CPU cycles.
    #[must_use]
    pub fn cycles(&self) -> u64 {
        self.cpu.cycles()
    }

    /// The next device deadline, in CPU cycles.
    pub(crate) fn next_deadline(&self) -> u64 {
        let timer = self.machine.pit.next_irq0(self.timer_seen).map_or(u64::MAX, from_pit);
        timer.min(self.next_vblank).min(self.next_apu_frame).min(self.machine.next_usb_frame)
    }

    /// Fires the device events that are due. Missed timer periods collapse
    /// into one edge, as a real PIC would see them.
    pub(crate) fn fire_events(&mut self) {
        self.machine.poll_gpu();
        let now = to_pit(self.cpu.cycles());
        if self.machine.pit.next_irq0(self.timer_seen).is_some_and(|t| t <= now) {
            self.machine.pic.pulse(irq::TIMER);
            self.timer_seen = now;
        }
        let cycles = self.cpu.cycles();
        if cycles >= self.next_vblank {
            self.machine.gpu.get().vblank();
            self.frames += 1;
            self.next_vblank += VBLANK_CYCLES * ((cycles - self.next_vblank) / VBLANK_CYCLES + 1);
        }
        if cycles >= self.next_apu_frame {
            self.machine.apu_frame();
            self.next_apu_frame +=
                APU_FRAME_CYCLES * ((cycles - self.next_apu_frame) / APU_FRAME_CYCLES + 1);
        }
        let usb = self.machine.next_usb_frame;
        if cycles >= usb {
            self.machine.usb_frame();
            self.machine.next_usb_frame =
                usb + USB_FRAME_CYCLES * ((cycles - usb) / USB_FRAME_CYCLES + 1);
        }
        // The PTIMER alarm is checked at event granularity.
        if !self.machine.gpu.away() {
            self.machine.gpu.get().check_alarm(cycles);
        }
        self.machine.update_gpu_irq();
    }

    /// Handles what a device flagged: a reprogrammed timer, an SMC power
    /// request.
    pub(crate) fn attend(&mut self) {
        self.timer_seen = self.timer_seen.max(to_pit(self.machine.now));
        match self.machine.smbus.take_smc_request() {
            Some(SmcRequest::Reset | SmcRequest::PowerCycle) => self.reset(),
            Some(SmcRequest::PowerOff) => self.powered_off = true,
            None => {}
        }
    }

    /// Runs for `cycles` CPU cycles (or until the console is switched off).
    ///
    /// # Errors
    ///
    /// A [`CpuError`]: something the CPU cannot do yet, or a triple fault.
    pub fn run(&mut self, cycles: u64) -> Result<(), CpuError> {
        #[cfg(windows)]
        if self.hv.is_some() {
            return self.run_hypervisor(cycles);
        }
        if self.cpu.jit_enabled() {
            return self.run_jit(cycles);
        }
        self.run_until(cycles, |_| false).map(|_| ())
    }

    /// [`Xbox::run_until`] with watchpoints: the interpreter steps through
    /// a bus that notes data accesses to `watches` (physical ranges), and
    /// the run stops after the instruction that made one. Returns whether
    /// `stop` stopped it, and the access a watch saw.
    ///
    /// # Errors
    ///
    /// As [`Xbox::run_until`].
    pub fn run_watching(
        &mut self,
        cycles: u64,
        mut stop: impl FnMut(&Cpu) -> bool,
        watches: &[crate::watch::Watch],
    ) -> Result<(bool, Option<crate::watch::Hit>), CpuError> {
        let end = self.cpu.cycles().saturating_add(cycles);
        let mut deadline = self.next_deadline();
        while self.cpu.cycles() < end && !self.powered_off {
            if self.cpu.cycles() >= deadline {
                self.fire_events();
                deadline = self.next_deadline();
            }
            if self.cpu.is_halted() && !self.machine.pic.intr() {
                self.cpu.advance_to(deadline.min(end));
                continue;
            }
            if stop(&self.cpu) {
                return Ok((true, None));
            }
            self.machine.now = self.cpu.cycles();
            let pc = self.cpu.segment(xbox_cpu::Seg::Cs).base.wrapping_add(self.cpu.eip());
            let mut bus = crate::watch::Watching { machine: &mut self.machine, watches, hit: None };
            let stepped = self.cpu.step(&mut bus);
            let hit = bus.hit.map(|h| crate::watch::Hit { pc, ..h });
            stepped?;
            if self.machine.attention {
                self.machine.attention = false;
                self.attend();
                deadline = self.next_deadline();
            }
            if hit.is_some() {
                return Ok((false, hit));
            }
        }
        Ok((false, None))
    }

    /// Like [`Xbox::run`], asking `stop` before each instruction (not while
    /// halted); returns whether it stopped there, before running it. The
    /// interpreter runs everything, so `stop` sees every instruction.
    ///
    /// # Errors
    ///
    /// As [`Xbox::run`].
    pub fn run_until(
        &mut self,
        cycles: u64,
        mut stop: impl FnMut(&Cpu) -> bool,
    ) -> Result<bool, CpuError> {
        let end = self.cpu.cycles().saturating_add(cycles);
        let mut deadline = self.next_deadline();
        while self.cpu.cycles() < end && !self.powered_off {
            if self.cpu.cycles() >= deadline {
                self.fire_events();
                deadline = self.next_deadline();
            }
            if self.cpu.is_halted() && !self.machine.pic.intr() {
                // Nothing to do until the next event.
                self.cpu.advance_to(deadline.min(end));
                continue;
            }
            if stop(&self.cpu) {
                return Ok(true);
            }
            self.machine.now = self.cpu.cycles();
            self.cpu.step(&mut self.machine)?;
            if self.machine.attention {
                self.machine.attention = false;
                self.attend();
                deadline = self.next_deadline();
            }
        }
        Ok(false)
    }

    /// [`Xbox::run`] with the hypervisor backend on: the JIT or the
    /// interpreter until the CPU is where the hypervisor can run it (see
    /// `hv.rs`), the hypervisor from then on.
    #[cfg(windows)]
    fn run_hypervisor(&mut self, cycles: u64) -> Result<(), CpuError> {
        let end = self.cpu.cycles().saturating_add(cycles);
        while self.cpu.cycles() < end && !self.powered_off {
            let left = end - self.cpu.cycles();
            if crate::hv::can_run(&self.cpu) {
                self.run_hv(left)?;
            } else {
                // A slice at a time, looking again after it.
                let slice = left.min(FRAME_CYCLES / 16);
                if self.cpu.jit_enabled() {
                    self.run_jit(slice)?;
                } else {
                    self.run_until(slice, |_| false)?;
                }
            }
        }
        Ok(())
    }

    /// [`Xbox::run`] with the JIT: the same loop, with compiled blocks
    /// running up to the next device deadline where they can. (Kept apart
    /// from [`Xbox::run_until`] so the interpreter's loop stays as tight
    /// as it was.)
    fn run_jit(&mut self, cycles: u64) -> Result<(), CpuError> {
        let end = self.cpu.cycles().saturating_add(cycles);
        let mut deadline = self.next_deadline();
        while self.cpu.cycles() < end && !self.powered_off {
            if self.cpu.cycles() >= deadline {
                self.fire_events();
                deadline = self.next_deadline();
            }
            if self.cpu.is_halted() && !self.machine.pic.intr() {
                self.cpu.advance_to(deadline.min(end));
                continue;
            }
            self.machine.now = self.cpu.cycles();
            let budget = deadline.min(end).saturating_sub(self.cpu.cycles());
            self.cpu.run_jit(&mut self.machine, budget.max(1))?;
            self.machine.poll_gpu();
            if self.machine.attention {
                self.machine.attention = false;
                self.attend();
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
