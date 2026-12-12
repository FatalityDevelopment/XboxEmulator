//! The MCPX's audio processing unit (APU) at physical `0xFE80_0000`
//! (512 KiB): the voice processor (VP), the global and encode DSPs (GP,
//! EP) and their memories.
//!
//! Registers read back what was written, so drivers that set the APU up
//! and read their settings back run on. The voice processor takes
//! commands ("methods") through a PIO FIFO at `0x2_0000 + method` and
//! reports how many entries are free in `VP_PIO_FREE`; drivers wait for
//! room before each command. Commands run at once here ([`vp`]), so the
//! FIFO is always empty and the register always reports all of it free.
//! The interrupt status (`0x1000`, write 1 to clear) and enable (`0x1004`)
//! drive the APU's interrupt line ([`Apu::irq`]). No sound is made yet.
//!
//! Reference: xboxdevwiki "APU"; xemu's `hw/xbox/mcpx/apu` for the
//! register layout (behaviour only).
//!
//! The AC'97 controller beside it is [`ac97::Aci`].

pub mod ac97;
pub mod vp;

use vp::{FrontEnd, ists, reg};

/// The size of the APU's register window.
pub const APU_SIZE: u32 = 0x8_0000;

/// The voice processor's PIO FIFO free-entry count.
pub const VP_PIO_FREE: u32 = 0x2_0010;

/// The PIO FIFO's size, in entries: what `VP_PIO_FREE` reads while it is
/// empty.
pub const VP_PIO_FIFO_ENTRIES: u32 = 0x80;

/// One audio frame (32 samples at 48 kHz), in CPU cycles of 733.33 MHz:
/// how often the voice processor runs.
pub const FRAME_CYCLES: u64 = 733_333_333 * 32 / 48_000;

/// The voice processor's PIO window: methods at `VP_PIO + method`.
const VP_PIO: std::ops::Range<u32> = 0x2_0000..0x3_0000;

/// The APU.
#[derive(Clone)]
pub struct Apu {
    regs: Vec<u32>,
    /// The last register writes, for diagnostics: (offset, value).
    pub writes: std::collections::VecDeque<(u32, u32)>,
    /// Idle voices the front end has yet to be told about.
    idle: std::collections::VecDeque<u32>,
    /// Voices turned off, reported at the next frame.
    stopping: std::collections::VecDeque<u32>,
}

/// How many writes [`Apu::writes`] keeps.
const WRITE_LOG: usize = 256;

impl std::fmt::Debug for Apu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Apu").finish_non_exhaustive()
    }
}

impl Default for Apu {
    fn default() -> Self {
        Self::new()
    }
}

impl Apu {
    /// An APU after reset: every register zero.
    #[must_use]
    pub fn new() -> Self {
        Self {
            regs: vec![0; (APU_SIZE / 4) as usize],
            writes: std::collections::VecDeque::new(),
            idle: std::collections::VecDeque::new(),
            stopping: std::collections::VecDeque::new(),
        }
    }

    /// A 32-bit read at `offset` (aligned down to 4).
    #[must_use]
    pub fn read32(&self, offset: u32) -> u32 {
        let offset = offset & (APU_SIZE - 1) & !3;
        match offset {
            VP_PIO_FREE => VP_PIO_FIFO_ENTRIES,
            reg::ISTS => {
                let ists = self.regs[(reg::ISTS / 4) as usize];
                ists | if self.pending() { ists::GLOBAL } else { 0 }
            }
            _ => self.regs[(offset / 4) as usize],
        }
    }

    /// Whether an enabled interrupt is pending (before the master enable).
    fn pending(&self) -> bool {
        let ien = self.regs[(reg::IEN / 4) as usize];
        self.regs[(reg::ISTS / 4) as usize] & ien & !ists::GLOBAL != 0
    }

    /// Runs an audio frame: the voice processor reports an idle voice to
    /// the front end, if one is waiting and the front end runs, then the
    /// voices turned off since the last frame.
    pub fn frame(&mut self, ram: &mut [u8]) {
        if !self.idle.is_empty() || !self.stopping.is_empty() {
            let mut fe = FrontEnd {
                regs: &mut self.regs,
                ram,
                idle: &mut self.idle,
                stopping: &mut self.stopping,
            };
            fe.trap_idle_voice();
            fe.finish_stops();
        }
    }

    /// Whether the APU's interrupt line (IRQ 5) is asserted.
    #[must_use]
    pub fn irq(&self) -> bool {
        self.regs[(reg::IEN / 4) as usize] & 1 != 0 && self.pending()
    }

    /// A 32-bit write at `offset` (aligned down to 4). Voice processor
    /// methods act on voice structures and notifiers in `ram`.
    pub fn write32(&mut self, offset: u32, value: u32, ram: &mut [u8]) {
        let offset = offset & (APU_SIZE - 1) & !3;
        if self.writes.len() == WRITE_LOG {
            self.writes.pop_front();
        }
        self.writes.push_back((offset, value));
        match offset {
            VP_PIO_FREE => {}
            reg::ISTS => self.regs[(reg::ISTS / 4) as usize] &= !value,
            reg::FEMEMDATA => {
                self.regs[(reg::FEMEMDATA / 4) as usize] = value;
                let at = self.regs[(reg::FEMEMADDR / 4) as usize] as usize;
                if let Some(d) = ram.get_mut(at..at + 4) {
                    d.copy_from_slice(&value.to_le_bytes());
                }
            }
            o if VP_PIO.contains(&o) => {
                self.regs[(o / 4) as usize] = value;
                FrontEnd {
                    regs: &mut self.regs,
                    ram,
                    idle: &mut self.idle,
                    stopping: &mut self.stopping,
                }
                .method(o - VP_PIO.start, value);
            }

            _ => self.regs[(offset / 4) as usize] = value,
        }
    }

    /// A byte read.
    #[must_use]
    pub fn read8(&self, offset: u32) -> u8 {
        (self.read32(offset) >> (8 * (offset & 3))) as u8
    }

    /// A byte write: the rest of its register is kept.
    pub fn write8(&mut self, offset: u32, value: u8, ram: &mut [u8]) {
        let shift = 8 * (offset & 3);
        let old = self.regs[((offset & (APU_SIZE - 1)) / 4) as usize];
        self.write32(offset, (old & !(0xFF << shift)) | (u32::from(value) << shift), ram);
    }
}

// The write log is for debuggers: a load keeps it.
xbox_state::fields!(Apu { regs, idle, stopping });

#[cfg(test)]
mod tests {
    use super::{Apu, VP_PIO_FIFO_ENTRIES, VP_PIO_FREE};

    #[test]
    fn registers_read_back_what_was_written() {
        let mut apu = Apu::new();
        let ram = &mut [];
        apu.write32(0x202C, 0x1234_5678, ram);
        assert_eq!(apu.read32(0x202C), 0x1234_5678);
        apu.write8(0x202D, 0xAB, ram);
        assert_eq!(apu.read32(0x202C), 0x1234_AB78);
        assert_eq!(apu.read8(0x202F), 0x12);
    }

    #[test]
    fn a_stopped_voice_interrupts_until_acknowledged() {
        let mut apu = Apu::new();
        let mut ram = vec![0u8; 0x2_0000];
        apu.write32(0x202C, 0x1_0000, &mut ram); // voices
        apu.write32(0x115C, 0x1_8000, &mut ram); // notifiers
        apu.write32(0x1004, 0x41, &mut ram); // voice events, master enable
        apu.write32(0x2_0120, 0x1_FFFF, &mut ram);
        apu.write32(0x2_0124, 2, &mut ram);
        assert!(!apu.irq());
        apu.write32(0x2_0128, 2, &mut ram);
        assert!(!apu.irq(), "not during the method");
        apu.frame(&mut ram);
        assert!(!apu.irq(), "nor at the end of the frame it was stopped in");
        apu.frame(&mut ram);
        assert!(apu.irq(), "a full frame later");
        assert_eq!(apu.read32(0x1000) & 0x41, 0x41, "voice event, and the summary bit");
        apu.write32(0x1000, 0xFFFF_FFFF, &mut ram);
        assert!(!apu.irq(), "acknowledged");
        assert_eq!(apu.read32(0x1000), 0);
    }

    #[test]
    fn femem_data_is_written_to_ram() {
        let mut apu = Apu::new();
        let mut ram = vec![0u8; 0x100];
        apu.write32(0x1324, 0x40, &mut ram);
        apu.write32(0x1334, 0xCAFE_0001, &mut ram);
        assert_eq!(&ram[0x40..0x44], &0xCAFE_0001u32.to_le_bytes());
    }

    #[test]
    fn the_voice_processor_fifo_is_always_free() {
        let mut apu = Apu::new();
        assert_eq!(apu.read32(VP_PIO_FREE), VP_PIO_FIFO_ENTRIES);
        apu.write32(VP_PIO_FREE, 0, &mut []);
        assert_eq!(apu.read32(VP_PIO_FREE), VP_PIO_FIFO_ENTRIES, "read-only");
    }
}
