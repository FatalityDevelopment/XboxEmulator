//! The MCPX's audio processing unit (APU) at physical `0xFE80_0000`
//! (512 KiB): the voice processor (VP), the global and encode DSPs (GP,
//! EP) and their memories.
//!
//! Today it is a register file: reads return what was written, so drivers
//! that set it up and read their settings back run on. The voice
//! processor takes commands ("methods") through a PIO FIFO and reports how
//! many entries are free in `VP_PIO_FREE`; drivers wait for room before
//! each command. Commands are taken at once here, so the FIFO is always
//! empty and the register always reports all of it free. No sound is
//! made yet.
//!
//! Reference: xboxdevwiki "APU"; xemu's `hw/xbox/mcpx/apu` for the
//! register layout (behaviour only).
//!
//! The AC'97 controller beside it is [`ac97::Aci`].

pub mod ac97;

/// The size of the APU's register window.
pub const APU_SIZE: u32 = 0x8_0000;

/// The voice processor's PIO FIFO free-entry count.
pub const VP_PIO_FREE: u32 = 0x2_0010;

/// The PIO FIFO's size, in entries: what `VP_PIO_FREE` reads while it is
/// empty.
pub const VP_PIO_FIFO_ENTRIES: u32 = 0x80;

/// The APU.
#[derive(Clone)]
pub struct Apu {
    regs: Vec<u32>,
}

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
        Self { regs: vec![0; (APU_SIZE / 4) as usize] }
    }

    /// A 32-bit read at `offset` (aligned down to 4).
    #[must_use]
    pub fn read32(&self, offset: u32) -> u32 {
        let offset = offset & (APU_SIZE - 1) & !3;
        match offset {
            VP_PIO_FREE => VP_PIO_FIFO_ENTRIES,
            _ => self.regs[(offset / 4) as usize],
        }
    }

    /// A 32-bit write at `offset` (aligned down to 4).
    pub fn write32(&mut self, offset: u32, value: u32) {
        let offset = offset & (APU_SIZE - 1) & !3;
        match offset {
            VP_PIO_FREE => {}
            _ => self.regs[(offset / 4) as usize] = value,
        }
    }

    /// A byte read.
    #[must_use]
    pub fn read8(&self, offset: u32) -> u8 {
        (self.read32(offset) >> (8 * (offset & 3))) as u8
    }

    /// A byte write: the rest of its register is kept.
    pub fn write8(&mut self, offset: u32, value: u8) {
        let shift = 8 * (offset & 3);
        let old = self.read32(offset);
        self.write32(offset, (old & !(0xFF << shift)) | (u32::from(value) << shift));
    }
}

#[cfg(test)]
mod tests {
    use super::{Apu, VP_PIO_FIFO_ENTRIES, VP_PIO_FREE};

    #[test]
    fn registers_read_back_what_was_written() {
        let mut apu = Apu::new();
        apu.write32(0x202C, 0x1234_5678);
        assert_eq!(apu.read32(0x202C), 0x1234_5678);
        apu.write8(0x202D, 0xAB);
        assert_eq!(apu.read32(0x202C), 0x1234_AB78);
        assert_eq!(apu.read8(0x202F), 0x12);
    }

    #[test]
    fn the_voice_processor_fifo_is_always_free() {
        let mut apu = Apu::new();
        assert_eq!(apu.read32(VP_PIO_FREE), VP_PIO_FIFO_ENTRIES);
        apu.write32(VP_PIO_FREE, 0);
        assert_eq!(apu.read32(VP_PIO_FREE), VP_PIO_FIFO_ENTRIES, "read-only");
    }
}
