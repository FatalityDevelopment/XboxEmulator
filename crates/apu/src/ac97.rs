//! The MCPX's AC'97 controller (ACI) at physical `0xFEC0_0000`: the codec's
//! mixer registers (offset 0x000-0x07F, 16-bit) and the bus-master and
//! global registers (0x100 up).
//!
//! Today: registers read back what was written, and the AC-link comes up
//! at once. Each bus-master channel (a 16-byte box from 0x100: PCM in,
//! PCM out, ...) resets when its control register's reset bit is written,
//! and the bit clears itself at once, as the reset is immediate. Lifting the cold reset (`GLOB_CNT` bit 1) makes the primary
//! codec ready (`GLOB_STA` bit 8), and the codec reports its converters
//! and mixer ready in its power-down register. No sound is played yet.
//!
//! Reference: Intel's AC'97 2.3 specification (the codec registers and the
//! global control and status registers); xboxdevwiki "AC97".

/// The size of the register window.
pub const ACI_SIZE: u32 = 0x1000;

/// Global control: bit 1 lifts the AC-link cold reset.
pub const GLOB_CNT: u32 = 0x12C;
/// Global status: bit 8 says the primary codec is ready.
pub const GLOB_STA: u32 = 0x130;
/// The codec's power-down control and status register.
const CODEC_POWERDOWN: u32 = 0x26;

const COLD_RESET_OFF: u32 = 1 << 1;
/// The bus-master channels' boxes.
const BUS_MASTER: std::ops::Range<u32> = 0x100..0x180;
/// A channel's control register (CR), the last byte of its dword at +8,
/// and its reset-registers bit.
const CR_RESET: u32 = 1 << 1;
/// A channel's status after reset: DMA controller halted.
const SR_HALTED: u32 = 1;
const PRIMARY_READY: u32 = 1 << 8;
/// ADC, DAC, analog mixer and reference ready.
const CODEC_SECTIONS_READY: u32 = 0xF;

/// The AC'97 controller.
#[derive(Clone)]
pub struct Aci {
    regs: Vec<u32>,
}

impl std::fmt::Debug for Aci {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Aci").finish_non_exhaustive()
    }
}

impl Default for Aci {
    fn default() -> Self {
        Self::new()
    }
}

impl Aci {
    /// The controller after reset: the AC-link in cold reset.
    #[must_use]
    pub fn new() -> Self {
        Self { regs: vec![0; (ACI_SIZE / 4) as usize] }
    }

    /// A 32-bit read at `offset` (aligned down to 4).
    #[must_use]
    pub fn read32(&self, offset: u32) -> u32 {
        let offset = offset & (ACI_SIZE - 1) & !3;
        let v = self.regs[(offset / 4) as usize];
        match offset {
            GLOB_STA if self.link_up() => v | PRIMARY_READY,
            o if o == CODEC_POWERDOWN & !3 && self.link_up() => v | CODEC_SECTIONS_READY << 16,
            _ => v,
        }
    }

    /// A 32-bit write at `offset` (aligned down to 4).
    pub fn write32(&mut self, offset: u32, value: u32) {
        let offset = offset & (ACI_SIZE - 1) & !3;
        self.regs[(offset / 4) as usize] = value;
        // The dword at a channel's +8 holds PICB, PIV and CR (byte 3).
        if BUS_MASTER.contains(&offset) && offset & 0xF == 8 && (value >> 24) & CR_RESET != 0 {
            let base = (offset & !0xF) / 4;
            // BDBAR, CIV/LVI, then SR (halted) in the high half of +4, then
            // PICB/PIV/CR: all reset, the reset bit included.
            self.regs[base as usize] = 0;
            self.regs[base as usize + 1] = SR_HALTED << 16;
            self.regs[base as usize + 2] = 0;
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
        let old = self.regs[((offset & (ACI_SIZE - 1)) / 4) as usize];
        self.write32(offset, (old & !(0xFF << shift)) | (u32::from(value) << shift));
    }

    fn link_up(&self) -> bool {
        self.regs[(GLOB_CNT / 4) as usize] & COLD_RESET_OFF != 0
    }
}

xbox_state::fields!(Aci { regs });

#[cfg(test)]
mod tests {
    use super::{Aci, GLOB_CNT, GLOB_STA};

    #[test]
    fn the_codec_is_ready_once_the_cold_reset_is_lifted() {
        let mut aci = Aci::new();
        assert_eq!(aci.read32(GLOB_STA) & 0x100, 0, "in cold reset");
        aci.write32(GLOB_CNT, 2);
        assert_eq!(aci.read32(GLOB_STA) & 0x100, 0x100);
        assert_eq!(aci.read8(0x26) & 0xF, 0xF, "converters and mixer ready");
    }

    #[test]
    fn a_channel_reset_is_immediate() {
        let mut aci = Aci::new();
        aci.write32(0x110, 0x0012_3000); // PCM out: buffer list
        aci.write8(0x11B, 0x02); // CR: reset registers
        assert_eq!(aci.read8(0x11B) & 2, 0, "the reset bit clears itself");
        assert_eq!(aci.read32(0x110), 0, "the registers are reset");
        assert_eq!(aci.read8(0x116) & 1, 1, "halted");
        aci.write8(0x11B, 0x01);
        assert_eq!(aci.read8(0x11B), 0x01, "other bits stay");
    }

    #[test]
    fn registers_read_back_what_was_written() {
        let mut aci = Aci::new();
        aci.write8(0x02, 0x1F);
        aci.write8(0x03, 0x80);
        assert_eq!(aci.read32(0x00) >> 16, 0x801F, "master volume, a 16-bit codec register");
    }
}
