//! A stand-in for the global processor (GP), the APU's DSP56300, which
//! runs a program the sound library loads; the DSP itself is not
//! emulated yet.
//!
//! DirectSound's GP program takes commands from the CPU through a mailbox
//! in the GP's scratch memory: a scratch page list in RAM (each entry an
//! 8-byte page address and its control word) is at GPSADDR, and the
//! mailbox is at 0x800 in the first page, its command word at 0x810. The
//! CPU fills in a command, sets the word to its kind (2, 3) and polls until
//! the program sets it back to 0. Halo posts commands while it starts and
//! waits for each; unanswered, it never drew a frame. While the GP runs
//! (out of reset in GPRST), the stand-in answers the mailbox at each audio
//! frame as if the command were done. Its effect (setting up effects and
//! mixing) is not carried out: no sound is made yet.
//!
//! The mailbox's place is the program's own convention, seen in Halo's
//! DirectSound (library version 4627 and up), not the hardware's.
//!
//! Reference: xemu's `apu_regs.h` for the register names and offsets.

/// The GP scratch page list's address in RAM (NV_PAPU_GPSADDR).
pub(crate) const GPSADDR: u32 = 0x2040;

/// The GP's reset control (NV_PAPU_GPRST, at 0xFFFC in the GP's block).
pub(crate) const GPRST: u32 = 0x3_FFFC;

/// GPRST: the GP and its DSP core are out of reset.
const RUNNING: u32 = 0b11;

/// The mailbox's command word in the first scratch page.
const COMMAND: usize = 0x810;

/// Answers the GP program's mailbox (see the module docs): its command
/// word goes back to 0. `reg` reads an APU register.
pub(crate) fn answer_mailbox(reg: impl Fn(u32) -> u32, ram: &mut [u8]) {
    if reg(GPRST) & RUNNING != RUNNING {
        return;
    }
    let list = reg(GPSADDR) as usize;
    let Some(entry) = ram.get(list..list + 4) else { return };
    let page = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]) as usize & !0xFFF;
    if page == 0 {
        return;
    }
    if let Some(word) = ram.get_mut(page + COMMAND..page + COMMAND + 4) {
        word.fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::{GPRST, GPSADDR, answer_mailbox};

    fn regs(gprst: u32) -> impl Fn(u32) -> u32 {
        move |r| match r {
            GPRST => gprst,
            GPSADDR => 0x1000,
            _ => 0,
        }
    }

    fn ram() -> Vec<u8> {
        let mut ram = vec![0u8; 0x4000];
        ram[0x1000..0x1004].copy_from_slice(&0x2000u32.to_le_bytes()); // first page
        ram[0x2810..0x2814].copy_from_slice(&2u32.to_le_bytes()); // a command waits
        ram
    }

    #[test]
    fn a_running_gp_answers_its_mailbox() {
        let mut ram = ram();
        answer_mailbox(regs(0b11), &mut ram);
        assert_eq!(&ram[0x2810..0x2814], &[0; 4]);
    }

    #[test]
    fn a_gp_in_reset_answers_nothing() {
        let mut ram = ram();
        answer_mailbox(regs(0b01), &mut ram);
        assert_eq!(&ram[0x2810..0x2814], &2u32.to_le_bytes());
    }
}
