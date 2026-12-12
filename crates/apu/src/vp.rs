//! The voice processor's front end: the methods drivers send through the
//! PIO window, acting on voice structures in RAM.
//!
//! Voices are 0x80-byte structures at `VPVADDR + handle * 0x80` in system
//! RAM. The methods configure the current voice (`SET_CURRENT_VOICE`),
//! link voices into the 2D, 3D and multipass lists and turn them on, off
//! and pause them. Turning a voice off clears its active bit; after the
//! voice processor's next full frame (a voice ramps down over frames on
//! the hardware), its "done" notifier is written at `FENADDR` and the
//! voice and notify interrupts are raised. (Reporting it sooner races the
//! drivers: DirectSound marks the voice as stopping a few instructions
//! after sending the method, and a report that lands in between finds
//! nothing to clear, after which the driver waits for ever. Within the
//! method it always did; at the very next frame it did whenever a frame
//! fell in that gap.)
//!
//! A stopped voice stays in its list. When the driver has enabled it
//! (FETFORCE1 bit 15), the voice processor tells the front end about an
//! idle voice it finds there as it runs its frames: the front end traps
//! with the internal method SE2FE_IDLE_VOICE (0x8000) and the voice in
//! FEDECMETH/FEDECPARAM, and raises the trap interrupt; the driver takes
//! the voice out of the list and sets the front end running again. One
//! voice is reported per audio frame ([`crate::Apu::frame`]) while the
//! front end runs, and a voice still in a list is reported again at later
//! frames: DirectSound ignores the report while the thread that stopped
//! the voice has not yet woken to its stop report (which can take
//! milliseconds), so a one-time report could be lost, and the thread then
//! waited for ever for it. Voices are not played yet (no frames are
//! processed), so a voice stops only when the driver turns it off, and a
//! release takes effect at once.
//!
//! | Method | Name |
//! |---|---|
//! | 0x120 | SET_ANTECEDENT_VOICE: handle, list in bits 17–16 (0 after the antecedent, 1 2D, 2 3D, 3 multipass) |
//! | 0x124 | VOICE_ON: handle, envelope start states in bits 31–24 |
//! | 0x128 | VOICE_OFF |
//! | 0x12C | VOICE_RELEASE |
//! | 0x140 | VOICE_PAUSE: bit 18 pauses, clear resumes |
//! | 0x2F8 | SET_CURRENT_VOICE |
//! | 0x2FC | VOICE_LOCK |
//! | 0x300–0x3DC | the current voice's configuration (see [`voice_field`]) |
//!
//! Reference: xemu's `hw/xbox/mcpx/apu` for the method numbers, voice
//! layout and notifier format (behaviour only).

/// Marks a voice in the stop queue that was turned off during the current
/// frame (voice handles are 16 bits): reported a frame later.
const STOPPED_THIS_FRAME: u32 = 1 << 31;

/// The APU registers the front end uses.
pub(crate) mod reg {
    /// Interrupt status (write 1 to clear; bit 0 summarises the rest).
    pub(crate) const ISTS: u32 = 0x1000;
    /// Interrupt enable (bit 0 is the master enable).
    pub(crate) const IEN: u32 = 0x1004;
    /// Front-end control: the method mode in bits 7–5 (0 running, 4
    /// halted, 7 trapped) and the trap reason in bits 11–8.
    pub(crate) const FECTL: u32 = 0x1100;
    /// The current voice.
    pub(crate) const FECV: u32 = 0x1110;
    /// The antecedent voice and list.
    pub(crate) const FEAV: u32 = 0x1118;
    /// The notifier area's address in RAM.
    pub(crate) const FENADDR: u32 = 0x115C;
    /// The method and parameter a trap stopped at.
    pub(crate) const FEDECMETH: u32 = 0x1300;
    pub(crate) const FEDECPARAM: u32 = 0x1304;
    /// Bit 15 lets the voice processor report idle voices to the front end.
    pub(crate) const FETFORCE1: u32 = 0x1504;
    /// A RAM address, and the dword the front end writes there when
    /// FEMEMDATA is written: drivers use it to see that the front end has
    /// caught up with them.
    pub(crate) const FEMEMADDR: u32 = 0x1324;
    pub(crate) const FEMEMDATA: u32 = 0x1334;
    /// The voice structures' address in RAM.
    pub(crate) const VPVADDR: u32 = 0x202C;
    /// The top of the 2D, 3D and multipass voice lists (each followed by
    /// its current and next registers).
    pub(crate) const TOP_2D: u32 = 0x2054;
    pub(crate) const TOP_3D: u32 = 0x2060;
    pub(crate) const TOP_MP: u32 = 0x206C;
}

/// Interrupt status bits.
pub mod ists {
    /// Any enabled interrupt is pending.
    pub const GLOBAL: u32 = 1 << 0;
    /// A notifier was written.
    pub const FE_NOTIFY: u32 = 1 << 5;
    /// A voice event (a voice stopped).
    pub const FE_VOICE: u32 = 1 << 6;
    /// The front end trapped.
    pub const FE_TRAP: u32 = 1 << 4;
}

/// A voice structure's size.
const VOICE_SIZE: u32 = 0x80;
/// No voice (list terminator).
const NO_VOICE: u32 = 0xFFFF;

/// Voice structure fields.
mod field {
    pub(super) const PAR_STATE: u32 = 0x54;
    pub(super) const PAR_OFFSET: u32 = 0x58;
    /// The pitch (bits 31–16) and the next voice in its list (15–0).
    pub(super) const TAR_PITCH_LINK: u32 = 0x7C;
}

/// PAR_STATE bits.
mod state {
    pub(super) const PAUSED: u32 = 1 << 18;
    pub(super) const ACTIVE: u32 = 1 << 21;
    /// The filter and amplitude envelopes' states (bits 27–24, 31–28).
    pub(super) const ENVELOPES: u32 = 0xFF00_0000;
    /// Both envelopes in release.
    pub(super) const RELEASE: u32 = 0x6600_0000;
}

/// A notifier's status byte: done.
const NOTIFY_DONE: u8 = 1;

/// The method the voice processor sends the front end for an idle voice.
const SE2FE_IDLE_VOICE: u32 = 0x8000;
/// FECTL's method mode field and its trapped value; the requested trap
/// reason.
const FECTL_MODE: u32 = 0xE0;
const FECTL_TRAPPED: u32 = 0xE0;
const FECTL_REASON: u32 = 0xF00;
const REASON_REQUESTED: u32 = 0xF00;

/// Where a voice configuration method writes in the current voice, and
/// which bits: (field offset, mask).
#[must_use]
pub fn voice_field(method: u32) -> Option<(u32, u32)> {
    Some(match method {
        // CFG_VBIN, CFG_FMT, the envelopes and CFG_MISC: whole words.
        0x300..=0x318 => (method - 0x300, u32::MAX),
        0x31C => (0x1C, 0xFFFF),
        0x360..=0x36C => (method - 0x300, u32::MAX),
        0x374 | 0x378 => (method - 0x300, u32::MAX),
        // The pitch shares its word with the list link.
        0x37C => (field::TAR_PITCH_LINK, 0xFFFF_0000),
        0x3A0 => (0x20, 0x00FF_FFFF),
        0x3A4 => (0x24, 0x00FF_FFFF),
        0x3D8 => (field::PAR_OFFSET, 0x00FF_FFFF),
        0x3DC => (0x5C, 0x00FF_FFFF),
        _ => return None,
    })
}

/// The front end: what it needs of the APU's registers and RAM.
pub(crate) struct FrontEnd<'a> {
    pub(crate) regs: &'a mut [u32],
    pub(crate) ram: &'a mut [u8],
    /// Idle voices waiting to be reported to the front end.
    /// Voices turned off, to be reported at the next frame.
    pub(crate) stopping: &'a mut std::collections::VecDeque<u32>,
}

impl FrontEnd<'_> {
    fn reg(&self, r: u32) -> u32 {
        self.regs[(r / 4) as usize]
    }

    fn set_reg(&mut self, r: u32, v: u32) {
        self.regs[(r / 4) as usize] = v;
    }

    /// A voice's field address in RAM.
    fn at(&self, voice: u32, f: u32) -> usize {
        (self.reg(reg::VPVADDR) + voice * VOICE_SIZE + f) as usize
    }

    fn read(&self, voice: u32, f: u32) -> u32 {
        let at = self.at(voice, f);
        self.ram.get(at..at + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn write(&mut self, voice: u32, f: u32, v: u32) {
        let at = self.at(voice, f);
        if let Some(b) = self.ram.get_mut(at..at + 4) {
            b.copy_from_slice(&v.to_le_bytes());
        }
    }

    fn update(&mut self, voice: u32, f: u32, mask: u32, v: u32) {
        let old = self.read(voice, f);
        self.write(voice, f, (old & !mask) | (v & mask));
    }

    /// Runs a method.
    pub(crate) fn method(&mut self, method: u32, arg: u32) {
        let handle = arg & 0xFFFF;
        match method {
            0x120 => self.set_reg(reg::FEAV, arg),
            0x124 => self.voice_on(handle, arg),
            0x128 => self.voice_off(handle),
            // No envelopes run yet: a release ends the voice at once.
            0x12C => {
                self.update(handle, field::PAR_STATE, state::ENVELOPES, state::RELEASE);
                self.voice_off(handle);
            }
            0x140 => {
                let paused = if arg & (1 << 18) != 0 { state::PAUSED } else { 0 };
                self.update(handle, field::PAR_STATE, state::PAUSED, paused);
            }
            0x2F8 => self.set_reg(reg::FECV, arg),
            _ => {
                if let Some((f, mask)) = voice_field(method) {
                    let voice = self.reg(reg::FECV) & 0xFFFF;
                    self.update(voice, f, mask, arg);
                }
            }
        }
    }

    /// Links a voice into a list and starts it.
    fn voice_on(&mut self, voice: u32, arg: u32) {
        let feav = self.reg(reg::FEAV);
        let antecedent = feav & 0xFFFF;
        let top = match (feav >> 16) & 3 {
            1 => Some(reg::TOP_2D),
            2 => Some(reg::TOP_3D),
            3 => Some(reg::TOP_MP),
            _ => None,
        };
        let next = match top {
            // At the head of its list.
            Some(top) => {
                let old = self.reg(top) & 0xFFFF;
                self.set_reg(top, voice);
                old
            }
            // After the antecedent.
            None if antecedent != NO_VOICE => {
                let old = self.read(antecedent, field::TAR_PITCH_LINK) & 0xFFFF;
                self.update(antecedent, field::TAR_PITCH_LINK, 0xFFFF, voice);
                old
            }
            None => NO_VOICE,
        };
        self.update(voice, field::TAR_PITCH_LINK, 0xFFFF, next);
        self.update(voice, field::PAR_OFFSET, 0x00FF_FFFF, 0);
        let envelopes = arg & state::ENVELOPES;
        self.update(
            voice,
            field::PAR_STATE,
            state::ENVELOPES | state::ACTIVE | state::PAUSED,
            envelopes | state::ACTIVE,
        );
    }

    /// Stops a voice: inactive now (it stays in its list, skipped), the
    /// rest after the next full frame ([`FrontEnd::finish_stops`]).
    fn voice_off(&mut self, voice: u32) {
        self.update(voice, field::PAR_STATE, state::ACTIVE, 0);
        self.stopping.push_back(voice | STOPPED_THIS_FRAME);
    }

    /// The voice processor's frame reports the voices turned off since the
    /// last: each one's notifier done, the voice and notify interrupts
    /// raised.
    pub(crate) fn finish_stops(&mut self) {
        // Voices stopped during the frame that just ended wait for the next.
        let mut later = std::collections::VecDeque::new();
        while let Some(entry) = self.stopping.pop_front() {
            if entry & STOPPED_THIS_FRAME != 0 {
                later.push_back(entry & !STOPPED_THIS_FRAME);
                continue;
            }
            let voice = entry;
            // A streamed voice has two notifiers (buffers A and B); until
            // streams are played, the first is the one that completes.
            let notifier = self.reg(reg::FENADDR) + 16 * (2 + 4 * voice) + 15;
            if let Some(b) = self.ram.get_mut(notifier as usize) {
                *b = NOTIFY_DONE;
            }
            let ists = self.reg(reg::ISTS) | ists::FE_VOICE | ists::FE_NOTIFY;
            self.set_reg(reg::ISTS, ists);
        }
        *self.stopping = later;
    }

    /// The first idle voice in the voice lists: inactive, its stop already
    /// reported.
    fn idle_voice(&self) -> Option<u32> {
        for top in [reg::TOP_2D, reg::TOP_3D, reg::TOP_MP] {
            let mut voice = self.reg(top) & 0xFFFF;
            // A list is at most every voice long (a broken one loops).
            for _ in 0..=0xFFFF {
                if voice == NO_VOICE {
                    break;
                }
                let stopping = self.stopping.iter().any(|&e| e & 0xFFFF == voice);
                if self.read(voice, field::PAR_STATE) & state::ACTIVE == 0 && !stopping {
                    return Some(voice);
                }
                voice = self.read(voice, field::TAR_PITCH_LINK) & 0xFFFF;
            }
        }
        None
    }

    /// Traps the front end on an idle voice, if it is running and the
    /// driver asked for them.
    pub(crate) fn trap_idle_voice(&mut self) {
        let fectl = self.reg(reg::FECTL);
        if fectl & FECTL_MODE != 0 || self.reg(reg::FETFORCE1) & (1 << 15) == 0 {
            return;
        }
        let Some(voice) = self.idle_voice() else { return };
        self.set_reg(reg::FEDECMETH, SE2FE_IDLE_VOICE);
        self.set_reg(reg::FEDECPARAM, voice);
        let fectl = (fectl & !(FECTL_MODE | FECTL_REASON)) | FECTL_TRAPPED | REASON_REQUESTED;
        self.set_reg(reg::FECTL, fectl);
        let ists = self.reg(reg::ISTS) | ists::FE_TRAP;
        self.set_reg(reg::ISTS, ists);
    }
}

#[cfg(test)]
mod tests {
    use super::{FrontEnd, reg};

    const VOICES: u32 = 0x1_0000;
    const NOTIFIERS: u32 = 0x2_0000;

    fn word(ram: &[u8], at: u32) -> u32 {
        let at = at as usize;
        u32::from_le_bytes([ram[at], ram[at + 1], ram[at + 2], ram[at + 3]])
    }

    type Queue = std::collections::VecDeque<u32>;

    fn front_end<'a>(
        regs: &'a mut [u32],
        ram: &'a mut [u8],
        stopping: &'a mut Queue,
    ) -> FrontEnd<'a> {
        FrontEnd { regs, ram, stopping }
    }

    fn setup() -> (Vec<u32>, Vec<u8>) {
        let mut regs = vec![0; 0x2_0000];
        regs[(reg::VPVADDR / 4) as usize] = VOICES;
        regs[(reg::FENADDR / 4) as usize] = NOTIFIERS;
        for top in [reg::TOP_2D, reg::TOP_3D, reg::TOP_MP] {
            regs[(top / 4) as usize] = 0xFFFF;
        }
        (regs, vec![0; 0x4_0000])
    }

    #[test]
    fn configures_links_and_stops_voices() {
        let (mut regs, mut ram) = setup();
        let mut stopping = Queue::new();
        let mut fe = front_end(&mut regs, &mut ram, &mut stopping);
        fe.method(0x2F8, 3); // current voice 3
        fe.method(0x304, 0x5200_E0E6); // CFG_FMT
        fe.method(0x37C, 0x1234_5678); // pitch only
        fe.method(0x120, 0x1_FFFF); // 2D list
        fe.method(0x124, 0x5000_0003); // on; amplitude envelope state 5
        fe.method(0x2F8, 5);
        fe.method(0x120, 0x1_FFFF);
        fe.method(0x124, 5);
        let voice = |v: u32, f: u32| VOICES + v * 0x80 + f;
        assert_eq!(word(&ram, voice(3, 0x04)), 0x5200_E0E6);
        assert_eq!(word(&ram, voice(3, 0x7C)), 0x1234_FFFF, "pitch set; the end of the 2D list");
        assert_eq!(word(&ram, voice(5, 0x7C)) & 0xFFFF, 3, "voice 5 heads the list, then 3");
        assert_eq!(regs[(reg::TOP_2D / 4) as usize], 5);
        assert_eq!(word(&ram, voice(3, 0x54)), 0x5020_0000, "active, envelopes from VOICE_ON");

        let mut stopping = Queue::new();
        let mut fe = front_end(&mut regs, &mut ram, &mut stopping);
        fe.method(0x128, 3);
        let notifier = (NOTIFIERS + 16 * (2 + 4 * 3) + 15) as usize;
        assert_eq!(word(fe.ram, voice(3, 0x54)) & (1 << 21), 0, "inactive");
        assert_eq!(fe.ram[notifier], 0, "not reported during the method");
        fe.finish_stops(); // the frame it was stopped in ends
        assert_eq!(fe.ram[notifier], 0, "nor at the end of the frame it was stopped in");
        fe.finish_stops(); // a full frame later
        assert_eq!(ram[notifier], 1, "its notifier done");
        assert_eq!(regs[(reg::ISTS / 4) as usize] & 0x60, 0x60, "voice and notify interrupts");
    }

    #[test]
    fn pause_and_release() {
        let (mut regs, mut ram) = setup();
        let mut stopping = Queue::new();
        let mut fe = front_end(&mut regs, &mut ram, &mut stopping);
        fe.method(0x120, 0x1_FFFF);
        fe.method(0x124, 7);
        fe.method(0x140, 7 | 1 << 18);
        let state = |ram: &[u8]| word(ram, VOICES + 7 * 0x80 + 0x54);
        assert_ne!(state(fe.ram) & (1 << 18), 0, "paused");
        fe.method(0x140, 7);
        assert_eq!(state(fe.ram) & (1 << 18), 0, "resumed");
        fe.method(0x12C, 7);
        assert_eq!(state(&ram) & (1 << 21), 0, "released at once: no envelopes run yet");
    }

    #[test]
    fn idle_voices_in_a_list_trap_the_front_end_until_taken_out() {
        let (mut regs, mut ram) = setup();
        regs[(reg::FETFORCE1 / 4) as usize] = 1 << 15;
        let mut stopping = Queue::new();
        let mut fe = front_end(&mut regs, &mut ram, &mut stopping);
        for v in [4, 9] {
            fe.method(0x120, 0x1_FFFF); // into the 2D list
            fe.method(0x124, v);
        }
        fe.method(0x128, 9);
        fe.method(0x128, 4);
        fe.trap_idle_voice();
        assert_eq!(fe.reg(reg::FECTL), 0, "not before the stops are reported");
        // A full frame later the stops are reported; the next frame traps
        // on the first idle voice in the list (9 heads it, then 4).
        for _ in 0..2 {
            front_end(&mut regs, &mut ram, &mut stopping).finish_stops();
        }
        front_end(&mut regs, &mut ram, &mut stopping).trap_idle_voice();
        assert_eq!(regs[(reg::FEDECMETH / 4) as usize], 0x8000);
        assert_eq!(regs[(reg::FEDECPARAM / 4) as usize], 9);
        assert_eq!(regs[(reg::FECTL / 4) as usize] & 0xFE0, 0xFE0, "trapped, reason: requested");
        assert_ne!(regs[(reg::ISTS / 4) as usize] & 0x10, 0, "the trap interrupt");
        // Not while the front end is trapped.
        regs[(reg::FEDECPARAM / 4) as usize] = 0;
        front_end(&mut regs, &mut ram, &mut stopping).trap_idle_voice();
        assert_eq!(regs[(reg::FEDECPARAM / 4) as usize], 0);
        // The driver ignored it (left 9 in the list) and runs the front end
        // again: 9 is reported again.
        regs[(reg::FECTL / 4) as usize] = 0;
        front_end(&mut regs, &mut ram, &mut stopping).trap_idle_voice();
        assert_eq!(regs[(reg::FEDECPARAM / 4) as usize], 9, "reported again");
        // The driver takes 9 out of the list: 4 is next.
        regs[(reg::FECTL / 4) as usize] = 0;
        regs[(reg::TOP_2D / 4) as usize] = 4;
        front_end(&mut regs, &mut ram, &mut stopping).trap_idle_voice();
        assert_eq!(regs[(reg::FEDECPARAM / 4) as usize], 4);
        regs[(reg::FECTL / 4) as usize] = 0;
        regs[(reg::TOP_2D / 4) as usize] = 0xFFFF;
        front_end(&mut regs, &mut ram, &mut stopping).trap_idle_voice();
        assert_eq!(regs[(reg::FECTL / 4) as usize], 0, "nothing left");
    }
}
