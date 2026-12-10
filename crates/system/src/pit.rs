//! The 8254 programmable interval timer in the MCPX, ports 0x40–0x43.
//! Channel 0 drives IRQ 0; the counters are computed from the time when
//! read, never stepped.
//!
//! The Xbox's PIT input clock is 1.125 MHz (not the PC's 1.193182 MHz);
//! check against xemu's MCPX when timing matters.
//!
//! Reference: Intel 8254 datasheet; xboxdevwiki "PIT".

/// The input clock.
pub const PIT_HZ: u64 = 1_125_000;

/// One counter.
#[derive(Debug, Clone, Default)]
struct Channel {
    mode: u8,
    /// 1 LSB, 2 MSB, 3 LSB then MSB.
    access: u8,
    reload: u32,
    /// When the count was loaded, in PIT ticks; `None` before it is.
    loaded_at: Option<u64>,
    /// The next write is the MSB of an LSB-then-MSB pair.
    write_msb: bool,
    read_msb: bool,
    latch: Option<u16>,
    partial: u8,
}

impl Channel {
    fn period(&self) -> u64 {
        if self.reload == 0 { 0x1_0000 } else { u64::from(self.reload) }
    }

    /// The counter now.
    fn count(&self, now: u64) -> u16 {
        let Some(at) = self.loaded_at else { return 0 };
        let elapsed = now.saturating_sub(at);
        let p = self.period();
        match self.mode {
            2 | 3 => (p - elapsed % p) as u16,
            _ => p.saturating_sub(elapsed) as u16,
        }
    }
}

/// The three counters.
#[derive(Debug, Clone, Default)]
pub struct Pit {
    channels: [Channel; 3],
}

impl Pit {
    /// A port read at PIT time `now`.
    pub fn read(&mut self, port: u16, now: u64) -> u8 {
        let Some(c) = self.channels.get_mut(usize::from(port & 3)) else { return 0xFF };
        let value = c.latch.unwrap_or_else(|| c.count(now));
        let (byte, done) = match c.access {
            1 => (value as u8, true),
            2 => ((value >> 8) as u8, true),
            _ => {
                let msb = c.read_msb;
                c.read_msb = !msb;
                (if msb { (value >> 8) as u8 } else { value as u8 }, msb)
            }
        };
        // A latch holds until every byte of it has been read.
        if done {
            c.latch = None;
        }
        byte
    }

    /// A port write at PIT time `now`.
    pub fn write(&mut self, port: u16, v: u8, now: u64) {
        if port & 3 == 3 {
            let n = usize::from(v >> 6);
            let Some(c) = self.channels.get_mut(n) else { return };
            let access = (v >> 4) & 3;
            if access == 0 {
                c.latch = Some(c.count(now));
                return;
            }
            c.access = access;
            c.mode = (v >> 1) & 7;
            if c.mode > 5 {
                c.mode -= 4;
            }
            c.write_msb = false;
            c.read_msb = false;
            c.loaded_at = None;
            return;
        }
        let c = &mut self.channels[usize::from(port & 3)];
        match c.access {
            1 => c.reload = u32::from(v),
            2 => c.reload = u32::from(v) << 8,
            _ => {
                if !c.write_msb {
                    c.partial = v;
                    c.write_msb = true;
                    return;
                }
                c.reload = u32::from(c.partial) | (u32::from(v) << 8);
                c.write_msb = false;
            }
        }
        c.loaded_at = Some(now);
    }

    /// When channel 0 next fires IRQ 0 after `now` (PIT ticks), if it is
    /// running.
    #[must_use]
    pub fn next_irq0(&self, now: u64) -> Option<u64> {
        let c = &self.channels[0];
        let at = c.loaded_at?;
        let p = c.period();
        match c.mode {
            2 | 3 => Some(at + (now.saturating_sub(at) / p + 1) * p),
            0 if now < at + p => Some(at + p),
            _ => None,
        }
    }
}

xbox_state::fields!(Channel {
    mode,
    access,
    reload,
    loaded_at,
    write_msb,
    read_msb,
    latch,
    partial
});
xbox_state::fields!(Pit { channels });

#[cfg(test)]
mod tests {
    use super::Pit;

    #[test]
    fn rate_generator_counts_down_and_fires() {
        let mut pit = Pit::default();
        pit.write(0x43, 0x34, 0); // channel 0, LSB then MSB, mode 2
        pit.write(0x40, 0x10, 0);
        pit.write(0x40, 0x00, 100);
        assert_eq!(pit.next_irq0(100), Some(116));
        pit.write(0x43, 0x00, 105); // latch
        assert_eq!((pit.read(0x40, 109), pit.read(0x40, 109)), (11, 0));
        assert_eq!(pit.next_irq0(116), Some(132));
    }
}
