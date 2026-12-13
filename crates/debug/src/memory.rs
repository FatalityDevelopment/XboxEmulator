//! Memory spaces a debugger reads and writes, without side effects.
//!
//! | Id | Space |
//! |---|---|
//! | `x86` | the CPU's linear (virtual) addresses, through its page tables |
//! | `physical` | the physical bus: RAM, the NV2A aperture and registers, flash |
//! | `ram` | RAM from 0 |
//! | `flash` | the flash image (read-only) |
//! | `eeprom` | the 256-byte EEPROM (read-only) |
//!
//! Bytes that cannot be read (an unmapped page, a device not modelled or
//! with side effects) are reported as unreadable and read as zero.

use xbox_system::{FLASH_BASE, Xbox};

/// Bytes read, zero where unreadable, and the unreadable runs as
/// (offset, length).
pub type ReadResult = (Vec<u8>, Vec<(u64, u64)>);

/// A space's description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceInfo {
    /// Its id.
    pub id: &'static str,
    /// Its name.
    pub name: &'static str,
    /// A CPU bus (true) or plain memory.
    pub bus: bool,
    /// Whether writes are accepted.
    pub writable: bool,
}

/// The spaces, in the order Describe lists them.
pub const SPACES: [SpaceInfo; 5] = [
    SpaceInfo { id: "x86", name: "CPU (linear)", bus: true, writable: true },
    SpaceInfo { id: "physical", name: "Physical bus", bus: true, writable: true },
    SpaceInfo { id: "ram", name: "RAM", bus: false, writable: true },
    SpaceInfo { id: "flash", name: "Flash", bus: false, writable: false },
    SpaceInfo { id: "eeprom", name: "EEPROM", bus: false, writable: false },
];

/// The size of a space.
#[must_use]
pub fn size(x: &Xbox, space: &str) -> u64 {
    match space {
        "ram" => x.machine.ram().len() as u64,
        "flash" => 0x0100_0000,
        "eeprom" => 256,
        _ => 1 << 32,
    }
}

/// The physical address of a byte of a space, or `None` if unmapped.
fn physical(x: &mut Xbox, space: &str, addr: u64) -> Option<u32> {
    match space {
        "x86" => {
            let linear = u32::try_from(addr).ok()?;
            x.cpu.debug_translate(&mut x.machine, linear)
        }
        "physical" => u32::try_from(addr).ok(),
        "ram" => (addr < x.machine.ram().len() as u64).then_some(addr as u32),
        "flash" => (addr < 0x0100_0000).then(|| FLASH_BASE + addr as u32),
        _ => None,
    }
}

/// Reads `len` bytes at `addr` of `space`; `None` for an unknown space.
///
/// A page at a time: one translation per page, and RAM copied in one go
/// (a search reads tens of megabytes); anything else a byte at a time.
pub fn read(x: &mut Xbox, space: &str, addr: u64, len: usize) -> Option<ReadResult> {
    if !SPACES.iter().any(|s| s.id == space) {
        return None;
    }
    let mut data = vec![0; len];
    let mut holes: Vec<(u64, u64)> = Vec::new();
    let hole = |holes: &mut Vec<(u64, u64)>, offset: u64, n: u64| match holes.last_mut() {
        Some((start, m)) if *start + *m == offset => *m += n,
        _ => holes.push((offset, n)),
    };
    let mut done = 0usize;
    while done < len {
        let at = addr + done as u64;
        // Up to the end of the page (the space's addresses are linear for
        // `x86`, so a page is the unit a translation holds for).
        let n = ((0x1000 - (at & 0xFFF)) as usize).min(len - done);
        let out = &mut data[done..done + n];
        if space == "eeprom" {
            for (i, byte) in out.iter_mut().enumerate() {
                match x.machine.smbus.eeprom().get(at as usize + i) {
                    Some(&v) => *byte = v,
                    None => hole(&mut holes, (done + i) as u64, 1),
                }
            }
        } else {
            match physical(x, space, at) {
                None => hole(&mut holes, done as u64, n as u64),
                Some(p) => {
                    if let Some(ram) = x.machine.peek_ram(p, n as u32) {
                        out.copy_from_slice(ram);
                    } else {
                        for (i, byte) in out.iter_mut().enumerate() {
                            match x.machine.peek(p.wrapping_add(i as u32)) {
                                Some(v) => *byte = v,
                                None => hole(&mut holes, (done + i) as u64, 1),
                            }
                        }
                    }
                }
            }
        }
        done += n;
    }
    Some((data, holes))
}

/// Writes `data` at `addr` of `space`; returns how many bytes were written
/// (read-only spaces and unmapped bytes refuse), or `None` for an unknown
/// space.
pub fn write(x: &mut Xbox, space: &str, addr: u64, data: &[u8]) -> Option<u64> {
    let info = SPACES.iter().find(|s| s.id == space)?;
    if !info.writable {
        return Some(0);
    }
    let mut written = 0;
    for (i, &b) in data.iter().enumerate() {
        if let Some(p) = physical(x, space, addr + i as u64) {
            if x.machine.poke(p, b) {
                written += 1;
            }
        }
    }
    Some(written)
}

/// Reads a byte the CPU would see at a linear address (for disassembly).
pub(crate) fn linear_byte(x: &mut Xbox, linear: u32) -> Option<u8> {
    let p = x.cpu.debug_translate(&mut x.machine, linear)?;
    x.machine.peek(p)
}
