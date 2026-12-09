//! Everything on the CPU's bus: the physical memory map and the port
//! space.
//!
//! | Range | Contents |
//! |---|---|
//! | `0x0000_0000` | RAM (64 MiB, or 128 on a development kit) |
//! | `0xF000_0000..0xF800_0000` | the NV2A's aperture onto RAM |
//! | `0xFF00_0000..=0xFFFF_FFFF` | flash, mirrored; the MCPX ROM over the last 512 bytes until hidden |
//! | other | devices not modelled yet: reads return 0, writes are dropped, both counted |
//!
//! Ports: PICs 0x20/0xA0, PIT 0x40–0x43, port B 0x61, CMOS 0x70/0x71,
//! POST codes 0x80, PCI 0xCF8–0xCFF.
//!
//! Reference: xboxdevwiki "Memory", "Boot Process".

use xbox_cpu::Bus;

use crate::pci::{LPC, LPC_ROM_CONTROL, Pci};
use crate::pic::Pic;
use crate::pit::Pit;

/// Where the MCPX ROM sits while visible.
pub const MCPX_BASE: u32 = 0xFFFF_FE00;
/// The size of the MCPX boot ROM.
pub const MCPX_SIZE: usize = 512;
/// The start of the flash window.
pub const FLASH_BASE: u32 = 0xFF00_0000;
/// The start of the NV2A's RAM aperture.
pub const APERTURE_BASE: u32 = 0xF000_0000;
const APERTURE_END: u32 = 0xF800_0000;

/// Accesses to things that are not modelled yet.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Unhandled {
    /// Memory reads and writes outside RAM, the aperture and flash.
    pub memory: u64,
    /// Port reads and writes no device claims.
    pub ports: u64,
    /// The first unhandled addresses and ports, for diagnostics.
    pub first: Vec<(bool, u32)>,
}

/// The bus the CPU sees.
pub struct Machine {
    ram: Vec<u8>,
    flash: Vec<u8>,
    mcpx: Option<Vec<u8>>,
    mcpx_visible: bool,
    /// The interrupt controllers.
    pub pic: Pic,
    /// The interval timer.
    pub pit: Pit,
    /// PCI configuration.
    pub pci: Pci,
    cmos: [u8; 128],
    cmos_index: u8,
    port_b: u8,
    /// POST codes written to port 0x80, in order.
    pub post_codes: Vec<u8>,
    /// What was not handled.
    pub unhandled: Unhandled,
    /// The time in PIT ticks, set by the run loop before each instruction.
    pub(crate) pit_now: u64,
    /// A timer was reprogrammed: the run loop recomputes its deadline.
    pub(crate) reschedule: bool,
}

impl Machine {
    /// A machine with `ram_mib` of RAM, a flash image (its size a power of
    /// two) and optionally the MCPX boot ROM.
    #[must_use]
    pub fn new(ram_mib: usize, flash: Vec<u8>, mcpx: Option<Vec<u8>>) -> Self {
        let mut cmos = [0; 128];
        // Status register D: the RTC's RAM is valid.
        cmos[0x0D] = 0x80;
        Self {
            ram: vec![0; ram_mib << 20],
            flash,
            mcpx_visible: mcpx.is_some(),
            mcpx,
            pic: Pic::default(),
            pit: Pit::default(),
            pci: Pci::new(),
            cmos,
            cmos_index: 0,
            port_b: 0,
            post_codes: Vec::new(),
            unhandled: Unhandled::default(),
            pit_now: 0,
            reschedule: false,
        }
    }

    /// RAM.
    #[must_use]
    pub fn ram(&self) -> &[u8] {
        &self.ram
    }

    /// RAM, writable (for loaders and tests).
    pub fn ram_mut(&mut self) -> &mut [u8] {
        &mut self.ram
    }

    /// Whether the MCPX ROM is mapped over the top of flash.
    #[must_use]
    pub fn mcpx_visible(&self) -> bool {
        self.mcpx_visible
    }

    #[cold]
    fn unhandled(&mut self, port: bool, at: u32) {
        if port {
            self.unhandled.ports += 1;
        } else {
            self.unhandled.memory += 1;
        }
        if self.unhandled.first.len() < 64 {
            self.unhandled.first.push((port, at));
        }
    }

    /// A byte outside RAM.
    #[inline(never)]
    fn slow_read8(&mut self, addr: u32) -> u8 {
        if (APERTURE_BASE..APERTURE_END).contains(&addr) && !self.ram.is_empty() {
            return self.ram[(addr - APERTURE_BASE) as usize % self.ram.len()];
        }
        if addr >= FLASH_BASE {
            if self.mcpx_visible && addr >= MCPX_BASE {
                if let Some(rom) = &self.mcpx {
                    return rom.get((addr - MCPX_BASE) as usize).copied().unwrap_or(0xFF);
                }
            }
            if self.flash.is_empty() {
                return 0xFF;
            }
            return self.flash[addr as usize & (self.flash.len() - 1)];
        }
        self.unhandled(false, addr);
        0
    }

    #[inline(never)]
    fn slow_write8(&mut self, addr: u32, v: u8) {
        if (APERTURE_BASE..APERTURE_END).contains(&addr) && !self.ram.is_empty() {
            let n = self.ram.len();
            self.ram[(addr - APERTURE_BASE) as usize % n] = v;
            return;
        }
        // Flash is written through its command protocol; not modelled yet.
        self.unhandled(false, addr);
    }

    fn port_read8(&mut self, port: u16) -> u8 {
        match port {
            0x20 | 0x21 | 0xA0 | 0xA1 => self.pic.read(port),
            0x40..=0x43 => self.pit.read(port, self.pit_now),
            // Port B: the refresh toggle flips every read.
            0x61 => {
                self.port_b ^= 0x10;
                self.port_b
            }
            0x70 => self.cmos_index,
            0x71 => self.cmos[usize::from(self.cmos_index & 0x7F)],
            0xCF8..=0xCFF => self.pci.read(port, 1) as u8,
            _ => {
                self.unhandled(true, u32::from(port));
                0xFF
            }
        }
    }

    fn port_write8(&mut self, port: u16, v: u8) {
        match port {
            0x20 | 0x21 | 0xA0 | 0xA1 => self.pic.write(port, v),
            0x40..=0x43 => {
                self.pit.write(port, v, self.pit_now);
                self.reschedule = true;
            }
            0x61 => self.port_b = (self.port_b & 0xF0) | (v & 0x0F),
            0x70 => self.cmos_index = v,
            0x71 => self.cmos[usize::from(self.cmos_index & 0x7F)] = v,
            0x80 => self.post_codes.push(v),
            0xCF8..=0xCFF => self.pci_write(port, u32::from(v), 1),
            _ => self.unhandled(true, u32::from(port)),
        }
    }

    fn pci_write(&mut self, port: u16, v: u32, width: u32) {
        if let Some((at, reg, value)) = self.pci.write(port, v, width) {
            if at == LPC && reg == LPC_ROM_CONTROL && value & 2 != 0 {
                self.mcpx_visible = false;
            }
        }
    }

    fn ram_slice(&self, addr: u32, n: usize) -> Option<&[u8]> {
        self.ram.get(addr as usize..(addr as usize).checked_add(n)?)
    }
}

impl Bus for Machine {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        match self.ram.get(addr as usize) {
            Some(&b) => b,
            None => self.slow_read8(addr),
        }
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        match self.ram_slice(addr, 2) {
            Some(b) => u16::from_le_bytes([b[0], b[1]]),
            None => {
                u16::from_le_bytes([self.slow_read8(addr), self.slow_read8(addr.wrapping_add(1))])
            }
        }
    }

    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        match self.ram_slice(addr, 4) {
            Some(b) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            None => u32::from_le_bytes(std::array::from_fn(|i| {
                self.slow_read8(addr.wrapping_add(i as u32))
            })),
        }
    }

    #[inline]
    fn write8(&mut self, addr: u32, value: u8) {
        match self.ram.get_mut(addr as usize) {
            Some(b) => *b = value,
            None => self.slow_write8(addr, value),
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, value: u16) {
        for (i, b) in value.to_le_bytes().into_iter().enumerate() {
            self.write8(addr.wrapping_add(i as u32), b);
        }
    }

    #[inline]
    fn write32(&mut self, addr: u32, value: u32) {
        let a = addr as usize;
        match self.ram.get_mut(a..a.wrapping_add(4)) {
            Some(b) if a < usize::MAX - 4 => b.copy_from_slice(&value.to_le_bytes()),
            _ => {
                for (i, b) in value.to_le_bytes().into_iter().enumerate() {
                    self.write8(addr.wrapping_add(i as u32), b);
                }
            }
        }
    }

    fn io_read8(&mut self, port: u16) -> u8 {
        self.port_read8(port)
    }

    fn io_read16(&mut self, port: u16) -> u16 {
        if (0xCFC..0xD00).contains(&port) {
            return self.pci.read(port, 2) as u16;
        }
        u16::from_le_bytes([self.port_read8(port), self.port_read8(port.wrapping_add(1))])
    }

    fn io_read32(&mut self, port: u16) -> u32 {
        if (0xCF8..0xD00).contains(&port) {
            return self.pci.read(port, 4);
        }
        u32::from_le_bytes(std::array::from_fn(|i| self.port_read8(port.wrapping_add(i as u16))))
    }

    fn io_write8(&mut self, port: u16, value: u8) {
        self.port_write8(port, value);
    }

    fn io_write16(&mut self, port: u16, value: u16) {
        if (0xCFC..0xD00).contains(&port) {
            return self.pci_write(port, u32::from(value), 2);
        }
        for (i, b) in value.to_le_bytes().into_iter().enumerate() {
            self.port_write8(port.wrapping_add(i as u16), b);
        }
    }

    fn io_write32(&mut self, port: u16, value: u32) {
        if (0xCF8..0xD00).contains(&port) {
            return self.pci_write(port, value, 4);
        }
        for (i, b) in value.to_le_bytes().into_iter().enumerate() {
            self.port_write8(port.wrapping_add(i as u16), b);
        }
    }

    #[inline]
    fn intr(&mut self) -> bool {
        self.pic.intr()
    }

    fn acknowledge_interrupt(&mut self) -> u8 {
        self.pic.acknowledge()
    }
}
