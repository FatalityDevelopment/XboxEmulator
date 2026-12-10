//! PCI configuration space through mechanism #1 (CONFIG_ADDRESS at 0xCF8,
//! CONFIG_DATA at 0xCFC–0xCFF), with the Xbox's devices: the nForce host
//! bridge and MCPX functions on bus 0, the NV2A behind the AGP bridge on
//! bus 1.
//!
//! Each device has a 256-byte configuration space with its IDs and class;
//! base address registers report their size the standard way (writing all
//! ones reads back the size mask). The device IDs follow xemu's MCPX and
//! NV2A models; check them there when a driver cares.
//!
//! Reference: PCI Local Bus Specification 3.0, chapter 6; xboxdevwiki
//! "PCI".

/// NVIDIA's vendor ID.
const NVIDIA: u16 = 0x10DE;

/// The LPC bridge's MCPX control register: writing bit 1 hides the MCPX
/// boot ROM.
pub const LPC_ROM_CONTROL: u8 = 0x80;

/// A device's place on the bus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Address {
    /// Bus number.
    pub bus: u8,
    /// Device number (0–31).
    pub device: u8,
    /// Function number (0–7).
    pub function: u8,
}

/// The LPC bridge (it carries the MCPX ROM control register).
pub const LPC: Address = Address { bus: 0, device: 1, function: 0 };
/// The NV2A, behind the AGP bridge: its BAR0 places its registers.
pub const NV2A: Address = Address { bus: 1, device: 0, function: 0 };

struct Device {
    at: Address,
    config: [u8; 256],
    /// Each BAR's size (0 = not implemented) and whether it is I/O space.
    bars: [(u32, bool); 6],
}

impl Device {
    fn new(at: Address, id: u16, class: u32, bars: [(u32, bool); 6]) -> Self {
        let mut config = [0; 256];
        config[0..2].copy_from_slice(&NVIDIA.to_le_bytes());
        config[2..4].copy_from_slice(&id.to_le_bytes());
        // Class code (bytes 9–11) and revision (byte 8).
        config[8..12].copy_from_slice(&(class << 8).to_le_bytes());
        for (i, (size, io)) in bars.iter().enumerate() {
            if *size != 0 && *io {
                config[0x10 + 4 * i] = 1;
            }
        }
        Self { at, config, bars }
    }
}

/// The configuration mechanism and the devices.
pub struct Pci {
    address: u32,
    devices: Vec<Device>,
}

impl Default for Pci {
    fn default() -> Self {
        Self::new()
    }
}

impl Pci {
    /// The Xbox's devices.
    #[must_use]
    pub fn new() -> Self {
        let a = |bus, device, function| Address { bus, device, function };
        let none = [(0, false); 6];
        let mem =
            |size| [(size, false), (0, false), (0, false), (0, false), (0, false), (0, false)];
        let devices = vec![
            Device::new(a(0, 0, 0), 0x02A5, 0x06_00_00, none), // host bridge
            Device::new(a(0, 1, 0), 0x01B2, 0x06_01_00, none), // LPC bridge
            Device::new(a(0, 1, 1), 0x01B4, 0x0C_05_00, none), // SMBus
            Device::new(a(0, 2, 0), 0x01C2, 0x0C_03_10, mem(0x1000)), // USB 0 (OHCI)
            Device::new(a(0, 3, 0), 0x01C2, 0x0C_03_10, mem(0x1000)), // USB 1
            Device::new(a(0, 4, 0), 0x01C3, 0x02_00_00, mem(0x400)), // NIC
            Device::new(a(0, 5, 0), 0x01B0, 0x04_01_00, mem(0x8_0000)), // APU
            Device::new(a(0, 6, 0), 0x01B1, 0x04_01_00, none), // AC'97
            Device::new(a(0, 8, 0), 0x01B8, 0x06_04_00, none), // PCI bridge
            Device::new(a(0, 9, 0), 0x01BC, 0x01_01_8A, none), // IDE
            Device::new(a(0, 30, 0), 0x01B7, 0x06_04_00, none), // AGP bridge
            Device::new(a(1, 0, 0), 0x02A0, 0x03_00_00, mem(0x100_0000)), // NV2A
        ];
        let mut pci = Self { address: 0, devices };
        // The NV2A's registers start where the kernel expects them; boot
        // code moves them (the MCPX's init table uses 0x0F000000 for a
        // while) by writing BAR0.
        if let Some((d, _)) = pci.find(NV2A) {
            d.config[0x10..0x14].copy_from_slice(&crate::NV2A_BASE.to_le_bytes());
        }
        pci
    }

    fn find(&mut self, at: Address) -> Option<(&mut Device, usize)> {
        self.devices.iter_mut().find(|d| d.at == at).map(|d| (d, 0))
    }

    /// Where a device's memory BAR points (its address bits).
    #[must_use]
    pub fn memory_bar(&self, at: Address, bar: u8) -> u32 {
        let r = 0x10 + 4 * bar;
        u32::from_le_bytes([0, 1, 2, 3].map(|i| self.config(at, r + i))) & !0xF
    }

    fn selected(&mut self) -> Option<(&mut Device, usize)> {
        if self.address & 0x8000_0000 == 0 {
            return None;
        }
        let at = Address {
            bus: (self.address >> 16) as u8,
            device: ((self.address >> 11) & 31) as u8,
            function: ((self.address >> 8) & 7) as u8,
        };
        let reg = (self.address & 0xFC) as usize;
        self.devices.iter_mut().find(|d| d.at == at).map(|d| (d, reg))
    }

    /// Reads a configuration register directly.
    #[must_use]
    pub fn config(&self, at: Address, reg: u8) -> u8 {
        self.devices.iter().find(|d| d.at == at).map_or(0xFF, |d| d.config[usize::from(reg)])
    }

    /// A port read of `width` bytes (1, 2 or 4).
    pub fn read(&mut self, port: u16, width: u32) -> u32 {
        if (0xCF8..0xCFC).contains(&port) {
            return self.address >> (8 * u32::from(port - 0xCF8));
        }
        let offset = usize::from(port & 3);
        match self.selected() {
            Some((d, reg)) => (0..width as usize)
                .fold(0, |v, i| v | (u32::from(d.config[(reg + offset + i) & 0xFF]) << (8 * i))),
            None => u32::MAX >> (32 - 8 * width),
        }
    }

    /// A port write of `width` bytes. Returns the configuration register
    /// written, if a device's was, so the system can react (MCPX ROM hide).
    pub fn write(&mut self, port: u16, value: u32, width: u32) -> Option<(Address, u8, u8)> {
        if port == 0xCF8 && width == 4 {
            self.address = value;
            return None;
        }
        if !(0xCFC..0xD00).contains(&port) {
            return None;
        }
        let offset = usize::from(port & 3);
        let (d, reg) = self.selected()?;
        let mut last = None;
        for i in 0..width as usize {
            let at = (reg + offset + i) & 0xFF;
            let byte = (value >> (8 * i)) as u8;
            match at {
                // IDs, revision and class are read-only.
                0x00..=0x03 | 0x08..=0x0B | 0x0E => {}
                0x10..=0x27 => {
                    let bar = (at - 0x10) / 4;
                    let (size, io) = d.bars[bar];
                    if size == 0 {
                        continue;
                    }
                    let shift = 8 * ((at - 0x10) % 4);
                    let mask = (!(size - 1) >> shift) as u8;
                    let low = if shift == 0 { u8::from(io) } else { 0 };
                    d.config[at] = (byte & mask) | low;
                }
                _ => d.config[at] = byte,
            }
            last = Some((d.at, at as u8, d.config[at]));
        }
        last
    }
}

xbox_state::fields!(Device { config, bars });

/// The address register and each device's configuration space, in place:
/// the devices themselves are fixed.
impl xbox_state::State for Pci {
    fn save(&self, w: &mut xbox_state::Writer) {
        self.address.save(w);
        self.devices.as_slice().save(w);
    }

    fn load(&mut self, r: &mut xbox_state::Reader<'_>) -> Result<(), xbox_state::Error> {
        self.address.load(r)?;
        self.devices.as_mut_slice().load(r)
    }
}

#[cfg(test)]
mod tests {
    use super::Pci;

    #[test]
    fn reads_ids_and_sizes_bars() {
        let mut pci = Pci::new();
        pci.write(0xCF8, 0x8001_0000, 4); // bus 1, device 0: NV2A
        assert_eq!(pci.read(0xCFC, 4), 0x02A0_10DE);
        pci.write(0xCF8, 0x8001_0010, 4);
        pci.write(0xCFC, u32::MAX, 4);
        assert_eq!(pci.read(0xCFC, 4), 0xFF00_0000, "16 MiB");
        pci.write(0xCF8, 0x8000_F800, 4); // device 31: absent
        assert_eq!(pci.read(0xCFC, 2), 0xFFFF);
    }
}
