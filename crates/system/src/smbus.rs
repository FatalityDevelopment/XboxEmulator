//! The MCPX's SMBus host controller (AMD-756 style, I/O base 0xC000) and
//! the devices on the bus: the SMC, the EEPROM, the video encoder and the
//! thermometer.
//!
//! | Offset | Register |
//! |---|---|
//! | 0 | status: abort, collision, protocol error, busy, cycle done, timeout (write 1 to clear) |
//! | 2 | control: protocol (bits 2–0), start (bit 3), interrupt enable (bit 4), abort (bit 5) |
//! | 4 | address: device << 1 \| read |
//! | 6 | data (word) |
//! | 8 | command (the device register) |
//!
//! Transactions complete at once. An address no device answers sets the
//! protocol error bit, which is how the kernel finds which video encoder a
//! board has.
//!
//! Device defaults the documentation does not pin down (the SMC's tray and
//! AV pack codes) are marked; check them against xemu's `smbus_xbox_smc`.
//!
//! Reference: xboxdevwiki "SMBus", "PIC" (the SMC), "EEPROM"; the AMD-756
//! SMBus register layout.

/// Status bits.
pub mod status {
    /// The transaction was aborted.
    pub const ABORT: u16 = 1 << 0;
    /// Bus collision.
    pub const COLLISION: u16 = 1 << 1;
    /// No device acknowledged, or a protocol error.
    pub const PROTOCOL_ERROR: u16 = 1 << 2;
    /// A transaction is running.
    pub const BUSY: u16 = 1 << 3;
    /// The host cycle completed.
    pub const DONE: u16 = 1 << 4;
    /// Timeout.
    pub const TIMEOUT: u16 = 1 << 5;
}

/// The SMC's 7-bit address.
pub const SMC: u8 = 0x10;
/// The Conexant video encoder's 7-bit address.
pub const CONEXANT: u8 = 0x45;
/// The ADM1032 thermometer's 7-bit address.
pub const ADM1032: u8 = 0x4C;
/// The EEPROM's 7-bit address.
pub const EEPROM: u8 = 0x54;

/// The SMC's version string, read one character per access.
const SMC_VERSION: &[u8] = b"P01";

/// The boot challenge, SMC registers 0x1C–0x1F. A retail SMC makes up four
/// random bytes at power-on and resets the console unless the boot code
/// answers with their hash in 0x20/0x21 within about 250 ms; only a debug
/// kit's SMC (version "DXB") reads zeros there. A retail boot loader
/// halts on an all-zero challenge, so ours is non-zero: fixed bytes of our
/// own (boots stay reproducible), and the countdown is not modelled, so
/// the answer is stored and not checked. (xboxdevwiki "PIC".)
const SMC_CHALLENGE: [u8; 4] = [0x5A, 0x3C, 0xA7, 0x19];

/// Something the SMC asked the system to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmcRequest {
    /// Reset the console.
    Reset,
    /// Power cycle.
    PowerCycle,
    /// Power off.
    PowerOff,
}

/// The SMC (a PIC16LC): power, reset, LED, fan, tray, AV pack.
#[derive(Debug, Clone)]
struct Smc {
    version_index: usize,
    regs: [u8; 256],
    request: Option<SmcRequest>,
}

impl Smc {
    fn new() -> Self {
        let mut regs = [0; 256];
        // Tray closed, no media; AV pack: composite. Check against xemu.
        regs[0x03] = 0x40;
        regs[0x04] = 0x06;
        regs[0x09] = 40; // CPU temperature, °C
        regs[0x0A] = 35; // board temperature, °C
        regs[0x1C..0x20].copy_from_slice(&SMC_CHALLENGE);
        Self { version_index: 0, regs, request: None }
    }

    fn read(&mut self, cmd: u8) -> u8 {
        match cmd {
            0x01 => {
                let c = SMC_VERSION[self.version_index % SMC_VERSION.len()];
                self.version_index += 1;
                c
            }
            _ => self.regs[usize::from(cmd)],
        }
    }

    fn write(&mut self, cmd: u8, v: u8) {
        match cmd {
            0x01 => self.version_index = 0,
            // The challenge is the SMC's own.
            0x1C..=0x1F => {}
            0x02 => {
                self.request = match v {
                    0x01 => Some(SmcRequest::Reset),
                    0x40 => Some(SmcRequest::PowerCycle),
                    0x80 => Some(SmcRequest::PowerOff),
                    _ => None,
                };
            }
            _ => self.regs[usize::from(cmd)] = v,
        }
    }
}

/// The SMBus controller and its devices.
#[derive(Debug, Clone)]
pub struct SmBus {
    status: u16,
    control: u16,
    address: u8,
    data: u16,
    command: u8,
    smc: Smc,
    eeprom: [u8; 256],
    encoder: [u8; 256],
    thermometer: [u8; 256],
    /// Set when a completed transaction should raise IRQ 11.
    pub(crate) interrupt: bool,
}

impl SmBus {
    /// The bus with an EEPROM image (256 bytes; zeros when absent).
    #[must_use]
    pub fn new(eeprom: Option<&[u8]>) -> Self {
        let mut image = [0; 256];
        if let Some(e) = eeprom {
            let n = e.len().min(256);
            image[..n].copy_from_slice(&e[..n]);
        }
        let mut thermometer = [0; 256];
        thermometer[0x00] = 35; // local
        thermometer[0x01] = 40; // remote (the CPU)
        Self {
            status: 0,
            control: 0,
            address: 0,
            data: 0,
            command: 0,
            smc: Smc::new(),
            eeprom: image,
            encoder: [0; 256],
            thermometer,
            interrupt: false,
        }
    }

    /// The EEPROM's contents.
    #[must_use]
    pub fn eeprom(&self) -> &[u8; 256] {
        &self.eeprom
    }

    /// An SMC register as last written or set (the version register's
    /// current character for 0x01), without the side effects of an SMBus
    /// read: for debuggers.
    #[must_use]
    pub fn smc_register(&self, reg: u8) -> u8 {
        if reg == 0x01 {
            return SMC_VERSION[self.smc.version_index % SMC_VERSION.len()];
        }
        self.smc.regs[usize::from(reg)]
    }

    /// A Conexant video encoder register, for debuggers.
    #[must_use]
    pub fn encoder_register(&self, reg: u8) -> u8 {
        self.encoder[usize::from(reg)]
    }

    /// Takes the SMC's pending power request, if any.
    pub fn take_smc_request(&mut self) -> Option<SmcRequest> {
        self.smc.request.take()
    }

    /// A port read (offset 0–15 from the base).
    #[must_use]
    pub fn read(&self, offset: u16) -> u8 {
        let word = match offset & !1 {
            0 => self.status,
            2 => self.control & 0x1F,
            4 => u16::from(self.address),
            6 => self.data,
            8 => u16::from(self.command),
            _ => 0,
        };
        if offset & 1 == 0 { word as u8 } else { (word >> 8) as u8 }
    }

    /// A port write.
    pub fn write(&mut self, offset: u16, v: u8) {
        match offset {
            0 => self.status &= !u16::from(v),
            1 => self.status &= !(u16::from(v) << 8),
            2 => {
                self.control = u16::from(v);
                if v & 0x08 != 0 {
                    self.transact();
                }
            }
            4 => self.address = v,
            6 => self.data = (self.data & 0xFF00) | u16::from(v),
            7 => self.data = (self.data & 0x00FF) | (u16::from(v) << 8),
            8 => self.command = v,
            _ => {}
        }
    }

    /// Runs the transaction the control register started.
    fn transact(&mut self) {
        let device = self.address >> 1;
        let read = self.address & 1 != 0;
        let protocol = self.control & 7;
        let (cmd, data) = (self.command, self.data);
        if !matches!(device, SMC | CONEXANT | ADM1032 | EEPROM) {
            self.status |= status::PROTOCOL_ERROR;
        } else if read {
            let mut get = |reg: u8| -> u8 {
                match device {
                    SMC => self.smc.read(reg),
                    CONEXANT => self.encoder[usize::from(reg)],
                    ADM1032 => self.thermometer[usize::from(reg)],
                    _ => self.eeprom[usize::from(reg)],
                }
            };
            self.data = match protocol {
                // Word data: low byte at the command, high byte after it.
                3 => u16::from(get(cmd)) | (u16::from(get(cmd.wrapping_add(1))) << 8),
                _ => u16::from(get(cmd)),
            };
        } else {
            let mut put = |reg: u8, v: u8| match device {
                SMC => self.smc.write(reg, v),
                CONEXANT => self.encoder[usize::from(reg)] = v,
                ADM1032 => self.thermometer[usize::from(reg)] = v,
                _ => self.eeprom[usize::from(reg)] = v,
            };
            put(cmd, data as u8);
            if protocol == 3 {
                put(cmd.wrapping_add(1), (data >> 8) as u8);
            }
        }
        self.status |= status::DONE;
        self.interrupt = self.control & 0x10 != 0;
    }
}

/// The registers and the pending request (0 none, then Reset, PowerCycle,
/// PowerOff).
impl xbox_state::State for Smc {
    fn save(&self, w: &mut xbox_state::Writer) {
        (self.version_index, self.regs).save(w);
        let request: u8 = match self.request {
            None => 0,
            Some(SmcRequest::Reset) => 1,
            Some(SmcRequest::PowerCycle) => 2,
            Some(SmcRequest::PowerOff) => 3,
        };
        request.save(w);
    }

    fn load(&mut self, r: &mut xbox_state::Reader<'_>) -> Result<(), xbox_state::Error> {
        self.version_index.load(r)?;
        self.regs.load(r)?;
        let mut request = 0u8;
        request.load(r)?;
        self.request = match request {
            0 => None,
            1 => Some(SmcRequest::Reset),
            2 => Some(SmcRequest::PowerCycle),
            3 => Some(SmcRequest::PowerOff),
            n => return Err(xbox_state::Error::invalid(format!("SMC request {n}"))),
        };
        Ok(())
    }
}
xbox_state::fields!(SmBus {
    status,
    control,
    address,
    data,
    command,
    smc,
    eeprom,
    encoder,
    thermometer,
    interrupt,
});

#[cfg(test)]
mod tests {
    use super::{SMC, SmBus, SmcRequest, status};

    fn transact(bus: &mut SmBus, device: u8, read: bool, cmd: u8, data: u8, protocol: u8) -> u8 {
        bus.write(0, 0xFF);
        bus.write(4, (device << 1) | u8::from(read));
        bus.write(8, cmd);
        bus.write(6, data);
        bus.write(2, 0x08 | protocol);
        bus.read(6)
    }

    #[test]
    fn reads_the_smc_version_and_the_eeprom() {
        let mut e = [0u8; 256];
        e[0x34] = 0xAB;
        let mut bus = SmBus::new(Some(&e));
        let v: Vec<u8> = (0..3).map(|_| transact(&mut bus, SMC, true, 0x01, 0, 2)).collect();
        assert_eq!(v, b"P01");
        assert_eq!(transact(&mut bus, 0x54, true, 0x34, 0, 2), 0xAB);
        assert_eq!(u16::from(bus.read(0)) & status::DONE, status::DONE);
    }

    #[test]
    fn a_retail_smc_sets_a_boot_challenge_and_takes_the_answer() {
        let mut bus = SmBus::new(None);
        let challenge: Vec<u8> =
            (0x1C..0x20).map(|r| transact(&mut bus, SMC, true, r, 0, 2)).collect();
        assert!(challenge.iter().any(|&b| b != 0), "zeros mean a debug kit");
        transact(&mut bus, SMC, false, 0x1C, 0, 2);
        assert_eq!(transact(&mut bus, SMC, true, 0x1C, 0, 2), challenge[0], "read-only");
        transact(&mut bus, SMC, false, 0x20, 0x12, 2);
        transact(&mut bus, SMC, false, 0x21, 0x34, 2);
        assert_eq!(transact(&mut bus, SMC, true, 0x21, 0, 2), 0x34);
        assert_eq!(bus.smc_register(0x21), 0x34, "a debugger's peek");
        assert_eq!(bus.smc_register(0x1C), challenge[0]);
    }

    #[test]
    fn absent_devices_report_a_protocol_error() {
        let mut bus = SmBus::new(None);
        transact(&mut bus, 0x6A, false, 0, 0, 2);
        assert_ne!(u16::from(bus.read(0)) & status::PROTOCOL_ERROR, 0);
    }

    #[test]
    fn the_smc_asks_for_a_reset() {
        let mut bus = SmBus::new(None);
        transact(&mut bus, SMC, false, 0x02, 0x01, 2);
        assert_eq!(bus.take_smc_request(), Some(SmcRequest::Reset));
        assert_eq!(bus.take_smc_request(), None);
    }
}
