//! An OHCI USB host controller, as the MCPX has two of (USB0 with four
//! root ports, USB1 with two).
//!
//! The driver keeps lists in RAM: endpoint descriptors (EDs, 16 bytes:
//! the device address, endpoint, direction and packet size; the tail and
//! head of its transfer list, with the halted and toggle-carry bits; the
//! next ED) and general transfer descriptors (TDs, 16 bytes: the
//! direction, toggle, error count and completion code; the current buffer
//! pointer, the next TD and the buffer's last byte). Every millisecond the
//! controller, when operational, counts the frame in the HCCA (the
//! driver's 256-byte communication area), then serves the interrupt list
//! the HCCA names for the frame, the control list and the bulk list. A TD
//! is done in one go here (its whole buffer, not packet by packet): its
//! completion code is written and it goes onto the done queue, which is
//! handed to the driver through the HCCA at the end of the frame with the
//! "writeback done head" interrupt. A NAK leaves the TD for a later frame;
//! a STALL or an absent device halts the ED.
//!
//! The root hub's ports show a device as connected; a port reset enables
//! it at once. Port power is not switched (always on). USB0's root port 1
//! has the console's own 4-port hub, which the controller ports are on
//! (the kernel's USB driver insists: a device straight on a root port, or
//! behind any other, is refused).
//!
//! Reference: the OpenHCI 1.0a specification; xboxdevwiki "USB" for the
//! MCPX's root hub descriptors.

use crate::device::{Device, Function, Handshake, load_slot, save_slot};
use crate::hub::Hub;
use crate::xid::{Pad, PadState};

/// The size of a controller's register window.
pub const OHCI_SIZE: u32 = 0x1000;

/// Registers.
mod reg {
    pub(super) const REVISION: u32 = 0x00;
    pub(super) const CONTROL: u32 = 0x04;
    pub(super) const COMMAND_STATUS: u32 = 0x08;
    pub(super) const INTERRUPT_STATUS: u32 = 0x0C;
    pub(super) const INTERRUPT_ENABLE: u32 = 0x10;
    pub(super) const INTERRUPT_DISABLE: u32 = 0x14;
    pub(super) const HCCA: u32 = 0x18;
    pub(super) const PERIOD_CURRENT_ED: u32 = 0x1C;
    pub(super) const CONTROL_HEAD_ED: u32 = 0x20;
    pub(super) const CONTROL_CURRENT_ED: u32 = 0x24;
    pub(super) const BULK_HEAD_ED: u32 = 0x28;
    pub(super) const BULK_CURRENT_ED: u32 = 0x2C;
    pub(super) const DONE_HEAD: u32 = 0x30;
    pub(super) const FM_INTERVAL: u32 = 0x34;
    pub(super) const FM_REMAINING: u32 = 0x38;
    pub(super) const FM_NUMBER: u32 = 0x3C;
    pub(super) const PERIODIC_START: u32 = 0x40;
    pub(super) const LS_THRESHOLD: u32 = 0x44;
    pub(super) const RH_DESCRIPTOR_A: u32 = 0x48;
    pub(super) const RH_DESCRIPTOR_B: u32 = 0x4C;
    pub(super) const RH_STATUS: u32 = 0x50;
    pub(super) const RH_PORT_STATUS: u32 = 0x54;
}

/// HcControl.
mod control {
    pub(super) const PERIODIC: u32 = 1 << 2;
    pub(super) const CONTROL: u32 = 1 << 4;
    pub(super) const BULK: u32 = 1 << 5;
    /// The functional state: reset, resume, operational, suspend.
    pub(super) const STATE: u32 = 3 << 6;
    pub(super) const OPERATIONAL: u32 = 2 << 6;
    pub(super) const SUSPEND: u32 = 3 << 6;
}

/// HcCommandStatus.
mod command {
    pub(super) const RESET: u32 = 1 << 0;
    pub(super) const CONTROL_FILLED: u32 = 1 << 1;
    pub(super) const BULK_FILLED: u32 = 1 << 2;
    pub(super) const OWNERSHIP: u32 = 1 << 3;
}

/// HcInterruptStatus and HcInterruptEnable.
mod int {
    pub(super) const WRITEBACK_DONE: u32 = 1 << 1;
    pub(super) const START_OF_FRAME: u32 = 1 << 2;
    pub(super) const FRAME_OVERFLOW: u32 = 1 << 5;
    pub(super) const ROOT_HUB_CHANGE: u32 = 1 << 6;
    pub(super) const MASTER: u32 = 1 << 31;
}

/// HcRhPortStatus: status bits (read) and what writing them does.
mod port {
    pub(super) const CONNECTED: u32 = 1 << 0;
    pub(super) const ENABLED: u32 = 1 << 1;
    pub(super) const SUSPENDED: u32 = 1 << 2;
    pub(super) const POWERED: u32 = 1 << 8;
    /// Writing: ClearPortEnable, SetPortEnable, SetPortSuspend,
    /// ClearSuspendStatus, SetPortReset, SetPortPower.
    pub(super) const CLEAR_ENABLE: u32 = 1 << 0;
    pub(super) const SET_ENABLE: u32 = 1 << 1;
    pub(super) const SET_SUSPEND: u32 = 1 << 2;
    pub(super) const CLEAR_SUSPEND: u32 = 1 << 3;
    pub(super) const SET_RESET: u32 = 1 << 4;
    pub(super) const SET_POWER: u32 = 1 << 8;
    /// The change bits (write 1 to clear): connection, enable, suspend,
    /// over-current, reset.
    pub(super) const CONNECT_CHANGE: u32 = 1 << 16;
    pub(super) const SUSPEND_CHANGE: u32 = 1 << 18;
    pub(super) const RESET_CHANGE: u32 = 1 << 20;
    pub(super) const CHANGES: u32 = 0x1F << 16;
}

/// TD completion codes.
mod cc {
    pub(super) const NO_ERROR: u32 = 0;
    pub(super) const STALL: u32 = 4;
    pub(super) const NOT_RESPONDING: u32 = 5;
    pub(super) const DATA_UNDERRUN: u32 = 9;
}

/// The HCCA's frame number and done head.
const HCCA_FRAME: u32 = 0x80;
const HCCA_DONE: u32 = 0x84;

/// HcFmInterval after reset: 12000 bit times a frame, less one.
const FRAME_INTERVAL: u32 = 0x2EDF;

/// At most this many EDs in a list and TDs per ED a frame (a broken list
/// must not hang the emulator).
const MOST: usize = 256;

/// A root port.
#[derive(Debug, Clone, Default)]
struct RootPort {
    device: Option<Device>,
    status: u32,
}

/// An OHCI controller.
#[derive(Debug, Clone)]
pub struct Ohci {
    control: u32,
    command: u32,
    status: u32,
    enable: u32,
    hcca: u32,
    control_head: u32,
    control_current: u32,
    bulk_head: u32,
    bulk_current: u32,
    fm_interval: u32,
    fm_number: u32,
    periodic_start: u32,
    ls_threshold: u32,
    rh_descriptor_a: u32,
    rh_descriptor_b: u32,
    /// The done queue not yet handed to the driver.
    done: u32,
    ports: Vec<RootPort>,
}

/// What became of a TD.
enum Outcome {
    /// Done (in the done queue).
    Retired,
    /// The device NAKed: tried again later.
    Nak,
}

/// Reads a dword of RAM (0 outside it).
fn rd(ram: &[u8], at: u32) -> u32 {
    let a = at as usize;
    ram.get(a..a + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Writes a dword of RAM (nothing outside it).
fn wr(ram: &mut [u8], at: u32, v: u32) {
    let a = at as usize;
    if let Some(b) = ram.get_mut(a..a + 4) {
        b.copy_from_slice(&v.to_le_bytes());
    }
}

impl Ohci {
    /// A controller after reset with `ports` root ports, its root hub
    /// described by `rh_descriptor_a` (as the hardware reports it).
    #[must_use]
    pub fn new(ports: usize, rh_descriptor_a: u32) -> Self {
        Self {
            control: 0,
            command: 0,
            status: 0,
            enable: 0,
            hcca: 0,
            control_head: 0,
            control_current: 0,
            bulk_head: 0,
            bulk_current: 0,
            fm_interval: FRAME_INTERVAL,
            fm_number: 0,
            periodic_start: 0,
            ls_threshold: 0x628,
            rh_descriptor_a,
            rh_descriptor_b: 0,
            done: 0,
            ports: vec![RootPort::default(); ports],
        }
    }

    /// The MCPX's USB0: four root ports, power not switched, no
    /// over-current protection, the console's hub on port 1.
    #[must_use]
    pub fn usb0() -> Self {
        let mut usb = Self::new(4, 0x0100_1204);
        let p = &mut usb.ports[0];
        p.device = Some(Device::new(Function::Hub(Hub::new(4))));
        p.status = port::CONNECTED | port::POWERED | port::CONNECT_CHANGE;
        usb
    }

    /// The MCPX's USB1: two root ports.
    #[must_use]
    pub fn usb1() -> Self {
        Self::new(2, 0x0100_0202)
    }

    /// The console's hub (on root port 1).
    fn console_hub(&mut self) -> Option<&mut Hub> {
        match &mut self.ports.first_mut()?.device.as_mut()?.function {
            Function::Hub(h) => Some(h),
            Function::Pad(_) => None,
        }
    }

    /// Plugs a controller (its hub with a gamepad on hub port 1) into port
    /// `n` (1-based) of the console's hub; the driver sees a connection.
    pub fn plug_pad(&mut self, n: usize) {
        let mut controller = Hub::new(3);
        controller.attach(1, Device::new(Function::Pad(Pad::default())));
        if let Some(hub) = self.console_hub() {
            hub.attach(n, Device::new(Function::Hub(controller)));
        }
    }

    /// Whether port `n` (1-based) of the console's hub has a controller.
    #[must_use]
    pub fn has_pad(&self, n: usize) -> bool {
        self.pad_at(n).is_some()
    }

    /// Sets what the player holds on the controller in port `n` of the
    /// console's hub.
    pub fn set_pad(&mut self, n: usize, state: PadState) {
        if let Some(pad) = self.pad_at_mut(n) {
            pad.state = state;
        }
    }

    /// The rumble motors (left, right) of the controller in port `n` of the
    /// console's hub.
    #[must_use]
    pub fn rumble(&self, n: usize) -> [u16; 2] {
        self.pad_at(n).map_or([0; 2], |p| p.rumble)
    }

    fn pad_at(&self, n: usize) -> Option<&Pad> {
        let Function::Hub(console) = &self.ports.first()?.device.as_ref()?.function else {
            return None;
        };
        let controller = console.ports.get(n.wrapping_sub(1))?.device.as_ref()?;
        let Function::Hub(controller) = &controller.function else { return None };
        match &controller.ports.first()?.device.as_ref()?.function {
            Function::Pad(p) => Some(p),
            Function::Hub(_) => None,
        }
    }

    fn pad_at_mut(&mut self, n: usize) -> Option<&mut Pad> {
        let console = self.console_hub()?;
        let controller = console.ports.get_mut(n.wrapping_sub(1))?.device.as_mut()?;
        let Function::Hub(controller) = &mut controller.function else { return None };
        match &mut controller.ports.first_mut()?.device.as_mut()?.function {
            Function::Pad(p) => Some(p),
            Function::Hub(_) => None,
        }
    }

    /// Whether the interrupt line is asserted.
    #[must_use]
    pub fn irq(&self) -> bool {
        self.enable & int::MASTER != 0 && self.status & self.enable & !int::MASTER != 0
    }

    /// Whether the controller runs frames.
    #[must_use]
    pub fn operational(&self) -> bool {
        self.control & control::STATE == control::OPERATIONAL
    }

    /// A register read at `offset`.
    #[must_use]
    pub fn read32(&self, offset: u32) -> u32 {
        match offset & (OHCI_SIZE - 1) & !3 {
            reg::REVISION => 0x10,
            reg::CONTROL => self.control,
            reg::COMMAND_STATUS => self.command,
            reg::INTERRUPT_STATUS => self.status,
            reg::INTERRUPT_ENABLE | reg::INTERRUPT_DISABLE => self.enable,
            reg::HCCA => self.hcca,
            reg::PERIOD_CURRENT_ED => 0,
            reg::CONTROL_HEAD_ED => self.control_head,
            reg::CONTROL_CURRENT_ED => self.control_current,
            reg::BULK_HEAD_ED => self.bulk_head,
            reg::BULK_CURRENT_ED => self.bulk_current,
            reg::DONE_HEAD => self.done,
            reg::FM_INTERVAL => self.fm_interval,
            // Mid-frame, with the toggle bit of the interval.
            reg::FM_REMAINING => ((self.fm_interval & 0x3FFF) / 2) | (self.fm_interval & 1 << 31),
            reg::FM_NUMBER => self.fm_number,
            reg::PERIODIC_START => self.periodic_start,
            reg::LS_THRESHOLD => self.ls_threshold,
            reg::RH_DESCRIPTOR_A => self.rh_descriptor_a,
            reg::RH_DESCRIPTOR_B => self.rh_descriptor_b,
            reg::RH_STATUS => 0,
            o if o >= reg::RH_PORT_STATUS => {
                let i = ((o - reg::RH_PORT_STATUS) / 4) as usize;
                self.ports.get(i).map_or(0, |p| p.status)
            }
            _ => 0,
        }
    }

    /// A register write at `offset`.
    pub fn write32(&mut self, offset: u32, v: u32) {
        match offset & (OHCI_SIZE - 1) & !3 {
            reg::CONTROL => self.control = v,
            reg::COMMAND_STATUS => {
                if v & command::RESET != 0 {
                    self.reset();
                }
                self.command |=
                    v & (command::CONTROL_FILLED | command::BULK_FILLED | command::OWNERSHIP);
            }
            reg::INTERRUPT_STATUS => self.status &= !v,
            reg::INTERRUPT_ENABLE => self.enable |= v,
            reg::INTERRUPT_DISABLE => self.enable &= !v,
            reg::HCCA => self.hcca = v & !0xFF,
            reg::CONTROL_HEAD_ED => self.control_head = v & !0xF,
            reg::CONTROL_CURRENT_ED => self.control_current = v & !0xF,
            reg::BULK_HEAD_ED => self.bulk_head = v & !0xF,
            reg::BULK_CURRENT_ED => self.bulk_current = v & !0xF,
            reg::FM_INTERVAL => self.fm_interval = v,
            reg::PERIODIC_START => self.periodic_start = v & 0x3FFF,
            reg::LS_THRESHOLD => self.ls_threshold = v & 0xFFF,
            reg::RH_DESCRIPTOR_B => self.rh_descriptor_b = v,
            o if o >= reg::RH_PORT_STATUS => {
                let i = ((o - reg::RH_PORT_STATUS) / 4) as usize;
                self.write_port(i, v);
            }
            _ => {}
        }
    }

    /// A software reset: the registers as after power-up, the state
    /// suspended; ports keep their devices, which see a bus reset.
    fn reset(&mut self) {
        let ports = std::mem::take(&mut self.ports);
        *self = Self { ports, ..Self::new(0, self.rh_descriptor_a) };
        self.control = control::SUSPEND;
        for p in &mut self.ports {
            p.status = port::POWERED;
            if let Some(d) = &mut p.device {
                d.reset();
                p.status |= port::CONNECTED | port::CONNECT_CHANGE;
            }
        }
    }

    fn write_port(&mut self, i: usize, v: u32) {
        let Some(p) = self.ports.get_mut(i) else { return };
        let connected = p.status & port::CONNECTED != 0;
        if v & port::CLEAR_ENABLE != 0 {
            p.status &= !port::ENABLED;
        }
        if v & port::SET_ENABLE != 0 && connected {
            p.status |= port::ENABLED;
        }
        if v & port::SET_SUSPEND != 0 && connected {
            p.status |= port::SUSPENDED;
        }
        if v & port::CLEAR_SUSPEND != 0 && p.status & port::SUSPENDED != 0 {
            p.status = (p.status & !port::SUSPENDED) | port::SUSPEND_CHANGE;
        }
        if v & port::SET_RESET != 0 && connected {
            if let Some(d) = &mut p.device {
                d.reset();
            }
            p.status |= port::ENABLED | port::RESET_CHANGE;
        }
        if v & port::SET_POWER != 0 {
            p.status |= port::POWERED;
        }
        p.status &= !(v & port::CHANGES);
        if p.status & port::CHANGES != 0 {
            self.status |= int::ROOT_HUB_CHANGE;
        }
    }

    /// The device at `address` behind an enabled root port.
    fn find(&mut self, address: u8) -> Option<&mut Device> {
        self.ports
            .iter_mut()
            .filter(|p| p.status & port::ENABLED != 0)
            .find_map(|p| p.device.as_mut().and_then(|d| d.find(address)))
    }

    /// Runs a frame (a millisecond), if the controller is operational.
    pub fn frame(&mut self, ram: &mut [u8]) {
        if !self.operational() {
            return;
        }
        let previous = self.fm_number;
        self.fm_number = (self.fm_number + 1) & 0xFFFF;
        wr(ram, self.hcca + HCCA_FRAME, self.fm_number);
        self.status |= int::START_OF_FRAME;
        if (previous ^ self.fm_number) & 0x8000 != 0 {
            self.status |= int::FRAME_OVERFLOW;
        }
        if self.control & control::PERIODIC != 0 {
            let head = rd(ram, self.hcca + 4 * (self.fm_number & 31));
            self.serve(head, true, ram);
        }
        if self.control & control::CONTROL != 0
            && self.command & command::CONTROL_FILLED != 0
            && !self.serve(self.control_head, false, ram)
        {
            self.command &= !command::CONTROL_FILLED;
        }
        if self.control & control::BULK != 0
            && self.command & command::BULK_FILLED != 0
            && !self.serve(self.bulk_head, false, ram)
        {
            self.command &= !command::BULK_FILLED;
        }
        if self.done != 0 && self.status & int::WRITEBACK_DONE == 0 {
            let others = self.status & self.enable & !(int::WRITEBACK_DONE | int::MASTER) != 0;
            wr(ram, self.hcca + HCCA_DONE, self.done | u32::from(others));
            self.done = 0;
            self.status |= int::WRITEBACK_DONE;
        }
    }

    /// Serves a list of EDs from `head`: every TD each ED has (one for the
    /// periodic list), until one NAKs. Whether TDs are left.
    fn serve(&mut self, head: u32, periodic: bool, ram: &mut [u8]) -> bool {
        let mut left = false;
        let mut ed = head & !0xF;
        for _ in 0..MOST {
            if ed == 0 {
                break;
            }
            let (flags, tail, next) =
                (rd(ram, ed), rd(ram, ed + 4) & !0xF, rd(ram, ed + 12) & !0xF);
            const SKIP: u32 = 1 << 14;
            if flags & SKIP == 0 {
                for _ in 0..if periodic { 1 } else { MOST } {
                    let head_p = rd(ram, ed + 8);
                    let td = head_p & !0xF;
                    if head_p & 1 != 0 || td == tail {
                        break;
                    }
                    if let Outcome::Nak = self.transfer(ed, td, ram) {
                        left = true;
                        break;
                    }
                }
                let head_p = rd(ram, ed + 8);
                left |= head_p & 1 == 0 && head_p & !0xF != tail;
            }
            ed = next;
        }
        left
    }

    /// Does TD `td` of ED `ed`.
    fn transfer(&mut self, ed: u32, td: u32, ram: &mut [u8]) -> Outcome {
        let flags = rd(ram, ed);
        let address = (flags & 0x7F) as u8;
        let endpoint = ((flags >> 7) & 0xF) as u8;
        let td_flags = rd(ram, td);
        let (cbp, next, be) = (rd(ram, td + 4), rd(ram, td + 8) & !0xF, rd(ram, td + 12));
        let direction = match (flags >> 11) & 3 {
            d @ (1 | 2) => d,
            _ => (td_flags >> 19) & 3,
        };
        let len = buffer_len(cbp, be);
        let addr_of = |k: u32| buffer_at(cbp, be, k);
        let result: Result<u32, Handshake> = match self.find(address) {
            None => Err(Handshake::Stall),
            Some(device) => match direction {
                0 => {
                    let mut packet = [0u8; 8];
                    for (k, b) in packet.iter_mut().enumerate() {
                        *b = ram.get(addr_of(k as u32) as usize).copied().unwrap_or(0);
                    }
                    device.setup(packet).map(|()| len)
                }
                1 => {
                    let data: Vec<u8> = (0..len)
                        .map(|k| ram.get(addr_of(k) as usize).copied().unwrap_or(0))
                        .collect();
                    device.data_out(endpoint, &data).map(|()| len)
                }
                _ => device.data_in(endpoint, len as usize).map(|data| {
                    for (k, &b) in data.iter().enumerate() {
                        if let Some(r) = ram.get_mut(addr_of(k as u32) as usize) {
                            *r = b;
                        }
                    }
                    data.len() as u32
                }),
            },
        };
        let absent = self.find(address).is_none();
        let head_p = rd(ram, ed + 8);
        let toggle = if td_flags & 1 << 25 != 0 { (td_flags >> 24) & 1 } else { (head_p >> 1) & 1 };
        let (code, new_toggle, new_cbp) = match result {
            Err(Handshake::Nak) => return Outcome::Nak,
            Err(Handshake::Stall) if absent => (cc::NOT_RESPONDING, toggle, cbp),
            Err(Handshake::Stall) => (cc::STALL, toggle, cbp),
            Ok(n) if n < len => {
                const ROUNDING: u32 = 1 << 18;
                let code = if td_flags & ROUNDING != 0 { cc::NO_ERROR } else { cc::DATA_UNDERRUN };
                (code, toggle ^ 1, addr_of(n))
            }
            Ok(_) => (cc::NO_ERROR, toggle ^ 1, 0),
        };
        // Retire the TD: its code and toggle, its buffer pointer, onto the
        // done queue; the ED moves on (halted on an error).
        let td_flags =
            (td_flags & !(0xF << 28 | 3 << 26 | 3 << 24)) | code << 28 | (2 | new_toggle) << 24;
        wr(ram, td, td_flags);
        wr(ram, td + 4, new_cbp);
        wr(ram, td + 8, self.done);
        self.done = td;
        let halted = u32::from(code != cc::NO_ERROR);
        wr(ram, ed + 8, next | new_toggle << 1 | halted);
        Outcome::Retired
    }

    /// Saves the registers, the ports and the devices on them.
    pub fn save(&self, w: &mut xbox_state::Writer) {
        use xbox_state::State;
        (self.control, self.command, self.status, self.enable).save(w);
        self.hcca.save(w);
        (self.control_head, self.control_current, self.bulk_head, self.bulk_current).save(w);
        (self.fm_interval, self.fm_number, self.periodic_start, self.ls_threshold).save(w);
        (self.rh_descriptor_b, self.done).save(w);
        for p in &self.ports {
            p.status.save(w);
            save_slot(p.device.as_ref(), w);
        }
    }

    /// Loads what [`Ohci::save`] saved, the devices on the ports with it.
    ///
    /// # Errors
    ///
    /// When the state does not hold a controller's.
    pub fn load(&mut self, r: &mut xbox_state::Reader<'_>) -> Result<(), xbox_state::Error> {
        use xbox_state::State;
        let mut a = (0u32, 0u32, 0u32, 0u32);
        a.load(r)?;
        (self.control, self.command, self.status, self.enable) = a;
        self.hcca.load(r)?;
        let mut b = (0u32, 0u32, 0u32, 0u32);
        b.load(r)?;
        (self.control_head, self.control_current, self.bulk_head, self.bulk_current) = b;
        let mut c = (0u32, 0u32, 0u32, 0u32);
        c.load(r)?;
        (self.fm_interval, self.fm_number, self.periodic_start, self.ls_threshold) = c;
        let mut d = (0u32, 0u32);
        d.load(r)?;
        (self.rh_descriptor_b, self.done) = d;
        for p in &mut self.ports {
            p.status.load(r)?;
            p.device = load_slot(r)?;
        }
        Ok(())
    }
}

/// A TD buffer's length: from `cbp` to `be` inclusive, crossing at most one
/// page (0 for no buffer).
fn buffer_len(cbp: u32, be: u32) -> u32 {
    if cbp == 0 {
        0
    } else if (cbp ^ be) & !0xFFF == 0 {
        be.wrapping_sub(cbp).wrapping_add(1)
    } else {
        (0x1000 - (cbp & 0xFFF)) + (be & 0xFFF) + 1
    }
}

/// The address of byte `k` of a TD buffer: on `cbp`'s page, then on
/// `be`'s.
fn buffer_at(cbp: u32, be: u32, k: u32) -> u32 {
    let first = 0x1000 - (cbp & 0xFFF);
    if (cbp ^ be) & !0xFFF == 0 || k < first {
        cbp.wrapping_add(k)
    } else {
        (be & !0xFFF) + (k - first)
    }
}
