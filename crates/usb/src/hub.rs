//! A USB hub: the console's own (four ports, on USB0's root port 1, the
//! controller ports on them) and the one inside every controller (three
//! ports, the gamepad on port 1 and the memory unit slots on 2 and 3).
//!
//! The hub answers the hub class requests (its descriptor, port status,
//! port features: power, reset, enable, the change bits) and reports on its
//! status-change endpoint (interrupt IN 1) a bitmap of the ports with a
//! change, bit n for port n; nothing changed is a NAK. A port reset and a
//! port power-up are done at once.
//!
//! Reference: USB 1.1 chapter 11 (the hub class).

use crate::device::{Device, Handshake, Reply, Setup, load_slot, save_slot};

/// The device descriptor: a full-speed hub (class 9). The vendor and
/// product are made up; the kernel's hub driver goes by the class.
pub(crate) const DEVICE: &[u8] =
    &[18, 1, 0x10, 0x01, 9, 0, 0, 8, 0x5E, 0x04, 0x88, 0x02, 0x00, 0x01, 0, 0, 0, 1];

/// The configuration: one interface (class 9) with the status-change
/// endpoint (interrupt IN 1, 1 byte, every 255 ms).
pub(crate) const CONFIGURATION: &[u8] = &[
    9, 2, 25, 0, 1, 1, 0, 0x80, 50, // configuration: bus powered, 100 mA
    9, 4, 0, 0, 1, 9, 0, 0, 0, // interface
    7, 5, 0x81, 3, 1, 0, 255, // endpoint
];

/// Port status bits (wPortStatus); their change bits (wPortChange) are at
/// the same places for connection, enable, suspend, over-current and reset.
mod port {
    pub(super) const CONNECTION: u16 = 1 << 0;
    pub(super) const ENABLE: u16 = 1 << 1;
    pub(super) const SUSPEND: u16 = 1 << 2;
    pub(super) const RESET: u16 = 1 << 4;
    pub(super) const POWER: u16 = 1 << 8;
}

/// Port feature selectors (SET_FEATURE, CLEAR_FEATURE).
mod feature {
    pub(super) const ENABLE: u16 = 1;
    pub(super) const SUSPEND: u16 = 2;
    pub(super) const RESET: u16 = 4;
    pub(super) const POWER: u16 = 8;
    /// C_PORT_CONNECTION; the other change bits follow it.
    pub(super) const C_CONNECTION: u16 = 16;
    pub(super) const C_RESET: u16 = 20;
}

/// A downstream port.
#[derive(Debug, Clone, Default)]
pub(crate) struct Port {
    pub(crate) device: Option<Box<Device>>,
    status: u16,
    change: u16,
}

/// A hub.
#[derive(Debug, Clone)]
pub(crate) struct Hub {
    pub(crate) ports: Vec<Port>,
}

impl Hub {
    /// A hub with `n` ports (at most 7: the status bitmap is a byte).
    pub(crate) fn new(n: usize) -> Self {
        Self { ports: vec![Port::default(); n.min(7)] }
    }

    /// Puts `device` on port `n` (1-based); a powered port sees it plugged
    /// in.
    pub(crate) fn attach(&mut self, n: usize, device: Device) {
        if let Some(p) = self.ports.get_mut(n.wrapping_sub(1)) {
            p.device = Some(Box::new(device));
            if p.status & port::POWER != 0 {
                p.status = (p.status | port::CONNECTION) & !port::ENABLE;
                p.change |= port::CONNECTION;
            }
        }
    }

    /// The hub descriptor: its ports, power ganged, no removable devices.
    fn descriptor(&self) -> Vec<u8> {
        vec![9, 0x29, self.ports.len() as u8, 0x00, 0x00, 50, 100, 0x00, 0xFF]
    }

    /// The device with `address` behind an enabled port.
    pub(crate) fn find(&mut self, address: u8) -> Option<&mut Device> {
        self.ports
            .iter_mut()
            .filter(|p| p.status & port::ENABLE != 0)
            .find_map(|p| p.device.as_mut().and_then(|d| d.find(address)))
    }

    /// The hub was reset: its ports are off.
    pub(crate) fn reset(&mut self) {
        for p in &mut self.ports {
            p.status = 0;
            p.change = 0;
            if let Some(d) = &mut p.device {
                d.reset();
            }
        }
    }

    /// The status-change endpoint.
    pub(crate) fn status_change(&mut self, endpoint: u8) -> Reply {
        if endpoint != 1 {
            return Err(Handshake::Stall);
        }
        let bits = self
            .ports
            .iter()
            .enumerate()
            .filter(|(_, p)| p.change != 0)
            .fold(0u8, |b, (i, _)| b | 1 << (i + 1));
        if bits == 0 { Err(Handshake::Nak) } else { Ok(vec![bits]) }
    }

    /// The hub class requests.
    pub(crate) fn request(&mut self, setup: Setup) -> Reply {
        let n = usize::from(setup.index);
        fn port(hub: &mut Hub, n: usize) -> Result<&mut Port, Handshake> {
            hub.ports.get_mut(n.wrapping_sub(1)).ok_or(Handshake::Stall)
        }
        match (setup.request_type, setup.request) {
            // GET_DESCRIPTOR (the hub descriptor).
            (0xA0, 6) if setup.value >> 8 == 0x29 => Ok(self.descriptor()),
            // GET_STATUS of the hub: powered locally, no over-current.
            (0xA0, 0) => Ok(vec![0; 4]),
            // CLEAR_FEATURE, SET_FEATURE of the hub: nothing to do.
            (0x20, 1 | 3) => Ok(Vec::new()),
            // GET_STATUS of a port.
            (0xA3, 0) => {
                let p = port(self, n)?;
                let [s0, s1] = p.status.to_le_bytes();
                let [c0, c1] = p.change.to_le_bytes();
                Ok(vec![s0, s1, c0, c1])
            }
            // SET_FEATURE of a port.
            (0x23, 3) => {
                let p = port(self, n)?;
                match setup.value {
                    feature::POWER => {
                        if p.status & port::POWER == 0 {
                            p.status |= port::POWER;
                            if p.device.is_some() {
                                p.status |= port::CONNECTION;
                                p.change |= port::CONNECTION;
                            }
                        }
                    }
                    feature::RESET if p.status & port::CONNECTION != 0 => {
                        if let Some(d) = &mut p.device {
                            d.reset();
                        }
                        p.status |= port::ENABLE;
                        p.change |= port::RESET;
                    }
                    feature::SUSPEND => p.status |= port::SUSPEND,
                    _ => {}
                }
                Ok(Vec::new())
            }
            // CLEAR_FEATURE of a port.
            (0x23, 1) => {
                let p = port(self, n)?;
                match setup.value {
                    feature::ENABLE => p.status &= !port::ENABLE,
                    feature::SUSPEND => p.status &= !port::SUSPEND,
                    feature::POWER => p.status &= !(port::POWER | port::CONNECTION | port::ENABLE),
                    f @ feature::C_CONNECTION..=feature::C_RESET => {
                        p.change &= !(1 << (f - feature::C_CONNECTION));
                    }
                    _ => {}
                }
                Ok(Vec::new())
            }
            _ => Err(Handshake::Stall),
        }
    }

    pub(crate) fn save(&self, w: &mut xbox_state::Writer) {
        use xbox_state::State;
        for p in &self.ports {
            (p.status, p.change).save(w);
            save_slot(p.device.as_deref(), w);
        }
    }

    pub(crate) fn load(&mut self, r: &mut xbox_state::Reader<'_>) -> Result<(), xbox_state::Error> {
        use xbox_state::State;
        for p in &mut self.ports {
            let mut bits = (0u16, 0u16);
            bits.load(r)?;
            (p.status, p.change) = bits;
            p.device = load_slot(r)?.map(Box::new);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Hub, port};
    use crate::device::{Device, Function, Handshake, Setup};
    use crate::xid::Pad;

    fn setup(request_type: u8, request: u8, value: u16, index: u16) -> Setup {
        Setup { request_type, request, value, index, length: 4 }
    }

    #[test]
    fn a_powered_port_shows_its_device_and_a_reset_enables_it() {
        let mut hub = Hub::new(3);
        hub.attach(1, Device::new(Function::Pad(Pad::default())));
        assert_eq!(hub.status_change(1), Err(Handshake::Nak), "nothing yet");
        for n in 1..=3 {
            hub.request(setup(0x23, 3, 8, n)).unwrap(); // PORT_POWER
        }
        assert_eq!(hub.status_change(1), Ok(vec![0b10]), "port 1 changed");
        let status = hub.request(setup(0xA3, 0, 0, 1)).unwrap();
        assert_eq!(status, [0x01, 0x01, 0x01, 0x00], "connected, powered; connection changed");
        let empty = hub.request(setup(0xA3, 0, 0, 2)).unwrap();
        assert_eq!(empty, [0x00, 0x01, 0x00, 0x00], "powered, nothing there");
        hub.request(setup(0x23, 1, 16, 1)).unwrap(); // C_PORT_CONNECTION
        hub.request(setup(0x23, 3, 4, 1)).unwrap(); // PORT_RESET
        let status = hub.request(setup(0xA3, 0, 0, 1)).unwrap();
        assert_eq!(u16::from_le_bytes([status[0], status[1]]) & port::ENABLE, port::ENABLE);
        assert_eq!(status[2], 0x10, "reset done");
        assert!(hub.find(0).is_some(), "the pad answers at address 0");
    }
}
