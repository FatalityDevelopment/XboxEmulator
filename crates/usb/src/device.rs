//! A USB device as the host controller sees it: its address, its default
//! control pipe (endpoint 0) and the function behind them (a hub or a
//! gamepad), which answers the class and vendor requests and owns the
//! other endpoints.
//!
//! Control transfers run in three stages: SETUP (8 bytes), data (in the
//! request's direction, `wLength` bytes at most) and status (a zero-length
//! packet the other way). A device-to-host request is answered when its
//! SETUP arrives; a host-to-device one once its data is in, at the status
//! stage. SET_ADDRESS takes effect after its status stage.
//!
//! Reference: USB 1.1 chapter 9 (the standard requests and descriptors).

use crate::hub::Hub;
use crate::xid::Pad;

/// Why a transaction did not complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Handshake {
    /// No data yet: the host tries again later.
    Nak,
    /// The request or endpoint is not supported.
    Stall,
}

/// A SETUP packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Setup {
    pub(crate) request_type: u8,
    pub(crate) request: u8,
    pub(crate) value: u16,
    pub(crate) index: u16,
    pub(crate) length: u16,
}

impl Setup {
    pub(crate) fn parse(b: [u8; 8]) -> Self {
        Self {
            request_type: b[0],
            request: b[1],
            value: u16::from_le_bytes([b[2], b[3]]),
            index: u16::from_le_bytes([b[4], b[5]]),
            length: u16::from_le_bytes([b[6], b[7]]),
        }
    }

    fn bytes(self) -> [u8; 8] {
        let [v0, v1] = self.value.to_le_bytes();
        let [i0, i1] = self.index.to_le_bytes();
        let [l0, l1] = self.length.to_le_bytes();
        [self.request_type, self.request, v0, v1, i0, i1, l0, l1]
    }

    /// Whether data flows to the host.
    fn device_to_host(self) -> bool {
        self.request_type & 0x80 != 0
    }
}

/// A request the function answers: the reply for a device-to-host request
/// (cut to `wLength`), or nothing.
pub(crate) type Reply = Result<Vec<u8>, Handshake>;

/// What a device does.
#[derive(Debug, Clone)]
pub(crate) enum Function {
    /// A hub, with devices on its ports.
    Hub(Hub),
    /// An Xbox gamepad.
    Pad(Pad),
}

impl Function {
    fn device_descriptor(&self) -> &'static [u8] {
        match self {
            Self::Hub(_) => crate::hub::DEVICE,
            Self::Pad(_) => crate::xid::DEVICE,
        }
    }

    fn configuration_descriptor(&self) -> &'static [u8] {
        match self {
            Self::Hub(_) => crate::hub::CONFIGURATION,
            Self::Pad(_) => crate::xid::CONFIGURATION,
        }
    }

    fn request(&mut self, setup: Setup, data: &[u8]) -> Reply {
        match self {
            Self::Hub(h) => h.request(setup),
            Self::Pad(p) => p.request(setup, data),
        }
    }

    fn data_in(&mut self, endpoint: u8) -> Reply {
        match self {
            Self::Hub(h) => h.status_change(endpoint),
            Self::Pad(p) => p.report_in(endpoint),
        }
    }

    fn data_out(&mut self, endpoint: u8, data: &[u8]) -> Result<(), Handshake> {
        match self {
            Self::Hub(_) => Err(Handshake::Stall),
            Self::Pad(p) => p.report_out(endpoint, data),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Hub(h) => h.reset(),
            Self::Pad(p) => p.reset(),
        }
    }
}

/// The control transfer under way on endpoint 0.
#[derive(Debug, Clone, Default)]
struct Control {
    setup: Option<Setup>,
    /// A device-to-host reply and how much of it was sent.
    reply: Vec<u8>,
    sent: usize,
    /// A host-to-device request's data so far.
    data: Vec<u8>,
}

/// A device on a port.
#[derive(Debug, Clone)]
pub(crate) struct Device {
    pub(crate) address: u8,
    /// SET_ADDRESS's address, from its status stage on.
    new_address: Option<u8>,
    configuration: u8,
    control: Control,
    pub(crate) function: Function,
}

impl Device {
    pub(crate) fn new(function: Function) -> Self {
        Self {
            address: 0,
            new_address: None,
            configuration: 0,
            control: Control::default(),
            function,
        }
    }

    /// A bus reset: the default address, unconfigured.
    pub(crate) fn reset(&mut self) {
        self.address = 0;
        self.new_address = None;
        self.configuration = 0;
        self.control = Control::default();
        self.function.reset();
    }

    /// The device with `address`: this one or one behind it (a hub's).
    pub(crate) fn find(&mut self, address: u8) -> Option<&mut Device> {
        if self.address == address {
            return Some(self);
        }
        match &mut self.function {
            Function::Hub(h) => h.find(address),
            Function::Pad(_) => None,
        }
    }

    /// A SETUP packet on endpoint 0.
    pub(crate) fn setup(&mut self, packet: [u8; 8]) -> Result<(), Handshake> {
        let setup = Setup::parse(packet);
        self.control = Control { setup: Some(setup), ..Control::default() };
        if setup.device_to_host() {
            let mut reply = self.request(setup, &[])?;
            reply.truncate(usize::from(setup.length));
            self.control.reply = reply;
        } else if setup.length == 0 {
            self.request(setup, &[])?;
        }
        Ok(())
    }

    /// An IN transaction of at most `max` bytes.
    pub(crate) fn data_in(&mut self, endpoint: u8, max: usize) -> Reply {
        if endpoint != 0 {
            if self.configuration == 0 {
                return Err(Handshake::Stall);
            }
            let mut data = self.function.data_in(endpoint)?;
            data.truncate(max);
            return Ok(data);
        }
        let setup = self.control.setup.ok_or(Handshake::Stall)?;
        if setup.device_to_host() {
            let c = &mut self.control;
            let n = (c.reply.len() - c.sent).min(max);
            let chunk = c.reply[c.sent..c.sent + n].to_vec();
            c.sent += n;
            return Ok(chunk);
        }
        // The status stage of a host-to-device request.
        if setup.length != 0 {
            let data = std::mem::take(&mut self.control.data);
            self.request(setup, &data)?;
        }
        if let Some(address) = self.new_address.take() {
            self.address = address;
        }
        self.control.setup = None;
        Ok(Vec::new())
    }

    /// An OUT transaction.
    pub(crate) fn data_out(&mut self, endpoint: u8, data: &[u8]) -> Result<(), Handshake> {
        if endpoint != 0 {
            if self.configuration == 0 {
                return Err(Handshake::Stall);
            }
            return self.function.data_out(endpoint, data);
        }
        let setup = self.control.setup.ok_or(Handshake::Stall)?;
        if setup.device_to_host() {
            // The status stage of a device-to-host request.
            self.control.setup = None;
        } else {
            self.control.data.extend_from_slice(data);
        }
        Ok(())
    }

    /// The standard requests, then the function's own.
    fn request(&mut self, setup: Setup, data: &[u8]) -> Reply {
        const STANDARD: u8 = 0;
        if setup.request_type >> 5 & 3 != STANDARD {
            return self.function.request(setup, data);
        }
        match (setup.request_type, setup.request) {
            // GET_STATUS (device, interface, endpoint).
            (0x80..=0x82, 0) => Ok(vec![0, 0]),
            // CLEAR_FEATURE, SET_FEATURE.
            (0x00..=0x02, 1 | 3) => Ok(Vec::new()),
            // SET_ADDRESS, after the status stage.
            (0x00, 5) => {
                self.new_address = Some((setup.value & 0x7F) as u8);
                Ok(Vec::new())
            }
            (0x80, 6) => match setup.value >> 8 {
                1 => Ok(self.function.device_descriptor().to_vec()),
                2 => Ok(self.function.configuration_descriptor().to_vec()),
                // String 0: US English; there are no other strings.
                3 if setup.value & 0xFF == 0 => Ok(vec![4, 3, 0x09, 0x04]),
                _ => Err(Handshake::Stall),
            },
            // GET_CONFIGURATION, SET_CONFIGURATION.
            (0x80, 8) => Ok(vec![self.configuration]),
            (0x00, 9) => {
                self.configuration = setup.value as u8;
                Ok(Vec::new())
            }
            // GET_INTERFACE, SET_INTERFACE: one alternate setting.
            (0x81, 10) => Ok(vec![0]),
            (0x01, 11) => Ok(Vec::new()),
            // Class requests to the device go to the function (a hub's
            // GET_DESCRIPTOR for its hub descriptor is a class request).
            _ => self.function.request(setup, data),
        }
    }
}

/// What is on a port, for a save state: what kind of device (none, a
/// gamepad, a hub and its port count), then its state.
pub(crate) fn save_slot(d: Option<&Device>, w: &mut xbox_state::Writer) {
    use xbox_state::State;
    let kind: u8 = match d.map(|d| &d.function) {
        None => 0,
        Some(Function::Pad(_)) => 1,
        Some(Function::Hub(h)) => 2 + h.ports.len() as u8,
    };
    kind.save(w);
    if let Some(d) = d {
        save_device(d, w);
    }
}

/// The device [`save_slot`] saved, if any.
pub(crate) fn load_slot(
    r: &mut xbox_state::Reader<'_>,
) -> Result<Option<Device>, xbox_state::Error> {
    use xbox_state::State;
    let mut kind = 0u8;
    kind.load(r)?;
    let mut d = match kind {
        0 => return Ok(None),
        1 => Device::new(Function::Pad(Pad::default())),
        n @ 3..=9 => Device::new(Function::Hub(Hub::new(usize::from(n - 2)))),
        _ => return Err(xbox_state::Error::invalid(format!("a USB device of kind {kind}"))),
    };
    load_device(&mut d, r)?;
    Ok(Some(d))
}

/// The parts of a device a save state keeps.
fn save_device(d: &Device, w: &mut xbox_state::Writer) {
    use xbox_state::State;
    let c = &d.control;
    (d.address, d.new_address, d.configuration).save(w);
    (c.setup.map(Setup::bytes), c.reply.clone(), c.sent as u64, c.data.clone()).save(w);
    match &d.function {
        Function::Hub(h) => h.save(w),
        Function::Pad(p) => p.save(w),
    }
}

/// Loads what [`save_device`] saved into a device of the same kind.
fn load_device(d: &mut Device, r: &mut xbox_state::Reader<'_>) -> Result<(), xbox_state::Error> {
    use xbox_state::State;
    let mut ids = (0u8, None::<u8>, 0u8);
    ids.load(r)?;
    (d.address, d.new_address, d.configuration) = ids;
    let mut c = (None::<[u8; 8]>, Vec::<u8>::new(), 0u64, Vec::<u8>::new());
    c.load(r)?;
    d.control = Control {
        setup: c.0.map(Setup::parse),
        sent: (c.2 as usize).min(c.1.len()),
        reply: c.1,
        data: c.3,
    };
    match &mut d.function {
        Function::Hub(h) => h.load(r),
        Function::Pad(p) => p.load(r),
    }
}
