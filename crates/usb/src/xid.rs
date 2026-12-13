//! The Xbox gamepad, an XID ("Xbox Input Device") on USB: the original
//! controller ("Duke", 045E:0202).
//!
//! Besides the standard requests it answers the XID ones: its XID
//! descriptor (vendor request 6, value 0x4200), its capabilities (vendor
//! request 1), GET_REPORT (class request 1, value 0x0100) and SET_REPORT
//! (class request 9, value 0x0200: the rumble motors). Its interrupt IN
//! endpoint (2) gives the 20-byte input report when it changed since the
//! last one and NAKs otherwise; its interrupt OUT endpoint (2) takes rumble
//! reports.
//!
//! The input report: report id 0, length 20, the digital buttons (bits
//! 0–7: d-pad up, down, left, right, Start, Back, left and right stick
//! presses), a reserved byte, the eight analog buttons as bytes (A, B, X,
//! Y, Black, White, left and right triggers), then the sticks as 16-bit
//! little-endian values (left X, left Y, right X, right Y; X grows right,
//! Y grows up).
//!
//! Reference: xboxdevwiki "Xbox Input Devices".

use crate::device::{Handshake, Reply, Setup};

/// The device descriptor: USB 1.1, the class in the interface, 64-byte
/// control packets, 045E:0202, version 1.00, one configuration.
pub(crate) const DEVICE: &[u8] =
    &[18, 1, 0x10, 0x01, 0, 0, 0, 64, 0x5E, 0x04, 0x02, 0x02, 0x00, 0x01, 0, 0, 0, 1];

/// The configuration: one interface (class 0x58, subclass 0x42) with an
/// interrupt IN endpoint 2 and an interrupt OUT endpoint 2, 32 bytes every
/// 4 ms.
pub(crate) const CONFIGURATION: &[u8] = &[
    9, 2, 32, 0, 1, 1, 0, 0x80, 50, // configuration: bus powered, 100 mA
    9, 4, 0, 0, 2, 0x58, 0x42, 0, 0, // interface
    7, 5, 0x82, 3, 32, 0, 4, // endpoint IN 2
    7, 5, 0x02, 3, 32, 0, 4, // endpoint OUT 2
];

/// The XID descriptor: XID 1.00, a game controller of the Duke kind, a
/// 20-byte input and a 6-byte output report, no alternate products.
const XID: &[u8] = &[
    0x10, 0x42, 0x00, 0x01, 0x01, 0x01, 0x14, 0x06, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
];

/// The input report's size.
const REPORT: usize = 20;

/// The digital buttons ([`PadState::buttons`]).
pub mod buttons {
    /// D-pad up.
    pub const UP: u8 = 1 << 0;
    /// D-pad down.
    pub const DOWN: u8 = 1 << 1;
    /// D-pad left.
    pub const LEFT: u8 = 1 << 2;
    /// D-pad right.
    pub const RIGHT: u8 = 1 << 3;
    /// Start.
    pub const START: u8 = 1 << 4;
    /// Back.
    pub const BACK: u8 = 1 << 5;
    /// Left stick pressed.
    pub const LEFT_STICK: u8 = 1 << 6;
    /// Right stick pressed.
    pub const RIGHT_STICK: u8 = 1 << 7;
}

/// The analog buttons' places in [`PadState::analog`].
pub mod analog {
    /// A.
    pub const A: usize = 0;
    /// B.
    pub const B: usize = 1;
    /// X.
    pub const X: usize = 2;
    /// Y.
    pub const Y: usize = 3;
    /// Black.
    pub const BLACK: usize = 4;
    /// White.
    pub const WHITE: usize = 5;
    /// The left trigger.
    pub const LEFT_TRIGGER: usize = 6;
    /// The right trigger.
    pub const RIGHT_TRIGGER: usize = 7;
}

/// What the player holds: set by the host's input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PadState {
    /// The digital buttons ([`buttons`]).
    pub buttons: u8,
    /// The analog buttons, 0 released to 255 fully pressed ([`analog`]).
    pub analog: [u8; 8],
    /// The sticks: left X, left Y, right X, right Y (X right, Y up).
    pub sticks: [i16; 4],
}

impl PadState {
    /// The input report.
    fn report(&self) -> Vec<u8> {
        let mut r = Vec::with_capacity(REPORT);
        r.extend_from_slice(&[0, REPORT as u8, self.buttons, 0]);
        r.extend_from_slice(&self.analog);
        for s in self.sticks {
            r.extend_from_slice(&s.to_le_bytes());
        }
        r
    }
}

/// A gamepad.
#[derive(Debug, Clone, Default)]
pub(crate) struct Pad {
    /// What the player holds now.
    pub(crate) state: PadState,
    /// What the last input report said (none since a reset).
    reported: Option<PadState>,
    /// The rumble motors' strengths (left, right).
    pub(crate) rumble: [u16; 2],
}

impl Pad {
    pub(crate) fn reset(&mut self) {
        self.reported = None;
        self.rumble = [0; 2];
    }

    /// The XID requests.
    pub(crate) fn request(&mut self, setup: Setup, data: &[u8]) -> Reply {
        match (setup.request_type, setup.request, setup.value) {
            (0xC1, 6, 0x4200) => Ok(XID.to_vec()),
            // GET_CAPABILITIES: every input and output field is there.
            (0xC1, 1, 0x0100) => Ok([[0, REPORT as u8].as_slice(), &[0xFF; REPORT - 2]].concat()),
            (0xC1, 1, 0x0200) => Ok(vec![0, 6, 0xFF, 0xFF, 0xFF, 0xFF]),
            (0xA1, 1, 0x0100) => Ok(self.state.report()),
            (0x21, 9, 0x0200) => {
                self.set_rumble(data);
                Ok(Vec::new())
            }
            _ => Err(Handshake::Stall),
        }
    }

    /// The interrupt IN endpoint: the report when it changed.
    pub(crate) fn report_in(&mut self, endpoint: u8) -> Reply {
        if endpoint != 2 {
            return Err(Handshake::Stall);
        }
        if self.reported == Some(self.state) {
            return Err(Handshake::Nak);
        }
        self.reported = Some(self.state);
        Ok(self.state.report())
    }

    /// The interrupt OUT endpoint: a rumble report.
    pub(crate) fn report_out(&mut self, endpoint: u8, data: &[u8]) -> Result<(), Handshake> {
        if endpoint != 2 {
            return Err(Handshake::Stall);
        }
        self.set_rumble(data);
        Ok(())
    }

    /// A 6-byte output report: id, length, then the left and right motors.
    fn set_rumble(&mut self, data: &[u8]) {
        if let [_, 6, l0, l1, r0, r1, ..] = *data {
            self.rumble = [u16::from_le_bytes([l0, l1]), u16::from_le_bytes([r0, r1])];
        }
    }

    pub(crate) fn save(&self, w: &mut xbox_state::Writer) {
        use xbox_state::State;
        let reported = self.reported.map(|s| (s.buttons, s.analog, s.sticks.map(|v| v as u16)));
        (reported, self.rumble).save(w);
    }

    pub(crate) fn load(&mut self, r: &mut xbox_state::Reader<'_>) -> Result<(), xbox_state::Error> {
        use xbox_state::State;
        let mut v = (None::<(u8, [u8; 8], [u16; 4])>, [0u16; 2]);
        v.load(r)?;
        self.reported = v.0.map(|(buttons, analog, s)| PadState {
            buttons,
            analog,
            sticks: s.map(|v| v as i16),
        });
        self.rumble = v.1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Pad, PadState, analog, buttons};
    use crate::device::{Handshake, Setup};

    #[test]
    fn the_report_lays_out_buttons_and_sticks() {
        let state = PadState {
            buttons: buttons::START | buttons::UP,
            analog: [0; 8],
            sticks: [-32768, 32767, 1, -2],
        };
        let mut pad = Pad { state, ..Pad::default() };
        pad.state.analog[analog::A] = 0xFF;
        pad.state.analog[analog::RIGHT_TRIGGER] = 0x80;
        let r = pad.report_in(2).unwrap();
        assert_eq!(r.len(), 20);
        assert_eq!(&r[..4], &[0, 20, 0x11, 0]);
        assert_eq!(r[4], 0xFF, "A");
        assert_eq!(r[11], 0x80, "right trigger");
        assert_eq!(&r[12..20], &[0x00, 0x80, 0xFF, 0x7F, 0x01, 0x00, 0xFE, 0xFF]);
        assert_eq!(pad.report_in(2), Err(Handshake::Nak), "unchanged: NAK");
        pad.state.buttons = 0;
        assert!(pad.report_in(2).is_ok(), "changed: reported");
    }

    #[test]
    fn xid_requests() {
        let mut pad = Pad::default();
        let req = |t, r, v| Setup { request_type: t, request: r, value: v, index: 0, length: 16 };
        let xid = pad.request(req(0xC1, 6, 0x4200), &[]).unwrap();
        assert_eq!(&xid[..8], &[0x10, 0x42, 0x00, 0x01, 0x01, 0x01, 0x14, 0x06]);
        pad.request(req(0x21, 9, 0x0200), &[0, 6, 0x34, 0x12, 0x78, 0x56]).unwrap();
        assert_eq!(pad.rumble, [0x1234, 0x5678]);
        assert_eq!(pad.request(req(0xC1, 1, 0x0300), &[]), Err(Handshake::Stall));
    }
}
