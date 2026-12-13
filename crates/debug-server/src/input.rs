//! Controller input: the console's four controller ports, the Xbox
//! controller's controls, and the Input service that holds them.
//!
//! Controls (on device `duke`, the original controller):
//!
//! | Id | Kind | Range |
//! |---|---|---|
//! | `a` `b` `x` `y` `black` `white` | analog buttons | 0–1 (pressure) |
//! | `lt` `rt` | triggers | 0–255 |
//! | `up` `down` `left` `right` `start` `back` `ls` `rs` | buttons | 0–1 |
//! | `lx` `ly` `rx` `ry` | stick axes | −32768–32767, X to the right, Y down (as on screen; the pad reports Y up) |
//!
//! Input set through the service is held until changed or released (or
//! for `frames` frames), on top of the window's keyboard unless
//! `exclusive`. A port with nothing plugged in gets a controller when a
//! client asks for one (SetDevice to `duke`).

use std::collections::HashMap;

use tokio_stream::StreamExt;
use tonic::{Request, Response, Status, Streaming};
use xbox_system::usb::{PadState, analog, buttons};

use crate::Machine;
use crate::cdp::{Cdp, Reply};
use crate::proto::{self as cdp, input_server::Input};

/// The controller's device id.
pub(crate) const DUKE: &str = "duke";
/// An empty port's device id.
const NONE: &str = "none";

/// The digital buttons.
const DIGITAL: [(&str, &str, u8); 8] = [
    ("up", "D-pad up", buttons::UP),
    ("down", "D-pad down", buttons::DOWN),
    ("left", "D-pad left", buttons::LEFT),
    ("right", "D-pad right", buttons::RIGHT),
    ("start", "Start", buttons::START),
    ("back", "Back", buttons::BACK),
    ("ls", "Left stick press", buttons::LEFT_STICK),
    ("rs", "Right stick press", buttons::RIGHT_STICK),
];

/// The analog buttons (pressure 0–1).
const ANALOG: [(&str, &str, usize); 6] = [
    ("a", "A", analog::A),
    ("b", "B", analog::B),
    ("x", "X", analog::X),
    ("y", "Y", analog::Y),
    ("black", "Black", analog::BLACK),
    ("white", "White", analog::WHITE),
];

/// The triggers (0–255).
const TRIGGERS: [(&str, &str, usize); 2] =
    [("lt", "Left trigger", analog::LEFT_TRIGGER), ("rt", "Right trigger", analog::RIGHT_TRIGGER)];

/// The stick axes: id, name, place in [`PadState::sticks`], whether the
/// pad's direction is the screen's opposite (Y).
const AXES: [(&str, &str, usize, bool); 4] = [
    ("lx", "Left stick X", 0, false),
    ("ly", "Left stick Y", 1, true),
    ("rx", "Right stick X", 2, false),
    ("ry", "Right stick Y", 3, true),
];

fn control(id: &str, name: &str, kind: cdp::InputControlKind, max: f64) -> cdp::InputControl {
    cdp::InputControl {
        id: id.into(),
        name: name.into(),
        kind: kind.into(),
        min: 0.0,
        max,
        pressure: false,
    }
}

/// The Xbox controller.
fn duke() -> cdp::InputDevice {
    use cdp::InputControlKind::{Axis, Button, Trigger};
    let controls = ANALOG
        .iter()
        .map(|&(id, name, _)| cdp::InputControl {
            pressure: true,
            ..control(id, name, Button, 1.0)
        })
        .chain(TRIGGERS.iter().map(|&(id, name, _)| control(id, name, Trigger, 255.0)))
        .chain(DIGITAL.iter().map(|&(id, name, _)| control(id, name, Button, 1.0)))
        .chain(AXES.iter().map(|&(id, name, _, _)| cdp::InputControl {
            min: f64::from(i16::MIN),
            ..control(id, name, Axis, f64::from(i16::MAX))
        }))
        .collect();
    cdp::InputDevice { id: DUKE.into(), name: "Xbox Controller".into(), controls }
}

/// The controller ports, as the console has them now.
pub(crate) fn input_ports(m: &Machine) -> Vec<cdp::InputPort> {
    (1..=4)
        .map(|n| cdp::InputPort {
            id: format!("port-{n}"),
            name: format!("Controller port {n}"),
            devices: vec![
                duke(),
                cdp::InputDevice { id: NONE.into(), name: "Nothing".into(), controls: Vec::new() },
            ],
            current_device: if m.xbox.machine.has_pad(n) { DUKE } else { NONE }.into(),
            accessory_slots: Vec::new(),
        })
        .collect()
}

/// A port id's controller port (1–4).
fn port(id: &str) -> Result<usize, Status> {
    id.strip_prefix("port-")
        .and_then(|n| n.parse().ok())
        .filter(|n| (1..=4).contains(n))
        .ok_or_else(|| Status::not_found(format!("no input port {id:?} (port-1 to port-4)")))
}

/// What a client's control values hold.
fn pad_state(controls: &HashMap<String, f64>) -> Result<PadState, Status> {
    let mut s = PadState::default();
    for (id, &v) in controls {
        let id = id.as_str();
        if let Some(&(_, _, bit)) = DIGITAL.iter().find(|d| d.0 == id) {
            if v >= 0.5 {
                s.buttons |= bit;
            }
        } else if let Some(&(_, _, i)) = ANALOG.iter().find(|a| a.0 == id) {
            s.analog[i] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        } else if let Some(&(_, _, i)) = TRIGGERS.iter().find(|t| t.0 == id) {
            s.analog[i] = v.clamp(0.0, 255.0).round() as u8;
        } else if let Some(&(_, _, i, flip)) = AXES.iter().find(|a| a.0 == id) {
            let v = v.clamp(f64::from(i16::MIN), f64::from(i16::MAX)).round() as i32;
            s.sticks[i] = if flip { (-v).clamp(-32768, 32767) as i16 } else { v as i16 };
        } else {
            return Err(Status::invalid_argument(format!("the controller has no control {id:?}")));
        }
    }
    Ok(s)
}

/// Releases what was held for a number of frames, once they have run.
pub(crate) fn release_due(m: &mut Machine) {
    let frames = m.xbox.frames();
    for n in 1..=4 {
        if m.input_releases[n - 1].is_some_and(|at| frames >= at) {
            m.input_releases[n - 1] = None;
            m.xbox.machine.inject_pad(n, None);
        }
    }
}

impl Cdp {
    async fn set_input(&self, request: cdp::SetInputRequest) -> Result<(), Status> {
        if !request.pointers.is_empty() {
            return Err(Status::invalid_argument("the Xbox controller has no pointer"));
        }
        let n = port(&request.port)?;
        let state = pad_state(&request.controls)?;
        let (frames, exclusive) = (request.frames, request.exclusive);
        self.host
            .call(move |m| {
                m.xbox.machine.inject_pad(n, Some((state, exclusive)));
                m.input_releases[n - 1] = (frames > 0).then(|| m.xbox.frames() + u64::from(frames));
            })
            .await
    }
}

#[tonic::async_trait]
impl Input for Cdp {
    async fn set_device(
        &self,
        request: Request<cdp::SetInputDeviceRequest>,
    ) -> Reply<cdp::SetInputDeviceReply> {
        let request = request.into_inner();
        let n = port(&request.port)?;
        match request.device.as_str() {
            DUKE => self.host.call(move |m| m.xbox.machine.plug_pad(n)).await?,
            NONE => return Err(Status::unimplemented("controllers cannot be unplugged yet")),
            other => {
                return Err(Status::not_found(format!("no input device {other:?} ({DUKE})")));
            }
        }
        Ok(Response::new(cdp::SetInputDeviceReply {}))
    }

    async fn set(&self, request: Request<cdp::SetInputRequest>) -> Reply<cdp::SetInputReply> {
        self.set_input(request.into_inner()).await?;
        Ok(Response::new(cdp::SetInputReply {}))
    }

    async fn stream(
        &self,
        request: Request<Streaming<cdp::SetInputRequest>>,
    ) -> Reply<cdp::SetInputReply> {
        let mut states = request.into_inner();
        while let Some(state) = states.next().await {
            self.set_input(state?).await?;
        }
        Ok(Response::new(cdp::SetInputReply {}))
    }

    async fn release(
        &self,
        request: Request<cdp::ReleaseInputRequest>,
    ) -> Reply<cdp::ReleaseInputReply> {
        let id = request.into_inner().port;
        let ports = if id.is_empty() { vec![1, 2, 3, 4] } else { vec![port(&id)?] };
        self.host
            .call(move |m| {
                for n in ports {
                    m.input_releases[n - 1] = None;
                    m.xbox.machine.inject_pad(n, None);
                }
            })
            .await?;
        Ok(Response::new(cdp::ReleaseInputReply {}))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::{pad_state, port};
    use xbox_system::usb::{analog, buttons};

    #[test]
    fn controls_become_the_pads_state() {
        let controls: HashMap<String, f64> = [
            ("a", 1.0),
            ("rt", 200.0),
            ("start", 1.0),
            ("ly", -32768.0), // up on screen
            ("rx", 1000.0),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let s = pad_state(&controls).unwrap();
        assert_eq!(s.buttons, buttons::START);
        assert_eq!(s.analog[analog::A], 255);
        assert_eq!(s.analog[analog::RIGHT_TRIGGER], 200);
        assert_eq!(s.sticks, [0, 32767, 1000, 0], "Y up for the pad");
        let bad: HashMap<String, f64> = [("cross".to_string(), 1.0)].into_iter().collect();
        assert!(pad_state(&bad).is_err());
    }

    #[test]
    fn port_ids() {
        assert_eq!(port("port-1").unwrap(), 1);
        assert!(port("port-5").is_err());
        assert!(port("builtin").is_err());
    }
}
