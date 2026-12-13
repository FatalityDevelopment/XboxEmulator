//! USB for the Xbox emulator: the MCPX's two OHCI host controllers (USB0
//! at `0xFED0_0000`, IRQ 1, four root ports; USB1 at `0xFED0_8000`, IRQ 9,
//! two ports, unused by retail games), the console's own 4-port hub on
//! USB0's root port 1, and the game controller: a hub with the gamepad (an
//! XID) on its port 1.
//!
//! The console's controller ports 1–4 are ports 3, 4, 1 and 2 of the
//! console's hub ([`PLAYER_PORTS`]).
//!
//! Reference: xboxdevwiki "USB", "Xbox Input Devices"; the OpenHCI 1.0a and
//! USB 1.1 specifications.

mod device;
mod hub;
mod ohci;
mod xid;

pub use ohci::{OHCI_SIZE, Ohci};
pub use xid::{PadState, analog, buttons};

/// The console's hub's port for each controller port (player 1 to 4).
pub const PLAYER_PORTS: [usize; 4] = [3, 4, 1, 2];
