//! Running the console under the debug server: the loop a frontend runs
//! instead of [`Xbox::run`](xbox_system::Xbox::run) when `--debug-server`
//! is given.

use std::{io, net::SocketAddr, time::Duration};

use xbox_system::FRAME_CYCLES;

use crate::{Machine, Server};

/// Slices per frame while a client is active: its requests wait at most
/// this fraction of a frame of emulated time. Each slice costs a trip in
/// and out of the hypervisor and restarts its idle detection: at 64 a
/// client polling a few times a second (Studio's live views) cost a third
/// of the frame rate, at 8 under a tenth.
const SLICES_PER_FRAME: u64 = 8;
/// A client counts as active this long after its last request; without
/// one a whole frame runs in one go.
const ACTIVE_WINDOW: Duration = Duration::from_millis(250);
/// How long a paused console waits for a request before returning.
const PAUSED_WAIT: Duration = Duration::from_millis(20);

/// A debug server and the console it drives.
#[derive(Debug)]
pub struct Session {
    /// The server.
    pub server: Server,
    /// The console and its debugger.
    pub machine: Machine,
}

impl Session {
    /// Starts a server on `addr` over `machine`.
    ///
    /// # Errors
    ///
    /// As [`Server::start`].
    pub fn start(addr: SocketAddr, machine: Machine) -> io::Result<Self> {
        Ok(Self { server: Server::start(addr)?, machine })
    }

    /// Serves requests and runs a slice of emulation: a whole frame while
    /// no client is active, an eighth of one while one is. While paused it
    /// waits a little for requests instead. Call it in a loop.
    pub fn tick(&mut self) {
        self.server.serve(&mut self.machine);
        let m = &mut self.machine;
        if m.debugger.paused().is_some() || m.xbox.powered_off() {
            self.server.serve_waiting(m, PAUSED_WAIT);
            return;
        }
        let slice = if self.server.active(ACTIVE_WINDOW) {
            FRAME_CYCLES / SLICES_PER_FRAME
        } else {
            FRAME_CYCLES
        };
        m.debugger.run(&mut m.xbox, slice);
        crate::input::release_due(m);
        // The cheats run once a frame, as a cheat device's handler does at
        // each vertical blank.
        crate::analysis::run_cheats(m);
    }
}
