//! `xbox run --debug-server`: the console under a Console Debug Protocol
//! server, running until the process is stopped.

use std::net::SocketAddr;

use xbox_debug_server::{Machine, Session, port_file};
use xbox_system::Xbox;

use crate::run::Options;

/// Serves the console on `addr` for ever (or until it cannot start).
pub(crate) fn serve(xbox: Xbox, addr: SocketAddr, o: &Options) -> Result<(), String> {
    let mut machine = Machine::new(xbox);
    machine.disc.clone_from(&o.dvd);
    if o.paused {
        machine.debugger.pause(&machine.xbox);
    }
    let mut session =
        Session::start(addr, machine).map_err(|e| format!("debug server on {addr}: {e}"))?;
    let local = session.server.local_addr();
    if let Some(path) = &o.port_file {
        std::fs::write(path, port_file(local.port()))
            .map_err(|e| format!("writing {path}: {e}"))?;
    }
    eprintln!("debug server listening on {local}");
    loop {
        session.tick();
    }
}
