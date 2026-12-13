//! `xbox run --debug-server`: the console under a Console Debug Protocol
//! server, running until the process is stopped.

use std::net::SocketAddr;

use xbox_debug_server::{GameInfo, Machine, Session, port_file};
use xbox_disc::Disc;
use xbox_system::Xbox;
use xbox_xbe::Xbe;

use crate::run::Options;

/// Starts the debug server on `addr` over the console.
pub(crate) fn start(xbox: Xbox, addr: SocketAddr, o: &Options) -> Result<Session, String> {
    let mut machine = Machine::new(xbox);
    machine.disc.clone_from(&o.dvd);
    machine.game = o.dvd.as_deref().and_then(|path| match game_on(path) {
        Ok(game) => game,
        Err(e) => {
            eprintln!("{path}: no game details: {e}");
            None
        }
    });
    if o.paused {
        machine.debugger.pause(&machine.xbox);
    }
    let session =
        Session::start(addr, machine).map_err(|e| format!("debug server on {addr}: {e}"))?;
    let local = session.server.local_addr();
    if let Some(path) = &o.port_file {
        std::fs::write(path, port_file(local.port()))
            .map_err(|e| format!("writing {path}: {e}"))?;
    }
    eprintln!("debug server listening on {local}");
    Ok(session)
}

/// What the `default.xbe` on the disc image at `path` says about its game
/// (`None` when the disc has none).
fn game_on(path: &str) -> Result<Option<GameInfo>, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut disc = Disc::open(std::io::BufReader::new(file)).map_err(|e| e.to_string())?;
    let Some(entry) = disc.find("default.xbe").map_err(|e| e.to_string())? else {
        return Ok(None);
    };
    let xbe =
        Xbe::new(disc.read_file(&entry).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let cert = xbe.certificate();
    Ok(Some(GameInfo {
        title: cert.title_name.clone(),
        serial: cert.xmid().unwrap_or_else(|| cert.title_id_string()),
        region: cert.region_names().join(", "),
    }))
}

/// Runs the console under the server for ever.
pub(crate) fn serve(mut session: Session) -> ! {
    loop {
        session.tick();
    }
}
