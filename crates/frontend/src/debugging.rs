//! `xbox run --debug-server`: the console under a Console Debug Protocol
//! server, running until the process is stopped; and `xbox mcp`, the MCP
//! tools as a client of one.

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

/// `xbox mcp`: serves the MCP tools over stdio until the host closes it.
pub(crate) fn mcp(attach: &crate::args::Attach, readonly: bool) -> Result<(), String> {
    let addr = match attach {
        crate::args::Attach::Address(addr) => addr.to_string(),
        crate::args::Attach::PortFile(path) => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
            let port = port_from_json(&text).ok_or_else(|| format!("{path} names no port"))?;
            format!("127.0.0.1:{port}")
        }
    };
    xbox_mcp::run_stdio(&addr, readonly)
}

/// The `port` of a port file (the JSON `xbox run --port-file` writes).
fn port_from_json(text: &str) -> Option<u16> {
    let rest = &text[text.find("\"port\"")? + 6..];
    let rest = rest.trim_start().strip_prefix(':')?.trim_start();
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

#[cfg(test)]
mod tests {
    #[test]
    fn port_files_name_their_port() {
        let text = xbox_debug_server::port_file(4567);
        assert_eq!(super::port_from_json(&text), Some(4567));
        assert_eq!(super::port_from_json("{}"), None);
    }
}
