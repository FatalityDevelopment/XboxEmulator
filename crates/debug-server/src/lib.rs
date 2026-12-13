//! The Xbox emulator's debug server: the Console Debug Protocol (CDP v1,
//! gRPC) over the debugger engine (`xbox-debug`), as the sister emulators
//! serve it.
//!
//! The gRPC handlers run on a runtime thread of their own; the console
//! lives on the emulation thread. A handler queues a job and awaits its
//! result, which the emulation thread runs between slices of emulation
//! ([`Session::tick`]). Served: Target, Session, Execution, Breakpoints,
//! Memory, Registers, Code, Media, Input, State, Search, Snapshots, Cheats,
//! Threads, Symbols, Modules and Trace; methods for features not here yet (watchpoints, the
//! assembler, audio) answer UNIMPLEMENTED, and services not served
//! (Storage and the rest) do too.

mod analysis;
mod cdp;
mod input;
mod program;
mod server;
mod session;
mod states;

/// The generated protocol types, servers and clients.
#[allow(missing_docs, unreachable_pub, clippy::all, clippy::pedantic)]
pub mod proto {
    tonic::include_proto!("consoledbg.v1");
}

pub use server::{GameInfo, MAX_MESSAGE_BYTES, Machine, Server};
pub use session::Session;

/// The port file a debugger reads to find the server: its port, the
/// process and what it speaks.
#[must_use]
pub fn port_file(port: u16) -> String {
    format!(
        "{{\"port\":{port},\"pid\":{},\"protocol\":\"1.0\",\"emulator\":\"XboxEmulator\",\"services\":[\"consoledbg.v1\"]}}\n",
        std::process::id()
    )
}
