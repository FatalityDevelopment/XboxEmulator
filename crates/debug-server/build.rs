//! Compiles the Console Debug Protocol (`proto/consoledbg/v1/*`, the
//! protocol the sister emulators' debug servers speak) into gRPC servers
//! and clients with protox, a protobuf compiler in Rust, so no `protoc`
//! install is needed. The files are a copy of the protocol repository's;
//! change them there first.

const CDP: [&str; 7] = [
    "consoledbg/v1/common.proto",
    "consoledbg/v1/target.proto",
    "consoledbg/v1/session.proto",
    "consoledbg/v1/debug.proto",
    "consoledbg/v1/media.proto",
    "consoledbg/v1/devices.proto",
    "consoledbg/v1/analysis.proto",
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = "../../proto";
    println!("cargo:rerun-if-changed={root}");
    let files = protox::compile(CDP, [root])?;
    tonic_prost_build::configure().compile_fds(files)?;
    Ok(())
}
