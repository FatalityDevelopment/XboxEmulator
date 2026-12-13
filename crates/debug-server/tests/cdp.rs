//! The debug server end to end: a gRPC client over TCP driving a console
//! that boots a small real-mode program from flash.

use std::{
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::JoinHandle,
};

use tokio_stream::StreamExt;
use tonic::Code;
use xbox_debug_server::{
    Machine, Session,
    proto::{
        self as cdp, breakpoints_client::BreakpointsClient, cheats_client::CheatsClient,
        code_client::CodeClient, event, execution_client::ExecutionClient,
        media_client::MediaClient, memory_client::MemoryClient, registers_client::RegistersClient,
        search_client::SearchClient, session_client::SessionClient,
        snapshots_client::SnapshotsClient, state_client::StateClient, target_client::TargetClient,
        threads_client::ThreadsClient,
    },
};
use xbox_system::{Machine as Console, Xbox};

const FLASH: usize = 256 << 10;
const CODE: u64 = 0xFFFF_0000;

/// A console counting in AX for ever, under a server on a free port.
struct Running {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Running {
    fn start() -> Self {
        let mut flash = vec![0xF4; FLASH];
        // mov ax, 0; inc ax; inc ax; jmp $-2
        let code = [0xb8, 0x00, 0x00, 0x40, 0x40, 0xeb, 0xfc];
        flash[FLASH - 0x1_0000..][..code.len()].copy_from_slice(&code);
        flash[FLASH - 16..][..2].copy_from_slice(&[0xeb, 0x0e]); // to IP 0
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let flag = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            let machine = Machine::new(Xbox::new(Console::new(64, flash, None)));
            let mut session = Session::start("127.0.0.1:0".parse().unwrap(), machine).unwrap();
            // Start paused at the first instruction.
            session.machine.debugger.pause(&session.machine.xbox);
            tx.send(session.server.local_addr()).unwrap();
            while !flag.load(Ordering::Relaxed) {
                session.tick();
            }
        });
        Self { addr: rx.recv().unwrap(), stop, thread: Some(thread) }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            t.join().unwrap();
        }
    }
}

fn x86(address: u64) -> Option<cdp::Address> {
    Some(cdp::Address { space: "x86".into(), address })
}

#[tokio::test]
async fn a_client_debugs_the_console() {
    let console = Running::start();
    let url = console.url();
    let mut target = TargetClient::connect(url.clone()).await.unwrap();
    let mut execution = ExecutionClient::connect(url.clone()).await.unwrap();
    let mut breakpoints = BreakpointsClient::connect(url.clone()).await.unwrap();
    let mut registers = RegistersClient::connect(url.clone()).await.unwrap();
    let mut memory = MemoryClient::connect(url.clone()).await.unwrap();
    let mut code = CodeClient::connect(url.clone()).await.unwrap();
    let mut session = SessionClient::connect(url.clone()).await.unwrap();
    let mut media = MediaClient::connect(url).await.unwrap();

    let hello = target
        .hello(cdp::HelloRequest { client: "test".into(), protocol_versions: vec!["1.0".into()] })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        (hello.protocol_version.as_str(), hello.emulator_name.as_str()),
        ("1.0", "XboxEmulator")
    );
    let d = target.describe(cdp::DescribeRequest {}).await.unwrap().into_inner();
    assert_eq!(d.cpus[0].id, "x86");
    assert_eq!(
        d.spaces.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
        ["x86", "physical", "ram", "flash", "eeprom"]
    );
    assert!(d.capabilities.iter().any(|c| c == "breakpoints.exec"));

    let status = session.status(cdp::StatusRequest {}).await.unwrap().into_inner();
    assert_eq!(status.state(), cdp::RunState::Paused);
    assert_eq!(status.pause.unwrap().pcs["x86"], 0xFFFF_FFF0, "the reset vector");

    // A breakpoint on the second inc, then run into it.
    let b = breakpoints
        .set(cdp::SetBreakpointRequest {
            breakpoint: Some(cdp::Breakpoint {
                kind: cdp::BreakpointKind::Execute.into(),
                address: x86(CODE + 4),
                enabled: true,
                ..cdp::Breakpoint::default()
            }),
        })
        .await
        .unwrap()
        .into_inner()
        .breakpoint
        .unwrap();
    let mut events = session.events(cdp::EventsRequest { after: 0 }).await.unwrap().into_inner();
    execution.resume(cdp::ResumeRequest {}).await.unwrap();
    let paused = loop {
        let e = events.next().await.unwrap().unwrap();
        if let Some(event::Kind::Paused(p)) = e.kind {
            break p;
        }
    };
    assert_eq!(paused.reason(), cdp::PauseReason::Breakpoint);
    assert_eq!((paused.breakpoint_id, paused.pcs["x86"]), (Some(b.id), CODE + 4));

    let regs = registers
        .read(cdp::ReadRegistersRequest { cpu: "x86".into(), groups: vec!["gpr".into()] })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(regs.values["eax"].u64.map(|v| v & 0xFFFF), Some(1));
    assert!(!regs.values.contains_key("eip"), "only the asked group");

    let step = execution
        .step(cdp::StepRequest { cpu: "x86".into(), kind: cdp::StepKind::Into.into(), count: 1 })
        .await
        .unwrap()
        .into_inner()
        .pause
        .unwrap();
    assert_eq!((step.reason(), step.pcs["x86"]), (cdp::PauseReason::Step, CODE + 5));

    registers
        .write(cdp::WriteRegisterRequest {
            cpu: "x86".into(),
            register: "ebx".into(),
            value: Some(cdp::Value { bytes: Vec::new(), u64: Some(0xBEEF) }),
        })
        .await
        .unwrap();
    let regs = registers.read(cdp::ReadRegistersRequest::default()).await.unwrap().into_inner();
    assert_eq!(regs.values["ebx"].u64, Some(0xBEEF));

    let read = memory
        .read(cdp::ReadMemoryRequest {
            range: Some(cdp::AddressRange { space: "x86".into(), address: CODE, length: 7 }),
            peek: true,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(read.data, [0xb8, 0x00, 0x00, 0x40, 0x40, 0xeb, 0xfc]);
    let written = memory
        .write(cdp::WriteMemoryRequest {
            address: Some(cdp::Address { space: "ram".into(), address: 0x500 }),
            data: vec![9, 8],
        })
        .await
        .unwrap()
        .into_inner()
        .written;
    assert_eq!(written, 2);

    let listing = code
        .disassemble(cdp::DisassembleRequest { address: x86(CODE), count: 4, ..Default::default() })
        .await
        .unwrap()
        .into_inner()
        .instructions;
    let texts: Vec<&str> = listing.iter().map(|i| i.text.as_str()).collect();
    assert_eq!(texts, ["mov ax, 0x0", "inc ax", "inc ax", "jmp 0x3"]);

    // Frames stream even before the display is set up: black, at 640x480.
    let mut frames = media
        .frames(cdp::FramesRequest {
            format: cdp::ImageFormat::Rgba8.into(),
            max_fps: 30,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let first = frames.next().await.unwrap().unwrap();
    assert_eq!((first.screen.as_str(), first.width, first.height), ("tv", 640, 480));
    assert_eq!(first.data.len(), 640 * 480 * 4);
    assert_eq!(&first.data[..4], &[0, 0, 0, 0xFF]);
    drop(frames);

    let shot = media.screenshot(cdp::ScreenshotRequest::default()).await.unwrap_err();
    assert_eq!(shot.code(), Code::FailedPrecondition, "no display mode yet");

    breakpoints.remove(cdp::RemoveBreakpointRequest { id: b.id }).await.unwrap();
    let advanced = execution
        .frame_advance(cdp::FrameAdvanceRequest { count: 1 })
        .await
        .unwrap()
        .into_inner()
        .pause
        .unwrap();
    assert_eq!(advanced.reason(), cdp::PauseReason::FrameAdvance);
    let status = session.status(cdp::StatusRequest {}).await.unwrap().into_inner();
    assert_eq!(status.frame, 1);

    let watch = memory.watch(cdp::WatchMemoryRequest::default()).await.unwrap_err();
    assert_eq!(watch.code(), Code::Unimplemented);
}

#[tokio::test]
async fn searches_cheats_snapshots_and_threads() {
    let console = Running::start();
    let url = console.url();
    let mut target = TargetClient::connect(url.clone()).await.unwrap();
    let mut search = SearchClient::connect(url.clone()).await.unwrap();
    let mut cheats = CheatsClient::connect(url.clone()).await.unwrap();
    let mut snapshots = SnapshotsClient::connect(url.clone()).await.unwrap();
    let mut threads = ThreadsClient::connect(url.clone()).await.unwrap();
    let mut memory = MemoryClient::connect(url.clone()).await.unwrap();
    let mut execution = ExecutionClient::connect(url.clone()).await.unwrap();
    let mut code = CodeClient::connect(url).await.unwrap();

    let d = target.describe(cdp::DescribeRequest {}).await.unwrap().into_inner();
    for c in ["search", "snapshots", "threads", "call-stack", "code.search"] {
        assert!(d.capabilities.iter().any(|x| x == c), "{c}");
    }
    assert_eq!(d.cheat_formats, ["xbox-raw"]);
    let groups: Vec<&str> = d.cpus[0].register_groups.iter().map(|g| g.id.as_str()).collect();
    assert!(groups.contains(&"sse") && groups.contains(&"x87"), "{groups:?}");

    let ram = |address| Some(cdp::Address { space: "ram".into(), address });
    memory
        .write(cdp::WriteMemoryRequest { address: ram(0x2000), data: 1234u32.to_le_bytes().into() })
        .await
        .unwrap();
    let range = cdp::AddressRange { space: "ram".into(), address: 0, length: 0x10000 };
    let started = search
        .start(cdp::StartSearchRequest {
            ranges: vec![range.clone()],
            r#type: cdp::ScanValueType::U32.into(),
            comparison: cdp::ScanComparison::Equal.into(),
            value: Some(cdp::Value { bytes: Vec::new(), u64: Some(1234) }),
            aligned: true,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(started.results, 1);

    // A cheat changes it once a frame.
    let added = cheats
        .add(cdp::AddCheatRequest {
            cheat: Some(cdp::Cheat {
                name: "set".into(),
                format: "xbox-raw".into(),
                code: "20002000 00000063".into(),
                enabled: true,
                ..Default::default()
            }),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(added.errors.is_empty() && added.cheat.is_some());
    let snap = snapshots
        .take(cdp::TakeSnapshotRequest { ranges: vec![range], name: "before".into() })
        .await
        .unwrap()
        .into_inner();
    execution.frame_advance(cdp::FrameAdvanceRequest { count: 1 }).await.unwrap();
    let next = search
        .next(cdp::NextSearchRequest {
            comparison: cdp::ScanComparison::Changed.into(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(next.results, 1);
    let found = search
        .results(cdp::SearchResultsRequest { offset: 0, limit: 10 })
        .await
        .unwrap()
        .into_inner()
        .results;
    assert_eq!(found[0].value.as_ref().unwrap().u64, Some(0x63));
    let diff = snapshots
        .diff(cdp::DiffSnapshotsRequest { from: snap.id, to: String::new(), limit: 10 })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(diff.changes[0].range.as_ref().unwrap().address, 0x2000);

    // Before the kernel there are no threads.
    let listed = threads.list(cdp::ListThreadsRequest::default()).await.unwrap().into_inner();
    assert!(listed.threads.is_empty());

    let found = code
        .search(cdp::CodeSearchRequest {
            range: Some(cdp::AddressRange { space: "x86".into(), address: CODE, length: 7 }),
            pattern: "inc ax".into(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(found.addresses, [CODE + 3, CODE + 4]);

    let assembled = code
        .assemble(cdp::AssembleRequest {
            address: 0x1_0000,
            source: "top: inc eax\njmp top\nbad op".into(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(assembled.data, [0x40, 0xE9, 0xFA, 0xFF, 0xFF, 0xFF]);
    assert_eq!(assembled.errors[0].line, 3);
    assert_eq!(assembled.line_addresses[&2], 0x1_0001);
}

#[tokio::test]
async fn save_states_go_to_slots_files_and_replies() {
    let running = Running::start();
    let url = running.url();
    let mut target = TargetClient::connect(url.clone()).await.unwrap();
    let mut execution = ExecutionClient::connect(url.clone()).await.unwrap();
    let mut registers = RegistersClient::connect(url.clone()).await.unwrap();
    // A whole state is ~65 MiB: past the client's default message limit.
    let mut states = StateClient::connect(url)
        .await
        .unwrap()
        .max_decoding_message_size(xbox_debug_server::MAX_MESSAGE_BYTES)
        .max_encoding_message_size(xbox_debug_server::MAX_MESSAGE_BYTES);
    use cdp::{load_state_request::Source, save_state_request::Target};

    let caps = target.describe(cdp::DescribeRequest {}).await.unwrap().into_inner().capabilities;
    assert!(caps.iter().any(|c| c == "state.save") && caps.iter().any(|c| c == "state.load"));

    let pc = |pause: Option<cdp::PauseInfo>| pause.unwrap().pcs["x86"];
    let step =
        |n: u32| cdp::StepRequest { cpu: "x86".into(), kind: cdp::StepKind::Into.into(), count: n };
    let at = pc(execution.step(step(3)).await.unwrap().into_inner().pause);

    let saved = states
        .save(cdp::SaveStateRequest { target: Some(Target::Slot(1)), with_screenshot: false })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(saved.state.unwrap().slot, Some(1));
    let inline = states
        .save(cdp::SaveStateRequest { target: Some(Target::Inline(true)), with_screenshot: false })
        .await
        .unwrap()
        .into_inner()
        .data;
    assert!(inline.starts_with(xbox_system::STATE_MAGIC));

    let later = pc(execution.step(step(5)).await.unwrap().into_inner().pause);
    assert_ne!(later, at);
    states.load(cdp::LoadStateRequest { source: Some(Source::Slot(1)) }).await.unwrap();
    let regs = registers
        .read(cdp::ReadRegistersRequest { cpu: "x86".into(), groups: vec!["gpr".into()] })
        .await
        .unwrap()
        .into_inner();
    assert!(regs.values.contains_key("eax"));
    let again = pc(execution.step(step(5)).await.unwrap().into_inner().pause);
    assert_eq!(again, later, "from the loaded moment, the same five steps land in the same place");

    // A file, loaded back, then deleted; other files are left alone.
    let dir = std::env::temp_dir().join(format!("xbox-states-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("a.xst");
    let path = file.display().to_string();
    states
        .save(cdp::SaveStateRequest {
            target: Some(Target::Path(path.clone())),
            with_screenshot: false,
        })
        .await
        .unwrap();
    states.load(cdp::LoadStateRequest { source: Some(Source::Path(path.clone())) }).await.unwrap();
    states.load(cdp::LoadStateRequest { source: Some(Source::Data(inline)) }).await.unwrap();
    let other = dir.join("notes.txt");
    std::fs::write(&other, "keep me").unwrap();
    let refused = states
        .delete(cdp::DeleteStateRequest {
            target: Some(cdp::delete_state_request::Target::Path(other.display().to_string())),
        })
        .await
        .unwrap_err();
    assert_eq!(refused.code(), Code::FailedPrecondition);
    states
        .delete(cdp::DeleteStateRequest {
            target: Some(cdp::delete_state_request::Target::Path(path)),
        })
        .await
        .unwrap();
    assert!(!file.exists() && other.exists());
    std::fs::remove_dir_all(&dir).unwrap();

    let listed = states.list(cdp::ListStatesRequest {}).await.unwrap().into_inner().states;
    assert_eq!(listed.iter().map(|s| s.slot).collect::<Vec<_>>(), [Some(1)]);
    let empty =
        states.load(cdp::LoadStateRequest { source: Some(Source::Slot(2)) }).await.unwrap_err();
    assert_eq!(empty.code(), Code::NotFound);
    let garbage = states
        .load(cdp::LoadStateRequest { source: Some(Source::Data(b"nope".to_vec())) })
        .await
        .unwrap_err();
    assert_eq!(garbage.code(), Code::FailedPrecondition);
}
