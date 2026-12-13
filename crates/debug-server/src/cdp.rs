//! The Console Debug Protocol services over the debugger engine.

use std::{pin::Pin, sync::Arc, sync::atomic::Ordering};

use tokio_stream::wrappers::errors::BroadcastStreamRecvError;
use tokio_stream::{Stream, StreamExt, wrappers::BroadcastStream};
use tonic::{Request, Response, Status};
use xbox_debug::{self as debug, CPU, Event, Flow, Kind, Pause, PauseReason};

use crate::proto::{
    cheats_server::CheatsServer, modules_server::ModulesServer, search_server::SearchServer,
    snapshots_server::SnapshotsServer, symbols_server::SymbolsServer,
    threads_server::ThreadsServer, trace_server::TraceServer,
};
use xbox_system::FRAME_CYCLES;

use crate::{
    MAX_MESSAGE_BYTES, Machine,
    proto::{
        self as cdp,
        breakpoints_server::{Breakpoints, BreakpointsServer},
        code_server::{Code, CodeServer},
        event,
        execution_server::{Execution, ExecutionServer},
        input_server::InputServer,
        media_server::{Media, MediaServer},
        memory_server::{Memory, MemoryServer},
        registers_server::{Registers, RegistersServer},
        session_server::{Session, SessionServer},
        state_server::StateServer,
        target_server::{Target, TargetServer},
    },
    server::{Host, Picture, Shared},
};

/// The protocol version this server speaks.
const VERSION: &str = "1.0";

/// The services served, for `Hello`.
const SERVICES: [&str; 17] = [
    "consoledbg.v1.Target",
    "consoledbg.v1.Session",
    "consoledbg.v1.Execution",
    "consoledbg.v1.Breakpoints",
    "consoledbg.v1.Memory",
    "consoledbg.v1.Registers",
    "consoledbg.v1.Code",
    "consoledbg.v1.Media",
    "consoledbg.v1.Input",
    "consoledbg.v1.State",
    "consoledbg.v1.Search",
    "consoledbg.v1.Snapshots",
    "consoledbg.v1.Cheats",
    "consoledbg.v1.Threads",
    "consoledbg.v1.Symbols",
    "consoledbg.v1.Modules",
    "consoledbg.v1.Trace",
];

/// Optional features implemented (the protocol's capability names).
const CAPABILITIES: [&str; 29] = [
    "breakpoints.exec",
    "breakpoints.memory",
    "breakpoints.condition",
    "breakpoints.log",
    "execution.step-over",
    "execution.step-out",
    "execution.run-to",
    "execution.frame-advance",
    "execution.reset",
    "memory.peek",
    "memory.translate",
    "code.disassemble",
    "code.search",
    "code.assemble",
    "code.hints",
    "symbols",
    "modules",
    "trace.execution",
    "trace.access",
    "search",
    "snapshots",
    "snapshots.history",
    "threads",
    "call-stack",
    "media.screenshot",
    "media.frames.png",
    "input.inject",
    "state.save",
    "state.load",
];

/// The TV picture's id.
const SCREEN: &str = "tv";
/// The longest a step over a call or a frame advance runs before its
/// reply, in frames (a call that never returns is paused after this).
const WAIT_FRAMES: u64 = 60;

/// The CDP services.
#[derive(Debug, Clone)]
pub(crate) struct Cdp {
    pub(crate) host: Host,
    pub(crate) shared: Arc<Shared>,
}

pub(crate) type Reply<T> = Result<Response<T>, Status>;
type Streamed<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

macro_rules! limited {
    ($server:ident, $service:expr) => {
        $server::new($service)
            .max_decoding_message_size(MAX_MESSAGE_BYTES)
            .max_encoding_message_size(MAX_MESSAGE_BYTES)
    };
}

impl Cdp {
    pub(crate) fn routes(self) -> tonic::service::Routes {
        let mut routes = tonic::service::RoutesBuilder::default();
        routes
            .add_service(limited!(TargetServer, self.clone()))
            .add_service(limited!(SessionServer, self.clone()))
            .add_service(limited!(ExecutionServer, self.clone()))
            .add_service(limited!(BreakpointsServer, self.clone()))
            .add_service(limited!(MemoryServer, self.clone()))
            .add_service(limited!(RegistersServer, self.clone()))
            .add_service(limited!(CodeServer, self.clone()))
            .add_service(limited!(MediaServer, self.clone()))
            .add_service(limited!(InputServer, self.clone()))
            .add_service(limited!(StateServer, self.clone()))
            .add_service(limited!(SearchServer, self.clone()))
            .add_service(limited!(SnapshotsServer, self.clone()))
            .add_service(limited!(CheatsServer, self.clone()))
            .add_service(limited!(ThreadsServer, self.clone()))
            .add_service(limited!(SymbolsServer, self.clone()))
            .add_service(limited!(ModulesServer, self.clone()))
            .add_service(limited!(TraceServer, self));
        routes.routes()
    }
}

// ── Conversions ─────────────────────────────────────────────────────────

/// Checks a CPU id (empty means the only one).
fn cpu(id: &str) -> Result<(), Status> {
    if id.is_empty() || id == CPU {
        Ok(())
    } else {
        Err(Status::not_found(format!("no CPU {id:?} (x86)")))
    }
}

fn pause_info(pause: &Pause) -> cdp::PauseInfo {
    let reason = match pause.reason {
        PauseReason::Requested => cdp::PauseReason::Requested,
        PauseReason::Breakpoint => cdp::PauseReason::Breakpoint,
        PauseReason::Watchpoint => cdp::PauseReason::Watchpoint,
        PauseReason::Step => cdp::PauseReason::Step,
        PauseReason::RunTo => cdp::PauseReason::RunTo,
        PauseReason::FrameAdvance => cdp::PauseReason::FrameAdvance,
        PauseReason::Exception => cdp::PauseReason::Exception,
    };
    cdp::PauseInfo {
        reason: reason.into(),
        cpu: CPU.into(),
        pcs: [(CPU.to_string(), u64::from(pause.pc))].into(),
        breakpoint_id: pause.breakpoint,
        access: pause.access.as_ref().map(memory_access),
        message: pause.message.clone(),
    }
}

fn memory_access(a: &debug::Access) -> cdp::MemoryAccess {
    cdp::MemoryAccess {
        address: Some(cdp::Address { space: CPU.into(), address: u64::from(a.address) }),
        length: u32::from(a.size),
        write: a.write,
        value: Some(cdp::Value {
            bytes: a.value.to_le_bytes()[..usize::from(a.size)].to_vec(),
            u64: Some(u64::from(a.value)),
        }),
        cpu: CPU.into(),
        pc: u64::from(a.pc),
    }
}

/// A debugger event as CDP's (sequence numbers are per stream).
pub(crate) fn event_kind(e: &Event) -> event::Kind {
    match e {
        Event::Paused(pause) => event::Kind::Paused(pause_info(pause)),
        Event::Resumed => event::Kind::Resumed(cdp::Resumed {}),
        Event::Logged { id, pc, message, access } => {
            event::Kind::BreakpointLogged(cdp::BreakpointLogged {
                breakpoint_id: *id,
                cpu: CPU.into(),
                pc: u64::from(*pc),
                message: message.clone(),
                access: access.as_ref().map(memory_access),
            })
        }
    }
}

fn breakpoint(b: &debug::Breakpoint) -> cdp::Breakpoint {
    let kind = match b.kind {
        debug::PointKind::Execute => cdp::BreakpointKind::Execute,
        debug::PointKind::Read => cdp::BreakpointKind::Read,
        debug::PointKind::Write => cdp::BreakpointKind::Write,
        debug::PointKind::Access => cdp::BreakpointKind::Access,
    };
    cdp::Breakpoint {
        id: b.id,
        kind: kind.into(),
        cpu: CPU.into(),
        address: Some(cdp::Address { space: CPU.into(), address: u64::from(b.address) }),
        length: b.length.into(),
        condition: b.condition.clone(),
        action: if b.log.is_some() {
            cdp::BreakpointAction::Log
        } else {
            cdp::BreakpointAction::Pause
        }
        .into(),
        log_format: b.log.clone().unwrap_or_default(),
        enabled: b.enabled,
        temporary: b.temporary,
        hits: b.hits,
        hit_target: b.hit_target,
        label: b.label.clone(),
    }
}

fn instruction(i: &debug::Instruction) -> cdp::Instruction {
    let flow = match i.flow {
        Flow::Normal => cdp::InstructionFlow::Normal,
        Flow::Branch => cdp::InstructionFlow::Branch,
        Flow::Call => cdp::InstructionFlow::Call,
        Flow::Return => cdp::InstructionFlow::Return,
        Flow::Jump => cdp::InstructionFlow::Jump,
        Flow::Syscall => cdp::InstructionFlow::Syscall,
        Flow::Invalid => cdp::InstructionFlow::Invalid,
    };
    cdp::Instruction {
        address: u64::from(i.address),
        bytes: i.bytes.clone(),
        mnemonic: i.mnemonic.clone(),
        operands: i.operands.clone(),
        text: i.text.clone(),
        target: i.target.map(u64::from),
        flow: flow.into(),
        ..cdp::Instruction::default()
    }
}

/// A 32-bit linear address.
fn linear(address: u64) -> Result<u32, Status> {
    u32::try_from(address).map_err(|_| Status::invalid_argument("addresses are 32-bit"))
}

/// Runs until the debugger pauses, at most [`WAIT_FRAMES`] frames; then
/// pauses it.
fn settle(m: &mut Machine) -> cdp::PauseInfo {
    let mut left = WAIT_FRAMES;
    while m.debugger.paused().is_none() && left > 0 {
        m.debugger.run(&mut m.xbox, FRAME_CYCLES);
        crate::analysis::run_cheats(m);
        left -= 1;
    }
    m.debugger.pause(&m.xbox);
    m.debugger.paused().map(pause_info).unwrap_or_default()
}

/// The emulated time in nanoseconds.
fn emulated_ns(m: &Machine) -> u64 {
    debug::emulated_ns(&m.xbox)
}

/// Describe's register groups.
fn register_groups() -> Vec<cdp::RegisterGroup> {
    debug::GROUPS
        .iter()
        .map(|&(id, name)| cdp::RegisterGroup {
            id: id.into(),
            name: name.into(),
            registers: debug::REGISTERS
                .iter()
                .filter(|r| r.group == id)
                .map(|r| cdp::Register {
                    id: r.id.into(),
                    name: r.id.into(),
                    bits: r.bits,
                    kind: match r.kind {
                        Kind::General => cdp::RegisterKind::General,
                        Kind::Pc => cdp::RegisterKind::ProgramCounter,
                        Kind::Sp => cdp::RegisterKind::StackPointer,
                        Kind::Flags => cdp::RegisterKind::Flags,
                        Kind::Control => cdp::RegisterKind::Control,
                        Kind::Float => cdp::RegisterKind::Float,
                        Kind::Vector => cdp::RegisterKind::Vector,
                    }
                    .into(),
                    writable: r.writable,
                    fields: if r.id == "eflags" {
                        debug::EFLAGS_FIELDS
                            .iter()
                            .map(|&(name, lsb)| cdp::Bitfield {
                                name: name.into(),
                                lsb,
                                width: 1,
                                ..cdp::Bitfield::default()
                            })
                            .collect()
                    } else {
                        Vec::new()
                    },
                    ..cdp::Register::default()
                })
                .collect(),
        })
        .collect()
}

fn describe(m: &Machine) -> cdp::TargetDescription {
    let ram = m.xbox.machine.ram().len();
    cdp::TargetDescription {
        system: Some(cdp::System {
            id: "xbox".into(),
            name: "Xbox".into(),
            manufacturer: "Microsoft".into(),
            variant: if ram > 64 << 20 { "development kit" } else { "retail" }.into(),
        }),
        game: m.disc.as_ref().map(|path| {
            let info = m.game.clone().unwrap_or_default();
            cdp::Game {
                path: path.clone(),
                title: info.title,
                serial: info.serial,
                region: info.region,
                ..cdp::Game::default()
            }
        }),
        cpus: vec![cdp::Cpu {
            id: CPU.into(),
            name: "Pentium III".into(),
            isa: "x86".into(),
            big_endian: false,
            address_bits: 32,
            code_space: CPU.into(),
            register_groups: register_groups(),
            independently_steppable: false,
            ..cdp::Cpu::default()
        }],
        spaces: debug::SPACES
            .iter()
            .map(|s| cdp::MemorySpace {
                id: s.id.into(),
                name: s.name.into(),
                kind: if s.bus { cdp::SpaceKind::CpuBus } else { cdp::SpaceKind::Memory }.into(),
                size: debug::size(&m.xbox, s.id),
                writable: s.writable,
                cpus: if s.bus { vec![CPU.into()] } else { Vec::new() },
                ..cdp::MemorySpace::default()
            })
            .collect(),
        screens: vec![cdp::Screen {
            id: SCREEN.into(),
            name: "TV".into(),
            width: 640,
            height: 480,
            aspect_x: 4,
            aspect_y: 3,
            ..cdp::Screen::default()
        }],
        input_ports: crate::input::input_ports(m),
        capabilities: CAPABILITIES.iter().map(|&c| c.into()).collect(),
        cheat_formats: debug::cheats::FORMATS.iter().map(|&f| f.into()).collect(),
        revision: 1,
        ..cdp::TargetDescription::default()
    }
}

// ── Target and Session ──────────────────────────────────────────────────

#[tonic::async_trait]
impl Target for Cdp {
    async fn hello(&self, request: Request<cdp::HelloRequest>) -> Reply<cdp::HelloReply> {
        let asked = request.into_inner().protocol_versions;
        if !asked.is_empty() && !asked.iter().any(|v| v.split('.').next() == Some("1")) {
            return Err(Status::failed_precondition(format!(
                "this server speaks protocol {VERSION}, not {}",
                asked.join(", ")
            )));
        }
        Ok(Response::new(cdp::HelloReply {
            protocol_version: VERSION.into(),
            emulator_name: "XboxEmulator".into(),
            emulator_version: env!("CARGO_PKG_VERSION").into(),
            max_message_bytes: MAX_MESSAGE_BYTES as u64,
            services: SERVICES.iter().map(|&s| s.into()).collect(),
        }))
    }

    async fn describe(&self, _: Request<cdp::DescribeRequest>) -> Reply<cdp::TargetDescription> {
        Ok(Response::new(self.host.call(|m| describe(m)).await?))
    }

    async fn list_systems(
        &self,
        _: Request<cdp::ListSystemsRequest>,
    ) -> Reply<cdp::ListSystemsReply> {
        let d = self.host.call(|m| describe(m)).await?;
        Ok(Response::new(cdp::ListSystemsReply {
            systems: vec![cdp::SystemEntry {
                system: d.system,
                available: true,
                ..cdp::SystemEntry::default()
            }],
            current: "xbox".into(),
        }))
    }

    async fn select_system(
        &self,
        request: Request<cdp::SelectSystemRequest>,
    ) -> Reply<cdp::SelectSystemReply> {
        match request.into_inner().system.as_str() {
            "" | "xbox" => Ok(Response::new(cdp::SelectSystemReply {})),
            other => Err(Status::not_found(format!("no system {other:?} (xbox)"))),
        }
    }

    async fn load_game(&self, _: Request<cdp::LoadGameRequest>) -> Reply<cdp::LoadGameReply> {
        Err(Status::unimplemented("discs are given on the command line (--dvd)"))
    }

    async fn unload_game(&self, _: Request<cdp::UnloadGameRequest>) -> Reply<cdp::UnloadGameReply> {
        Err(Status::unimplemented("discs are given on the command line (--dvd)"))
    }
}

#[tonic::async_trait]
impl Session for Cdp {
    async fn status(&self, _: Request<cdp::StatusRequest>) -> Reply<cdp::StatusReply> {
        let reply = self
            .host
            .call(|m| {
                let pause = m.debugger.paused().map(pause_info);
                cdp::StatusReply {
                    state: if pause.is_some() {
                        cdp::RunState::Paused
                    } else {
                        cdp::RunState::Running
                    }
                    .into(),
                    pause,
                    frame: m.xbox.frames(),
                    emulated_ns: emulated_ns(m),
                    game_loaded: true,
                    description_revision: 1,
                }
            })
            .await?;
        Ok(Response::new(reply))
    }

    type EventsStream = Streamed<cdp::Event>;

    async fn events(&self, _: Request<cdp::EventsRequest>) -> Reply<Self::EventsStream> {
        let shared = Arc::clone(&self.shared);
        let mut sequence = 0;
        let mut dropped = 0;
        let stream =
            BroadcastStream::new(self.shared.events.subscribe()).filter_map(
                move |item| match item {
                    Ok(kind) => {
                        sequence += 1;
                        let e = cdp::Event {
                            sequence,
                            dropped: std::mem::take(&mut dropped),
                            frame: shared.frame.load(Ordering::Relaxed),
                            kind: Some(kind),
                        };
                        Some(Ok(e))
                    }
                    Err(BroadcastStreamRecvError::Lagged(n)) => {
                        dropped += n;
                        sequence += n;
                        None
                    }
                },
            );
        Ok(Response::new(Box::pin(stream)))
    }
}

// ── Execution and Breakpoints ───────────────────────────────────────────

#[tonic::async_trait]
impl Execution for Cdp {
    async fn pause(&self, _: Request<cdp::PauseRequest>) -> Reply<cdp::PauseReply> {
        let pause = self
            .host
            .call(|m| {
                m.debugger.pause(&m.xbox);
                m.debugger.paused().map(pause_info)
            })
            .await?;
        Ok(Response::new(cdp::PauseReply { pause }))
    }

    async fn resume(&self, _: Request<cdp::ResumeRequest>) -> Reply<cdp::ResumeReply> {
        self.host.call(|m| m.debugger.resume()).await?;
        Ok(Response::new(cdp::ResumeReply {}))
    }

    async fn step(&self, request: Request<cdp::StepRequest>) -> Reply<cdp::StepReply> {
        let request = request.into_inner();
        cpu(&request.cpu)?;
        let over = match request.kind() {
            cdp::StepKind::Unspecified | cdp::StepKind::Into => false,
            cdp::StepKind::Over => true,
            cdp::StepKind::Out => {
                let pause = self
                    .host
                    .call(|m| {
                        m.debugger.step_out(&mut m.xbox).map_err(Status::failed_precondition)?;
                        Ok::<_, Status>(settle(m))
                    })
                    .await??;
                return Ok(Response::new(cdp::StepReply { pause: Some(pause) }));
            }
        };
        let pause = self
            .host
            .call(move |m| {
                m.debugger.step(&mut m.xbox, request.count, over);
                settle(m)
            })
            .await?;
        Ok(Response::new(cdp::StepReply { pause: Some(pause) }))
    }

    async fn run_to(&self, request: Request<cdp::RunToRequest>) -> Reply<cdp::RunToReply> {
        let request = request.into_inner();
        cpu(&request.cpu)?;
        let address = linear(request.address)?;
        self.host.call(move |m| m.debugger.run_to(address)).await?;
        Ok(Response::new(cdp::RunToReply {}))
    }

    async fn frame_advance(
        &self,
        request: Request<cdp::FrameAdvanceRequest>,
    ) -> Reply<cdp::FrameAdvanceReply> {
        let count = request.into_inner().count;
        let pause = self
            .host
            .call(move |m| {
                m.debugger.frame_advance(&m.xbox, count);
                settle(m)
            })
            .await?;
        Ok(Response::new(cdp::FrameAdvanceReply { pause: Some(pause) }))
    }

    async fn reset(&self, _: Request<cdp::ResetRequest>) -> Reply<cdp::ResetReply> {
        // Soft and hard are the same here: the console's reset line.
        self.host.call(|m| m.xbox.reset()).await?;
        Ok(Response::new(cdp::ResetReply {}))
    }
}

#[tonic::async_trait]
impl Breakpoints for Cdp {
    async fn set(
        &self,
        request: Request<cdp::SetBreakpointRequest>,
    ) -> Reply<cdp::SetBreakpointReply> {
        let b = request
            .into_inner()
            .breakpoint
            .ok_or_else(|| Status::invalid_argument("no breakpoint"))?;
        cpu(&b.cpu)?;
        let kind = match b.kind() {
            cdp::BreakpointKind::Unspecified | cdp::BreakpointKind::Execute => {
                debug::PointKind::Execute
            }
            cdp::BreakpointKind::Read => debug::PointKind::Read,
            cdp::BreakpointKind::Write => debug::PointKind::Write,
            cdp::BreakpointKind::Access => debug::PointKind::Access,
        };
        let log = (b.action() == cdp::BreakpointAction::Log).then(|| b.log_format.clone());
        let at = b.address.clone().ok_or_else(|| Status::invalid_argument("no address"))?;
        if !at.space.is_empty() && at.space != CPU {
            return Err(Status::invalid_argument(
                "breakpoints and watchpoints are on linear (x86) addresses",
            ));
        }
        let spec = debug::PointSpec {
            kind,
            address: linear(at.address)?,
            length: u32::try_from(b.length.clamp(1, 0x1_0000)).unwrap_or(4),
            temporary: b.temporary,
            hit_target: b.hit_target,
            condition: b.condition,
            log,
            label: b.label,
        };
        let set = self
            .host
            // A new breakpoint is armed (SetEnabled disarms it).
            .call(move |m| m.debugger.set_point(spec))
            .await?
            .map_err(Status::invalid_argument)?;
        Ok(Response::new(cdp::SetBreakpointReply { breakpoint: Some(breakpoint(&set)) }))
    }

    async fn remove(
        &self,
        request: Request<cdp::RemoveBreakpointRequest>,
    ) -> Reply<cdp::RemoveBreakpointReply> {
        let id = request.into_inner().id;
        if self.host.call(move |m| m.debugger.remove_breakpoint(id)).await? {
            Ok(Response::new(cdp::RemoveBreakpointReply {}))
        } else {
            Err(Status::not_found(format!("no breakpoint {id}")))
        }
    }

    async fn set_enabled(
        &self,
        request: Request<cdp::SetBreakpointEnabledRequest>,
    ) -> Reply<cdp::SetBreakpointEnabledReply> {
        let cdp::SetBreakpointEnabledRequest { id, enabled } = request.into_inner();
        if self.host.call(move |m| m.debugger.set_breakpoint_enabled(id, enabled)).await? {
            Ok(Response::new(cdp::SetBreakpointEnabledReply {}))
        } else {
            Err(Status::not_found(format!("no breakpoint {id}")))
        }
    }

    async fn list(
        &self,
        _: Request<cdp::ListBreakpointsRequest>,
    ) -> Reply<cdp::ListBreakpointsReply> {
        let breakpoints =
            self.host.call(|m| m.debugger.breakpoints().iter().map(breakpoint).collect()).await?;
        Ok(Response::new(cdp::ListBreakpointsReply { breakpoints }))
    }
}

// ── Memory, Registers and Code ──────────────────────────────────────────

/// Reads one range on the emulation thread.
fn read_range(m: &mut Machine, range: &cdp::AddressRange) -> Result<cdp::ReadMemoryReply, Status> {
    let length = usize::try_from(range.length)
        .ok()
        .filter(|&n| n <= MAX_MESSAGE_BYTES - 1024)
        .ok_or_else(|| Status::invalid_argument("too long a read"))?;
    let (data, holes) = debug::read(&mut m.xbox, &range.space, range.address, length)
        .ok_or_else(|| Status::not_found(format!("no memory space {:?}", range.space)))?;
    Ok(cdp::ReadMemoryReply {
        data,
        unreadable: holes
            .into_iter()
            .map(|(offset, length)| cdp::ByteSpan { offset, length })
            .collect(),
    })
}

#[tonic::async_trait]
impl Memory for Cdp {
    async fn read(&self, request: Request<cdp::ReadMemoryRequest>) -> Reply<cdp::ReadMemoryReply> {
        let range =
            request.into_inner().range.ok_or_else(|| Status::invalid_argument("no range"))?;
        Ok(Response::new(self.host.call(move |m| read_range(m, &range)).await??))
    }

    async fn read_many(&self, request: Request<cdp::ReadManyRequest>) -> Reply<cdp::ReadManyReply> {
        let ranges = request.into_inner().ranges;
        let results = self
            .host
            .call(move |m| ranges.iter().map(|r| read_range(m, r)).collect::<Result<_, _>>())
            .await??;
        Ok(Response::new(cdp::ReadManyReply { results }))
    }

    async fn write(
        &self,
        request: Request<cdp::WriteMemoryRequest>,
    ) -> Reply<cdp::WriteMemoryReply> {
        let cdp::WriteMemoryRequest { address, data } = request.into_inner();
        let at = address.ok_or_else(|| Status::invalid_argument("no address"))?;
        let written = self
            .host
            .call(move |m| debug::write(&mut m.xbox, &at.space, at.address, &data))
            .await?
            .ok_or_else(|| Status::not_found("no such memory space"))?;
        Ok(Response::new(cdp::WriteMemoryReply { written }))
    }

    type WatchStream = Streamed<cdp::MemoryChange>;

    async fn watch(&self, _: Request<cdp::WatchMemoryRequest>) -> Reply<Self::WatchStream> {
        Err(Status::unimplemented("memory watches"))
    }

    async fn translate(
        &self,
        request: Request<cdp::TranslateRequest>,
    ) -> Reply<cdp::TranslateReply> {
        let request = request.into_inner();
        cpu(&request.cpu)?;
        let address = linear(request.address)?;
        let physical = self
            .host
            .call(move |m| m.xbox.cpu.debug_translate(&mut m.xbox.machine, address))
            .await?;
        Ok(Response::new(cdp::TranslateReply {
            mapped: physical.is_some(),
            physical: physical
                .map(|p| cdp::Address { space: "physical".into(), address: u64::from(p) }),
        }))
    }
}

#[tonic::async_trait]
impl Registers for Cdp {
    async fn read(
        &self,
        request: Request<cdp::ReadRegistersRequest>,
    ) -> Reply<cdp::ReadRegistersReply> {
        let request = request.into_inner();
        cpu(&request.cpu)?;
        let groups = request.groups;
        let values = self
            .host
            .call(move |m| {
                debug::REGISTERS
                    .iter()
                    .filter(|r| groups.is_empty() || groups.iter().any(|g| g == r.group))
                    .filter_map(|r| {
                        let bytes = debug::read_register(&m.xbox, r.id)?;
                        let u64 = debug::register_u64(&bytes);
                        Some((r.id.to_string(), cdp::Value { bytes, u64 }))
                    })
                    .collect()
            })
            .await?;
        Ok(Response::new(cdp::ReadRegistersReply { values, isa: "x86".into() }))
    }

    async fn write(
        &self,
        request: Request<cdp::WriteRegisterRequest>,
    ) -> Reply<cdp::WriteRegisterReply> {
        let request = request.into_inner();
        cpu(&request.cpu)?;
        let value = request.value.ok_or_else(|| Status::invalid_argument("no value"))?;
        let id = request.register;
        let info =
            debug::register(&id).ok_or_else(|| Status::not_found(format!("no register {id:?}")))?;
        if !info.writable {
            return Err(Status::invalid_argument(format!("{id} is read-only")));
        }
        let width = (info.bits as usize).div_ceil(8);
        let bytes = match value.u64 {
            Some(v) if value.bytes.is_empty() => v.to_le_bytes()[..width.min(8)].to_vec(),
            _ if value.bytes.len() <= width => value.bytes,
            _ => return Err(Status::invalid_argument(format!("{id} is {} bits", info.bits))),
        };
        let shown = id.clone();
        if self.host.call(move |m| debug::write_register(&mut m.xbox, &id, &bytes)).await? {
            Ok(Response::new(cdp::WriteRegisterReply {}))
        } else {
            Err(Status::not_found(format!("no register {shown:?}")))
        }
    }
}

#[tonic::async_trait]
impl Code for Cdp {
    async fn disassemble(
        &self,
        request: Request<cdp::DisassembleRequest>,
    ) -> Reply<cdp::DisassembleReply> {
        let request = request.into_inner();
        cpu(&request.cpu)?;
        let level = match request.hints() {
            cdp::HintLevel::None => debug::hints::HintLevel::None,
            cdp::HintLevel::Addresses => debug::hints::HintLevel::Addresses,
            cdp::HintLevel::Full => debug::hints::HintLevel::Full,
        };
        let at = request.address.unwrap_or_default();
        let space = if at.space.is_empty() { CPU.to_string() } else { at.space };
        if !request.data.is_empty() {
            let address = linear(at.address)?;
            let data = request.data;
            let code32 = self.host.call(|m| debug::code32(&m.xbox)).await?;
            let instructions =
                debug::disassemble_bytes(&data, address, code32).iter().map(instruction).collect();
            return Ok(Response::new(cdp::DisassembleReply { instructions }));
        }
        let count = request.count.clamp(1, 4096) as usize;
        let before = request.before.min(1024) as usize;
        let instructions =
            self.host
                .call(move |m| {
                    let mut out = Vec::new();
                    if before > 0 {
                        // x86 cannot be decoded backwards: decode from far enough
                        // back that the stream lines up again by `address`, and
                        // keep the instructions that end there.
                        let back = (before * 15) as u64;
                        let from = at.address.saturating_sub(back);
                        let early = debug::disassemble_in(&mut m.xbox, &space, from, before * 15)
                            .unwrap_or_default();
                        let lined: Vec<_> = early
                            .into_iter()
                            .take_while(|i| u64::from(i.address) < at.address)
                            .collect();
                        let skip = lined.len().saturating_sub(before);
                        out.extend(lined.into_iter().skip(skip));
                        if out.last().is_some_and(|i| {
                            u64::from(i.address) + i.bytes.len() as u64 != at.address
                        }) {
                            // It did not line up: show none rather than wrong ones.
                            out.clear();
                        }
                    }
                    let rest = debug::disassemble_in(&mut m.xbox, &space, at.address, count)
                        .ok_or_else(|| Status::not_found(format!("no memory space {space:?}")))?;
                    out.extend(rest);
                    let mut list: Vec<cdp::Instruction> = out.iter().map(instruction).collect();
                    if level != debug::hints::HintLevel::None {
                        crate::program::ensure_program(m);
                        let program = m.program.as_ref().map(|(_, p)| p);
                        let hints = debug::hints::hints(&mut m.xbox, program, &out, level);
                        for (i, hint) in list.iter_mut().zip(hints) {
                            i.hint = hint;
                        }
                    }
                    Ok::<_, Status>(list)
                })
                .await??;
        Ok(Response::new(cdp::DisassembleReply { instructions }))
    }

    async fn assemble(&self, request: Request<cdp::AssembleRequest>) -> Reply<cdp::AssembleReply> {
        let r = request.into_inner();
        if !r.isa.is_empty() && r.isa != "x86" {
            return Err(Status::invalid_argument(format!("no isa {:?} (x86)", r.isa)));
        }
        let address = linear(r.address)?;
        let symbols =
            r.symbols.iter().map(|(name, &a)| (name.to_ascii_lowercase(), a as u32)).collect();
        let listing = debug::assemble_lines(&r.source, address, &symbols);
        Ok(Response::new(cdp::AssembleReply {
            data: listing.bytes,
            errors: listing
                .errors
                .into_iter()
                .map(|(line, message)| cdp::AssembleError { line, column: 1, message })
                .collect(),
            line_addresses: listing.lines.into_iter().map(|(l, a)| (l, u64::from(a))).collect(),
        }))
    }

    async fn search(
        &self,
        request: Request<cdp::CodeSearchRequest>,
    ) -> Reply<cdp::CodeSearchReply> {
        let r = request.into_inner();
        cpu(&r.cpu)?;
        let range = r.range.ok_or_else(|| Status::invalid_argument("no range"))?;
        let pattern =
            debug::CodePattern::new(&r.pattern, r.regex).map_err(Status::invalid_argument)?;
        let targets: Vec<_> =
            r.targets.iter().map(|t| t.address..t.address.saturating_add(t.length)).collect();
        let limit = if r.limit == 0 { 10_000 } else { r.limit as usize };
        let space = if range.space.is_empty() { CPU.to_string() } else { range.space };
        let (addresses, truncated) = self
            .host
            .call(move |m| {
                debug::search_code(
                    &mut m.xbox,
                    &space,
                    range.address,
                    range.length,
                    &pattern,
                    &targets,
                    limit,
                )
            })
            .await?
            .map_err(Status::invalid_argument)?;
        Ok(Response::new(cdp::CodeSearchReply { addresses, truncated }))
    }
}

// ── Media ───────────────────────────────────────────────────────────────

/// A published picture as a `Frame`.
fn frame_message(p: &Picture, png: bool) -> cdp::Frame {
    let (format, data) = if png {
        let rgb = p.rgba.chunks_exact(4).flat_map(|c| [c[0], c[1], c[2]]).collect();
        let picture = xbox_system::gpu::Picture { width: p.width, height: p.height, rgb };
        (cdp::ImageFormat::Png, picture.to_png())
    } else {
        (cdp::ImageFormat::Rgba8, p.rgba.clone())
    };
    cdp::Frame {
        screen: SCREEN.into(),
        frame: p.frame,
        emulated_ns: p.emulated_ns,
        width: p.width,
        height: p.height,
        format: format.into(),
        data,
        source: String::new(),
    }
}

#[tonic::async_trait]
impl Media for Cdp {
    async fn screenshot(&self, request: Request<cdp::ScreenshotRequest>) -> Reply<cdp::Frame> {
        let request = request.into_inner();
        if !request.screen.is_empty() && request.screen != SCREEN {
            return Err(Status::not_found(format!("no screen {:?} (tv)", request.screen)));
        }
        let format = match request.format() {
            cdp::ImageFormat::Unspecified | cdp::ImageFormat::Png => cdp::ImageFormat::Png,
            cdp::ImageFormat::Rgba8 => cdp::ImageFormat::Rgba8,
            cdp::ImageFormat::Jpeg => return Err(Status::unimplemented("JPEG")),
        };
        let frame = self
            .host
            .call(move |m| {
                let picture = m.xbox.machine.picture()?;
                let data = if format == cdp::ImageFormat::Png {
                    picture.to_png()
                } else {
                    picture.rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 0xFF]).collect()
                };
                Some(cdp::Frame {
                    screen: SCREEN.into(),
                    frame: m.xbox.frames(),
                    emulated_ns: emulated_ns(m),
                    width: picture.width,
                    height: picture.height,
                    format: format.into(),
                    data,
                    source: String::new(),
                })
            })
            .await?
            .ok_or_else(|| Status::failed_precondition("the display is not set up yet"))?;
        Ok(Response::new(frame))
    }

    type FramesStream = Streamed<cdp::Frame>;

    async fn frames(&self, request: Request<cdp::FramesRequest>) -> Reply<Self::FramesStream> {
        let request = request.into_inner();
        if !request.screens.is_empty() && !request.screens.iter().any(|s| s == SCREEN) {
            return Err(Status::not_found("no such screen (tv)"));
        }
        let png = match request.format() {
            cdp::ImageFormat::Unspecified | cdp::ImageFormat::Rgba8 => false,
            cdp::ImageFormat::Png => true,
            cdp::ImageFormat::Jpeg => return Err(Status::unimplemented("JPEG")),
        };
        // At most max_fps pictures a second (wall time), the latest each time.
        let gap = (request.max_fps > 0)
            .then(|| std::time::Duration::from_secs_f64(1.0 / f64::from(request.max_fps)));
        let mut last: Option<tokio::time::Instant> = None;
        let pictures = tokio_stream::wrappers::WatchStream::new(self.shared.pictures.subscribe());
        let stream = pictures.filter_map(move |p| {
            let p = p?;
            let now = tokio::time::Instant::now();
            if gap.is_some_and(|g| last.is_some_and(|at| now - at < g)) {
                return None;
            }
            last = Some(now);
            Some(Ok(frame_message(&p, png)))
        });
        Ok(Response::new(Box::pin(stream)))
    }

    type AudioStream = Streamed<cdp::AudioChunk>;

    async fn audio(&self, _: Request<cdp::AudioRequest>) -> Reply<Self::AudioStream> {
        Err(Status::unimplemented("audio"))
    }
}
