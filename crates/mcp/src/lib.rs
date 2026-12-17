//! The emulator's MCP server: debugger tools for AI assistants.
//!
//! The tools are a client of the debug server (`xbox run --flash … --dvd
//! game.iso --debug-server …`): `xbox mcp --attach <address>` serves them
//! over stdio for MCP hosts that launch a command, and adds nothing to the
//! emulator process. They speak the Console Debug Protocol, as Code
//! Designer Studio does, so both can debug the same game at once. The
//! structure follows NdsEmulator's.
//!
//! Tools take addresses as text (`0x0001_0000` or decimal) and answer in
//! text an assistant can read: hex dumps, register files, disassembly;
//! screenshots are images.
//!
//! [`XboxTools::new`] with `readonly` leaves out the tools that change the
//! game's state (memory, registers, buttons, cheats). Execution control
//! (pause, step, breakpoints) stays: it changes when the game runs, not
//! what it does.

mod text;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine;
use rmcp::{
    ErrorData, ServerHandler, ServiceExt,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig},
    tool, tool_handler, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use tokio_stream::StreamExt;
use tonic::transport::{Channel, Endpoint};
use xbox_debug_server::{
    MAX_MESSAGE_BYTES,
    proto::{
        self as cdp, breakpoints_client::BreakpointsClient, cheats_client::CheatsClient,
        code_client::CodeClient, event, execution_client::ExecutionClient,
        input_client::InputClient, media_client::MediaClient, memory_client::MemoryClient,
        modules_client::ModulesClient, registers_client::RegistersClient,
        search_client::SearchClient, session_client::SessionClient,
        snapshots_client::SnapshotsClient, state_client::StateClient,
        symbols_client::SymbolsClient, target_client::TargetClient, threads_client::ThreadsClient,
        trace_client::TraceClient,
    },
};

/// Most bytes `xbox_read_memory` shows.
const MAX_DUMP: u64 = 4096;
/// Most instructions `xbox_disassemble` shows.
const MAX_LINES: u32 = 512;
/// How long tools that run the console wait for it to stop by default.
const DEFAULT_WAIT_MS: u64 = 5000;
/// Tools left out with `readonly`.
const WRITE_TOOLS: [&str; 7] = [
    "xbox_write_memory",
    "xbox_set_register",
    "xbox_press",
    "xbox_add_cheat",
    "xbox_remove_cheat",
    "xbox_enable_cheat",
    "xbox_load_state",
];
/// The registers `xbox_registers` shows first, in order.
const REGISTERS: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];
/// The CPU's id.
const CPU: &str = "x86";

type ToolResult = Result<CallToolResult, ErrorData>;

/// The tools, connected (lazily) to one debug server.
#[derive(Clone)]
pub struct XboxTools {
    channel: Channel,
    /// Where the debug server is, for error messages.
    addr: String,
    /// The value type of the search this server started, so later scans
    /// read their values the same way (`u32` for a search started
    /// elsewhere).
    search_type: Arc<Mutex<cdp::ScanValueType>>,
    tool_router: ToolRouter<Self>,
}

impl std::fmt::Debug for XboxTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XboxTools").field("addr", &self.addr).finish_non_exhaustive()
    }
}

/// [`serve_stdio`] on a runtime of its own, for callers without one.
pub fn run_stdio(addr: &str, readonly: bool) -> Result<(), String> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?
        .block_on(serve_stdio(addr, readonly))
}

/// Serves the tools over stdio until the host closes it.
pub async fn serve_stdio(addr: &str, readonly: bool) -> Result<(), String> {
    let tools = XboxTools::new(addr, readonly)?;
    let running = tools.serve(rmcp::transport::stdio()).await.map_err(|e| e.to_string())?;
    running.waiting().await.map_err(|e| e.to_string())?;
    Ok(())
}

fn ok(text: impl Into<String>) -> ToolResult {
    Ok(CallToolResult::success(vec![ContentBlock::text(text)]))
}

fn fail(text: impl Into<String>) -> ToolResult {
    Ok(CallToolResult::error(vec![ContentBlock::text(text)]))
}

/// Turns argument errors and gRPC failures into tool errors (shown to the
/// assistant) rather than protocol errors.
macro_rules! tri {
    ($self:ident, $result:expr) => {
        match $result {
            Ok(value) => value,
            Err(error) => return fail($self.explain(error)),
        }
    };
}

/// Something a tool call can fail with.
enum Problem {
    Argument(String),
    Rpc(tonic::Status),
}

impl From<String> for Problem {
    fn from(text: String) -> Self {
        Self::Argument(text)
    }
}

impl From<tonic::Status> for Problem {
    fn from(status: tonic::Status) -> Self {
        Self::Rpc(status)
    }
}

impl XboxTools {
    /// Tools for the debug server at `addr` (`host:port`). Nothing connects
    /// until a tool is called, so the emulator may start later.
    pub fn new(addr: &str, readonly: bool) -> Result<Self, String> {
        let channel = Endpoint::from_shared(format!("http://{addr}"))
            .map_err(|e| format!("bad debug server address {addr}: {e}"))?
            .connect_lazy();
        let mut tool_router = Self::tool_router();
        if readonly {
            for name in WRITE_TOOLS {
                tool_router.remove_route(name);
            }
        }
        Ok(Self {
            channel,
            addr: addr.into(),
            search_type: Arc::new(Mutex::new(cdp::ScanValueType::U32)),
            tool_router,
        })
    }

    fn explain(&self, problem: impl Into<Problem>) -> String {
        match problem.into() {
            Problem::Argument(text) => text,
            Problem::Rpc(status) if status.code() == tonic::Code::Unavailable => format!(
                "cannot reach the emulator's debug server at {}: start it with \
                 `xbox run --flash flash.bin --dvd game.iso --debug-server {}` ({})",
                self.addr,
                self.addr,
                status.message()
            ),
            Problem::Rpc(status) => format!("{:?}: {}", status.code(), status.message()),
        }
    }

    fn session(&self) -> SessionClient<Channel> {
        SessionClient::new(self.channel.clone())
    }

    fn execution(&self) -> ExecutionClient<Channel> {
        ExecutionClient::new(self.channel.clone())
    }

    fn breakpoints(&self) -> BreakpointsClient<Channel> {
        BreakpointsClient::new(self.channel.clone())
    }

    /// Subscribes to events, runs `start`, then waits up to `wait_ms` for
    /// the console to pause; describes where it stopped.
    async fn run_until_paused<F>(&self, wait_ms: Option<u64>, start: F) -> Result<String, Problem>
    where
        F: Future<Output = Result<(), tonic::Status>>,
    {
        let events = self.session().events(cdp::EventsRequest { after: 0 }).await?.into_inner();
        start.await?;
        self.next_pause(events, wait_ms).await
    }

    /// The next pause `events` (subscribed already) report, within `wait_ms`.
    async fn next_pause(
        &self,
        mut events: tonic::Streaming<cdp::Event>,
        wait_ms: Option<u64>,
    ) -> Result<String, Problem> {
        let wait = Duration::from_millis(wait_ms.unwrap_or(DEFAULT_WAIT_MS));
        let paused = tokio::time::timeout(wait, async {
            while let Some(event) = events.next().await {
                if let Some(event::Kind::Paused(pause)) = event?.kind {
                    return Ok(Some(pause));
                }
            }
            Ok::<_, tonic::Status>(None)
        })
        .await;
        match paused {
            Ok(Ok(Some(pause))) => Ok(describe_pause(&pause)),
            Ok(Ok(None)) => Ok("the event stream ended before a pause".into()),
            Ok(Err(status)) => Err(status.into()),
            Err(_) => Ok(format!("still running after {} ms", wait.as_millis())),
        }
    }

    /// The CPU's registers in `groups` (all for none).
    async fn registers(&self, groups: Vec<String>) -> Result<cdp::ReadRegistersReply, Problem> {
        let request = cdp::ReadRegistersRequest { cpu: CPU.into(), groups };
        Ok(RegistersClient::new(self.channel.clone()).read(request).await?.into_inner())
    }
}

/// The CPU's program counter (a linear address): `00012345`.
fn pcs(pcs: &std::collections::HashMap<String, u64>) -> String {
    pcs.get(CPU).map_or_else(|| "unknown".into(), |pc| format!("{pc:08x}"))
}

fn describe_pause(pause: &cdp::PauseInfo) -> String {
    use cdp::PauseReason as R;
    let id = pause.breakpoint_id.unwrap_or_default();
    let mut why = match R::try_from(pause.reason).unwrap_or(R::Unspecified) {
        R::Requested => "paused on request".into(),
        R::Breakpoint => format!("{} stopped at breakpoint {id}", pause.cpu),
        R::Watchpoint => match &pause.access {
            Some(access) => format!(
                "stopped by watchpoint {id}: the {} instruction at {:08x} {} {} bytes at {:08x} \
                 (value {:x})",
                access.cpu,
                access.pc,
                if access.write { "wrote" } else { "read" },
                access.length,
                access.address.as_ref().map_or(0, |a| a.address),
                access.value.as_ref().and_then(|v| v.u64).unwrap_or_default()
            ),
            None => format!("stopped by watchpoint {id}"),
        },
        R::Step => format!("{} stepped", pause.cpu),
        R::RunTo => format!("{} reached the run-to address", pause.cpu),
        R::FrameAdvance => "frame advance done".into(),
        R::Exception => format!("{} stopped by an exception", pause.cpu),
        R::GameLoaded => "a game was loaded".into(),
        R::Unspecified => "paused".into(),
    };
    if !pause.message.is_empty() {
        why.push_str(&format!(" ({})", pause.message));
    }
    format!("{why}; pc {}", pcs(&pause.pcs))
}

fn breakpoint_line(b: &cdp::Breakpoint) -> String {
    use cdp::BreakpointKind as K;
    let address = b.address.as_ref().map_or(0, |a| a.address);
    let cpu = if b.cpu.is_empty() { "either CPU" } else { b.cpu.as_str() };
    let what = match K::try_from(b.kind).unwrap_or(K::Execute) {
        K::Read => format!("read watchpoint on {address:08x}+{} ({cpu})", b.length),
        K::Write => format!("write watchpoint on {address:08x}+{} ({cpu})", b.length),
        K::Access => format!("access watchpoint on {address:08x}+{} ({cpu})", b.length),
        _ => format!("breakpoint at {address:08x} ({cpu})"),
    };
    let mut notes = vec![format!("{} hits", b.hits)];
    if b.action == cdp::BreakpointAction::Log as i32 {
        notes.push("logs".into());
    }
    if b.hit_target > 0 {
        notes.push(format!("stops from hit {}", b.hit_target));
    }
    if !b.condition.is_empty() {
        notes.push(format!("if {}", b.condition));
    }
    if b.temporary {
        notes.push("temporary".into());
    }
    if !b.enabled {
        notes.push("disabled".into());
    }
    format!("{} {what}: {}", b.id, notes.join(", "))
}

// ── Arguments ───────────────────────────────────────────────────────────

/// `xbox_registers`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct RegistersArgs {
    /// Also the debug registers, the x87 stack, MMX and SSE (default false).
    pub all: Option<bool>,
}

/// `xbox_call_stack`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct StackArgs {
    /// A thread id from `xbox_threads`; default the CPU as it is now.
    pub thread: Option<String>,
}

/// `xbox_step`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct StepArgs {
    /// `into` (default: instructions), `over` (run a call to its return)
    /// or `out` (run until the current function returns).
    pub kind: Option<String>,
    /// For `into`: how many instructions (default 1).
    pub count: Option<u32>,
}

/// `xbox_run_to`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct RunToArgs {
    /// The linear address to run to (`0x...` or decimal).
    pub address: String,
    /// How long to wait for it, in ms (default 5000).
    pub wait_ms: Option<u64>,
}

/// `xbox_frame_advance`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct FrameArgs {
    /// Frames to run, then pause (default 1, at most 600).
    pub count: Option<u32>,
}

/// `xbox_wait_for_pause`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct WaitArgs {
    /// How long to wait, in ms (default 5000).
    pub wait_ms: Option<u64>,
}

/// `xbox_read_memory`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct ReadArgs {
    /// Memory space: `x86` (default: the CPU's linear addresses, through
    /// its page tables), `physical`, `ram`, `flash` or `eeprom`.
    pub space: Option<String>,
    /// Offset in the space (`0x...` or decimal).
    pub address: String,
    /// Bytes to show (at most 4096, default 256).
    pub length: Option<u64>,
}

/// `xbox_write_memory`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct WriteArgs {
    /// Memory space (default `x86`).
    pub space: Option<String>,
    /// Offset in the space (`0x...` or decimal).
    pub address: String,
    /// Bytes to write as hex, e.g. `90 90` or `b801000000`.
    pub hex: String,
}

/// `xbox_set_register`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SetRegisterArgs {
    /// `eax`–`edi`, `eip`, `eflags`, `es`–`gs`, `cr0`/`cr3`/`cr4`,
    /// `dr0`–`dr7`, `st0`–`st7` (80 bits), `fcw`, `fsw`, `ftw`,
    /// `mm0`–`mm7`, `xmm0`–`xmm7` (128 bits) or `mxcsr`.
    pub register: String,
    /// The value (`0x...` hex, up to 32 digits, or decimal).
    pub value: String,
}

/// `xbox_disassemble`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct DisassembleArgs {
    /// Address of the first instruction; default the CPU's EIP.
    pub address: Option<String>,
    /// Memory space of the address: `x86` (default), `ram` or `physical`.
    pub space: Option<String>,
    /// Instructions to show (at most 512, default 32).
    pub count: Option<u32>,
    /// Instructions to show before `address` too (default 0).
    pub before: Option<u32>,
}

/// `xbox_search_code`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct CodeSearchArgs {
    /// Text to find in each instruction's line (`<address> <mnemonic>
    /// <operands>`), ignoring case: `call dword ptr [0x`, `0x1234`.
    pub pattern: String,
    /// The pattern is a regular expression.
    pub regex: Option<bool>,
    /// Where to start (default 0x10000, the game's code).
    pub address: Option<String>,
    /// Bytes to search (default 4 MiB, at most 64 MiB).
    pub length: Option<String>,
    /// Most matches (default 100).
    pub limit: Option<u32>,
}

/// `xbox_set_breakpoint`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct BreakpointArgs {
    /// Linear address of the instruction.
    pub address: String,
    /// Stop on the nth hit only (default: every hit).
    pub hit_count: Option<u64>,
    /// Remove it after it stops the console once.
    pub temporary: Option<bool>,
    /// Only stop when this expression is true: registers (`eax`, `esp`),
    /// memory (`u32[0x0012_3456]`, `u8[ram:0x100]`, signed `s16[...]`), C
    /// operators (`eax == 3 && u16[esi + 4] != 0`).
    pub condition: Option<String>,
}

/// `xbox_set_watchpoint`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct WatchArgs {
    /// Linear address of the range.
    pub address: String,
    /// Bytes watched (default 4).
    pub length: Option<u32>,
    /// `read`, `write` (default) or `access` (either).
    pub access: Option<String>,
    /// Only stop when this expression is true; besides registers and
    /// memory it can use the access's `address`, `value` and `size`
    /// (`value == 0x63`).
    pub condition: Option<String>,
}

/// `xbox_remove_breakpoint`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct IdArgs {
    /// Breakpoint id.
    pub id: u64,
}

/// `xbox_press`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct PressArgs {
    /// Buttons to hold: a, b, x, y, black, white, lt, rt, start, back,
    /// up, down, left, right, ls, rs. Empty releases them all.
    pub buttons: Vec<String>,
    /// Frames to hold them (default 6); 0 holds until changed.
    pub frames: Option<u32>,
    /// Controller port 1–4 (default 1).
    pub port: Option<u32>,
}

/// `xbox_search_start`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchStartArgs {
    /// Memory space to search (default `x86`: the game's memory, linear
    /// 0x10000 up to the size of RAM).
    pub space: Option<String>,
    /// Where to start in it (default: the game's memory).
    pub address: Option<String>,
    /// Bytes to search (default: the game's memory; at most 128 MiB).
    pub length: Option<String>,
    /// `u8`, `u16`, `u32` (default), `u64`, `i8`…`i64`, `f32`, `f64`,
    /// `bytes` (hex) or `string`.
    pub r#type: Option<String>,
    /// `equal` (default), `not_equal`, `greater`, `less`, `between` or
    /// `unknown` (every address, to compare in later scans).
    pub comparison: Option<String>,
    /// The value (decimal, `0x` hex, negative, a float, hex bytes or text,
    /// by type).
    pub value: Option<String>,
    /// For `between`: the upper bound.
    pub value_to: Option<String>,
    /// Only addresses aligned to the value's size (default true).
    pub aligned: Option<bool>,
}

/// `xbox_search_next`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchNextArgs {
    /// `equal`, `not_equal`, `greater`, `less`, `between`, or against the
    /// last scan: `changed`, `unchanged`, `increased`, `decreased`,
    /// `increased_by`, `decreased_by`.
    pub comparison: String,
    /// The value, written as for the first scan's type.
    pub value: Option<String>,
    /// For `between`: the upper bound.
    pub value_to: Option<String>,
}

/// `xbox_search_results`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchResultsArgs {
    /// The first result to show (default 0).
    pub offset: Option<u64>,
    /// How many (default 50, at most 1000).
    pub limit: Option<u32>,
}

/// `xbox_find_pointers`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct PointersArgs {
    /// The linear address to reach.
    pub address: String,
    /// Most pointer reads per chain (default 3, at most 6).
    pub max_depth: Option<u32>,
    /// Largest offset added after a read (default 0x1000).
    pub max_offset: Option<String>,
    /// Most chains (default 20).
    pub limit: Option<u32>,
}

/// `xbox_snapshot`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SnapshotArgs {
    /// A name to recognise it by.
    pub name: Option<String>,
    /// Memory space (default `x86`: the game's memory).
    pub space: Option<String>,
    /// Where to start (default: the game's memory).
    pub address: Option<String>,
    /// Bytes (default: the game's memory; at most 128 MiB).
    pub length: Option<String>,
}

/// `xbox_snapshot_diff`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct DiffArgs {
    /// The earlier snapshot's id.
    pub from: String,
    /// The later snapshot's id (default: memory now).
    pub to: Option<String>,
    /// Most changes to show (default 50).
    pub limit: Option<u32>,
}

/// `xbox_drop_snapshot`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SnapshotIdArgs {
    /// The snapshot's id.
    pub id: String,
}

/// `xbox_save_state` and `xbox_load_state`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct StateArgs {
    /// A slot the emulator keeps, 0-9 (default 0 when no path is given).
    pub slot: Option<u32>,
    /// A file on the emulator's machine instead of a slot.
    pub path: Option<String>,
}

impl StateArgs {
    /// The slot or file, as `(slot, path)`; never both.
    fn place(self) -> Result<(Option<u32>, Option<String>), String> {
        match (self.slot, self.path) {
            (Some(_), Some(_)) => Err("give a slot or a path, not both".into()),
            (slot, None) => Ok((Some(slot.unwrap_or(0)), None)),
            (None, path) => Ok((None, path)),
        }
    }
}

/// `xbox_symbols`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SymbolsArgs {
    /// Only names containing this (case ignored); empty for all.
    pub filter: Option<String>,
    /// Most symbols (default 100).
    pub limit: Option<u32>,
}

/// `xbox_lookup`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct LookupArgs {
    /// A linear address (`0x...`) or a symbol's name.
    pub what: String,
}

/// `xbox_refs_to`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct RefsArgs {
    /// The linear address (or a symbol's name).
    pub what: String,
    /// Where to look (default 0x10000, the game's code).
    pub address: Option<String>,
    /// Bytes to look through (default 4 MiB).
    pub length: Option<String>,
}

/// `xbox_trace_start`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct TraceArgs {
    /// `access` (the instructions reading or writing the range) or
    /// `execution` (every instruction run in the range; all when no
    /// range).
    pub kind: String,
    /// Start of the range (linear).
    pub address: Option<String>,
    /// Bytes (default 4).
    pub length: Option<u64>,
    /// Most records (default 1000).
    pub limit: Option<u64>,
}

/// `xbox_trace_stop` and `xbox_trace_records`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct TraceIdArgs {
    /// The trace's id.
    pub id: String,
    /// For records: the first to show (default 0).
    pub offset: Option<u64>,
    /// For records: how many (default 50).
    pub limit: Option<u64>,
}

/// `xbox_add_cheat`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct CheatArgs {
    /// Its name (adding one with a name in use replaces it).
    pub name: String,
    /// The code: lines of `TAAAAAAA VVVVVVVV` (xbox-raw: 0/1/2 write
    /// 8/16/32 bits of V at linear address A; 3 increment, 4 slide, 5
    /// copy, 6 pointer write, 7 bitwise, D and E conditions). Other lines
    /// are notes.
    pub code: String,
    /// Run it from now on (default true).
    pub enabled: Option<bool>,
}

/// `xbox_remove_cheat` and `xbox_enable_cheat`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct CheatIdArgs {
    /// The cheat's id (its name).
    pub id: String,
    /// For `xbox_enable_cheat`: on (default) or off.
    pub enabled: Option<bool>,
}

// ── Tools ───────────────────────────────────────────────────────────────

#[tool_router]
impl XboxTools {
    #[tool(description = "The emulated Xbox: game, CPU, memory spaces (ids and sizes, for the \
        memory tools), the screen, controller buttons and cheat formats.")]
    async fn xbox_describe(&self) -> ToolResult {
        let mut target = TargetClient::new(self.channel.clone());
        let d = tri!(self, target.describe(cdp::DescribeRequest {}).await).into_inner();
        let mut out = String::new();
        if let Some(game) = &d.game {
            out.push_str(&format!("game: {} ({}, {})\n", game.title, game.serial, game.path));
        } else {
            out.push_str("no game loaded\n");
        }
        for cpu in &d.cpus {
            out.push_str(&format!("cpu {}: {} ({})\n", cpu.id, cpu.name, cpu.isa));
        }
        out.push_str("memory spaces:\n");
        for s in &d.spaces {
            out.push_str(&format!(
                "  {:12} {:>10} bytes  {}{}\n",
                s.id,
                s.size,
                s.name,
                if s.writable { "" } else { " (read-only)" }
            ));
        }
        let screens: Vec<_> = d.screens.iter().map(|s| s.id.as_str()).collect();
        out.push_str(&format!("screens: {}\n", screens.join(", ")));
        let buttons: Vec<_> = d
            .input_ports
            .iter()
            .flat_map(|p| &p.devices)
            .flat_map(|d| &d.controls)
            .map(|c| c.id.as_str())
            .collect();
        out.push_str(&format!("buttons: {}\n", buttons.join(", ")));
        out.push_str(&format!("cheat formats: {}\n", d.cheat_formats.join(", ")));
        out.push_str(&format!("capabilities: {}", d.capabilities.join(", ")));
        ok(out)
    }

    #[tool(description = "Run state (running or paused, and why), frame count and the CPU's \
        program counter.")]
    async fn xbox_status(&self) -> ToolResult {
        let status = tri!(self, self.session().status(cdp::StatusRequest {}).await).into_inner();
        let state = match cdp::RunState::try_from(status.state) {
            Ok(cdp::RunState::NoGame) => return ok("no game loaded"),
            Ok(cdp::RunState::Paused) => match &status.pause {
                Some(pause) => describe_pause(pause),
                None => "paused".into(),
            },
            _ => "running".into(),
        };
        ok(format!("{state}; frame {}", status.frame))
    }

    #[tool(description = "Pause the console and say where.")]
    async fn xbox_pause(&self) -> ToolResult {
        let reply = tri!(self, self.execution().pause(cdp::PauseRequest {}).await).into_inner();
        ok(reply.pause.as_ref().map_or_else(|| "paused".into(), describe_pause))
    }

    #[tool(description = "Resume the console.")]
    async fn xbox_resume(&self) -> ToolResult {
        tri!(self, self.execution().resume(cdp::ResumeRequest {}).await);
        ok("running")
    }

    #[tool(description = "Step the paused CPU: into (instructions), over (run a call to its \
        return) or out (run until the current function returns). Returns where it stopped.")]
    async fn xbox_step(&self, Parameters(args): Parameters<StepArgs>) -> ToolResult {
        let kind = match args.kind.as_deref().unwrap_or("into") {
            "into" => cdp::StepKind::Into,
            "over" => cdp::StepKind::Over,
            "out" => cdp::StepKind::Out,
            other => return fail(format!("step kind is into, over or out, not `{other}`")),
        };
        let request =
            cdp::StepRequest { cpu: CPU.into(), kind: kind.into(), count: args.count.unwrap_or(1) };
        let reply = tri!(self, self.execution().step(request).await).into_inner();
        ok(reply.pause.as_ref().map_or_else(|| "stepped".into(), describe_pause))
    }

    #[tool(description = "Resume until the CPU reaches a linear address (or something else \
        stops it), waiting for the stop.")]
    async fn xbox_run_to(&self, Parameters(args): Parameters<RunToArgs>) -> ToolResult {
        let cpu = CPU;
        let address = u64::from(tri!(self, text::address(&args.address)));
        let mut execution = self.execution();
        let stopped = self
            .run_until_paused(args.wait_ms, async move {
                execution.run_to(cdp::RunToRequest { cpu: cpu.into(), address }).await.map(drop)
            })
            .await;
        ok(tri!(self, stopped))
    }

    #[tool(description = "Run whole frames, then pause.")]
    async fn xbox_frame_advance(&self, Parameters(args): Parameters<FrameArgs>) -> ToolResult {
        let request = cdp::FrameAdvanceRequest { count: args.count.unwrap_or(1) };
        let reply = tri!(self, self.execution().frame_advance(request).await).into_inner();
        ok(reply.pause.as_ref().map_or_else(|| "advanced".into(), describe_pause))
    }

    #[tool(description = "Wait for the running console to pause (a breakpoint firing) and say \
        why it stopped.")]
    async fn xbox_wait_for_pause(&self, Parameters(args): Parameters<WaitArgs>) -> ToolResult {
        // Subscribe before looking: a pause in between is then an event.
        let mut session = self.session();
        let events = tri!(self, session.events(cdp::EventsRequest { after: 0 }).await).into_inner();
        let status = tri!(self, session.status(cdp::StatusRequest {}).await).into_inner();
        if status.state == cdp::RunState::Paused as i32 {
            let pause = status.pause.as_ref().map_or_else(|| "paused".into(), describe_pause);
            return ok(format!("already {pause}"));
        }
        ok(tri!(self, self.next_pause(events, args.wait_ms).await))
    }

    #[tool(description = "Hex dump of memory (with ASCII), without side effects. Spaces: x86 \
        (the default: the CPU's linear addresses, through its page tables; games keep their \
        data from 0x10000), physical, ram, flash, eeprom.")]
    async fn xbox_read_memory(&self, Parameters(args): Parameters<ReadArgs>) -> ToolResult {
        let space = args.space.unwrap_or_else(|| CPU.into());
        let address = tri!(self, text::number(&args.address));
        let length = args.length.unwrap_or(256).min(MAX_DUMP);
        let request = cdp::ReadMemoryRequest {
            range: Some(cdp::AddressRange { space, address, length }),
            peek: true,
        };
        let mut memory =
            MemoryClient::new(self.channel.clone()).max_decoding_message_size(MAX_MESSAGE_BYTES);
        let reply = tri!(self, memory.read(request).await).into_inner();
        let mut out = text::hex_dump(address, &reply.data);
        for span in &reply.unreadable {
            out.push_str(&format!(
                "(unreadable: {:08x}+{} shows as zeros)\n",
                address + span.offset,
                span.length
            ));
        }
        ok(out)
    }

    #[tool(description = "Write bytes to RAM (through x86 linear addresses, physical or ram; \
        code written is recompiled). Flash and device registers are not written.")]
    async fn xbox_write_memory(&self, Parameters(args): Parameters<WriteArgs>) -> ToolResult {
        let space = args.space.unwrap_or_else(|| CPU.into());
        let address = tri!(self, text::number(&args.address));
        let data = tri!(self, text::bytes(&args.hex));
        let length = data.len();
        let request = cdp::WriteMemoryRequest {
            address: Some(cdp::Address { space: space.clone(), address }),
            data,
        };
        tri!(self, MemoryClient::new(self.channel.clone()).write(request).await);
        ok(format!("wrote {length} bytes at {space}:{address:08x}"))
    }

    #[tool(description = "The CPU's registers: the general registers, EIP, EFLAGS (with its \
        flags), the segment registers and their bases, CR0-CR4; with all=true also the debug \
        registers, the x87 stack, MMX and SSE.")]
    async fn xbox_registers(&self, Parameters(args): Parameters<RegistersArgs>) -> ToolResult {
        let groups = if args.all.unwrap_or(false) {
            Vec::new()
        } else {
            ["gpr", "pc", "flags", "segments", "control"].map(String::from).to_vec()
        };
        let reply = tri!(self, self.registers(groups).await);
        let hex = |id: &str| {
            reply.values.get(id).map_or_else(String::new, |v| {
                v.bytes.iter().rev().map(|b| format!("{b:02x}")).collect::<String>()
            })
        };
        let mut out = String::new();
        for row in REGISTERS.chunks(4) {
            let cells: Vec<String> = row.iter().map(|&id| format!("{id} {}", hex(id))).collect();
            out.push_str(&cells.join("  "));
            out.push('\n');
        }
        let flags = reply.values.get("eflags").and_then(|v| v.u64).unwrap_or_default() as u32;
        out.push_str(&format!(
            "eip {}  eflags {}  {}\n",
            hex("eip"),
            hex("eflags"),
            text::eflags(flags)
        ));
        let line = |ids: &[&str]| {
            ids.iter()
                .filter(|id| reply.values.contains_key(**id))
                .map(|&id| format!("{id} {}", hex(id)))
                .collect::<Vec<_>>()
                .join("  ")
        };
        for ids in [
            &["cs", "ds", "es", "ss", "fs", "gs"][..],
            &["fs.base", "gs.base", "gdtr.base", "idtr.base"],
            &["cr0", "cr2", "cr3", "cr4"],
            &["dr0", "dr1", "dr2", "dr3", "dr6", "dr7"],
            &["fcw", "fsw", "ftw", "mxcsr"],
            &["st0", "st1", "st2", "st3"],
            &["st4", "st5", "st6", "st7"],
            &["mm0", "mm1", "mm2", "mm3"],
            &["mm4", "mm5", "mm6", "mm7"],
            &["xmm0", "xmm1"],
            &["xmm2", "xmm3"],
            &["xmm4", "xmm5"],
            &["xmm6", "xmm7"],
        ] {
            let text = line(ids);
            if !text.is_empty() {
                out.push_str(&text);
                out.push('\n');
            }
        }
        ok(out)
    }

    #[tool(description = "Set a register of the paused CPU (writing eip moves execution). \
        Wide registers (xmm, st) take up to 32 hex digits.")]
    async fn xbox_set_register(&self, Parameters(args): Parameters<SetRegisterArgs>) -> ToolResult {
        let value = tri!(self, text::wide(&args.value));
        let bytes = value.to_le_bytes();
        let width = bytes.iter().rposition(|&b| b != 0).map_or(1, |i| i + 1);
        let request = cdp::WriteRegisterRequest {
            cpu: CPU.into(),
            register: args.register.to_ascii_lowercase(),
            value: Some(cdp::Value { bytes: bytes[..width].to_vec(), u64: None }),
        };
        tri!(self, RegistersClient::new(self.channel.clone()).write(request).await);
        ok(format!("{} = {value:x}", args.register))
    }

    #[tool(description = "Disassemble x86 code (in the CPU's current code size), by default \
        from EIP; any memory space (x86, ram, physical) for code not mapped yet. Shows each \
        instruction's bytes, text and branch target.")]
    async fn xbox_disassemble(&self, Parameters(args): Parameters<DisassembleArgs>) -> ToolResult {
        let space = args.space.unwrap_or_else(|| CPU.into());
        let address = match &args.address {
            Some(text) => {
                Some(cdp::Address { space, address: u64::from(tri!(self, text::address(text))) })
            }
            None => {
                let pc = tri!(self, self.registers(vec!["pc".into(), "segments".into()]).await);
                let at = |id: &str| pc.values.get(id).and_then(|v| v.u64).unwrap_or_default();
                Some(cdp::Address { space: CPU.into(), address: at("cs.base") + at("eip") })
            }
        };
        let request = cdp::DisassembleRequest {
            cpu: CPU.into(),
            address,
            count: args.count.unwrap_or(32).min(MAX_LINES),
            before: args.before.unwrap_or(0).min(MAX_LINES),
            ..Default::default()
        };
        let listing = tri!(self, CodeClient::new(self.channel.clone()).disassemble(request).await)
            .into_inner();
        let lines: Vec<String> = listing
            .instructions
            .iter()
            .map(|i| {
                let bytes: String = i.bytes.iter().map(|b| format!("{b:02x}")).collect();
                let mut line = format!("{:08x}: {bytes:16}  {}", i.address, i.text);
                if let Some(target) = i.target {
                    line.push_str(&format!("    ; -> {target:08x}"));
                }
                line
            })
            .collect();
        ok(lines.join("\n"))
    }

    #[tool(description = "Find instructions in the game's code by text or regular expression, \
        matched against `<address> <mnemonic> <operands>` lines (`call dword ptr [0x`, \
        `mov .*, 0x3e8$`). Returns the addresses.")]
    async fn xbox_search_code(&self, Parameters(args): Parameters<CodeSearchArgs>) -> ToolResult {
        let number = |text: Option<&String>, default| text.map_or(Ok(default), |t| text::number(t));
        let range = cdp::AddressRange {
            space: CPU.into(),
            address: tri!(self, number(args.address.as_ref(), 0x1_0000)),
            length: tri!(self, number(args.length.as_ref(), 4 << 20)),
        };
        let request = cdp::CodeSearchRequest {
            cpu: CPU.into(),
            range: Some(range),
            pattern: args.pattern,
            regex: args.regex.unwrap_or(false),
            targets: Vec::new(),
            limit: args.limit.unwrap_or(100),
        };
        let reply =
            tri!(self, CodeClient::new(self.channel.clone()).search(request).await).into_inner();
        if reply.addresses.is_empty() {
            return ok("no matches");
        }
        let mut lines: Vec<String> = reply.addresses.iter().map(|a| format!("{a:08x}")).collect();
        if reply.truncated {
            lines.push("(more matched)".into());
        }
        ok(lines.join("\n"))
    }

    #[tool(description = "Set an execution breakpoint at a linear address; the console pauses \
        when it is about to run the instruction (use xbox_wait_for_pause). Slows emulation \
        while any breakpoint exists.")]
    async fn xbox_set_breakpoint(
        &self,
        Parameters(args): Parameters<BreakpointArgs>,
    ) -> ToolResult {
        let address = u64::from(tri!(self, text::address(&args.address)));
        let breakpoint = cdp::Breakpoint {
            kind: cdp::BreakpointKind::Execute.into(),
            cpu: CPU.into(),
            address: Some(cdp::Address { space: CPU.into(), address }),
            action: cdp::BreakpointAction::Pause.into(),
            enabled: true,
            temporary: args.temporary.unwrap_or(false),
            hit_target: args.hit_count.unwrap_or(0),
            condition: args.condition.unwrap_or_default(),
            ..Default::default()
        };
        let request = cdp::SetBreakpointRequest { breakpoint: Some(breakpoint) };
        let set = tri!(self, self.breakpoints().set(request).await).into_inner().breakpoint;
        ok(set.as_ref().map_or_else(|| "set".into(), breakpoint_line))
    }

    #[tool(description = "Set a watchpoint: pause after an instruction reads or writes a linear \
        range (use xbox_wait_for_pause; the stop says which instruction, the address and the \
        value). The console runs instruction by instruction while one is armed: remove it \
        when done.")]
    async fn xbox_set_watchpoint(&self, Parameters(args): Parameters<WatchArgs>) -> ToolResult {
        let kind = match args.access.as_deref().unwrap_or("write") {
            "read" => cdp::BreakpointKind::Read,
            "write" => cdp::BreakpointKind::Write,
            "access" | "read_write" => cdp::BreakpointKind::Access,
            other => return fail(format!("access is read, write or access, not `{other}`")),
        };
        let address = u64::from(tri!(self, text::address(&args.address)));
        let breakpoint = cdp::Breakpoint {
            kind: kind.into(),
            cpu: CPU.into(),
            address: Some(cdp::Address { space: CPU.into(), address }),
            length: u64::from(args.length.unwrap_or(4)),
            condition: args.condition.unwrap_or_default(),
            action: cdp::BreakpointAction::Pause.into(),
            enabled: true,
            ..Default::default()
        };
        let request = cdp::SetBreakpointRequest { breakpoint: Some(breakpoint) };
        let set = tri!(self, self.breakpoints().set(request).await).into_inner().breakpoint;
        ok(set.as_ref().map_or_else(|| "set".into(), breakpoint_line))
    }

    #[tool(description = "The kernel's threads: id, state (and what a waiting one waits for), \
        priority, where it runs or will resume, its stack and entry point.")]
    async fn xbox_threads(&self) -> ToolResult {
        let request = cdp::ListThreadsRequest { cpu: CPU.into() };
        let threads = tri!(self, ThreadsClient::new(self.channel.clone()).list(request).await)
            .into_inner()
            .threads;
        if threads.is_empty() {
            return ok("no threads (the kernel is not up yet)");
        }
        let lines: Vec<String> = threads
            .iter()
            .map(|t| {
                let state = cdp::ThreadState::try_from(t.state)
                    .map_or("?", |s| s.as_str_name())
                    .trim_start_matches("THREAD_STATE_")
                    .to_ascii_lowercase();
                let wait = if t.wait.is_empty() { String::new() } else { format!(" ({})", t.wait) };
                let stack = t.stack.as_ref().map_or_else(String::new, |s| {
                    format!("  stack {:08x}-{:08x}", s.address, s.address + s.length)
                });
                format!(
                    "{}: {state}{wait}  priority {}  pc {:08x}  sp {:08x}  entry {:08x}{stack}",
                    t.id, t.priority, t.pc, t.sp, t.entry
                )
            })
            .collect();
        ok(lines.join("\n"))
    }

    #[tool(description = "The calls a thread (default the CPU as it is now) is in, innermost \
        first: each frame's PC (the return address for callers) and stack pointer. Follows \
        EBP; code without frame pointers is scanned for return addresses instead, which can \
        include stale ones.")]
    async fn xbox_call_stack(&self, Parameters(args): Parameters<StackArgs>) -> ToolResult {
        let request =
            cdp::CallStackRequest { cpu: CPU.into(), thread: args.thread.unwrap_or_default() };
        let frames = tri!(self, ThreadsClient::new(self.channel.clone()).call_stack(request).await)
            .into_inner()
            .frames;
        let lines: Vec<String> = frames
            .iter()
            .enumerate()
            .map(|(k, f)| {
                format!("#{k} pc {:08x}  sp {:08x}  frame {} bytes", f.pc, f.sp, f.frame_size)
            })
            .collect();
        ok(lines.join("\n"))
    }

    #[tool(description = "Start a value search (a cheat search) over memory, by default the \
        game's memory (linear 0x10000 up) for 32-bit values: equal to a value, in a range, or unknown (every \
        address) to narrow later with xbox_search_next. Replaces any search in progress.")]
    async fn xbox_search_start(&self, Parameters(args): Parameters<SearchStartArgs>) -> ToolResult {
        let value_type = tri!(self, text::value_type(args.r#type.as_deref()));
        let comparison = tri!(self, text::comparison(args.comparison.as_deref()));
        let value = tri!(self, search_value(value_type, args.value.as_deref()));
        let value_to = tri!(self, search_value(value_type, args.value_to.as_deref()));
        let number = |text: Option<&String>| text.map_or(Ok(0), |t| text::number(t));
        let range = cdp::AddressRange {
            space: args.space.unwrap_or_else(|| CPU.into()),
            address: tri!(self, number(args.address.as_ref())),
            length: tri!(self, number(args.length.as_ref())),
        };
        let request = cdp::StartSearchRequest {
            ranges: vec![range],
            r#type: value_type.into(),
            comparison: comparison.into(),
            value,
            value_to,
            aligned: args.aligned.unwrap_or(true),
            big_endian: None,
        };
        let status = tri!(self, SearchClient::new(self.channel.clone()).start(request).await);
        *self.search_type.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = value_type;
        ok(search_status(&status.into_inner()))
    }

    #[tool(description = "Narrow the value search: keep the addresses whose value now \
        compares as asked, with a value or with the last scan (changed, increased_by…).")]
    async fn xbox_search_next(&self, Parameters(args): Parameters<SearchNextArgs>) -> ToolResult {
        let comparison = tri!(self, text::comparison(Some(&args.comparison)));
        let value_type =
            *self.search_type.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut search = SearchClient::new(self.channel.clone());
        let request = cdp::NextSearchRequest {
            comparison: comparison.into(),
            value: tri!(self, search_value(value_type, args.value.as_deref())),
            value_to: tri!(self, search_value(value_type, args.value_to.as_deref())),
        };
        let status = tri!(self, search.next(request).await);
        ok(search_status(&status.into_inner()))
    }

    #[tool(description = "Undo the last xbox_search_next.")]
    async fn xbox_search_undo(&self) -> ToolResult {
        let request = cdp::UndoSearchRequest {};
        let status = tri!(self, SearchClient::new(self.channel.clone()).undo(request).await);
        ok(search_status(&status.into_inner()))
    }

    #[tool(description = "The value search's results: each address with its value now and \
        at the last scan.")]
    async fn xbox_search_results(
        &self,
        Parameters(args): Parameters<SearchResultsArgs>,
    ) -> ToolResult {
        let request = cdp::SearchResultsRequest {
            offset: args.offset.unwrap_or(0),
            limit: args.limit.unwrap_or(50).min(1000),
        };
        let reply =
            tri!(self, SearchClient::new(self.channel.clone()).results(request).await).into_inner();
        let hex = |v: Option<&cdp::Value>| {
            v.map_or_else(String::new, |v| {
                v.bytes.iter().rev().map(|b| format!("{b:02x}")).collect()
            })
        };
        let mut lines: Vec<String> = reply
            .results
            .iter()
            .map(|r| {
                let at = r.address.as_ref().map_or(0, |a| a.address);
                format!("{at:08x}: {} (was {})", hex(r.value.as_ref()), hex(r.previous.as_ref()))
            })
            .collect();
        lines.push(format!("{} results in all", reply.total));
        ok(lines.join("\n"))
    }

    #[tool(
        description = "Pointer chains in the game's memory that lead to a linear address: read the word \
        at the base, add the first offset, read again, and so on. Useful when a value moves \
        between runs but a pointer to it does not."
    )]
    async fn xbox_find_pointers(&self, Parameters(args): Parameters<PointersArgs>) -> ToolResult {
        let address = tri!(self, text::number(&args.address));
        let max_offset = match &args.max_offset {
            Some(text) => tri!(self, text::number(text)),
            None => 0,
        };
        let request = cdp::FindPointersRequest {
            target: Some(cdp::Address { space: CPU.into(), address }),
            ranges: Vec::new(),
            max_depth: args.max_depth.unwrap_or(0),
            max_offset,
            limit: args.limit.unwrap_or(20),
        };
        let chains =
            tri!(self, SearchClient::new(self.channel.clone()).find_pointers(request).await)
                .into_inner()
                .chains;
        if chains.is_empty() {
            return ok("no pointer chains found");
        }
        let lines: Vec<String> = chains
            .iter()
            .map(|c| {
                let mut text = format!("[{:08x}]", c.base.as_ref().map_or(0, |b| b.address));
                for (k, offset) in c.offsets.iter().enumerate() {
                    text = if k + 1 < c.offsets.len() {
                        format!("[{text} + {offset:#x}]")
                    } else {
                        format!("{text} + {offset:#x}")
                    };
                }
                text
            })
            .collect();
        ok(lines.join("\n"))
    }

    #[tool(description = "Copy a range of memory (default the game's memory) to compare later \
        with xbox_snapshot_diff.")]
    async fn xbox_snapshot(&self, Parameters(args): Parameters<SnapshotArgs>) -> ToolResult {
        let number = |text: Option<&String>| text.map_or(Ok(0), |t| text::number(t));
        let range = cdp::AddressRange {
            space: args.space.unwrap_or_else(|| CPU.into()),
            address: tri!(self, number(args.address.as_ref())),
            length: tri!(self, number(args.length.as_ref())),
        };
        let request =
            cdp::TakeSnapshotRequest { ranges: vec![range], name: args.name.unwrap_or_default() };
        let info =
            tri!(self, SnapshotsClient::new(self.channel.clone()).take(request).await).into_inner();
        ok(format!("snapshot {} ({} bytes, frame {})", info.id, info.bytes, info.frame))
    }

    #[tool(description = "The snapshots taken: id, name, size and frame.")]
    async fn xbox_snapshots(&self) -> ToolResult {
        let request = cdp::ListSnapshotsRequest {};
        let list = tri!(self, SnapshotsClient::new(self.channel.clone()).list(request).await)
            .into_inner()
            .snapshots;
        if list.is_empty() {
            return ok("no snapshots");
        }
        let lines: Vec<String> = list
            .iter()
            .map(|s| format!("{} {:?}: {} bytes, frame {}", s.id, s.name, s.bytes, s.frame))
            .collect();
        ok(lines.join("\n"))
    }

    #[tool(description = "Where memory changed between two snapshots, or since one: each \
        changed run's address, length and bytes before and after.")]
    async fn xbox_snapshot_diff(&self, Parameters(args): Parameters<DiffArgs>) -> ToolResult {
        let request = cdp::DiffSnapshotsRequest {
            from: args.from,
            to: args.to.unwrap_or_default(),
            limit: args.limit.unwrap_or(50),
        };
        let diff =
            tri!(self, SnapshotsClient::new(self.channel.clone()).diff(request).await).into_inner();
        let hex = |b: &[u8]| b.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" ");
        let mut lines: Vec<String> = diff
            .changes
            .iter()
            .map(|c| {
                let r = c.range.as_ref().cloned().unwrap_or_default();
                format!(
                    "{}:{:08x}+{}: {} -> {}",
                    r.space,
                    r.address,
                    r.length,
                    hex(&c.before),
                    hex(&c.after)
                )
            })
            .collect();
        lines.push(format!("{} changed runs in all", diff.total));
        ok(lines.join("\n"))
    }

    #[tool(description = "Drop a snapshot (16 are kept at most).")]
    async fn xbox_drop_snapshot(&self, Parameters(args): Parameters<SnapshotIdArgs>) -> ToolResult {
        let request = cdp::DropSnapshotRequest { id: args.id.clone() };
        tri!(self, SnapshotsClient::new(self.channel.clone()).drop(request).await);
        ok(format!("dropped snapshot {}", args.id))
    }

    #[tool(description = "Save the whole console (the CPU, RAM, every device, transfers in \
        flight) to a slot (0-9, kept while the emulator runs) or a file, to come back to with \
        xbox_load_state.")]
    async fn xbox_save_state(&self, Parameters(args): Parameters<StateArgs>) -> ToolResult {
        use cdp::save_state_request::Target;
        let target = match tri!(self, args.place()) {
            (Some(slot), _) => Target::Slot(slot),
            (_, path) => Target::Path(path.unwrap_or_default()),
        };
        let request = cdp::SaveStateRequest { target: Some(target), with_screenshot: false };
        let saved = tri!(self, StateClient::new(self.channel.clone()).save(request).await)
            .into_inner()
            .state
            .unwrap_or_default();
        ok(match saved.slot {
            Some(slot) => format!("saved slot {slot} ({} bytes)", saved.size),
            None => format!("saved {} ({} bytes)", saved.path, saved.size),
        })
    }

    #[tool(description = "Load a save state from a slot (0-9) or a file: the console goes back \
        to that moment exactly, paused if it is paused. Breakpoints and snapshots stay.")]
    async fn xbox_load_state(&self, Parameters(args): Parameters<StateArgs>) -> ToolResult {
        use cdp::load_state_request::Source;
        let (source, what) = match tri!(self, args.place()) {
            (Some(slot), _) => (Source::Slot(slot), format!("slot {slot}")),
            (_, path) => {
                let path = path.unwrap_or_default();
                (Source::Path(path.clone()), path)
            }
        };
        let request = cdp::LoadStateRequest { source: Some(source) };
        tri!(self, StateClient::new(self.channel.clone()).load(request).await);
        ok(format!("loaded {what}"))
    }

    #[tool(description = "The save states in slots: slot, size and when saved (Unix ms).")]
    async fn xbox_states(&self) -> ToolResult {
        let request = cdp::ListStatesRequest {};
        let states = tri!(self, StateClient::new(self.channel.clone()).list(request).await)
            .into_inner()
            .states;
        if states.is_empty() {
            return ok("no save states in slots");
        }
        let lines: Vec<String> = states
            .iter()
            .map(|s| {
                let slot = s.slot.map_or_else(|| "-".into(), |n| n.to_string());
                format!("slot {slot}: {} bytes, saved at {}", s.size, s.created_unix_ms)
            })
            .collect();
        ok(lines.join("\n"))
    }

    #[tool(description = "List breakpoints and watchpoints with their hit counts.")]
    async fn xbox_list_breakpoints(&self) -> ToolResult {
        let list = tri!(self, self.breakpoints().list(cdp::ListBreakpointsRequest {}).await)
            .into_inner()
            .breakpoints;
        if list.is_empty() {
            return ok("no breakpoints or watchpoints");
        }
        ok(list.iter().map(breakpoint_line).collect::<Vec<_>>().join("\n"))
    }

    #[tool(description = "Remove a breakpoint or watchpoint by id.")]
    async fn xbox_remove_breakpoint(&self, Parameters(args): Parameters<IdArgs>) -> ToolResult {
        let request = cdp::RemoveBreakpointRequest { id: args.id };
        tri!(self, self.breakpoints().remove(request).await);
        ok(format!("removed {}", args.id))
    }

    #[tool(description = "A screenshot (PNG) of the TV picture.")]
    async fn xbox_screenshot(&self) -> ToolResult {
        let request =
            cdp::ScreenshotRequest { screen: String::new(), format: cdp::ImageFormat::Png.into() };
        let mut media =
            MediaClient::new(self.channel.clone()).max_decoding_message_size(MAX_MESSAGE_BYTES);
        let frame = tri!(self, media.screenshot(request).await).into_inner();
        let data = base64::engine::general_purpose::STANDARD.encode(&frame.data);
        Ok(CallToolResult::success(vec![
            ContentBlock::text(format!("frame {}, {}x{}", frame.frame, frame.width, frame.height)),
            ContentBlock::image(data, "image/png"),
        ]))
    }

    #[tool(description = "Hold controller buttons for some frames (default 6), as a player \
        would; an empty list releases them. Triggers (lt, rt) are pressed fully.")]
    async fn xbox_press(&self, Parameters(args): Parameters<PressArgs>) -> ToolResult {
        let controls = args
            .buttons
            .iter()
            .map(|b| {
                let b = b.to_ascii_lowercase();
                let full = if matches!(b.as_str(), "lt" | "rt") { 255.0 } else { 1.0 };
                (b, full)
            })
            .collect();
        let frames = args.frames.unwrap_or(6);
        let port = format!("port-{}", args.port.unwrap_or(1));
        let request = cdp::SetInputRequest { port, controls, frames, ..Default::default() };
        tri!(self, InputClient::new(self.channel.clone()).set(request).await);
        if args.buttons.is_empty() {
            return ok("released");
        }
        ok(format!("holding {} for {frames} frames", args.buttons.join("+")))
    }

    #[tool(description = "Add (or replace, by name) a cheat that runs every frame: xbox-raw \
        lines `TAAAAAAA VVVVVVVV` on linear addresses (0/1/2: write 8/16/32 bits, 3: \
        increment, 4: slide, 5: copy, 6: pointer write, 7: bitwise, D/E: conditions).")]
    async fn xbox_add_cheat(&self, Parameters(args): Parameters<CheatArgs>) -> ToolResult {
        let request = cdp::AddCheatRequest {
            cheat: Some(cdp::Cheat {
                name: args.name.clone(),
                format: "xbox-raw".into(),
                code: args.code,
                enabled: args.enabled.unwrap_or(true),
                ..Default::default()
            }),
        };
        let reply =
            tri!(self, CheatsClient::new(self.channel.clone()).add(request).await).into_inner();
        if !reply.errors.is_empty() {
            let mut errors: Vec<_> = reply.errors.into_iter().collect();
            errors.sort();
            let lines: Vec<String> =
                errors.iter().map(|(line, e)| format!("line {line}: {e}")).collect();
            return fail(lines.join("\n"));
        }
        ok(format!("cheat {:?} added", args.name))
    }

    #[tool(description = "Symbols of the program in memory: the kernel's exports, the game's \
        imports (__imp_Name, the thunk slots), its sections and entry point, and the functions \
        the code index found (sub_XXXXXXXX). Filter by name.")]
    async fn xbox_symbols(&self, Parameters(args): Parameters<SymbolsArgs>) -> ToolResult {
        let request = cdp::ListSymbolsRequest {
            filter: args.filter.unwrap_or_default(),
            limit: args.limit.unwrap_or(100),
        };
        let symbols = tri!(self, SymbolsClient::new(self.channel.clone()).list(request).await)
            .into_inner()
            .symbols;
        if symbols.is_empty() {
            return ok("no symbols");
        }
        let lines: Vec<String> = symbols
            .iter()
            .map(|s| {
                let kind = cdp::SymbolKind::try_from(s.kind)
                    .map_or("?", |k| k.as_str_name())
                    .trim_start_matches("SYMBOL_KIND_")
                    .to_ascii_lowercase();
                let at = s.address.as_ref().map_or(0, |a| a.address);
                format!("{at:08x} {} ({kind}, {} bytes, {})", s.name, s.size, s.source)
            })
            .collect();
        ok(lines.join("\n"))
    }

    #[tool(description = "What is at an address (the symbol there, or the function or section \
        holding it, with the offset), or where a name is.")]
    async fn xbox_lookup(&self, Parameters(args): Parameters<LookupArgs>) -> ToolResult {
        use cdp::lookup_symbol_request::Key;
        let key = match text::address(&args.what) {
            Ok(a) => Key::Address(cdp::Address { space: CPU.into(), address: u64::from(a) }),
            Err(_) => Key::Name(args.what.clone()),
        };
        let request = cdp::LookupSymbolRequest { key: Some(key) };
        let reply =
            tri!(self, SymbolsClient::new(self.channel.clone()).lookup(request).await).into_inner();
        match reply.symbol {
            Some(s) => {
                let at = s.address.as_ref().map_or(0, |a| a.address);
                let offset = text::address(&args.what)
                    .ok()
                    .map(|a| u64::from(a).saturating_sub(at))
                    .filter(|&o| o > 0)
                    .map(|o| format!("+{o:#x}"))
                    .unwrap_or_default();
                ok(format!("{}{offset} ({at:08x}, {} bytes, {})", s.name, s.size, s.source))
            }
            None => ok(format!("nothing known at {}", args.what)),
        }
    }

    #[tool(description = "The images loaded (the game's XBE, the kernel) and their sections.")]
    async fn xbox_modules(&self) -> ToolResult {
        let request = cdp::ListModulesRequest { cpu: CPU.into() };
        let modules = tri!(self, ModulesClient::new(self.channel.clone()).list(request).await)
            .into_inner()
            .modules;
        let mut lines = Vec::new();
        for m in &modules {
            lines.push(m.name.clone());
            for s in &m.sections {
                let r = s.range.clone().unwrap_or_default();
                lines.push(format!(
                    "  {:10} {:08x}-{:08x}",
                    s.name,
                    r.address,
                    r.address + r.length
                ));
            }
        }
        ok(if lines.is_empty() { "no modules yet".into() } else { lines.join("\n") })
    }

    #[tool(description = "Instructions that refer to an address: calls and jumps to it, and \
        instructions with it as an operand (loads, stores, pointers). Give an address or a \
        symbol's name.")]
    async fn xbox_refs_to(&self, Parameters(args): Parameters<RefsArgs>) -> ToolResult {
        let target = match text::address(&args.what) {
            Ok(a) => a,
            Err(_) => {
                let request = cdp::LookupSymbolRequest {
                    key: Some(cdp::lookup_symbol_request::Key::Name(args.what.clone())),
                };
                let reply =
                    tri!(self, SymbolsClient::new(self.channel.clone()).lookup(request).await)
                        .into_inner();
                match reply.symbol.and_then(|s| s.address) {
                    Some(a) => a.address as u32,
                    None => return fail(format!("no symbol {:?}", args.what)),
                }
            }
        };
        let number = |text: Option<&String>, default| text.map_or(Ok(default), |t| text::number(t));
        let request = cdp::CodeSearchRequest {
            cpu: CPU.into(),
            range: Some(cdp::AddressRange {
                space: CPU.into(),
                address: tri!(self, number(args.address.as_ref(), 0x1_0000)),
                length: tri!(self, number(args.length.as_ref(), 4 << 20)),
            }),
            pattern: format!(r"0x{target:x}\b"),
            regex: true,
            targets: vec![cdp::AddressRange {
                space: CPU.into(),
                address: u64::from(target),
                length: 1,
            }],
            limit: 200,
        };
        let reply =
            tri!(self, CodeClient::new(self.channel.clone()).search(request).await).into_inner();
        if reply.addresses.is_empty() {
            return ok(format!("nothing refers to {target:08x} there"));
        }
        let mut lines: Vec<String> = reply.addresses.iter().map(|a| format!("{a:08x}")).collect();
        if reply.truncated {
            lines.push("(more)".into());
        }
        ok(lines.join("\n"))
    }

    #[tool(description = "Start a trace, recorded without pausing: `access` records each \
        instruction that reads or writes a range (what touches this value?); `execution` \
        records each instruction run in a range, with coverage. The console runs instruction by \
        instruction meanwhile: stop it when done. Returns its id.")]
    async fn xbox_trace_start(&self, Parameters(args): Parameters<TraceArgs>) -> ToolResult {
        let kind = match args.kind.as_str() {
            "access" => cdp::TraceKind::Access,
            "execution" => cdp::TraceKind::Execution,
            other => return fail(format!("kind is access or execution, not `{other}`")),
        };
        let ranges = match &args.address {
            Some(a) => vec![cdp::AddressRange {
                space: CPU.into(),
                address: u64::from(tri!(self, text::address(a))),
                length: args.length.unwrap_or(4),
            }],
            None => Vec::new(),
        };
        let request = cdp::StartTraceRequest {
            kind: kind.into(),
            cpus: Vec::new(),
            ranges,
            limit: args.limit.unwrap_or(1000),
        };
        let reply =
            tri!(self, TraceClient::new(self.channel.clone()).start(request).await).into_inner();
        ok(format!("trace {} started", reply.id))
    }

    #[tool(description = "Stop a trace; says how many records it kept.")]
    async fn xbox_trace_stop(&self, Parameters(args): Parameters<TraceIdArgs>) -> ToolResult {
        let request = cdp::StopTraceRequest { id: args.id.clone() };
        let reply =
            tri!(self, TraceClient::new(self.channel.clone()).stop(request).await).into_inner();
        ok(format!("trace {} stopped: {} records", args.id, reply.records))
    }

    #[tool(description = "A trace's records: each instruction (and for access traces the \
        address, value and whether it wrote).")]
    async fn xbox_trace_records(&self, Parameters(args): Parameters<TraceIdArgs>) -> ToolResult {
        let request = cdp::TraceRecordsRequest {
            id: args.id,
            offset: args.offset.unwrap_or(0),
            limit: args.limit.unwrap_or(50),
        };
        let mut stream =
            tri!(self, TraceClient::new(self.channel.clone()).records(request).await).into_inner();
        let mut lines = Vec::new();
        while let Some(record) = stream.next().await {
            let r = tri!(self, record);
            let access = r.access.map_or_else(String::new, |a| {
                format!(
                    "  {} {:08x} = {:x}",
                    if a.write { "write" } else { "read" },
                    a.address.map_or(0, |x| x.address),
                    a.value.and_then(|v| v.u64).unwrap_or_default()
                )
            });
            lines.push(format!("#{} frame {} pc {:08x}{access}", r.index, r.frame, r.pc));
        }
        ok(if lines.is_empty() { "no records".into() } else { lines.join("\n") })
    }

    #[tool(description = "The cheats: id, whether on, and the code.")]
    async fn xbox_cheats(&self) -> ToolResult {
        let request = cdp::ListCheatsRequest {};
        let cheats = tri!(self, CheatsClient::new(self.channel.clone()).list(request).await)
            .into_inner()
            .cheats;
        if cheats.is_empty() {
            return ok("no cheats");
        }
        let lines: Vec<String> = cheats
            .iter()
            .map(|c| {
                let on = if c.enabled { "on" } else { "off" };
                format!("{} ({on}):\n{}", c.id, c.code)
            })
            .collect();
        ok(lines.join("\n\n"))
    }

    #[tool(description = "Remove a cheat by id.")]
    async fn xbox_remove_cheat(&self, Parameters(args): Parameters<CheatIdArgs>) -> ToolResult {
        let request = cdp::RemoveCheatRequest { id: args.id.clone() };
        tri!(self, CheatsClient::new(self.channel.clone()).remove(request).await);
        ok(format!("removed cheat {:?}", args.id))
    }

    #[tool(description = "Turn a cheat on (default) or off.")]
    async fn xbox_enable_cheat(&self, Parameters(args): Parameters<CheatIdArgs>) -> ToolResult {
        let enabled = args.enabled.unwrap_or(true);
        let request = cdp::SetCheatEnabledRequest { id: args.id.clone(), enabled };
        tri!(self, CheatsClient::new(self.channel.clone()).set_enabled(request).await);
        ok(format!("cheat {:?} {}", args.id, if enabled { "on" } else { "off" }))
    }
}

/// A search value from text, as bytes of `value_type`; `None` when not
/// given.
fn search_value(
    value_type: cdp::ScanValueType,
    text: Option<&str>,
) -> Result<Option<cdp::Value>, String> {
    text.map(|t| text::value(value_type, t).map(|bytes| cdp::Value { bytes, u64: None }))
        .transpose()
}

fn search_status(status: &cdp::SearchStatus) -> String {
    format!("{} results after {} scans", status.results, status.scans)
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for XboxTools {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("xbox-mcp", env!("CARGO_PKG_VERSION")))
            .with_instructions(
                "Debugger tools for a running Xbox emulator (`xbox run --flash ... --dvd \
                 game.iso --debug-server`). One CPU, x86 (a Pentium III); addresses are its \
                 linear addresses unless a space is named, as text: 0x hex or decimal. Games \
                 keep their code and data from 0x10000; the kernel lives above 0x80000000. \
                 xbox_describe lists the memory spaces. Breakpoints slow emulation while they \
                 exist; remove them when done. Cheats (xbox_add_cheat) run once a frame.",
            )
    }
}
