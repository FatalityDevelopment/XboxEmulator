//! The Xbox emulator's debugger engine: what a remote debugger needs,
//! without networking. Execution control (pause, resume, step into and
//! over, run to, frame advance), execute breakpoints, memory spaces,
//! registers and disassembly over an [`Xbox`]; memory searches, pointer
//! chains and snapshots ([`search`]), cheats run each frame ([`cheats`]),
//! and the kernel's threads and call stacks ([`threads`]).
//!
//! It costs nothing when unused: the debugger runs the console in slices,
//! and only checks breakpoints before each instruction while any are set.
//!
//! The debug server (`xbox-debug-server`) speaks the Console Debug
//! Protocol over this; the engine's names follow the protocol's (space and
//! register ids, pause reasons) so the server only translates types.

pub mod analysis;
pub mod cheats;
mod code;
mod expr;
pub mod hints;
mod memory;
mod registers;
pub mod search;
pub mod threads;
pub mod trace;

pub use code::{
    CodePattern, Flow, Instruction, MAX_CODE_SEARCH, disassemble, disassemble_bytes,
    disassemble_in, search as search_code,
};
pub use memory::{ReadResult, SPACES, SpaceInfo, read, size, write};
pub use registers::{
    EFLAGS_FIELDS, GROUPS, Kind, REGISTERS, RegisterInfo, read_register, register, register_u64,
    write_register,
};
pub use xbox_cpu::{Listing, assemble_lines};

use xbox_system::{CPU_HZ, FRAME_CYCLES, Xbox};

/// The CPU's id in the protocol.
pub const CPU: &str = "x86";

/// Why the console paused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseReason {
    /// A client asked.
    Requested,
    /// An execute breakpoint.
    Breakpoint,
    /// A watchpoint: an instruction read or wrote a watched range.
    Watchpoint,
    /// A step finished.
    Step,
    /// Run-to reached its address.
    RunTo,
    /// Frame advance finished.
    FrameAdvance,
    /// The CPU stopped on something the emulator cannot do (an unimplemented
    /// instruction, a triple fault).
    Exception,
}

/// A pause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pause {
    /// Why.
    pub reason: PauseReason,
    /// The breakpoint hit, for [`PauseReason::Breakpoint`].
    pub breakpoint: Option<u64>,
    /// The linear address of the next instruction (CS base + EIP).
    pub pc: u32,
    /// Details (an exception's text).
    pub message: String,
    /// The access that fired a watchpoint.
    pub access: Option<Access>,
}

/// A memory access a watchpoint saw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Access {
    /// The linear address accessed.
    pub address: u32,
    /// Bytes (1, 2 or 4).
    pub size: u8,
    /// The value read or written.
    pub value: u32,
    /// A write (else a read).
    pub write: bool,
    /// The linear address of the instruction that made it.
    pub pc: u32,
}

/// What a breakpoint watches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointKind {
    /// An instruction about to run at the address.
    Execute,
    /// Reads of the range.
    Read,
    /// Writes to the range.
    Write,
    /// Reads and writes.
    Access,
}

/// Something that happened, for event subscribers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// The console paused.
    Paused(Pause),
    /// The console resumed.
    Resumed,
    /// A log point was hit: the pause that did not happen.
    Logged {
        /// The breakpoint.
        id: u64,
        /// Where the CPU was (the instruction about to run for a
        /// breakpoint, the one that made the access for a watchpoint).
        pc: u32,
        /// The formatted message.
        message: String,
        /// The access, for a watchpoint.
        access: Option<Access>,
    },
}

/// A breakpoint (execute) or watchpoint (read, write, access).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Breakpoint {
    /// Assigned by the debugger.
    pub id: u64,
    /// What it watches.
    pub kind: PointKind,
    /// The linear address.
    pub address: u32,
    /// Bytes watched (1 for execute breakpoints).
    pub length: u32,
    /// Stop only when this expression is true (empty: always).
    pub condition: String,
    /// A log point's message (`{expression}` placeholders): it logs and
    /// keeps running instead of stopping.
    pub log: Option<String>,
    /// Whether it is armed.
    pub enabled: bool,
    /// Removed after its first stop.
    pub temporary: bool,
    /// Times reached.
    pub hits: u64,
    /// Stop only on this hit (0: every hit).
    pub hit_target: u64,
    /// A name for lists.
    pub label: String,
}

/// The emulated time of a console, in nanoseconds.
#[must_use]
pub fn emulated_ns(x: &Xbox) -> u64 {
    (u128::from(x.cycles()) * 1_000_000_000 / u128::from(CPU_HZ)) as u64
}

/// Whether the CPU runs 32-bit code now (its code segment's default
/// size), as disassembly decodes it.
#[must_use]
pub fn code32(x: &Xbox) -> bool {
    x.cpu.segment(xbox_cpu::Seg::Cs).big
}

/// The linear address of the next instruction.
#[must_use]
pub fn pc(x: &Xbox) -> u32 {
    x.cpu.segment(xbox_cpu::Seg::Cs).base.wrapping_add(x.cpu.eip())
}

/// The debugger.
#[derive(Debug, Default)]
pub struct Debugger {
    breakpoints: Vec<Breakpoint>,
    next_id: u64,
    paused: Option<Pause>,
    events: Vec<Event>,
    /// Run until this linear address (run-to, step over).
    run_to: Option<(u32, PauseReason)>,
    /// Pause when the frame count reaches this.
    frame_target: Option<u64>,
    /// The next instruction runs without a breakpoint check (it is the one
    /// the console paused at).
    skip_once: bool,
    /// Breakpoint conditions, parsed, by id.
    conditions: std::collections::HashMap<u64, expr::Expr>,
    /// Step out: run until EIP is this return address with ESP above this.
    step_out: Option<(u32, u32)>,
    /// The trace, if one was started.
    trace: Option<trace::Trace>,
}

/// The watch id an access trace's ranges use.
const TRACE_WATCH: u64 = u64::MAX;

/// What a condition reads: registers by id, memory (a linear address, or
/// `space:address`), and a watchpoint's `address`, `value` and `size`.
struct Env<'a> {
    x: &'a mut Xbox,
    access: Option<Access>,
}

impl expr::Env for Env<'_> {
    fn name(&mut self, name: &str) -> Option<i64> {
        if let Some(a) = self.access {
            match name {
                "address" => return Some(a.address.into()),
                "value" => return Some(a.value.into()),
                "size" => return Some(a.size.into()),
                _ => {}
            }
        }
        let bytes = read_register(self.x, name)?;
        register_u64(&bytes).map(|v| v as i64)
    }

    fn load(&mut self, space: Option<&str>, address: u64, size: u8) -> Result<u64, String> {
        let space = space.unwrap_or(CPU);
        let (data, holes) = read(self.x, space, address, usize::from(size))
            .ok_or_else(|| format!("no memory space {space:?}"))?;
        if !holes.is_empty() {
            return Err(format!("{space}:{address:#x} cannot be read"));
        }
        let mut word = [0u8; 8];
        word[..data.len()].copy_from_slice(&data);
        Ok(u64::from_le_bytes(word))
    }
}

/// A breakpoint to set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointSpec {
    /// What it watches.
    pub kind: PointKind,
    /// The linear address.
    pub address: u32,
    /// Bytes watched (ignored for execute breakpoints).
    pub length: u32,
    /// Removed after its first stop.
    pub temporary: bool,
    /// Stop only on this hit (0: every hit).
    pub hit_target: u64,
    /// Stop only when true (empty: always).
    pub condition: String,
    /// Log this message and keep running instead of stopping.
    pub log: Option<String>,
    /// A name for lists.
    pub label: String,
}

/// A log point's message: each `{expression}` replaced by its value in
/// hex (`{?}` when it cannot be read); an empty format says what was hit.
fn format_log(format: &str, env: &mut Env<'_>) -> String {
    if format.is_empty() {
        return match env.access {
            None => format!("hit at 0x{:08X}", pc(env.x)),
            Some(a) => format!(
                "{} of {} bytes at 0x{:08X} = 0x{:X} by 0x{:08X}",
                if a.write { "write" } else { "read" },
                a.size,
                a.address,
                a.value,
                a.pc
            ),
        };
    }
    let mut out = String::with_capacity(format.len());
    let mut rest = format;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let Some(close) = rest[open..].find('}') else {
            rest = &rest[open..];
            break;
        };
        let text = &rest[open + 1..open + close];
        match expr::Expr::parse(text).map(|e| e.eval(env)) {
            Ok(Ok(v)) if v < 0 => out.push_str(&format!("-0x{:X}", v.unsigned_abs())),
            Ok(Ok(v)) => out.push_str(&format!("0x{v:X}")),
            Ok(Err(_)) => out.push_str("{?}"),
            Err(_) => out.push_str(&rest[open..=open + close]),
        }
        rest = &rest[open + close + 1..];
    }
    out.push_str(rest);
    out
}

/// Physical pages a linear range is on, as watches for `id`.
fn watches_for(x: &mut Xbox, b: &Breakpoint, out: &mut Vec<xbox_system::Watch>) {
    let (read, write) = match b.kind {
        PointKind::Execute => return,
        PointKind::Read => (true, false),
        PointKind::Write => (false, true),
        PointKind::Access => (true, true),
    };
    let end = u64::from(b.address) + u64::from(b.length.max(1));
    let mut at = u64::from(b.address);
    while at < end {
        let n = (0x1000 - (at & 0xFFF)).min(end - at);
        let linear = at as u32;
        if let Some(p) = x.cpu.debug_translate(&mut x.machine, linear) {
            out.push(xbox_system::Watch {
                start: p,
                end: p.saturating_add(n as u32),
                read,
                write,
                id: b.id,
                linear,
            });
        }
        at += n;
    }
}

impl Debugger {
    /// A debugger with nothing set, not paused.
    #[must_use]
    pub fn new() -> Self {
        Self { next_id: 1, ..Self::default() }
    }

    /// The pause, while paused.
    #[must_use]
    pub fn paused(&self) -> Option<&Pause> {
        self.paused.as_ref()
    }

    /// Takes the events since the last call.
    pub fn take_events(&mut self) -> Vec<Event> {
        std::mem::take(&mut self.events)
    }

    fn stop(&mut self, x: &Xbox, reason: PauseReason, breakpoint: Option<u64>, message: String) {
        let pause = Pause { reason, breakpoint, pc: pc(x), message, access: None };
        self.events.push(Event::Paused(pause.clone()));
        self.paused = Some(pause);
        self.run_to = None;
        self.frame_target = None;
        self.step_out = None;
    }

    /// Pauses now (if running).
    pub fn pause(&mut self, x: &Xbox) {
        if self.paused.is_none() {
            self.stop(x, PauseReason::Requested, None, String::new());
        }
    }

    /// Resumes (if paused).
    pub fn resume(&mut self) {
        if self.paused.take().is_some() {
            self.events.push(Event::Resumed);
            self.skip_once = true;
        }
    }

    /// Runs up to `cycles` unless paused, stopping at breakpoints and
    /// watchpoints, run-to and step-out targets, a frame-advance target or
    /// a CPU exception.
    pub fn run(&mut self, x: &mut Xbox, cycles: u64) {
        if self.paused.is_some() {
            return;
        }
        let end = x.cycles() + cycles;
        while x.cycles() < end && self.paused.is_none() {
            let mut slice = end - x.cycles();
            if let Some(target) = self.frame_target {
                if x.frames() >= target {
                    self.stop(x, PauseReason::FrameAdvance, None, String::new());
                    return;
                }
                slice = slice.min(FRAME_CYCLES / 8);
            }
            let mut watches = Vec::new();
            for b in self.breakpoints.iter().filter(|b| b.enabled) {
                watches_for(x, b, &mut watches);
            }
            if let Some(t) =
                self.trace.as_ref().filter(|t| t.running && t.kind == trace::TraceKind::Access)
            {
                for &(lo, hi) in &t.ranges {
                    let b = Breakpoint {
                        id: TRACE_WATCH,
                        kind: PointKind::Access,
                        address: lo,
                        length: hi - lo,
                        condition: String::new(),
                        log: None,
                        enabled: true,
                        temporary: false,
                        hits: 0,
                        hit_target: 0,
                        label: String::new(),
                    };
                    watches_for(x, &b, &mut watches);
                }
            }
            let tracing = self
                .trace
                .as_ref()
                .is_some_and(|t| t.running && t.kind == trace::TraceKind::Execution);
            let watching = tracing
                || self.run_to.is_some()
                || self.step_out.is_some()
                || self.breakpoints.iter().any(|b| b.enabled && b.kind == PointKind::Execute);
            let frame = x.frames();
            let (bps, run_to, step_out, skip_once) =
                (&self.breakpoints, self.run_to, self.step_out, &mut self.skip_once);
            let mut exec_trace = self.trace.as_mut().filter(|_| tracing);
            let stop = |cpu: &xbox_cpu::Cpu| {
                let pc = cpu.segment(xbox_cpu::Seg::Cs).base.wrapping_add(cpu.eip());
                if let Some(t) = exec_trace.as_deref_mut() {
                    t.instruction(pc, frame);
                }
                if std::mem::take(skip_once) {
                    return false;
                }
                run_to.is_some_and(|(a, _)| a == pc)
                    || step_out
                        .is_some_and(|(ret, esp)| ret == pc && cpu.reg(xbox_cpu::reg::ESP) > esp)
                    || bps
                        .iter()
                        .any(|b| b.enabled && b.kind == PointKind::Execute && b.address == pc)
            };
            let result = if !watches.is_empty() {
                // A watchpoint on a page that is not mapped yet still
                // steps: its page is looked up again each slice.
                let slice = slice.min(FRAME_CYCLES / 16);
                x.run_watching(slice, stop, &watches)
            } else if watching {
                x.run_until(slice, stop).map(|stopped| (stopped, None))
            } else {
                x.run(slice).map(|()| (false, None))
            };
            match result {
                Err(error) => {
                    self.stop(x, PauseReason::Exception, None, error.to_string());
                    return;
                }
                Ok((_, Some(hit))) if hit.id == TRACE_WATCH => {
                    let access = Access {
                        address: hit.linear,
                        size: hit.size,
                        value: hit.value,
                        write: hit.write,
                        pc: hit.pc,
                    };
                    let frame = x.frames();
                    if let Some(t) = self.trace.as_mut() {
                        t.access(access, frame);
                    }
                }
                Ok((_, Some(hit))) => self.watched(x, hit),
                Ok((true, None)) => self.hit(x),
                Ok((false, None)) => {}
            }
        }
        if let Some(target) = self.frame_target {
            if x.frames() >= target {
                self.stop(x, PauseReason::FrameAdvance, None, String::new());
            }
        }
    }

    /// Whether breakpoint `id`'s condition holds (or it has none); an
    /// error stops the console with its text.
    fn condition_holds(
        &mut self,
        x: &mut Xbox,
        id: u64,
        access: Option<Access>,
    ) -> Result<bool, String> {
        let Some(e) = self.conditions.get(&id) else { return Ok(true) };
        e.eval(&mut Env { x, access })
            .map(|v| v != 0)
            .map_err(|e| format!("condition of {id}: {e}"))
    }

    /// Counts a hit of breakpoint `id`; whether it stops (its hit target
    /// reached), and if it is temporary.
    fn count_hit(&mut self, id: u64) -> Option<bool> {
        let b = self.breakpoints.iter_mut().find(|b| b.id == id)?;
        b.hits += 1;
        (b.hit_target == 0 || b.hits == b.hit_target).then_some(b.temporary)
    }

    /// The CPU stopped before an instruction at a breakpoint, run-to or
    /// step-out address: count hits and pause if one asks.
    fn hit(&mut self, x: &mut Xbox) {
        let at = pc(x);
        if let Some((addr, reason)) = self.run_to {
            if addr == at {
                self.stop(x, reason, None, String::new());
                return;
            }
        }
        if let Some((ret, esp)) = self.step_out {
            if ret == at && x.cpu.reg(xbox_cpu::reg::ESP) > esp {
                self.stop(x, PauseReason::Step, None, String::new());
                return;
            }
        }
        let ids: Vec<u64> = self
            .breakpoints
            .iter()
            .filter(|b| b.enabled && b.kind == PointKind::Execute && b.address == at)
            .map(|b| b.id)
            .collect();
        let mut stop = None;
        for id in ids {
            match self.condition_holds(x, id, None) {
                Ok(false) => {}
                Ok(true) if self.log_of(id).is_some() => {
                    if self.count_hit(id).is_some() {
                        self.log(x, id, at, None);
                    }
                }
                Ok(true) => {
                    if let Some(temporary) = self.count_hit(id) {
                        stop = Some((id, temporary));
                    }
                }
                Err(message) => {
                    self.stop(x, PauseReason::Breakpoint, Some(id), message);
                    return;
                }
            }
        }
        if let Some((id, temporary)) = stop {
            if temporary {
                self.remove_breakpoint(id);
            }
            self.stop(x, PauseReason::Breakpoint, Some(id), String::new());
        } else {
            // Not this hit: run the instruction and go on.
            self.skip_once = true;
        }
    }

    /// A watchpoint saw an access (the instruction has run).
    fn watched(&mut self, x: &mut Xbox, hit: xbox_system::WatchHit) {
        let access = Access {
            address: hit.linear,
            size: hit.size,
            value: hit.value,
            write: hit.write,
            pc: hit.pc,
        };
        match self.condition_holds(x, hit.id, Some(access)) {
            Ok(false) => return,
            Ok(true) => {}
            Err(message) => {
                self.stop(x, PauseReason::Watchpoint, Some(hit.id), message);
                return;
            }
        }
        let Some(temporary) = self.count_hit(hit.id) else { return };
        if self.log_of(hit.id).is_some() {
            self.log(x, hit.id, hit.pc, Some(access));
            return;
        }
        if temporary {
            self.remove_breakpoint(hit.id);
        }
        self.stop(x, PauseReason::Watchpoint, Some(hit.id), String::new());
        if let Some(p) = self.paused.as_mut() {
            p.access = Some(access);
        }
        if let Some(Event::Paused(p)) = self.events.last_mut() {
            p.access = Some(access);
        }
    }

    /// Starts a trace (ending any other); returns its id.
    pub fn start_trace(
        &mut self,
        kind: trace::TraceKind,
        ranges: Vec<(u32, u32)>,
        limit: usize,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.trace = Some(trace::Trace::new(id, kind, ranges, limit));
        id
    }

    /// Stops trace `id`; how many records it kept, or `None` for no such
    /// trace.
    pub fn stop_trace(&mut self, id: u64) -> Option<usize> {
        let t = self.trace.as_mut().filter(|t| t.id == id)?;
        t.running = false;
        Some(t.records.len())
    }

    /// Trace `id`.
    #[must_use]
    pub fn trace(&self, id: u64) -> Option<&trace::Trace> {
        self.trace.as_ref().filter(|t| t.id == id)
    }

    /// A log point's format, if breakpoint `id` is one.
    fn log_of(&self, id: u64) -> Option<&str> {
        self.breakpoints.iter().find(|b| b.id == id)?.log.as_deref()
    }

    /// Logs breakpoint `id`'s message.
    fn log(&mut self, x: &mut Xbox, id: u64, at: u32, access: Option<Access>) {
        let format = self.log_of(id).unwrap_or_default().to_owned();
        let message = format_log(&format, &mut Env { x, access });
        self.events.push(Event::Logged { id, pc: at, message, access });
    }

    /// Runs until the current function returns (to its caller's return
    /// address, found as the call stack finds it), then pauses.
    ///
    /// # Errors
    ///
    /// No caller can be found.
    pub fn step_out(&mut self, x: &mut Xbox) -> Result<(), String> {
        let frames = threads::call_stack(x, None);
        let caller = frames.get(1).ok_or("no caller found to return to")?;
        self.step_out = Some((caller.pc, x.cpu.reg(xbox_cpu::reg::ESP)));
        if self.paused.take().is_some() {
            self.events.push(Event::Resumed);
        }
        self.skip_once = true;
        Ok(())
    }

    /// Runs `count` instructions (or over a call when `over`), then pauses.
    pub fn step(&mut self, x: &mut Xbox, count: u32, over: bool) {
        let count = count.max(1);
        if over {
            let at = pc(x);
            if let Some(i) = disassemble(x, at, 1).first() {
                if i.flow == Flow::Call {
                    // Run to the instruction after the call; one that never
                    // returns is stopped by a pause.
                    self.run_to = Some((at.wrapping_add(i.bytes.len() as u32), PauseReason::Step));
                    if self.paused.take().is_some() {
                        self.events.push(Event::Resumed);
                    }
                    self.skip_once = true;
                    return;
                }
            }
        }
        self.paused = None;
        for _ in 0..count {
            let mut ran = 0u32;
            // At most a frame: a halted CPU waits for an interrupt.
            let result = x.run_until(FRAME_CYCLES, |_| {
                ran += 1;
                ran > 1
            });
            if let Err(error) = result {
                self.stop(x, PauseReason::Exception, None, error.to_string());
                return;
            }
        }
        self.stop(x, PauseReason::Step, None, String::new());
    }

    /// Runs until the next instruction is at `address`, then pauses.
    pub fn run_to(&mut self, address: u32) {
        self.run_to = Some((address, PauseReason::RunTo));
        self.resume();
    }

    /// Runs `count` frames, then pauses.
    pub fn frame_advance(&mut self, x: &Xbox, count: u32) {
        self.frame_target = Some(x.frames() + u64::from(count.max(1)));
        self.resume();
    }

    /// Sets an execute breakpoint; returns it with its id.
    pub fn set_breakpoint(
        &mut self,
        address: u32,
        temporary: bool,
        hit_target: u64,
        label: String,
    ) -> Breakpoint {
        let spec = PointSpec {
            kind: PointKind::Execute,
            address,
            length: 1,
            temporary,
            hit_target,
            condition: String::new(),
            log: None,
            label,
        };
        self.set_point(spec).expect("no condition to parse")
    }

    /// Sets a breakpoint or watchpoint; returns it with its id.
    ///
    /// # Errors
    ///
    /// The condition does not parse.
    pub fn set_point(&mut self, spec: PointSpec) -> Result<Breakpoint, String> {
        let id = self.next_id;
        if !spec.condition.trim().is_empty() {
            let e = expr::Expr::parse(&spec.condition)?;
            let (names, spaces) = e.names();
            let watch_name = |n: &str| {
                spec.kind != PointKind::Execute && matches!(n, "address" | "value" | "size")
            };
            if let Some(n) = names.iter().find(|n| register(n).is_none() && !watch_name(n)) {
                return Err(format!("no register `{n}`"));
            }
            if let Some(sp) = spaces.iter().find(|sp| !SPACES.iter().any(|s| s.id == **sp)) {
                return Err(format!("no memory space `{sp}`"));
            }
            self.conditions.insert(id, e);
        }
        let b = Breakpoint {
            id,
            kind: spec.kind,
            address: spec.address,
            length: if spec.kind == PointKind::Execute { 1 } else { spec.length.max(1) },
            condition: spec.condition.trim().to_string(),
            log: spec.log,
            enabled: true,
            temporary: spec.temporary,
            hits: 0,
            hit_target: spec.hit_target,
            label: spec.label,
        };
        self.next_id += 1;
        self.breakpoints.push(b.clone());
        Ok(b)
    }

    /// Removes a breakpoint; false if there is none with that id.
    pub fn remove_breakpoint(&mut self, id: u64) -> bool {
        self.conditions.remove(&id);
        let n = self.breakpoints.len();
        self.breakpoints.retain(|b| b.id != id);
        self.breakpoints.len() != n
    }

    /// Arms or disarms a breakpoint; false if there is none with that id.
    pub fn set_breakpoint_enabled(&mut self, id: u64, enabled: bool) -> bool {
        self.breakpoints.iter_mut().find(|b| b.id == id).map(|b| b.enabled = enabled).is_some()
    }

    /// The breakpoints.
    #[must_use]
    pub fn breakpoints(&self) -> &[Breakpoint] {
        &self.breakpoints
    }
}
