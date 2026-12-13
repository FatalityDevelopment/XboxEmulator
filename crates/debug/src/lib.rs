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

pub mod cheats;
mod code;
mod memory;
mod registers;
pub mod search;
pub mod threads;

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
}

/// Something that happened, for event subscribers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// The console paused.
    Paused(Pause),
    /// The console resumed.
    Resumed,
}

/// An execute breakpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Breakpoint {
    /// Assigned by the debugger.
    pub id: u64,
    /// The linear address.
    pub address: u32,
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
        let pause = Pause { reason, breakpoint, pc: pc(x), message };
        self.events.push(Event::Paused(pause.clone()));
        self.paused = Some(pause);
        self.run_to = None;
        self.frame_target = None;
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

    /// Runs up to `cycles` unless paused, stopping at breakpoints, run-to
    /// targets, a frame-advance target or a CPU exception.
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
            let watching = self.run_to.is_some() || self.breakpoints.iter().any(|b| b.enabled);
            let result = if watching {
                let (bps, run_to, skip_once) =
                    (&self.breakpoints, self.run_to, &mut self.skip_once);
                x.run_until(slice, |cpu| {
                    if std::mem::take(skip_once) {
                        return false;
                    }
                    let pc = cpu.segment(xbox_cpu::Seg::Cs).base.wrapping_add(cpu.eip());
                    run_to.is_some_and(|(a, _)| a == pc)
                        || bps.iter().any(|b| b.enabled && b.address == pc)
                })
            } else {
                x.run(slice).map(|()| false)
            };
            match result {
                Err(error) => {
                    self.stop(x, PauseReason::Exception, None, error.to_string());
                    return;
                }
                Ok(true) => self.hit(x),
                Ok(false) => {}
            }
        }
        if let Some(target) = self.frame_target {
            if x.frames() >= target {
                self.stop(x, PauseReason::FrameAdvance, None, String::new());
            }
        }
    }

    /// The CPU stopped before an instruction at a breakpoint or run-to
    /// address: count hits and pause if one asks.
    fn hit(&mut self, x: &Xbox) {
        let at = pc(x);
        if let Some((addr, reason)) = self.run_to {
            if addr == at {
                self.stop(x, reason, None, String::new());
                return;
            }
        }
        let mut stop = None;
        for b in self.breakpoints.iter_mut().filter(|b| b.enabled && b.address == at) {
            b.hits += 1;
            if b.hit_target == 0 || b.hits == b.hit_target {
                stop = Some((b.id, b.temporary));
            }
        }
        if let Some((id, temporary)) = stop {
            if temporary {
                self.breakpoints.retain(|b| b.id != id);
            }
            self.stop(x, PauseReason::Breakpoint, Some(id), String::new());
        } else {
            // Not this hit: run the instruction and go on.
            self.skip_once = true;
        }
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
        let b = Breakpoint {
            id: self.next_id,
            address,
            enabled: true,
            temporary,
            hits: 0,
            hit_target,
            label,
        };
        self.next_id += 1;
        self.breakpoints.push(b.clone());
        b
    }

    /// Removes a breakpoint; false if there is none with that id.
    pub fn remove_breakpoint(&mut self, id: u64) -> bool {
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
