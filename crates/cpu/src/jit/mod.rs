//! The JIT: x86 blocks compiled to host code, on the design of QEMU's TCG
//! (as xemu uses it), with the interpreter as the reference.
//!
//! - **Translation blocks.** A block is a run of instructions from one
//!   EIP to the first control transfer, unsupported instruction or page
//!   end, keyed by its physical address and EIP. Blocks are compiled by
//!   [`lower`] to the operations of `xbox-jit`, which turns them into host
//!   code. A block runs only where its assumptions hold, checked by
//!   [`Cpu::run_jit`] before entering: protected mode, ring 0, flat 32-bit
//!   CS, DS, ES and SS, no single-step, no interrupt shadow or pending
//!   interrupt.
//! - **Chaining.** A block's exits to constant targets on its own page are
//!   linked to the target block once it exists, so control goes from block
//!   to block without coming back here; other exits come back to the
//!   dispatch loop, which looks the next block up.
//! - **Softmmu.** Memory accesses look up the TLB's fast entries inline;
//!   a miss calls a helper (see [`helper`]) that walks the page tables,
//!   reaches devices or notes a fault, and fills the fast entry for RAM.
//! - **Precise faults.** An access that faults leaves the state as before
//!   its instruction (writes come after the last access that can fault, as
//!   in the interpreter); the block returns, and the fault is delivered
//!   here as the interpreter would.
//! - **Time and interrupts.** Blocks count down a budget, the instructions
//!   until the run loop's next device deadline, and do not start past it;
//!   a device access that raises an interrupt or asks for the run loop
//!   stops the run after its instruction. So the run loop fires events and
//!   takes interrupts at the same instruction boundaries as with the
//!   interpreter alone.
//! - **Self-modifying code.** Pages holding blocks are tracked. The fast
//!   TLB never maps them for writes, so stores to them go through the
//!   helper, which notes the page; so do the interpreter's writes (through
//!   [`Watch`]) and the devices' DMA ([`Bus::device_writes`]). Noted pages
//!   lose their blocks (and the links into them) before anything runs
//!   again; a block that wrote its own page stops after that instruction.

mod lower;

use std::collections::HashMap;

use xbox_jit::{Arena, BlockId, Context, Layout, LinkId};

use crate::decode::{Prefixes, Rep, Size};
use crate::error::Fault;
use crate::flags::{eflags, lazy};
use crate::icache::{Decoded, Kind};
use crate::mmu::FAST_BYTES;
use crate::segment::Seg;
use crate::{Bus, Cpu, CpuError, cr0};
use lower::{Compiled, How, Insn, exit};

/// The state slots blocks work on.
pub(crate) mod slot {
    /// The eight general-purpose registers, zero-extended.
    pub(crate) const REGS: usize = 0;
    /// The lazy flags' fields (see [`crate::flags`]).
    pub(crate) const FLAG_A: usize = 8;
    pub(crate) const FLAG_B: usize = 9;
    pub(crate) const FLAG_RES: usize = 10;
    pub(crate) const FLAG_AUX: usize = 11;
    /// The lazy mode ([`crate::flags::lazy`]).
    pub(crate) const FLAG_OP: usize = 12;
    /// The operand size of the lazy mode, in bytes.
    pub(crate) const FLAG_SIZE: usize = 13;
    /// Instructions blocks may still run.
    pub(crate) const BUDGET: usize = 14;
    /// Set by a helper whose instruction must end the run (see
    /// [`Watch::must_stop`]): stop after the instruction.
    pub(crate) const END: usize = 15;
    /// Set when a block (or a helper) wrote memory or state outside the
    /// registers and flags: for the spin detection.
    pub(crate) const WROTE: usize = 16;
    /// Set when a helper read or wrote a device: for the spin detection.
    pub(crate) const DEVICE: usize = 17;
    /// The registers a block that writes no memory had on entry, for its
    /// loop back to itself to tell whether an iteration changed anything.
    pub(crate) const SAVED: usize = 18;
    /// The x87 registers while blocks run (see [`super::fpu_to_slots`]):
    /// the physical registers' significands, then their sign and
    /// exponent words.
    pub(crate) const FPU_M: usize = 26;
    pub(crate) const FPU_SE: usize = 34;
    /// TOP, the empty bits, the status word without TOP.
    pub(crate) const FPU_TOP: usize = 42;
    pub(crate) const FPU_EMPTY: usize = 43;
    pub(crate) const FPU_SW: usize = 44;
    /// Non-zero when x87 instructions may run (CR0.EM and TS clear).
    pub(crate) const FPU_OK: usize = 45;
    /// Set when a block changed the slots' x87 state, which the CPU then
    /// takes back.
    pub(crate) const FPU_DIRTY: usize = 46;
    /// The last instruction's pointers: FIP, FOP, FDP, and the selectors
    /// FCS and FDS (a selector, or [`FPU_SEG`] plus a segment register's
    /// number for that register's selector).
    pub(crate) const FPU_FIP: usize = 47;
    pub(crate) const FPU_FOP: usize = 48;
    pub(crate) const FPU_FDP: usize = 49;
    pub(crate) const FPU_FCS: usize = 50;
    pub(crate) const FPU_FDS: usize = 51;
    /// Marks a selector slot as naming a segment register.
    pub(crate) const FPU_SEG: u64 = 1 << 32;
    /// The physical registers as doubles, which inline x87 instructions
    /// work on (see `lower/x87.rs`).
    pub(crate) const FPU_D: usize = 52;
    /// A bit per physical register whose double is newer than its 80-bit
    /// form, which the CPU then takes.
    pub(crate) const FPU_D_DIRTY: usize = 60;
    /// Non-zero when inline x87 instructions may take their fast path:
    /// x87 instructions may run, no exception is pending and every one is
    /// masked.
    pub(crate) const FPU_FAST: usize = 61;
    /// How many there are.
    pub(crate) const COUNT: usize = 62;
}

/// The helpers blocks call. Each takes three arguments, the last the
/// *meta* word: the access size in bytes (or the `EXEC` entry) in bits
/// 0–7, the instruction's index in its block in bits 8–15 and the block's
/// length in bits 16–23. Each returns its value in bits 0–31, bit 32 to
/// stop after the instruction and bit 33 for a fault (noted for the
/// runtime).
pub(crate) mod helper {
    /// Reads at linear address `a0`.
    pub(crate) const LOAD: u32 = 0;
    /// Writes `a1` at linear address `a0`.
    pub(crate) const STORE: u32 = 1;
    /// Runs entry `a0` of the `EXEC` table (an instruction of the
    /// interpreter's decoded path) on the CPU.
    pub(crate) const EXEC: u32 = 2;
}

/// The longest block.
const MAX_INSNS: usize = 64;
/// Bytes of host code before the arena is emptied and filled again.
const ARENA_BYTES: usize = 64 << 20;
/// Times the dispatch loop reaches an address before the code there is
/// compiled: until then the interpreter runs it. A third of the boot's
/// blocks run once and a tenth two or three times, and compiling one costs
/// about 40 µs, the time to interpret a thousand instructions.
const COMPILE_AFTER: u8 = 2;
/// The most instructions the interpreter runs for an address not compiled
/// yet: a block's worth.
const COLD_RUN: u64 = MAX_INSNS as u64;
/// Entries of the lookup cache.
const LOOKUP: usize = 1 << 12;
/// `EXEC` entries per arena.
const MAX_EXECS: usize = 1 << 24;

/// An instruction blocks run through the `EXEC` helper: a decoded one
/// ([`Cpu::run_decoded`]), or (`raw`) one the whole interpreter runs from
/// its bytes ([`Cpu::execute`]).
#[derive(Debug, Clone, Copy)]
struct Exec {
    insn: Insn,
    raw: bool,
    /// It changes nothing but registers, flags and memory (not the FPU
    /// or SIMD state, which the spin detection does not compare).
    pure: bool,
    /// It may read or write the x87 state, which blocks keep in slots.
    fpu: bool,
    /// It runs on into the next page, which was at this physical page
    /// when it was compiled (see [`Jit::crossing`]).
    cross: Option<u32>,
}

/// A stand-in [`Decoded`] for an instruction of `len` bytes that only the
/// whole interpreter runs.
fn raw_decoded(len: u8) -> Decoded {
    Decoded {
        kind: Kind::Nop,
        size: Size::Dword,
        reg: 0,
        rm: crate::decode::Form::Reg(0),
        imm: 0,
        p: Prefixes::default(),
        len,
    }
}

/// The prefix bytes of the instruction at `eip` (in `page`, at EIP
/// `page_eip`).
fn prefixes(page: &[u8], page_eip: u32, eip: u32) -> &[u8] {
    let bytes = &page[(eip - page_eip) as usize..];
    let n = bytes.len() - opcode_bytes(page, page_eip, eip).len();
    &bytes[..n]
}

/// The first byte after the prefixes of the instruction at `eip` (in
/// `page`, at EIP `page_eip`).
fn first_opcode(page: &[u8], page_eip: u32, eip: u32) -> Option<u8> {
    opcode_bytes(page, page_eip, eip).first().copied()
}

/// The bytes of the instruction at `eip` from its opcode on (past the
/// prefixes).
fn opcode_bytes(page: &[u8], page_eip: u32, eip: u32) -> &[u8] {
    let bytes = &page[(eip - page_eip) as usize..];
    let prefixes = bytes
        .iter()
        .take_while(|b| {
            matches!(b, 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3)
        })
        .count();
    &bytes[prefixes..]
}

/// Whether an instruction blocks run through the whole interpreter, from
/// its opcode bytes `op` on, may read or write the x87 state (and the MMX
/// registers, which share it): x87 instructions, FWAIT, and every `0F`
/// instruction but the SSE ones that only use XMM registers.
fn touches_fpu(op: &[u8]) -> bool {
    match op {
        [0xD8..=0xDF | 0x9B, ..] => true,
        [0x0F, second, ..] => !matches!(
            second,
            0x10..=0x17 | 0x28 | 0x29 | 0x2B | 0x2E | 0x2F | 0x50..=0x5F | 0xC2 | 0xC6
        ),
        _ => false,
    }
}

/// The length of the instruction at `eip` (in `page`, at EIP `page_eip`)
/// if blocks may run it through the whole interpreter: one that only
/// changes registers, flags, the FPU and SIMD state and memory, and goes on
/// to the next instruction (x87, MMX and SSE, bit operations, exchanges,
/// CLD/STD and the like, CLI and STI, string instructions), or a REP
/// string instruction, which stays put until its loop is done. Nothing
/// touching segments, control registers, ports or the TSC.
fn interpretable(page: &[u8], page_eip: u32, eip: u32) -> Option<u8> {
    let at = (eip - page_eip) as usize;
    let bytes = &page[at..];
    let mut i = 0;
    while let Some(&b) = bytes.get(i) {
        match b {
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3 => i += 1,
            _ => break,
        }
    }
    let op = *bytes.get(i)?;
    let ok = match op {
        0xD8..=0xDF | 0x9B => true,
        0x98 | 0x99 | 0x9E | 0x9F | 0xF5 | 0xF8 | 0xF9 | 0xFA | 0xFB | 0xFC | 0xFD => true,
        0x86 | 0x87 | 0x91..=0x97 | 0xC9 => true,
        // String instructions but INS and OUTS (port I/O). A REP one runs
        // a slice of its loop per run, as a step does, and the block
        // leaves at it while it is not done (see `REPEAT`).
        0xA4..=0xA7 | 0xAA..=0xAF => true,
        0x0F => matches!(
            *bytes.get(i + 1)?,
            0x10..=0x18
                | 0x1F
                | 0x28..=0x2F
                | 0x50..=0x7F
                | 0xA3..=0xA5
                | 0xAB..=0xAE
                | 0xB0
                | 0xB1
                | 0xB3
                | 0xBA..=0xBD
                | 0xC0..=0xC6
                | 0xC8..=0xCF
                | 0xD0..=0xFF
        ),
        _ => false,
    };
    if !ok {
        return None;
    }
    let d = crate::disassemble(bytes, eip, true);
    let len = u8::try_from(d.len).ok()?;
    (d.text != "(bad)" && at + d.len <= page.len()).then_some(len)
}

/// A compiled block (or a marker that nothing compiles at its address).
#[derive(Debug)]
struct Block {
    /// None for the marker.
    id: Option<BlockId>,
    phys: u32,
    eip: u32,
    /// The code segment's limit it was compiled for.
    limit: u32,
    count: usize,
    /// Link exits of other blocks that jump here.
    incoming: Vec<LinkId>,
    live: bool,
}

/// What the JIT has done, for tuning: counts since it was turned on.
#[derive(Debug, Clone, Copy, Default)]
pub struct JitStats {
    /// Blocks compiled (markers of uncompilable addresses included).
    pub compiled: u64,
    /// Blocks dropped because their page was written.
    pub dropped: u64,
    /// Times the arena filled up and was emptied.
    pub flushes: u64,
    /// Blocks entered from the dispatch loop (chained ones not counted).
    pub entries: u64,
    /// Instructions run in blocks.
    pub instructions: u64,
    /// Instructions the interpreter ran while the JIT was on.
    pub interpreted: u64,
    /// Why the dispatch loop gave the CPU back to the interpreter: a
    /// device access, a fault, too little budget, no block at EIP (an
    /// instruction blocks do not compile), EIP not in RAM or not in the
    /// TLB, and a state blocks do not run in (interrupt, segments, mode).
    pub stops: u64,
    /// See [`JitStats::stops`].
    pub faults: u64,
    /// See [`JitStats::stops`].
    pub refused: u64,
    /// See [`JitStats::stops`].
    pub uncompiled: u64,
    /// See [`JitStats::stops`].
    pub no_code: u64,
    /// See [`JitStats::stops`].
    pub not_now: u64,
    /// Cycles skipped in spin loops (see [`Cpu::set_idle_skip`]).
    pub skipped: u64,
}

/// The JIT's caches and code, kept by the CPU while it is on.
pub(crate) struct Jit {
    stats: JitStats,
    arena: Arena,
    state: Vec<u64>,
    blocks: Vec<Block>,
    map: HashMap<(u32, u32), usize>,
    /// Direct-mapped cache in front of `map`: block index + 1.
    lookup: Box<[u32]>,
    /// The blocks on each physical page.
    pages: HashMap<u32, Vec<usize>>,
    /// Whether each page of RAM holds blocks.
    code: Vec<bool>,
    /// Instructions blocks run through `EXEC`, by their entry number.
    execs: Vec<Exec>,
    /// Pages written while holding blocks, to drop them.
    stale: Vec<u32>,
    /// A CPU used only to decode.
    decoder: Box<Cpu>,
    /// The RAM size the blocks are compiled for.
    ram_len: usize,
    /// The state at the last block exit of the dispatch loop that wrote
    /// nothing, if the one before it wrote nothing either.
    spin: Option<Spin>,
    /// What the dispatch table's entries were registered under (see
    /// [`DispatchKey`]).
    dispatch_key: Option<DispatchKey>,
    /// Times the dispatch loop met each address with no block, until
    /// [`COMPILE_AFTER`].
    visits: HashMap<(u32, u32), u8>,
    /// The dispatch loop left an address to the interpreter: it runs up
    /// to a block's worth of instructions there.
    cold: bool,
    /// The bus's [`Bus::ram_epoch`] the fast entries were made in.
    ram_epoch: u64,
}

/// What a block found in the dispatch table relies on beyond what blocks
/// check themselves: the mapping of its EIP (the TLB's generation) and the
/// segments and mode the dispatch loop checks before entering. The table
/// is emptied when it changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DispatchKey {
    tlb: u32,
    cs: crate::Segment,
    ss: crate::Segment,
    ds: crate::Segment,
    es: crate::Segment,
    cr0: u32,
    cpl: u8,
}

impl std::fmt::Debug for Jit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Jit")
            .field("arena", &self.arena)
            .field("blocks", &self.blocks.len())
            .finish_non_exhaustive()
    }
}

/// The CPU's JIT switch and, while on, its state. Cloning a CPU keeps the
/// switch and drops the caches.
#[derive(Debug)]
pub(crate) struct JitCell {
    pub(crate) enabled: bool,
    /// Skip time in spin loops (see [`Cpu::set_idle_skip`]).
    pub(crate) skip_idle: bool,
    pub(crate) jit: Option<Box<Jit>>,
}

impl Default for JitCell {
    fn default() -> Self {
        Self { enabled: false, skip_idle: true, jit: None }
    }
}

impl Clone for JitCell {
    fn clone(&self) -> Self {
        Self { enabled: self.enabled, skip_idle: self.skip_idle, jit: None }
    }
}

/// The state at a block exit, to recognize a loop iteration that changed
/// nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Spin {
    eip: u32,
    regs: [u32; 8],
    eflags: u32,
}

/// The most cycles skipped at once in a loop spinning on a device, whose
/// value may depend on the time itself: less than the shortest window a
/// poll could miss (the NV2A's horizontal blank, about 4,600 cycles).
const SPIN_SKIP: u64 = 2048;

impl Jit {
    fn new() -> Result<Self, xbox_jit::Error> {
        Ok(Self {
            stats: JitStats::default(),
            arena: Arena::new(ARENA_BYTES)?,
            state: vec![0; slot::COUNT],
            blocks: Vec::new(),
            map: HashMap::new(),
            lookup: vec![0; LOOKUP].into_boxed_slice(),
            pages: HashMap::new(),
            code: Vec::new(),
            execs: Vec::new(),
            stale: Vec::new(),
            decoder: Box::new(Cpu::new()),
            ram_len: 0,
            spin: None,
            dispatch_key: None,
            visits: HashMap::new(),
            cold: false,
            ram_epoch: 0,
        })
    }

    /// Drops every block.
    fn clear(&mut self) {
        self.stats.flushes += 1;
        self.arena.clear();
        self.blocks.clear();
        self.map.clear();
        self.lookup.fill(0);
        self.pages.clear();
        self.code.fill(false);
        self.execs.clear();
        self.stale.clear();
        self.visits.clear();
    }

    fn slot(phys: u32, eip: u32) -> usize {
        ((phys ^ (phys >> 12) ^ eip.rotate_left(7)) as usize) & (LOOKUP - 1)
    }

    /// The block for `phys` and `eip`, if compiled.
    fn find(&mut self, phys: u32, eip: u32, limit: u32) -> Option<usize> {
        let s = Self::slot(phys, eip);
        if let Some(i) = self.lookup[s].checked_sub(1) {
            let b = &self.blocks[i as usize];
            if b.phys == phys && b.eip == eip && b.live && b.limit == limit {
                return Some(i as usize);
            }
        }
        let i = *self.map.get(&(phys, eip))?;
        if self.blocks[i].limit != limit {
            return None;
        }
        self.lookup[s] = i as u32 + 1;
        Some(i)
    }

    /// Notes a write of `len` bytes at physical `addr` by a device.
    fn note_range(&mut self, addr: u32, len: u32) {
        if len == 0 {
            return;
        }
        let last = u64::from(addr) + u64::from(len) - 1;
        for page in u64::from(addr) >> 12..=last >> 12 {
            if self.code.get(page as usize).copied().unwrap_or(false) {
                self.stale.push(page as u32);
            }
        }
    }

    /// Drops the blocks of the pages noted as written.
    fn apply_stale(&mut self) {
        if !self.stale.is_empty() {
            // Dropped blocks may be in the dispatch table.
            self.arena.clear_dispatch();
        }
        while let Some(page) = self.stale.pop() {
            let Some(list) = self.pages.remove(&page) else { continue };
            for i in list {
                let b = &mut self.blocks[i];
                if !b.live {
                    continue;
                }
                b.live = false;
                self.stats.dropped += 1;
                for link in std::mem::take(&mut b.incoming) {
                    self.arena.unlink(link);
                }
                self.map.remove(&(b.phys, b.eip));
            }
            if let Some(c) = self.code.get_mut(page as usize) {
                *c = false;
            }
        }
    }

    /// Decodes the instruction at `eip`, `page` being the bytes of its
    /// page at EIP `page_eip`: `None` if it is not one the decoded path
    /// handles or does not end inside the page.
    fn decode(&mut self, page: &[u8], page_eip: u32, eip: u32) -> Option<Decoded> {
        let mut bus = CodeBus { bytes: page, base: 0, outside: false };
        let cpu = &mut *self.decoder;
        cpu.cr0 = cr0::PE | cr0::ET;
        cpu.segs[Seg::Cs as usize] = crate::Segment::flat_code(8);
        cpu.fetch = crate::cpu::FetchWindow {
            start: page_eip,
            len: 0x1000,
            delta: 0u32.wrapping_sub(page_eip),
            key: cpu.code_key(),
        };
        cpu.eip = eip;
        cpu.ilen = 0;
        cpu.p = Prefixes { opsize32: true, addr32: true, ..Prefixes::default() };
        let d = loop {
            let byte = cpu.fetch8(&mut bus).ok()?;
            match byte {
                0x26 => cpu.p.seg = Some(Seg::Es),
                0x2E => cpu.p.seg = Some(Seg::Cs),
                0x36 => cpu.p.seg = Some(Seg::Ss),
                0x3E => cpu.p.seg = Some(Seg::Ds),
                0x64 => cpu.p.seg = Some(Seg::Fs),
                0x65 => cpu.p.seg = Some(Seg::Gs),
                0x66 => {
                    cpu.p.opsize32 = false;
                    cpu.p.has66 = true;
                }
                0x67 => cpu.p.addr32 = false,
                0xF0 => cpu.p.lock = true,
                0xF2 => cpu.p.rep = Rep::Repne,
                0xF3 => cpu.p.rep = Rep::Repe,
                0x0F => {
                    let op = cpu.fetch8(&mut bus).ok()?;
                    break cpu.decode_op(&mut bus, true, op).ok()??;
                }
                _ => break cpu.decode_op(&mut bus, false, byte).ok()??,
            }
        };
        let end = u64::from(eip) + u64::from(d.len);
        (!bus.outside && end <= u64::from(page_eip) + 0x1000).then_some(d)
    }

    /// Compiles the block at `phys` and `eip` (in RAM `ram`), for a code
    /// segment of limit `limit`, and returns its index.
    fn compile(&mut self, cpu: &mut Cpu, ram: &[u8], phys: u32, eip: u32) -> usize {
        let limit = cpu.segs[Seg::Cs as usize].limit;
        let page_phys = phys & !0xFFF;
        let page_eip = eip & !0xFFF;
        let page = &ram[page_phys as usize..page_phys as usize + 0x1000];
        let mut list = Vec::new();
        let mut at = eip;
        // An STI must be followed in its block by the next instruction
        // (which runs in its interrupt shadow), and the block then ends
        // without chaining, so the dispatch loop looks at interrupts.
        let mut sti = false;
        // The next page, if the last instruction runs on into it.
        let mut cross = None;
        while list.len() < MAX_INSNS {
            let (d, raw) = match self.decode(page, page_eip, at) {
                Some(d) => (d, false),
                None => match interpretable(page, page_eip, at) {
                    Some(len) => (raw_decoded(len), true),
                    None => match self.crossing(cpu, ram, page, page_eip, at) {
                        Some((len, next)) => {
                            cross = Some(next);
                            (raw_decoded(len), true)
                        }
                        None => break,
                    },
                },
            };
            let insn = Insn { d, eip: at };
            // Bytes past the limit, or a jump there, fault: the
            // interpreter's business.
            if insn.next().wrapping_sub(1) > limit || insn.next() < at {
                break;
            }
            let target = match d.kind {
                Kind::Jcc(_) | Kind::Jmp | Kind::Call => insn.next().wrapping_add(d.imm),
                _ => 0,
            };
            if target > limit {
                break;
            }
            let how = if raw { How::Exec } else { lower::how(&d) };
            let opcode = first_opcode(page, page_eip, at);
            if raw && opcode == Some(0xFB) && list.len() + 2 > MAX_INSNS {
                break;
            }
            let exec = match how {
                How::Not => break,
                How::Inline => None,
                How::Exec => {
                    if self.execs.len() >= MAX_EXECS {
                        break;
                    }
                    // The FPU and SIMD state is not compared. (An
                    // instruction running into the next page may have its
                    // opcode there.)
                    let pure = cross.is_none()
                        && !matches!(d.kind, Kind::X87(_) | Kind::MovQ(_))
                        && (!raw || !matches!(opcode, Some(0xD8..=0xDF | 0x9B | 0x0F)));
                    let fpu = cross.is_some()
                        || matches!(d.kind, Kind::X87(_) | Kind::MovQ(_))
                        || (raw && touches_fpu(opcode_bytes(page, page_eip, at)));
                    self.execs.push(Exec { insn, raw, pure, fpu, cross });
                    Some(self.execs.len() as u32 - 1)
                }
            };
            let repeat = raw
                && matches!(opcode, Some(0xA4..=0xA7 | 0xAA..=0xAF))
                && prefixes(page, page_eip, at).iter().any(|&p| p == 0xF2 || p == 0xF3);
            list.push(Compiled { insn, exec, redo: cross.is_some(), repeat });
            at = insn.next();
            if cross.is_some() {
                break;
            }
            if sti {
                // The STI's next instruction: the block ends with it.
                sti = false;
                break;
            }
            sti = raw && opcode == Some(0xFB);
            if lower::ends_block(&d) || at & 0xFFF == 0 {
                break;
            }
        }
        if sti {
            // The STI's next instruction did not compile: leave the STI to
            // the interpreter too.
            list.pop();
        }
        let unchained = list.iter().any(|c| {
            c.exec.is_some_and(|e| {
                first_opcode(page, page_eip, self.execs[e as usize].insn.eip) == Some(0xFB)
            })
        });
        let id = if list.is_empty() {
            None
        } else {
            let lowered = lower::lower(&list, limit, unchained);
            let layout = Layout { slots: slot::COUNT, memory: self.ram_len, second: FAST_BYTES };
            match self.arena.add(&lowered.ops, layout) {
                Ok(id) => {
                    map_block(&self.arena, id, eip, list.len(), || {
                        list.iter()
                            .map(|c| {
                                let at = (c.insn.eip - page_eip) as usize;
                                let d = crate::disassemble(&page[at..], c.insn.eip, true);
                                let how = if c.exec.is_some() { "*" } else { " " };
                                format!("    {:08x}{how} {}", c.insn.eip, d.text)
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                    });
                    Some(id)
                }
                Err(xbox_jit::Error::Full) => {
                    // Start again with an empty arena (the EXEC entries
                    // went with it: compile anew).
                    self.clear();
                    return self.compile(cpu, ram, phys, eip);
                }
                Err(e) => panic!("the x86 front end produced a block the backend refuses: {e}"),
            }
        };
        let index = self.blocks.len();
        self.stats.compiled += 1;
        self.blocks.push(Block {
            id,
            phys,
            eip,
            limit,
            count: list.len(),
            incoming: Vec::new(),
            live: true,
        });
        self.map.insert((phys, eip), index);
        self.lookup[Self::slot(phys, eip)] = index as u32 + 1;
        // Writes to the block's pages drop it.
        for page in std::iter::once(page_phys).chain(cross) {
            let page_number = page >> 12;
            self.pages.entry(page_number).or_default().push(index);
            let code = &mut self.code[page_number as usize];
            if !*code {
                *code = true;
                // Writes to the page must reach the helper from now on.
                cpu.tlb.drop_fast_writes(page);
            }
        }
        index
    }

    /// The length of the instruction at `eip`, near the end of `page` (at
    /// EIP `page_eip`, in RAM `ram`), and the physical page it runs on
    /// into, if it does and blocks may end with it: one the decoded path
    /// handles that goes on to the next instruction. The whole interpreter
    /// runs it, from its bytes, as a step would; the block checks that the
    /// next page is still mapped there first (else the interpreter takes
    /// over before it), and writes to either page drop the block. A loop
    /// in the boot's kernel had such an instruction in it: blocks stopped
    /// there 262,000 times in 400 ms.
    fn crossing(
        &mut self,
        cpu: &Cpu,
        ram: &[u8],
        page: &[u8],
        page_eip: u32,
        eip: u32,
    ) -> Option<(u8, u32)> {
        // The longest instruction is 15 bytes.
        if eip - page_eip < 0x1000 - 15 {
            return None;
        }
        let next_eip = page_eip.checked_add(0x1000)?;
        let next = cpu.code_phys_of(next_eip)?;
        let next_bytes = ram.get(next as usize..next as usize + 0x1000)?;
        // The two halves around the boundary, as one page for the decoder.
        let mut both = [0u8; 0x1000];
        both[..0x800].copy_from_slice(&page[0x800..]);
        both[0x800..].copy_from_slice(&next_bytes[..0x800]);
        let d = self.decode(&both, page_eip + 0x800, eip)?;
        let crosses = eip + u32::from(d.len) > next_eip;
        (crosses && !lower::ends_block(&d) && lower::how(&d) != How::Not).then_some((d.len, next))
    }
}

/// The bytes of one page of code, for the decoder.
struct CodeBus<'a> {
    bytes: &'a [u8],
    base: u32,
    /// A read fell outside the page.
    outside: bool,
}

impl Bus for CodeBus<'_> {
    fn read8(&mut self, addr: u32) -> u8 {
        match self.bytes.get(addr.wrapping_sub(self.base) as usize) {
            Some(&b) => b,
            None => {
                self.outside = true;
                0
            }
        }
    }
    fn read16(&mut self, addr: u32) -> u16 {
        u16::from(self.read8(addr)) | (u16::from(self.read8(addr.wrapping_add(1))) << 8)
    }
    fn read32(&mut self, addr: u32) -> u32 {
        u32::from(self.read16(addr)) | (u32::from(self.read16(addr.wrapping_add(2))) << 16)
    }
    fn write8(&mut self, _addr: u32, _value: u8) {
        self.outside = true;
    }
    fn write16(&mut self, _addr: u32, _value: u16) {
        self.outside = true;
    }
    fn write32(&mut self, _addr: u32, _value: u32) {
        self.outside = true;
    }
    fn io_read8(&mut self, _port: u16) -> u8 {
        0
    }
    fn io_read16(&mut self, _port: u16) -> u16 {
        0
    }
    fn io_read32(&mut self, _port: u16) -> u32 {
        0
    }
    fn io_write8(&mut self, _port: u16, _value: u8) {}
    fn io_write16(&mut self, _port: u16, _value: u16) {}
    fn io_write32(&mut self, _port: u16, _value: u32) {}
}

/// Any bus, behind one type for the JIT (see [`Cpu::run_jit`]).
pub(crate) struct DynBus<'a>(pub(crate) &'a mut dyn Bus);

impl Bus for DynBus<'_> {
    fn read8(&mut self, addr: u32) -> u8 {
        self.0.read8(addr)
    }
    fn read16(&mut self, addr: u32) -> u16 {
        self.0.read16(addr)
    }
    fn read32(&mut self, addr: u32) -> u32 {
        self.0.read32(addr)
    }
    fn write8(&mut self, addr: u32, value: u8) {
        self.0.write8(addr, value);
    }
    fn write16(&mut self, addr: u32, value: u16) {
        self.0.write16(addr, value);
    }
    fn write32(&mut self, addr: u32, value: u32) {
        self.0.write32(addr, value);
    }
    fn code(&mut self, addr: u32) -> Option<&[u8]> {
        self.0.code(addr)
    }
    fn ram(&mut self) -> Option<&mut [u8]> {
        self.0.ram()
    }
    fn set_now(&mut self, cycles: u64) {
        self.0.set_now(cycles);
    }
    fn needs_service(&mut self) -> bool {
        self.0.needs_service()
    }
    fn stop_after_device(&mut self, interrupts: bool) -> bool {
        self.0.stop_after_device(interrupts)
    }
    fn device_writes(&mut self, f: &mut dyn FnMut(u32, u32)) {
        self.0.device_writes(f);
    }
    fn ram_epoch(&mut self) -> u64 {
        self.0.ram_epoch()
    }
    fn settle(&mut self, addr: u32, len: u32) {
        self.0.settle(addr, len);
    }
    fn io_read8(&mut self, port: u16) -> u8 {
        self.0.io_read8(port)
    }
    fn io_read16(&mut self, port: u16) -> u16 {
        self.0.io_read16(port)
    }
    fn io_read32(&mut self, port: u16) -> u32 {
        self.0.io_read32(port)
    }
    fn io_write8(&mut self, port: u16, value: u8) {
        self.0.io_write8(port, value);
    }
    fn io_write16(&mut self, port: u16, value: u16) {
        self.0.io_write16(port, value);
    }
    fn io_write32(&mut self, port: u16, value: u32) {
        self.0.io_write32(port, value);
    }
    fn intr(&mut self) -> bool {
        self.0.intr()
    }
    fn acknowledge_interrupt(&mut self) -> u8 {
        self.0.acknowledge_interrupt()
    }
}

/// A bus that notes what the CPU does through it while blocks exist:
/// writes to pages holding blocks, and any access outside RAM (a device).
pub(crate) struct Watch<'a, B: Bus> {
    bus: &'a mut B,
    code: &'a [bool],
    ram_len: u32,
    stale: &'a mut Vec<u32>,
    /// A device was accessed.
    device: bool,
    /// A page holding blocks was written.
    wrote_code: bool,
    /// RAM was written.
    wrote: bool,
    /// The time to tell the bus before the first device access, if not
    /// told yet.
    now: Option<u64>,
}

impl<'a, B: Bus> Watch<'a, B> {
    /// Whether the instruction that went through this bus must end the
    /// run of blocks: it wrote code, or a device it touched raised an
    /// interrupt the CPU would take (with IF, `if_set`) or wants the run
    /// loop's attention. Otherwise blocks go on, as the interpreter would
    /// have stepped on with nothing to do in between.
    fn must_stop(&mut self, if_set: bool) -> bool {
        self.wrote_code || (self.device && self.bus.stop_after_device(if_set))
    }

    /// A watching bus; `now`, if given, is told to the bus before the
    /// first device access.
    fn new(
        bus: &'a mut B,
        code: &'a [bool],
        ram_len: usize,
        stale: &'a mut Vec<u32>,
        now: Option<u64>,
    ) -> Self {
        let ram_len = u32::try_from(ram_len).unwrap_or(u32::MAX);
        Self { bus, code, ram_len, stale, device: false, wrote_code: false, wrote: false, now }
    }

    /// Before a device access.
    #[inline]
    fn device(&mut self) {
        self.device = true;
        if let Some(now) = self.now.take() {
            self.bus.set_now(now);
        }
    }

    #[inline]
    fn read(&mut self, addr: u32) {
        if addr >= self.ram_len {
            self.device();
        }
    }

    #[inline]
    fn write(&mut self, addr: u32) {
        self.wrote = true;
        if addr >= self.ram_len {
            self.device();
        } else if self.code.get((addr >> 12) as usize).copied().unwrap_or(false) {
            self.wrote_code = true;
            self.stale.push(addr >> 12);
        }
    }
}

impl<B: Bus> Bus for Watch<'_, B> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.read(addr);
        self.bus.read8(addr)
    }
    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        self.read(addr);
        self.bus.read16(addr)
    }
    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        self.read(addr);
        self.bus.read32(addr)
    }
    #[inline]
    fn write8(&mut self, addr: u32, value: u8) {
        self.write(addr);
        self.bus.write8(addr, value);
    }
    #[inline]
    fn write16(&mut self, addr: u32, value: u16) {
        self.write(addr);
        self.bus.write16(addr, value);
    }
    #[inline]
    fn write32(&mut self, addr: u32, value: u32) {
        self.write(addr);
        self.bus.write32(addr, value);
    }
    #[inline]
    fn code(&mut self, addr: u32) -> Option<&[u8]> {
        self.bus.code(addr)
    }
    fn ram(&mut self) -> Option<&mut [u8]> {
        self.bus.ram()
    }
    fn set_now(&mut self, cycles: u64) {
        self.bus.set_now(cycles);
    }
    fn device_writes(&mut self, f: &mut dyn FnMut(u32, u32)) {
        self.bus.device_writes(f);
    }
    fn ram_epoch(&mut self) -> u64 {
        self.bus.ram_epoch()
    }
    fn settle(&mut self, addr: u32, len: u32) {
        self.bus.settle(addr, len);
    }
    fn needs_service(&mut self) -> bool {
        self.bus.needs_service()
    }
    fn stop_after_device(&mut self, interrupts: bool) -> bool {
        self.bus.stop_after_device(interrupts)
    }
    fn io_read8(&mut self, port: u16) -> u8 {
        self.device();
        self.bus.io_read8(port)
    }
    fn io_read16(&mut self, port: u16) -> u16 {
        self.device();
        self.bus.io_read16(port)
    }
    fn io_read32(&mut self, port: u16) -> u32 {
        self.device();
        self.bus.io_read32(port)
    }
    fn io_write8(&mut self, port: u16, value: u8) {
        self.device();
        self.bus.io_write8(port, value);
    }
    fn io_write16(&mut self, port: u16, value: u16) {
        self.device();
        self.bus.io_write16(port, value);
    }
    fn io_write32(&mut self, port: u16, value: u32) {
        self.device();
        self.bus.io_write32(port, value);
    }
    #[inline]
    fn intr(&mut self) -> bool {
        self.bus.intr()
    }
    fn acknowledge_interrupt(&mut self) -> u8 {
        self.bus.acknowledge_interrupt()
    }
}

/// What a running block's helpers work on.
struct Ctx<'a, B: Bus> {
    cpu: &'a mut Cpu,
    bus: &'a mut B,
    state: &'a mut [u64],
    execs: &'a [Exec],
    code: &'a [bool],
    stale: &'a mut Vec<u32>,
    ram_len: usize,
    /// The fault a helper met.
    fault: Option<Fault>,
    /// The time of the instruction a helper is running, told to the bus
    /// before a device access.
    now: u64,
    /// The cycle count and budget when the run started.
    start_cycles: u64,
    budget: u64,
}

/// A helper's result bits.
const STOP: u64 = 1 << 32;
const FAULTED: u64 = 1 << 33;
/// The instruction did not run: the block leaves it to the interpreter
/// (also has [`FAULTED`]'s bit clear, so blocks test it first).
const REDO: u64 = 1 << 34;
/// A REP string instruction ran a slice of its loop but is not done: the
/// block leaves at it, counted as run (as a step of the interpreter).
const REPEAT: u64 = 1 << 35;

impl<B: Bus> Context for Ctx<'_, B> {
    fn state(&mut self) -> &mut [u64] {
        self.state
    }
    fn memory(&mut self) -> &mut [u8] {
        self.bus.ram().expect("blocks run only on a bus with RAM")
    }
    fn second(&mut self) -> &mut [u8] {
        &mut self.cpu.tlb.fast
    }
    fn call(&mut self, helper: u64, args: [u64; 3]) -> u64 {
        let meta = args[2];
        // The time of the instruction: the run's start, plus what ran
        // before its block, plus its index.
        let (index, count) = ((meta >> 8) & 0xFF, (meta >> 16) & 0xFF);
        let ran = self.budget - self.state[slot::BUDGET];
        self.now = self.start_cycles + ran - count + index;
        match helper as u32 {
            helper::LOAD => self.load(args[0] as u32, size_of(meta)),
            helper::STORE => self.store(args[0] as u32, size_of(meta), args[1] as u32),
            _ => self.exec(args[0] as usize),
        }
    }
}

/// The access size in a meta word.
fn size_of(meta: u64) -> Size {
    match meta & 0xFF {
        1 => Size::Byte,
        2 => Size::Word,
        _ => Size::Dword,
    }
}

impl<B: Bus> Ctx<'_, B> {
    fn load(&mut self, linear: u32, size: Size) -> u64 {
        let (cpu, code, ram_len) = (&mut *self.cpu, self.code, self.ram_len);
        let mut w = Watch::new(&mut *self.bus, code, ram_len, &mut *self.stale, Some(self.now));
        match cpu.read_linear(&mut w, linear, size, false) {
            Ok(v) => {
                let stop = w.must_stop(cpu.flags.other & eflags::IF != 0);
                if w.device {
                    self.state[slot::DEVICE] = 1;
                }
                fill_fast(cpu, code, ram_len, linear, size, false);
                u64::from(v) | if stop { STOP } else { 0 }
            }
            Err(f) => {
                self.fault = Some(f);
                FAULTED
            }
        }
    }

    fn store(&mut self, linear: u32, size: Size, value: u32) -> u64 {
        let (cpu, code, ram_len) = (&mut *self.cpu, self.code, self.ram_len);
        let mut w = Watch::new(&mut *self.bus, code, ram_len, &mut *self.stale, Some(self.now));
        match cpu.write_linear(&mut w, linear, size, value, false) {
            Ok(()) => {
                let stop = w.must_stop(cpu.flags.other & eflags::IF != 0);
                if w.device {
                    self.state[slot::DEVICE] = 1;
                }
                fill_fast(cpu, code, ram_len, linear, size, true);
                if stop { STOP } else { 0 }
            }
            Err(f) => {
                self.fault = Some(f);
                FAULTED
            }
        }
    }

    /// Runs `EXEC` entry `id` on the CPU, from and back to the slots.
    fn exec(&mut self, id: usize) -> u64 {
        let Exec { insn, raw, pure, fpu, cross } = self.execs[id];
        let cpu = &mut *self.cpu;
        if let Some(next) = cross {
            // The next page must be where it was: else the interpreter
            // runs the instruction, and none of it has run here.
            let next_eip = (insn.eip & !0xFFF).wrapping_add(0x1000);
            if cpu.code_phys_of(next_eip) != Some(next) {
                return REDO;
            }
        }
        if fpu {
            fpu_from_slots(cpu, self.state);
        }
        for (r, v) in cpu.regs.iter_mut().zip(&self.state[slot::REGS..slot::REGS + 8]) {
            *r = *v as u32;
        }
        load_flags(cpu, self.state);
        cpu.start_eip = insn.eip;
        let (code, ram_len) = (self.code, self.ram_len);
        let mut w = Watch::new(&mut *self.bus, code, ram_len, &mut *self.stale, Some(self.now));
        let result = if raw {
            // The whole interpreter, from the instruction's bytes, as a
            // step would (the fetch window is checked as there).
            cpu.eip = insn.eip;
            if cpu.fetch.key != cpu.code_key() {
                cpu.fetch.len = 0;
            }
            let result = cpu.execute(&mut w);
            assert!(
                result.is_err() || cpu.eip == insn.next() || cpu.eip == insn.eip,
                "an interpreted instruction at {:#x} went to {:#x}, not on",
                insn.eip,
                cpu.eip
            );
            result
        } else {
            // An x87 or MMX access to flat memory: its page goes in the fast TLB
            // after it, as a block's own loads and stores put theirs, so
            // the inline path finds it next time (pages only x87
            // instructions touch would miss it for ever).
            let x87_access = match (insn.d.kind, insn.d.rm) {
                (Kind::X87(op), crate::decode::Form::Mem(m))
                    if m.addr32 && matches!(m.seg, Seg::Ds | Seg::Es | Seg::Ss) =>
                {
                    let store = matches!(op, 0xD9 | 0xDD) && matches!(insn.d.reg, 2 | 3);
                    Some((cpu.effective(&m), store))
                }
                (Kind::MovQ(op), crate::decode::Form::Mem(m))
                    if m.addr32 && matches!(m.seg, Seg::Ds | Seg::Es | Seg::Ss) =>
                {
                    Some((cpu.effective(&m), op != 0x6F))
                }
                _ => None,
            };
            cpu.p = insn.d.p;
            cpu.ilen = insn.d.len;
            cpu.eip = insn.next();
            let result = cpu.run_decoded(&mut w, &insn.d);
            if let (Ok(()), Some((linear, store))) = (&result, x87_access) {
                fill_fast(cpu, code, ram_len, linear, Size::Dword, store);
            }
            result
        };
        if fpu {
            // Whatever happened, the slots hold the CPU's x87 state again.
            fpu_to_slots(cpu, self.state);
        }
        match result {
            Ok(()) => {
                let stop = w.must_stop(cpu.flags.other & eflags::IF != 0);
                for (s, r) in self.state[slot::REGS..slot::REGS + 8].iter_mut().zip(&cpu.regs) {
                    *s = u64::from(*r);
                }
                self.state[slot::FLAG_AUX] = u64::from(cpu.flags.arith());
                self.state[slot::FLAG_OP] = u64::from(lazy::EXPLICIT);
                if w.wrote || !pure {
                    self.state[slot::WROTE] = 1;
                }
                if w.device {
                    self.state[slot::DEVICE] = 1;
                }
                // A REP loop not done (only those stay at their EIP).
                let repeat = if raw && cpu.eip == insn.eip { REPEAT } else { 0 };
                repeat | if stop { STOP } else { 0 }
            }
            Err(f) => {
                self.fault = Some(f);
                FAULTED
            }
        }
    }
}

/// With `XBOX_JIT_MAP` set to a file name, notes each compiled block in
/// it, a line each: its host code's address and length (hex), the guest
/// EIP and the instruction count (with `XBOX_JIT_MAP_CODE` set too, then
/// its instructions, indented, `*` marking those with an `EXEC` path); for
/// mapping a profile's samples in generated code back to guest code.
fn map_block(arena: &Arena, id: BlockId, eip: u32, count: usize, text: impl FnOnce() -> String) {
    use std::io::Write;
    static MAP: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> =
        std::sync::OnceLock::new();
    let map = MAP.get_or_init(|| {
        let path = std::env::var_os("XBOX_JIT_MAP")?;
        std::fs::File::create(path).ok().map(std::sync::Mutex::new)
    });
    if let Some(file) = map {
        let (address, len) = arena.code_range(id);
        if let Ok(mut f) = file.lock() {
            let _ = writeln!(f, "{address:x} {len:x} {eip:08x} {count}");
            if std::env::var_os("XBOX_JIT_MAP_CODE").is_some() {
                let _ = writeln!(f, "{}", text());
            }
        }
    }
}

/// Copies the CPU's x87 state to the slots, which then hold it (not
/// dirty).
fn fpu_to_slots(cpu: &Cpu, state: &mut [u64]) {
    let f = &cpu.fpu;
    for (i, r) in f.regs.iter().enumerate() {
        state[slot::FPU_M + i] = r.m;
        state[slot::FPU_SE + i] = u64::from(r.se);
    }
    for (i, r) in f.regs.iter().enumerate() {
        state[slot::FPU_D + i] = r.to_f64().to_bits();
    }
    state[slot::FPU_D_DIRTY] = 0;
    state[slot::FPU_TOP] = u64::from(f.top);
    state[slot::FPU_EMPTY] = u64::from(f.empty);
    state[slot::FPU_SW] = u64::from(f.sw);
    let ok = cpu.fpu_available().is_ok();
    state[slot::FPU_OK] = u64::from(ok);
    state[slot::FPU_FAST] = u64::from(ok && f.sw & crate::x87::sw::ES == 0 && f.cw & 0x3F == 0x3F);
    state[slot::FPU_DIRTY] = 0;
    state[slot::FPU_FIP] = u64::from(f.fip);
    state[slot::FPU_FOP] = u64::from(f.fop);
    state[slot::FPU_FDP] = u64::from(f.fdp);
    state[slot::FPU_FCS] = u64::from(f.fcs);
    state[slot::FPU_FDS] = u64::from(f.fds);
}

/// Takes the slots' x87 state back into the CPU if a block changed it.
fn fpu_from_slots(cpu: &mut Cpu, state: &mut [u64]) {
    if state[slot::FPU_DIRTY] == 0 {
        return;
    }
    state[slot::FPU_DIRTY] = 0;
    let doubles = std::mem::take(&mut state[slot::FPU_D_DIRTY]);
    let selector = |cpu: &Cpu, v: u64| {
        if v & slot::FPU_SEG != 0 { cpu.segs[(v & 7) as usize].selector } else { v as u16 }
    };
    let (fcs, fds) = (selector(cpu, state[slot::FPU_FCS]), selector(cpu, state[slot::FPU_FDS]));
    let f = &mut cpu.fpu;
    for (i, r) in f.regs.iter_mut().enumerate() {
        r.m = state[slot::FPU_M + i];
        r.se = state[slot::FPU_SE + i] as u16;
    }
    for (i, r) in f.regs.iter_mut().enumerate() {
        if doubles >> i & 1 != 0 {
            *r = crate::x87::f80::F80::from_f64(f64::from_bits(state[slot::FPU_D + i]));
        }
    }
    f.top = state[slot::FPU_TOP] as u8 & 7;
    f.empty = state[slot::FPU_EMPTY] as u8;
    f.sw = state[slot::FPU_SW] as u16;
    f.fip = state[slot::FPU_FIP] as u32;
    f.fop = state[slot::FPU_FOP] as u16;
    f.fdp = state[slot::FPU_FDP] as u32;
    (f.fcs, f.fds) = (fcs, fds);
}

/// Sets the CPU's arithmetic flags from the slots.
fn load_flags(cpu: &mut Cpu, state: &[u64]) {
    let code = state[slot::FLAG_OP];
    let size = match state[slot::FLAG_SIZE] {
        1 => Size::Byte,
        2 => Size::Word,
        _ => Size::Dword,
    };
    let field = |s: usize| state[s] as u32;
    cpu.flags.set_lazy(
        code as u8,
        size,
        field(slot::FLAG_RES),
        field(slot::FLAG_A),
        field(slot::FLAG_B),
        field(slot::FLAG_AUX),
    );
}

/// Fills the fast TLB entry for a `size` access at `linear` that just
/// went through, if it is wholly in one page of RAM (and, for a write, a
/// page without blocks).
fn fill_fast(cpu: &mut Cpu, code: &[bool], ram_len: usize, linear: u32, size: Size, write: bool) {
    if (linear & 0xFFF) + size.bytes() > 0x1000 {
        return;
    }
    let page = if cpu.cr0 & cr0::PG == 0 {
        linear & !0xFFF
    } else {
        match cpu.tlb.lookup(linear, write) {
            Some(page) => page,
            None => return,
        }
    };
    if page as usize + 0x1000 > ram_len {
        return;
    }
    if write && code.get((page >> 12) as usize).copied().unwrap_or(true) {
        return;
    }
    cpu.tlb.set_fast(linear, page, write);
}

impl Cpu {
    /// Turns the JIT on or off. It is off by default; with it on,
    /// [`Cpu::run`] and [`Cpu::run_jit`] run compiled blocks where they
    /// can, with the same results as the interpreter.
    pub fn set_jit(&mut self, on: bool) {
        self.jit.enabled = on;
        if !on {
            self.jit.jit = None;
        }
    }

    /// Whether the JIT is on.
    #[must_use]
    pub fn jit_enabled(&self) -> bool {
        self.jit.enabled
    }

    /// With the JIT on, whether loops that spin waiting for a device or an
    /// interrupt skip time ahead instead of running every iteration (on by
    /// default). They then take fewer instructions than on the hardware
    /// for the same console time, so the run is no longer
    /// instruction-for-instruction the interpreter's; turn it off to
    /// compare the two.
    pub fn set_idle_skip(&mut self, on: bool) {
        self.jit.skip_idle = on;
    }

    /// Whether spin loops skip time (see [`Cpu::set_idle_skip`]).
    #[must_use]
    pub fn idle_skip(&self) -> bool {
        self.jit.skip_idle
    }

    /// How many blocks the JIT has compiled since it last emptied its
    /// cache.
    #[must_use]
    pub fn jit_blocks(&self) -> usize {
        self.jit.jit.as_ref().map_or(0, |j| j.blocks.len())
    }

    /// What the JIT has done, if it has run.
    #[must_use]
    pub fn jit_stats(&self) -> Option<JitStats> {
        self.jit.jit.as_ref().map(|j| j.stats)
    }

    /// Runs compiled blocks for at most `budget` (at least 1)
    /// instructions, stopping early where only the interpreter can go on
    /// (an instruction blocks do not compile, a device access, a fault
    /// delivered, an interrupt to take); where no block can run, steps the
    /// interpreter instead, as [`Cpu::step`]: once, or at code not
    /// compiled yet up to the next jump (at most a block's worth, within
    /// the budget). Returns how many steps that was (a faulting instruction
    /// counts, as in the interpreter). With the JIT off, it is one
    /// [`Cpu::step`].
    ///
    /// # Errors
    ///
    /// As [`Cpu::step`].
    pub fn run_jit<B: Bus>(&mut self, bus: &mut B, budget: u64) -> Result<u64, CpuError> {
        // The JIT sees every bus through one type: its code is compiled
        // once, and the interpreter's code for `B` is left as it was.
        self.run_jit_dyn(&mut DynBus(bus), budget)
    }

    /// [`Cpu::run_jit`] on any bus.
    #[inline(never)]
    fn run_jit_dyn(&mut self, bus: &mut DynBus<'_>, budget: u64) -> Result<u64, CpuError> {
        let ran = self.run_blocks(bus, budget)?;
        if ran > 0 {
            return Ok(ran);
        }
        // The interpreter, watched while blocks exist (not `step`, so the
        // interpreter's own loop stays its only caller and keeps it
        // inline).
        let Some(jit) = self.jit.jit.as_mut() else {
            self.step_inner(bus)?;
            return Ok(1);
        };
        if !std::mem::take(&mut jit.cold) {
            self.step_watched(bus)?;
            return Ok(1);
        }
        // An address not compiled yet: the interpreter runs on to the next
        // jump (an EIP outside the 15 bytes after the last), as a block
        // would, so the addresses met in between are not visits. As in a
        // block, devices are told the time, and a device access ends the
        // run (the caller looks at interrupts).
        let mut steps = 0;
        while steps < budget.clamp(1, COLD_RUN) {
            let eip = self.eip;
            let device = self.step_watched_at(bus, Some(self.cycles))?;
            steps += 1;
            if device || self.halted || self.eip.wrapping_sub(eip).wrapping_sub(1) >= 15 {
                break;
            }
        }
        Ok(steps)
    }

    /// The blocks of [`Cpu::run_jit`]; 0 when none could run.
    fn run_blocks<B: Bus>(&mut self, bus: &mut B, budget: u64) -> Result<u64, CpuError> {
        if !self.jit.enabled || budget == 0 {
            return Ok(0);
        }
        // The budget slot is signed.
        let budget = budget.min(1 << 40);
        let mut jit = match self.jit.jit.take() {
            Some(jit) => jit,
            None => match Jit::new() {
                Ok(jit) => Box::new(jit),
                Err(_) => {
                    // No backend here: the interpreter it is.
                    self.jit.enabled = false;
                    return Ok(0);
                }
            },
        };
        let result = self.jit_loop(&mut jit, bus, budget);
        self.jit.jit = Some(jit);
        result
    }

    /// Whether a block may start now.
    fn jit_can_enter<B: Bus>(&self, bus: &mut B) -> bool {
        let f = self.flags.other;
        if self.halted
            || self.shadow
            || f & (eflags::TF | eflags::VM) != 0
            || !self.protected()
            || self.cpl != 0
        {
            return false;
        }
        let flat = |s: &crate::Segment| s.base == 0 && s.limit == u32::MAX;
        // CS may have a limit (the kernel's ends at 3 GiB): blocks are
        // compiled for it.
        let cs = &self.segs[Seg::Cs as usize];
        if cs.base != 0 || !cs.big {
            return false;
        }
        for seg in [Seg::Ss, Seg::Ds, Seg::Es] {
            let s = &self.segs[seg as usize];
            if !flat(s) || !s.usable || !s.writable() || !s.readable() || s.expand_down() {
                return false;
            }
        }
        if !self.segs[Seg::Ss as usize].big {
            return false;
        }
        !(f & eflags::IF != 0 && bus.intr())
    }

    /// The physical address of EIP, if the TLB has it (or paging is off).
    fn code_phys(&self) -> Option<u32> {
        self.code_phys_of(self.eip)
    }

    /// The physical address of `linear`, if the TLB has it (or paging is
    /// off).
    fn code_phys_of(&self, linear: u32) -> Option<u32> {
        if self.cr0 & cr0::PG == 0 {
            return Some(linear);
        }
        Some(self.tlb.lookup(linear, false)? | (linear & 0xFFF))
    }

    fn jit_loop<B: Bus>(
        &mut self,
        jit: &mut Jit,
        bus: &mut B,
        budget: u64,
    ) -> Result<u64, CpuError> {
        let ram_len = match bus.ram() {
            Some(ram)
                if ram.len().is_power_of_two() && (1 << 16..=1 << 30).contains(&ram.len()) =>
            {
                ram.len()
            }
            _ => return Ok(0),
        };
        if jit.ram_len != ram_len {
            jit.clear();
            jit.ram_len = ram_len;
            jit.code = vec![false; ram_len >> 12];
        }
        bus.device_writes(&mut |addr, len| jit.note_range(addr, len));
        jit.apply_stale();
        let epoch = bus.ram_epoch();
        if jit.ram_epoch != epoch {
            // A device holds pages now: accesses go through the bus again.
            jit.ram_epoch = epoch;
            self.tlb.drop_all_fast();
        }
        let key = DispatchKey {
            tlb: self.tlb.generation,
            cs: self.segs[Seg::Cs as usize],
            ss: self.segs[Seg::Ss as usize],
            ds: self.segs[Seg::Ds as usize],
            es: self.segs[Seg::Es as usize],
            cr0: self.cr0,
            cpl: self.cpl,
        };
        if jit.dispatch_key != Some(key) {
            jit.arena.clear_dispatch();
            jit.dispatch_key = Some(key);
        }
        let mut done = 0;
        jit.spin = None;
        while done < budget {
            if !self.jit_can_enter(bus) {
                jit.stats.not_now += 1;
                break;
            }
            let Some(phys) = self.code_phys().filter(|&p| (p as usize) < ram_len) else {
                jit.stats.no_code += 1;
                break;
            };
            let eip = self.eip;
            let limit = self.segs[Seg::Cs as usize].limit;
            let index = match jit.find(phys, eip, limit) {
                Some(i) => i,
                None => {
                    // An address is counted once per visit: when blocks ran
                    // first, at the next call, which starts with it.
                    if done > 0 {
                        break;
                    }
                    let visits = jit.visits.entry((phys, eip)).or_default();
                    if *visits < COMPILE_AFTER {
                        *visits += 1;
                        jit.cold = true;
                        break;
                    }
                    jit.visits.remove(&(phys, eip));
                    // The code's page and the next, which an instruction
                    // may run into.
                    bus.settle(phys & !0xFFF, 0x2000);
                    let ram = bus.ram().expect("checked above");
                    jit.compile(self, ram, phys, eip)
                }
            };
            let block = &jit.blocks[index];
            let left = budget - done;
            let Some(id) = block.id else {
                jit.stats.uncompiled += 1;
                break;
            };
            if block.count as u64 > left {
                jit.stats.refused += 1;
                break;
            }
            jit.stats.entries += 1;
            // Blocks may dispatch to it from now on: entered here, its
            // assumptions hold for the dispatch key.
            jit.arena.set_dispatch(u64::from(eip), Some(id));

            let Jit { arena, state, execs, code, stale, .. } = jit;
            for (s, r) in state[slot::REGS..slot::REGS + 8].iter_mut().zip(&self.regs) {
                *s = u64::from(*r);
            }
            // The flags, in the interpreter's lazy form.
            let (mode, size, res, a, b, aux) = self.flags.lazy();
            state[slot::FLAG_OP] = u64::from(mode);
            state[slot::FLAG_SIZE] = u64::from(size.bytes());
            state[slot::FLAG_RES] = u64::from(res);
            state[slot::FLAG_A] = u64::from(a);
            state[slot::FLAG_B] = u64::from(b);
            state[slot::FLAG_AUX] = u64::from(aux);
            state[slot::END] = 0;
            state[slot::WROTE] = 0;
            state[slot::DEVICE] = 0;
            state[slot::BUDGET] = left;
            fpu_to_slots(self, state);
            let start_cycles = self.cycles;
            let mut ctx = Ctx {
                cpu: self,
                bus,
                state,
                execs,
                code,
                stale,
                ram_len,
                fault: None,
                start_cycles,
                now: start_cycles,
                budget: left,
            };
            let result = arena.run(id, &mut ctx);
            let fault = ctx.fault.take();

            let ran = left - state[slot::BUDGET];
            let (wrote, device) = (state[slot::WROTE] != 0, state[slot::DEVICE] != 0);
            for (r, s) in self.regs.iter_mut().zip(&state[slot::REGS..slot::REGS + 8]) {
                *r = *s as u32;
            }
            load_flags(self, state);
            fpu_from_slots(self, state);
            self.eip = result as u32;
            self.cycles = start_cycles + ran;
            if ran > 0 {
                // An STI's shadow covered its next instruction, which ran
                // in the same block.
                self.shadow = false;
            }
            done += ran;
            jit.stats.instructions += ran;
            match result & exit::KIND {
                exit::NEXT => {
                    if let Some(link) = jit.arena.returned_link(result) {
                        self.link(jit, link, result as u32);
                    }
                    if self.jit.skip_idle {
                        done += self.skip_spin(jit, wrote, device, budget - done);
                    }
                }
                exit::FAULT => {
                    jit.stats.faults += 1;
                    jit.apply_stale();
                    self.cycles += 1;
                    done += 1;
                    let fault = fault.expect("a faulting helper notes its fault");
                    self.jit_fault(jit, bus, fault)?;
                    break;
                }
                // Stopped after a device access, or refused for budget.
                kind => {
                    if kind == exit::STOP {
                        jit.stats.stops += 1;
                    } else {
                        jit.stats.refused += 1;
                    }
                    jit.apply_stale();
                    break;
                }
            }
        }
        Ok(done)
    }

    /// After a block run that left normally: if it was a loop iteration
    /// that changed nothing (no memory or state written, and the
    /// registers, flags and EIP as after the previous run), the loop is
    /// spinning, waiting for something outside the CPU. Skips time ahead
    /// (at most `left` cycles) and returns how much: up to the next device
    /// event if it touched no device (only an event can change what it
    /// waits for, as with HLT), or [`SPIN_SKIP`] if it read one, whose
    /// value may move with time. The loop then runs fewer iterations than
    /// on the hardware, for the same console time.
    fn skip_spin(&mut self, jit: &mut Jit, wrote: bool, device: bool, left: u64) -> u64 {
        if wrote {
            jit.spin = None;
            return 0;
        }
        let now = Spin { eip: self.eip, regs: self.regs, eflags: self.flags.get() };
        if jit.spin.replace(now) != Some(now) {
            return 0;
        }
        let skip = if device { left.min(SPIN_SKIP) } else { left };
        self.cycles += skip;
        jit.stats.skipped += skip;
        skip
    }

    /// Links exit `link`, which leads to `eip` on its own block's page, to
    /// the block there, if one is compiled. The run may have left the
    /// page it started on (through the dispatch table), so the target is
    /// found by translating `eip` afresh.
    fn link(&mut self, jit: &mut Jit, link: LinkId, eip: u32) {
        let saved = std::mem::replace(&mut self.eip, eip);
        let target = self.code_phys().filter(|&p| (p as usize) + 0x1000 <= jit.ram_len);
        self.eip = saved;
        let Some(target_phys) = target else { return };
        let limit = self.segs[Seg::Cs as usize].limit;
        // A target not compiled yet is left to the dispatch loop, which
        // compiles it once it is visited often enough; the exit is linked
        // when taken after that.
        let Some(index) = jit.find(target_phys, eip, limit) else { return };
        let target = &mut jit.blocks[index];
        if let Some(id) = target.id {
            jit.arena.link(link, id);
            target.incoming.push(link);
        }
    }

    /// Delivers a fault met by a block's instruction at EIP, as
    /// [`Cpu::step`] does.
    fn jit_fault<B: Bus>(
        &mut self,
        jit: &mut Jit,
        bus: &mut B,
        fault: Fault,
    ) -> Result<(), CpuError> {
        self.start_eip = self.eip;
        let result = match fault {
            Fault::Exception(vector, code) => {
                let Jit { code: pages, stale, ram_len, .. } = jit;
                let mut w = Watch::new(bus, pages, *ram_len, stale, Some(self.cycles));
                self.deliver_event(&mut w, vector, code, crate::cpu::Event::Fault)
            }
            Fault::Unimplemented(what) => Err(CpuError::Unimplemented { eip: self.eip, what }),
        };
        jit.apply_stale();
        result
    }

    /// [`Cpu::step`] with the JIT's caches present: the bus is watched for
    /// writes to code.
    #[inline(never)]
    pub(crate) fn step_watched(&mut self, bus: &mut DynBus<'_>) -> Result<(), CpuError> {
        self.step_watched_at(bus, None).map(|_| ())
    }

    /// [`Cpu::step_watched`], telling the bus the time is `now` before a
    /// device access; returns whether there was one.
    fn step_watched_at(
        &mut self,
        bus: &mut DynBus<'_>,
        now: Option<u64>,
    ) -> Result<bool, CpuError> {
        let Some(mut jit) = self.jit.jit.take() else {
            return self.step_inner(bus).map(|()| false);
        };
        jit.stats.interpreted += 1;
        let result = {
            let Jit { code, stale, ram_len, .. } = &mut *jit;
            let mut w = Watch::new(bus, code, *ram_len, stale, now);
            self.step_inner(&mut w).map(|()| w.device)
        };
        jit.apply_stale();
        self.jit.jit = Some(jit);
        result
    }
}
