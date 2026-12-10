//! The CPU state, reset, and the step loop.

use crate::decode::{Prefixes, Size};
use crate::error::Fault;
use crate::flags::{Flags, eflags};
use crate::mmu::Tlb;
use crate::msr::Msrs;
use crate::segment::{DescriptorTable, Seg, Segment};
use crate::simd::Sse;
use crate::x87::Fpu;
use crate::{Bus, CpuError, vector};

/// General-purpose register numbers, as encoded in instructions.
pub mod reg {
    /// Accumulator.
    pub const EAX: usize = 0;
    /// Counter.
    pub const ECX: usize = 1;
    /// Data.
    pub const EDX: usize = 2;
    /// Base.
    pub const EBX: usize = 3;
    /// Stack pointer.
    pub const ESP: usize = 4;
    /// Frame pointer.
    pub const EBP: usize = 5;
    /// String source.
    pub const ESI: usize = 6;
    /// String destination.
    pub const EDI: usize = 7;
}

/// CR0 bits.
pub mod cr0 {
    /// Protection enable.
    pub const PE: u32 = 1 << 0;
    /// Monitor coprocessor (WAIT honours TS).
    pub const MP: u32 = 1 << 1;
    /// Emulation: x87 instructions raise #NM, MMX/SSE #UD.
    pub const EM: u32 = 1 << 2;
    /// Task switched: the next x87/MMX/SSE instruction raises #NM.
    pub const TS: u32 = 1 << 3;
    /// Extension type: hardwired to 1 on the P6 family.
    pub const ET: u32 = 1 << 4;
    /// Native x87 error reporting.
    pub const NE: u32 = 1 << 5;
    /// Write protect: ring 0 honours read-only pages.
    pub const WP: u32 = 1 << 16;
    /// Alignment mask.
    pub const AM: u32 = 1 << 18;
    /// Not write-through.
    pub const NW: u32 = 1 << 29;
    /// Cache disable.
    pub const CD: u32 = 1 << 30;
    /// Paging.
    pub const PG: u32 = 1 << 31;
    /// The bits software can change.
    pub(crate) const WRITABLE: u32 = PE | MP | EM | TS | NE | WP | AM | NW | CD | PG;
}

/// CR4 bits.
pub mod cr4 {
    /// Virtual-8086 mode extensions.
    pub const VME: u32 = 1 << 0;
    /// Protected-mode virtual interrupts.
    pub const PVI: u32 = 1 << 1;
    /// RDTSC is privileged.
    pub const TSD: u32 = 1 << 2;
    /// Debugging extensions (DR4/DR5 are reserved).
    pub const DE: u32 = 1 << 3;
    /// 4 MiB pages.
    pub const PSE: u32 = 1 << 4;
    /// Physical address extension.
    pub const PAE: u32 = 1 << 5;
    /// Machine check enable.
    pub const MCE: u32 = 1 << 6;
    /// Global pages.
    pub const PGE: u32 = 1 << 7;
    /// RDPMC allowed in any ring.
    pub const PCE: u32 = 1 << 8;
    /// FXSAVE/FXRSTOR save SSE state; SSE instructions enabled.
    pub const OSFXSR: u32 = 1 << 9;
    /// Unmasked SIMD exceptions raise #XM.
    pub const OSXMMEXCPT: u32 = 1 << 10;
    /// The bits the Pentium III has.
    pub(crate) const VALID: u32 =
        VME | PVI | TSD | DE | PSE | PAE | MCE | PGE | PCE | OSFXSR | OSXMMEXCPT;
}

/// The longest REP loop run in one step; longer ones resume on the next
/// step, as if interrupted, so the scheduler keeps control.
const REP_BUDGET: u32 = 4096;

/// The Pentium III.
#[derive(Debug, Clone)]
pub struct Cpu {
    pub(crate) regs: [u32; 8],
    pub(crate) eip: u32,
    pub(crate) flags: Flags,
    pub(crate) segs: [Segment; 6],
    pub(crate) cpl: u8,
    pub(crate) cr0: u32,
    pub(crate) cr2: u32,
    pub(crate) cr3: u32,
    pub(crate) cr4: u32,
    pub(crate) dr: [u32; 8],
    pub(crate) gdtr: DescriptorTable,
    pub(crate) idtr: DescriptorTable,
    pub(crate) ldtr: Segment,
    pub(crate) tr: Segment,
    pub(crate) msrs: Msrs,
    pub(crate) tlb: Tlb,
    pub(crate) fpu: Fpu,
    pub(crate) sse: Sse,
    pub(crate) halted: bool,
    /// Interrupts are held off for one instruction (after STI, MOV SS,
    /// POP SS).
    pub(crate) shadow: bool,
    pub(crate) cycles: u64,
    /// The current instruction's prefixes.
    pub(crate) p: Prefixes,
    /// The current instruction's length so far.
    pub(crate) ilen: u8,
    /// The last ModRM byte fetched (the x87 records it in FOP).
    pub(crate) last_modrm: u8,
    pub(crate) start_eip: u32,
    start_esp: u32,
    start_flags: Flags,
    /// Where instruction bytes come from without a limit check or a TLB
    /// lookup (see [`FetchWindow`]).
    pub(crate) fetch: FetchWindow,
    /// Decoded instructions (see [`crate::icache`]).
    pub(crate) icache: crate::icache::ICache,
    /// The JIT (see [`crate::jit`]).
    pub(crate) jit: crate::jit::JitCell,
}

/// A run of EIPs that are inside the code segment's limit and map, through
/// one page, to physical memory: fetching from them is one compare and an
/// add. It caches the mapping, never the bytes (self-modifying code needs
/// no care). It is good while the code segment, the privilege level and
/// the TLB stay as they were when it was made; [`Cpu::step`] checks that
/// once per instruction (nothing an instruction does can change them
/// before its last byte is fetched).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct FetchWindow {
    /// The first EIP.
    pub(crate) start: u32,
    /// How many EIPs from `start` (0: empty).
    pub(crate) len: u32,
    /// Physical address minus EIP.
    pub(crate) delta: u32,
    /// What the window was made under.
    pub(crate) key: CodeKey,
}

/// What a [`FetchWindow`] depends on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CodeKey {
    base: u32,
    limit: u32,
    big: bool,
    cpl: u8,
    tlb: u32,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    /// A CPU in its reset state.
    #[must_use]
    pub fn new() -> Self {
        let mut cpu = Self {
            regs: [0; 8],
            eip: 0,
            flags: Flags::new(),
            segs: [Segment::real(0); 6],
            cpl: 0,
            cr0: 0,
            cr2: 0,
            cr3: 0,
            cr4: 0,
            dr: [0; 8],
            gdtr: DescriptorTable::default(),
            idtr: DescriptorTable::default(),
            ldtr: Segment::real(0),
            tr: Segment::real(0),
            msrs: Msrs::new(),
            tlb: Tlb::new(),
            fpu: Fpu::new(),
            sse: Sse::new(),
            halted: false,
            shadow: false,
            cycles: 0,
            p: Prefixes::default(),
            ilen: 0,
            last_modrm: 0,
            start_eip: 0,
            start_esp: 0,
            start_flags: Flags::new(),
            fetch: FetchWindow::default(),
            icache: crate::icache::ICache::new(),
            jit: crate::jit::JitCell::default(),
        };
        cpu.reset();
        cpu
    }

    /// The power-on / RESET state: real mode at `F000:FFF0` with CS's base
    /// at `0xFFFF_0000`, so the first instruction is at `0xFFFF_FFF0`.
    pub fn reset(&mut self) {
        self.regs = [0; 8];
        self.regs[reg::EDX] = crate::cpuid::SIGNATURE;
        self.eip = 0xFFF0;
        self.flags = Flags::new();
        self.segs = [Segment::real(0); 6];
        self.segs[Seg::Cs as usize] = Segment {
            selector: 0xF000,
            base: 0xFFFF_0000,
            access: crate::access::PRESENT
                | crate::access::SEGMENT
                | crate::access::CODE
                | crate::access::RW
                | crate::access::ACCESSED,
            ..Segment::real(0)
        };
        self.cpl = 0;
        self.cr0 = cr0::ET | cr0::CD | cr0::NW;
        self.cr2 = 0;
        self.cr3 = 0;
        self.cr4 = 0;
        self.dr = [0, 0, 0, 0, 0, 0, 0xFFFF_0FF0, 0x400];
        self.gdtr = DescriptorTable { base: 0, limit: 0xFFFF };
        self.idtr = DescriptorTable { base: 0, limit: 0xFFFF };
        self.ldtr = Segment { usable: false, ..Segment::real(0) };
        self.tr = Segment { usable: false, ..Segment::real(0) };
        self.msrs = Msrs::new();
        self.fpu = Fpu::new();
        self.sse = Sse::new();
        self.tlb.flush(false);
        self.halted = false;
        self.shadow = false;
    }

    /// A 32-bit general-purpose register ([`reg`] numbers).
    #[must_use]
    pub fn reg(&self, r: usize) -> u32 {
        self.regs[r]
    }

    /// Sets a 32-bit general-purpose register.
    pub fn set_reg(&mut self, r: usize, value: u32) {
        self.regs[r] = value;
    }

    /// The instruction pointer (CS-relative).
    #[must_use]
    pub fn eip(&self) -> u32 {
        self.eip
    }

    /// Sets the instruction pointer.
    pub fn set_eip(&mut self, value: u32) {
        self.eip = value;
    }

    /// EFLAGS.
    #[must_use]
    pub fn eflags(&self) -> u32 {
        self.flags.get()
    }

    /// Sets EFLAGS (bit 1 stays set).
    pub fn set_eflags(&mut self, value: u32) {
        self.flags.set(value);
    }

    /// A segment register with its descriptor cache.
    #[must_use]
    pub fn segment(&self, seg: Seg) -> &Segment {
        &self.segs[seg as usize]
    }

    /// Loads a segment register and its cache directly, as a loader or
    /// debugger would (no descriptor table access, no checks). Setting CS
    /// sets the privilege level to its selector's RPL in protected mode.
    pub fn set_segment(&mut self, seg: Seg, segment: Segment) {
        self.segs[seg as usize] = segment;
        if seg == Seg::Cs {
            self.cpl = if self.protected() { (segment.selector & 3) as u8 } else { 0 };
        }
    }

    /// The current privilege level.
    #[must_use]
    pub fn cpl(&self) -> u8 {
        self.cpl
    }

    /// CR0.
    #[must_use]
    pub fn cr0(&self) -> u32 {
        self.cr0
    }

    /// Sets CR0 directly (ET stays set; the TLB is flushed).
    pub fn set_cr0(&mut self, value: u32) {
        self.cr0 = (value & cr0::WRITABLE) | cr0::ET;
        self.tlb.flush(false);
    }

    /// CR2: the linear address of the last page fault.
    #[must_use]
    pub fn cr2(&self) -> u32 {
        self.cr2
    }

    /// CR3: the page directory's physical address.
    #[must_use]
    pub fn cr3(&self) -> u32 {
        self.cr3
    }

    /// Sets CR3 directly (the TLB is flushed).
    pub fn set_cr3(&mut self, value: u32) {
        self.cr3 = value;
        self.tlb.flush(false);
    }

    /// CR4.
    #[must_use]
    pub fn cr4(&self) -> u32 {
        self.cr4
    }

    /// Sets CR4 directly (the TLB is flushed).
    pub fn set_cr4(&mut self, value: u32) {
        self.cr4 = value & cr4::VALID;
        self.tlb.flush(false);
    }

    /// The GDTR.
    #[must_use]
    pub fn gdtr(&self) -> DescriptorTable {
        self.gdtr
    }

    /// Sets the GDTR.
    pub fn set_gdtr(&mut self, table: DescriptorTable) {
        self.gdtr = table;
    }

    /// The IDTR.
    #[must_use]
    pub fn idtr(&self) -> DescriptorTable {
        self.idtr
    }

    /// Sets the IDTR.
    pub fn set_idtr(&mut self, table: DescriptorTable) {
        self.idtr = table;
    }

    /// Whether the CPU is halted (HLT), waiting for an interrupt.
    #[must_use]
    pub fn is_halted(&self) -> bool {
        self.halted
    }

    /// Cycles run since reset (one per instruction for now). RDTSC counts
    /// these.
    #[must_use]
    pub fn cycles(&self) -> u64 {
        self.cycles
    }

    /// Moves time forward to `cycles` without running anything, for a
    /// halted CPU waiting for the next event. Time never goes back.
    pub fn advance_to(&mut self, cycles: u64) {
        self.cycles = self.cycles.max(cycles);
    }

    /// In protected mode (CR0.PE).
    #[inline]
    pub(crate) fn protected(&self) -> bool {
        self.cr0 & cr0::PE != 0
    }

    /// The operand size of the current instruction.
    #[inline]
    pub(crate) fn osize(&self) -> Size {
        if self.p.opsize32 { Size::Dword } else { Size::Word }
    }

    /// The I/O privilege level.
    pub(crate) fn iopl(&self) -> u8 {
        ((self.flags.other & eflags::IOPL) >> 12) as u8
    }

    /// Whether port I/O and CLI/STI are allowed (CPL <= IOPL). The I/O
    /// permission bitmap is not consulted (the Xbox runs in ring 0).
    pub(crate) fn io_allowed(&self) -> bool {
        !self.protected() || self.cpl <= self.iopl()
    }

    /// Runs one instruction, or delivers one pending interrupt.
    ///
    /// # Errors
    ///
    /// [`CpuError::Unimplemented`] when the instruction needs something
    /// the interpreter does not do yet (the CPU is left before it), or
    /// [`CpuError::TripleFault`].
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> Result<(), CpuError> {
        if self.jit.jit.is_some() {
            return self.step_watched(&mut crate::jit::DynBus(bus));
        }
        self.step_inner(bus)
    }

    /// [`Cpu::step`] itself.
    pub(crate) fn step_inner<B: Bus>(&mut self, bus: &mut B) -> Result<(), CpuError> {
        if self.flags.other & eflags::IF != 0 && !self.shadow && bus.intr() {
            self.halted = false;
            let vector = bus.acknowledge_interrupt();
            self.start_eip = self.eip;
            return self.deliver_event(bus, vector, None, Event::External);
        }
        self.shadow = false;
        if self.halted {
            self.cycles += 1;
            return Ok(());
        }
        self.start_eip = self.eip;
        self.start_esp = self.regs[reg::ESP];
        self.start_flags = self.flags;
        if self.fetch.key != self.code_key() {
            self.fetch.len = 0;
        }
        let trap = self.flags.other & eflags::TF != 0;
        let result = match self.cached(bus) {
            Some(d) => self.run_cached(bus, &d),
            None => self.execute(bus),
        };
        self.cycles += 1;
        match result {
            Ok(()) if trap => {
                self.dr[6] |= 1 << 14; // BS: single step
                self.deliver_event(bus, vector::DB, None, Event::Trap)
            }
            Ok(()) => Ok(()),
            Err(Fault::Exception(vector, code)) => {
                self.restore();
                self.deliver_event(bus, vector, code, Event::Fault)
            }
            Err(Fault::Unimplemented(what)) => {
                self.restore();
                Err(CpuError::Unimplemented { eip: self.start_eip, what })
            }
        }
    }

    /// Runs up to `instructions` steps; stops early when the CPU halts with
    /// no interrupt to wake it. With the JIT on, compiled blocks run where
    /// they can (see [`Cpu::run_jit`]).
    ///
    /// # Errors
    ///
    /// As [`Cpu::step`].
    pub fn run<B: Bus>(&mut self, bus: &mut B, instructions: u64) -> Result<u64, CpuError> {
        if self.jit.enabled {
            return self.run_with_jit(bus, instructions);
        }
        for done in 0..instructions {
            if self.halted && !(self.flags.other & eflags::IF != 0 && bus.intr()) {
                return Ok(done);
            }
            self.step(bus)?;
        }
        Ok(instructions)
    }

    /// [`Cpu::run`] with the JIT on (apart, so the interpreter's loop stays
    /// as tight as it was).
    #[inline(never)]
    fn run_with_jit<B: Bus>(&mut self, bus: &mut B, instructions: u64) -> Result<u64, CpuError> {
        let mut done = 0;
        while done < instructions {
            if self.halted && !(self.flags.other & eflags::IF != 0 && bus.intr()) {
                return Ok(done);
            }
            done += self.run_jit(bus, instructions - done)?;
        }
        Ok(done)
    }

    /// What fetching depends on now (see [`FetchWindow`]).
    #[inline]
    pub(crate) fn code_key(&self) -> CodeKey {
        let cs = &self.segs[Seg::Cs as usize];
        CodeKey {
            base: cs.base,
            limit: cs.limit,
            big: cs.big,
            cpl: self.cpl,
            tlb: self.tlb.generation,
        }
    }

    /// Puts EIP, ESP and EFLAGS back as they were before the instruction.
    fn restore(&mut self) {
        self.eip = self.start_eip;
        self.regs[reg::ESP] = self.start_esp;
        self.flags = self.start_flags;
    }

    /// Prepares the next REP iteration: whether to run it now. Past the
    /// budget, EIP goes back to the instruction so the next step resumes
    /// it.
    pub(crate) fn rep_continue(&mut self, done: u32) -> bool {
        if done < REP_BUDGET {
            return true;
        }
        self.eip = self.start_eip;
        false
    }
}

/// What kind of event is being delivered: it decides the pushed EIP and
/// the privilege check on the gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Event {
    /// A fault: EIP is the faulting instruction.
    Fault,
    /// A trap after an instruction (single step): EIP is the next one.
    Trap,
    /// INT n, INT3, INTO: EIP is the next instruction; the gate's DPL is
    /// checked.
    Software,
    /// A hardware interrupt between instructions.
    External,
}

/// The CPU's architectural state and cycle count. Loading drops what was
/// cached from the old memory and mappings: the TLB (which also ends the
/// fetch window); decoded instructions check their bytes anyway.
impl xbox_state::State for Cpu {
    fn save(&self, w: &mut xbox_state::Writer) {
        self.regs.save(w);
        self.eip.save(w);
        self.flags.save(w);
        self.segs.save(w);
        self.cpl.save(w);
        (self.cr0, self.cr2, self.cr3, self.cr4).save(w);
        self.dr.save(w);
        (self.gdtr, self.idtr).save(w);
        (self.ldtr, self.tr).save(w);
        self.msrs.save(w);
        self.fpu.save(w);
        self.sse.save(w);
        (self.halted, self.shadow, self.cycles).save(w);
    }

    fn load(
        &mut self,
        r: &mut xbox_state::Reader<'_>,
    ) -> std::result::Result<(), xbox_state::Error> {
        self.regs.load(r)?;
        self.eip.load(r)?;
        self.flags.load(r)?;
        self.segs.load(r)?;
        self.cpl.load(r)?;
        let mut crs = (0, 0, 0, 0);
        crs.load(r)?;
        (self.cr0, self.cr2, self.cr3, self.cr4) = crs;
        self.dr.load(r)?;
        let mut tables = (self.gdtr, self.idtr);
        tables.load(r)?;
        (self.gdtr, self.idtr) = tables;
        let mut system = (self.ldtr, self.tr);
        system.load(r)?;
        (self.ldtr, self.tr) = system;
        self.msrs.load(r)?;
        self.fpu.load(r)?;
        self.sse.load(r)?;
        let mut run = (false, false, 0);
        run.load(r)?;
        (self.halted, self.shadow, self.cycles) = run;
        self.tlb.flush(false);
        // Compiled code is a cache of the old memory: start afresh.
        self.jit.jit = None;
        Ok(())
    }
}
