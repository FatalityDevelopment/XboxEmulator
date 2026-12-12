//! The hypervisor backend: the CPU runs the guest's code natively in a
//! Windows Hypervisor Platform partition (see `xbox-hv`), the console's
//! devices stay here.
//!
//! - **Memory.** RAM is mapped into the partition at 0 and again at the
//!   NV2A's aperture (`0xF000_0000`), the same host memory the devices
//!   use. Everything else exits, and Windows' instruction emulator turns
//!   the access into calls on the machine's bus.
//! - **Time.** The console's time (CPU cycles) advances by the host time
//!   the guest actually runs, at 733.33 MHz: time stands still while the
//!   emulator handles an exit, as it does while the interpreter runs a
//!   device access, so frames per second compare with the other engines.
//!   A thread cancels the run at the next device deadline (PIT, vblank,
//!   APU frame); a halted guest skips to it.
//! - **Interrupts.** The PIC's are injected when the guest can take them,
//!   or an interrupt window is asked for.
//! - **CPUID, MSRs and RDTSC** exit and are answered by the CPU model
//!   (the Pentium III's CPUID, the console's time stamp counter).
//! - **The renderer's results.** Before the guest runs, every draw the
//!   NV2A's renderer still holds is brought into RAM, which the guest
//!   reads directly.
//!
//! The backend takes over in protected mode with paging on (the kernel);
//! the interpreter or the JIT run the boot code before it. Leaving the
//! backend (at the end of each `Xbox::run`) hands the state back to the
//! CPU model, so save states, the debugger and screenshots see it.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use xbox_cpu::{Arch, Bus, Cpu, CpuError, Segment, X87, cr0};
use xbox_hv::{Devices, Exit, FpState, Partition, SegmentReg, VcpuState};

use crate::machine::Machine;
use crate::xbox::{CPU_HZ, Xbox};

/// Device accesses in a row from one instruction to one register that make
/// a poll (see the run loop's `Exit::Memory`).
const POLLS: u32 = 16;

/// The slice an idle guest gets (CPU cycles, about 20 µs): enough to see
/// whether it still idles after an interrupt, not the whole way to the
/// deadline.
const IDLE_PEEK: u64 = 15_000;

/// Where the NV2A's framebuffer aperture shows RAM.
const APERTURE: u64 = 0xF000_0000;

/// Cancels the partition's run at a deadline, from its own thread. It
/// spins while the guest runs (sleeps are only as precise as Windows' timer
/// resolution, which can be 15.6 ms: a late cancel lets the guest run past
/// several vblanks, which then reach it as one) and parks otherwise.
struct Alarm {
    /// The deadline in nanoseconds since `base`; 0 for none.
    deadline: Arc<AtomicU64>,
    /// The thread is parked (waking it costs a system call: only then).
    parked: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    base: Instant,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Alarm {
    fn new(partition: Arc<Partition>) -> Self {
        let deadline = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let base = Instant::now();
        let parked = Arc::new(AtomicBool::new(false));
        let (d, s, p) = (deadline.clone(), stop.clone(), parked.clone());
        let thread = std::thread::Builder::new()
            .name("xbox-hv-alarm".into())
            .spawn(move || {
                while !s.load(Ordering::Relaxed) {
                    let at = d.load(Ordering::Acquire);
                    if at == 0 {
                        // Spin a little first: the next run usually comes
                        // within microseconds.
                        for _ in 0..2000 {
                            if d.load(Ordering::Acquire) != 0 {
                                break;
                            }
                            std::hint::spin_loop();
                        }
                        // Parked, then the deadline looked at again; `set`
                        // stores the deadline, then looks whether to unpark:
                        // sequentially consistent, so one of the two sees
                        // the other (else a cancel could be 5 ms late).
                        if d.load(Ordering::SeqCst) == 0 {
                            p.store(true, Ordering::SeqCst);
                            if d.load(Ordering::SeqCst) == 0 {
                                std::thread::park_timeout(Duration::from_millis(5));
                            }
                            p.store(false, Ordering::SeqCst);
                        }
                        continue;
                    }
                    if base.elapsed().as_nanos() as u64 >= at {
                        if d.compare_exchange(at, 0, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                            partition.cancel();
                        }
                    } else {
                        std::hint::spin_loop();
                    }
                }
            })
            .expect("the alarm thread starts");
        Self { deadline, parked, stop, base, thread: Some(thread) }
    }

    /// Cancels the run `ns` nanoseconds from now.
    fn set(&self, ns: u64) {
        let at = self.base.elapsed().as_nanos() as u64 + ns.max(1);
        self.deadline.store(at, Ordering::SeqCst);
        if self.parked.load(Ordering::SeqCst)
            && let Some(t) = &self.thread
        {
            t.thread().unpark();
        }
    }

    fn clear(&self) {
        self.deadline.store(0, Ordering::Release);
    }
}

impl Drop for Alarm {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

/// The partition, its alarm and what the run loop keeps between exits.
pub(crate) struct Hypervisor {
    partition: Arc<Partition>,
    alarm: Alarm,
    /// RAM's size when mapped (0: not yet).
    mapped: usize,
    /// Page runs of RAM taken out of the partition (at RAM and at the
    /// aperture) because the renderer holds results for them: the guest
    /// touching one exits, and everything is settled and mapped back.
    unmapped: Vec<u64>,
    /// Whether any page is out.
    any_unmapped: bool,
    /// Exits by kind, for statistics.
    pub(crate) exits: [u64; 8],
    /// Slices found spinning (time skipped to the next event).
    spins: u64,
    /// The usual cost of a run that exits at once, in nanoseconds (a
    /// running average), which is not the guest's time.
    overhead: u64,
}

impl Hypervisor {
    /// A partition, if the host offers one.
    pub(crate) fn new() -> Result<Self, String> {
        if !xbox_hv::present().map_err(|e| e.to_string())? {
            return Err("no hypervisor (turn on Windows Hypervisor Platform)".into());
        }
        let partition = Arc::new(Partition::new().map_err(|e| e.to_string())?);
        if !partition.traps_rdtsc() || !partition.traps_cpuid() || !partition.traps_msrs() {
            return Err("the hypervisor cannot trap CPUID, MSRs and RDTSC".into());
        }
        partition.cache_everything().map_err(|e| e.to_string())?;
        let alarm = Alarm::new(partition.clone());
        Ok(Self {
            partition,
            alarm,
            mapped: 0,
            unmapped: Vec::new(),
            any_unmapped: false,
            exits: [0; 8],
            spins: 0,
            overhead: 10_000,
        })
    }

    /// Whether guest-physical `gpa` is in a page taken out (at RAM or the
    /// aperture, for RAM of `ram` bytes).
    fn covers(&self, gpa: u64, ram: usize) -> bool {
        let at = if gpa >= APERTURE { gpa - APERTURE } else { gpa };
        let p = (at >> 12) as usize;
        at < ram as u64 && self.unmapped.get(p / 64).is_some_and(|w| w >> (p % 64) & 1 != 0)
    }

    /// Unmaps the run of `n` pages from page `first` (at RAM and the
    /// aperture), noting them.
    fn take_out(&mut self, first: usize, n: usize) -> Result<(), xbox_hv::Error> {
        let (a, len) = ((first as u64) << 12, (n as u64) << 12);
        self.partition.unmap(a, len)?;
        self.partition.unmap(APERTURE + a, len)?;
        for p in first..first + n {
            self.unmapped[p / 64] |= 1 << (p % 64);
        }
        self.any_unmapped = true;
        Ok(())
    }

    /// Statistics.
    pub(crate) fn stats(&self) -> String {
        let [memory, io, cpuid, msr, rdtsc, halt, canceled, other] = self.exits;
        format!(
            "exits: memory {memory}, ports {io}, cpuid {cpuid}, msr {msr}, rdtsc {rdtsc}, \
             hlt {halt}, timer {canceled}, other {other}; {} waits skipped",
            self.spins
        )
    }
}

/// Whether the hypervisor can run the CPU now: protected mode, paging on,
/// not in V86 mode.
pub(crate) fn can_run(cpu: &Cpu) -> bool {
    cpu.cr0() & (cr0::PE | cr0::PG) == (cr0::PE | cr0::PG)
        && cpu.eflags() & xbox_cpu::eflags::VM == 0
}

fn segment_out(s: &Segment) -> SegmentReg {
    let present = s.usable && s.access & xbox_cpu::access::PRESENT != 0;
    let granular = s.limit > 0xF_FFFF;
    let attributes = if present {
        u16::from(s.access) | (u16::from(s.big) << 14) | (u16::from(granular) << 15)
    } else {
        // Unusable (a null selector in protected mode).
        0
    };
    SegmentReg { base: s.base, limit: s.limit, selector: s.selector, attributes }
}

fn segment_in(s: &SegmentReg) -> Segment {
    Segment {
        selector: s.selector,
        base: s.base,
        limit: s.limit,
        access: s.attributes as u8,
        big: s.attributes & (1 << 14) != 0,
        usable: s.attributes & 0x80 != 0,
    }
}

fn to_vcpu(a: &Arch) -> VcpuState {
    let x = &a.x87;
    VcpuState {
        gprs: a.regs,
        eip: a.eip,
        eflags: a.eflags,
        segs: a.segs.map(|s| segment_out(&s)),
        ldtr: segment_out(&a.ldtr),
        tr: match segment_out(&a.tr) {
            // VT-x refuses an unusable TR in protected mode, which is what
            // it is until the kernel loads one: a busy 32-bit TSS stands
            // in (nothing uses it before then).
            tr if tr.attributes == 0 => SegmentReg { attributes: 0x8B, ..tr },
            tr => tr,
        },
        gdtr: (a.gdtr.base, a.gdtr.limit),
        idtr: (a.idtr.base, a.idtr.limit),
        cr: a.cr,
        dr: [a.dr[0], a.dr[1], a.dr[2], a.dr[3], a.dr[6], a.dr[7]],
        fp: FpState {
            fcw: x.cw,
            fsw: x.sw,
            ftw: x.tags,
            fop: x.fop,
            fip: x.fip,
            fcs: x.fcs,
            fdp: x.fdp,
            fds: x.fds,
            st: x.st,
        },
        mxcsr: a.mxcsr,
        xmm: a.xmm,
        sysenter: a.sysenter,
        shadow: a.shadow,
    }
}

fn from_vcpu(v: &VcpuState, a: &mut Arch) {
    a.regs = v.gprs;
    a.eip = v.eip;
    a.eflags = v.eflags;
    a.segs = v.segs.map(|s| segment_in(&s));
    a.ldtr = segment_in(&v.ldtr);
    a.tr = segment_in(&v.tr);
    a.gdtr = xbox_cpu::DescriptorTable { base: v.gdtr.0, limit: v.gdtr.1 };
    a.idtr = xbox_cpu::DescriptorTable { base: v.idtr.0, limit: v.idtr.1 };
    a.cr = v.cr;
    (a.dr[0], a.dr[1], a.dr[2], a.dr[3], a.dr[6], a.dr[7]) =
        (v.dr[0], v.dr[1], v.dr[2], v.dr[3], v.dr[4], v.dr[5]);
    let f = &v.fp;
    a.x87 = X87 {
        cw: f.fcw,
        sw: f.fsw,
        tags: f.ftw,
        fop: f.fop,
        fip: f.fip,
        fcs: f.fcs,
        fdp: f.fdp,
        fds: f.fds,
        st: f.st,
    };
    a.mxcsr = v.mxcsr;
    a.xmm = v.xmm;
    a.sysenter = v.sysenter;
    a.shadow = v.shadow;
}

/// The machine as the guest reaches it outside RAM.
struct MachineDevices<'a>(&'a mut Machine);

impl Devices for MachineDevices<'_> {
    fn read(&mut self, gpa: u64, data: &mut [u8]) {
        let Ok(at) = u32::try_from(gpa) else { return data.fill(0xFF) };
        let m = &mut *self.0;
        match data.len() {
            4 if at & 3 == 0 => data.copy_from_slice(&m.read32(at).to_le_bytes()),
            2 if at & 1 == 0 => data.copy_from_slice(&m.read16(at).to_le_bytes()),
            _ => {
                for (k, b) in data.iter_mut().enumerate() {
                    *b = m.read8(at.wrapping_add(k as u32));
                }
            }
        }
    }

    fn write(&mut self, gpa: u64, data: &[u8]) {
        let Ok(at) = u32::try_from(gpa) else { return };
        let m = &mut *self.0;
        match data.len() {
            4 if at & 3 == 0 => m.write32(at, u32::from_le_bytes(data.try_into().expect("4"))),
            2 if at & 1 == 0 => m.write16(at, u16::from_le_bytes(data.try_into().expect("2"))),
            _ => {
                for (k, &b) in data.iter().enumerate() {
                    m.write8(at.wrapping_add(k as u32), b);
                }
            }
        }
    }

    fn port_in(&mut self, port: u16, size: u8) -> u32 {
        let m = &mut *self.0;
        match size {
            1 => u32::from(m.io_read8(port)),
            2 => u32::from(m.io_read16(port)),
            _ => m.io_read32(port),
        }
    }

    fn port_out(&mut self, port: u16, size: u8, value: u32) {
        let m = &mut *self.0;
        match size {
            1 => m.io_write8(port, value as u8),
            2 => m.io_write16(port, value as u16),
            _ => m.io_write32(port, value),
        }
    }
}

/// Host nanoseconds to CPU cycles, and back.
fn cycles_of(ns: u64) -> u64 {
    (u128::from(ns) * u128::from(CPU_HZ) / 1_000_000_000) as u64
}

fn ns_of(cycles: u64) -> u64 {
    (u128::from(cycles) * 1_000_000_000 / u128::from(CPU_HZ)) as u64
}

fn failed(cpu: &Cpu, what: &'static str) -> CpuError {
    CpuError::Unimplemented { eip: cpu.eip(), what }
}

impl Xbox {
    /// Turns the hypervisor backend on (it then runs the CPU wherever it
    /// can) or off.
    ///
    /// # Errors
    ///
    /// If the host has no usable hypervisor.
    pub fn set_hypervisor(&mut self, on: bool) -> Result<(), String> {
        self.hv = if on { Some(Box::new(Hypervisor::new()?)) } else { None };
        let notify = self.hv.as_ref().map(|h| {
            let p = h.partition.clone();
            let f: crate::gpu_thread::Notify = Arc::new(move || p.cancel());
            f
        });
        self.machine.set_gpu_notify(notify);
        Ok(())
    }

    /// The hypervisor backend's statistics, if it is on.
    #[must_use]
    pub fn hypervisor_stats(&self) -> Option<String> {
        self.hv.as_ref().map(|h| h.stats())
    }

    /// Takes the pages the renderer holds out of the partition (those not
    /// out already); puts everything back once it holds nothing.
    fn unmap_held(&mut self, hv: &mut Hypervisor) -> Result<(), xbox_hv::Error> {
        // Unchanged unless the NV2A ran (or RAM came back through the bus,
        // which settles: then the pages are out for nothing until the
        // NV2A runs again, which is harmless).
        let Some(held) = self.machine.held_pages() else { return Ok(()) };
        if held.is_empty() {
            return if hv.any_unmapped { self.remap(hv) } else { Ok(()) };
        }
        let pages = self.machine.ram().len() >> 12;
        hv.unmapped.resize(pages.div_ceil(64), 0);
        for (a, n) in held {
            let first = (a >> 12) as usize;
            let last = (first + (n as usize >> 12)).min(pages);
            // The pages not out yet, in runs.
            let mut run: Option<usize> = None;
            for p in first..=last {
                let out = p == last || hv.unmapped[p / 64] >> (p % 64) & 1 != 0;
                match (run, out) {
                    (None, false) => run = Some(p),
                    (Some(start), true) => {
                        hv.take_out(start, p - start)?;
                        run = None;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Maps every page taken out back.
    fn remap(&mut self, hv: &mut Hypervisor) -> Result<(), xbox_hv::Error> {
        if !hv.any_unmapped {
            return Ok(());
        }
        let memory = self.machine.guest_memory();
        let pages = hv.unmapped.len() * 64;
        let mut run: Option<usize> = None;
        for p in 0..=pages {
            let out = p < pages && hv.unmapped[p / 64] >> (p % 64) & 1 != 0;
            match (run, out) {
                (None, true) => run = Some(p),
                (Some(start), false) => {
                    let (a, n) = (start << 12, (p - start) << 12);
                    hv.partition.map_part(memory, a, n, a as u64, true)?;
                    hv.partition.map_part(memory, a, n, APERTURE + a as u64, true)?;
                    run = None;
                }
                _ => {}
            }
        }
        hv.unmapped.fill(0);
        hv.any_unmapped = false;
        Ok(())
    }

    /// [`Xbox::run`] on the hypervisor.
    pub(crate) fn run_hv(&mut self, cycles: u64) -> Result<(), CpuError> {
        let end = self.cpu.cycles().saturating_add(cycles);
        let mut hv = self.hv.take().expect("on");
        let partition = hv.partition.clone();
        let ram_len = self.machine.ram().len();
        if hv.mapped != ram_len {
            let memory = self.machine.guest_memory();
            if partition.map(memory, 0, true).is_err()
                || partition.map(memory, APERTURE, true).is_err()
            {
                self.hv = Some(hv);
                return Err(failed(&self.cpu, "mapping RAM"));
            }
            hv.mapped = ram_len;
        }
        let mut arch = self.cpu.arch();
        if partition.set_state(&to_vcpu(&arch)).is_err() {
            self.hv = Some(hv);
            return Err(failed(&self.cpu, "setting the state"));
        }
        let mut halted = arch.halted;
        let (mut if_set, mut shadow) = (arch.eflags & xbox_cpu::eflags::IF != 0, arch.shadow);
        let mut window = false;
        // An injected interrupt not delivered yet: one the last call left
        // waiting is still in the processor (the debug server's short
        // slices leave often; injecting over it lost it, and the PIC kept
        // its line in service for ever).
        let mut pending = partition.injection_pending().unwrap_or(false);
        let skip_idle = self.cpu.idle_skip();
        // The registers after the last slice that ran to its deadline with
        // no exit, and whether the guest spins (see `Exit::Canceled`).
        let mut last_slice: Option<[u32; 10]> = None;
        // The last device access that exited (EIP, address) and how many
        // times in a row since.
        let mut last_poll = ((0u64, 0u64), 0u32);
        let mut spinning = false;
        // The guest was found idle at the last slice that ran out.
        let mut idle = false;
        let mut deadline = self.next_deadline();
        let mut result = Ok(());
        while self.cpu.cycles() < end && !self.powered_off {
            // The NV2A's thread may be done (it stopped the CPU to say so).
            self.machine.poll_gpu();
            if self.cpu.cycles() >= deadline {
                self.fire_events();
                deadline = self.next_deadline();
            }
            if self.machine.pic.intr() && !pending {
                if halted || (if_set && !shadow) {
                    let vector = self.machine.acknowledge_interrupt();
                    if partition.inject_interrupt(vector).is_err() {
                        result = Err(failed(&self.cpu, "injecting an interrupt"));
                        break;
                    }
                    halted = false;
                    pending = true;
                    if window {
                        let _ = partition.want_interrupt_window(false);
                        window = false;
                    }
                } else if !window {
                    let _ = partition.want_interrupt_window(true);
                    window = true;
                }
            }
            // While the NV2A's thread works, the guest's waits take their
            // real time (they overlap the GPU's work; skipping them would
            // make the GPU look instant and the next vblank wait for it).
            let gpu_busy = self.machine.gpu.away();
            if std::mem::take(&mut spinning) && !gpu_busy || halted && !gpu_busy {
                // Nothing to do until the next event.
                self.cpu.advance_to(deadline.min(end));
                continue;
            }
            if halted {
                // Halted while the GPU works: wait for it.
                self.machine.gpu.get();
                continue;
            }
            // The guest must not see RAM the renderer holds results for:
            // those pages leave the partition until it touches them.
            if self.unmap_held(&mut hv).is_err() {
                result = Err(failed(&self.cpu, "unmapping held pages"));
                break;
            }
            let mut budget = deadline.min(end).saturating_sub(self.cpu.cycles()).max(1);
            if idle && !gpu_busy {
                // Idling, as far as the last slices showed: a short look
                // whether it still is, not the whole way to the deadline.
                budget = budget.min(IDLE_PEEK);
            }
            hv.alarm.set(ns_of(budget));
            let start = Instant::now();
            let run = partition.run();
            // The guest's time is the run's, less what entering and
            // leaving the partition costs (10 to 30 µs a round trip, far
            // more than the access that exited: counted, it made the
            // kernel's GPU routines, which poll the GPU's registers,
            // miss vblanks), plus half a microsecond, about a real PCI
            // register access.
            let took = start.elapsed().as_nanos() as u64;
            if took < 100_000 {
                hv.overhead = (hv.overhead * 63 + took) / 64;
            }
            // A run the alarm ended ran its slice; one an exit ended is
            // charged at most 20 µs, so the host's noise (another thread
            // on the core, the laptop's clock) cannot make the guest's
            // interrupt work late for the vblank.
            let canceled = matches!(run, Ok((Exit::Canceled, _)));
            let ran = if canceled {
                budget
            } else {
                cycles_of(took.saturating_sub(hv.overhead).min(20_000) + 500).max(1)
            };
            hv.alarm.clear();
            self.cpu.advance_to(self.cpu.cycles() + ran);
            self.machine.now = self.cpu.cycles();
            let (exit, cx) = match run {
                Ok(r) => r,
                Err(_) => {
                    result = Err(failed(&self.cpu, "running the virtual processor"));
                    break;
                }
            };
            if_set = cx.rflags() & u64::from(xbox_cpu::eflags::IF) != 0;
            shadow = cx.interrupt_shadow();
            pending = cx.interruption_pending();
            let next = cx.rip() + cx.instruction_length();
            let kind = match exit {
                Exit::Memory { .. } => 0,
                Exit::Io { .. } => 1,
                Exit::Cpuid { .. } => 2,
                Exit::Msr { .. } => 3,
                Exit::Rdtsc => 4,
                Exit::Halt => 5,
                Exit::Canceled => 6,
                _ => 7,
            };
            hv.exits[kind] += 1;
            match exit {
                Exit::Memory { gpa, .. } if hv.covers(gpa, ram_len) => {
                    // A held page: the results come back, the pages too,
                    // and the instruction runs again.
                    self.machine.settle_all();
                    if self.remap(&mut hv).is_err() {
                        result = Err(failed(&self.cpu, "mapping held pages back"));
                        break;
                    }
                }
                Exit::Memory { .. } | Exit::Io { .. } => {
                    // The same instruction at the same device register
                    // over and over, nothing else between: the guest polls
                    // the device (the APU's FIFO space, which only grows at
                    // its frames). Each poll is a costly exit that moves
                    // time on barely at all, so its time goes straight to
                    // the next event, as the JIT's idle skip does.
                    if skip_idle {
                        let at = match exit {
                            Exit::Memory { gpa, .. } => gpa,
                            Exit::Io { port } => u64::from(port) | 1 << 63,
                            _ => 0,
                        };
                        let key = (cx.rip(), at);
                        if last_poll.0 == key {
                            last_poll.1 += 1;
                            if last_poll.1 == POLLS {
                                spinning = true;
                                hv.spins += 1;
                                last_poll.1 = 0;
                            }
                        } else {
                            last_poll = (key, 0);
                        }
                    }
                    let ok = partition
                        .emulate(&cx, &mut MachineDevices(&mut self.machine))
                        .unwrap_or(false);
                    if !ok {
                        result = Err(CpuError::Unimplemented {
                            eip: cx.rip() as u32,
                            what: "an access the hypervisor's emulator could not do",
                        });
                        break;
                    }
                }
                Exit::Cpuid { eax, .. } => {
                    let [a, b, c, d] = Cpu::cpuid_leaf(eax);
                    let regs = [(0, a), (3, b), (1, c), (2, d)].map(|(r, v)| (r, u64::from(v)));
                    let _ = partition.complete(next, &regs);
                }
                Exit::Msr { msr, write, value } => {
                    let ok = if write {
                        self.cpu.write_msr(msr, value)
                    } else if let Some(v) = self.cpu.read_msr(msr) {
                        let _ = partition.complete(next, &[(0, v & 0xFFFF_FFFF), (2, v >> 32)]);
                        true
                    } else {
                        false
                    };
                    if !ok {
                        result = Err(CpuError::Unimplemented {
                            eip: cx.rip() as u32,
                            what: "an MSR the CPU model does not have (#GP)",
                        });
                        break;
                    }
                    if write {
                        let _ = partition.complete(next, &[]);
                    }
                }
                Exit::Rdtsc => {
                    let tsc = self.cpu.read_msr(0x10).unwrap_or(0);
                    let _ = partition.complete(next, &[(0, tsc & 0xFFFF_FFFF), (2, tsc >> 32)]);
                }
                Exit::Halt => halted = true,
                Exit::InterruptWindow => {}
                Exit::Canceled => {
                    // A slice that ran to its deadline: if the registers
                    // are about as the last such slice left them (interrupt
                    // handlers in between come back to them), the guest is
                    // polling memory for what an interrupt will change
                    // (the dashboard's wait for the vblank): its time goes
                    // straight to the next event, as the JIT's idle skip.
                    if skip_idle {
                        let now = partition.registers().ok();
                        // The same general registers, and EIP within 64
                        // bytes of where the last slice stopped: a short
                        // loop that changes nothing (the kernel's idle loop
                        // is seven instructions; the alarm stops it at any
                        // of them). EFLAGS are left out (the loop's own
                        // compares and STI/CLI change them).
                        spinning = match (now, last_slice) {
                            (Some(a), Some(b)) => a[..8] == b[..8] && a[8].abs_diff(b[8]) < 64,
                            _ => false,
                        };
                        last_slice = now;
                        idle = spinning;
                        if spinning {
                            hv.spins += 1;
                        }
                    }
                }
                Exit::TripleFault => {
                    result = Err(CpuError::TripleFault { eip: cx.rip() as u32 });
                    break;
                }
                Exit::Exception { .. } | Exit::Other(_) => {
                    result = Err(CpuError::Unimplemented {
                        eip: cx.rip() as u32,
                        what: "an exit the hypervisor backend does not handle",
                    });
                    break;
                }
            }
            if self.machine.attention {
                self.machine.attention = false;
                self.attend();
                deadline = self.next_deadline();
            }
        }
        if window {
            let _ = partition.want_interrupt_window(false);
        }
        // Whoever runs next sees RAM through the bus, which settles.
        let _ = self.remap(&mut hv);
        // Back to the CPU model; RAM changed behind its caches.
        let state = match partition.state() {
            Ok(s) => s,
            Err(_) => {
                self.hv = Some(hv);
                return Err(failed(&self.cpu, "getting the state"));
            }
        };
        from_vcpu(&state, &mut arch);
        arch.halted = halted;
        arch.tsc = self.cpu.read_msr(0x10).unwrap_or(0);
        self.cpu.set_arch(&arch);
        self.machine.ram_changed();
        self.hv = Some(hv);
        result
    }
}
