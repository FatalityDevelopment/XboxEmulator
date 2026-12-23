//! The NV2A, the Xbox's NV20-class GPU and northbridge: its register
//! blocks behind BAR0 (16 MiB at 0xFD00_0000), the timer, the display
//! controller's vblank, and the interrupt line (IRQ 3).
//!
//! | Offset | Block |
//! |---|---|
//! | `0x00_0000` | PMC: chip ID, master interrupt status and enable |
//! | `0x00_1000` | PBUS |
//! | `0x00_2000` | PFIFO: the push buffer, RAMHT, the puller |
//! | `0x00_9000` | PTIMER |
//! | `0x0C_0000` | PRMVIO (VGA sequencer and graphics registers) |
//! | `0x10_0000` | PFB: memory configuration |
//! | `0x40_0000` | PGRAPH (Kelvin's methods: surface clears and triangles) |
//! | `0x60_0000` | PCRTC: interrupts, framebuffer start |
//! | `0x60_1000` | PRMCIO: VGA CRTC registers (index 0x3D4, data 0x3D5) |
//! | `0x68_0000` | PRAMDAC: PLLs |
//! | `0x70_0000` | PRAMIN: 1 MiB of instance memory |
//! | `0x80_0000` | USER: channel 0's PUT, GET and REF |
//!
//! Registers without behaviour yet are plain storage, so the kernel reads
//! back what it wrote. PRAMIN, the instance memory holding RAMHT and the
//! DMA and graphics objects, is the chip's own megabyte, not system RAM
//! (the kernel keeps its push buffer in the top megabyte of RAM); what
//! the objects point at is in system RAM. The chip ID, PRAMIN and
//! PTIMER's scaling follow xemu's `hw/xbox/nv2a`; check them there when
//! a driver disagrees.
//!
//! Reference: envytools (rnndb) for the NV20 register names; xboxdevwiki
//! "NV2A".

use std::collections::{HashMap, VecDeque};

mod combiner;
mod display;
mod fixed;
mod fragment;
mod host;
mod kelvin;
mod pfifo;
mod pgraph;
mod setup;
mod stages;
mod texture;
mod vsh;

pub use display::{Mode, Picture};
pub use host::{
    ATTRIBUTES, ClearJob, RASTER_SPIRV, RASTER_WORKGROUP, Raster, RasterJob, SHADER_COMMON,
    SHADER_SHADING, VERTEX_FLOATS, spirv,
};
pub use kelvin::{KELVIN, ZPASS_VISIBLE};
pub use pfifo::{DmaObject, Method, dma_object};
pub use pgraph::{DrawStats, PixelWrite};
pub use vsh::disassemble as disassemble_vertex_program;

use kelvin::Kelvin;
use pfifo::Pfifo;

/// How many recent methods the chip remembers (for diagnostics).
const METHOD_LOG: usize = 4096;

/// The size of BAR0.
pub const REGISTERS_SIZE: u32 = 0x100_0000;
/// The size of PRAMIN.
pub const PRAMIN_SIZE: usize = 0x10_0000;
/// The crystal the PLLs multiply.
pub const CRYSTAL_HZ: u64 = 16_666_666;
/// The CPU clock, the time base the system hands in.
pub const CPU_HZ: u64 = 733_333_333;

/// PMC interrupt bits.
pub mod pmc {
    /// PFIFO.
    pub const PFIFO: u32 = 1 << 8;
    /// PGRAPH.
    pub const PGRAPH: u32 = 1 << 12;
    /// PTIMER.
    pub const PTIMER: u32 = 1 << 20;
    /// PCRTC (vblank).
    pub const PCRTC: u32 = 1 << 24;
    /// Software interrupt.
    pub const SOFTWARE: u32 = 1 << 31;
}

/// Register offsets.
mod reg {
    pub(super) const PMC_BOOT_0: u32 = 0x00_0000;
    pub(super) const PMC_INTR_0: u32 = 0x00_0100;
    pub(super) const PMC_INTR_EN_0: u32 = 0x00_0140;
    pub(super) const PTIMER_INTR_0: u32 = 0x00_9100;
    pub(super) const PTIMER_INTR_EN_0: u32 = 0x00_9140;
    pub(super) const PTIMER_NUMERATOR: u32 = 0x00_9200;
    pub(super) const PTIMER_DENOMINATOR: u32 = 0x00_9210;
    pub(super) const PTIMER_TIME_0: u32 = 0x00_9400;
    pub(super) const PTIMER_TIME_1: u32 = 0x00_9410;
    pub(super) const PTIMER_ALARM_0: u32 = 0x00_9420;
    pub(super) const PFB_CFG0: u32 = 0x10_0200;
    pub(super) const PFB_CSTATUS: u32 = 0x10_020C;
    /// The write-back cache control: bit 16 asks for a flush, and reads
    /// set while it runs.
    pub(super) const PFB_WBC: u32 = 0x10_0410;
    /// PFIFO's interrupt status (write 1 to clear) and enable.
    pub(super) const PFIFO_INTR_0: u32 = 0x00_2100;
    pub(super) const PFIFO_INTR_EN_0: u32 = 0x00_2140;
    /// PGRAPH's interrupt status (write 1 to clear) and enable.
    pub(super) const PGRAPH_INTR: u32 = 0x40_0100;
    pub(super) const PGRAPH_INTR_EN: u32 = 0x40_0140;
    /// What raised PGRAPH's interrupt (bit 0: a notification).
    pub(super) const PGRAPH_NSOURCE: u32 = 0x40_0108;
    /// The method a trap stopped at (method 12–0, subchannel 18–16,
    /// channel 24–20) and its parameter.
    pub(super) const PGRAPH_TRAPPED_ADDR: u32 = 0x40_0704;
    pub(super) const PGRAPH_TRAPPED_DATA: u32 = 0x40_0708;
    /// The 3D flip counters: write (22–20), read (26–24), modulo (30–28).
    pub(super) const PGRAPH_SURFACE: u32 = 0x40_0710;
    /// Bit 1 advances the 3D flip read counter (drivers write it at vblank).
    pub(super) const PGRAPH_INCREMENT: u32 = 0x40_071C;
    /// Bit 0: PGRAPH takes methods from the FIFO.
    pub(super) const PGRAPH_FIFO: u32 = 0x40_0720;
    /// The clear values, as SET_COLOR_CLEAR_VALUE and
    /// SET_ZSTENCIL_CLEAR_VALUE leave them (drivers read them back: the
    /// kernel passes its flip address to a push buffer callback in the
    /// zeta clear value).
    pub(super) const PGRAPH_COLORCLEARVALUE: u32 = 0x40_186C;
    pub(super) const PGRAPH_ZSTENCILCLEARVALUE: u32 = 0x40_1A88;
    pub(super) const PCRTC_INTR_0: u32 = 0x60_0100;
    pub(super) const PCRTC_INTR_EN_0: u32 = 0x60_0140;
    pub(super) const PCRTC_START: u32 = 0x60_0800;
    pub(super) const PRMCIO_CRX: u32 = 0x60_13D4;
    /// VGA input status 1 (port 0x3DA): bit 3 in vertical retrace, bit 0
    /// while the display is blanked.
    pub(super) const PRMCIO_INP0_1: u32 = 0x60_13DA;
    pub(super) const PRAMDAC_NVPLL: u32 = 0x68_0500;
    pub(super) const PRAMIN: u32 = 0x70_0000;
}

/// PGRAPH's ERROR interrupt: a trapped method (NO_OPERATION with a
/// non-zero parameter, which drivers use to call back into themselves).
const PGRAPH_INTR_ERROR: u32 = 1 << 20;

/// PGRAPH state that stalls the FIFO: a trapped method waiting for the
/// CPU, a flip waiting for vblank, FIFO access turned off.
#[derive(Debug, Clone, Default)]
struct Traps {
    /// Frames the 3D flip write counter counted (finished pictures; the
    /// host's statistics, not saved).
    flips: u64,
    nsource: u32,
    trapped_addr: u32,
    trapped_data: u32,
    /// A trap is waiting for its ERROR interrupt to be acknowledged.
    waiting_for_nop: bool,
    /// FLIP_STALL is waiting for the read counter to leave the write one.
    waiting_for_flip: bool,
    /// The 3D flip counters, as PGRAPH_SURFACE holds them.
    surface: u32,
    fifo_access: u32,
}

impl Traps {
    fn field(&self, shift: u32) -> u32 {
        (self.surface >> shift) & 7
    }

    fn set_field(&mut self, shift: u32, v: u32) {
        self.surface = (self.surface & !(7 << shift)) | ((v & 7) << shift);
    }

    /// The flip counters advance modulo MODULO (none when it is 0).
    fn advance(&mut self, shift: u32) {
        let modulo = self.field(28);
        let next = if modulo == 0 { 0 } else { (self.field(shift) + 1) % modulo };
        self.set_field(shift, next);
    }

    fn flip_done(&self) -> bool {
        self.field(24) != self.field(20)
    }

    /// Whether the FIFO must wait.
    fn stalled(&self) -> bool {
        self.waiting_for_nop
            || (self.waiting_for_flip && !self.flip_done())
            || self.fifo_access & 1 == 0
    }
}

/// PFB_WBC's flush request and busy bit.
const WBC_FLUSH: u32 = 1 << 16;

/// One video frame (60 Hz) in CPU cycles: the system raises vblank at
/// each multiple of it from power-on.
const FRAME_CYCLES: u64 = CPU_HZ / 60;
/// Lines per frame, and those in vertical blank, at the start of each
/// frame (NTSC 480 lines: 525 in all).
const FRAME_LINES: u64 = 525;
const VBLANK_LINES: u64 = 45;

/// VGA input status 1 at CPU time `now`: vertical retrace (bit 3) in the
/// first lines of each frame, and blanking (bit 0) then and in the last
/// fifth of each line (horizontal blank).
fn input_status(now: u64) -> u8 {
    let line_cycles = FRAME_CYCLES / FRAME_LINES;
    let pos = now % FRAME_CYCLES;
    let vretrace = pos < VBLANK_LINES * line_cycles;
    let hblank = pos % line_cycles >= line_cycles * 4 / 5;
    (u8::from(vretrace) << 3) | u8::from(vretrace || hblank)
}

/// The chip ID in PMC_BOOT_0 (NV2A, revision A3).
const BOOT_0: u32 = 0x02A0_00A3;
/// The default core PLL: N 28, M 1, P 1 (233.33 MHz).
const NVPLL_RESET: u32 = 0x0001_1C01;

/// The NV2A.
pub struct Nv2a {
    /// Registers without behaviour of their own.
    regs: HashMap<u32, u32>,
    /// PRAMIN: the instance memory.
    pramin: Vec<u8>,
    /// The last value of each Kelvin method (by method / 4), for
    /// diagnostics.
    kelvin_state: Vec<u32>,
    /// Methods for classes other than Kelvin, by (class, method): how
    /// many, and the last value, for diagnostics.
    other_methods: std::collections::BTreeMap<(u32, u32), (u64, u32)>,
    pmc_intr_en: u32,
    pmc_software: bool,
    ptimer_intr: u32,
    ptimer_intr_en: u32,
    numerator: u32,
    denominator: u32,
    /// PTIMER's count at `timer_base_cycles`, in its own units.
    timer_base: u64,
    timer_base_cycles: u64,
    alarm: u32,
    pcrtc_intr: u32,
    pcrtc_intr_en: u32,
    /// PFIFO's and PGRAPH's interrupts: none are raised yet (methods they
    /// cannot do are recorded, not reported), but drivers acknowledge
    /// them.
    pfifo_intr: u32,
    pfifo_intr_en: u32,
    /// PGRAPH's method traps and flips, which stall the FIFO.
    traps: Traps,
    pgraph_intr: u32,
    pgraph_intr_en: u32,
    start: u32,
    /// Pictures shown: vblanks at which the scan-out address had changed
    /// since the last one (a game's frames, double-buffered), and that
    /// address. The host's statistics, not saved.
    presented: u64,
    shown: u32,
    nvpll: u32,
    crtc_index: u8,
    crtc: [u8; 256],
    ram_size: u32,
    pfifo: Pfifo,
    kelvin: Kelvin,
    methods: VecDeque<Method>,
    method_count: u64,
    /// Push buffer runs that left results on the renderer (see
    /// [`Nv2a::hold_epoch`]); the host's, not saved.
    held_runs: u64,
    /// The console runs the push buffer on a thread of its own: register
    /// writes that would run it only note that it should run
    /// ([`Nv2a::push_pending`]). The host's setting, not saved.
    defer: bool,
    push_wanted: bool,
}

/// Whether a texture shader stage mode (SET_SHADER_STAGE_PROGRAM's field)
/// looks its unit's texture up.
#[must_use]
pub fn stage_samples(mode: u32) -> bool {
    stages::samples(mode)
}

/// Whether a texture's colour format (FORMAT bits 15–8, in the low 8 bits)
/// is a linear one, which has no mip levels, cube maps or volumes.
#[must_use]
pub fn is_linear(color: u32) -> bool {
    texture::linear(color & 0xFF)
}

impl Nv2a {
    /// The chip after reset, in front of `ram_size` bytes of RAM.
    #[must_use]
    pub fn new(ram_size: usize) -> Self {
        Self {
            regs: HashMap::new(),
            pramin: vec![0; PRAMIN_SIZE],
            kelvin_state: vec![0; 0x2000 / 4],
            other_methods: std::collections::BTreeMap::new(),
            pmc_intr_en: 0,
            pmc_software: false,
            ptimer_intr: 0,
            ptimer_intr_en: 0,
            numerator: 1,
            denominator: 1,
            timer_base: 0,
            timer_base_cycles: 0,
            alarm: u32::MAX,
            pcrtc_intr: 0,
            pcrtc_intr_en: 0,
            pfifo_intr: 0,
            pfifo_intr_en: 0,
            traps: Traps { fifo_access: 1, ..Traps::default() },
            pgraph_intr: 0,
            pgraph_intr_en: 0,
            start: 0,
            presented: 0,
            shown: 0,
            nvpll: NVPLL_RESET,
            crtc_index: 0,
            crtc: [0; 256],
            ram_size: ram_size as u32,
            pfifo: Pfifo::default(),
            kelvin: Kelvin::default(),
            methods: VecDeque::new(),
            method_count: 0,
            held_runs: 0,
            defer: false,
            push_wanted: false,
        }
    }

    /// The core clock from the NVPLL coefficients: crystal × N / (M × 2^P).
    #[must_use]
    pub fn core_hz(&self) -> u64 {
        let m = u64::from(self.nvpll & 0xFF).max(1);
        let n = u64::from((self.nvpll >> 8) & 0xFF);
        let p = (self.nvpll >> 16) & 7;
        CRYSTAL_HZ * n / (m << p)
    }

    /// PTIMER's count at CPU time `now` (cycles): it advances at the core
    /// clock × NUMERATOR / DENOMINATOR.
    fn timer(&self, now: u64) -> u64 {
        let elapsed = u128::from(now.saturating_sub(self.timer_base_cycles));
        let rate_num = u128::from(self.core_hz()) * u128::from(self.numerator);
        let rate_den = u128::from(CPU_HZ) * u128::from(self.denominator.max(1));
        self.timer_base + (elapsed * rate_num / rate_den) as u64
    }

    /// Restarts the timer's time base at `now` (its rate changed).
    fn rebase(&mut self, now: u64) {
        self.timer_base = self.timer(now);
        self.timer_base_cycles = now;
    }

    /// PMC_INTR_0: the pending interrupts of each block.
    #[must_use]
    pub fn pending(&self) -> u32 {
        let mut p = 0;
        if self.ptimer_intr & self.ptimer_intr_en != 0 {
            p |= pmc::PTIMER;
        }
        if self.pcrtc_intr & self.pcrtc_intr_en != 0 {
            p |= pmc::PCRTC;
        }
        if self.pfifo_intr & self.pfifo_intr_en != 0 {
            p |= pmc::PFIFO;
        }
        if self.pgraph_intr & self.pgraph_intr_en != 0 {
            p |= pmc::PGRAPH;
        }
        if self.pmc_software {
            p |= pmc::SOFTWARE;
        }
        p
    }

    /// Whether the chip's interrupt line (IRQ 3) is asserted.
    #[must_use]
    pub fn irq(&self) -> bool {
        let p = self.pending();
        (self.pmc_intr_en & 1 != 0 && p & !pmc::SOFTWARE != 0)
            || (self.pmc_intr_en & 2 != 0 && p & pmc::SOFTWARE != 0)
    }

    /// The display's vblank: sets PCRTC's interrupt.
    pub fn vblank(&mut self) {
        self.pcrtc_intr |= 1;
        if self.start != self.shown {
            self.shown = self.start;
            self.presented += 1;
        }
    }

    /// Pictures finished so far: flips (the 3D flip write counter's
    /// increments), or else vblanks at which the scan-out address had
    /// changed.
    #[must_use]
    pub fn presented(&self) -> u64 {
        self.traps.flips.max(self.presented)
    }

    /// Checks the PTIMER alarm at `now`; returns whether it fired.
    pub fn check_alarm(&mut self, now: u64) -> bool {
        // The alarm compares against TIME_0's bits 31–5.
        if self.alarm != u32::MAX && (self.timer(now) << 5) as u32 >= self.alarm {
            self.ptimer_intr |= 1;
            self.alarm = u32::MAX;
            return true;
        }
        false
    }

    /// A 32-bit register read at CPU time `now`.
    ///
    /// `ram` is not read today (PRAMIN is the chip's own); it is kept so
    /// reads mirror [`Nv2a::write32`].
    pub fn read32(&mut self, offset: u32, now: u64, _ram: &[u8]) -> u32 {
        match offset {
            reg::PMC_BOOT_0 => BOOT_0,
            reg::PMC_INTR_0 => self.pending(),
            reg::PMC_INTR_EN_0 => self.pmc_intr_en,
            reg::PTIMER_INTR_0 => self.ptimer_intr,
            reg::PTIMER_INTR_EN_0 => self.ptimer_intr_en,
            reg::PTIMER_NUMERATOR => self.numerator,
            reg::PTIMER_DENOMINATOR => self.denominator,
            reg::PTIMER_TIME_0 => (self.timer(now) << 5) as u32,
            reg::PTIMER_TIME_1 => ((self.timer(now) << 5) >> 32) as u32 & 0x1FFF_FFFF,
            reg::PTIMER_ALARM_0 => self.alarm,
            reg::PFB_CSTATUS => self.ram_size,
            reg::PFB_CFG0 => *self.regs.get(&offset).unwrap_or(&0x0307_0103),
            // No write-back cache is modelled: a flush is done at once.
            reg::PFB_WBC => *self.regs.get(&offset).unwrap_or(&0) & !WBC_FLUSH,
            reg::PFIFO_INTR_0 => self.pfifo_intr,
            reg::PFIFO_INTR_EN_0 => self.pfifo_intr_en,
            reg::PGRAPH_INTR => self.pgraph_intr,
            reg::PGRAPH_INTR_EN => self.pgraph_intr_en,
            reg::PGRAPH_NSOURCE => self.traps.nsource,
            reg::PGRAPH_TRAPPED_ADDR => self.traps.trapped_addr,
            reg::PGRAPH_TRAPPED_DATA => self.traps.trapped_data,
            reg::PGRAPH_SURFACE => self.traps.surface,
            reg::PGRAPH_FIFO => self.traps.fifo_access,
            reg::PGRAPH_COLORCLEARVALUE => self.kelvin_state[0x1D90 / 4],
            reg::PGRAPH_ZSTENCILCLEARVALUE => self.kelvin_state[0x1D8C / 4],
            reg::PCRTC_INTR_0 => self.pcrtc_intr,
            reg::PCRTC_INTR_EN_0 => self.pcrtc_intr_en,
            reg::PCRTC_START => self.start,
            reg::PRAMDAC_NVPLL => self.nvpll,
            pfifo::reg::RAMHT => self.pfifo.ramht,
            pfifo::reg::CACHE1_PUSH0 => self.pfifo.push0,
            pfifo::reg::CACHE1_PUSH1 => self.pfifo.push1,
            // Commands run as soon as PUT moves: the cache and the runout
            // FIFO (where commands that do not fit go) are always empty.
            pfifo::reg::CACHE1_STATUS | pfifo::reg::RUNOUT_STATUS => 0x10,
            pfifo::reg::CACHE1_DMA_PUSH => self.pfifo.dma_push,
            pfifo::reg::CACHE1_DMA_INSTANCE => self.pfifo.dma_instance >> 4,
            pfifo::reg::CACHE1_DMA_PUT | pfifo::reg::USER_PUT => self.pfifo.put,
            pfifo::reg::CACHE1_DMA_GET | pfifo::reg::USER_GET => self.pfifo.get,
            pfifo::reg::CACHE1_REF | pfifo::reg::USER_REF => self.pfifo.reference,
            pfifo::reg::CACHE1_DMA_SUBROUTINE => self.pfifo.subroutine.map_or(0, |r| r | 1),
            // The dword at 0x3D8: input status 1 in byte 2.
            o if o == reg::PRMCIO_INP0_1 & !3 => u32::from(input_status(now)) << 16,
            // The dword at 0x3D4: the index in byte 0, its data in byte 1.
            reg::PRMCIO_CRX => {
                u32::from(self.crtc_index) | u32::from(self.crtc[usize::from(self.crtc_index)]) << 8
            }
            o if (reg::PRAMIN..reg::PRAMIN + PRAMIN_SIZE as u32).contains(&o) => {
                pfifo::ramin(&self.pramin, o - reg::PRAMIN)
            }
            _ => *self.regs.get(&(offset & !3)).unwrap_or(&0),
        }
    }

    /// A 32-bit register write at CPU time `now`.
    pub fn write32(&mut self, offset: u32, v: u32, now: u64, ram: &mut [u8]) {
        match offset {
            reg::PMC_INTR_0 => {
                if v & pmc::SOFTWARE != 0 {
                    self.pmc_software = false;
                }
            }
            reg::PMC_INTR_EN_0 => self.pmc_intr_en = v & 3,
            reg::PTIMER_INTR_0 => self.ptimer_intr &= !v,
            reg::PTIMER_INTR_EN_0 => self.ptimer_intr_en = v,
            reg::PTIMER_NUMERATOR => {
                self.rebase(now);
                self.numerator = v & 0xFFFF;
            }
            reg::PTIMER_DENOMINATOR => {
                self.rebase(now);
                self.denominator = v & 0xFFFF;
            }
            reg::PTIMER_TIME_0 => {
                let high = self.timer(now) & !0x7FF_FFFF;
                self.timer_base = high | u64::from(v >> 5);
                self.timer_base_cycles = now;
            }
            reg::PTIMER_TIME_1 => {
                let low = self.timer(now) & 0x7FF_FFFF;
                self.timer_base = (u64::from(v & 0x1FFF_FFFF) << 27) | low;
                self.timer_base_cycles = now;
            }
            reg::PTIMER_ALARM_0 => self.alarm = v & !0x1F,
            reg::PFIFO_INTR_0 => self.pfifo_intr &= !v,
            reg::PFIFO_INTR_EN_0 => self.pfifo_intr_en = v,
            reg::PGRAPH_INTR => {
                self.pgraph_intr &= !v;
                // Acknowledging the trap lets the FIFO go on.
                if self.traps.waiting_for_nop && self.pgraph_intr & PGRAPH_INTR_ERROR == 0 {
                    self.traps.waiting_for_nop = false;
                    self.request_push(ram);
                }
            }
            reg::PGRAPH_SURFACE => self.traps.surface = v,
            reg::PGRAPH_COLORCLEARVALUE => self.kelvin_state[0x1D90 / 4] = v,
            reg::PGRAPH_ZSTENCILCLEARVALUE => self.kelvin_state[0x1D8C / 4] = v,
            reg::PGRAPH_INCREMENT => {
                if v & 2 != 0 {
                    self.traps.advance(24);
                    if self.traps.waiting_for_flip && self.traps.flip_done() {
                        self.traps.waiting_for_flip = false;
                    }
                }
                self.request_push(ram);
            }
            reg::PGRAPH_FIFO => {
                self.traps.fifo_access = v;
                self.request_push(ram);
            }
            reg::PGRAPH_INTR_EN => self.pgraph_intr_en = v,
            reg::PCRTC_INTR_0 => self.pcrtc_intr &= !v,
            reg::PCRTC_INTR_EN_0 => self.pcrtc_intr_en = v & 1,
            reg::PCRTC_START => self.start = v & 0x07FF_FFFC,
            reg::PRAMDAC_NVPLL => {
                self.rebase(now);
                self.nvpll = v;
            }
            pfifo::reg::RAMHT => self.pfifo.ramht = v,
            pfifo::reg::CACHE1_PUSH0 => self.pfifo.push0 = v,
            pfifo::reg::CACHE1_PUSH1 => self.pfifo.push1 = v,
            pfifo::reg::CACHE1_DMA_PUSH => self.pfifo.dma_push = v,
            pfifo::reg::CACHE1_DMA_INSTANCE => self.pfifo.dma_instance = (v & 0xFFFF) << 4,
            pfifo::reg::CACHE1_DMA_PUT | pfifo::reg::USER_PUT => {
                self.pfifo.put = v & !3;
                self.request_push(ram);
            }
            pfifo::reg::CACHE1_DMA_GET => self.pfifo.get = v & !3,
            pfifo::reg::CACHE1_REF => self.pfifo.reference = v,
            reg::PRMCIO_CRX => {
                self.crtc_index = v as u8;
                self.crtc[usize::from(self.crtc_index)] = (v >> 8) as u8;
            }
            o if (reg::PRAMIN..reg::PRAMIN + PRAMIN_SIZE as u32).contains(&o) => {
                let at = (o - reg::PRAMIN) as usize;
                if let Some(b) = self.pramin.get_mut(at..at + 4) {
                    b.copy_from_slice(&v.to_le_bytes());
                }
            }
            _ => {
                self.regs.insert(offset & !3, v);
            }
        }
    }

    /// A byte read (the VGA ports are byte registers).
    pub fn read8(&mut self, offset: u32, now: u64, ram: &[u8]) -> u8 {
        match offset {
            o if o == reg::PRMCIO_CRX => self.crtc_index,
            o if o == reg::PRMCIO_CRX + 1 => self.crtc[usize::from(self.crtc_index)],
            o if o == reg::PRMCIO_INP0_1 => input_status(now),
            _ => (self.read32(offset & !3, now, ram) >> (8 * (offset & 3))) as u8,
        }
    }

    /// A byte write.
    pub fn write8(&mut self, offset: u32, v: u8, now: u64, ram: &mut [u8]) {
        match offset {
            o if o == reg::PRMCIO_CRX => self.crtc_index = v,
            o if o == reg::PRMCIO_CRX + 1 => self.crtc[usize::from(self.crtc_index)] = v,
            _ => {
                let old = self.read32(offset & !3, now, ram);
                let shift = 8 * (offset & 3);
                let new = (old & !(0xFF << shift)) | (u32::from(v) << shift);
                self.write32(offset & !3, new, now, ram);
            }
        }
    }

    /// The most recent methods the puller delivered (oldest first), and
    /// how many there have been in all.
    #[must_use]
    pub fn methods(&self) -> (&VecDeque<Method>, u64) {
        (&self.methods, self.method_count)
    }

    /// The vertex program as loaded (its start slot and its instructions
    /// up to the final one) and the 192 constants, for diagnostics.
    #[must_use]
    pub fn vertex_program(&self) -> (usize, Vec<[u32; 4]>, Vec<[f32; 4]>) {
        self.kelvin.vertex_program()
    }

    /// The last value written to each Kelvin method, indexed by method / 4
    /// (methods 0x0000–0x1FFC), for diagnostics.
    #[must_use]
    pub fn kelvin_state(&self) -> &[u32] {
        &self.kelvin_state
    }

    /// Methods sent to classes other than Kelvin (2D surfaces, blits,
    /// memory copies), by (class, method): how many and the last value,
    /// for diagnostics.
    #[must_use]
    pub fn other_methods(&self) -> &std::collections::BTreeMap<(u32, u32), (u64, u32)> {
        &self.other_methods
    }

    /// Records every write the renderer makes to the colour pixel at
    /// Sets the renderer big draws go to (`None`: the software renderer
    /// draws everything). It is the host's: save states and clones do not
    /// keep it.
    pub fn set_raster(&mut self, raster: Option<Box<dyn Raster>>) {
        *self.kelvin.raster() = raster;
    }

    /// The renderer big draws go to, by name, if any.
    #[must_use]
    pub fn raster_name(&mut self) -> Option<String> {
        self.kelvin.raster().as_ref().map(|r| r.name())
    }

    /// What that renderer has done so far, if there is one.
    #[must_use]
    pub fn raster_stats(&mut self) -> Option<String> {
        self.kelvin.raster().as_ref().map(|r| r.stats())
    }

    /// physical address `at` from now on (`None` stops), for diagnostics.
    pub fn watch_pixel(&mut self, at: Option<u32>) {
        self.kelvin.watch_pixel(at);
    }

    /// Restores, after a save state is loaded, the state it leaves out (the
    /// final combiner's constants) from the record of Kelvin's methods.
    pub fn after_load(&mut self) {
        self.kelvin.replay(&self.kelvin_state);
    }

    /// The watched pixel's writes, oldest first (at most 512).
    #[must_use]
    pub fn pixel_history(&self) -> Vec<PixelWrite> {
        self.kelvin.pixel_history()
    }

    /// What Kelvin's drawing has done since power-on, for diagnostics.
    #[must_use]
    pub fn draw_stats(&self) -> DrawStats {
        self.kelvin.draw_stats()
    }

    /// Runs the push buffer up to PUT and hands the methods out. The
    /// renderer may still hold its draws' results when it returns: they
    /// stay on the host GPU, which goes on drawing while the CPU runs, until
    /// something else needs those bytes of RAM (see [`Nv2a::holds`]).
    fn push(&mut self, ram: &mut [u8]) {
        if let Some(r) = self.kelvin.raster() {
            r.begin_run();
        }
        self.push_methods(ram);
        if self.holding() {
            self.held_runs += 1;
        }
    }

    /// Runs the push buffer now, or (deferring) notes that it should run.
    fn request_push(&mut self, ram: &mut [u8]) {
        if self.defer {
            self.push_wanted = true;
        } else {
            self.push(ram);
        }
    }

    /// Defers push buffer runs to the caller (see [`Nv2a::run_pending`]),
    /// or runs them within the register writes again.
    pub fn set_deferred(&mut self, on: bool) {
        self.defer = on;
    }

    /// Whether a register write asked for a push buffer run that has not
    /// happened yet.
    #[must_use]
    pub fn push_pending(&self) -> bool {
        self.push_wanted
    }

    /// Runs the push buffer if a register write asked for it.
    pub fn run_pending(&mut self, ram: &mut [u8]) {
        if std::mem::take(&mut self.push_wanted) {
            self.push(ram);
        }
    }

    /// Whether the renderer holds results that RAM does not have yet.
    pub fn holding(&mut self) -> bool {
        self.kelvin.raster().as_deref().is_some_and(Raster::holding)
    }

    /// Whether the renderer may hold results for `addr..addr + len` that
    /// RAM does not have yet: anything else reading or writing those bytes
    /// must [`Nv2a::settle`] first.
    pub fn holds(&mut self, addr: u32, len: u32) -> bool {
        self.kelvin.raster().as_ref().is_some_and(|r| r.holding() && r.holds(addr, len))
    }

    /// The RAM the renderer may hold results for, as page-aligned runs.
    pub fn held(&mut self) -> Vec<(u32, u32)> {
        self.kelvin.raster().as_ref().map_or_else(Vec::new, |r| r.held())
    }

    /// Brings RAM up to date with every draw (waiting for the renderer).
    pub fn settle(&mut self, ram: &mut [u8]) {
        if let Some(r) = self.kelvin.raster() {
            r.flush(ram);
        }
    }

    /// Brings RAM up to date with the draws to `addr..addr + len` (the
    /// renderer may keep others).
    pub fn settle_range(&mut self, ram: &mut [u8], addr: u32, len: u32) {
        if let Some(r) = self.kelvin.raster() {
            r.flush_range(ram, addr, len);
        }
    }

    /// The RAM the display scans out: (address, length).
    #[must_use]
    pub fn scanout(&self) -> Option<(u32, u32)> {
        let m = self.mode()?;
        Some((self.framebuffer(), m.pitch * m.height))
    }

    /// A count that grows with each push buffer run that leaves results
    /// on the renderer: RAM accesses that bypass the bus must stop then
    /// (see `xbox_cpu::Bus::ram_epoch`).
    #[must_use]
    pub fn hold_epoch(&self) -> u64 {
        self.held_runs
    }

    fn push_methods(&mut self, ram: &mut [u8]) {
        if self.traps.stalled() {
            return;
        }
        let Self {
            pfifo,
            kelvin,
            methods,
            method_count,
            pramin,
            kelvin_state,
            other_methods,
            traps,
            pgraph_intr,
            ..
        } = self;
        let pramin = &pramin[..];
        pfifo.run(ram, pramin, |fifo, ram, delivery| {
            let m = match delivery {
                pfifo::Delivery::One(m) => m,
                // ARRAY_ELEMENT16, most of a game's methods (two vertex
                // indices each): straight to the geometry, past the method
                // log and the generic dispatch.
                pfifo::Delivery::Elements16(words) => {
                    *method_count += words.len() as u64;
                    kelvin.array_elements16(words, ram);
                    return false;
                }
            };
            let sub = usize::from(m.subchannel);
            match m.method {
                // Bind an object to the subchannel.
                0x0000 => {
                    if let Some(instance) = fifo.lookup(pramin, m.param) {
                        let class = pfifo::ramin(pramin, instance) & 0xFF;
                        fifo.bound[sub] = (m.param, class, instance);
                    }
                }
                // SET_REFERENCE.
                0x0050 => fifo.reference = m.param,
                // Other PFIFO methods (semaphores): not yet.
                0x0004..=0x00FC => {}
                // NO_OPERATION with a parameter: PGRAPH traps and waits
                // for the CPU, which reads the method and parameter.
                0x0100 if m.param != 0 && fifo.bound[sub].1 == KELVIN => {
                    traps.trapped_addr = m.method | u32::from(m.subchannel) << 16;
                    traps.trapped_data = m.param;
                    traps.nsource = 1;
                    traps.waiting_for_nop = true;
                    *pgraph_intr |= PGRAPH_INTR_ERROR;
                    return true;
                }
                // The 3D flip counters.
                0x0120 if fifo.bound[sub].1 == KELVIN => traps.set_field(24, m.param),
                0x0124 if fifo.bound[sub].1 == KELVIN => traps.set_field(20, m.param),
                0x0128 if fifo.bound[sub].1 == KELVIN => traps.set_field(28, m.param),
                0x012C if fifo.bound[sub].1 == KELVIN => {
                    traps.flips += 1;
                    traps.advance(20);
                }
                // FLIP_STALL: wait until the read counter moves on.
                0x0130 if fifo.bound[sub].1 == KELVIN => {
                    traps.waiting_for_flip = true;
                    if !traps.flip_done() {
                        return true;
                    }
                    traps.waiting_for_flip = false;
                }
                _ => {
                    let class = fifo.bound[sub].1;
                    // Context methods carry object handles.
                    let param = if (0x0180..0x0200).contains(&m.method) {
                        fifo.lookup(pramin, m.param).unwrap_or(0)
                    } else {
                        m.param
                    };
                    if methods.len() == METHOD_LOG {
                        methods.pop_front();
                    }
                    methods.push_back(Method { class, param, ..m });
                    *method_count += 1;
                    if class != KELVIN {
                        let e = other_methods.entry((class, m.method)).or_insert((0, 0));
                        *e = (e.0 + 1, param);
                    }
                    if class == KELVIN {
                        if let Some(slot) = kelvin_state.get_mut((m.method / 4) as usize) {
                            *slot = param;
                        }
                        if m.method == 0x17D0 {
                            let report = kelvin_state[0x01A8 / 4];
                            kelvin::Kelvin::get_report(
                                param,
                                pfifo::dma_object(pramin, report),
                                ram,
                            );
                        }
                        kelvin.method(m.method, param, ram, pramin);
                    }
                }
            }
            false
        });
    }

    /// A VGA CRTC register.
    #[must_use]
    pub fn crtc(&self, index: u8) -> u8 {
        self.crtc[usize::from(index)]
    }

    /// The framebuffer's address in RAM.
    #[must_use]
    pub fn framebuffer(&self) -> u32 {
        self.start
    }
}

xbox_state::fields!(Traps {
    nsource,
    trapped_addr,
    trapped_data,
    waiting_for_nop,
    waiting_for_flip,
    surface,
    fifo_access,
});

// The method logs and counts are for debuggers: a load keeps them.
xbox_state::fields!(Nv2a {
    regs,
    pramin,
    kelvin_state,
    pmc_intr_en,
    pmc_software,
    ptimer_intr,
    ptimer_intr_en,
    numerator,
    denominator,
    timer_base,
    timer_base_cycles,
    alarm,
    pcrtc_intr,
    pcrtc_intr_en,
    pfifo_intr,
    pfifo_intr_en,
    traps,
    pgraph_intr,
    pgraph_intr_en,
    start,
    nvpll,
    crtc_index,
    crtc,
    ram_size,
    pfifo,
    kelvin,
});
