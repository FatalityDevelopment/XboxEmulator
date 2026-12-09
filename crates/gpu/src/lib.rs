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
mod fragment;
mod kelvin;
mod pfifo;
mod pgraph;
mod texture;
mod vsh;

pub use display::{Mode, Picture};
pub use kelvin::KELVIN;
pub use pfifo::{DmaObject, Method, dma_object};
pub use pgraph::DrawStats;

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
    pgraph_intr: u32,
    pgraph_intr_en: u32,
    start: u32,
    nvpll: u32,
    crtc_index: u8,
    crtc: [u8; 256],
    ram_size: u32,
    pfifo: Pfifo,
    kelvin: Kelvin,
    methods: VecDeque<Method>,
    method_count: u64,
}

impl Nv2a {
    /// The chip after reset, in front of `ram_size` bytes of RAM.
    #[must_use]
    pub fn new(ram_size: usize) -> Self {
        Self {
            regs: HashMap::new(),
            pramin: vec![0; PRAMIN_SIZE],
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
            pgraph_intr: 0,
            pgraph_intr_en: 0,
            start: 0,
            nvpll: NVPLL_RESET,
            crtc_index: 0,
            crtc: [0; 256],
            ram_size: ram_size as u32,
            pfifo: Pfifo::default(),
            kelvin: Kelvin::default(),
            methods: VecDeque::new(),
            method_count: 0,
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
            reg::PGRAPH_INTR => self.pgraph_intr &= !v,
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
                self.push(ram);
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

    /// What Kelvin's drawing has done since power-on, for diagnostics.
    #[must_use]
    pub fn draw_stats(&self) -> DrawStats {
        self.kelvin.draw_stats()
    }

    /// Runs the push buffer up to PUT and hands the methods out.
    fn push(&mut self, ram: &mut [u8]) {
        let Self { pfifo, kelvin, methods, method_count, pramin, .. } = self;
        let pramin = &pramin[..];
        pfifo.run(ram, pramin, |fifo, ram, m| {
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
                    if class == KELVIN {
                        kelvin.method(m.method, param, ram, pramin);
                    }
                }
            }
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
