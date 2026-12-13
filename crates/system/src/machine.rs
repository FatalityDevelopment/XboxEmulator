//! Everything on the CPU's bus: the physical memory map and the port
//! space.
//!
//! | Range | Contents |
//! |---|---|
//! | `0x0000_0000` | RAM (64 MiB, or 128 on a development kit) |
//! | `0xF000_0000..0xF800_0000` | the NV2A's aperture onto RAM |
//! | `0xFD00_0000..0xFE00_0000` | the NV2A's registers |
//! | `0xFF00_0000..=0xFFFF_FFFF` | flash, mirrored; the MCPX ROM over the last 512 bytes until hidden |
//! | other | devices not modelled yet: reads return 0, writes are dropped, both counted |
//!
//! Ports: PICs 0x20/0xA0, PIT 0x40–0x43, port B 0x61, CMOS 0x70/0x71,
//! POST codes 0x80, PCI 0xCF8–0xCFF, the ACPI timer 0x8008, SMBus
//! 0xC000–0xC00F, IDE 0x1F0–0x1F7 and 0x3F6, IDE bus master 0xFF60–0xFF67.
//!
//! The ACPI timer is the kernel's performance counter: 24 bits at
//! 3.375 MHz (check against xemu's MCPX ACPI model).
//!
//! Reference: xboxdevwiki "Memory", "Boot Process".

use xbox_apu::ac97::{ACI_SIZE, Aci};
use xbox_apu::{APU_SIZE, Apu};
use xbox_cpu::Bus;
use xbox_gpu::{Nv2a, REGISTERS_SIZE};
use xbox_usb::{OHCI_SIZE, Ohci, PLAYER_PORTS, PadState};

use crate::atapi::{Atapi, Medium};
use crate::disk::Disk;
use crate::ide::Ide;
use crate::pci::{self, LPC, LPC_ROM_CONTROL, Pci};
use crate::pic::Pic;
use crate::pit::Pit;
use crate::smbus::SmBus;
use crate::xbox::{CPU_HZ, irq, to_pit};

/// The ACPI power-management timer's frequency.
pub const ACPI_TIMER_HZ: u64 = 3_375_000;
/// The ACPI timer's port.
const ACPI_TIMER: u16 = 0x8008;
/// The SMBus controller's ports.
const SMBUS_BASE: u16 = 0xC000;

/// Where the MCPX ROM sits while visible.
pub const MCPX_BASE: u32 = 0xFFFF_FE00;
/// The size of the MCPX boot ROM.
pub const MCPX_SIZE: usize = 512;
/// The start of the flash window.
pub const FLASH_BASE: u32 = 0xFF00_0000;
/// The start of the NV2A's RAM aperture.
pub const APERTURE_BASE: u32 = 0xF000_0000;
const APERTURE_END: u32 = 0xF800_0000;
/// The NV2A's registers (BAR0).
pub const NV2A_BASE: u32 = 0xFD00_0000;
/// The APU's registers.
pub const APU_BASE: u32 = 0xFE80_0000;
/// The AC'97 controller's registers.
pub const ACI_BASE: u32 = 0xFEC0_0000;
/// The USB host controllers' registers (USB0, USB1).
pub(crate) const USB_BASES: [u32; 2] = [0xFED0_0000, 0xFED0_8000];
/// The USB controllers' interrupt inputs.
const USB_IRQS: [u8; 2] = [crate::irq::USB0, crate::irq::USB1];

/// Accesses to things that are not modelled yet.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Unhandled {
    /// Memory reads and writes outside RAM, the aperture and flash.
    pub memory: u64,
    /// Port reads and writes no device claims.
    pub ports: u64,
    /// The first 64 distinct unhandled ports and 4 KiB pages (each as
    /// the first address touched in it), for diagnostics: (port, address).
    pub first: Vec<(bool, u32)>,
}

/// The bus the CPU sees.
pub struct Machine {
    ram: crate::ram::Ram,
    flash: Vec<u8>,
    mcpx: Option<Vec<u8>>,
    mcpx_visible: bool,
    /// Where the NV2A's registers are: its PCI BAR0.
    nv2a_base: u32,
    /// The audio processing unit.
    pub apu: Apu,
    /// The AC'97 controller.
    pub aci: Aci,
    /// The USB host controllers: USB0 (the controller ports) and USB1.
    pub usb: [Ohci; 2],
    /// When the next USB frame (a millisecond) is due, in CPU cycles.
    pub(crate) next_usb_frame: u64,
    /// What the host's own input holds on each controller port (the
    /// window's keyboard), and what a debugger puts on top of it (and
    /// whether it replaces it): the pads get the two together.
    host_pads: [PadState; 4],
    injected_pads: [Option<(PadState, bool)>; 4],
    /// The interrupt controllers.
    pub pic: Pic,
    /// The interval timer.
    pub pit: Pit,
    /// PCI configuration.
    pub pci: Pci,
    /// The SMBus and its devices.
    pub smbus: SmBus,
    /// The IDE channel and its drives.
    pub ide: Ide,
    /// The NV2A.
    /// The NV2A, here or on its thread (see `gpu_thread.rs`).
    pub gpu: crate::gpu_thread::GpuSlot,
    cmos: [u8; 128],
    cmos_index: u8,
    port_b: u8,
    /// POST codes written to port 0x80, in order.
    pub post_codes: Vec<u8>,
    /// What was not handled.
    pub unhandled: Unhandled,
    /// The time in CPU cycles, set by the run loop before each instruction.
    pub(crate) now: u64,
    /// A timer was reprogrammed or the SMC asked for something: the run
    /// loop looks after the instruction.
    pub(crate) attention: bool,
    /// All of RAM changed behind the CPU's back (a loader, a save state):
    /// compiled code must go.
    ram_replaced: bool,
    /// RAM a debugger wrote (address, length) since the JIT last asked:
    /// code there is compiled again (cheats and patches).
    debug_written: Vec<(u32, u32)>,
    /// The NV2A's renderer may hold results for RAM (`Nv2a::holding`, as
    /// of its last register write): accesses through the bus check their
    /// pages, and bring the results back first (see [`Machine::settle`]).
    gpu_holding: bool,
    /// The NV2A's registers were written (its renderer may hold more)
    /// since [`Machine::held_pages`] last looked.
    gpu_ran: bool,
    /// The renderer's hold epoch when `gpu_ran` was last set.
    held_seen: u64,
    /// The NV2A's hold epoch the JIT last asked for
    /// ([`Bus::ram_epoch`]).
    epoch_seen: u64,
    /// Pages found not held since the renderer last took on results (the
    /// hold epoch in `.1`): what it holds only grows during push buffer
    /// runs, so between them a page found clear stays clear.
    clear_pages: (Vec<u64>, u64),
}

impl Machine {
    /// A machine with `ram_mib` of RAM, a flash image (its size a power of
    /// two) and optionally the MCPX boot ROM.
    #[must_use]
    pub fn new(ram_mib: usize, flash: Vec<u8>, mcpx: Option<Vec<u8>>) -> Self {
        let mut cmos = [0; 128];
        // Status register D: the RTC's RAM is valid.
        cmos[0x0D] = 0x80;
        Self {
            ram: crate::ram::Ram::new(ram_mib << 20),
            flash,
            mcpx_visible: mcpx.is_some(),
            nv2a_base: NV2A_BASE,
            apu: Apu::new(),
            aci: Aci::new(),
            usb: [Ohci::usb0(), Ohci::usb1()],
            next_usb_frame: crate::xbox::USB_FRAME_CYCLES,
            host_pads: [PadState::default(); 4],
            injected_pads: [None; 4],
            mcpx,
            pic: Pic::default(),
            pit: Pit::default(),
            pci: Pci::new(),
            smbus: SmBus::new(None),
            ide: Ide::new(None, None),
            gpu: crate::gpu_thread::GpuSlot::new(Nv2a::new(ram_mib << 20)),
            cmos,
            cmos_index: 0,
            port_b: 0,
            post_codes: Vec::new(),
            unhandled: Unhandled::default(),
            now: 0,
            attention: false,
            ram_replaced: false,
            debug_written: Vec::new(),
            gpu_holding: false,
            gpu_ran: false,
            held_seen: 0,
            epoch_seen: 0,
            clear_pages: (Vec::new(), u64::MAX),
        }
    }

    /// Installs an EEPROM image (the user's dump; 256 bytes).
    #[must_use]
    pub fn with_eeprom(mut self, eeprom: &[u8]) -> Self {
        self.smbus = SmBus::new(Some(eeprom));
        self
    }

    /// Attaches a hard disk to the IDE master.
    #[must_use]
    pub fn with_disk(mut self, disk: Box<dyn Disk>) -> Self {
        self.ide.set_disk(disk);
        self
    }

    /// Puts a DVD drive with this disc (or none) on the IDE slave.
    #[must_use]
    pub fn with_dvd(mut self, medium: Option<Box<dyn Medium>>) -> Self {
        self.ide.set_dvd(Atapi::new(medium));
        self
    }

    /// After an IDE access: runs a DMA the bus master is ready for, and
    /// raises IRQ 14 if the drive asked.
    fn ide_done(&mut self) {
        if self.ide.dma_ready() {
            self.settle_all();
        }
        self.ide.service(&mut self.ram);
        if self.ide.irq {
            self.ide.irq = false;
            self.pic.pulse(irq::IDE);
        }
    }

    /// Hides or shows the MCPX ROM again (a reset shows it).
    pub(crate) fn reset_devices(&mut self) {
        self.mcpx_visible = self.mcpx.is_some();
        self.pic = Pic::default();
        self.pit = Pit::default();
        self.pci = Pci::new();
        self.nv2a_base = NV2A_BASE;
        self.apu = Apu::new();
        self.aci = Aci::new();
        self.settle_all();
        let threaded = self.gpu.threaded();
        *self.gpu.get() = Nv2a::new(self.ram.len());
        self.gpu.get().set_deferred(threaded);
        self.gpu_holding = false;
    }

    /// Brings `addr..addr + len` of RAM up to date with the NV2A's
    /// renderer, if it may hold results there. Accesses through the bus
    /// do this themselves; the APU does not (it reads and writes its own
    /// structures, never surfaces).
    #[inline]
    pub fn settle(&mut self, addr: u32, len: u32) {
        if self.gpu_holding {
            self.settle_held(addr, len);
        }
    }

    #[cold]
    #[inline(never)]
    fn settle_held(&mut self, addr: u32, len: u32) {
        let epoch = self.gpu.get().hold_epoch();
        let (clear, seen) = &mut self.clear_pages;
        if *seen != epoch {
            clear.clear();
            clear.resize(self.ram.len().div_ceil(4096 * 64), 0);
            *seen = epoch;
        }
        let first = addr as usize / 4096;
        let last = (addr as usize + len.max(1) as usize - 1) / 4096;
        let known =
            (first..=last).all(|p| clear.get(p / 64).is_some_and(|w| w >> (p % 64) & 1 != 0));
        if known {
            return;
        }
        if self.gpu.get().holds(addr, len) {
            self.settle_all();
            return;
        }
        for p in first..=last {
            if let Some(w) = self.clear_pages.0.get_mut(p / 64) {
                *w |= 1 << (p % 64);
            }
        }
    }

    /// RAM changed behind the CPU model's back (the hypervisor ran the
    /// guest): compiled code goes.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn ram_changed(&mut self) {
        self.ram_replaced = true;
    }

    /// RAM's host memory, for the hypervisor to map.
    #[cfg(windows)]
    pub(crate) fn guest_memory(&self) -> &xbox_hv::GuestMemory {
        self.ram.guest_memory()
    }

    /// The RAM the NV2A's renderer may hold results for (page-aligned
    /// runs): none unless it is holding.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn held_pages(&mut self) -> Option<Vec<(u32, u32)>> {
        if !std::mem::take(&mut self.gpu_ran) {
            return None;
        }
        Some(if self.gpu_holding { self.gpu.get().held() } else { Vec::new() })
    }

    /// Brings all of RAM up to date with the NV2A's renderer.
    pub fn settle_all(&mut self) {
        if self.gpu_holding {
            self.gpu.get().settle(&mut self.ram);
            self.gpu_holding = false;
        }
    }

    /// The scanned-out picture, with every draw in RAM.
    pub fn picture(&mut self) -> Option<xbox_gpu::Picture> {
        // Only the scanned-out surface needs its draws: reading back
        // everything the renderer holds each frame cost the window a third
        // of its speed.
        match self.gpu.get().scanout() {
            Some((a, n)) if self.gpu_holding => {
                self.gpu.get().settle_range(&mut self.ram, a, n);
                self.gpu_holding = self.gpu.get().holding();
            }
            _ => self.settle_all(),
        }
        self.gpu.get().picture(&self.ram)
    }

    /// The ACPI timer's 24-bit count now.
    fn acpi_timer(&self) -> u32 {
        let ticks = u128::from(self.now) * u128::from(ACPI_TIMER_HZ) / u128::from(CPU_HZ);
        (ticks & 0xFF_FFFF) as u32
    }

    /// RAM. It may lack draws the NV2A's renderer still holds: see
    /// [`Machine::settle_all`].
    #[must_use]
    pub fn ram(&self) -> &[u8] {
        &self.ram
    }

    /// RAM, writable (for loaders and tests), with every draw in it.
    pub fn ram_mut(&mut self) -> &mut [u8] {
        self.settle_all();
        self.ram_replaced = true;
        &mut self.ram
    }

    /// Whether the MCPX ROM is mapped over the top of flash.
    #[must_use]
    pub fn mcpx_visible(&self) -> bool {
        self.mcpx_visible
    }

    #[cold]
    fn unhandled(&mut self, port: bool, at: u32) {
        if port {
            self.unhandled.ports += 1;
        } else {
            self.unhandled.memory += 1;
        }
        let same =
            |&(p, a): &(bool, u32)| p == port && (if port { a == at } else { a >> 12 == at >> 12 });
        if self.unhandled.first.len() < 64 && !self.unhandled.first.iter().any(same) {
            self.unhandled.first.push((port, at));
        }
    }

    /// A byte for a debugger, without side effects: RAM, the aperture,
    /// flash (or the MCPX ROM over it) and the NV2A's registers. `None`
    /// for anything else.
    pub fn peek(&mut self, addr: u32) -> Option<u8> {
        self.settle(addr, 1);
        if let Some(&b) = self.ram.get(addr as usize) {
            return Some(b);
        }
        let in_aperture = (APERTURE_BASE..APERTURE_END).contains(&addr);
        let gpu = addr.wrapping_sub(self.nv2a_base) < REGISTERS_SIZE;
        let apu = addr.wrapping_sub(APU_BASE) < APU_SIZE;
        let aci = addr.wrapping_sub(ACI_BASE) < ACI_SIZE;
        let usb = Self::usb_at(addr).is_some();
        (in_aperture || gpu || apu || aci || usb || addr >= FLASH_BASE)
            .then(|| self.slow_read8(addr))
    }

    /// Writes a byte for a debugger: RAM and the aperture only (flash is
    /// read-only, registers have side effects). Returns whether it wrote.
    pub fn poke(&mut self, addr: u32, v: u8) -> bool {
        self.settle(addr, 1);
        if let Some(b) = self.ram.get_mut(addr as usize) {
            if *b != v {
                *b = v;
                self.debug_wrote(addr, 1);
            }
            return true;
        }
        if (APERTURE_BASE..APERTURE_END).contains(&addr) && !self.ram.is_empty() {
            let at = (addr - APERTURE_BASE) as usize % self.ram.len();
            self.settle(at as u32, 1);
            self.ram[at] = v;
            return true;
        }
        false
    }

    /// Notes a debugger's write to RAM for the JIT, merging it with the
    /// last one when they touch (a run of byte writes is one range).
    fn debug_wrote(&mut self, addr: u32, len: u32) {
        if let Some((a, n)) = self.debug_written.last_mut() {
            if addr >= *a && addr <= *a + *n {
                *n = (*n).max(addr + len - *a);
                return;
            }
        }
        if self.debug_written.len() >= 4096 {
            // Too many to track: recompile everything.
            self.debug_written.clear();
            self.ram_replaced = true;
            return;
        }
        self.debug_written.push((addr, len));
    }

    /// RAM `addr..addr + len` for a debugger's bulk read, with every draw
    /// in it; `None` past the end of RAM.
    pub fn peek_ram(&mut self, addr: u32, len: u32) -> Option<&[u8]> {
        let end = (addr as usize).checked_add(len as usize)?;
        if end > self.ram.len() {
            return None;
        }
        self.settle(addr, len);
        Some(&self.ram[addr as usize..end])
    }

    /// Runs an APU audio frame.
    pub(crate) fn apu_frame(&mut self) {
        self.apu.frame(&mut self.ram);
        self.update_apu_irq();
    }

    /// Runs a USB frame on both controllers.
    pub(crate) fn usb_frame(&mut self) {
        for usb in &mut self.usb {
            usb.frame(&mut self.ram);
        }
        self.update_usb_irqs();
    }

    /// Drives IRQ 1 and 9 from the USB controllers' interrupt lines.
    fn update_usb_irqs(&mut self) {
        for (usb, irq) in self.usb.iter().zip(USB_IRQS) {
            self.pic.set_irq(irq, usb.irq());
        }
    }

    /// The USB controller whose registers `addr` is in, and the offset.
    fn usb_at(addr: u32) -> Option<(usize, u32)> {
        USB_BASES
            .iter()
            .position(|&b| addr.wrapping_sub(b) < OHCI_SIZE)
            .map(|i| (i, addr - USB_BASES[i]))
    }

    /// Plugs a controller into controller port `player` (1–4).
    pub fn plug_pad(&mut self, player: usize) {
        if let Some(&port) = PLAYER_PORTS.get(player.wrapping_sub(1)) {
            if !self.usb[0].has_pad(port) {
                self.usb[0].plug_pad(port);
                self.update_usb_irqs();
            }
        }
    }

    /// Whether controller port `player` (1–4) has a controller.
    #[must_use]
    pub fn has_pad(&self, player: usize) -> bool {
        PLAYER_PORTS.get(player.wrapping_sub(1)).is_some_and(|&port| self.usb[0].has_pad(port))
    }

    /// What the host's own input (the window's keyboard) holds on
    /// controller port `player` (1–4).
    pub fn set_pad(&mut self, player: usize, state: PadState) {
        if let Some(held) = self.host_pads.get_mut(player.wrapping_sub(1)) {
            *held = state;
            self.update_pad(player);
        }
    }

    /// What a debugger holds on controller port `player` (1–4), on top of
    /// the host's input or (`exclusive`) instead of it; `None` lets go.
    pub fn inject_pad(&mut self, player: usize, state: Option<(PadState, bool)>) {
        if let Some(held) = self.injected_pads.get_mut(player.wrapping_sub(1)) {
            *held = state;
            self.update_pad(player);
        }
    }

    /// Gives the controller on port `player` the host's and the debugger's
    /// input together: buttons pressed in either (the harder press), the
    /// debugger's sticks where it moves them.
    fn update_pad(&mut self, player: usize) {
        let (Some(&port), Some(&host), Some(&injected)) = (
            PLAYER_PORTS.get(player.wrapping_sub(1)),
            self.host_pads.get(player.wrapping_sub(1)),
            self.injected_pads.get(player.wrapping_sub(1)),
        ) else {
            return;
        };
        let state = match injected {
            None => host,
            Some((s, true)) => s,
            Some((s, false)) => PadState {
                buttons: host.buttons | s.buttons,
                analog: std::array::from_fn(|i| host.analog[i].max(s.analog[i])),
                sticks: std::array::from_fn(|i| {
                    if s.sticks[i] != 0 { s.sticks[i] } else { host.sticks[i] }
                }),
            },
        };
        self.usb[0].set_pad(port, state);
    }

    /// Drives IRQ 5 from the APU's interrupt line.
    fn update_apu_irq(&mut self) {
        let level = self.apu.irq();
        self.pic.set_irq(irq::APU, level);
    }

    /// Re-drives IRQ 3 from the NV2A's interrupt line.
    pub(crate) fn update_gpu_irq(&mut self) {
        if self.gpu.away() {
            // Looked at when it comes back.
            return;
        }
        let level = self.gpu.get().irq();
        self.pic.set_irq(irq::GPU, level);
    }

    /// A 32-bit access to the NV2A, if `addr` is in its registers.
    fn gpu_read32(&mut self, addr: u32) -> Option<u32> {
        let off = addr.wrapping_sub(self.nv2a_base);
        (off < REGISTERS_SIZE && addr & 3 == 0)
            .then(|| self.gpu.get().read32(off, self.now, &self.ram))
    }

    fn gpu_write32(&mut self, addr: u32, v: u32) -> bool {
        let off = addr.wrapping_sub(self.nv2a_base);
        if off >= REGISTERS_SIZE || addr & 3 != 0 {
            return false;
        }
        self.gpu.get().write32(off, v, self.now, &mut self.ram);
        self.gpu_written();
        true
    }

    /// After a write to the NV2A's registers, which may have run the push
    /// buffer.
    fn gpu_written(&mut self) {
        // With the NV2A on its thread, a push buffer run goes there; what
        // it holds and its interrupt are looked at when it comes back.
        self.gpu.kick(&mut self.ram);
        if !self.gpu.away() {
            self.gpu_synced();
        }
    }

    /// Takes the NV2A back if its thread is done, and looks at what it
    /// holds and its interrupt (the run loops call it often).
    pub(crate) fn poll_gpu(&mut self) {
        if self.gpu.take_returned() {
            self.gpu_synced();
        }
    }

    /// Runs the NV2A's push buffer on a thread of its own (see
    /// `gpu_thread.rs`), or within the register writes again.
    pub fn set_gpu_thread(&mut self, on: bool) {
        self.gpu.set_threaded(on);
    }

    /// What the NV2A's thread calls when it is done (the hypervisor stops
    /// the CPU, so the run loop sees it at once).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn set_gpu_notify(&mut self, f: Option<crate::gpu_thread::Notify>) {
        self.gpu.set_notify(f);
    }

    /// What the NV2A holds and its interrupt, after it ran.
    fn gpu_synced(&mut self) {
        let holding = self.gpu.get().holding();
        // Only a push buffer run that left results (a new hold epoch), or
        // results brought back, changes what the renderer holds.
        if holding != self.gpu_holding || self.gpu.get().hold_epoch() != self.held_seen {
            self.held_seen = self.gpu.get().hold_epoch();
            self.gpu_ran = true;
        }
        self.gpu_holding = holding;
        self.update_gpu_irq();
    }

    /// A byte outside RAM.
    #[inline(never)]
    fn slow_read8(&mut self, addr: u32) -> u8 {
        let gpu = addr.wrapping_sub(self.nv2a_base);
        if gpu < REGISTERS_SIZE {
            return self.gpu.get().read8(gpu, self.now, &self.ram);
        }
        let apu = addr.wrapping_sub(APU_BASE);
        if apu < APU_SIZE {
            return self.apu.read8(apu);
        }
        let aci = addr.wrapping_sub(ACI_BASE);
        if aci < ACI_SIZE {
            return self.aci.read8(aci);
        }
        if let Some((i, o)) = Self::usb_at(addr) {
            return (self.usb[i].read32(o) >> (8 * (o & 3))) as u8;
        }
        if (APERTURE_BASE..APERTURE_END).contains(&addr) && !self.ram.is_empty() {
            let at = (addr - APERTURE_BASE) as usize % self.ram.len();
            self.settle(at as u32, 1);
            return self.ram[at];
        }
        if addr >= FLASH_BASE {
            if self.mcpx_visible && addr >= MCPX_BASE {
                if let Some(rom) = &self.mcpx {
                    return rom.get((addr - MCPX_BASE) as usize).copied().unwrap_or(0xFF);
                }
            }
            if self.flash.is_empty() {
                return 0xFF;
            }
            return self.flash[addr as usize & (self.flash.len() - 1)];
        }
        self.unhandled(false, addr);
        0
    }

    #[inline(never)]
    fn slow_write8(&mut self, addr: u32, v: u8) {
        let gpu = addr.wrapping_sub(self.nv2a_base);
        if gpu < REGISTERS_SIZE {
            self.gpu.get().write8(gpu, v, self.now, &mut self.ram);
            return self.gpu_written();
        }
        let apu = addr.wrapping_sub(APU_BASE);
        if apu < APU_SIZE {
            self.apu.write8(apu, v, &mut self.ram);
            return self.update_apu_irq();
        }
        let aci = addr.wrapping_sub(ACI_BASE);
        if aci < ACI_SIZE {
            return self.aci.write8(aci, v);
        }
        if let Some((i, o)) = Self::usb_at(addr) {
            // The byte in its place, the others 0: right for the registers
            // written a bit at a time (write 1 to set or clear).
            self.usb[i].write32(o, u32::from(v) << (8 * (o & 3)));
            return self.update_usb_irqs();
        }
        if (APERTURE_BASE..APERTURE_END).contains(&addr) && !self.ram.is_empty() {
            let at = (addr - APERTURE_BASE) as usize % self.ram.len();
            self.settle(at as u32, 1);
            self.ram[at] = v;
            return;
        }
        // Flash is written through its command protocol; not modelled yet.
        self.unhandled(false, addr);
    }

    fn port_read8(&mut self, port: u16) -> u8 {
        match port {
            0x20 | 0x21 | 0xA0 | 0xA1 => self.pic.read(port),
            0x40..=0x43 => self.pit.read(port, to_pit(self.now)),
            // Port B: the refresh toggle flips every read.
            0x61 => {
                self.port_b ^= 0x10;
                self.port_b
            }
            0x70 => self.cmos_index,
            0x71 => self.cmos[usize::from(self.cmos_index & 0x7F)],
            0xCF8..=0xCFF => self.pci.read(port, 1) as u8,
            0x8008..=0x800B => (self.acpi_timer() >> (8 * (port - ACPI_TIMER))) as u8,
            0xC000..=0xC00F => self.smbus.read(port - SMBUS_BASE),
            0x1F0 => self.ide.read_data() as u8,
            0x1F1..=0x1F7 | 0x3F6 => self.ide.read(port),
            0xFF60..=0xFF67 => self.ide.bm_read(port - 0xFF60),
            _ => {
                self.unhandled(true, u32::from(port));
                0xFF
            }
        }
    }

    fn port_write8(&mut self, port: u16, v: u8) {
        match port {
            0x20 | 0x21 | 0xA0 | 0xA1 => self.pic.write(port, v),
            0x40..=0x43 => {
                self.pit.write(port, v, to_pit(self.now));
                self.attention = true;
            }
            0xC000..=0xC00F => {
                self.smbus.write(port - SMBUS_BASE, v);
                if self.smbus.interrupt {
                    self.smbus.interrupt = false;
                    self.pic.pulse(irq::SMBUS);
                }
                self.attention = true;
            }
            0x61 => self.port_b = (self.port_b & 0xF0) | (v & 0x0F),
            0x70 => self.cmos_index = v,
            0x71 => self.cmos[usize::from(self.cmos_index & 0x7F)] = v,
            0x80 => self.post_codes.push(v),
            0x1F0 => {
                self.ide.write_data(u16::from(v));
                self.ide_done();
            }
            0x1F1..=0x1F7 | 0x3F6 => {
                self.ide.write(port, v);
                self.ide_done();
            }
            0xFF60..=0xFF67 => {
                self.ide.bm_write(port - 0xFF60, v);
                self.ide_done();
            }
            0xCF8..=0xCFF => self.pci_write(port, u32::from(v), 1),
            _ => self.unhandled(true, u32::from(port)),
        }
    }

    fn pci_write(&mut self, port: u16, v: u32, width: u32) {
        if let Some((at, reg, value)) = self.pci.write(port, v, width) {
            if at == LPC && reg == LPC_ROM_CONTROL && value & 2 != 0 {
                self.mcpx_visible = false;
            }
            if at == pci::NV2A && (0x10..0x14).contains(&reg) {
                self.nv2a_base = self.pci.memory_bar(pci::NV2A, 0);
            }
        }
    }

    fn ram_slice(&self, addr: u32, n: usize) -> Option<&[u8]> {
        self.ram.get(addr as usize..(addr as usize).checked_add(n)?)
    }
}

impl Bus for Machine {
    #[inline]
    fn code(&mut self, addr: u32) -> Option<&[u8]> {
        self.settle(addr & !0xFFF, 0x1000);
        let start = addr as usize;
        self.ram.get(start..(start | 0xFFF) + 1)
    }

    /// RAM: its accesses have no side effects. (The GPU and the APU also
    /// write it, without telling the JIT; they write surfaces and sound
    /// structures, not code.)
    fn ram(&mut self) -> Option<&mut [u8]> {
        Some(&mut self.ram)
    }

    fn set_now(&mut self, cycles: u64) {
        self.now = cycles;
    }

    fn needs_service(&mut self) -> bool {
        self.attention || self.gpu.done() || self.gpu.get().hold_epoch() != self.epoch_seen
    }

    fn ram_epoch(&mut self) -> u64 {
        self.epoch_seen = self.gpu.get().hold_epoch();
        self.epoch_seen
    }

    fn settle(&mut self, addr: u32, len: u32) {
        Machine::settle(self, addr, len);
    }

    fn device_writes(&mut self, f: &mut dyn FnMut(u32, u32)) {
        if std::mem::take(&mut self.ram_replaced) {
            self.ide.written.clear();
            f(0, self.ram.len() as u32);
        }
        for (addr, len) in self.ide.written.drain(..) {
            f(addr, len);
        }
        for (addr, len) in self.debug_written.drain(..) {
            f(addr, len);
        }
    }

    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.settle(addr, 1);
        match self.ram.get(addr as usize) {
            Some(&b) => b,
            None => self.slow_read8(addr),
        }
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        self.settle(addr, 2);
        match self.ram_slice(addr, 2) {
            Some(b) => u16::from_le_bytes([b[0], b[1]]),
            None => {
                u16::from_le_bytes([self.slow_read8(addr), self.slow_read8(addr.wrapping_add(1))])
            }
        }
    }

    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        self.settle(addr, 4);
        match self.ram_slice(addr, 4) {
            Some(b) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            None => match self.gpu_read32(addr) {
                Some(v) => v,
                None if addr.wrapping_sub(APU_BASE) < APU_SIZE && addr & 3 == 0 => {
                    self.apu.read32(addr - APU_BASE)
                }
                None if addr.wrapping_sub(ACI_BASE) < ACI_SIZE && addr & 3 == 0 => {
                    self.aci.read32(addr - ACI_BASE)
                }
                None if addr & 3 == 0 && Self::usb_at(addr).is_some() => {
                    let (i, o) = Self::usb_at(addr).expect("checked");
                    self.usb[i].read32(o)
                }
                None => u32::from_le_bytes(std::array::from_fn(|i| {
                    self.slow_read8(addr.wrapping_add(i as u32))
                })),
            },
        }
    }

    #[inline]
    fn write8(&mut self, addr: u32, value: u8) {
        self.settle(addr, 1);
        match self.ram.get_mut(addr as usize) {
            Some(b) => *b = value,
            None => self.slow_write8(addr, value),
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, value: u16) {
        for (i, b) in value.to_le_bytes().into_iter().enumerate() {
            self.write8(addr.wrapping_add(i as u32), b);
        }
    }

    #[inline]
    fn write32(&mut self, addr: u32, value: u32) {
        self.settle(addr, 4);
        let a = addr as usize;
        match self.ram.get_mut(a..a.wrapping_add(4)) {
            Some(b) if a < usize::MAX - 4 => b.copy_from_slice(&value.to_le_bytes()),
            _ => {
                if self.gpu_write32(addr, value) {
                    return;
                }
                if addr.wrapping_sub(APU_BASE) < APU_SIZE && addr & 3 == 0 {
                    self.apu.write32(addr - APU_BASE, value, &mut self.ram);
                    return self.update_apu_irq();
                }
                if addr.wrapping_sub(ACI_BASE) < ACI_SIZE && addr & 3 == 0 {
                    return self.aci.write32(addr - ACI_BASE, value);
                }
                if let Some((i, o)) = Self::usb_at(addr).filter(|_| addr & 3 == 0) {
                    self.usb[i].write32(o, value);
                    return self.update_usb_irqs();
                }
                for (i, b) in value.to_le_bytes().into_iter().enumerate() {
                    self.write8(addr.wrapping_add(i as u32), b);
                }
            }
        }
    }

    fn io_read8(&mut self, port: u16) -> u8 {
        self.port_read8(port)
    }

    fn io_read16(&mut self, port: u16) -> u16 {
        if (0xCFC..0xD00).contains(&port) {
            return self.pci.read(port, 2) as u16;
        }
        if port == 0x1F0 {
            let v = self.ide.read_data();
            self.ide_done();
            return v;
        }
        u16::from_le_bytes([self.port_read8(port), self.port_read8(port.wrapping_add(1))])
    }

    fn io_read32(&mut self, port: u16) -> u32 {
        if (0xCF8..0xD00).contains(&port) {
            return self.pci.read(port, 4);
        }
        if port == ACPI_TIMER {
            return self.acpi_timer();
        }
        if port == 0x1F0 {
            let lo = self.ide.read_data();
            let hi = self.ide.read_data();
            self.ide_done();
            return u32::from(lo) | (u32::from(hi) << 16);
        }
        u32::from_le_bytes(std::array::from_fn(|i| self.port_read8(port.wrapping_add(i as u16))))
    }

    fn io_write8(&mut self, port: u16, value: u8) {
        self.port_write8(port, value);
    }

    fn io_write16(&mut self, port: u16, value: u16) {
        if (0xCFC..0xD00).contains(&port) {
            return self.pci_write(port, u32::from(value), 2);
        }
        if port == 0x1F0 {
            self.ide.write_data(value);
            return self.ide_done();
        }
        for (i, b) in value.to_le_bytes().into_iter().enumerate() {
            self.port_write8(port.wrapping_add(i as u16), b);
        }
    }

    fn io_write32(&mut self, port: u16, value: u32) {
        if (0xCF8..0xD00).contains(&port) {
            return self.pci_write(port, value, 4);
        }
        if port == 0x1F0 {
            self.ide.write_data(value as u16);
            self.ide.write_data((value >> 16) as u16);
            return self.ide_done();
        }
        for (i, b) in value.to_le_bytes().into_iter().enumerate() {
            self.port_write8(port.wrapping_add(i as u16), b);
        }
    }

    #[inline]
    fn intr(&mut self) -> bool {
        self.pic.intr()
    }

    fn acknowledge_interrupt(&mut self) -> u8 {
        self.pic.acknowledge()
    }
}

/// What a save state holds of the machine: RAM and the chipset's own
/// registers, then each device in a named part. The flash and MCPX images
/// are the host's (a state is tied to them by fingerprint); the POST code
/// and unhandled-access logs are for debuggers.
impl Machine {
    /// The flash image and the MCPX boot ROM, if any.
    pub(crate) fn firmware(&self) -> (&[u8], Option<&[u8]>) {
        (&self.flash, self.mcpx.as_deref())
    }

    pub(crate) fn save_state(&self, w: &mut xbox_state::Writer) {
        use xbox_state::State;
        w.section("memory", |w| {
            w.length(self.ram.len());
            w.bytes(&self.ram);
            (self.mcpx_visible, self.nv2a_base).save(w);
            (self.cmos, self.cmos_index, self.port_b).save(w);
            (self.now, self.attention).save(w);
        });
        w.section("pic", |w| self.pic.save(w));
        w.section("pit", |w| self.pit.save(w));
        w.section("pci", |w| self.pci.save(w));
        w.section("smbus", |w| self.smbus.save(w));
        w.section("ide", |w| self.ide.save(w));
        w.section("apu", |w| {
            self.apu.save(w);
            self.aci.save(w);
        });
        w.section("nv2a", |w| self.gpu.with(|g| g.save(w)));
        w.section("usb", |w| {
            self.next_usb_frame.save(w);
            self.usb[0].save(w);
            self.usb[1].save(w);
        });
    }

    pub(crate) fn load_state(
        &mut self,
        r: &mut xbox_state::Reader<'_>,
    ) -> Result<(), xbox_state::Error> {
        use xbox_state::State;
        r.section("memory", |r| {
            let len = r.length()?;
            if len != self.ram.len() {
                return Err(xbox_state::Error::invalid(format!(
                    "{} MiB of RAM saved, {} here",
                    len >> 20,
                    self.ram.len() >> 20
                )));
            }
            self.ram.copy_from_slice(r.bytes(len)?);
            self.ram_replaced = true;
            let mut chipset = (self.mcpx_visible, self.nv2a_base);
            chipset.load(r)?;
            (self.mcpx_visible, self.nv2a_base) = chipset;
            let mut cmos = (self.cmos, self.cmos_index, self.port_b);
            cmos.load(r)?;
            (self.cmos, self.cmos_index, self.port_b) = cmos;
            let mut run = (self.now, self.attention);
            run.load(r)?;
            (self.now, self.attention) = run;
            Ok(())
        })?;
        r.section("pic", |r| self.pic.load(r))?;
        r.section("pit", |r| self.pit.load(r))?;
        r.section("pci", |r| self.pci.load(r))?;
        r.section("smbus", |r| self.smbus.load(r))?;
        r.section("ide", |r| self.ide.load(r))?;
        r.section("apu", |r| {
            self.apu.load(r)?;
            self.aci.load(r)
        })?;
        r.section("nv2a", |r| self.gpu.get().load(r))?;
        self.gpu.get().after_load();
        // States from before USB have none: the controllers start afresh.
        if r.remaining() == 0 {
            self.usb = [Ohci::usb0(), Ohci::usb1()];
            self.next_usb_frame = 0;
            return Ok(());
        }
        r.section("usb", |r| {
            self.next_usb_frame.load(r)?;
            self.usb[0].load(r)?;
            self.usb[1].load(r)
        })?;
        self.update_usb_irqs();
        Ok(())
    }
}

impl Drop for Machine {
    fn drop(&mut self) {
        // The NV2A's thread uses RAM: it must be done before RAM goes.
        self.gpu.get();
    }
}
