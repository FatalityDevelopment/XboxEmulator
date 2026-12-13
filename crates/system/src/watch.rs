//! Watchpoints: the interpreter stepped through a bus that notes the data
//! accesses to watched physical ranges, for a debugger that pauses after
//! the instruction that made one (as a data breakpoint traps).
//!
//! Only the interpreter goes through it: it reaches memory through the
//! bus alone (the JIT and the hypervisor read RAM directly, so a console
//! with watchpoints set runs instruction by instruction). Instruction
//! fetches are not data accesses and are not watched.

use xbox_cpu::Bus;

use crate::machine::Machine;

/// A physical range to watch, and which accesses count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Watch {
    /// The first byte.
    pub start: u32,
    /// One past the last byte.
    pub end: u32,
    /// Reads count.
    pub read: bool,
    /// Writes count.
    pub write: bool,
    /// The debugger's id for it.
    pub id: u64,
    /// The linear address `start` is at (for reporting the access).
    pub linear: u32,
}

/// An access a watch saw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hit {
    /// The watch's id.
    pub id: u64,
    /// The physical address accessed.
    pub address: u32,
    /// Bytes accessed (1, 2 or 4).
    pub size: u8,
    /// The value read or written.
    pub value: u32,
    /// A write (else a read).
    pub write: bool,
    /// The linear address accessed (through the watch's `linear`).
    pub linear: u32,
    /// The linear address of the instruction that made the access.
    pub pc: u32,
}

/// The machine's bus, watching.
pub(crate) struct Watching<'a> {
    pub(crate) machine: &'a mut Machine,
    pub(crate) watches: &'a [Watch],
    /// The first access seen.
    pub(crate) hit: Option<Hit>,
}

impl Watching<'_> {
    fn note(&mut self, address: u32, size: u8, value: u32, write: bool) {
        if self.hit.is_some() {
            return;
        }
        let end = address.saturating_add(u32::from(size));
        if let Some(w) = self
            .watches
            .iter()
            .find(|w| (if write { w.write } else { w.read }) && address < w.end && w.start < end)
        {
            let linear = w.linear.wrapping_add(address.saturating_sub(w.start));
            self.hit = Some(Hit { id: w.id, address, size, value, write, linear, pc: 0 });
        }
    }
}

impl Bus for Watching<'_> {
    fn read8(&mut self, addr: u32) -> u8 {
        let v = self.machine.read8(addr);
        self.note(addr, 1, v.into(), false);
        v
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let v = self.machine.read16(addr);
        self.note(addr, 2, v.into(), false);
        v
    }

    fn read32(&mut self, addr: u32) -> u32 {
        let v = self.machine.read32(addr);
        self.note(addr, 4, v, false);
        v
    }

    fn write8(&mut self, addr: u32, value: u8) {
        self.note(addr, 1, value.into(), true);
        self.machine.write8(addr, value);
    }

    fn write16(&mut self, addr: u32, value: u16) {
        self.note(addr, 2, value.into(), true);
        self.machine.write16(addr, value);
    }

    fn write32(&mut self, addr: u32, value: u32) {
        self.note(addr, 4, value, true);
        self.machine.write32(addr, value);
    }

    fn code(&mut self, addr: u32) -> Option<&[u8]> {
        self.machine.code(addr)
    }

    fn set_now(&mut self, cycles: u64) {
        self.machine.set_now(cycles);
    }

    fn needs_service(&mut self) -> bool {
        self.machine.needs_service()
    }

    fn ram_epoch(&mut self) -> u64 {
        self.machine.ram_epoch()
    }

    fn settle(&mut self, addr: u32, len: u32) {
        Bus::settle(self.machine, addr, len);
    }

    fn device_writes(&mut self, f: &mut dyn FnMut(u32, u32)) {
        self.machine.device_writes(f);
    }

    fn io_read8(&mut self, port: u16) -> u8 {
        self.machine.io_read8(port)
    }

    fn io_read16(&mut self, port: u16) -> u16 {
        self.machine.io_read16(port)
    }

    fn io_read32(&mut self, port: u16) -> u32 {
        self.machine.io_read32(port)
    }

    fn io_write8(&mut self, port: u16, value: u8) {
        self.machine.io_write8(port, value);
    }

    fn io_write16(&mut self, port: u16, value: u16) {
        self.machine.io_write16(port, value);
    }

    fn io_write32(&mut self, port: u16, value: u32) {
        self.machine.io_write32(port, value);
    }

    fn intr(&mut self) -> bool {
        self.machine.intr()
    }

    fn acknowledge_interrupt(&mut self) -> u8 {
        self.machine.acknowledge_interrupt()
    }
}
