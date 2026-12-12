//! The CPU's view of the machine: physical memory, the port space and the
//! interrupt line.

/// Physical memory, I/O ports and the INTR line as the CPU sees them.
///
/// Memory addresses are physical (after segmentation and paging). They may
/// be unaligned, but an access never crosses a 4 KiB page: the CPU splits
/// those into bytes.
pub trait Bus {
    /// Reads a byte.
    fn read8(&mut self, addr: u32) -> u8;
    /// Reads 16 bits, little-endian.
    fn read16(&mut self, addr: u32) -> u16;
    /// Reads 32 bits, little-endian.
    fn read32(&mut self, addr: u32) -> u32;
    /// Writes a byte.
    fn write8(&mut self, addr: u32, value: u8);
    /// Writes 16 bits, little-endian.
    fn write16(&mut self, addr: u32, value: u16);
    /// Writes 32 bits, little-endian.
    fn write32(&mut self, addr: u32, value: u32);

    /// The bytes of RAM from `addr` to the end of its 4 KiB page, if `addr`
    /// is plain RAM: the decoded-instruction cache compares instructions
    /// with them. `None` (the default) means no caching there.
    #[inline]
    fn code(&mut self, addr: u32) -> Option<&[u8]> {
        let _ = addr;
        None
    }

    /// All of RAM, if the bus has plain RAM at physical 0 whose accesses
    /// have no side effects: compiled blocks read and write it directly.
    /// `None` (the default) means no JIT.
    #[inline]
    fn ram(&mut self) -> Option<&mut [u8]> {
        None
    }

    /// Tells the bus the time, in CPU cycles, of an access the JIT is about
    /// to make in the middle of a block (the interpreter's run loop sets the
    /// time before each instruction itself).
    #[inline]
    fn set_now(&mut self, cycles: u64) {
        let _ = cycles;
    }

    /// Whether a device asked the run loop to look at it after this
    /// instruction (the JIT then stops the block there).
    #[inline]
    fn needs_service(&mut self) -> bool {
        false
    }

    /// After a device access in a block: whether the run must stop there,
    /// because a device wants the run loop ([`Bus::needs_service`]) or an
    /// interrupt is raised that the CPU would take (`interrupts`: IF is
    /// set). One call, so the JIT pays one dispatch for it.
    #[inline]
    fn stop_after_device(&mut self, interrupts: bool) -> bool {
        self.needs_service() || (interrupts && self.intr())
    }

    /// A count that changes when a device starts holding results for
    /// pages of RAM it has not written there yet (the host GPU renderer):
    /// the JIT then drops its direct accesses to RAM, so the next access
    /// to each page goes through the bus, which brings them back first.
    /// The device access that starts it makes [`Bus::needs_service`] true
    /// until this is asked.
    #[inline]
    fn ram_epoch(&mut self) -> u64 {
        0
    }

    /// Brings `addr..addr + len` of RAM up to date, for a reader that
    /// does not go through the bus (the JIT reading code to compile).
    #[inline]
    fn settle(&mut self, addr: u32, len: u32) {
        let _ = (addr, len);
    }

    /// Hands `f` each range of RAM (address, length) that devices wrote
    /// since the last call (DMA), so code there is compiled again.
    #[inline]
    fn device_writes(&mut self, f: &mut dyn FnMut(u32, u32)) {
        let _ = f;
    }

    /// Reads a byte from an I/O port.
    fn io_read8(&mut self, port: u16) -> u8;
    /// Reads 16 bits from an I/O port.
    fn io_read16(&mut self, port: u16) -> u16;
    /// Reads 32 bits from an I/O port.
    fn io_read32(&mut self, port: u16) -> u32;
    /// Writes a byte to an I/O port.
    fn io_write8(&mut self, port: u16, value: u8);
    /// Writes 16 bits to an I/O port.
    fn io_write16(&mut self, port: u16, value: u16);
    /// Writes 32 bits to an I/O port.
    fn io_write32(&mut self, port: u16, value: u32);

    /// Whether the interrupt controller is asserting INTR. Only asked while
    /// EFLAGS.IF is set, between instructions.
    #[inline]
    fn intr(&mut self) -> bool {
        false
    }

    /// The interrupt acknowledge cycle: the vector of the interrupt the
    /// controller is raising. Only called after [`Bus::intr`] returned true.
    fn acknowledge_interrupt(&mut self) -> u8 {
        0
    }
}
