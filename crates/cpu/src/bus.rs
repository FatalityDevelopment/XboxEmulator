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
