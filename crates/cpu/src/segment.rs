//! Segment registers and their hidden descriptor caches, and descriptors as
//! stored in the GDT and LDT.
//!
//! Reference: Intel SDM volume 3, "Segment Descriptors".

/// A segment register, numbered as in the ModRM `sreg` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Seg {
    /// Extra (string destinations).
    Es = 0,
    /// Code.
    Cs = 1,
    /// Stack.
    Ss = 2,
    /// Data (the default).
    Ds = 3,
    /// Extra; on the Xbox, the kernel's per-thread block.
    Fs = 4,
    /// Extra.
    Gs = 5,
}

impl Seg {
    /// All six, in encoding order.
    pub const ALL: [Self; 6] = [Self::Es, Self::Cs, Self::Ss, Self::Ds, Self::Fs, Self::Gs];

    /// The register with encoding `index` (0–5).
    #[must_use]
    pub fn from_index(index: u8) -> Option<Self> {
        Self::ALL.get(usize::from(index)).copied()
    }
}

/// Bits of [`Segment::access`] (the descriptor's byte 5).
pub mod access {
    /// Accessed.
    pub const ACCESSED: u8 = 0x01;
    /// Data: writable; code: readable.
    pub const RW: u8 = 0x02;
    /// Data: expand-down; code: conforming.
    pub const DC: u8 = 0x04;
    /// Code (with [`SEGMENT`]).
    pub const CODE: u8 = 0x08;
    /// A code or data segment (clear for system descriptors).
    pub const SEGMENT: u8 = 0x10;
    /// Descriptor privilege level (2 bits).
    pub const DPL: u8 = 0x60;
    /// Present.
    pub const PRESENT: u8 = 0x80;
    /// The system descriptor type (when [`SEGMENT`] is clear).
    pub const TYPE: u8 = 0x0F;
}

/// A segment register: its selector and the descriptor cache the CPU loaded
/// with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// The visible selector.
    pub selector: u16,
    /// The linear address of offset 0.
    pub base: u32,
    /// The last valid offset (in bytes, granularity applied).
    pub limit: u32,
    /// The access byte ([`access`] bits).
    pub access: u8,
    /// The D/B bit: 32-bit code, 32-bit stack pointer, 4 GiB expand-down
    /// limit.
    pub big: bool,
    /// False after loading a null selector into DS, ES, FS or GS in
    /// protected mode: any access through it raises #GP.
    pub usable: bool,
}

impl Segment {
    /// A real-mode data segment: base `selector * 16`, 64 KiB, writable.
    #[must_use]
    pub const fn real(selector: u16) -> Self {
        Self {
            selector,
            base: (selector as u32) << 4,
            limit: 0xFFFF,
            access: access::PRESENT | access::SEGMENT | access::RW | access::ACCESSED,
            big: false,
            usable: true,
        }
    }

    /// A flat 32-bit ring-0 code segment (base 0, 4 GiB, readable).
    #[must_use]
    pub const fn flat_code(selector: u16) -> Self {
        Self {
            selector,
            base: 0,
            limit: u32::MAX,
            access: access::PRESENT
                | access::SEGMENT
                | access::CODE
                | access::RW
                | access::ACCESSED,
            big: true,
            usable: true,
        }
    }

    /// A flat 32-bit ring-0 data segment (base 0, 4 GiB, writable).
    #[must_use]
    pub const fn flat_data(selector: u16) -> Self {
        Self {
            selector,
            base: 0,
            limit: u32::MAX,
            access: access::PRESENT | access::SEGMENT | access::RW | access::ACCESSED,
            big: true,
            usable: true,
        }
    }

    /// The descriptor privilege level.
    #[must_use]
    pub fn dpl(&self) -> u8 {
        (self.access & access::DPL) >> 5
    }

    /// Whether this is a code segment.
    #[must_use]
    pub fn is_code(&self) -> bool {
        self.access & (access::SEGMENT | access::CODE) == access::SEGMENT | access::CODE
    }

    /// Whether data can be read through it.
    pub(crate) fn readable(&self) -> bool {
        !self.is_code() || self.access & access::RW != 0
    }

    /// Whether data can be written through it.
    pub(crate) fn writable(&self) -> bool {
        !self.is_code() && self.access & access::RW != 0
    }

    /// Whether this is an expand-down data segment.
    pub(crate) fn expand_down(&self) -> bool {
        !self.is_code() && self.access & access::DC != 0
    }
}

/// The GDTR or IDTR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DescriptorTable {
    /// The table's linear address.
    pub base: u32,
    /// The last valid byte offset.
    pub limit: u16,
}

/// An 8-byte descriptor from the GDT, LDT or IDT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Descriptor(pub(crate) u64);

impl Descriptor {
    /// The access byte.
    pub(crate) fn access(self) -> u8 {
        (self.0 >> 40) as u8
    }

    /// The base address.
    pub(crate) fn base(self) -> u32 {
        (((self.0 >> 16) & 0xFF_FFFF) | ((self.0 >> 32) & 0xFF00_0000)) as u32
    }

    /// The limit, with the granularity bit applied.
    pub(crate) fn limit(self) -> u32 {
        let raw = ((self.0 & 0xFFFF) | ((self.0 >> 32) & 0xF_0000)) as u32;
        if self.0 & (1 << 55) != 0 { (raw << 12) | 0xFFF } else { raw }
    }

    /// The D/B bit.
    pub(crate) fn big(self) -> bool {
        self.0 & (1 << 54) != 0
    }

    /// The privilege level.
    pub(crate) fn dpl(self) -> u8 {
        (self.access() & access::DPL) >> 5
    }

    /// Present.
    pub(crate) fn present(self) -> bool {
        self.access() & access::PRESENT != 0
    }

    /// A code or data segment (not a system descriptor).
    pub(crate) fn is_segment(self) -> bool {
        self.access() & access::SEGMENT != 0
    }

    /// The system type (gates, TSS, LDT), for system descriptors.
    pub(crate) fn system_type(self) -> u8 {
        self.access() & access::TYPE
    }

    /// A gate's target offset.
    pub(crate) fn gate_offset(self) -> u32 {
        ((self.0 & 0xFFFF) | ((self.0 >> 32) & 0xFFFF_0000)) as u32
    }

    /// A gate's target selector.
    pub(crate) fn gate_selector(self) -> u16 {
        (self.0 >> 16) as u16
    }

    /// The register cache for `selector` loaded from this descriptor.
    pub(crate) fn segment(self, selector: u16) -> Segment {
        Segment {
            selector,
            base: self.base(),
            limit: self.limit(),
            access: self.access(),
            big: self.big(),
            usable: true,
        }
    }
}

xbox_state::fields!(Segment { selector, base, limit, access, big, usable });
xbox_state::fields!(DescriptorTable { base, limit });

#[cfg(test)]
mod tests {
    use super::Descriptor;

    #[test]
    fn decodes_a_flat_code_descriptor() {
        let d = Descriptor(0x00CF_9A00_0000_FFFF);
        assert_eq!(d.base(), 0);
        assert_eq!(d.limit(), u32::MAX);
        assert!(d.big() && d.present() && d.is_segment());
        assert!(d.segment(8).is_code());
    }

    #[test]
    fn decodes_base_and_byte_limit() {
        let d = Descriptor(0x1240_9234_5678_0FFF);
        assert_eq!(d.base(), 0x1234_5678);
        assert_eq!(d.limit(), 0x0_0FFF);
        assert!(!d.segment(0x10).is_code());
    }
}
