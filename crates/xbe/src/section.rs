//! Section headers: where each section's raw data is in the file and where
//! it loads.
//!
//! Reference: xboxdevwiki "Xbe", "Section Headers".

use crate::read::u32_at;

/// Field offsets in a section header.
mod reg {
    pub(super) const FLAGS: usize = 0x00;
    pub(super) const VIRTUAL_ADDRESS: usize = 0x04;
    pub(super) const VIRTUAL_SIZE: usize = 0x08;
    pub(super) const RAW_ADDRESS: usize = 0x0C;
    pub(super) const RAW_SIZE: usize = 0x10;
    pub(super) const NAME: usize = 0x14;
}

/// Bits of [`Section::flags`].
pub mod flags {
    /// The section is writable.
    pub const WRITABLE: u32 = 1 << 0;
    /// The kernel loads the section before starting the program.
    pub const PRELOAD: u32 = 1 << 1;
    /// The section holds code.
    pub const EXECUTABLE: u32 = 1 << 2;
    /// The section was inserted after linking.
    pub const INSERTED_FILE: u32 = 1 << 3;
    /// The first page, shared with the previous section, is read-only.
    pub const HEAD_PAGE_READ_ONLY: u32 = 1 << 4;
    /// The last page, shared with the next section, is read-only.
    pub const TAIL_PAGE_READ_ONLY: u32 = 1 << 5;
}

/// One section of an XBE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    /// The section's name (`.text`, `.data`, `D3D`...).
    pub name: String,
    /// [`flags`] bits.
    pub flags: u32,
    /// Where the section loads.
    pub virtual_address: u32,
    /// Its size in memory; past `raw_size` it is zero-filled.
    pub virtual_size: u32,
    /// Its data's offset in the file.
    pub raw_address: u32,
    /// Its data's size in the file.
    pub raw_size: u32,
}

impl Section {
    /// The size of one section header.
    pub(crate) const HEADER_SIZE: usize = 0x38;

    /// Reads a section header; the name is filled in by the caller.
    /// Returns the header and the virtual address of its name.
    pub(crate) fn parse(data: &[u8]) -> Option<(Self, u32)> {
        let field = |offset| u32_at(data, offset);
        let section = Self {
            name: String::new(),
            flags: field(reg::FLAGS)?,
            virtual_address: field(reg::VIRTUAL_ADDRESS)?,
            virtual_size: field(reg::VIRTUAL_SIZE)?,
            raw_address: field(reg::RAW_ADDRESS)?,
            raw_size: field(reg::RAW_SIZE)?,
        };
        Some((section, field(reg::NAME)?))
    }

    /// Whether `address` is inside the section in memory.
    #[must_use]
    pub fn contains(&self, address: u32) -> bool {
        address.wrapping_sub(self.virtual_address) < self.virtual_size
    }

    /// The flags as a short string: `W` writable, `X` executable, `P`
    /// preload, `I` inserted.
    #[must_use]
    pub fn flag_string(&self) -> String {
        [
            (flags::WRITABLE, 'W'),
            (flags::EXECUTABLE, 'X'),
            (flags::PRELOAD, 'P'),
            (flags::INSERTED_FILE, 'I'),
        ]
        .into_iter()
        .map(|(bit, c)| if self.flags & bit != 0 { c } else { '-' })
        .collect()
    }
}
