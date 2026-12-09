//! The XDK library versions an XBE was linked with (`XAPILIB`, `D3D8`,
//! `DSOUND`...), which tell which library code is inside it.
//!
//! Reference: xboxdevwiki "Xbe", "Library Versions".

use crate::read::{ascii, u16_at};

/// One linked XDK library.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryVersion {
    /// The library's name, at most 8 characters.
    pub name: String,
    /// Major version.
    pub major: u16,
    /// Minor version.
    pub minor: u16,
    /// Build number, the number usually quoted (`5849`).
    pub build: u16,
    /// QFE number (bits 0–12), approval (bits 13–14), debug build (bit 15).
    pub flags: u16,
}

impl LibraryVersion {
    /// The size of one entry.
    pub(crate) const SIZE: usize = 16;

    /// Reads one entry.
    pub(crate) fn parse(data: &[u8]) -> Option<Self> {
        Some(Self {
            name: ascii(data.get(..8)?),
            major: u16_at(data, 8)?,
            minor: u16_at(data, 10)?,
            build: u16_at(data, 12)?,
            flags: u16_at(data, 14)?,
        })
    }

    /// Whether this is a debug build of the library.
    #[must_use]
    pub fn is_debug(&self) -> bool {
        self.flags & 0x8000 != 0
    }
}
