//! The image header at the start of the file, and the build kinds whose
//! keys encode its entry point and kernel thunk address.
//!
//! Reference: xboxdevwiki "Xbe", "Image Header".

use crate::XbeError;
use crate::read::u32_at;

/// The magic at offset 0: `XBEH`.
pub const MAGIC: [u8; 4] = *b"XBEH";

/// Where the kernel loads every XBE.
pub const XBE_BASE: u32 = 0x0001_0000;

/// Field offsets in the image header.
mod reg {
    pub(super) const BASE_ADDRESS: usize = 0x104;
    pub(super) const SIZE_OF_HEADERS: usize = 0x108;
    pub(super) const SIZE_OF_IMAGE: usize = 0x10C;
    pub(super) const TIMESTAMP: usize = 0x114;
    pub(super) const CERTIFICATE: usize = 0x118;
    pub(super) const SECTION_COUNT: usize = 0x11C;
    pub(super) const SECTION_HEADERS: usize = 0x120;
    pub(super) const INIT_FLAGS: usize = 0x124;
    pub(super) const ENTRY_POINT: usize = 0x128;
    pub(super) const TLS: usize = 0x12C;
    pub(super) const STACK_COMMIT: usize = 0x130;
    pub(super) const KERNEL_THUNK: usize = 0x158;
    pub(super) const LIBRARY_COUNT: usize = 0x160;
    pub(super) const LIBRARY_VERSIONS: usize = 0x164;
    /// The end of the last field every XBE has (the logo bitmap size).
    pub(super) const END: usize = 0x178;
}

/// The kind of build, which picks the XOR keys of the entry point and
/// kernel thunk address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A retail game or application.
    Retail,
    /// A debug build, for development kits.
    Debug,
    /// A Chihiro (Sega arcade board) build.
    Chihiro,
}

impl Kind {
    /// Every kind, in the order they are tried.
    pub const ALL: [Self; 3] = [Self::Retail, Self::Debug, Self::Chihiro];

    /// The key the entry point is XORed with.
    #[must_use]
    pub const fn entry_key(self) -> u32 {
        match self {
            Self::Retail => 0xA8FC_57AB,
            Self::Debug => 0x9485_9D4B,
            Self::Chihiro => 0x40B5_C16E,
        }
    }

    /// The key the kernel thunk address is XORed with.
    #[must_use]
    pub const fn thunk_key(self) -> u32 {
        match self {
            Self::Retail => 0x5B6D_40B6,
            Self::Debug => 0xEFB1_F152,
            Self::Chihiro => 0x2290_059D,
        }
    }

    /// The kind's name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Retail => "retail",
            Self::Debug => "debug",
            Self::Chihiro => "Chihiro",
        }
    }
}

/// The image header fields this crate uses, as stored (entry point and
/// thunk still encoded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ImageHeader {
    pub(crate) base: u32,
    pub(crate) size_of_headers: u32,
    pub(crate) size_of_image: u32,
    pub(crate) timestamp: u32,
    pub(crate) certificate: u32,
    pub(crate) section_count: u32,
    pub(crate) section_headers: u32,
    pub(crate) init_flags: u32,
    pub(crate) entry_encoded: u32,
    pub(crate) tls: u32,
    pub(crate) stack_commit: u32,
    pub(crate) thunk_encoded: u32,
    pub(crate) library_count: u32,
    pub(crate) library_versions: u32,
}

impl ImageHeader {
    /// Reads the header at the start of `data`.
    pub(crate) fn parse(data: &[u8]) -> Result<Self, XbeError> {
        if data.len() < reg::END {
            return Err(if data.starts_with(&MAGIC) || data.len() < 4 {
                XbeError::Truncated("image header")
            } else {
                XbeError::BadMagic
            });
        }
        if data[..4] != MAGIC {
            return Err(XbeError::BadMagic);
        }
        let field = |offset| u32_at(data, offset).expect("length checked above");
        Ok(Self {
            base: field(reg::BASE_ADDRESS),
            size_of_headers: field(reg::SIZE_OF_HEADERS),
            size_of_image: field(reg::SIZE_OF_IMAGE),
            timestamp: field(reg::TIMESTAMP),
            certificate: field(reg::CERTIFICATE),
            section_count: field(reg::SECTION_COUNT),
            section_headers: field(reg::SECTION_HEADERS),
            init_flags: field(reg::INIT_FLAGS),
            entry_encoded: field(reg::ENTRY_POINT),
            tls: field(reg::TLS),
            stack_commit: field(reg::STACK_COMMIT),
            thunk_encoded: field(reg::KERNEL_THUNK),
            library_count: field(reg::LIBRARY_COUNT),
            library_versions: field(reg::LIBRARY_VERSIONS),
        })
    }

    /// Whether `address` is inside the loaded image.
    pub(crate) fn in_image(&self, address: u32) -> bool {
        address.wrapping_sub(self.base) < self.size_of_image
    }

    /// The first kind whose keys put both the entry point and the kernel
    /// thunk inside the image, with the decoded addresses.
    pub(crate) fn decode(&self) -> Result<(Kind, u32, u32), XbeError> {
        Kind::ALL
            .into_iter()
            .map(|kind| {
                (kind, self.entry_encoded ^ kind.entry_key(), self.thunk_encoded ^ kind.thunk_key())
            })
            .find(|&(_, entry, thunk)| self.in_image(entry) && self.in_image(thunk))
            .ok_or(XbeError::UnknownKind { entry: self.entry_encoded, thunk: self.thunk_encoded })
    }
}
