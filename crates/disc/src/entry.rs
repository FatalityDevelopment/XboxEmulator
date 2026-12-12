//! Directory entries.
//!
//! Each entry is: left child offset (`u16`), right child offset (`u16`),
//! start sector (`u32`), size (`u32`), attributes (`u8`), name length
//! (`u8`), the name. Child offsets count 4-byte units from the start of
//! the directory table; 0 means no child (the root of the tree is always
//! at offset 0). Entries start on 4-byte boundaries and never cross a
//! sector; the rest of a sector is padding (`0xFF` bytes).
//!
//! Reference: xboxdevwiki "XDVDFS".

/// Bits of [`Entry::attributes`] (the FAT/Windows attribute bits).
pub mod attributes {
    /// Read-only.
    pub const READ_ONLY: u8 = 0x01;
    /// Hidden.
    pub const HIDDEN: u8 = 0x02;
    /// System.
    pub const SYSTEM: u8 = 0x04;
    /// A directory; its start sector and size give its table.
    pub const DIRECTORY: u8 = 0x10;
    /// Archive.
    pub const ARCHIVE: u8 = 0x20;
    /// Normal file.
    pub const NORMAL: u8 = 0x80;
}

/// A file or directory on the disc.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The full path from the root, `/`-separated, without a leading `/`.
    pub path: String,
    /// The first sector of its data, from the start of the partition.
    pub sector: u32,
    /// Its size in bytes (a directory's is its table's size).
    pub size: u32,
    /// [`attributes`] bits.
    pub attributes: u8,
}

impl Entry {
    /// Whether this is a directory.
    #[must_use]
    pub fn is_dir(&self) -> bool {
        self.attributes & attributes::DIRECTORY != 0
    }

    /// The last component of the path.
    #[must_use]
    pub fn name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or(&self.path)
    }
}

/// One entry as stored, before it gets a full path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawEntry {
    pub(crate) left: u16,
    pub(crate) right: u16,
    pub(crate) sector: u32,
    pub(crate) size: u32,
    pub(crate) attributes: u8,
    pub(crate) name: String,
}

/// The fixed part of an entry, before the name.
pub(crate) const FIXED: usize = 14;

impl RawEntry {
    /// Reads the entry at `offset` in a directory table. `None` when it is
    /// padding or runs past the table.
    pub(crate) fn parse(table: &[u8], offset: usize) -> Option<Self> {
        let fixed = table.get(offset..offset.checked_add(FIXED)?)?;
        let u16_at = |i: usize| u16::from_le_bytes([fixed[i], fixed[i + 1]]);
        let u32_at =
            |i: usize| u32::from_le_bytes([fixed[i], fixed[i + 1], fixed[i + 2], fixed[i + 3]]);
        if u16_at(0) == 0xFFFF && u16_at(2) == 0xFFFF {
            return None;
        }
        let name_len = usize::from(fixed[13]);
        let name = table.get(offset + FIXED..offset + FIXED + name_len)?;
        Some(Self {
            left: u16_at(0),
            right: u16_at(2),
            sector: u32_at(4),
            size: u32_at(8),
            attributes: fixed[12],
            // Names are ASCII on real discs; anything else is kept readable.
            name: name.iter().map(|&b| b as char).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::RawEntry;

    #[test]
    fn padding_is_not_an_entry() {
        assert_eq!(RawEntry::parse(&[0xFF; 32], 0), None);
    }

    #[test]
    fn a_name_past_the_table_is_not_an_entry() {
        let mut table = vec![0; 14];
        table[13] = 8;
        assert_eq!(RawEntry::parse(&table, 0), None);
    }
}
