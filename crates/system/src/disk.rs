//! Disk images behind the IDE drives: 512-byte sectors, read and written
//! whole.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};

/// The sector size.
pub const SECTOR: usize = 512;

/// A disk image.
pub trait Disk: Send {
    /// The number of sectors.
    fn sectors(&self) -> u64;
    /// Reads sector `lba` into `buf` (512 bytes); false on a host error or
    /// a sector past the end.
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> bool;
    /// Writes sector `lba` from `buf`; false on a host error, a sector past
    /// the end or a read-only image.
    fn write(&mut self, lba: u64, buf: &[u8]) -> bool;
}

/// A disk held in memory (tests, small images).
#[derive(Debug, Clone)]
pub struct MemoryDisk {
    data: Vec<u8>,
}

impl MemoryDisk {
    /// A blank disk of `sectors` sectors.
    #[must_use]
    pub fn new(sectors: u64) -> Self {
        Self { data: vec![0; sectors as usize * SECTOR] }
    }

    /// A disk with these contents (rounded up to whole sectors).
    #[must_use]
    pub fn from_bytes(mut data: Vec<u8>) -> Self {
        data.resize(data.len().next_multiple_of(SECTOR), 0);
        Self { data }
    }

    /// The contents.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }
}

impl Disk for MemoryDisk {
    fn sectors(&self) -> u64 {
        (self.data.len() / SECTOR) as u64
    }

    fn read(&mut self, lba: u64, buf: &mut [u8]) -> bool {
        let at = lba as usize * SECTOR;
        match self.data.get(at..at + SECTOR) {
            Some(s) => {
                buf[..SECTOR].copy_from_slice(s);
                true
            }
            None => false,
        }
    }

    fn write(&mut self, lba: u64, buf: &[u8]) -> bool {
        let at = lba as usize * SECTOR;
        match self.data.get_mut(at..at + SECTOR) {
            Some(s) => {
                s.copy_from_slice(&buf[..SECTOR]);
                true
            }
            None => false,
        }
    }
}

/// A raw image file (the user's own hard disk dump), read and written in
/// place.
#[derive(Debug)]
pub struct FileDisk {
    file: File,
    sectors: u64,
    writable: bool,
}

impl FileDisk {
    /// Opens a raw image; `writable` lets the guest change it.
    ///
    /// # Errors
    ///
    /// The I/O error opening or sizing the file.
    pub fn open(path: &str, writable: bool) -> std::io::Result<Self> {
        let file = std::fs::OpenOptions::new().read(true).write(writable).open(path)?;
        let sectors = file.metadata()?.len() / SECTOR as u64;
        Ok(Self { file, sectors, writable })
    }
}

impl Disk for FileDisk {
    fn sectors(&self) -> u64 {
        self.sectors
    }

    fn read(&mut self, lba: u64, buf: &mut [u8]) -> bool {
        lba < self.sectors
            && self.file.seek(SeekFrom::Start(lba * SECTOR as u64)).is_ok()
            && self.file.read_exact(&mut buf[..SECTOR]).is_ok()
    }

    fn write(&mut self, lba: u64, buf: &[u8]) -> bool {
        self.writable
            && lba < self.sectors
            && self.file.seek(SeekFrom::Start(lba * SECTOR as u64)).is_ok()
            && self.file.write_all(&buf[..SECTOR]).is_ok()
    }
}
