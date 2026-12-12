//! Finding the XDVDFS volume in an image, walking its directories and
//! reading files.

use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom};

use crate::entry::RawEntry;
use crate::{DiscError, Entry};

/// The size of a disc sector.
pub const SECTOR_SIZE: u64 = 2048;

/// The sector of the volume descriptor, from the start of the partition.
pub const VOLUME_SECTOR: u64 = 32;

/// The magic at both ends of the volume descriptor.
pub const VOLUME_MAGIC: &[u8; 20] = b"MICROSOFT*XBOX*MEDIA";

/// Where the game partition starts in the images this crate opens, in the
/// order they are tried: 0 for an XISO, then the redump layouts of XGD1,
/// XGD2 and XGD3 discs (a video partition first, the game after it).
pub const PARTITION_OFFSETS: [u64; 4] = [0, 0x1830_0000, 0x0FD9_0000, 0x0208_0000];

/// Where the second copy of the magic is in the volume descriptor.
pub(crate) const MAGIC_TAIL: usize = 0x7EC;

/// Directory tables larger than this are malformed (real ones are a few
/// sectors).
const MAX_TABLE: u32 = 16 << 20;

/// Directories nested deeper than this are malformed.
const MAX_DEPTH: usize = 64;

/// An opened disc image.
#[derive(Debug)]
pub struct Disc<R> {
    image: R,
    partition: u64,
    root_sector: u32,
    root_size: u32,
    timestamp: u64,
}

impl<R: Read + Seek> Disc<R> {
    /// Finds the XDVDFS volume in an image.
    ///
    /// # Errors
    ///
    /// [`DiscError::NoVolume`] when no known partition offset holds a
    /// volume descriptor; [`DiscError::Io`] when reading fails.
    pub fn open(mut image: R) -> Result<Self, DiscError> {
        let len = image.seek(SeekFrom::End(0))?;
        let mut descriptor = vec![0; SECTOR_SIZE as usize];
        for partition in PARTITION_OFFSETS {
            let at = partition + VOLUME_SECTOR * SECTOR_SIZE;
            if at + SECTOR_SIZE > len {
                continue;
            }
            image.seek(SeekFrom::Start(at))?;
            image.read_exact(&mut descriptor)?;
            if descriptor.starts_with(VOLUME_MAGIC)
                && descriptor[MAGIC_TAIL..].starts_with(VOLUME_MAGIC)
            {
                let u32_at = |i: usize| {
                    u32::from_le_bytes(descriptor[i..i + 4].try_into().expect("4 bytes"))
                };
                let timestamp = u64::from_le_bytes(descriptor[28..36].try_into().expect("8 bytes"));
                return Ok(Self {
                    root_sector: u32_at(20),
                    root_size: u32_at(24),
                    timestamp,
                    image,
                    partition,
                });
            }
        }
        Err(DiscError::NoVolume)
    }

    /// Where the game partition starts in the image.
    #[must_use]
    pub fn partition_offset(&self) -> u64 {
        self.partition
    }

    /// The root directory's first sector and size.
    #[must_use]
    pub fn root(&self) -> (u32, u32) {
        (self.root_sector, self.root_size)
    }

    /// When the volume was mastered (a Windows `FILETIME`).
    #[must_use]
    pub fn timestamp(&self) -> u64 {
        self.timestamp
    }

    /// Reads `len` bytes from `sector` of the partition.
    fn read_sectors(&mut self, sector: u32, len: u32) -> Result<Vec<u8>, DiscError> {
        let mut data = vec![0; len as usize];
        self.image.seek(SeekFrom::Start(self.partition + u64::from(sector) * SECTOR_SIZE))?;
        self.image.read_exact(&mut data)?;
        Ok(data)
    }

    /// Every file and directory on the disc, directories before their
    /// contents, each directory's entries in name order (the tree's order).
    ///
    /// # Errors
    ///
    /// A [`DiscError`] when a directory is malformed or reading fails.
    pub fn entries(&mut self) -> Result<Vec<Entry>, DiscError> {
        let mut out = Vec::new();
        self.walk(self.root_sector, self.root_size, "", 0, &mut out)?;
        Ok(out)
    }

    fn walk(
        &mut self,
        sector: u32,
        size: u32,
        path: &str,
        depth: usize,
        out: &mut Vec<Entry>,
    ) -> Result<(), DiscError> {
        if depth > MAX_DEPTH {
            return Err(DiscError::TooDeep);
        }
        let bad = || DiscError::BadDirectory {
            path: if path.is_empty() { "/".into() } else { path.to_owned() },
        };
        if size == 0 {
            return Ok(());
        }
        if size > MAX_TABLE {
            return Err(bad());
        }
        let table = self.read_sectors(sector, size)?;
        let raw = tree_in_order(&table).ok_or_else(bad)?;
        for entry in raw {
            let full = if path.is_empty() { entry.name } else { format!("{path}/{}", entry.name) };
            let entry = Entry {
                path: full,
                sector: entry.sector,
                size: entry.size,
                attributes: entry.attributes,
            };
            let dir = entry.is_dir().then(|| (entry.sector, entry.size, entry.path.clone()));
            out.push(entry);
            if let Some((sector, size, path)) = dir {
                self.walk(sector, size, &path, depth + 1, out)?;
            }
        }
        Ok(())
    }

    /// The entry at `path` (`/`-separated, case-insensitive as on the
    /// Xbox), if there is one.
    ///
    /// # Errors
    ///
    /// A [`DiscError`] when a directory on the way is malformed or reading
    /// fails.
    pub fn find(&mut self, path: &str) -> Result<Option<Entry>, DiscError> {
        let (mut sector, mut size) = (self.root_sector, self.root_size);
        let mut found: Option<Entry> = None;
        let mut walked = String::new();
        for name in path.split(['/', '\\']).filter(|n| !n.is_empty()) {
            if found.as_ref().is_some_and(|e| !e.is_dir()) {
                return Ok(None);
            }
            if size > MAX_TABLE {
                return Err(DiscError::BadDirectory { path: walked });
            }
            let table = self.read_sectors(sector, size)?;
            let raw = tree_in_order(&table)
                .ok_or_else(|| DiscError::BadDirectory { path: walked.clone() })?;
            let Some(entry) = raw.into_iter().find(|e| e.name.eq_ignore_ascii_case(name)) else {
                return Ok(None);
            };
            if !walked.is_empty() {
                walked.push('/');
            }
            walked.push_str(&entry.name);
            (sector, size) = (entry.sector, entry.size);
            found = Some(Entry {
                path: walked.clone(),
                sector: entry.sector,
                size: entry.size,
                attributes: entry.attributes,
            });
        }
        Ok(found)
    }

    /// A file's contents.
    ///
    /// # Errors
    ///
    /// [`DiscError::Io`] when the file lies outside the image.
    pub fn read_file(&mut self, entry: &Entry) -> Result<Vec<u8>, DiscError> {
        self.read_sectors(entry.sector, entry.size)
    }
}

/// The entries of a directory table, in tree (name) order. `None` when an
/// offset points outside the table or at padding, or the tree loops.
fn tree_in_order(table: &[u8]) -> Option<Vec<RawEntry>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    // An explicit stack: (offset, whether its left subtree is done).
    let mut stack = vec![(0usize, false)];
    if RawEntry::parse(table, 0).is_none() {
        // An empty directory is a table of padding.
        return table.iter().all(|&b| b == 0xFF).then_some(out);
    }
    while let Some((offset, left_done)) = stack.pop() {
        let entry = RawEntry::parse(table, offset)?;
        if !left_done {
            if !seen.insert(offset) {
                return None;
            }
            stack.push((offset, true));
            if entry.left != 0 {
                stack.push((usize::from(entry.left) * 4, false));
            }
            continue;
        }
        if entry.right != 0 {
            stack.push((usize::from(entry.right) * 4, false));
        }
        out.push(entry);
    }
    Some(out)
}
