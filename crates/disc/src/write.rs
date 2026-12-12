//! Writing an XISO (a game partition alone) from a folder of files, such
//! as a game installed to a console's hard disk.
//!
//! The layout: 32 empty sectors, the volume descriptor at sector 32, every
//! directory table (the root first), then every file, each on sectors of
//! its own. A directory table is a binary search tree of its entries,
//! ordered by name without regard to case as the kernel searches it, and
//! balanced, its root at offset 0. Entries start on 4-byte boundaries and
//! never cross a sector; the rest of a sector, and of a table's last
//! sector, is `0xFF`. An empty directory is one sector of padding.
//!
//! Files are streamed from the folder, never held whole.
//!
//! Reference: xboxdevwiki "XDVDFS".

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use crate::disc::{MAGIC_TAIL, SECTOR_SIZE, VOLUME_MAGIC, VOLUME_SECTOR};
use crate::entry::{FIXED, attributes};

const SECTOR: usize = SECTOR_SIZE as usize;

/// The largest directory table a 16-bit child offset (in 4-byte units)
/// can address.
const MAX_TABLE: usize = 0x1_0000 * 4;

/// Why a folder could not be written as an XISO.
#[derive(Debug)]
pub enum WriteError {
    /// Reading the folder or writing the image failed.
    Io {
        /// The file or folder involved.
        path: PathBuf,
        /// What went wrong.
        error: io::Error,
    },
    /// A name XDVDFS cannot hold: empty, over 255 bytes, or not ASCII.
    BadName(PathBuf),
    /// A file of 4 GiB or more (sizes are 32 bits).
    TooBig(PathBuf),
    /// A directory with more entries than its table can address.
    TooManyEntries(PathBuf),
    /// Two names in one directory that differ only in case.
    SameName(PathBuf),
    /// More data than 32-bit sector numbers reach.
    TooMuchData,
}

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, error } => write!(f, "{}: {error}", path.display()),
            Self::BadName(p) => {
                write!(f, "{}: XDVDFS names are 1 to 255 ASCII characters", p.display())
            }
            Self::TooBig(p) => write!(f, "{}: files must be smaller than 4 GiB", p.display()),
            Self::TooManyEntries(p) => write!(f, "{}: too many entries", p.display()),
            Self::SameName(p) => {
                write!(f, "{}: another name in its folder differs only in case", p.display())
            }
            Self::TooMuchData => f.write_str("too much data for an Xbox disc"),
        }
    }
}

impl std::error::Error for WriteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// What [`write_folder`] wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Written {
    /// Files.
    pub files: u64,
    /// Directories, not counting the root.
    pub directories: u64,
    /// The image's size in bytes.
    pub bytes: u64,
}

/// A file or directory found in the folder.
#[derive(Debug)]
struct Node {
    name: String,
    path: PathBuf,
    kind: Kind,
    /// Its first sector, once placed.
    sector: u32,
}

#[derive(Debug)]
enum Kind {
    File {
        size: u32,
    },
    /// A directory: its children (sorted as the tree needs) and its
    /// table's size in bytes (whole sectors).
    Dir {
        children: Vec<Node>,
        table: usize,
    },
}

/// Writes the files and folders under `folder` as an XISO to `out`.
///
/// # Errors
///
/// A [`WriteError`] when the folder holds something XDVDFS cannot (see
/// its variants) or reading or writing fails.
pub fn write_folder(folder: &Path, out: &mut impl Write) -> Result<Written, WriteError> {
    let mut root = scan(folder, String::new())?;
    let mut next = VOLUME_SECTOR as u32 + 1;
    place_tables(&mut root, &mut next)?;
    place_files(&mut root, &mut next)?;
    let mut written = Written { files: 0, directories: 0, bytes: 0 };
    count(&root, &mut written);
    written.directories -= 1;

    let image = |error| WriteError::Io { path: PathBuf::from("the image"), error };
    let mut head = vec![0u8; (VOLUME_SECTOR as usize + 1) * SECTOR];
    let vd = VOLUME_SECTOR as usize * SECTOR;
    let Kind::Dir { table, .. } = root.kind else { unreachable!("the root is a directory") };
    head[vd..vd + VOLUME_MAGIC.len()].copy_from_slice(VOLUME_MAGIC);
    head[vd + 20..vd + 24].copy_from_slice(&root.sector.to_le_bytes());
    head[vd + 24..vd + 28].copy_from_slice(&(table as u32).to_le_bytes());
    head[vd + 28..vd + 36].copy_from_slice(&filetime(folder).to_le_bytes());
    head[vd + MAGIC_TAIL..vd + MAGIC_TAIL + VOLUME_MAGIC.len()].copy_from_slice(VOLUME_MAGIC);
    out.write_all(&head).map_err(image)?;
    write_tables(&root, out).map_err(image)?;
    write_files(&root, out)?;
    written.bytes = u64::from(next) * SECTOR_SIZE;
    Ok(written)
}

/// Reads the folder at `path` (named `name` in its parent).
fn scan(path: &Path, name: String) -> Result<Node, WriteError> {
    let io = |error| WriteError::Io { path: path.to_owned(), error };
    let mut children = Vec::new();
    for item in fs::read_dir(path).map_err(io)? {
        let item = item.map_err(io)?;
        let child = item.path();
        let child_name = item
            .file_name()
            .into_string()
            .ok()
            .filter(|n| !n.is_empty() && n.len() <= 255 && n.is_ascii())
            .ok_or_else(|| WriteError::BadName(child.clone()))?;
        let meta =
            item.metadata().map_err(|error| WriteError::Io { path: child.clone(), error })?;
        if meta.is_dir() {
            children.push(scan(&child, child_name)?);
        } else {
            let size = u32::try_from(meta.len()).map_err(|_| WriteError::TooBig(child.clone()))?;
            children.push(Node {
                name: child_name,
                path: child,
                kind: Kind::File { size },
                sector: 0,
            });
        }
    }
    children.sort_by_cached_key(|n| n.name.to_ascii_uppercase());
    if let Some(w) = children.windows(2).find(|w| w[0].name.eq_ignore_ascii_case(&w[1].name)) {
        return Err(WriteError::SameName(w[1].path.clone()));
    }
    let table = table_size(&children);
    if table > MAX_TABLE {
        return Err(WriteError::TooManyEntries(path.to_owned()));
    }
    Ok(Node { name, path: path.to_owned(), kind: Kind::Dir { children, table }, sector: 0 })
}

/// An entry's size in a table: the fixed part, the name, to 4 bytes.
fn entry_size(name: &str) -> usize {
    (FIXED + name.len()).next_multiple_of(4)
}

/// The size of a table of `children` (sorted), in whole sectors: entries
/// in tree preorder, each moved to the next sector when it would cross one.
fn table_size(children: &[Node]) -> usize {
    fn walk(children: &[Node], used: &mut usize) {
        if children.is_empty() {
            return;
        }
        let mid = children.len() / 2;
        let len = entry_size(&children[mid].name);
        if *used % SECTOR + len > SECTOR {
            *used = used.next_multiple_of(SECTOR);
        }
        *used += len;
        walk(&children[..mid], used);
        walk(&children[mid + 1..], used);
    }
    let mut used = 0;
    walk(children, &mut used);
    used.next_multiple_of(SECTOR).max(SECTOR)
}

/// Gives every directory table its sectors, the root first, then each
/// directory's subdirectories in order.
fn place_tables(dir: &mut Node, next: &mut u32) -> Result<(), WriteError> {
    let Kind::Dir { children, table } = &mut dir.kind else { return Ok(()) };
    dir.sector = *next;
    *next = next.checked_add((*table / SECTOR) as u32).ok_or(WriteError::TooMuchData)?;
    for child in children.iter_mut() {
        place_tables(child, next)?;
    }
    Ok(())
}

/// Gives every file its sectors, in the order the tables list them (an
/// empty file has none).
fn place_files(dir: &mut Node, next: &mut u32) -> Result<(), WriteError> {
    let Kind::Dir { children, .. } = &mut dir.kind else { return Ok(()) };
    for child in children.iter_mut() {
        match child.kind {
            Kind::File { size: 0 } => child.sector = 0,
            Kind::File { size } => {
                child.sector = *next;
                let sectors = u64::from(size).div_ceil(SECTOR_SIZE);
                *next = u32::try_from(u64::from(*next) + sectors)
                    .map_err(|_| WriteError::TooMuchData)?;
            }
            Kind::Dir { .. } => place_files(child, next)?,
        }
    }
    Ok(())
}

fn count(node: &Node, w: &mut Written) {
    match &node.kind {
        Kind::File { .. } => w.files += 1,
        Kind::Dir { children, .. } => {
            w.directories += 1;
            for c in children {
                count(c, w);
            }
        }
    }
}

/// A directory's table, filled in with its children's sectors.
fn table(children: &[Node], size: usize) -> Vec<u8> {
    /// Writes the tree of `children` (sorted) in preorder; returns its
    /// root's offset in 4-byte units (0 for none: only the whole table's
    /// root is at 0, and it is never anyone's child).
    fn put(t: &mut Vec<u8>, children: &[Node]) -> u16 {
        if children.is_empty() {
            return 0;
        }
        let mid = children.len() / 2;
        let node = &children[mid];
        let len = entry_size(&node.name);
        if t.len() % SECTOR + len > SECTOR {
            t.resize(t.len().next_multiple_of(SECTOR), 0xFF);
        }
        let at = t.len();
        let (size, attrs) = match node.kind {
            Kind::File { size } => (size, attributes::ARCHIVE),
            Kind::Dir { table, .. } => (table as u32, attributes::DIRECTORY),
        };
        t.extend_from_slice(&[0; 4]);
        t.extend_from_slice(&node.sector.to_le_bytes());
        t.extend_from_slice(&size.to_le_bytes());
        t.push(attrs);
        t.push(node.name.len() as u8);
        t.extend_from_slice(node.name.as_bytes());
        t.resize(at + len, 0xFF);
        let left = put(t, &children[..mid]);
        let right = put(t, &children[mid + 1..]);
        t[at..at + 2].copy_from_slice(&left.to_le_bytes());
        t[at + 2..at + 4].copy_from_slice(&right.to_le_bytes());
        (at / 4) as u16
    }
    let mut t = Vec::with_capacity(size);
    put(&mut t, children);
    t.resize(size, 0xFF);
    t
}

/// Writes every directory table, in the order [`place_tables`] placed
/// them.
fn write_tables(dir: &Node, out: &mut impl Write) -> io::Result<()> {
    let Kind::Dir { children, table: size } = &dir.kind else { return Ok(()) };
    out.write_all(&table(children, *size))?;
    for child in children {
        write_tables(child, out)?;
    }
    Ok(())
}

/// Copies every file, in the order [`place_files`] placed them, each
/// padded to whole sectors.
fn write_files(dir: &Node, out: &mut impl Write) -> Result<(), WriteError> {
    let Kind::Dir { children, .. } = &dir.kind else { return Ok(()) };
    for child in children {
        match child.kind {
            Kind::File { size: 0 } => {}
            Kind::File { size } => {
                let io = |error| WriteError::Io { path: child.path.clone(), error };
                let file = File::open(&child.path).map_err(io)?;
                let copied = io::copy(&mut file.take(u64::from(size)), out).map_err(io)?;
                if copied != u64::from(size) {
                    let error = io::Error::new(io::ErrorKind::UnexpectedEof, "changed while read");
                    return Err(WriteError::Io { path: child.path.clone(), error });
                }
                let pad =
                    (u64::from(size).next_multiple_of(SECTOR_SIZE) - u64::from(size)) as usize;
                out.write_all(&vec![0; pad]).map_err(io)?;
            }
            Kind::Dir { .. } => write_files(child, out)?,
        }
    }
    Ok(())
}

/// The folder's modification time as a Windows `FILETIME` (100 ns since
/// 1601), the volume's mastering time; 0 when the host does not say.
fn filetime(folder: &Path) -> u64 {
    /// Seconds from 1601 to 1970.
    const EPOCH_GAP: u64 = 11_644_473_600;
    fs::metadata(folder)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| (d.as_secs() + EPOCH_GAP) * 10_000_000 + u64::from(d.subsec_nanos() / 100))
}
