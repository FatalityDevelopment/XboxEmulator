//! Disk images behind the IDE drives: 512-byte sectors, read and written
//! whole. Raw images and qcow2 (xemu's format, read-only) are opened by
//! [`open`].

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

    /// The sectors the guest wrote that the image keeps apart from its file
    /// (a qcow2 image's writes stay in memory): a save state carries them.
    /// Images that write through to their file (a raw image opened
    /// writable) have none, and a loaded state cannot take their writes
    /// back.
    fn written(&self) -> Vec<(u64, Vec<u8>)> {
        Vec::new()
    }

    /// Replaces the sectors kept apart with these (loading a save state).
    fn set_written(&mut self, sectors: Vec<(u64, Vec<u8>)>) {
        let _ = sectors;
    }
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

/// The qcow2 magic, `QFI\xFB`.
const QCOW2_MAGIC: u32 = 0x5146_49FB;
/// The host offset bits of L1 and L2 entries.
const QCOW2_OFFSET: u64 = 0x00FF_FFFF_FFFF_FE00;
/// An L2 entry's compressed-cluster flag.
const QCOW2_COMPRESSED: u64 = 1 << 62;
/// An L2 entry's "reads as zeros" flag (version 3).
const QCOW2_ZERO: u64 = 1;

/// A qcow2 image (QEMU's and xemu's disk format), read-only: the guest's
/// writes are kept in memory for the session and never reach the file.
///
/// Supported: versions 2 and 3, no encryption, no backing file, standard
/// L2 entries; unallocated and zero clusters read as zeros. Compressed
/// clusters are not decoded (their sectors fail to read).
///
/// Reference: QEMU's `docs/interop/qcow2.txt` (the image format).
#[derive(Debug)]
pub struct Qcow2Disk {
    file: File,
    sectors: u64,
    cluster_bits: u32,
    l1: Vec<u64>,
    /// L2 tables read so far, by their host offset.
    l2: std::collections::HashMap<u64, Vec<u64>>,
    /// Sectors the guest wrote.
    written: std::collections::HashMap<u64, Box<[u8; SECTOR]>>,
}

fn be32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(b[at..at + 4].try_into().unwrap_or_default())
}

fn be64(b: &[u8], at: usize) -> u64 {
    u64::from_be_bytes(b[at..at + 8].try_into().unwrap_or_default())
}

impl Qcow2Disk {
    /// Whether `header` (the file's first bytes) starts a qcow2 image.
    #[must_use]
    pub fn is_qcow2(header: &[u8]) -> bool {
        header.len() >= 4 && be32(header, 0) == QCOW2_MAGIC
    }

    /// Opens a qcow2 image.
    ///
    /// # Errors
    ///
    /// An I/O error, or what about the image is not supported.
    pub fn open(path: &str) -> std::io::Result<Self> {
        let bad = |what: String| std::io::Error::new(std::io::ErrorKind::InvalidData, what);
        let mut file = File::open(path)?;
        let mut h = [0u8; 104];
        file.read_exact(&mut h)?;
        if !Self::is_qcow2(&h) {
            return Err(bad("not a qcow2 image".into()));
        }
        let version = be32(&h, 4);
        if !(2..=3).contains(&version) {
            return Err(bad(format!("qcow2 version {version} is not supported")));
        }
        if be64(&h, 8) != 0 {
            return Err(bad("qcow2 images with a backing file are not supported".into()));
        }
        let cluster_bits = be32(&h, 20);
        if !(9..=21).contains(&cluster_bits) {
            return Err(bad(format!("bad qcow2 cluster size 2^{cluster_bits}")));
        }
        if be32(&h, 32) != 0 {
            return Err(bad("encrypted qcow2 images are not supported".into()));
        }
        // Incompatible features: bit 0 (dirty) only matters to writers;
        // corrupt, an external data file and extended L2 entries do.
        let incompatible = if version >= 3 { be64(&h, 72) } else { 0 };
        if incompatible & !0b1001 != 0 {
            return Err(bad(format!("qcow2 features {incompatible:#x} are not supported")));
        }
        let size = be64(&h, 24);
        let l1_size = be32(&h, 36) as usize;
        let mut raw = vec![0u8; l1_size * 8];
        file.seek(SeekFrom::Start(be64(&h, 40)))?;
        file.read_exact(&mut raw)?;
        let l1 = raw.chunks_exact(8).map(|e| be64(e, 0)).collect();
        Ok(Self {
            file,
            sectors: size / SECTOR as u64,
            cluster_bits,
            l1,
            l2: std::collections::HashMap::new(),
            written: std::collections::HashMap::new(),
        })
    }

    /// Where guest byte `offset` is in the file: `Some(None)` for zeros,
    /// `None` when it cannot be read.
    fn locate(&mut self, offset: u64) -> Option<Option<u64>> {
        let cluster_size = 1u64 << self.cluster_bits;
        let entries = cluster_size / 8;
        let cluster = offset >> self.cluster_bits;
        let l2_offset = *self.l1.get(usize::try_from(cluster / entries).ok()?)? & QCOW2_OFFSET;
        if l2_offset == 0 {
            return Some(None);
        }
        if !self.l2.contains_key(&l2_offset) {
            let mut raw = vec![0u8; cluster_size as usize];
            self.file.seek(SeekFrom::Start(l2_offset)).ok()?;
            self.file.read_exact(&mut raw).ok()?;
            self.l2.insert(l2_offset, raw.chunks_exact(8).map(|e| be64(e, 0)).collect());
        }
        let entry = self.l2[&l2_offset][(cluster % entries) as usize];
        if entry & QCOW2_COMPRESSED != 0 {
            return None;
        }
        let host = entry & QCOW2_OFFSET;
        if host == 0 || entry & QCOW2_ZERO != 0 {
            return Some(None);
        }
        Some(Some(host + (offset & (cluster_size - 1))))
    }
}

impl Disk for Qcow2Disk {
    fn written(&self) -> Vec<(u64, Vec<u8>)> {
        let mut sectors: Vec<(u64, Vec<u8>)> =
            self.written.iter().map(|(&lba, data)| (lba, data.to_vec())).collect();
        sectors.sort_unstable_by_key(|&(lba, _)| lba);
        sectors
    }

    fn set_written(&mut self, sectors: Vec<(u64, Vec<u8>)>) {
        self.written = sectors
            .into_iter()
            .filter_map(|(lba, data)| Some((lba, Box::new(<[u8; SECTOR]>::try_from(data).ok()?))))
            .collect();
    }

    fn sectors(&self) -> u64 {
        self.sectors
    }

    fn read(&mut self, lba: u64, buf: &mut [u8]) -> bool {
        if lba >= self.sectors {
            return false;
        }
        if let Some(s) = self.written.get(&lba) {
            buf[..SECTOR].copy_from_slice(&s[..]);
            return true;
        }
        match self.locate(lba * SECTOR as u64) {
            Some(None) => {
                buf[..SECTOR].fill(0);
                true
            }
            Some(Some(at)) => {
                self.file.seek(SeekFrom::Start(at)).is_ok()
                    && self.file.read_exact(&mut buf[..SECTOR]).is_ok()
            }
            None => false,
        }
    }

    fn write(&mut self, lba: u64, buf: &[u8]) -> bool {
        if lba >= self.sectors {
            return false;
        }
        let mut s = Box::new([0u8; SECTOR]);
        s.copy_from_slice(&buf[..SECTOR]);
        self.written.insert(lba, s);
        true
    }
}

/// Opens a disk image by its format: qcow2 (read-only; the guest's writes
/// stay in memory) or a raw image (`writable` lets the guest change it).
///
/// # Errors
///
/// An I/O error, an unsupported qcow2 image, or `writable` with qcow2.
pub fn open(path: &str, writable: bool) -> std::io::Result<Box<dyn Disk>> {
    let mut magic = [0u8; 4];
    let n = File::open(path)?.read(&mut magic)?;
    if Qcow2Disk::is_qcow2(&magic[..n]) {
        if writable {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "qcow2 images are opened read-only (use --hdd; the console's writes stay in memory)",
            ));
        }
        return Ok(Box::new(Qcow2Disk::open(path)?));
    }
    Ok(Box::new(FileDisk::open(path, writable)?))
}

#[cfg(test)]
mod tests {
    use super::{Disk, Qcow2Disk, SECTOR, open};

    /// A qcow2 v3 image of four 512-byte clusters: allocated ("A"),
    /// unallocated, a zero cluster (over data "Z") and a compressed one.
    fn image() -> Vec<u8> {
        let mut f = vec![0u8; 3072];
        let put32 =
            |f: &mut [u8], at: usize, v: u32| f[at..at + 4].copy_from_slice(&v.to_be_bytes());
        let put64 =
            |f: &mut [u8], at: usize, v: u64| f[at..at + 8].copy_from_slice(&v.to_be_bytes());
        put32(&mut f, 0, 0x5146_49FB);
        put32(&mut f, 4, 3); // version
        put32(&mut f, 20, 9); // 512-byte clusters
        put64(&mut f, 24, 4 * 512); // size
        put32(&mut f, 36, 1); // L1 entries
        put64(&mut f, 40, 512); // L1 table
        put32(&mut f, 96, 4); // refcount order
        put32(&mut f, 100, 104); // header length
        put64(&mut f, 512, 1024 | 1 << 63); // L1[0] -> L2
        put64(&mut f, 1024, 1536 | 1 << 63); // cluster 0
        put64(&mut f, 1040, 2048 | 1); // cluster 2: zeros
        put64(&mut f, 1048, 1 << 62 | 2560); // cluster 3: compressed
        f[1536..2048].fill(b'A');
        f[2048..2560].fill(b'Z');
        f
    }

    #[test]
    fn reads_qcow2_clusters_and_keeps_writes_in_memory() {
        let path = std::env::temp_dir().join(format!("xbox-qcow2-{}.qcow2", std::process::id()));
        std::fs::write(&path, image()).unwrap();
        let p = path.to_str().unwrap();
        let mut d = Qcow2Disk::open(p).unwrap();
        assert_eq!(d.sectors(), 4);
        let mut b = [0xEEu8; SECTOR];
        assert!(d.read(0, &mut b));
        assert_eq!(b, [b'A'; SECTOR]);
        for lba in [1, 2] {
            assert!(d.read(lba, &mut b));
            assert_eq!(b, [0; SECTOR], "sector {lba} reads as zeros");
        }
        assert!(!d.read(3, &mut b), "compressed clusters are not decoded");
        assert!(!d.read(4, &mut b), "past the end");
        assert!(d.write(1, &[7; SECTOR]));
        assert!(d.read(1, &mut b));
        assert_eq!(b, [7; SECTOR]);
        drop(d);
        assert_eq!(std::fs::read(&path).unwrap(), image(), "the file is never written");
        assert!(open(p, true).is_err(), "qcow2 is read-only");
        let mut d = open(p, false).unwrap();
        assert!(d.read(0, &mut b) && b == [b'A'; SECTOR], "opened by its format");
        std::fs::remove_file(&path).unwrap();
    }
}
