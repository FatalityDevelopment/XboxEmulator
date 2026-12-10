//! The DVD drive's command set: the MMC/SCSI packets an ATAPI drive
//! answers, and the disc behind it.
//!
//! The drive shows the disc's game partition from LBA 0, as a real drive
//! does once the disc has passed the Xbox security check; that check is
//! reported as passed (mode page 0x3E). Its exact page layout is not
//! documented; check it against xemu's `ide_atapi` Xbox additions when the
//! kernel looks closer.
//!
//! Reference: SCSI Multimedia Commands (MMC-2) and SPC-2 for the packets;
//! xboxdevwiki "DVD Drive", "Xbox Game Disc".

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use xbox_disc::Disc;

/// A DVD sector.
pub const DVD_SECTOR: usize = 2048;

/// A disc in the drive.
pub trait Medium: Send {
    /// The number of 2048-byte sectors.
    fn sectors(&self) -> u64;
    /// Reads sector `lba` into `buf` (2048 bytes); false on a host error.
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> bool;
}

/// A disc image file, read from its game partition (an XISO's offset 0,
/// or the partition inside a full redump image).
#[derive(Debug)]
pub struct ImageMedium {
    file: File,
    offset: u64,
    sectors: u64,
}

impl ImageMedium {
    /// Opens an XISO or redump image.
    ///
    /// # Errors
    ///
    /// A message when the file cannot be read or holds no XDVDFS volume.
    pub fn open(path: &str) -> Result<Self, String> {
        let probe = File::open(path).map_err(|e| format!("opening {path}: {e}"))?;
        let offset = Disc::open(std::io::BufReader::new(probe))
            .map_err(|e| format!("{path}: {e}"))?
            .partition_offset();
        let file = File::open(path).map_err(|e| format!("opening {path}: {e}"))?;
        let len = file.metadata().map_err(|e| format!("{path}: {e}"))?.len();
        Ok(Self { file, offset, sectors: (len - offset) / DVD_SECTOR as u64 })
    }
}

impl Medium for ImageMedium {
    fn sectors(&self) -> u64 {
        self.sectors
    }

    fn read(&mut self, lba: u64, buf: &mut [u8]) -> bool {
        lba < self.sectors
            && self.file.seek(SeekFrom::Start(self.offset + lba * DVD_SECTOR as u64)).is_ok()
            && self.file.read_exact(&mut buf[..DVD_SECTOR]).is_ok()
    }
}

/// A disc held in memory (tests).
#[derive(Debug, Clone)]
pub struct MemoryMedium(pub Vec<u8>);

impl Medium for MemoryMedium {
    fn sectors(&self) -> u64 {
        (self.0.len() / DVD_SECTOR) as u64
    }

    fn read(&mut self, lba: u64, buf: &mut [u8]) -> bool {
        let at = lba as usize * DVD_SECTOR;
        match self.0.get(at..at + DVD_SECTOR) {
            Some(s) => {
                buf[..DVD_SECTOR].copy_from_slice(s);
                true
            }
            None => false,
        }
    }
}

/// Sense keys and codes.
mod sense {
    pub(super) const NOT_READY: (u8, u8, u8) = (0x02, 0x3A, 0x00); // medium not present
    pub(super) const BAD_OPCODE: (u8, u8, u8) = (0x05, 0x20, 0x00);
    pub(super) const OUT_OF_RANGE: (u8, u8, u8) = (0x05, 0x21, 0x00);
    pub(super) const BAD_FIELD: (u8, u8, u8) = (0x05, 0x24, 0x00);
    pub(super) const READ_ERROR: (u8, u8, u8) = (0x03, 0x11, 0x00);
}

/// What a packet asks of the data phase.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Reply {
    /// No data; the command is done.
    Done,
    /// Data to the host.
    Data(Vec<u8>),
    /// Sectors to the host, read as the transfer goes.
    Read {
        /// The first sector.
        lba: u64,
        /// How many.
        count: u32,
    },
    /// The host sends this many bytes (MODE SELECT's parameters).
    DataOut(usize),
    /// Check condition; the sense key is in the error register.
    Error(u8),
}

/// The DVD drive.
pub struct Atapi {
    medium: Option<Box<dyn Medium>>,
    pub(crate) sense: (u8, u8, u8),
}

fn be16(b: &[u8]) -> usize {
    usize::from(u16::from_be_bytes([b[0], b[1]]))
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// Truncates a reply to the allocation length.
fn data(mut v: Vec<u8>, alloc: usize) -> Reply {
    v.truncate(alloc);
    if v.is_empty() { Reply::Done } else { Reply::Data(v) }
}

impl Atapi {
    /// A drive with a disc, or empty.
    #[must_use]
    pub fn new(medium: Option<Box<dyn Medium>>) -> Self {
        Self { medium, sense: (0, 0, 0) }
    }

    /// Reads a sector of the disc.
    pub(crate) fn read_sector(&mut self, lba: u64, buf: &mut [u8]) -> bool {
        self.medium.as_mut().is_some_and(|m| m.read(lba, buf))
    }

    /// Records a sense for a failed read during a transfer.
    pub(crate) fn read_failed(&mut self) -> u8 {
        self.fail(sense::READ_ERROR)
    }

    fn fail(&mut self, s: (u8, u8, u8)) -> u8 {
        self.sense = s;
        s.0
    }

    /// IDENTIFY PACKET DEVICE.
    pub(crate) fn identify(&self) -> [u16; 256] {
        let mut w = [0u16; 256];
        w[0] = 0x85C0; // ATAPI, CD/DVD, removable, 12-byte packets
        crate::ide::put_string(&mut w[10..20], "00000000000000000002");
        crate::ide::put_string(&mut w[23..27], "1.0");
        crate::ide::put_string(&mut w[27..47], "XboxEmulator DVD-ROM");
        w[49] = 0x0300;
        w[53] = 0x0006;
        w[63] = 0x0007;
        w[64] = 0x0003;
        w[80] = 0x001E;
        w[88] = 0x203F;
        w
    }

    /// Runs a 12-byte packet.
    pub(crate) fn packet(&mut self, cdb: &[u8; 12]) -> Reply {
        let needs_medium = matches!(cdb[0], 0x00 | 0x25 | 0x28 | 0xA8 | 0x43 | 0xAD);
        if needs_medium && self.medium.is_none() {
            return Reply::Error(self.fail(sense::NOT_READY));
        }
        let sectors = self.medium.as_ref().map_or(0, |m| m.sectors());
        match cdb[0] {
            0x00 | 0x1B | 0x1E | 0xBB => Reply::Done,
            0x03 => {
                let (key, asc, ascq) = std::mem::take(&mut self.sense);
                let mut v = vec![0; 18];
                v[0] = 0x70;
                v[2] = key;
                v[7] = 10;
                v[12] = asc;
                v[13] = ascq;
                data(v, usize::from(cdb[4]))
            }
            0x12 => {
                let mut v = vec![0; 36];
                v[0] = 0x05;
                v[1] = 0x80;
                v[2] = 0x02;
                v[3] = 0x02;
                v[4] = 31;
                v[8..16].copy_from_slice(b"XboxEmu ");
                v[16..32].copy_from_slice(b"DVD-ROM         ");
                v[32..36].copy_from_slice(b"1.00");
                data(v, usize::from(cdb[4]))
            }
            0x25 => {
                let last = (sectors.max(1) - 1) as u32;
                let mut v = last.to_be_bytes().to_vec();
                v.extend((DVD_SECTOR as u32).to_be_bytes());
                Reply::Data(v)
            }
            0x28 | 0xA8 => {
                let lba = u64::from(be32(&cdb[2..6]));
                let count =
                    if cdb[0] == 0x28 { be16(&cdb[7..9]) as u32 } else { be32(&cdb[6..10]) };
                if lba + u64::from(count) > sectors {
                    return Reply::Error(self.fail(sense::OUT_OF_RANGE));
                }
                if count == 0 { Reply::Done } else { Reply::Read { lba, count } }
            }
            0x5A => {
                let page = cdb[2] & 0x3F;
                let alloc = be16(&cdb[7..9]);
                let body: Vec<u8> = match page {
                    // The Xbox security page: authenticated.
                    0x3E => {
                        let mut p = vec![0; 28];
                        p[0] = 0x3E;
                        p[1] = 26;
                        p[6] = 1;
                        p
                    }
                    0x3F => Vec::new(),
                    _ => return Reply::Error(self.fail(sense::BAD_FIELD)),
                };
                let mut v = vec![0; 8];
                v[0..2].copy_from_slice(&((6 + body.len()) as u16).to_be_bytes());
                v.extend(body);
                data(v, alloc)
            }
            0x55 => {
                let len = be16(&cdb[7..9]);
                if len == 0 { Reply::Done } else { Reply::DataOut(len) }
            }
            0x43 => {
                // One data track and the lead-out, LBA form.
                let mut v = vec![0, 18, 1, 1];
                v.extend([0, 0x14, 1, 0, 0, 0, 0, 0]);
                v.extend([0, 0x14, 0xAA, 0]);
                v.extend((sectors as u32).to_be_bytes());
                data(v, be16(&cdb[7..9]))
            }
            0xAD => {
                let alloc = be16(&cdb[8..10]);
                // A physical-format structure: a header, then zeros.
                let mut v = vec![0; 2052];
                v[0..2].copy_from_slice(&2050u16.to_be_bytes());
                data(v, alloc)
            }
            0x46 => {
                let mut v = vec![0; 8];
                v[3] = 4;
                v[6..8].copy_from_slice(&0x0010u16.to_be_bytes()); // DVD-ROM
                data(v, be16(&cdb[7..9]))
            }
            _ => Reply::Error(self.fail(sense::BAD_OPCODE)),
        }
    }
}
