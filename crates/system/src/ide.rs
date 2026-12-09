//! The MCPX's primary IDE channel: the ATA task file at 0x1F0–0x1F7 and
//! 0x3F6, the bus-master DMA engine at 0xFF60, and the hard disk on the
//! master. (The DVD drive on the slave comes later; until then the slave
//! is absent.)
//!
//! Commands complete at once. PIO reads and writes raise IRQ 14 per sector
//! (unless nIEN is set); DMA runs through the PRD table in RAM when both
//! the command and the bus master's start bit are in.
//!
//! The retail drive is security-locked and the kernel unlocks it with a
//! password derived from the EEPROM. The emulated drive reports security
//! enabled and locked and accepts any password: a deliberate
//! simplification, so a user's (already unlocked) image works.
//!
//! Reference: ATA/ATAPI-5 (T13 1321D) for the commands and IDENTIFY data;
//! SFF-8038i for bus-master DMA; xboxdevwiki "Hard Drive".

use crate::disk::{Disk, SECTOR};

/// Status bits.
pub mod status {
    /// Error.
    pub const ERR: u8 = 0x01;
    /// Data request: the host transfers data.
    pub const DRQ: u8 = 0x08;
    /// Seek complete.
    pub const DSC: u8 = 0x10;
    /// Device ready.
    pub const DRDY: u8 = 0x40;
    /// Busy.
    pub const BSY: u8 = 0x80;
}

/// The error register's abort bit.
const ABRT: u8 = 0x04;
/// Ready and idle.
const IDLE: u8 = status::DRDY | status::DSC;
/// Device-control register: interrupts disabled.
const NIEN: u8 = 0x02;
/// Device-control register: software reset.
const SRST: u8 = 0x04;
/// The geometry IDENTIFY reports (for CHS addressing).
const HEADS: u64 = 16;
const SECTORS_PER_TRACK: u64 = 63;

/// What the data port is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Transfer {
    None,
    /// The host reads the buffer; more sectors may follow.
    PioIn,
    /// The host fills the buffer for a sector write.
    WriteSectors,
    /// The host fills the buffer with a security password.
    Security,
}

/// A DMA command waiting for (or being run by) the bus master.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Dma {
    write: bool,
    lba: u64,
    sectors: u32,
}

/// The channel.
pub struct Ide {
    disk: Option<Box<dyn Disk>>,
    features: u8,
    count: u8,
    lba: [u8; 3],
    device: u8,
    status: u8,
    error: u8,
    control: u8,
    buffer: Vec<u8>,
    pos: usize,
    transfer: Transfer,
    next_lba: u64,
    remaining: u32,
    locked: bool,
    bm_command: u8,
    bm_status: u8,
    bm_prd: u32,
    dma: Option<Dma>,
    /// An interrupt edge for IRQ 14 is pending.
    pub(crate) irq: bool,
}

impl Ide {
    /// A channel with a hard disk on the master, or nothing.
    #[must_use]
    pub fn new(disk: Option<Box<dyn Disk>>) -> Self {
        let present = disk.is_some();
        Self {
            disk,
            features: 0,
            count: 1,
            lba: [1, 0, 0],
            device: 0,
            status: if present { IDLE } else { 0 },
            error: 1,
            control: 0,
            buffer: vec![0; SECTOR],
            pos: SECTOR,
            transfer: Transfer::None,
            next_lba: 0,
            remaining: 0,
            locked: present,
            bm_command: 0,
            bm_status: 0x20, // the master can do DMA
            bm_prd: 0,
            dma: None,
            irq: false,
        }
    }

    /// The hard disk, if any.
    pub fn disk_mut(&mut self) -> Option<&mut (dyn Disk + 'static)> {
        self.disk.as_deref_mut()
    }

    /// Whether the security lock is on.
    #[must_use]
    pub fn locked(&self) -> bool {
        self.locked
    }

    fn selected(&self) -> bool {
        self.device & 0x10 == 0 && self.disk.is_some()
    }

    fn interrupt(&mut self) {
        if self.control & NIEN == 0 {
            self.irq = true;
        }
        self.bm_status |= 0x04;
    }

    fn fail(&mut self) {
        self.status = IDLE | status::ERR;
        self.error = ABRT;
        self.transfer = Transfer::None;
        self.dma = None;
        self.interrupt();
    }

    fn finish(&mut self) {
        self.status = IDLE;
        self.error = 0;
        self.transfer = Transfer::None;
        self.interrupt();
    }

    /// The addressed sector: LBA or CHS by the device register.
    fn address(&self) -> u64 {
        if self.device & 0x40 != 0 {
            u64::from(self.device & 0x0F) << 24
                | u64::from(self.lba[2]) << 16
                | u64::from(self.lba[1]) << 8
                | u64::from(self.lba[0])
        } else {
            let cylinder = u64::from(self.lba[1]) | u64::from(self.lba[2]) << 8;
            let head = u64::from(self.device & 0x0F);
            let sector = u64::from(self.lba[0]).max(1);
            (cylinder * HEADS + head) * SECTORS_PER_TRACK + sector - 1
        }
    }

    fn sector_count(&self) -> u32 {
        if self.count == 0 { 256 } else { u32::from(self.count) }
    }

    /// Writes the next sector's address back into the task file.
    fn store_address(&mut self, lba: u64) {
        self.lba = [lba as u8, (lba >> 8) as u8, (lba >> 16) as u8];
        self.device = (self.device & 0xF0) | ((lba >> 24) as u8 & 0x0F);
    }

    /// Loads the next sector of a PIO read into the buffer.
    fn load_sector(&mut self) {
        let lba = self.next_lba;
        let ok = self.disk.as_mut().is_some_and(|d| d.read(lba, &mut self.buffer));
        if !ok {
            return self.fail();
        }
        self.next_lba += 1;
        self.remaining -= 1;
        self.store_address(lba);
        self.pos = 0;
        self.transfer = Transfer::PioIn;
        self.status = IDLE | status::DRQ;
        self.interrupt();
    }

    fn identify(&mut self) {
        let sectors = self.disk.as_ref().map_or(0, |d| d.sectors());
        let lba28 = sectors.min(0x0FFF_FFFF) as u32;
        let cylinders = (sectors / (HEADS * SECTORS_PER_TRACK)).min(16383) as u16;
        let mut w = [0u16; 256];
        w[0] = 0x0040;
        w[1] = cylinders;
        w[3] = HEADS as u16;
        w[6] = SECTORS_PER_TRACK as u16;
        put_string(&mut w[10..20], "00000000000000000001");
        put_string(&mut w[23..27], "1.0");
        put_string(&mut w[27..47], "XboxEmulator HDD");
        w[47] = 0x8001;
        w[49] = 0x0300; // LBA and DMA
        w[53] = 0x0007; // words 54-58, 64-70 and 88 valid
        w[54] = cylinders;
        w[55] = HEADS as u16;
        w[56] = SECTORS_PER_TRACK as u16;
        w[57] = (u32::from(cylinders) * HEADS as u32 * SECTORS_PER_TRACK as u32) as u16;
        w[58] = ((u32::from(cylinders) * HEADS as u32 * SECTORS_PER_TRACK as u32) >> 16) as u16;
        w[60] = lba28 as u16;
        w[61] = (lba28 >> 16) as u16;
        w[63] = 0x0007; // multiword DMA 0-2
        w[64] = 0x0003; // PIO 3-4
        w[80] = 0x003E; // ATA-1 to ATA-5
        w[82] = 0x0002; // security feature set
        w[85] = 0x0002;
        w[88] = 0x203F; // UDMA 0-5, mode 5 selected
        // Security: supported, enabled, locked when locked.
        w[128] = 0x0003 | if self.locked { 0x0004 } else { 0 };
        for (i, v) in w.iter().enumerate() {
            self.buffer[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
        self.pos = 0;
        self.remaining = 0;
        self.transfer = Transfer::PioIn;
        self.status = IDLE | status::DRQ;
        self.interrupt();
    }

    fn command(&mut self, cmd: u8) {
        if !self.selected() {
            return;
        }
        self.error = 0;
        let data = matches!(cmd, 0x20 | 0x21 | 0x30 | 0x31 | 0xC8 | 0xCA);
        if data && self.locked {
            return self.fail();
        }
        match cmd {
            0xEC => self.identify(),
            0x20 | 0x21 => {
                self.next_lba = self.address();
                self.remaining = self.sector_count();
                self.load_sector();
            }
            0x30 | 0x31 => {
                self.next_lba = self.address();
                self.remaining = self.sector_count();
                self.pos = 0;
                self.transfer = Transfer::WriteSectors;
                self.status = IDLE | status::DRQ;
            }
            0xC8 | 0xCA => {
                self.dma = Some(Dma {
                    write: cmd == 0xCA,
                    lba: self.address(),
                    sectors: self.sector_count(),
                });
                self.status = IDLE | status::DRQ;
            }
            0xF2 => {
                self.pos = 0;
                self.transfer = Transfer::Security;
                self.status = IDLE | status::DRQ;
            }
            // SET FEATURES, INITIALIZE DEVICE PARAMETERS, RECALIBRATE,
            // SEEK, FLUSH CACHE, the power commands, the rest of the
            // security set: accepted, nothing to do.
            0xEF
            | 0x91
            | 0x10..=0x1F
            | 0x70..=0x7F
            | 0xE7
            | 0xE0..=0xE3
            | 0xE6
            | 0xF1
            | 0xF3..=0xF6 => {
                self.finish();
            }
            // CHECK POWER MODE: active.
            0xE5 => {
                self.count = 0xFF;
                self.finish();
            }
            _ => self.fail(),
        }
    }

    /// A task-file register read (0x1F1–0x1F7, 0x3F6).
    pub fn read(&mut self, port: u16) -> u8 {
        if port == 0x3F6 || port == 0x1F7 {
            if !self.selected() {
                return 0;
            }
            return self.status;
        }
        match port {
            0x1F1 => self.error,
            0x1F2 => self.count,
            0x1F3..=0x1F5 => self.lba[usize::from(port - 0x1F3)],
            0x1F6 => self.device | 0xA0,
            _ => 0xFF,
        }
    }

    /// A task-file register write.
    pub fn write(&mut self, port: u16, v: u8) {
        match port {
            0x1F1 => self.features = v,
            0x1F2 => self.count = v,
            0x1F3..=0x1F5 => self.lba[usize::from(port - 0x1F3)] = v,
            0x1F6 => self.device = v,
            0x1F7 => self.command(v),
            0x3F6 => {
                if v & SRST != 0 && self.control & SRST == 0 {
                    let disk = self.disk.take();
                    let locked = self.locked;
                    *self = Self { control: v, locked, ..Self::new(disk) };
                } else {
                    self.control = v;
                }
            }
            _ => {}
        }
    }

    /// A 16-bit data-port read.
    pub fn read_data(&mut self) -> u16 {
        if self.transfer != Transfer::PioIn || self.pos >= SECTOR {
            return 0xFFFF;
        }
        let v = u16::from_le_bytes([self.buffer[self.pos], self.buffer[self.pos + 1]]);
        self.pos += 2;
        if self.pos >= SECTOR {
            if self.remaining > 0 {
                self.load_sector();
            } else {
                self.transfer = Transfer::None;
                self.status = IDLE;
            }
        }
        v
    }

    /// A 16-bit data-port write.
    pub fn write_data(&mut self, v: u16) {
        if !matches!(self.transfer, Transfer::WriteSectors | Transfer::Security)
            || self.pos >= SECTOR
        {
            return;
        }
        self.buffer[self.pos..self.pos + 2].copy_from_slice(&v.to_le_bytes());
        self.pos += 2;
        if self.pos < SECTOR {
            return;
        }
        if self.transfer == Transfer::Security {
            // Any password unlocks the drive (see the module notes).
            self.locked = false;
            return self.finish();
        }
        let lba = self.next_lba;
        if !self.disk.as_mut().is_some_and(|d| d.write(lba, &self.buffer)) {
            return self.fail();
        }
        self.store_address(lba);
        self.next_lba += 1;
        self.remaining -= 1;
        self.pos = 0;
        if self.remaining == 0 {
            self.finish();
        } else {
            self.status = IDLE | status::DRQ;
            self.interrupt();
        }
    }

    /// A bus-master register read (offset 0–7 from 0xFF60).
    #[must_use]
    pub fn bm_read(&self, offset: u16) -> u8 {
        match offset {
            0 => self.bm_command,
            2 => self.bm_status,
            4..=7 => (self.bm_prd >> (8 * (offset - 4))) as u8,
            _ => 0,
        }
    }

    /// A bus-master register write.
    pub fn bm_write(&mut self, offset: u16, v: u8) {
        match offset {
            0 => {
                self.bm_command = v & 0x09;
                if v & 1 != 0 {
                    self.bm_status |= 0x01;
                } else {
                    self.bm_status &= !0x01;
                }
            }
            // Interrupt and error are write-1-to-clear; the capability bits
            // are written.
            2 => {
                let kept = self.bm_status & !(v & 0x06);
                self.bm_status = (kept & 0x07) | (v & 0x60);
            }
            4..=7 => {
                let shift = 8 * (offset - 4);
                self.bm_prd = (self.bm_prd & !(0xFF << shift)) | (u32::from(v) << shift);
                self.bm_prd &= !3;
            }
            _ => {}
        }
    }

    /// Runs a DMA command if the bus master has been started for it.
    pub(crate) fn service(&mut self, ram: &mut [u8]) {
        let Some(dma) = self.dma else { return };
        if self.bm_command & 1 == 0 {
            return;
        }
        // Bit 3 of the command: the bus master writes memory (a disk read).
        if (self.bm_command & 0x08 != 0) == dma.write {
            self.bm_status |= 0x02;
            return self.fail();
        }
        let total = dma.sectors as usize * SECTOR;
        let mut done = 0;
        let mut prd = self.bm_prd as usize;
        let mut sector = vec![0u8; SECTOR];
        let mut ok = true;
        while done < total {
            let Some(entry) = ram.get(prd..prd + 8) else {
                ok = false;
                break;
            };
            let addr = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]) as usize;
            let len = match u16::from_le_bytes([entry[4], entry[5]]) {
                0 => 0x1_0000,
                n => usize::from(n),
            };
            let last = entry[7] & 0x80 != 0;
            let mut copied = 0;
            while copied < len && done < total {
                let lba = dma.lba + (done / SECTOR) as u64;
                let within = done % SECTOR;
                let n = (len - copied).min(SECTOR - within).min(total - done);
                let Some(mem) = ram.get_mut(addr + copied..addr + copied + n) else {
                    ok = false;
                    break;
                };
                let disk = self.disk.as_mut().expect("selected");
                if dma.write {
                    if within == 0 {
                        sector.fill(0);
                    }
                    sector[within..within + n].copy_from_slice(mem);
                    if within + n == SECTOR && !disk.write(lba, &sector) {
                        ok = false;
                        break;
                    }
                } else {
                    if within == 0 && !disk.read(lba, &mut sector) {
                        ok = false;
                        break;
                    }
                    mem.copy_from_slice(&sector[within..within + n]);
                }
                copied += n;
                done += n;
            }
            if !ok || last {
                break;
            }
            prd += 8;
        }
        self.dma = None;
        self.bm_status &= !0x01;
        if ok && done == total {
            self.store_address(dma.lba + u64::from(dma.sectors) - 1);
            self.finish();
        } else {
            self.bm_status |= 0x02;
            self.fail();
        }
    }
}

/// An ATA string: two characters per word, the first in the high byte,
/// padded with spaces.
fn put_string(words: &mut [u16], s: &str) {
    let mut bytes = s.bytes().chain(std::iter::repeat(b' '));
    for w in words {
        let (a, b) = (bytes.next().unwrap_or(b' '), bytes.next().unwrap_or(b' '));
        *w = u16::from(a) << 8 | u16::from(b);
    }
}
