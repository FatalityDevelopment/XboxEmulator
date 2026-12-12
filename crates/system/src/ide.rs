//! The MCPX's primary IDE channel: the ATA task file at 0x1F0–0x1F7 and
//! 0x3F6, the bus-master DMA engine at 0xFF60, the hard disk on the master
//! and the DVD drive (ATAPI) on the slave.
//!
//! The task-file registers are shared; each drive has its own status, and
//! the device register's DEV bit selects which one answers. Commands
//! complete at once. PIO transfers raise IRQ 14 per sector (ATA) or per
//! chunk (ATAPI) unless nIEN is set; DMA runs through the PRD table in RAM
//! when both the command and the bus master's start bit are in.
//!
//! The retail hard disk is security-locked and the kernel unlocks it with
//! a password derived from the EEPROM. The emulated drive reports security
//! enabled and locked and accepts any password: a deliberate
//! simplification, so a user's (already unlocked) image works.
//!
//! Reference: ATA/ATAPI-5 (T13 1321D) for the commands, IDENTIFY data and
//! the PACKET protocol; SFF-8038i for bus-master DMA; xboxdevwiki "Hard
//! Drive", "DVD Drive".

use crate::atapi::{Atapi, DVD_SECTOR, Reply};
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

/// ATAPI interrupt reasons (the sector count register during PACKET).
pub mod reason {
    /// The device wants the command packet.
    pub const COMMAND: u8 = 0x01;
    /// Data flows to the host.
    pub const TO_HOST: u8 = 0x02;
    /// The command is complete.
    pub const DONE: u8 = 0x03;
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
/// Sectors an ATAPI read buffers at a time.
const READ_AHEAD: u32 = 16;

/// What the data port is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Transfer {
    None,
    /// ATA: the host reads the buffer; more sectors may follow.
    AtaIn,
    /// ATA: the host fills the buffer for a sector write.
    AtaOut,
    /// ATA: the host fills the buffer with a security password.
    Security,
    /// ATAPI: the host writes the 12-byte packet.
    Packet,
    /// ATAPI: the host reads a chunk.
    AtapiIn,
    /// ATAPI: the host writes parameter data.
    AtapiOut,
}

/// An ATA DMA command waiting for (or being run by) the bus master.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Dma {
    write: bool,
    lba: u64,
    sectors: u32,
}

/// The channel.
pub struct Ide {
    disk: Option<Box<dyn Disk>>,
    dvd: Option<Atapi>,
    features: u8,
    count: u8,
    lba: [u8; 3],
    device: u8,
    status: [u8; 2],
    error: u8,
    control: u8,
    buffer: Vec<u8>,
    pos: usize,
    /// The end of the valid data in `buffer` (ATAPI) or of the current
    /// ATAPI chunk.
    end: usize,
    chunk_end: usize,
    transfer: Transfer,
    next_lba: u64,
    remaining: u32,
    locked: bool,
    /// ATAPI: the host's byte count limit per PIO chunk, and whether the
    /// packet's data goes by DMA.
    limit: usize,
    atapi_dma: bool,
    /// ATAPI: sectors still to read into the buffer.
    read: Option<(u64, u32)>,
    bm_command: u8,
    bm_status: u8,
    bm_prd: u32,
    dma: Option<Dma>,
    /// An interrupt edge for IRQ 14 is pending.
    pub(crate) irq: bool,
    /// The last commands, for diagnostics: (drive, command, LBA, sector
    /// count), drive 0 the disk and 1 the DVD drive (an ATAPI packet's
    /// opcode is logged as its command, with 0xA0 dropped).
    pub commands: std::collections::VecDeque<(u8, u8, u32, u8)>,
    /// RAM written by DMA since the machine last took the list: (address,
    /// length), so compiled code there is dropped.
    pub(crate) written: Vec<(u32, u32)>,
}

/// How many commands [`Ide::commands`] keeps.
const COMMAND_LOG: usize = 64;

impl Ide {
    /// A channel with a hard disk on the master and a DVD drive on the
    /// slave, either of them absent.
    #[must_use]
    pub fn new(disk: Option<Box<dyn Disk>>, dvd: Option<Atapi>) -> Self {
        let status = [if disk.is_some() { IDLE } else { 0 }, if dvd.is_some() { IDLE } else { 0 }];
        let locked = disk.is_some();
        Self {
            disk,
            dvd,
            features: 0,
            count: 1,
            lba: [1, 0, 0],
            device: 0,
            status,
            error: 1,
            control: 0,
            buffer: vec![0; SECTOR],
            pos: 0,
            end: 0,
            chunk_end: 0,
            transfer: Transfer::None,
            next_lba: 0,
            remaining: 0,
            locked,
            limit: 0,
            atapi_dma: false,
            read: None,
            bm_command: 0,
            bm_status: 0x60, // both drives can do DMA
            bm_prd: 0,
            dma: None,
            irq: false,
            commands: std::collections::VecDeque::new(),
            written: Vec::new(),
        }
    }

    /// Attaches a hard disk to the master (locked, as at power-on).
    pub fn set_disk(&mut self, disk: Box<dyn Disk>) {
        self.disk = Some(disk);
        self.locked = true;
        self.status[0] = IDLE;
    }

    /// Puts a DVD drive on the slave.
    pub fn set_dvd(&mut self, dvd: Atapi) {
        self.dvd = Some(dvd);
        self.status[1] = IDLE;
    }

    /// The hard disk, if any.
    pub fn disk_mut(&mut self) -> Option<&mut (dyn Disk + 'static)> {
        self.disk.as_deref_mut()
    }

    /// Whether the hard disk's security lock is on.
    #[must_use]
    pub fn locked(&self) -> bool {
        self.locked
    }

    /// The selected drive: 0 master, 1 slave.
    fn drive(&self) -> usize {
        usize::from((self.device >> 4) & 1)
    }

    fn present(&self) -> bool {
        if self.drive() == 0 { self.disk.is_some() } else { self.dvd.is_some() }
    }

    fn set_status(&mut self, s: u8) {
        let d = self.drive();
        self.status[d] = s;
    }

    fn interrupt(&mut self) {
        if self.control & NIEN == 0 {
            self.irq = true;
        }
        self.bm_status |= 0x04;
    }

    fn fail(&mut self) {
        self.set_status(IDLE | status::ERR);
        self.error = ABRT;
        self.transfer = Transfer::None;
        self.dma = None;
        self.interrupt();
    }

    fn finish(&mut self) {
        self.set_status(IDLE);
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

    /// Presents 256 words of IDENTIFY data.
    fn present_words(&mut self, w: &[u16; 256]) {
        self.buffer.resize(SECTOR, 0);
        for (i, v) in w.iter().enumerate() {
            self.buffer[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
        self.pos = 0;
        self.remaining = 0;
        self.transfer = Transfer::AtaIn;
        self.set_status(IDLE | status::DRQ);
        self.interrupt();
    }

    // ---- ATA (the hard disk) ----

    /// Loads the next sector of a PIO read into the buffer.
    fn load_sector(&mut self) {
        let lba = self.next_lba;
        self.buffer.resize(SECTOR, 0);
        let ok = self.disk.as_mut().is_some_and(|d| d.read(lba, &mut self.buffer));
        if !ok {
            return self.fail();
        }
        self.next_lba += 1;
        self.remaining -= 1;
        self.store_address(lba);
        self.pos = 0;
        self.transfer = Transfer::AtaIn;
        self.set_status(IDLE | status::DRQ);
        self.interrupt();
    }

    fn identify_disk(&mut self) {
        let sectors = self.disk.as_ref().map_or(0, |d| d.sectors());
        let lba28 = sectors.min(0x0FFF_FFFF) as u32;
        let cylinders = (sectors / (HEADS * SECTORS_PER_TRACK)).min(16383) as u16;
        let chs = u32::from(cylinders) * HEADS as u32 * SECTORS_PER_TRACK as u32;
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
        w[57] = chs as u16;
        w[58] = (chs >> 16) as u16;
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
        self.present_words(&w);
    }

    fn ata_command(&mut self, cmd: u8) {
        let data = matches!(cmd, 0x20 | 0x21 | 0x30 | 0x31 | 0xC8 | 0xCA);
        if data && self.locked {
            return self.fail();
        }
        match cmd {
            0xEC => self.identify_disk(),
            0x20 | 0x21 => {
                self.next_lba = self.address();
                self.remaining = self.sector_count();
                self.load_sector();
            }
            0x30 | 0x31 => {
                self.next_lba = self.address();
                self.remaining = self.sector_count();
                self.buffer.resize(SECTOR, 0);
                self.pos = 0;
                self.transfer = Transfer::AtaOut;
                self.set_status(IDLE | status::DRQ);
            }
            0xC8 | 0xCA => {
                self.dma = Some(Dma {
                    write: cmd == 0xCA,
                    lba: self.address(),
                    sectors: self.sector_count(),
                });
                self.set_status(IDLE | status::DRQ);
            }
            0xF2 => {
                self.buffer.resize(SECTOR, 0);
                self.pos = 0;
                self.transfer = Transfer::Security;
                self.set_status(IDLE | status::DRQ);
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

    // ---- ATAPI (the DVD drive) ----

    /// The ATAPI signature in the task file.
    fn signature(&mut self) {
        self.count = 1;
        self.lba = [1, 0x14, 0xEB];
    }

    fn atapi_command(&mut self, cmd: u8) {
        match cmd {
            0xA1 => {
                let w = self.dvd.as_ref().expect("present").identify();
                self.present_words(&w);
            }
            0xA0 => {
                self.atapi_dma = self.features & 1 != 0;
                let limit = usize::from(self.lba[1]) | usize::from(self.lba[2]) << 8;
                self.limit = if limit == 0 { 0xFFFE } else { limit & !1 };
                self.buffer.resize(12, 0);
                self.pos = 0;
                self.transfer = Transfer::Packet;
                self.count = reason::COMMAND;
                self.set_status(IDLE | status::DRQ);
            }
            0x08 => {
                self.signature();
                self.error = 1;
                self.transfer = Transfer::None;
                self.set_status(0);
            }
            0xEF | 0xE0..=0xE3 | 0xE6 | 0xE7 => self.finish(),
            0xE5 => {
                self.count = 0xFF;
                self.finish();
            }
            // ATA IDENTIFY and the rest: aborted, leaving the signature.
            _ => {
                self.fail();
                self.signature();
            }
        }
    }

    /// The packet has arrived: run it.
    fn run_packet(&mut self) {
        let mut cdb = [0u8; 12];
        cdb.copy_from_slice(&self.buffer[..12]);
        let reply = self.dvd.as_mut().expect("present").packet(&cdb);
        self.read = None;
        match reply {
            Reply::Done => self.atapi_done(),
            Reply::Error(key) => self.atapi_error(key),
            Reply::Data(v) => {
                self.end = v.len();
                self.buffer = v;
                self.start_data_in();
            }
            Reply::Read { lba, count } => {
                self.read = Some((lba, count));
                self.buffer.clear();
                self.end = 0;
                self.start_data_in();
            }
            Reply::DataOut(len) => {
                self.buffer = vec![0; len + (len & 1)];
                self.pos = 0;
                self.end = self.buffer.len();
                self.transfer = Transfer::AtapiOut;
                self.count = 0;
                self.lba[1] = len as u8;
                self.lba[2] = (len >> 8) as u8;
                self.set_status(IDLE | status::DRQ);
                self.interrupt();
            }
        }
    }

    fn start_data_in(&mut self) {
        self.pos = 0;
        if self.atapi_dma {
            // The bus master moves it; wait for its start bit.
            self.transfer = Transfer::AtapiIn;
            self.set_status(IDLE | status::DRQ);
        } else {
            self.next_chunk();
        }
    }

    /// Refills the buffer from the disc when it has been consumed. Returns
    /// false (the command failed) on a read error.
    fn refill(&mut self) -> bool {
        if self.pos < self.end {
            return true;
        }
        let Some((lba, left)) = self.read else { return true };
        let n = left.min(READ_AHEAD);
        self.buffer.resize(n as usize * DVD_SECTOR, 0);
        let dvd = self.dvd.as_mut().expect("present");
        for i in 0..n as usize {
            if !dvd
                .read_sector(lba + i as u64, &mut self.buffer[i * DVD_SECTOR..(i + 1) * DVD_SECTOR])
            {
                let key = dvd.read_failed();
                self.atapi_error(key);
                return false;
            }
        }
        self.read = if left > n { Some((lba + u64::from(n), left - n)) } else { None };
        self.pos = 0;
        self.end = self.buffer.len();
        true
    }

    /// Presents the next PIO chunk, or completes the command.
    fn next_chunk(&mut self) {
        if !self.refill() {
            return;
        }
        let left = self.end - self.pos;
        if left == 0 {
            return self.atapi_done();
        }
        let chunk = left.min(self.limit);
        self.chunk_end = self.pos + chunk;
        self.lba[1] = chunk as u8;
        self.lba[2] = (chunk >> 8) as u8;
        self.count = reason::TO_HOST;
        self.transfer = Transfer::AtapiIn;
        self.set_status(IDLE | status::DRQ);
        self.interrupt();
    }

    fn atapi_done(&mut self) {
        self.count = reason::DONE;
        self.read = None;
        self.finish();
    }

    fn atapi_error(&mut self, key: u8) {
        self.count = reason::DONE;
        self.read = None;
        self.set_status(IDLE | status::ERR);
        self.error = key << 4 | ABRT;
        self.transfer = Transfer::None;
        self.interrupt();
    }

    // ---- the ports ----

    fn command(&mut self, cmd: u8) {
        if !self.present() {
            return;
        }
        self.error = 0;
        if cmd != 0xA0 {
            if self.commands.len() == COMMAND_LOG {
                self.commands.pop_front();
            }
            let lba =
                u32::from_le_bytes([self.lba[0], self.lba[1], self.lba[2], self.device & 0xF]);
            self.commands.push_back((self.drive() as u8, cmd, lba, self.count));
        }
        if self.drive() == 0 { self.ata_command(cmd) } else { self.atapi_command(cmd) }
    }

    /// A task-file register read (0x1F1–0x1F7, 0x3F6).
    pub fn read(&mut self, port: u16) -> u8 {
        if port == 0x3F6 || port == 0x1F7 {
            if !self.present() {
                return 0;
            }
            return self.status[self.drive()];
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
                    let (disk, dvd, locked) = (self.disk.take(), self.dvd.take(), self.locked);
                    *self = Self { control: v, locked, ..Self::new(disk, dvd) };
                } else {
                    self.control = v;
                }
            }
            _ => {}
        }
    }

    /// A 16-bit data-port read.
    pub fn read_data(&mut self) -> u16 {
        match self.transfer {
            Transfer::AtaIn if self.pos < SECTOR => {
                let v = u16::from_le_bytes([self.buffer[self.pos], self.buffer[self.pos + 1]]);
                self.pos += 2;
                if self.pos >= SECTOR {
                    if self.remaining > 0 {
                        self.load_sector();
                    } else {
                        self.transfer = Transfer::None;
                        self.set_status(IDLE);
                    }
                }
                v
            }
            Transfer::AtapiIn if !self.atapi_dma && self.pos < self.chunk_end => {
                let lo = self.buffer[self.pos];
                let hi = self.buffer.get(self.pos + 1).copied().unwrap_or(0);
                self.pos += 2;
                if self.pos >= self.chunk_end {
                    self.pos = self.pos.min(self.end);
                    self.next_chunk();
                }
                u16::from_le_bytes([lo, hi])
            }
            _ => 0xFFFF,
        }
    }

    /// A 16-bit data-port write.
    pub fn write_data(&mut self, v: u16) {
        match self.transfer {
            Transfer::Packet | Transfer::AtapiOut if self.pos < self.buffer.len() => {
                self.buffer[self.pos..self.pos + 2].copy_from_slice(&v.to_le_bytes());
                self.pos += 2;
                if self.pos >= self.buffer.len() {
                    if self.transfer == Transfer::Packet {
                        self.run_packet();
                    } else {
                        // MODE SELECT's parameters: accepted.
                        self.atapi_done();
                    }
                }
            }
            Transfer::AtaOut | Transfer::Security if self.pos < SECTOR => {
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
                    self.set_status(IDLE | status::DRQ);
                    self.interrupt();
                }
            }
            _ => {}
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

    /// The PRD table's entries: (address, length, last).
    fn prd_entries(&self, ram: &[u8]) -> Option<Vec<(usize, usize)>> {
        let mut out = Vec::new();
        let mut prd = self.bm_prd as usize;
        loop {
            let e = ram.get(prd..prd + 8)?;
            let addr = u32::from_le_bytes([e[0], e[1], e[2], e[3]]) as usize;
            let len = match u16::from_le_bytes([e[4], e[5]]) {
                0 => 0x1_0000,
                n => usize::from(n),
            };
            out.push((addr, len));
            if e[7] & 0x80 != 0 || out.len() >= 4096 {
                return Some(out);
            }
            prd += 8;
        }
    }

    /// Runs a DMA command if the bus master has been started for it.
    /// Whether [`Ide::service`] would move data to or from RAM now.
    pub(crate) fn dma_ready(&self) -> bool {
        self.bm_command & 1 != 0
            && (self.dma.is_some() || self.atapi_dma && self.transfer == Transfer::AtapiIn)
    }

    pub(crate) fn service(&mut self, ram: &mut [u8]) {
        if self.bm_command & 1 == 0 {
            return;
        }
        if let Some(dma) = self.dma {
            self.ata_dma(dma, ram);
        } else if self.atapi_dma && self.transfer == Transfer::AtapiIn {
            self.atapi_dma_in(ram);
        }
    }

    fn end_dma(&mut self, ok: bool) {
        self.bm_status &= !0x01;
        if !ok {
            self.bm_status |= 0x02;
        }
    }

    fn atapi_dma_in(&mut self, ram: &mut [u8]) {
        // Bit 3 of the command must say "to memory".
        let Some(entries) = self.prd_entries(ram).filter(|_| self.bm_command & 0x08 != 0) else {
            self.end_dma(false);
            return self.atapi_error(0x05);
        };
        for (addr, len) in entries {
            let mut copied = 0;
            while copied < len {
                if !self.refill() {
                    return self.end_dma(false);
                }
                if self.pos >= self.end {
                    break;
                }
                let n = (len - copied).min(self.end - self.pos);
                let Some(mem) = ram.get_mut(addr + copied..addr + copied + n) else {
                    self.end_dma(false);
                    return self.atapi_error(0x05);
                };
                mem.copy_from_slice(&self.buffer[self.pos..self.pos + n]);
                self.written.push(((addr + copied) as u32, n as u32));
                self.pos += n;
                copied += n;
            }
        }
        self.end_dma(true);
        self.atapi_done();
    }

    fn ata_dma(&mut self, dma: Dma, ram: &mut [u8]) {
        // Bit 3 of the command: the bus master writes memory (a disk read).
        if (self.bm_command & 0x08 != 0) == dma.write {
            self.end_dma(false);
            return self.fail();
        }
        let Some(entries) = self.prd_entries(ram) else {
            self.end_dma(false);
            return self.fail();
        };
        let total = dma.sectors as usize * SECTOR;
        let mut done = 0;
        let mut sector = vec![0u8; SECTOR];
        let mut ok = true;
        'entries: for (addr, len) in entries {
            let mut copied = 0;
            while copied < len && done < total {
                let lba = dma.lba + (done / SECTOR) as u64;
                let within = done % SECTOR;
                let n = (len - copied).min(SECTOR - within).min(total - done);
                let Some(mem) = ram.get_mut(addr + copied..addr + copied + n) else {
                    ok = false;
                    break 'entries;
                };
                let disk = self.disk.as_mut().expect("selected");
                if dma.write {
                    sector[within..within + n].copy_from_slice(mem);
                    if within + n == SECTOR && !disk.write(lba, &sector) {
                        ok = false;
                        break 'entries;
                    }
                } else {
                    if within == 0 && !disk.read(lba, &mut sector) {
                        ok = false;
                        break 'entries;
                    }
                    mem.copy_from_slice(&sector[within..within + n]);
                    self.written.push(((addr + copied) as u32, n as u32));
                }
                copied += n;
                done += n;
            }
            if done == total {
                break;
            }
        }
        self.dma = None;
        let ok = ok && done == total;
        self.end_dma(ok);
        if ok {
            self.store_address(dma.lba + u64::from(dma.sectors) - 1);
            self.finish();
        } else {
            self.fail();
        }
    }
}

/// An ATA string: two characters per word, the first in the high byte,
/// padded with spaces.
pub(crate) fn put_string(words: &mut [u16], s: &str) {
    let mut bytes = s.bytes().chain(std::iter::repeat(b' '));
    for w in words {
        let (a, b) = (bytes.next().unwrap_or(b' '), bytes.next().unwrap_or(b' '));
        *w = u16::from(a) << 8 | u16::from(b);
    }
}

xbox_state::unit_enum!(Transfer {
    Transfer::None,
    Transfer::AtaIn,
    Transfer::AtaOut,
    Transfer::Security,
    Transfer::Packet,
    Transfer::AtapiIn,
    Transfer::AtapiOut,
});
xbox_state::fields!(Dma { write, lba, sectors });

/// The channel's registers and transfer, the DVD drive's sense data and the
/// hard disk's sectors kept apart from its file. The disk and the disc
/// themselves stay with the host; the command log is for debuggers.
impl xbox_state::State for Ide {
    fn save(&self, w: &mut xbox_state::Writer) {
        (self.features, self.count, self.lba, self.device).save(w);
        (self.status, self.error, self.control).save(w);
        self.buffer.save(w);
        (self.pos, self.end, self.chunk_end).save(w);
        (self.transfer, self.next_lba, self.remaining, self.locked).save(w);
        (self.limit, self.atapi_dma, self.read).save(w);
        (self.bm_command, self.bm_status, self.bm_prd).save(w);
        (self.dma, self.irq).save(w);
        self.dvd.as_ref().map(|d| d.sense).save(w);
        self.disk.as_ref().map(|d| d.written()).unwrap_or_default().save(w);
    }

    fn load(&mut self, r: &mut xbox_state::Reader<'_>) -> Result<(), xbox_state::Error> {
        let mut regs = (self.features, self.count, self.lba, self.device);
        regs.load(r)?;
        (self.features, self.count, self.lba, self.device) = regs;
        let mut status = (self.status, self.error, self.control);
        status.load(r)?;
        (self.status, self.error, self.control) = status;
        self.buffer.load(r)?;
        let mut at = (self.pos, self.end, self.chunk_end);
        at.load(r)?;
        (self.pos, self.end, self.chunk_end) = at;
        let mut transfer = (self.transfer, self.next_lba, self.remaining, self.locked);
        transfer.load(r)?;
        (self.transfer, self.next_lba, self.remaining, self.locked) = transfer;
        let mut limits = (self.limit, self.atapi_dma, self.read);
        limits.load(r)?;
        (self.limit, self.atapi_dma, self.read) = limits;
        let mut bm = (self.bm_command, self.bm_status, self.bm_prd);
        bm.load(r)?;
        (self.bm_command, self.bm_status, self.bm_prd) = bm;
        let mut dma = (self.dma, self.irq);
        dma.load(r)?;
        (self.dma, self.irq) = dma;
        let mut sense: Option<(u8, u8, u8)> = None;
        sense.load(r)?;
        match (&mut self.dvd, sense) {
            (Some(dvd), Some(sense)) => dvd.sense = sense,
            (None, None) => {}
            _ => return Err(xbox_state::Error::invalid("saved with a different DVD drive")),
        }
        let mut written: Vec<(u64, Vec<u8>)> = Vec::new();
        written.load(r)?;
        match &mut self.disk {
            Some(disk) => disk.set_written(written),
            None if written.is_empty() => {}
            None => return Err(xbox_state::Error::invalid("saved with a hard disk")),
        }
        Ok(())
    }
}
