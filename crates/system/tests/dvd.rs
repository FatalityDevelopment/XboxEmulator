//! The DVD drive on the IDE slave, driven through the ports: the ATAPI
//! signature, IDENTIFY PACKET, the PACKET protocol's phases, PIO chunks
//! and DMA, sense data, the security page and disc images.

use xbox_system::Machine;
use xbox_system::atapi::{DVD_SECTOR, ImageMedium, Medium, MemoryMedium};
use xbox_system::cpu::Bus;
use xbox_system::ide::{reason, status};

/// A drive holding 8 sectors, sector n filled with byte n.
fn machine() -> Machine {
    let disc: Vec<u8> = (0..8u8).flat_map(|n| [n; DVD_SECTOR]).collect();
    Machine::new(64, vec![0xF4; 0x1000], None).with_dvd(Some(Box::new(MemoryMedium(disc))))
}

fn select_slave(m: &mut Machine) {
    m.io_write8(0x1F6, 0xB0);
}

/// Sends a packet with a byte count limit; `dma` asks for DMA data.
fn packet(m: &mut Machine, cdb: [u8; 12], limit: u16, dma: bool) {
    select_slave(m);
    m.io_write8(0x1F1, u8::from(dma));
    m.io_write8(0x1F4, limit as u8);
    m.io_write8(0x1F5, (limit >> 8) as u8);
    m.io_write8(0x1F7, 0xA0);
    assert_eq!(m.io_read8(0x1F2), reason::COMMAND);
    assert_eq!(m.io_read8(0x1F7) & status::DRQ, status::DRQ);
    for pair in cdb.chunks(2) {
        m.io_write16(0x1F0, u16::from_le_bytes([pair[0], pair[1]]));
    }
}

/// Reads PIO chunks until the command completes; returns the data and the
/// chunk sizes.
fn read_all(m: &mut Machine) -> (Vec<u8>, Vec<usize>) {
    let (mut data, mut chunks) = (Vec::new(), Vec::new());
    while m.io_read8(0x1F2) == reason::TO_HOST {
        let n = usize::from(m.io_read8(0x1F4)) | usize::from(m.io_read8(0x1F5)) << 8;
        chunks.push(n);
        for _ in 0..n.div_ceil(2) {
            data.extend(m.io_read16(0x1F0).to_le_bytes());
        }
    }
    assert_eq!(m.io_read8(0x1F2), reason::DONE);
    (data, chunks)
}

fn read10(lba: u32, count: u16) -> [u8; 12] {
    let (l, c) = (lba.to_be_bytes(), count.to_be_bytes());
    [0x28, 0, l[0], l[1], l[2], l[3], 0, c[0], c[1], 0, 0, 0]
}

#[test]
fn ata_identify_aborts_with_the_atapi_signature() {
    let mut m = machine();
    select_slave(&mut m);
    m.io_write8(0x1F7, 0xEC);
    assert_eq!(m.io_read8(0x1F7) & status::ERR, status::ERR);
    assert_eq!((m.io_read8(0x1F4), m.io_read8(0x1F5)), (0x14, 0xEB));
    m.io_write8(0x1F7, 0xA1);
    assert_eq!(m.io_read16(0x1F0), 0x85C0, "ATAPI, CD/DVD, removable");
}

#[test]
fn inquiry_goes_through_the_packet_phases() {
    let mut m = machine();
    packet(&mut m, [0x12, 0, 0, 0, 36, 0, 0, 0, 0, 0, 0, 0], 0xFFFE, false);
    let (data, chunks) = read_all(&mut m);
    assert_eq!(chunks, [36]);
    assert_eq!(data[0], 0x05, "a CD/DVD device");
    assert_eq!(&data[8..15], b"XboxEmu");
    assert_eq!(m.io_read8(0x1F7), status::DRDY | status::DSC);
}

#[test]
fn reads_come_in_chunks_of_the_byte_count_limit() {
    let mut m = machine();
    packet(&mut m, read10(2, 3), 2048, false);
    let (data, chunks) = read_all(&mut m);
    assert_eq!(chunks, [2048, 2048, 2048]);
    assert!(data[..2048].iter().all(|&b| b == 2));
    assert!(data[4096..].iter().all(|&b| b == 4));
}

#[test]
fn reads_by_dma() {
    let mut m = machine();
    m.write32(0x1000, 0x4000);
    m.write32(0x1004, (3 * 2048) | 0x8000_0000);
    m.io_write32(0xFF64, 0x1000);
    packet(&mut m, read10(5, 3), 0, true);
    m.io_write8(0xFF60, 0x09);
    assert_eq!(m.ram()[0x4000], 5);
    assert_eq!(m.ram()[0x4000 + 3 * 2048 - 1], 7);
    assert_eq!(m.io_read8(0x1F2), reason::DONE);
    assert_eq!(m.io_read8(0xFF62) & 0x05, 0x04, "done, not active");
}

#[test]
fn errors_leave_sense_data() {
    let mut m = machine();
    packet(&mut m, read10(7, 2), 0xFFFE, false);
    assert_eq!(m.io_read8(0x1F7) & status::ERR, status::ERR);
    assert_eq!(m.io_read8(0x1F1), 0x54, "sense key 5 (illegal request), aborted");
    packet(&mut m, [0x03, 0, 0, 0, 18, 0, 0, 0, 0, 0, 0, 0], 0xFFFE, false);
    let (sense, _) = read_all(&mut m);
    assert_eq!((sense[2], sense[12]), (0x05, 0x21), "LBA out of range");
}

#[test]
fn an_empty_drive_is_not_ready() {
    let mut m = Machine::new(64, vec![0xF4; 0x1000], None).with_dvd(None);
    packet(&mut m, [0; 12], 0xFFFE, false);
    assert_eq!(m.io_read8(0x1F1) >> 4, 0x02);
    packet(&mut m, [0x03, 0, 0, 0, 18, 0, 0, 0, 0, 0, 0, 0], 0xFFFE, false);
    let (sense, _) = read_all(&mut m);
    assert_eq!(sense[12], 0x3A, "medium not present");
}

#[test]
fn the_security_page_and_mode_select() {
    let mut m = machine();
    packet(&mut m, [0x5A, 0, 0x3E, 0, 0, 0, 0, 0, 36, 0, 0, 0], 0xFFFE, false);
    let (page, _) = read_all(&mut m);
    assert_eq!(page[8], 0x3E);
    packet(&mut m, [0x55, 0x10, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0], 0xFFFE, false);
    assert_eq!(m.io_read8(0x1F2), 0, "data out");
    m.io_write16(0x1F0, 0);
    m.io_write16(0x1F0, 0);
    assert_eq!(m.io_read8(0x1F2), reason::DONE);
    assert_eq!(m.io_read8(0x1F7), status::DRDY | status::DSC);
}

#[test]
fn image_media_start_at_the_game_partition() {
    // A minimal XISO: 34 sectors with the volume descriptor at sector 32.
    let mut image = vec![0u8; 34 * DVD_SECTOR];
    let vd = 32 * DVD_SECTOR;
    image[vd..vd + 20].copy_from_slice(b"MICROSOFT*XBOX*MEDIA");
    image[vd + 0x7EC..vd + 0x800].copy_from_slice(b"MICROSOFT*XBOX*MEDIA");
    image[33 * DVD_SECTOR] = 0xAB;
    let path = std::env::temp_dir().join(format!("xbox-dvd-test-{}.iso", std::process::id()));
    std::fs::write(&path, &image).unwrap();
    let mut medium = ImageMedium::open(path.to_str().unwrap()).unwrap();
    let mut buf = [0; DVD_SECTOR];
    assert_eq!(medium.sectors(), 34);
    assert!(medium.read(33, &mut buf));
    assert_eq!(buf[0], 0xAB);
    let _ = std::fs::remove_file(path);
}
