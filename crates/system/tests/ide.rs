//! The IDE channel and the hard disk, driven through the ports as a driver
//! would: IDENTIFY, the security lock, PIO and DMA in both directions,
//! interrupts, an absent slave.

use xbox_system::Machine;
use xbox_system::cpu::Bus;
use xbox_system::disk::{MemoryDisk, SECTOR};
use xbox_system::ide::status;

/// 64 sectors, sector n filled with byte n.
fn machine() -> Machine {
    let data: Vec<u8> = (0..64u8).flat_map(|n| [n; SECTOR]).collect();
    Machine::new(64, vec![0xF4; 0x1000], None).with_disk(Box::new(MemoryDisk::from_bytes(data)))
}

fn task(m: &mut Machine, lba: u32, count: u8, cmd: u8) {
    m.io_write8(0x1F6, 0xE0 | ((lba >> 24) as u8 & 0x0F));
    m.io_write8(0x1F2, count);
    m.io_write8(0x1F3, lba as u8);
    m.io_write8(0x1F4, (lba >> 8) as u8);
    m.io_write8(0x1F5, (lba >> 16) as u8);
    m.io_write8(0x1F7, cmd);
}

fn read_words(m: &mut Machine, n: usize) -> Vec<u16> {
    (0..n).map(|_| m.io_read16(0x1F0)).collect()
}

fn unlock(m: &mut Machine) {
    task(m, 0, 0, 0xF2);
    for _ in 0..256 {
        m.io_write16(0x1F0, 0x4142);
    }
}

#[test]
fn identify_reports_size_and_the_security_lock() {
    let mut m = machine();
    task(&mut m, 0, 0, 0xEC);
    assert_eq!(m.io_read8(0x1F7) & status::DRQ, status::DRQ);
    let w = read_words(&mut m, 256);
    assert_eq!(u32::from(w[60]) | u32::from(w[61]) << 16, 64);
    assert_eq!(w[128] & 0x7, 0x7, "security supported, enabled, locked");
    assert_eq!(m.io_read8(0x1F7), status::DRDY | status::DSC);
    assert_ne!(m.io_read8(0xA0) & 0x40, 0, "IRQ 14 is pending at the slave PIC");
}

#[test]
fn the_lock_blocks_data_until_unlocked() {
    let mut m = machine();
    task(&mut m, 0, 1, 0x20);
    assert_eq!(m.io_read8(0x1F7) & status::ERR, status::ERR);
    assert_eq!(m.io_read8(0x1F1), 0x04, "aborted");
    unlock(&mut m);
    assert!(!m.ide.locked());
    assert_eq!(m.io_read8(0x1F7), status::DRDY | status::DSC);
}

#[test]
fn pio_reads_and_writes_several_sectors() {
    let mut m = machine();
    unlock(&mut m);
    task(&mut m, 5, 2, 0x20);
    let w = read_words(&mut m, 512);
    assert!(w[..256].iter().all(|&x| x == 0x0505));
    assert!(w[256..].iter().all(|&x| x == 0x0606));
    assert_eq!(m.io_read8(0x1F3), 6, "the address of the last sector read");
    task(&mut m, 9, 1, 0x30);
    for _ in 0..128 {
        m.io_write32(0x1F0, 0xDEAD_BEEF);
    }
    assert_eq!(m.io_read8(0x1F7), status::DRDY | status::DSC);
    let mut buf = [0; SECTOR];
    assert!(m.ide.disk_mut().unwrap().read(9, &mut buf));
    assert_eq!(&buf[..4], &[0xEF, 0xBE, 0xAD, 0xDE]);
}

/// A one-entry PRD table at 0x1000 for `len` bytes at 0x2000.
fn prd(m: &mut Machine, len: u16) {
    m.write32(0x1000, 0x2000);
    m.write32(0x1004, u32::from(len) | 0x8000_0000);
    m.io_write32(0xFF64, 0x1000);
}

#[test]
fn dma_reads_and_writes_through_the_prd_table() {
    let mut m = machine();
    unlock(&mut m);
    prd(&mut m, 1024);
    task(&mut m, 10, 2, 0xC8);
    m.io_write8(0xFF60, 0x09); // start, to memory
    assert_eq!(m.ram()[0x2000], 10);
    assert_eq!(m.ram()[0x2000 + 1023], 11);
    assert_eq!(m.io_read8(0xFF62) & 0x07, 0x04, "done: interrupt set, not active");
    assert_eq!(m.io_read8(0x1F7), status::DRDY | status::DSC);

    m.io_write8(0xFF62, 0x04); // clear the interrupt bit
    m.io_write8(0xFF60, 0x00);
    m.ram_mut()[0x2000..0x2000 + 512].fill(0x77);
    prd(&mut m, 512);
    m.io_write8(0xFF60, 0x01); // start, from memory
    task(&mut m, 20, 1, 0xCA);
    let mut buf = [0; SECTOR];
    assert!(m.ide.disk_mut().unwrap().read(20, &mut buf));
    assert!(buf.iter().all(|&b| b == 0x77));
    assert_eq!(m.io_read8(0xFF62) & 0x04, 0x04);
}

#[test]
fn a_dma_in_the_wrong_direction_fails() {
    let mut m = machine();
    unlock(&mut m);
    prd(&mut m, 512);
    task(&mut m, 0, 1, 0xC8);
    m.io_write8(0xFF60, 0x01); // start, but from memory
    assert_eq!(m.io_read8(0x1F7) & status::ERR, status::ERR);
    assert_eq!(m.io_read8(0xFF62) & 0x02, 0x02, "bus-master error");
}

#[test]
fn the_slave_is_absent() {
    let mut m = machine();
    m.io_write8(0x1F6, 0xB0);
    assert_eq!(m.io_read8(0x1F7), 0);
    m.io_write8(0x1F7, 0xEC);
    assert_eq!(m.io_read8(0x1F7), 0, "commands to an absent drive do nothing");
}
