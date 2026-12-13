//! The OHCI controller driven as a host driver drives it: lists in RAM,
//! frames, the done queue and the root hub.

use xbox_usb::{Ohci, PadState, buttons};

const HCCA: u32 = 0x1000;
const ED: u32 = 0x2000;
const TDS: u32 = 0x3000;
const SETUP: u32 = 0x4000;
const DATA: u32 = 0x4100;

/// Registers.
const CONTROL: u32 = 0x04;
const COMMAND: u32 = 0x08;
const STATUS: u32 = 0x0C;
const ENABLE: u32 = 0x10;
const HCCA_REG: u32 = 0x18;
const CONTROL_HEAD: u32 = 0x20;
const PORT1: u32 = 0x54;

fn wr(ram: &mut [u8], at: u32, v: u32) {
    ram[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
}

fn rd(ram: &[u8], at: u32) -> u32 {
    u32::from_le_bytes(ram[at as usize..at as usize + 4].try_into().unwrap())
}

/// An operational controller with the control list on and port 1 reset.
fn running() -> (Ohci, Vec<u8>) {
    let mut usb = Ohci::usb0();
    let ram = vec![0u8; 0x10000];
    assert_eq!(usb.read32(PORT1) & 0x0001_0001, 0x0001_0001, "the console's hub, just connected");
    usb.write32(HCCA_REG, HCCA);
    usb.write32(CONTROL, 0x10 | 2 << 6); // control list on, operational
    usb.write32(PORT1, 1 << 16); // clear the connect change
    usb.write32(PORT1, 1 << 4); // reset
    assert_eq!(usb.read32(PORT1) & 0x0010_0003, 0x0010_0003, "enabled, reset done");
    (usb, ram)
}

/// A general TD: `pid` (0 SETUP, 1 OUT, 2 IN), toggle from the TD,
/// buffer rounding, no interrupt delay; its buffer and the next TD.
fn td(ram: &mut [u8], at: u32, pid: u32, toggle: u32, buffer: Option<(u32, u32)>, next: u32) {
    wr(ram, at, 0xE000_0000 | (2 | toggle) << 24 | pid << 19 | 1 << 18);
    let (cbp, be) = buffer.map_or((0, 0), |(a, n)| (a, a + n - 1));
    wr(ram, at + 4, cbp);
    wr(ram, at + 8, next);
    wr(ram, at + 12, be);
}

/// A control ED for `address`, endpoint 0, 8-byte packets, from `head` to
/// `tail`.
fn ed(ram: &mut [u8], address: u32, head: u32, tail: u32) {
    wr(ram, ED, address | 8 << 16);
    wr(ram, ED + 4, tail);
    wr(ram, ED + 8, head);
    wr(ram, ED + 12, 0);
}

#[test]
fn a_control_transfer_reads_the_hubs_device_descriptor() {
    let (mut usb, mut ram) = running();
    // GET_DESCRIPTOR (device), 18 bytes: SETUP, IN (DATA1), OUT status.
    ram[SETUP as usize..SETUP as usize + 8].copy_from_slice(&[0x80, 6, 0, 1, 0, 0, 18, 0]);
    td(&mut ram, TDS, 0, 0, Some((SETUP, 8)), TDS + 0x10);
    td(&mut ram, TDS + 0x10, 2, 1, Some((DATA, 18)), TDS + 0x20);
    td(&mut ram, TDS + 0x20, 1, 1, None, TDS + 0x30);
    ed(&mut ram, 0, TDS, TDS + 0x30);
    usb.write32(CONTROL_HEAD, ED);
    usb.write32(ENABLE, 1 << 31 | 1 << 1); // done-head writebacks
    usb.write32(COMMAND, 1 << 1); // control list filled
    usb.frame(&mut ram);

    assert_eq!(&ram[DATA as usize..DATA as usize + 8], &[18, 1, 0x10, 0x01, 9, 0, 0, 8], "a hub");
    for t in [TDS, TDS + 0x10, TDS + 0x20] {
        assert_eq!(rd(&ram, t) >> 28, 0, "TD {t:#x} done without error");
    }
    assert_eq!(rd(&ram, ED + 8) & !0xF, TDS + 0x30, "the ED's head reached its tail");
    assert_eq!(rd(&ram, HCCA + 0x80), 1, "frame 1");
    assert_eq!(rd(&ram, HCCA + 0x84) & !0xF, TDS + 0x20, "the done queue, the last TD first");
    assert_eq!(rd(&ram, TDS + 0x28), TDS + 0x10, "linked to the one before");
    assert_ne!(usb.read32(STATUS) & 1 << 1, 0, "writeback done");
    assert!(usb.irq());
    usb.write32(STATUS, 1 << 1);
    assert!(!usb.irq(), "acknowledged");
}

#[test]
fn a_transfer_to_no_device_halts_its_ed() {
    let (mut usb, mut ram) = running();
    ram[SETUP as usize..SETUP as usize + 8].copy_from_slice(&[0x80, 6, 0, 1, 0, 0, 18, 0]);
    td(&mut ram, TDS, 0, 0, Some((SETUP, 8)), TDS + 0x10);
    ed(&mut ram, 42, TDS, TDS + 0x10);
    usb.write32(CONTROL_HEAD, ED);
    usb.write32(COMMAND, 1 << 1);
    usb.frame(&mut ram);
    assert_eq!(rd(&ram, TDS) >> 28, 5, "device not responding");
    assert_eq!(rd(&ram, ED + 8) & 1, 1, "halted");
}

#[test]
fn frames_run_only_when_operational() {
    let mut usb = Ohci::usb0();
    let mut ram = vec![0u8; 0x10000];
    usb.write32(HCCA_REG, HCCA);
    usb.frame(&mut ram);
    assert_eq!(rd(&ram, HCCA + 0x80), 0, "still in reset");
    usb.write32(CONTROL, 2 << 6);
    usb.frame(&mut ram);
    usb.frame(&mut ram);
    assert_eq!(rd(&ram, HCCA + 0x80), 2);
}

#[test]
fn plugged_controllers_survive_a_save_state() {
    let mut usb = Ohci::usb0();
    usb.plug_pad(3);
    usb.set_pad(3, PadState { buttons: buttons::START, ..PadState::default() });
    let mut w = xbox_state::Writer::new();
    usb.save(&mut w);
    let bytes = w.into_bytes();
    let mut loaded = Ohci::usb0();
    loaded.load(&mut xbox_state::Reader::new(&bytes)).unwrap();
    assert!(loaded.has_pad(3), "the controller in port 3 came back");
    assert!(!loaded.has_pad(1));
}
