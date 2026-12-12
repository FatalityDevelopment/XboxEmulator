//! RAM the host renderer still holds results for, after a push buffer run.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use xbox_cpu::Bus as _;
use xbox_gpu::{Raster, RasterJob};
use xbox_system::{Machine, NV2A_BASE};

/// A renderer holding one result: the byte at `at`, 0x5A, until flushed.
struct Held {
    at: u32,
    flushed: Arc<AtomicBool>,
}

impl Raster for Held {
    fn draw(&mut self, _job: RasterJob, _ram: &mut [u8]) -> bool {
        false
    }

    fn flush(&mut self, ram: &mut [u8]) {
        if !self.flushed.swap(true, Ordering::Relaxed) {
            ram[self.at as usize] = 0x5A;
        }
    }

    fn holds(&self, address: u32, length: u32) -> bool {
        self.holding() && (address..address + length).contains(&self.at)
    }

    fn holding(&self) -> bool {
        !self.flushed.load(Ordering::Relaxed)
    }

    fn name(&self) -> String {
        "held".into()
    }
}

/// A machine whose renderer holds the byte at `at`.
fn holding(at: u32) -> (Machine, Arc<AtomicBool>) {
    let mut m = Machine::new(1, vec![0xFF; 0x1000], None);
    let flushed = Arc::new(AtomicBool::new(false));
    m.gpu.get().set_raster(Some(Box::new(Held { at, flushed: flushed.clone() })));
    // A register write, as at the end of a push buffer run: the machine
    // sees that the renderer holds results.
    m.write32(NV2A_BASE + 0x140, 0);
    (m, flushed)
}

#[test]
fn the_cpu_reading_a_held_page_waits_for_it() {
    let (mut m, flushed) = holding(0x3004);
    assert_eq!(m.read32(0x2000), 0, "another page");
    assert!(!flushed.load(Ordering::Relaxed), "not waited for");
    assert_eq!(m.read8(0x3004), 0x5A);
    assert!(flushed.load(Ordering::Relaxed));
}

#[test]
fn a_cpu_write_lands_after_the_held_results() {
    let (mut m, _) = holding(0x3004);
    m.write8(0x3004, 7);
    assert_eq!(m.ram()[0x3004], 7, "not overwritten by the read-back");
}

#[test]
fn the_picture_waits_for_held_results() {
    let (mut m, flushed) = holding(0x3004);
    let _ = m.picture();
    assert!(flushed.load(Ordering::Relaxed));
}
