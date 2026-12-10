//! Save states: a loaded state runs on exactly as the saved console would
//! have, whatever the console it is loaded into was doing; states that do
//! not fit are refused and change nothing.

use xbox_system::{CPU_HZ, Machine, Xbox};

fn demo() -> Vec<u8> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/flash/demo.bin");
    std::fs::read(path).expect("tests/flash/demo.bin (tools/testflash/build.py)")
}

fn console() -> Xbox {
    Xbox::new(Machine::new(64, demo(), None))
}

#[test]
fn a_loaded_state_runs_on_like_the_original() {
    let mut original = console();
    original.run(CPU_HZ / 200).unwrap(); // 5 ms: a few frames drawn
    let saved = original.save_state();
    original.run(CPU_HZ / 100).unwrap();

    // Into a console that ran elsewhere first.
    let mut copy = console();
    copy.run(CPU_HZ / 50).unwrap();
    copy.load_state(&saved).unwrap();
    assert_eq!(copy.save_state(), saved, "loading then saving gives the same bytes");
    copy.run(CPU_HZ / 100).unwrap();

    assert_eq!(copy.cpu.eip(), original.cpu.eip());
    assert_eq!(copy.cpu.cycles(), original.cpu.cycles());
    assert!(copy.machine.ram() == original.machine.ram(), "the same RAM");
    assert_eq!(copy.save_state(), original.save_state(), "the same console");
}

#[test]
fn states_from_other_firmware_or_corrupt_ones_change_nothing() {
    let mut original = console();
    original.run(CPU_HZ / 500).unwrap();
    let saved = original.save_state();

    let mut flash = demo();
    flash[0] ^= 1;
    let mut other = Xbox::new(Machine::new(64, flash, None));
    let error = other.load_state(&saved).unwrap_err();
    assert!(error.to_string().contains("another flash"), "{error}");

    let mut target = console();
    target.run(CPU_HZ / 1000).unwrap();
    let before = target.save_state();
    // Cut short in the middle of the RAM.
    let error = target.load_state(&saved[..saved.len() / 2]).unwrap_err();
    assert!(error.to_string().contains("memory"), "{error}");
    assert_eq!(target.save_state(), before, "left as it was");

    assert!(target.load_state(b"not a state at all").is_err());
    let mut newer = saved.clone();
    newer[8] = 99; // the version
    assert!(target.load_state(&newer).unwrap_err().to_string().contains("version 99"));
}

#[test]
fn a_state_needs_the_same_amount_of_ram() {
    let mut small = Xbox::new(Machine::new(64, demo(), None));
    small.run(CPU_HZ / 1000).unwrap();
    let mut large = Xbox::new(Machine::new(128, demo(), None));
    let error = large.load_state(&small.save_state()).unwrap_err();
    assert!(error.to_string().contains("64 MiB of RAM saved, 128 here"), "{error}");
}
