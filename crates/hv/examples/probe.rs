//! Checks that the hypervisor runs guest code: real mode, `mov al, 0x42;
//! out 0x80, al; hlt`, the OUT through the instruction emulator.

fn main() {
    #[cfg(windows)]
    run();
}

#[cfg(windows)]
fn run() {
    use xbox_hv::{Devices, Exit, GuestMemory, Partition, present};

    struct Ports;
    impl Devices for Ports {
        fn read(&mut self, gpa: u64, data: &mut [u8]) {
            println!("read {gpa:#x} ({} bytes)", data.len());
        }
        fn write(&mut self, gpa: u64, data: &[u8]) {
            println!("write {gpa:#x}: {data:02x?}");
        }
        fn port_in(&mut self, port: u16, size: u8) -> u32 {
            println!("in {port:#x} ({size} bytes)");
            0
        }
        fn port_out(&mut self, port: u16, size: u8, value: u32) {
            println!("out {port:#x} ({size} bytes): {value:#x}");
        }
    }

    println!("hypervisor present: {:?}", present());
    let partition = match Partition::new() {
        Ok(p) => p,
        Err(e) => {
            println!("partition: {e}");
            return;
        }
    };
    println!(
        "exits: cpuid {}, msr {}, rdtsc {}",
        partition.traps_cpuid(),
        partition.traps_msrs(),
        partition.traps_rdtsc()
    );
    let mut ram = GuestMemory::new(0x10000);
    // At 0x1000: mov al, 0x42; out 0x80, al; mov [0x20000], al; cpuid; hlt.
    ram.as_mut_slice()[0x1000..0x100E].copy_from_slice(&[
        0xB0, 0x42, 0xE6, 0x80, 0xA2, 0x00, 0x00, 0x0F, 0xA2, 0x0F, 0x31, 0xF4, 0xF4, 0xF4,
    ]);
    partition.map(&ram, 0, true).expect("map");
    let mut state = partition.state().expect("state");
    state.segs[1] = xbox_hv::SegmentReg { base: 0, limit: 0xFFFF, selector: 0, attributes: 0x9B };
    state.eip = 0x1000;
    partition.set_state(&state).expect("set state");
    for _ in 0..10 {
        match partition.run() {
            Ok((exit, cx)) => {
                println!("exit: {exit:?} at {:#x}", cx.rip());
                match exit {
                    Exit::Halt => break,
                    Exit::Io { .. } | Exit::Memory { .. } => {
                        println!("emulated: {:?}", partition.emulate(&cx, &mut Ports));
                    }
                    Exit::Rdtsc => {
                        let next = cx.rip() + cx.instruction_length();
                        partition.complete(next, &[(0, 0x1234), (2, 0)]).expect("rdtsc");
                    }
                    Exit::Cpuid { .. } => {
                        let next = cx.rip() + cx.instruction_length();
                        partition.complete(next, &[(0, 0x686), (3, 0x756E_6547)]).expect("cpuid");
                    }
                    _ => {}
                }
            }
            Err(e) => {
                println!("run: {e}");
                break;
            }
        }
    }
    let s = partition.state().expect("state");
    println!("eax {:#x} ebx {:#x} eip {:#x}", s.gprs[0], s.gprs[3], s.eip);
}
