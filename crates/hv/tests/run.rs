//! Real guest code through the hypervisor: a port write and a device write
//! emulated, CPUID answered, HLT. Skipped where there is no hypervisor.
#![cfg(windows)]

use xbox_hv::{Devices, Exit, GuestMemory, Partition, SegmentReg};

#[derive(Default)]
struct Log(Vec<String>);

impl Devices for Log {
    fn read(&mut self, gpa: u64, data: &mut [u8]) {
        self.0.push(format!("read {gpa:#x} {}", data.len()));
        data.fill(0);
    }
    fn write(&mut self, gpa: u64, data: &[u8]) {
        self.0.push(format!("write {gpa:#x} {data:02x?}"));
    }
    fn port_in(&mut self, port: u16, size: u8) -> u32 {
        self.0.push(format!("in {port:#x} {size}"));
        0
    }
    fn port_out(&mut self, port: u16, size: u8, value: u32) {
        self.0.push(format!("out {port:#x} {size} {value:#x}"));
    }
}

#[test]
fn guest_code_runs_and_exits_to_us() {
    let Ok(partition) = Partition::new() else {
        eprintln!("no hypervisor: skipped");
        return;
    };
    let mut ram = GuestMemory::new(0x10000);
    // Real mode at 0:1000: mov al, 0x42; out 0x80, al; mov [0x8000]
    // (DS = 0x1000, so physical 0x18000, outside the 64 KiB mapped), al;
    // mov eax, 0; cpuid; hlt.
    let code = [
        0xB0, 0x42, 0xE6, 0x80, // mov al, 0x42; out 0x80, al
        0xA2, 0x00, 0x80, // mov [0x8000], al
        0x66, 0x31, 0xC0, // xor eax, eax
        0x0F, 0xA2, // cpuid
        0xF4, // hlt
    ];
    ram.as_mut_slice()[0x1000..0x1000 + code.len()].copy_from_slice(&code);
    partition.map(&ram, 0, true).unwrap();
    let mut s = partition.state().unwrap();
    s.segs[1] = SegmentReg { base: 0, limit: 0xFFFF, selector: 0, attributes: 0x9B };
    s.segs[3] = SegmentReg { base: 0x10000, limit: 0xFFFF, selector: 0x1000, attributes: 0x93 };
    s.eip = 0x1000;
    partition.set_state(&s).unwrap();
    let mut log = Log::default();
    let mut exits = Vec::new();
    for _ in 0..10 {
        let (exit, cx) = partition.run().unwrap();
        exits.push(exit);
        match exit {
            Exit::Io { .. } | Exit::Memory { .. } => {
                assert!(partition.emulate(&cx, &mut log).unwrap());
            }
            Exit::Cpuid { eax: 0, .. } => {
                let next = cx.rip() + cx.instruction_length();
                partition.complete(next, &[(0, 2), (3, 0x756E_6547)]).unwrap();
            }
            Exit::Halt => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(log.0, ["out 0x80 1 0x42", "write 0x18000 [42]"]);
    assert!(matches!(
        exits[..],
        [
            Exit::Io { port: 0x80 },
            Exit::Memory { gpa: 0x18000, write: true },
            Exit::Cpuid { .. },
            Exit::Halt
        ]
    ));
    let s = partition.state().unwrap();
    assert_eq!((s.gprs[0], s.gprs[3]), (2, 0x756E_6547));
}
