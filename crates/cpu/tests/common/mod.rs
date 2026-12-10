//! Test helpers: a flat-RAM bus with a port log and an interrupt line, and
//! CPUs set up in real mode or flat 32-bit protected mode.

#![allow(dead_code, unreachable_pub)]

use std::collections::HashMap;

use xbox_cpu::{Bus, Cpu, DescriptorTable, Seg, Segment, cr0, reg};

/// Where programs are loaded.
pub const CODE: u32 = 0x1000;
/// Free memory for data.
pub const DATA: u32 = 0x8000;
/// The initial stack pointer.
pub const STACK: u32 = 0x7000;
/// The GDT.
pub const GDT: u32 = 0x500;
/// The protected-mode IDT (real mode uses the IVT at 0).
pub const IDT: u32 = 0x2_0000;

/// GDT selectors.
pub mod sel {
    pub const CODE32: u16 = 0x08;
    pub const DATA32: u16 = 0x10;
    pub const CODE16: u16 = 0x18;
    pub const DATA16: u16 = 0x20;
    /// A data segment with a byte limit of 0xFFF.
    pub const SMALL: u16 = 0x28;
}

const GDT_ENTRIES: [u64; 6] = [
    0,
    0x00CF_9A00_0000_FFFF,
    0x00CF_9200_0000_FFFF,
    0x0000_9A00_0000_FFFF,
    0x0000_9200_0000_FFFF,
    0x0040_9200_0000_0FFF,
];

/// 4 MiB of RAM at 0; reads elsewhere return all ones.
pub struct TestBus {
    pub ram: Vec<u8>,
    /// Values ports return (default 0).
    pub port_values: HashMap<u16, u32>,
    /// Every port write, in order.
    pub port_writes: Vec<(u16, u32)>,
    /// A pending interrupt vector on INTR.
    pub irq: Option<u8>,
}

impl TestBus {
    pub fn new() -> Self {
        Self {
            ram: vec![0; 4 << 20],
            port_values: HashMap::new(),
            port_writes: Vec::new(),
            irq: None,
        }
    }

    pub fn load(&mut self, addr: u32, bytes: &[u8]) {
        self.ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    }

    pub fn byte(&self, addr: u32) -> u8 {
        self.ram[addr as usize]
    }

    pub fn word(&self, addr: u32) -> u16 {
        u16::from_le_bytes(self.ram[addr as usize..][..2].try_into().unwrap())
    }

    pub fn dword(&self, addr: u32) -> u32 {
        u32::from_le_bytes(self.ram[addr as usize..][..4].try_into().unwrap())
    }

    pub fn set_dword(&mut self, addr: u32, v: u32) {
        self.load(addr, &v.to_le_bytes());
    }

    pub fn set_qword(&mut self, addr: u32, v: u64) {
        self.load(addr, &v.to_le_bytes());
    }

    /// A 32-bit ring-0 interrupt (or trap) gate to `offset` in CODE32.
    pub fn set_gate(&mut self, vector: u8, offset: u32, trap: bool) {
        let kind: u64 = if trap { 0x8F } else { 0x8E };
        let gate = (u64::from(offset) & 0xFFFF)
            | (u64::from(sel::CODE32) << 16)
            | (kind << 40)
            | ((u64::from(offset) >> 16) << 48);
        self.set_qword(IDT + 8 * u32::from(vector), gate);
    }

    /// A real-mode IVT entry.
    pub fn set_vector(&mut self, vector: u8, segment: u16, offset: u16) {
        self.set_dword(4 * u32::from(vector), u32::from(segment) << 16 | u32::from(offset));
    }

    fn get(&self, addr: u32, n: usize) -> u32 {
        let mut v = 0;
        for i in 0..n {
            let b = self.ram.get(addr as usize + i).copied().unwrap_or(0xFF);
            v |= u32::from(b) << (8 * i);
        }
        v
    }

    fn put(&mut self, addr: u32, n: usize, v: u32) {
        for i in 0..n {
            if let Some(b) = self.ram.get_mut(addr as usize + i) {
                *b = (v >> (8 * i)) as u8;
            }
        }
    }
}

impl Bus for TestBus {
    fn code(&mut self, addr: u32) -> Option<&[u8]> {
        let start = addr as usize;
        self.ram.get(start..(start | 0xFFF) + 1)
    }

    fn read8(&mut self, addr: u32) -> u8 {
        self.get(addr, 1) as u8
    }
    fn read16(&mut self, addr: u32) -> u16 {
        self.get(addr, 2) as u16
    }
    fn read32(&mut self, addr: u32) -> u32 {
        self.get(addr, 4)
    }
    fn write8(&mut self, addr: u32, value: u8) {
        self.put(addr, 1, value.into());
    }
    fn write16(&mut self, addr: u32, value: u16) {
        self.put(addr, 2, value.into());
    }
    fn write32(&mut self, addr: u32, value: u32) {
        self.put(addr, 4, value);
    }
    fn io_read8(&mut self, port: u16) -> u8 {
        self.port_values.get(&port).copied().unwrap_or(0) as u8
    }
    fn io_read16(&mut self, port: u16) -> u16 {
        self.port_values.get(&port).copied().unwrap_or(0) as u16
    }
    fn io_read32(&mut self, port: u16) -> u32 {
        self.port_values.get(&port).copied().unwrap_or(0)
    }
    fn io_write8(&mut self, port: u16, value: u8) {
        self.port_writes.push((port, value.into()));
    }
    fn io_write16(&mut self, port: u16, value: u16) {
        self.port_writes.push((port, value.into()));
    }
    fn io_write32(&mut self, port: u16, value: u32) {
        self.port_writes.push((port, value));
    }
    fn intr(&mut self) -> bool {
        self.irq.is_some()
    }
    fn acknowledge_interrupt(&mut self) -> u8 {
        self.irq.take().unwrap_or(0xFF)
    }
}

/// The bytes of a program written as one slice per instruction.
pub fn assemble(program: &[&[u8]]) -> Vec<u8> {
    program.concat()
}

/// A CPU in real mode with CS = DS = ES = SS = 0, IP at [`CODE`], SP at
/// [`STACK`], and the program loaded.
pub fn real(program: &[&[u8]]) -> (Cpu, TestBus) {
    let mut bus = TestBus::new();
    bus.load(CODE, &assemble(program));
    let mut cpu = Cpu::new();
    for seg in Seg::ALL {
        cpu.set_segment(seg, Segment::real(0));
    }
    cpu.set_segment(
        Seg::Cs,
        Segment { access: xbox_cpu::access::PRESENT | 0x1B, ..Segment::real(0) },
    );
    cpu.set_eip(CODE);
    cpu.set_reg(reg::EDX, 0); // the CPU signature after reset
    cpu.set_reg(reg::ESP, STACK);
    (cpu, bus)
}

/// A CPU in flat 32-bit ring-0 protected mode (CS = 0x08, data = 0x10),
/// with the GDT and an empty IDT installed and the program loaded.
pub fn pm(program: &[&[u8]]) -> (Cpu, TestBus) {
    let mut bus = TestBus::new();
    bus.load(CODE, &assemble(program));
    for (i, d) in GDT_ENTRIES.iter().enumerate() {
        bus.set_qword(GDT + 8 * i as u32, *d);
    }
    let mut cpu = Cpu::new();
    cpu.set_gdtr(DescriptorTable { base: GDT, limit: (GDT_ENTRIES.len() * 8 - 1) as u16 });
    cpu.set_idtr(DescriptorTable { base: IDT, limit: 256 * 8 - 1 });
    cpu.set_cr0(cr0::PE);
    cpu.set_segment(Seg::Cs, Segment::flat_code(sel::CODE32));
    for seg in [Seg::Ds, Seg::Es, Seg::Ss, Seg::Fs, Seg::Gs] {
        cpu.set_segment(seg, Segment::flat_data(sel::DATA32));
    }
    cpu.set_eip(CODE);
    cpu.set_reg(reg::EDX, 0); // the CPU signature after reset
    cpu.set_reg(reg::ESP, STACK);
    (cpu, bus)
}

/// Runs `steps` instructions, failing the test on a host error.
pub fn run(cpu: &mut Cpu, bus: &mut TestBus, steps: usize) {
    for _ in 0..steps {
        if let Err(e) = cpu.step(bus) {
            panic!("{e}");
        }
    }
}

/// Runs a protected-mode program until EIP leaves it (at most 10 000
/// steps), after `setup`.
pub fn pm_exec(program: &[&[u8]], setup: impl FnOnce(&mut Cpu, &mut TestBus)) -> (Cpu, TestBus) {
    let (mut cpu, mut bus) = pm(program);
    setup(&mut cpu, &mut bus);
    let end = CODE + assemble(program).len() as u32;
    for _ in 0..10_000 {
        if cpu.eip() < CODE || cpu.eip() >= end {
            break;
        }
        if let Err(e) = cpu.step(&mut bus) {
            panic!("{e}");
        }
    }
    (cpu, bus)
}

/// Like [`pm_exec`], in real mode.
pub fn real_exec(program: &[&[u8]], setup: impl FnOnce(&mut Cpu, &mut TestBus)) -> (Cpu, TestBus) {
    let (mut cpu, mut bus) = real(program);
    setup(&mut cpu, &mut bus);
    let end = CODE + assemble(program).len() as u32;
    for _ in 0..10_000 {
        if cpu.eip() < CODE || cpu.eip() >= end {
            break;
        }
        if let Err(e) = cpu.step(&mut bus) {
            panic!("{e}");
        }
    }
    (cpu, bus)
}
