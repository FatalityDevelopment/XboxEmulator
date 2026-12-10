//! `xbox bench`: CPU speed on a fixed loop, in millions of instructions per
//! second. The loop mixes ALU work, SIB-addressed loads and stores, a
//! conditional move and a taken branch, in flat 32-bit protected mode on a
//! plain RAM bus, so it measures the interpreter rather than devices.

use std::time::Instant;

use xbox_cpu::{Bus, Cpu, DescriptorTable, Seg, Segment, cr0, reg};

/// RAM for the benchmark: 1 MiB, mirrored.
struct Ram(Vec<u8>);

impl Ram {
    const MASK: u32 = (1 << 20) - 1;

    fn get(&self, addr: u32, n: usize) -> u32 {
        let a = (addr & Self::MASK) as usize;
        let mut bytes = [0; 4];
        bytes[..n].copy_from_slice(&self.0[a..a + n]);
        u32::from_le_bytes(bytes)
    }

    fn put(&mut self, addr: u32, n: usize, v: u32) {
        let a = (addr & Self::MASK) as usize;
        self.0[a..a + n].copy_from_slice(&v.to_le_bytes()[..n]);
    }
}

impl Bus for Ram {
    fn ram(&mut self) -> Option<&mut [u8]> {
        Some(&mut self.0)
    }

    fn code(&mut self, addr: u32) -> Option<&[u8]> {
        let start = (addr & Self::MASK) as usize;
        self.0.get(start..(start | 0xFFF) + 1)
    }

    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.0[(addr & Self::MASK) as usize]
    }
    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        self.get(addr, 2) as u16
    }
    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        let a = (addr & Self::MASK) as usize;
        match self.0.get(a..a + 4) {
            Some(b) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            None => self.get(addr, 4),
        }
    }
    #[inline]
    fn write8(&mut self, addr: u32, value: u8) {
        self.0[(addr & Self::MASK) as usize] = value;
    }
    #[inline]
    fn write16(&mut self, addr: u32, value: u16) {
        self.put(addr, 2, value.into());
    }
    #[inline]
    fn write32(&mut self, addr: u32, value: u32) {
        let a = (addr & Self::MASK) as usize;
        match self.0.get_mut(a..a + 4) {
            Some(b) => b.copy_from_slice(&value.to_le_bytes()),
            None => self.put(addr, 4, value),
        }
    }
    fn io_read8(&mut self, _port: u16) -> u8 {
        0xFF
    }
    fn io_read16(&mut self, _port: u16) -> u16 {
        0xFFFF
    }
    fn io_read32(&mut self, _port: u16) -> u32 {
        u32::MAX
    }
    fn io_write8(&mut self, _port: u16, _value: u8) {}
    fn io_write16(&mut self, _port: u16, _value: u16) {}
    fn io_write32(&mut self, _port: u16, _value: u32) {}
}

/// Where the loop is loaded.
const CODE: u32 = 0x1000;

/// The loop: 10 instructions per iteration, iterations in ECX.
const LOOP: &[&[u8]] = &[
    &[0xbe, 0x00, 0x00, 0x01, 0x00],       // mov esi, 0x10000
    &[0x01, 0xd8],                         // add eax, ebx
    &[0x31, 0xc2],                         // xor edx, eax
    &[0x89, 0x14, 0xbe],                   // mov dword ptr [esi + 4*edi], edx
    &[0x8b, 0x5c, 0xbe, 0x04],             // mov ebx, dword ptr [esi + 4*edi + 4]
    &[0x47],                               // inc edi
    &[0x81, 0xe7, 0xff, 0x00, 0x00, 0x00], // and edi, 0xff
    &[0x39, 0xda],                         // cmp edx, ebx
    &[0x0f, 0x42, 0xda],                   // cmovb ebx, edx
    &[0x49],                               // dec ecx
    &[0x75, 0xe6],                         // jnz $-24
    &[0xf4],                               // hlt
];

/// Runs about `millions` million instructions and prints the speed.
pub(crate) fn bench(millions: u64, jit: bool) -> Result<(), String> {
    let mut ram = Ram(vec![0; 1 << 20]);
    let program = LOOP.concat();
    ram.0[CODE as usize..CODE as usize + program.len()].copy_from_slice(&program);

    let mut cpu = Cpu::new();
    cpu.set_cr0(cr0::PE);
    cpu.set_gdtr(DescriptorTable { base: 0, limit: 0 });
    cpu.set_segment(Seg::Cs, Segment::flat_code(0x08));
    for seg in [Seg::Ds, Seg::Es, Seg::Ss, Seg::Fs, Seg::Gs] {
        cpu.set_segment(seg, Segment::flat_data(0x10));
    }
    cpu.set_eip(CODE);
    cpu.set_jit(jit);
    cpu.set_reg(reg::ESP, 0x8000);
    let iterations = (millions * 1_000_000 / 10).max(1);
    cpu.set_reg(reg::ECX, u32::try_from(iterations).map_err(|_| "too many instructions")?);

    let start = Instant::now();
    let ran = cpu.run(&mut ram, u64::MAX).map_err(|e| e.to_string())?;
    let seconds = start.elapsed().as_secs_f64();
    if !cpu.is_halted() {
        return Err("the benchmark loop did not finish".into());
    }
    println!("{ran} instructions in {seconds:.3} s: {:.1} MIPS", ran as f64 / seconds / 1e6);
    Ok(())
}
