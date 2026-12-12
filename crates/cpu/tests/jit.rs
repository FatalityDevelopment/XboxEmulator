//! The JIT against the interpreter: the same programs, run once with each,
//! must leave the same registers, flags, memory, device accesses, cycle
//! counts and faults, checked at the same points.

mod common;

use common::{CODE, DATA, IDT, STACK, pm};
use xbox_cpu::{Bus, Cpu, Seg, Segment, cr0, reg};

/// Where the test device's registers are: reads give the time (low 32
/// bits), writes are logged; a write to `IRQ` raises an interrupt.
const MMIO: u32 = 0x4000_0000;
const IRQ: u32 = MMIO + 0x10;
/// A port write here makes the "DMA engine" copy `dma_data` to
/// `dma_addr`.
const DMA_PORT: u16 = 0xD0;

/// 4 MiB of RAM, the test device and a DMA engine.
struct JitBus {
    ram: Vec<u8>,
    now: u64,
    /// Device accesses: (address, value, time, write).
    log: Vec<(u32, u32, u64, bool)>,
    irq: Option<u8>,
    dma_addr: u32,
    dma_data: Vec<u8>,
    dma_written: Vec<(u32, u32)>,
    ports: Vec<(u16, u32)>,
    ready_at: u64,
}

impl JitBus {
    fn new(ram: Vec<u8>) -> Self {
        Self {
            ram,
            now: 0,
            log: Vec::new(),
            irq: None,
            dma_addr: 0,
            dma_data: Vec::new(),
            dma_written: Vec::new(),
            ports: Vec::new(),
            ready_at: 0,
        }
    }

    fn read(&mut self, addr: u32, n: usize) -> u32 {
        if let Some(b) = self.ram.get(addr as usize..addr as usize + n) {
            let mut v = [0; 4];
            v[..n].copy_from_slice(b);
            return u32::from_le_bytes(v);
        }
        // MMIO + 8 is a status register: 1 from cycle `ready_at` on.
        let v =
            if addr == MMIO + 8 { u32::from(self.now >= self.ready_at) } else { self.now as u32 };
        self.log.push((addr, v, self.now, false));
        v
    }

    fn write(&mut self, addr: u32, n: usize, v: u32) {
        if let Some(b) = self.ram.get_mut(addr as usize..addr as usize + n) {
            b.copy_from_slice(&v.to_le_bytes()[..n]);
            return;
        }
        self.log.push((addr, v, self.now, true));
        if addr == IRQ {
            self.irq = Some(v as u8);
        }
    }

    fn port(&mut self, port: u16, v: u32) {
        self.ports.push((port, v));
        if port == DMA_PORT {
            let a = self.dma_addr as usize;
            self.ram[a..a + self.dma_data.len()].copy_from_slice(&self.dma_data);
            self.dma_written.push((self.dma_addr, self.dma_data.len() as u32));
        }
    }
}

impl Bus for JitBus {
    fn code(&mut self, addr: u32) -> Option<&[u8]> {
        let start = addr as usize;
        self.ram.get(start..(start | 0xFFF) + 1)
    }
    fn ram(&mut self) -> Option<&mut [u8]> {
        Some(&mut self.ram)
    }
    fn set_now(&mut self, cycles: u64) {
        self.now = cycles;
    }
    fn device_writes(&mut self, f: &mut dyn FnMut(u32, u32)) {
        for (a, l) in self.dma_written.drain(..) {
            f(a, l);
        }
    }
    fn read8(&mut self, addr: u32) -> u8 {
        self.read(addr, 1) as u8
    }
    fn read16(&mut self, addr: u32) -> u16 {
        self.read(addr, 2) as u16
    }
    fn read32(&mut self, addr: u32) -> u32 {
        self.read(addr, 4)
    }
    fn write8(&mut self, addr: u32, value: u8) {
        self.write(addr, 1, value.into());
    }
    fn write16(&mut self, addr: u32, value: u16) {
        self.write(addr, 2, value.into());
    }
    fn write32(&mut self, addr: u32, value: u32) {
        self.write(addr, 4, value);
    }
    fn io_read8(&mut self, _port: u16) -> u8 {
        0
    }
    fn io_read16(&mut self, _port: u16) -> u16 {
        0
    }
    fn io_read32(&mut self, _port: u16) -> u32 {
        0
    }
    fn io_write8(&mut self, port: u16, value: u8) {
        self.port(port, value.into());
    }
    fn io_write16(&mut self, port: u16, value: u16) {
        self.port(port, value.into());
    }
    fn io_write32(&mut self, port: u16, value: u32) {
        self.port(port, value);
    }
    fn intr(&mut self) -> bool {
        self.irq.is_some()
    }
    fn acknowledge_interrupt(&mut self) -> u8 {
        self.irq.take().unwrap_or(0xFF)
    }
}

/// A machine: the CPU and its bus.
struct Machine {
    cpu: Cpu,
    bus: JitBus,
}

impl Machine {
    /// Runs `n` steps as the console's run loop does: blocks where they
    /// can, the interpreter otherwise, the time set before each.
    fn run(&mut self, n: u64) {
        let mut done = 0;
        while done < n {
            self.bus.now = self.cpu.cycles();
            done += self.cpu.run_jit(&mut self.bus, n - done).unwrap();
        }
    }
}

/// The same program on the interpreter and on the JIT.
struct Pair {
    interp: Machine,
    jit: Machine,
    /// Leave out the x87 bookkeeping the JIT's fast path does not keep
    /// (see [`Cpu::forget_x87_bookkeeping`]), and EAX, where FNSTSW puts
    /// it.
    loose_x87: bool,
}

impl Pair {
    /// Both machines from `program` in flat protected mode, after `setup`.
    fn new(program: &[&[u8]], setup: impl Fn(&mut Cpu, &mut JitBus)) -> Self {
        let make = |jit: bool| {
            let (mut cpu, bus) = pm(program);
            let mut bus = JitBus::new(bus.ram);
            setup(&mut cpu, &mut bus);
            cpu.set_jit(jit);
            // Instruction for instruction: no skipping in spin loops.
            cpu.set_idle_skip(false);
            Machine { cpu, bus }
        };
        Self { interp: make(false), jit: make(true), loose_x87: false }
    }

    /// Runs both `n` steps, in chunks of `chunk`, comparing after each.
    fn run(&mut self, n: u64, chunk: u64) {
        let mut done = 0;
        while done < n {
            let k = chunk.min(n - done);
            self.interp.run(k);
            self.jit.run(k);
            done += k;
            self.compare(done);
        }
    }

    /// Does the same to both.
    fn both(&mut self, f: impl Fn(&mut Machine)) {
        f(&mut self.interp);
        f(&mut self.jit);
    }

    fn compare(&self, at: u64) {
        let (a, b) = (&self.interp, &self.jit);
        let (x, y) = (&a.cpu, &b.cpu);
        for r in 0..8 {
            // FNSTSW AX shows the exception flags until the x87 programs
            // mask them off (EBX then sums what they look at).
            if self.loose_x87 && r == 0 {
                continue;
            }
            assert_eq!(x.reg(r), y.reg(r), "register {r} after {at} steps (eip {:#x})", x.eip());
        }
        assert_eq!(x.eip(), y.eip(), "EIP after {at} steps");
        assert_eq!(x.eflags(), y.eflags(), "EFLAGS after {at} steps (eip {:#x})", x.eip());
        assert_eq!(x.cycles(), y.cycles(), "cycles after {at} steps");
        assert_eq!(x.cr2(), y.cr2(), "CR2 after {at} steps");
        assert_eq!(x.is_halted(), y.is_halted(), "halted after {at} steps");
        for seg in Seg::ALL {
            assert_eq!(x.segment(seg), y.segment(seg), "{seg:?} after {at} steps");
        }
        if a.bus.ram != b.bus.ram {
            let i = a.bus.ram.iter().zip(&b.bus.ram).position(|(p, q)| p != q).unwrap();
            panic!("RAM differs at {i:#x} after {at} steps: {} vs {}", a.bus.ram[i], b.bus.ram[i]);
        }
        assert_eq!(a.bus.log, b.bus.log, "device accesses after {at} steps");
        // Everything else the CPU saves (the x87 and SSE state too), with
        // the flags in one form: the lazy forms may differ.
        let state = |cpu: &Cpu| {
            let mut cpu = cpu.clone();
            cpu.set_eflags(cpu.eflags());
            if self.loose_x87 {
                cpu.forget_x87_bookkeeping();
                cpu.set_reg(reg::EAX, 0);
            }
            let mut w = xbox_state::Writer::new();
            xbox_state::State::save(&cpu, &mut w);
            w.into_bytes()
        };
        let (sx, sy) = (state(x), state(y));
        if sx != sy {
            let i = sx.iter().zip(&sy).position(|(p, q)| p != q).unwrap_or(0);
            let near = |s: &[u8]| s[i.saturating_sub(4)..(i + 12).min(s.len())].to_vec();
            panic!(
                "the saved state differs at byte {i} after {at} steps (eip {:#x}): {:02x?} vs {:02x?}",
                x.eip(),
                near(&sx),
                near(&sy)
            );
        }
        assert_eq!(a.bus.ports, b.bus.ports, "port writes after {at} steps");
    }
}

/// A deterministic random number generator (xorshift).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn byte(&mut self) -> u8 {
        self.next() as u8
    }
}

/// Registers random instructions may write: not ESP (the stack) or ESI
/// (the data pointer).
const REGS: [u8; 6] = [0, 1, 2, 3, 5, 7];

/// One random instruction of the kinds blocks compile, inline or through
/// `EXEC`, on registers, `[esi + disp8]` near a page end (some accesses
/// cross it) and the stack.
fn random_instruction(rng: &mut Rng) -> Vec<u8> {
    let r = |rng: &mut Rng| REGS[rng.below(REGS.len() as u64) as usize];
    let any = |rng: &mut Rng| rng.below(8) as u8;
    let disp = |rng: &mut Rng| rng.below(0x78) as u8;
    let mut out = Vec::new();
    // Operand size: dword mostly, some words and bytes.
    let size = rng.below(6);
    let (word, byte) = (size == 4, size == 5);
    if word {
        out.push(0x66);
    }
    let w = u8::from(!byte);
    match rng.below(28) {
        0..=3 => {
            // ALU r/m, r and r, r/m, registers or memory.
            let k = rng.below(8) as u8;
            let dir = rng.below(2) as u8 * 2;
            let (src, dst) = (if byte { any(rng) } else { r(rng) }, r(rng));
            if rng.below(2) == 0 {
                out.extend([k * 8 + dir + w, 0xC0 | (src << 3) | dst]);
            } else {
                out.extend([k * 8 + dir + w, 0x46 | (src << 3), disp(rng)]);
            }
        }
        4 | 5 => {
            // ALU r/m, imm.
            let k = rng.below(8) as u8;
            let mem = rng.below(2) == 0;
            let modrm = if mem { 0x46 | (k << 3) } else { 0xC0 | (k << 3) | r(rng) };
            if byte {
                out.extend([0x80, modrm]);
                if mem {
                    out.push(disp(rng));
                }
                out.push(rng.byte());
            } else if rng.below(2) == 0 {
                out.extend([0x83, modrm]);
                if mem {
                    out.push(disp(rng));
                }
                out.push(rng.byte());
            } else {
                out.extend([0x81, modrm]);
                if mem {
                    out.push(disp(rng));
                }
                let n = if word { 2 } else { 4 };
                out.extend(&rng.next().to_le_bytes()[..n]);
            }
        }
        6 => {
            // INC/DEC r/m.
            let op = rng.below(2) as u8;
            if rng.below(2) == 0 {
                out.extend([0xFE | w, 0xC0 | (op << 3) | r(rng)]);
            } else {
                out.extend([0xFE | w, 0x46 | (op << 3), disp(rng)]);
            }
        }
        7 | 8 => {
            // Shifts and rotates by an immediate (and by CL, through EXEC).
            let op = rng.below(8) as u8;
            match rng.below(3) {
                0 => out.extend([0xD2 | w, 0xC0 | (op << 3) | r(rng)]),
                1 => out.extend([0xC0 | w, 0x46 | (op << 3), disp(rng), rng.byte() & 0x3F]),
                _ => out.extend([0xC0 | w, 0xC0 | (op << 3) | r(rng), rng.byte() & 0x3F]),
            }
        }
        9 => {
            // SETcc to memory or a register.
            let cc = rng.below(16) as u8;
            out.clear();
            if rng.below(2) == 0 {
                out.extend([0x0F, 0x90 | cc, 0x46, disp(rng)]);
            } else {
                out.extend([0x0F, 0x90 | cc, 0xC0 | any(rng)]);
            }
        }
        10 => {
            // CMOVcc.
            out.retain(|_| word);
            out.extend([0x0F, 0x40 | rng.below(16) as u8, 0xC0 | (r(rng) << 3) | r(rng)]);
        }
        11 => {
            // TEST.
            out.extend([0x84 | w, 0xC0 | (r(rng) << 3) | r(rng)]);
        }
        12 => {
            // MOV between registers and memory, and immediates.
            match rng.below(3) {
                0 => out.extend([0x88 | w, 0x46 | (r(rng) << 3), disp(rng)]),
                1 => out.extend([0x8A | w, 0x46 | (r(rng) << 3), disp(rng)]),
                _ => {
                    out.extend([0xC6 | w, 0x46, disp(rng)]);
                    let n = if byte {
                        1
                    } else if word {
                        2
                    } else {
                        4
                    };
                    out.extend(&rng.next().to_le_bytes()[..n]);
                }
            }
        }
        13 => {
            // NOT, NEG, MUL, IMUL (EXEC for the last two).
            let op = 2 + rng.below(4) as u8;
            out.extend([0xF6 | w, 0xC0 | (op << 3) | r(rng)]);
        }
        14 => {
            // IMUL r, r/m and r, r/m, imm8.
            out.retain(|_| word);
            if rng.below(2) == 0 {
                out.extend([0x0F, 0xAF, 0xC0 | (r(rng) << 3) | r(rng)]);
            } else {
                out.extend([0x6B, 0xC0 | (r(rng) << 3) | r(rng), rng.byte()]);
            }
        }
        15 => {
            // MOVZX/MOVSX.
            out.retain(|_| word);
            let op = [0xB6, 0xB7, 0xBE, 0xBF][rng.below(4) as usize];
            if rng.below(2) == 0 {
                out.extend([0x0F, op, 0xC0 | (r(rng) << 3) | r(rng)]);
            } else {
                out.extend([0x0F, op, 0x46 | (r(rng) << 3), disp(rng)]);
            }
        }
        16 => {
            // LEA with a SIB byte.
            out.retain(|_| word);
            let scale = rng.below(4) as u8;
            out.extend([0x8D, 0x44 | (r(rng) << 3), (scale << 6) | (r(rng) << 3) | r(rng)]);
            out.push(rng.byte());
        }
        17 => {
            // PUSH then POP (balanced), registers or memory.
            out.clear();
            if rng.below(2) == 0 {
                out.extend([0x50 + r(rng), 0x58 + r(rng)]);
            } else {
                out.extend([0xFF, 0x76, disp(rng), 0x8F, 0x46, disp(rng)]);
            }
        }
        18 => {
            // A conditional jump over a two-byte instruction.
            out.clear();
            out.extend([0x70 | rng.below(16) as u8, 2, 0x01, 0xC0 | (r(rng) << 3) | r(rng)]);
        }
        19 => {
            // ADC/SBB chains.
            let k = 2 + rng.below(2) as u8;
            out.extend([k * 8 + w, 0xC0 | (r(rng) << 3) | r(rng)]);
            out.extend([k * 8 + 1, 0x46 | (r(rng) << 3), disp(rng)]);
        }
        20 => {
            // Through FS (flat here): EXEC.
            out.retain(|_| word);
            out.extend([0x64, 0x8B, 0x46 | (r(rng) << 3), disp(rng)]);
        }
        21 => {
            // DIV by a nonzero divisor with a small high half (EXEC).
            out.clear();
            out.extend([0x31, 0xD2, 0x83, 0xCB, 0x01, 0xF7, 0xF3]); // xor edx,edx; or ebx,1; div ebx
        }
        22 => {
            // A call to a `ret` placed after the loop (see `random_program`).
            out.clear();
            out.push(0xE8); // patched by the caller
        }
        23 => {
            // x87 through the whole interpreter: load, add, store.
            out.clear();
            let int = rng.below(2) as u8 * 2; // D9 (float) or DB (integer)
            out.extend([0xD9 + int, 0x46, disp(rng) & !3, 0xD8, 0xC0 | rng.below(2) as u8]);
            out.extend([0xD9 + int, 0x5E, disp(rng) & !3]);
        }
        24 => {
            // Bit operations, exchanges and byte swaps (whole interpreter).
            out.retain(|_| word);
            match rng.below(6) {
                0 => out.extend([
                    0x0F,
                    0xA3 | (rng.below(4) as u8) << 3,
                    0xC0 | (r(rng) << 3) | r(rng),
                ]),
                1 => out.extend([0x87, 0xC0 | (r(rng) << 3) | r(rng)]),
                2 => {
                    out.clear();
                    out.extend([0x0F, 0xC8 + r(rng)]);
                }
                3 => out.extend([0x0F, 0xBC | rng.below(2) as u8, 0xC0 | (r(rng) << 3) | r(rng)]),
                4 => out.extend([0x0F, 0xC1, 0x46 | (r(rng) << 3), disp(rng)]),
                _ => out.extend([0x0F, 0xA4, 0xC0 | (r(rng) << 3) | r(rng), rng.byte()]),
            }
        }
        26 => {
            // CLI; STI and the instruction in its shadow.
            out.clear();
            out.extend([0xFA, 0xFB, 0x01, 0xC0 | (r(rng) << 3) | r(rng)]);
        }
        25 => {
            // CDQ, CLD/STD, CMC.
            out.clear();
            out.push([0x99, 0xFC, 0xFD, 0xF5][rng.below(4) as usize]);
        }
        _ => {
            // XOR to clear a register (common), or a NOP.
            out.clear();
            if rng.below(2) == 0 {
                let x = r(rng);
                out.extend([0x31, 0xC0 | (x << 3) | x]);
            } else {
                out.push(0x90);
            }
        }
    }
    out
}

/// A loop of `len` random instructions run `iterations` times, the
/// counter in memory, then HLT.
fn random_program(seed: u64, len: usize, iterations: u32) -> Vec<u8> {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    // mov dword [DATA + 0x200], iterations
    let mut code = vec![0xC7, 0x05];
    code.extend((DATA + 0x200).to_le_bytes());
    code.extend(iterations.to_le_bytes());
    let top = code.len();
    let mut calls = Vec::new();
    for _ in 0..len {
        let insn = random_instruction(&mut rng);
        if insn == [0xE8] {
            calls.push(code.len());
            code.extend([0xE8, 0, 0, 0, 0]);
        } else {
            code.extend(insn);
        }
    }
    // dec dword [DATA + 0x200]; jnz top
    code.extend([0xFF, 0x0D]);
    code.extend((DATA + 0x200).to_le_bytes());
    let back = top as i64 - (code.len() as i64 + 6);
    code.extend([0x0F, 0x85]);
    code.extend((back as i32).to_le_bytes());
    code.push(0xF4); // hlt
    let ret = code.len();
    code.push(0xC3); // the calls' target
    for at in calls {
        let rel = ret as i64 - (at as i64 + 5);
        code[at + 1..at + 5].copy_from_slice(&(rel as i32).to_le_bytes());
    }
    code
}

/// ESI for random programs: near the end of a page, so some accesses
/// cross into the next.
const ESI: u32 = DATA + 0xFC0;

fn random_setup(seed: u64) -> impl Fn(&mut Cpu, &mut JitBus) {
    move |cpu, bus| {
        let mut rng = Rng(seed | 1);
        for r in REGS {
            cpu.set_reg(usize::from(r), rng.next() as u32);
        }
        cpu.set_reg(reg::ESI, ESI);
        for b in &mut bus.ram[DATA as usize..DATA as usize + 0x2000] {
            *b = rng.byte();
        }
        cpu.set_eflags(rng.next() as u32 & 0x8D5);
    }
}

#[test]
fn random_programs_match_the_interpreter() {
    for seed in 1..=60 {
        let code = random_program(seed, 40, 30);
        let mut pair = Pair::new(&[&code], random_setup(seed));
        // Odd chunks: blocks must stop exactly at the budget.
        pair.run(1500, 7 + seed % 13);
        assert!(pair.jit.cpu.jit_blocks() > 0, "seed {seed}: blocks compiled");
    }
}

#[test]
fn random_programs_in_one_go() {
    for seed in 100..=120 {
        let code = random_program(seed, 60, 50);
        let mut pair = Pair::new(&[&code], random_setup(seed));
        pair.run(20_000, 20_000);
        assert!(pair.interp.cpu.is_halted(), "seed {seed}: the program finished");
    }
}

/// One random x87 instruction of the forms blocks compile inline (and
/// some they do not), for a stack `depth` deep: loads, stores and
/// arithmetic on `[esi + disp8]` (some accesses cross the page end), the
/// register forms on the ST(i) there are, and the odd FNINIT, FLDZ, FLD1,
/// FCHS, FABS or FNSTSW AX. Programs use the stack as compilers do: never
/// past its ends (the JIT's fast path does not check the tags).
fn random_x87(rng: &mut Rng, depth: &mut u8) -> Vec<u8> {
    let disp = |rng: &mut Rng| {
        let d = rng.below(0x40) as u8;
        // Mostly aligned to the element.
        if rng.below(8) == 0 { d } else { d & !3 }
    };
    let n = *depth;
    let i = |rng: &mut Rng| rng.below(u64::from(n.max(1))) as u8;
    let arith = |rng: &mut Rng| [0, 1, 4, 5, 6, 7][rng.below(6) as usize];
    let mem = |rng: &mut Rng| [0xD8, 0xDC][rng.below(2) as usize];
    let float = |rng: &mut Rng| [0xD9, 0xDD][rng.below(2) as usize];
    loop {
        let pick = rng.below(16);
        let out = match pick {
            // FLD m32/m64, FLD ST(i), FLDZ, FLD1: one more.
            0 | 1 if n < 8 => vec![float(rng), 0x46, disp(rng)],
            2 if n < 8 && n > 0 => vec![0xD9, 0xC0 | i(rng)],
            3 if n < 8 => vec![0xD9, [0xEE, 0xE8][rng.below(2) as usize]],
            // FST m32/m64; FSTP: one fewer.
            4 if n > 0 => vec![float(rng), 0x56, disp(rng)],
            5 if n > 0 => vec![float(rng), 0x5E, disp(rng)],
            // Arithmetic with m32/m64 and ST(0) with ST(i).
            6 | 7 if n > 0 => vec![mem(rng), 0x46 | (arith(rng) << 3), disp(rng)],
            8 if n > 0 => vec![0xD8, 0xC0 | (arith(rng) << 3) | i(rng)],
            // ST(i) with ST(0), popping or not (DE needs two).
            9 if n > 0 => vec![0xDC, 0xC0 | (arith(rng) << 3) | i(rng)],
            10 if n > 1 => {
                vec![0xDE, 0xC0 | (arith(rng) << 3) | (1 + rng.below(u64::from(n - 1)) as u8)]
            }
            // FCOM/FCOMP m32/m64 and ST(i), FCOMPP.
            11 if n > 0 => vec![mem(rng), 0x46 | ((2 + rng.below(2) as u8) << 3), disp(rng)],
            12 if n > 1 => {
                if rng.below(2) == 0 {
                    vec![0xDE, 0xD9]
                } else {
                    vec![0xD8, 0xD0 | ((rng.below(2) as u8) << 3) | i(rng)]
                }
            }
            // FXCH, FST/FSTP ST(i).
            13 if n > 0 => {
                if rng.below(2) == 0 {
                    vec![0xD9, 0xC8 | i(rng)]
                } else {
                    vec![0xDD, 0xD0 | (rng.below(2) as u8) << 3 | i(rng)]
                }
            }
            // FCHS, FABS.
            14 if n > 0 => vec![0xD9, [0xE0, 0xE1][rng.below(2) as usize]],
            // FNSTSW AX and a use of C0, C2 and C3; or FNINIT.
            15 => {
                if rng.below(6) == 0 {
                    vec![0xDB, 0xE3]
                } else {
                    vec![0xDF, 0xE0, 0x25, 0x00, 0x45, 0x00, 0x00, 0x01, 0xC3]
                }
            }
            _ => continue,
        };
        *depth = match (out[0], out[1]) {
            (0xDB, 0xE3) => 0,
            (0xD9 | 0xDD, 0x46) | (0xD9, 0xC0..=0xC7 | 0xE8 | 0xEE) => n + 1,
            (0xD9 | 0xDD, 0x5E) | (0xD8 | 0xDC, 0x5E) | (0xDE, 0xC0..=0xFF)
                if out != [0xDE, 0xD9] =>
            {
                n - 1
            }
            (0xDE, 0xD9) => n - 2,
            (0xD8, 0xD8..=0xDF) | (0xDD, 0xD8..=0xDF) => n - 1,
            _ => n,
        };
        return out;
    }
}

/// Floats for the x87 programs' data: normal values of all sizes, zeros,
/// and a few infinities, NaNs and denormals.
fn random_float(rng: &mut Rng) -> f32 {
    match rng.below(16) {
        0 => 0.0,
        1 => -0.0,
        2 => [f32::INFINITY, f32::NAN, 1.0e-40, f32::MAX][rng.below(4) as usize],
        3 => f32::from_bits(rng.next() as u32),
        _ => {
            let m = (rng.below(2_000_000) as f32 - 1_000_000.0) / 1000.0;
            m * [1.0, 1.0e-20, 1.0e20, 0.5][rng.below(4) as usize]
        }
    }
}

#[test]
fn x87_programs_match_the_interpreter() {
    for seed in 1..=80u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut code = vec![0xDB, 0xE3]; // FNINIT
        // mov dword [DATA + 0x200], 25
        code.extend([0xC7, 0x05]);
        code.extend((DATA + 0x200).to_le_bytes());
        code.extend(25u32.to_le_bytes());
        let top = code.len();
        let mut depth = 0;
        for _ in 0..40 {
            code.extend(random_x87(&mut rng, &mut depth));
        }
        // Back to an empty stack for the next round.
        for _ in 0..depth {
            code.extend([0xDD, 0xD8]);
        }
        code.extend([0xFF, 0x0D]);
        code.extend((DATA + 0x200).to_le_bytes());
        let back = top as i64 - (code.len() as i64 + 6);
        code.extend([0x0F, 0x85]);
        code.extend((back as i32).to_le_bytes());
        code.push(0xF4);
        let setup = move |cpu: &mut Cpu, bus: &mut JitBus| {
            let mut rng = Rng(seed | 1);
            cpu.set_reg(reg::ESI, ESI);
            for word in bus.ram[DATA as usize..DATA as usize + 0x2000].chunks_exact_mut(4) {
                word.copy_from_slice(&random_float(&mut rng).to_bits().to_le_bytes());
            }
        };
        let mut pair = Pair::new(&[&code], setup);
        pair.loose_x87 = true;
        pair.run(1200, 5 + seed % 11);
    }
}

#[test]
fn leave_and_hint_nops_run_in_blocks() {
    let mut code = Vec::new();
    code.push(0x55); // push ebp
    code.extend([0x89, 0xE5]); // mov ebp, esp
    code.extend([0x83, 0xEC, 0x10]); // sub esp, 16
    code.extend([0x89, 0x4D, 0xFC]); // mov [ebp - 4], ecx
    code.extend([0x0F, 0x18, 0x06]); // prefetchnta [esi]
    code.extend([0x0F, 0x1F, 0x40, 0x00]); // nop dword [eax + 0]
    code.extend([0x03, 0x5D, 0xFC]); // add ebx, [ebp - 4]
    code.push(0xC9); // leave
    code.push(0x49); // dec ecx
    let back = -(code.len() as i32 + 2);
    code.extend([0x75, back as u8]); // jnz CODE
    code.push(0xF4);
    let mut pair = Pair::new(&[&code], |cpu, _| {
        cpu.set_reg(reg::ECX, 40);
        cpu.set_reg(reg::EBX, 0);
        cpu.set_reg(reg::EBP, 0x1234);
        cpu.set_reg(reg::ESI, ESI);
    });
    pair.run(1000, 1000);
    assert!(pair.jit.cpu.is_halted());
    assert_eq!(pair.jit.cpu.reg(reg::EBX), (1..=40).sum::<u32>());
    assert_eq!(pair.jit.cpu.reg(reg::EBP), 0x1234);
}

#[test]
fn mmx_moves_run_in_blocks() {
    let mut code = Vec::new();
    code.extend([0x0F, 0x6F, 0x06]); // movq mm0, [esi]
    code.extend([0x0F, 0x6F, 0x4E, 0x08]); // movq mm1, [esi + 8]
    code.extend([0x0F, 0x6F, 0xD1]); // movq mm2, mm1
    code.extend([0x0F, 0x7F, 0xC3]); // movq mm3, mm0 (the 7F form)
    code.extend([0x0F, 0xE7, 0x17]); // movntq [edi], mm2
    code.extend([0x0F, 0x7F, 0x5F, 0x08]); // movq [edi + 8], mm3
    code.extend([0x83, 0xC6, 0x10]); // add esi, 16
    code.extend([0x83, 0xC7, 0x10]); // add edi, 16
    code.push(0x49); // dec ecx
    let back = -(code.len() as i32 + 2);
    code.extend([0x75, back as u8]); // jnz CODE
    code.extend([0x0F, 0x77]); // emms
    code.extend([0xD9, 0xE8]); // fld1
    code.extend([0xD9, 0x1F]); // fstp dword [edi]
    code.push(0xF4);
    let mut pair = Pair::new(&[&code], |cpu, bus| {
        cpu.set_reg(reg::ECX, 12);
        cpu.set_reg(reg::ESI, DATA);
        cpu.set_reg(reg::EDI, DATA + 0x400);
        for (i, b) in bus.ram[DATA as usize..DATA as usize + 0x100].iter_mut().enumerate() {
            *b = (i * 7 + 3) as u8;
        }
    });
    pair.run(1000, 1000);
    assert!(pair.jit.cpu.is_halted());
    let d = DATA as usize;
    let ram = &pair.jit.bus.ram;
    assert_eq!(ram[d + 0x400..d + 0x408], ram[d + 8..d + 16]);
    assert_eq!(ram[d + 0x408..d + 0x410], ram[d..d + 8]);
}

#[test]
fn self_modifying_code_in_the_running_block() {
    // patch: mov eax, imm32 — its immediate is incremented each round by
    // the block itself, before it reaches it.
    let patch = CODE + 12;
    let mut code = Vec::new();
    code.extend([0xFE, 0x05]); // inc byte [patch + 1]
    code.extend((patch + 1).to_le_bytes());
    code.extend([0x90; 6]); // pad to `patch`
    assert_eq!(CODE + code.len() as u32, patch);
    code.extend([0xB8, 0x01, 0, 0, 0]); // patch: mov eax, 1
    code.extend([0x01, 0xC3]); // add ebx, eax
    code.extend([0x49]); // dec ecx
    let back = -(code.len() as i32 + 2);
    code.extend([0x75, back as u8]); // jnz CODE
    code.push(0xF4);
    let mut pair = Pair::new(&[&code], |cpu, _| {
        cpu.set_reg(reg::ECX, 50);
        cpu.set_reg(reg::EBX, 0);
    });
    pair.run(700, 700);
    assert!(pair.jit.cpu.is_halted());
    assert_eq!(pair.jit.cpu.reg(reg::EBX), (2..52).sum::<u32>());
}

#[test]
fn code_rewritten_by_the_interpreter_and_by_dma() {
    // A function at 0x3000 returning a constant, called, then rewritten by
    // REP MOVSB (interpreted) and called again, then rewritten by DMA and
    // called again.
    let func = 0x3000u32;
    let mut code = Vec::new();
    code.extend([0xE8]); // call func
    code.extend(func.wrapping_sub(CODE + 5).to_le_bytes());
    code.extend([0x01, 0xC3]); // add ebx, eax
    code.extend([0xF3, 0xA4]); // rep movsb (ESI → EDI = func, ECX bytes)
    let at = CODE + code.len() as u32;
    code.extend([0xE8]);
    code.extend(func.wrapping_sub(at + 5).to_le_bytes());
    code.extend([0x01, 0xC3]); // add ebx, eax
    code.extend([0xE6, DMA_PORT as u8]); // out DMA_PORT, al
    let at = CODE + code.len() as u32;
    code.extend([0xE8]);
    code.extend(func.wrapping_sub(at + 5).to_le_bytes());
    code.extend([0x01, 0xC3]); // add ebx, eax
    code.push(0xF4);
    let mut pair = Pair::new(&[&code], |cpu, bus| {
        let f1 = [0xB8, 1, 0, 0, 0, 0xC3]; // mov eax, 1; ret
        let f2 = [0xB8, 20, 0, 0, 0, 0xC3];
        bus.ram[func as usize..func as usize + 6].copy_from_slice(&f1);
        bus.ram[DATA as usize..DATA as usize + 6].copy_from_slice(&f2);
        cpu.set_reg(reg::ESI, DATA);
        cpu.set_reg(reg::EDI, func);
        cpu.set_reg(reg::ECX, 6);
        cpu.set_reg(reg::EBX, 0);
        bus.dma_addr = func + 1;
        bus.dma_data = vec![0x2C, 1, 0, 0]; // mov eax, 300
    });
    pair.run(100, 100);
    assert_eq!(pair.jit.cpu.reg(reg::EBX), 1 + 20 + 300);
}

/// Paging with an identity-mapped first 4 MiB through one page table, at
/// `0x10_0000` (directory) and `0x10_1000` (table).
fn paging(cpu: &mut Cpu, bus: &mut JitBus) {
    let (dir, table) = (0x10_0000u32, 0x10_1000u32);
    bus.ram[dir as usize..dir as usize + 4].copy_from_slice(&(table | 3).to_le_bytes());
    for i in 0..1024u32 {
        let a = (table + 4 * i) as usize;
        bus.ram[a..a + 4].copy_from_slice(&((i << 12) | 3).to_le_bytes());
    }
    // The device's page: directory entry 0x100 maps 4 MiB at MMIO (PSE).
    let e = (dir + 4 * (MMIO >> 22)) as usize;
    bus.ram[e..e + 4].copy_from_slice(&(MMIO | 0x83).to_le_bytes());
    cpu.set_cr3(dir);
    cpu.set_cr4(xbox_cpu::cr4::PSE);
    cpu.set_cr0(cpu.cr0() | cr0::PG);
}

/// Sets IDT gate `vector` to `offset`.
fn gate(bus: &mut JitBus, vector: u8, offset: u32) {
    let g = (u64::from(offset) & 0xFFFF)
        | (u64::from(common::sel::CODE32) << 16)
        | (0x8E << 40)
        | ((u64::from(offset) >> 16) << 48);
    let a = (IDT + 8 * u32::from(vector)) as usize;
    bus.ram[a..a + 8].copy_from_slice(&g.to_le_bytes());
}

#[test]
fn page_faults_in_the_middle_of_blocks() {
    // The loop stores to a page whose PTE is not present; the #PF handler
    // marks it present and returns, so the store runs again.
    let target = 0x20_0000u32;
    let pte = 0x10_1000 + 4 * (target >> 12);
    let handler = 0x5000u32;
    let mut code = Vec::new();
    code.extend([0x40]); // inc eax
    code.extend([0x89, 0x04, 0x8D]); // mov [ecx*4 + target], eax
    code.extend(target.to_le_bytes());
    code.extend([0x8B, 0x14, 0x8D]); // mov edx, [ecx*4 + target]
    code.extend(target.to_le_bytes());
    code.extend([0x01, 0xD3]); // add ebx, edx
    code.extend([0x81, 0xC1, 0x00, 0x04, 0, 0]); // add ecx, 0x400 (next page)
    code.extend([0x4F]); // dec edi
    let back = -(code.len() as i32 + 2);
    code.extend([0x75, back as u8]); // jnz CODE
    code.push(0xF4);
    // Handler: or dword [CR2's PTE], 1 — computed: mov eax, cr2; shr eax,
    // 10; and eax, ~3; or dword [eax + 0x10_1000], 1; add esp, 4 (the
    // error code); iretd. EAX is saved around it.
    let mut h = vec![0x50]; // push eax
    h.extend([0x0F, 0x20, 0xD0]); // mov eax, cr2
    h.extend([0xC1, 0xE8, 0x0A]); // shr eax, 10
    h.extend([0x83, 0xE0, 0xFC]); // and eax, ~3
    h.extend([0x83, 0x88]); // or dword [eax + 0x10_1000], 1
    h.extend(0x10_1000u32.to_le_bytes());
    h.push(0x01);
    h.push(0x58); // pop eax
    h.extend([0x83, 0xC4, 0x04]); // add esp, 4
    h.push(0xCF); // iretd
    let mut pair = Pair::new(&[&code], |cpu, bus| {
        paging(cpu, bus);
        // Eight pages from `target` not present.
        for i in 0..8 {
            let a = (pte + 4 * i) as usize;
            bus.ram[a..a + 4].copy_from_slice(&((target + (i << 12)) | 2).to_le_bytes());
        }
        bus.ram[handler as usize..handler as usize + h.len()].copy_from_slice(&h);
        gate(bus, 14, handler);
        cpu.set_reg(reg::EDI, 8);
        cpu.set_reg(reg::ECX, 0);
    });
    pair.run(400, 400);
    assert!(pair.jit.cpu.is_halted());
    assert_eq!(pair.jit.cpu.cr2(), target + 7 * 0x1000);
}

/// A loop whose `add eax, imm32` runs from one page into the next (at
/// 0x1FFD), with paging on; the program jumps to it.
fn crossing_loop() -> Vec<u8> {
    let start = 0x1FF6 - CODE as usize;
    let mut code = vec![0xE9]; // jmp start
    code.extend(((start - 5) as u32).to_le_bytes());
    code.resize(start, 0x90);
    code.extend([0x8B, 0x16]); // top: mov edx, [esi]
    code.extend([0x01, 0xD0]); // add eax, edx
    code.extend([0x43, 0x43]); // inc ebx; inc ebx
    code.extend([0x90]); // nop
    code.extend([0x05, 1, 2, 3, 4]); // add eax, 0x04030201 (across)
    code.extend([0x49]); // dec ecx
    code.extend([0x75, 0xF1]); // jnz top
    code.push(0xF4);
    code
}

#[test]
fn an_instruction_running_into_the_next_page_stays_in_its_block() {
    let code = crossing_loop();
    let mut pair = Pair::new(&[&code], |cpu, bus| {
        paging(cpu, bus);
        cpu.set_reg(reg::ECX, 200);
        cpu.set_reg(reg::ESI, DATA);
    });
    pair.run(2_000, 2_000);
    assert!(pair.jit.cpu.is_halted());
    let stats = pair.jit.cpu.jit_stats().unwrap();
    assert!(stats.instructions > 1_000, "the loop ran in blocks: {stats:?}");
    assert_eq!(stats.uncompiled, 0, "no stop at the instruction: {stats:?}");
}

#[test]
fn an_instruction_running_into_a_remapped_page_is_left_to_the_interpreter() {
    // Halfway, the page after the loop's first maps a copy whose immediate
    // differs: the block compiled for the old page must not run it.
    let code = crossing_loop();
    let mut pair = Pair::new(&[&code], |cpu, bus| {
        paging(cpu, bus);
        let (old, new) = (0x2000usize, 0x3_0000usize);
        bus.ram.copy_within(old..old + 0x1000, new);
        bus.ram[new + 1] = 9; // the immediate's last byte
        cpu.set_reg(reg::ECX, 200);
        cpu.set_reg(reg::ESI, DATA);
    });
    pair.run(600, 600);
    pair.both(|m| {
        let pte = 0x10_1000 + 4 * 2;
        m.bus.ram[pte..pte + 4].copy_from_slice(&(0x3_0000u32 | 3).to_le_bytes());
        // Flushes the TLB.
        m.cpu.set_cr3(m.cpu.cr3());
    });
    pair.run(1_400, 1_400);
    assert!(pair.jit.cpu.is_halted());
    // Each pass after the remap left the instruction to the interpreter.
    let stats = pair.jit.cpu.jit_stats().unwrap();
    assert!(stats.refused > 100, "{stats:?}");
}

#[test]
fn faults_through_exec_are_precise() {
    // DIV by zero (through EXEC) faults; the #DE handler sets EBX to 3 and
    // returns, so the division runs again.
    let handler = 0x5000u32;
    let mut code = Vec::new();
    code.extend([0x31, 0xD2]); // xor edx, edx
    code.extend([0xB8, 100, 0, 0, 0]); // mov eax, 100
    code.extend([0xF7, 0xF3]); // div ebx
    code.extend([0x01, 0xC6]); // add esi, eax
    code.push(0xF4);
    let h = [0xBB, 3, 0, 0, 0, 0xCF]; // mov ebx, 3; iretd
    let mut pair = Pair::new(&[&code], |cpu, bus| {
        bus.ram[handler as usize..handler as usize + h.len()].copy_from_slice(&h);
        gate(bus, 0, handler);
        cpu.set_reg(reg::EBX, 0);
        cpu.set_reg(reg::ESI, 0);
    });
    pair.run(20, 1);
    pair.run(20, 20);
    assert_eq!(pair.jit.cpu.reg(reg::ESI), 33);
}

#[test]
fn device_accesses_see_the_time_and_raise_interrupts() {
    // A loop reading the device's time and writing it back, then writing
    // the IRQ register; the interrupt handler counts in EDI. IF is set.
    let handler = 0x5000u32;
    let mut code = Vec::new();
    code.extend([0xA1]); // mov eax, [MMIO]
    code.extend(MMIO.to_le_bytes());
    code.extend([0x01, 0xC3]); // add ebx, eax
    code.extend([0x89, 0x1D]); // mov [MMIO + 4], ebx
    code.extend((MMIO + 4).to_le_bytes());
    code.extend([0xC7, 0x05]); // mov dword [IRQ], 0x40
    code.extend(IRQ.to_le_bytes());
    code.extend(0x40u32.to_le_bytes());
    code.extend([0x41, 0x41, 0x41]); // inc ecx ×3
    code.extend([0x49]); // dec ebp... (dec ecx)
    code.extend([0x4E]); // dec esi
    let back = -(code.len() as i32 + 2);
    code.extend([0x75, back as u8]); // jnz CODE
    code.push(0xF4);
    let h = [0x47, 0xCF]; // inc edi; iretd
    let mut pair = Pair::new(&[&code], |cpu, bus| {
        paging(cpu, bus);
        bus.ram[handler as usize..handler as usize + h.len()].copy_from_slice(&h);
        gate(bus, 0x40, handler);
        cpu.set_reg(reg::ESI, 20);
        cpu.set_eflags(cpu.eflags() | xbox_cpu::eflags::IF);
    });
    pair.run(600, 600);
    assert_eq!(pair.jit.cpu.reg(reg::EDI), 20);
    assert!(pair.jit.bus.log.len() > 40);
}

#[test]
fn interrupts_raised_from_outside_between_chunks() {
    let handler = 0x5000u32;
    let code = random_program(7, 50, 40);
    let h = [0x83, 0xC6, 0x00, 0xCF]; // add esi, 0; iretd (keeps flags via IRET)
    let mut pair = Pair::new(&[&code], |cpu, bus| {
        random_setup(7)(cpu, bus);
        bus.ram[handler as usize..handler as usize + h.len()].copy_from_slice(&h);
        gate(bus, 0x41, handler);
        cpu.set_eflags(cpu.eflags() | xbox_cpu::eflags::IF);
    });
    for round in 0..30 {
        pair.run(37 + round, 37 + round);
        pair.both(|m| m.bus.irq = Some(0x41));
    }
}

#[test]
fn blocks_wait_for_flat_segments() {
    // With DS based elsewhere, blocks do not run; EXEC never sees it
    // either: the interpreter does everything, the same way.
    let code = random_program(3, 30, 10);
    let mut pair = Pair::new(&[&code], |cpu, bus| {
        random_setup(3)(cpu, bus);
        let mut ds = Segment::flat_data(common::sel::DATA32);
        ds.base = 0x1000;
        cpu.set_segment(Seg::Ds, ds);
        cpu.set_reg(reg::ESI, ESI - 0x1000);
    });
    pair.run(500, 50);
    assert_eq!(pair.jit.cpu.jit_blocks(), 0);
    let _ = STACK;
}

#[test]
fn the_code_segment_limit_is_kept() {
    // CS ends at 0x1FFF, like the kernel's at 3 GiB: an indirect jump past
    // it raises #GP (from the block's instruction, through the
    // interpreter); the handler puts the target back inside and returns.
    let handler = 0x1800u32;
    let mut code = Vec::new();
    code.extend([0x40]); // inc eax
    code.extend([0xFF, 0xE3]); // jmp ebx
    let h = [0xBB, 0x00, 0x11, 0, 0, 0x83, 0xC4, 0x04, 0xCF]; // mov ebx, 0x1100; add esp, 4; iretd
    let target = [0x43, 0x43, 0xF4]; // inc ebx ×2; hlt
    let mut pair = Pair::new(&[&code], |cpu, bus| {
        bus.ram[handler as usize..handler as usize + h.len()].copy_from_slice(&h);
        bus.ram[0x1100..0x1103].copy_from_slice(&target);
        gate(bus, 13, handler);
        let mut cs = Segment::flat_code(common::sel::CODE32);
        cs.limit = 0x1FFF;
        cpu.set_segment(Seg::Cs, cs);
        cpu.set_reg(reg::EBX, 0x3000);
    });
    pair.run(30, 30);
    // The #GP returns to the jump, which now goes to 0x1100.
    assert!(pair.jit.cpu.is_halted());
    assert_eq!(pair.jit.cpu.reg(reg::EBX), 0x1102);
}

#[test]
fn code_is_compiled_on_its_third_visit() {
    let code: &[u8] = &[
        0xB8, 1, 0, 0, 0, // mov eax, 1
        0xBB, 2, 0, 0, 0, // mov ebx, 2
        0xB9, 10, 0, 0, 0, // mov ecx, 10
        0x01, 0xD8, // top: add eax, ebx
        0x49, // dec ecx
        0x75, 0xFB, // jnz top
        0xF4, // hlt
    ];
    let mut pair = Pair::new(&[code], |_, _| {});
    pair.run(40, 40);
    assert!(pair.jit.cpu.is_halted());
    assert_eq!(pair.jit.cpu.reg(reg::EAX), 21);
    // The straight code before the loop and the HLT after it ran once, in
    // the interpreter, and so did the loop's first two iterations: the
    // other seven ran in its block.
    let stats = pair.jit.cpu.jit_stats().unwrap();
    assert_eq!(stats.compiled, 1, "{stats:?}");
    assert_eq!(stats.instructions, 7 * 3, "{stats:?}");
}

/// One machine with the JIT and spin skipping on.
fn skipping(program: &[&[u8]], setup: impl Fn(&mut Cpu, &mut JitBus)) -> Machine {
    let (mut cpu, bus) = pm(program);
    let mut bus = JitBus::new(bus.ram);
    setup(&mut cpu, &mut bus);
    cpu.set_jit(true);
    Machine { cpu, bus }
}

#[test]
fn a_loop_polling_a_device_skips_ahead_a_little_at_a_time() {
    // Wait for the device's status to say ready (at cycle 200 000), then
    // read its time.
    let mut code = vec![0xA1]; // mov eax, [MMIO + 8]
    code.extend((MMIO + 8).to_le_bytes());
    code.extend([0x85, 0xC0]); // test eax, eax
    code.extend([0x74, 0xF7]); // jz back
    code.push(0xA1); // mov eax, [MMIO]
    code.extend(MMIO.to_le_bytes());
    code.push(0xF4);
    let mut m = skipping(&[&code], |_, bus| bus.ready_at = 200_000);
    m.run(1_000_000);
    assert!(m.cpu.is_halted());
    let seen = m.cpu.reg(reg::EAX);
    assert!((200_000..200_000 + 2048 + 16).contains(&seen), "read the time {seen} at the end");
    let stats = m.cpu.jit_stats().unwrap();
    assert!(stats.skipped > 150_000, "{stats:?}");
    assert!(stats.instructions < 2_000, "few iterations ran: {stats:?}");
}

#[test]
fn an_idle_loop_waits_for_the_interrupt_in_one_skip() {
    // sti; wait for the flag the interrupt handler sets; hlt.
    let handler = 0x5000u32;
    let mut code = vec![0xFB, 0x90]; // sti; nop
    let top = code.len();
    code.extend([0x83, 0x3D]); // cmp dword [DATA], 0
    code.extend(DATA.to_le_bytes());
    code.push(0);
    let back = top as i32 - (code.len() as i32 + 2);
    code.extend([0x74, back as u8]); // je top
    code.push(0xF4);
    let mut h = vec![0xC7, 0x05]; // mov dword [DATA], 1
    h.extend(DATA.to_le_bytes());
    h.extend(1u32.to_le_bytes());
    h.push(0xCF); // iretd
    let mut m = skipping(&[&code], |_, bus| {
        bus.ram[handler as usize..handler as usize + h.len()].copy_from_slice(&h);
        gate(bus, 0x42, handler);
    });
    // Up to the "event": the loop spins, then skips the rest at once.
    m.run(100_000);
    assert!(!m.cpu.is_halted());
    let stats = m.cpu.jit_stats().unwrap();
    assert!(stats.skipped > 90_000 && stats.instructions < 100, "{stats:?}");
    m.bus.irq = Some(0x42);
    m.run(1_000);
    assert!(m.cpu.is_halted(), "the interrupt ended the wait");
    assert_eq!(m.bus.ram[DATA as usize], 1);
}

#[test]
fn string_instructions_run_in_blocks() {
    // A copy of 10 000 dwords (REP MOVSD: three slices), a REP STOSB of 7,
    // a single MOVSW and STOSD, then the same backwards; repeated.
    let mut code = vec![0xFC]; // cld
    let top = code.len();
    code.extend([0xBE]); // mov esi, DATA
    code.extend(DATA.to_le_bytes());
    code.extend([0xBF]); // mov edi, DATA + 0x10000
    code.extend((DATA + 0x10000).to_le_bytes());
    code.extend([0xB9, 0x10, 0x27, 0, 0]); // mov ecx, 10000
    code.extend([0xF3, 0xA5]); // rep movsd
    code.extend([0xB9, 7, 0, 0, 0]); // mov ecx, 7
    code.extend([0xB0, 0x5A]); // mov al, 0x5A
    code.extend([0xF3, 0xAA]); // rep stosb
    code.extend([0x66, 0xA5]); // movsw
    code.extend([0xAB]); // stosd
    code.extend([0xFD]); // std
    code.extend([0xA5, 0xAA]); // movsd; stosb
    code.extend([0xFC]); // cld
    code.extend([0x4D]); // dec ebp
    let back = top as i32 - (code.len() as i32 + 2);
    code.extend([0x75, back as u8]); // jnz top
    code.push(0xF4);
    let mut pair = Pair::new(&[&code], |cpu, bus| {
        for i in 0..40_000u32 {
            bus.ram[(DATA + i) as usize] = (i * 7) as u8;
        }
        cpu.set_reg(reg::EBP, 4);
    });
    pair.run(200, 37);
    pair.run(4_000, 1_000);
    assert!(pair.jit.cpu.is_halted());
    let stats = pair.jit.cpu.jit_stats().unwrap();
    assert!(stats.uncompiled < 10, "string instructions stay in blocks: {stats:?}");
}
