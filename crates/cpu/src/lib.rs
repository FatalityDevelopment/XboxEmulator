//! The Xbox's CPU: an Intel Pentium III (Coppermine), an i686 with MMX and
//! SSE, run by an interpreter.
//!
//! The interpreter covers real mode and 32-bit protected mode with
//! segmentation, two-level paging (4 KiB and PSE 4 MiB pages) behind a
//! software TLB, exceptions and interrupts through the IVT or IDT, port
//! I/O, the system instructions the kernel uses (control and debug
//! registers, descriptor tables, MSRs, CPUID, RDTSC) and the whole integer
//! instruction set. The Xbox runs everything in ring 0, so transfers
//! between privilege levels, task switches and virtual-8086 mode stop the
//! run with [`CpuError::Unimplemented`]; so do x87, MMX and SSE
//! instructions until they land.
//!
//! The CPU reaches memory and ports through a [`Bus`]. Faults are
//! restartable: an instruction that faults leaves EIP, ESP and EFLAGS as
//! they were before it, and writes its other registers only after its last
//! access that can fault.
//!
//! A JIT (`Cpu::set_jit`, off by default) compiles blocks of the common
//! instructions to host code through `xbox-jit`, with the same results as
//! the interpreter, which stays the reference (see `docs/jit.md`).
//!
//! Reference: Intel 64 and IA-32 Architectures Software Developer's Manual
//! (volume 2 for instructions, volume 3 for system programming).

mod alu;
mod arch;
pub mod asm;
mod bus;
mod cpu;
mod cpuid;
mod decode;
mod disasm;
mod error;
mod exception;
mod flags;
mod icache;
mod jit;
mod mmu;
mod msr;
mod ops;
mod segment;
mod simd;
mod string;
mod system;
mod x87;

pub use arch::{Arch, X87};
pub use asm::{AsmError, Listing, assemble, assemble_lines};
pub use bus::Bus;
pub use cpu::{Cpu, cr0, cr4, reg};
pub use disasm::{Disassembly, disassemble};
pub use error::CpuError;
pub use exception::vector;
pub use flags::eflags;
pub use jit::JitStats;
pub use segment::{DescriptorTable, Seg, Segment, access};
