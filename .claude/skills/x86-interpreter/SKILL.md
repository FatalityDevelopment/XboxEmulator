---
name: x86-interpreter
description: How to add, fix or review x86 instructions in crates/cpu (Pentium III: i686 integer, x87, MMX, SSE) — prefixes and decode, ModRM/SIB, operand and address sizes, lazy flags, segmentation and paging, exceptions, what the Pentium III does not have, tests from llvm-mc. Use for any change under crates/cpu/src.
---

# Working on the x86 interpreter

`crates/cpu` does not exist yet; this is the design it follows. Update the
file table when it lands.

## Where things live (planned)

| File | Contents |
|---|---|
| `crates/cpu/src/cpu.rs` | `Cpu` state (GPRs, EIP, EFLAGS, segment registers with their descriptor caches, CR0–CR4, DR0–DR7, MSRs, TSC), `step`/`run`, exception and interrupt entry |
| `crates/cpu/src/bus.rs` | the `Bus` trait: physical memory reads/writes by size, I/O port in/out, the pending-interrupt line and acknowledge |
| `crates/cpu/src/flags.rs` | lazy flags: the last result, operands and operation; flags are computed only when read |
| `crates/cpu/src/decode/` | prefixes, the one- and two-byte opcode maps, ModRM/SIB effective addresses |
| `crates/cpu/src/ops/` | handlers by class: `alu`, `shift`, `muldiv`, `string`, `control`, `system`, `x87`, `mmx`, `sse` |
| `crates/cpu/src/mmu.rs` | segmentation checks, two-level paging, PSE 4 MiB pages, a software TLB, page faults |
| `crates/cpu/src/disasm/` | Intel-syntax disassembly; its decode mirrors the interpreter's |

## Execution model

- EIP points at the next instruction between steps. A handler that faults
  must leave every register as it was before the instruction (faults are
  restartable); write results only after the last access that can fault.
- Prefixes: operand size `66`, address size `67`, segment overrides,
  `LOCK`, `REP`/`REPNE`; repeated prefixes are legal, the last segment
  override wins, total length is capped at 15 bytes (#GP beyond).
- Default sizes come from the code segment's D bit (16-bit in real mode).
  The kernel and games run flat 32-bit protected mode; the MCPX ROM and
  flash start in real mode. Support both from the start.
- Effective addresses wrap at 16 or 32 bits by the address size; segment
  limits and rights are checked in protected mode (#GP, #SS).
- Flags are lazy: arithmetic records the operation and operands; `pushf`,
  `jcc`, `setcc`, `cmovcc`, `adc`/`sbb` and interrupts materialise only
  what they need. Logical ops clear OF/CF; AF is undefined for them but
  match the Pentium III where a test shows it.
- I/O goes through the bus's port functions. IOPL and the I/O bitmap only
  matter in user mode (the Xbox runs everything in ring 0, but check).
- Interrupts are taken between instructions when IF is set, after the
  one-instruction shadow of `sti` and `mov ss`/`pop ss`.

## What the Pentium III has (CPUID family 6, model 8)

| Has | Does not have |
|---|---|
| CMOV, FCMOV/FCOMI, CMPXCHG8B, RDTSC, RDMSR/WRMSR, SYSENTER/SYSEXIT, FXSAVE/FXRSTOR, MMX, SSE (incl. PREFETCHh, SFENCE, MASKMOVQ, PSHUFW…), PSE, PAE, PGE, PAT, MTRRs, MCE | SSE2 and later (PAUSE decodes as REP NOP, which is fine), LFENCE/MFENCE, CLFLUSH, long mode, NX, x2APIC; no local APIC in use on the Xbox |

An instruction the Pentium III lacks raises #UD, as on hardware.

## Exceptions vs. errors

- Guest-visible faults are exceptions: #DE, #DB, #BP, #UD, #NM, #DF, #TS,
  #NP, #SS, #GP, #PF (CR2 and the error code), #MF, #XM. Never `panic!` or
  silently ignore an instruction.
- There is no "unimplemented" path in the finished interpreter: every
  encoding executes or raises #UD. While it is being built, an
  unimplemented opcode is a typed host error (`CpuError::Unimplemented`)
  that stops the run with its address and bytes, so gaps are found fast.

## Adding an instruction — checklist

1. Find its row in the Intel SDM volume 2 opcode tables (one-byte,
   `0F xx`, `0F 38`/`0F 3A` do not exist on the P3) and its class.
2. Semantics: SDM pseudocode → xboxdevwiki/xemu notes for anything the
   Xbox kernel relies on. Note any deliberate divergence in a doc comment.
3. Handler: `op_<mnemonic>` in the matching `ops/` module, a `///` naming
   the instruction and its flag behaviour. Operand-size variants share one
   generic handler where they can.
4. Tests (see `emulator-testing`): encode with llvm-mc
   (`-triple=i686`, Intel syntax), cover 8/16/32-bit forms, every flag,
   memory and register operands, and faults.
5. Disassembler: decode it the same way and compare with llvm-mc.
6. `cargo fmt && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`.
7. Hot path? Measure (see `performance`).

## Known hard parts (plan for them)

- Self-modifying code and decoded-instruction caches: invalidate on writes
  to cached pages (the kernel decompresses and patches code).
- x87 precision: 80-bit extended values; Rust has no `f80`, so implement a
  soft-float extended type for the few places precision is visible
  (FSAVE/FRSTOR, FLD/FSTP m80) and keep `f64` fast paths only where proven
  equivalent.
- SSE MXCSR rounding and denormals-are-zero, which games do set.
- RDTSC at 733.33 MHz scheduler time.
