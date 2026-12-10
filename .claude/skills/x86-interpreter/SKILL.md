---
name: x86-interpreter
description: How to add, fix or review x86 instructions in crates/cpu (Pentium III: i686 integer, x87, MMX, SSE) — prefixes and decode, ModRM/SIB, operand and address sizes, lazy flags, restartable faults, segmentation and paging, exceptions, what the Pentium III does not have, tests from LLVM encodings. Use for any change under crates/cpu/src.
---

# Working on the x86 interpreter

## Where things live

| File | Contents |
|---|---|
| `crates/cpu/src/cpu.rs` | `Cpu` state (GPRs, EIP, flags, segment caches, CR0–CR4, DR0–DR7, GDTR/IDTR/LDTR/TR, MSRs, TLB), `reset`, `step`/`run`, the fault snapshot, `Event` kinds |
| `crates/cpu/src/bus.rs` | the `Bus` trait: physical reads/writes (unaligned allowed, never crossing a page), port I/O, `intr`/`acknowledge_interrupt` |
| `crates/cpu/src/decode.rs` | `Size`, `Prefixes`, `Operand`, `ModRm`; fetch (CS limit, 15-byte cap), 16- and 32-bit effective addresses, register access by size |
| `crates/cpu/src/flags.rs` | lazy EFLAGS: `add`/`adc`/`sub`/`sbb` keep operands, `result` stores CF/OF/AF, `set_arith` stores all six; `cond(cc)` |
| `crates/cpu/src/alu.rs` | the ALU ops, INC/DEC/NEG, shifts and rotates, SHLD/SHRD, MUL/IMUL/DIV/IDIV, BSF/BSR, BCD adjusts |
| `crates/cpu/src/mmu.rs` | segment checks (`linear`), `read`/`write` through a segment, linear access (page-crossing split), the page walk with A/D bits, the TLB, push/pop |
| `crates/cpu/src/icache.rs` | the decoded-instruction cache: `decode_op` turns the common integer instructions into a `Decoded` (operation, size, reg, the r/m addressing `Form`, immediate, prefixes) and `run_decoded` is their **only** implementation; entries keyed by physical address keep the bytes and are used only while RAM still holds them (`Bus::code`) |
| `crates/cpu/src/ops/mod.rs` | prefix loop (`execute`: tries `decode_op` before the maps), LOCK validation, the one-byte opcode map, group 5's far forms, far pointers, ENTER |
| `crates/cpu/src/ops/two.rs` | the `0F xx` map, BT family |
| `crates/cpu/src/string.rs` | MOVS/CMPS/STOS/LODS/SCAS/INS/OUTS and REP |
| `crates/cpu/src/system.rs` | descriptor loads, segment loads, far JMP/CALL/RET, IRET, EFLAGS masks, MOV CR/DR, groups 6 and 7, CPUID, RDTSC, RDMSR/WRMSR, IN/OUT |
| `crates/cpu/src/exception.rs` | `vector` numbers, IVT and IDT delivery, double and triple faults |
| `crates/cpu/src/cpuid.rs`, `msr.rs` | what CPUID reports; the MSRs the Pentium III has |
| `crates/cpu/src/x87/mod.rs` | the FPU state (`Fpu`: physical registers, TOP, tags, CW/SW, last-instruction pointers) and D8–DF: memory and register forms, exceptions and #MF, FSTENV/FSAVE images, BCD |
| `crates/cpu/src/simd/mod.rs` | the SSE register file and MXCSR, MMX/SSE dispatch and availability checks (#UD/#NM, 66/F2 = SSE2 = #UD), 64/128-bit operands and alignment, SIMD exceptions (#XM), FXSAVE/FXRSTOR, LDMXCSR/STMXCSR/SFENCE |
| `crates/cpu/src/simd/mmx.rs` | MMX and the SSE integer additions on MMX registers; MMn aliases the x87 significands (`Fpu::mm`, `mmx_enter`, `emms`) |
| `crates/cpu/src/simd/sse.rs` | SSE single precision: moves, shuffles, arithmetic (`lane` derives the MXCSR flags from an f64 result), compares, conversions |
| `crates/cpu/src/disasm.rs` | `disassemble(bytes, address, code32)`: a standalone decoder printing llvm-objdump's Intel syntax; `(bad)` for what the P3 lacks |
| `crates/cpu/src/x87/f80.rs` | `F80`, the 80-bit format: exact conversions, compares, rounding to integers, FSCALE/FXTRACT |

## Execution model

- `step` snapshots EIP, ESP and EFLAGS, runs `execute`, and on a fault
  restores them and delivers the exception. Other registers: **write them
  only after the instruction's last access that can fault** (read operands,
  write memory, then set registers). Memory writes that cross a page
  translate both pages first.
- Handlers return `error::Result`: `Fault::Exception(vector, code)` for the
  guest, `Fault::Unimplemented(what)` for gaps. Helpers: `gp(code)`,
  `ud()`, `fault(vector, code)`, `unimplemented(what)`.
- Prefixes resolve against CS.D into `self.p` (`opsize32`, `addr32`, `seg`,
  `rep`, `lock`); `self.osize()` is the operand size. Use `self.addr_mask()`
  for address-size wrap.
- Flags are lazy. Arithmetic goes through `alu(op, size, a, b)` (op =
  ALU encoding 0–7); logic through `logic`; anything that sets only some
  flags uses `set_cf`/`set_zf` or computes `flags.arith()` and calls
  `set_arith`. Never compute EFLAGS eagerly in a hot handler.
- Near branches go through `jump`/`jump_relative` (operand-size mask and
  CS limit). Far transfers through `far_jump`/`far_call`/`far_return`/`iret`.
- REP loops run up to a budget per step, then rewind EIP so the next step
  resumes (an interrupt can arrive between steps).
- Interrupts are taken in `step` when IF is set, there is no STI/MOV SS
  shadow, and `bus.intr()`. HLT sets `halted`; `run` returns early while
  halted with nothing to wake it.
- Software interrupts (INT n, INT3, INTO) deliver inside the instruction
  (`software_interrupt`, gate DPL checked); a fault during delivery is
  reported at the INT instruction.

## What the Pentium III has (CPUID family 6, model 8)

| Has | Does not have |
|---|---|
| CMOV, FCMOV/FCOMI, CMPXCHG8B, RDTSC, RDMSR/WRMSR, SYSENTER/SYSEXIT, FXSAVE/FXRSTOR, MMX, SSE (incl. PREFETCHh, SFENCE, MASKMOVQ, PSHUFW…), PSE, PAE, PGE, PAT, MTRRs, MCE, multi-byte NOP (`0F 1F`) | SSE2 and later (PAUSE decodes as REP NOP), LFENCE/MFENCE, CLFLUSH, long mode, NX; no local APIC in use on the Xbox |

An instruction the Pentium III lacks raises #UD, as on hardware.

## Not implemented yet (each stops with `CpuError::Unimplemented`)

- Nothing in the instruction set the Xbox runs: x87, MMX and SSE are all
  implemented. The x87's arithmetic runs in f64 (53-bit significands, no
  precision flag) and its FERR#/IRQ 13 path is not wired. SSE arithmetic
  rounds to nearest whatever MXCSR.RC says (conversions honour it);
  RCPPS/RSQRTPS are exact rather than the hardware's 12-bit estimates.
- Transfers between privilege levels (interrupts into an inner ring, RETF/
  IRET to an outer one), call gates, task gates and switches, virtual-8086
  mode, SYSENTER/SYSEXIT, LAR/LSL/VERR/VERW, RDPMC, PAE paging.
- Debug-register breakpoints are stored, not acted on (TF single-step
  works). The I/O permission bitmap is not consulted.
- Cycle timing: one cycle per instruction.

## Adding an instruction — checklist

1. Find its row in the Intel SDM volume 2 opcode tables (one-byte or
   `0F xx`; `0F 38`/`0F 3A` do not exist on the P3) and the handler module.
2. Semantics: SDM pseudocode; note any deliberate divergence (undefined
   flags, P6 quirks) in a doc comment.
3. Handler: in the opcode map or as an `alu.rs`/`system.rs` method, with a
   `///` naming the instruction and its flags. Operand sizes share one
   handler via `Size`.
4. Tests (see `emulator-testing`): write `ENC("asm")` markers and run
   `scripts/x86-encode.py --expand <file>`; cover each size, flags, memory
   and register operands, faults and restartability.
5. Disassembler: decode it the same way in `disasm.rs` (LLVM's spelling:
   signed byte immediates, `retf`, `lgdtd`, size-less far pointers...),
   add it to the corpus in `scripts/disasm-roundtrip.py` if no test uses
   it, and run the script: it must report 0 mismatched.
6. `cargo fmt && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`.
7. Hot path? Measure with `xbox bench` (see `performance`).

## Known hard parts (plan for them)

- Speed: instruction bytes come through the fetch window (`FetchWindow`
  in `cpu.rs`: one page's mapping, re-checked once per step), and the
  common integer instructions through the decoded-instruction cache.
  Moving an instruction into the cache means: decode it in `decode_op`,
  run it in `run_decoded`, delete its arm from the opcode map (one
  implementation), and cover it with a test that runs it repeatedly.
  Next: the rest of the integer set, then a JIT.
- Self-modifying code: the kernel decompresses and patches code; any decode
  cache must see writes.
- x87 precision: values are stored exactly as `F80`; arithmetic and
  transcendentals go through f64. A soft-float 64-bit-significand core
  would make results bit-exact where a game depends on it.
- The reversed x87 register forms: in `DC`/`DE`, reg 4/5 and 6/7 are
  FSUBR/FSUB and FDIVR/FDIV (the opposite of `D8`).
- SSE: MXCSR rounding for arithmetic and the exact RCPPS/RSQRTPS tables,
  if a game turns out to depend on them. The Pentium III has no DAZ
  (writing it raises #GP).
