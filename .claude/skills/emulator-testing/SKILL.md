---
name: emulator-testing
description: How to test emulator components in this repo — synthetic XBE and XDVDFS images built in code, x86 encodings from LLVM through scripts/x86-encode.py, the CPU test helpers, our own flash test images, and what edge cases to cover. Use when adding tests for x86 instructions, file formats or any device, or when debugging a failing test.
---

# Testing the emulator

## Commands

```sh
cargo test --workspace                    # everything
cargo test -p xbox-xbe --test image       # one integration test file
cargo test -p xbox-disc tree              # tests whose name contains "tree"
```

## File formats: synthetic images built in code

`crates/xbe/tests/image.rs` and `crates/disc/tests/image.rs` build their
inputs with small builders (`XbeBuilder`, `DiscBuilder`). Never commit or
embed a real XBE, disc, Microsoft key or logo bitmap. Cover:

- XBE: each XOR key kind (retail, debug, Chihiro) is detected; a header
  pointer outside the headers or a section outside the file is an error,
  not a panic; truncated files at every boundary; UTF-16 titles with and
  without a terminator; the kernel thunk table read through a section.
- XDVDFS: every partition offset is found; the binary tree is walked in
  full (left and right subtrees, nested directories, empty directories,
  `0xFFFF` padding); offsets pointing outside a directory table and
  cycles are errors; files read back byte-exact.

## x86 encodings come from LLVM — never hand-encode

Install LLVM (`winget install LLVM.LLVM`, or the distro's `llvm`
package). The Windows release has no `llvm-mc`, so
`scripts/x86-encode.py` assembles with clang and slices the object's
bytes at per-line labels (Intel syntax; `$` is the line's own address):

```sh
scripts/x86-encode.py 'add eax, dword ptr [ebx + 4*ecx + 8]' 'jne $-2'
scripts/x86-encode.py --code16 'mov ax, word ptr [bx+si+4]'   # real mode
scripts/x86-encode.py --expand crates/cpu/tests/alu.rs        # fill in markers
```

Write a test program with one marker per line, `ENC("asm"),` (or
`ENC16("asm"),` for real mode), then run `--expand` on the file: each
marker becomes the bytes with the assembly as a trailing comment,
`&[0x03, 0x44, 0x8b, 0x08], // add eax, dword ptr [ebx + 4*ecx + 8]`.
Far jumps are `ljmp sel, offset`. Count instruction lengths from the
expanded bytes, not from memory: LLVM adds `66` to `mov es, ax`, for one.

## CPU tests (`crates/cpu/tests/`)

| File | Covers |
|---|---|
| `common/mod.rs` | `TestBus` (4 MiB RAM, port values and write log, `irq`), `real`/`pm` setups (GDT with flat and 16-bit segments, IDT, `set_gate`, `set_vector`), `run`, `pm_exec`/`real_exec` (run until EIP leaves the program) |
| `alu.rs` | ADD…CMP, INC/DEC, NEG, MUL/IMUL/DIV/IDIV and #DE, BCD, sign extensions |
| `shift.rs` | shifts and rotates: CF/OF, counts 0, 1, masked, RCL/RCR, SHLD/SHRD |
| `control.rs` | Jcc, LOOP, CALL/RET, ENTER/LEAVE, INT/IRET (IDT and IVT), faults with error codes, #UD, single step, triple fault, unimplemented stops |
| `memory.rs` | 16/32-bit addressing, overrides, the stack, string ops and REP, XCHG/CMPXCHG/XADD/CMPXCHG8B, bit ops, CMOV, flags transfers, far pointers |
| `system.rs` | reset, real→protected switch, limits and null selectors, paging (4 KiB/4 MiB, A/D, #PF, WP, TLB/INVLPG), CR moves, SGDT/LIDT, CPUID, MSRs/TSC, ports, HLT and INTR, STI shadow, LOCK, privilege |

- Preload registers instead of long setup programs; `pm`/`real` clear EDX
  (which holds the CPU signature after reset).
- Name tests after the behaviour, not the opcode.
- Handlers for faults go at `0x3000` with `bus.set_gate(vector, 0x3000,
  false)`; check the pushed EIP and error code below `STACK`.

## Edge cases to always cover

- Every flag after each arithmetic op at 8, 16 and 32 bits (OF, CF, AF,
  SF, ZF, PF), including results that wrap.
- Shift counts masked to 5 bits; a count of 0 leaves flags alone; OF only
  defined for count 1.
- DIV/IDIV: #DE on zero and on quotient overflow (including
  `-2^31 / -1`).
- Prefix combinations: `66`+`67`, segment overrides on string sources
  only, `REP` with ECX = 0, `LOCK` on a non-lockable instruction (#UD).
- Faults leave the registers and memory unchanged (restartable), with the
  right error code and CR2 for #PF, including a page fault on the second
  page of a crossing access.
- Real-mode segment wrap at 64 KiB; the A20 line (always enabled on the
  Xbox, but check).

## Machine-level tests

Whole-console behaviour (the reset vector, PCI, SMBus, timers, IRQs) is
covered by flash images we build ourselves in `tools/testflash/` (assembly
and C, built with clang and ld.lld) that start at `0xFFFF_FFF0` like the
MCPX ROM. The images go in `tests/flash/`. Test XBEs come from nxdk
sources in `tools/testxbe/` and go in `tests/xbe/`. Never commit
Microsoft software.
