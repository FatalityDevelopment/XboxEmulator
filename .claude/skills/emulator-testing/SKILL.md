---
name: emulator-testing
description: How to test emulator components in this repo — synthetic XBE and XDVDFS images built in code, getting x86 opcodes from llvm-mc, CPU test helpers, our own flash test images, and what edge cases to cover. Use when adding tests for x86 instructions, file formats or any device, or when debugging a failing test.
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

## x86 opcodes come from llvm-mc — never hand-encode

Install LLVM (`winget install LLVM.LLVM`, or the distro's `llvm` package).

```sh
echo 'add eax, dword ptr [ebx + 4*ecx + 8]' | llvm-mc -triple=i686 -x86-asm-syntax=intel -show-encoding
echo 'add ax, bx' | llvm-mc -triple=i686 -x86-asm-syntax=intel -show-encoding   # 66 prefix
echo 'mov ax, bx' | llvm-mc -triple=i386-unknown-unknown-code16 -x86-asm-syntax=intel -show-encoding   # real mode
```

`-triple=i686` assembles for 32-bit protected mode; the `-code16` triple
gives 16-bit (real mode) encodings, where `66` selects 32-bit operands. Write the bytes in the test with the
assembly as a trailing comment:
`&[0x03, 0x44, 0x8b, 0x08], // add eax, dword ptr [ebx + 4*ecx + 8]`.

## CPU tests (planned layout, `crates/cpu/tests/`)

| File | Covers |
|---|---|
| `common/mod.rs` | `TestBus` (flat RAM, port log), `setup`, `run` |
| `alu.rs` | ADD…CMP, INC/DEC, NEG, flags per size |
| `shift.rs` | SHL/SHR/SAR/ROL/ROR/RCL/RCR/SHLD/SHRD, counts 0, 1, masked |
| `control.rs` | JMP/CALL/RET near and far, Jcc, LOOP, INT/IRET |
| `string.rs` | MOVS/STOS/LODS/SCAS/CMPS with REP, DF, address size |
| `system.rs` | mode switches, descriptor loads, paging, faults |
| `x87.rs`, `mmx.rs`, `sse.rs` | the FPU and SIMD units |

- Preload registers instead of long setup programs.
- Name tests after the behaviour, not the opcode.
- Run each test in 32-bit protected mode, and in real mode where the
  instruction is used there.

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
