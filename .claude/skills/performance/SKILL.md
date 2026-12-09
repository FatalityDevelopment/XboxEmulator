---
name: performance
description: Performance rules and measurement workflow for this Xbox emulator — hot-path coding rules, the benchmark, profiling and how to report results. Use whenever changing the CPU step loop, decode, instruction handlers, address translation, bus dispatch, memory access, the scheduler, the push buffer or anything that runs per instruction, per memory access, per vertex or per pixel.
---

# Performance

Full speed means 733 million CPU cycles per second of an out-of-order
Pentium III (roughly 500–700 million x86 instructions per second in heavy
scenes), plus the NV2A drawing 640×480 or more at 30–60 frames, on
mid-range hardware. An interpreter alone will not reach that; the plan is a
fast interpreter as the reference, then a JIT (owner's `unsafe` approval
needed) and a GPU backend. Correctness comes first, but performance is a
first-class requirement, not a later phase: design every interface so a
JIT and a GPU renderer can sit behind it.

## Hot paths

| Path | Where |
|---|---|
| Fetch/decode/execute | `crates/cpu/src/cpu.rs` (`step`), `decode.rs`, `ops/`, `alu.rs` |
| Address translation | `crates/cpu/src/mmu.rs`: `translate` and the software TLB |
| Bus dispatch | the physical map in `crates/system` — planned |
| Push buffer and PGRAPH | `crates/gpu` — planned |

## Rules for hot paths

- No heap allocation, `String` formatting, `Rc`/`RefCell`, locks or
  `dyn Trait` per instruction, per access, per vertex or per pixel. Use
  generics (`B: Bus`).
- Check the most common case first: RAM before MMIO. Split dispatch into an
  `#[inline(always)]` fast path for RAM and an `#[inline(never)]` slow path
  for everything else; new devices only touch the slow path.
- Translation: a direct-mapped software TLB keyed by page number, holding
  a RAM offset (or "MMIO") per entry, flushed on CR3 writes and INVLPG.
  Memory accesses that hit it never walk page tables.
- Cache decoded instructions per physical page (invalidated on writes to
  that page) rather than re-decoding prefixes and ModRM every step.
- Lazy flags: never compute EFLAGS per arithmetic instruction.
- Logging of unknown MMIO and ports goes through a `#[cold]` function.
- Per-instruction device work is forbidden: devices are driven by the
  scheduler and evaluated lazily (the PIT and ACPI timer compute their
  counters from the scheduler time when read). The step loop checks one
  deadline and one "interrupt pending" flag.
- Don't trade away readability for unmeasured gains. Every "optimization"
  needs numbers.

## Measuring

`xbox bench [--millions N]` runs a fixed x86 loop (ALU, SIB loads and
stores, CMOV, a taken branch) in flat protected mode on a plain RAM bus and
prints MIPS. Baseline with the first interpreter: 31–36 MIPS on the
owner's machine; the decoded-instruction cache is the first planned
improvement.

Workflow for a hot-path change, once `scripts/bench-ab.sh` exists (copy
NdsEmulator's: deterministic host-instruction counts with cachegrind, plus
wall clock best of N interleaved runs):

1. Gate on the deterministic instruction count; an increase > 1% needs a
   justification.
2. Also report wall clock, knowing code placement alone moves it ±15%.
3. Put both numbers in the commit message.
4. If it regresses, check inlining first (`nm -C --size-sort target/release/xbox`).

## Profiling

`perf record -g target/release/xbox ...` then `perf report`, or
`valgrind --tool=callgrind`; on Windows, Windows Performance Recorder or
`samply`. Build with the release profile (it keeps `debug = 1` for
symbols).
