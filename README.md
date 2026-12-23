# XboxEmulator

An original Xbox emulator written in Rust.

## Status

Early: the workspace, its rules and tooling are in place, Xbox
executables and disc images can be read, and the x86 CPU runs integer code
in real and protected mode with paging, and the console boots from the
reset vector with its memory map, PCI, interrupt controllers and timer. See
[docs/roadmap.md](docs/roadmap.md) for what is done and what is next, and
[docs/architecture.md](docs/architecture.md) for how the crates map onto the
hardware.

| Component | State |
|---|---|
| XBE | Image header, certificate, sections, library versions, entry point and kernel thunk (retail, debug and Chihiro keys), kernel imports |
| Disc images | XDVDFS on XISO and full redump images (XGD1–3): volume, directory trees, file reads |
| x86 CPU | Real and protected mode, segmentation, paging (4 KiB and 4 MiB pages, software TLB), exceptions and interrupts, every integer instruction, CR/DR/MSR/CPUID/RDTSC, the x87 FPU (exact 80-bit storage, f64 arithmetic), MMX and SSE with MXCSR exceptions and FXSAVE; about 35 MIPS (`xbox bench`) |
| Disassembler | The whole Pentium III set in llvm-objdump's Intel syntax, checked against it (`scripts/disasm-roundtrip.py`); `xbox disasm` |
| System | RAM, NV2A aperture, flash, the MCPX ROM overlay (hidden through the LPC bridge), PCI configuration with BAR sizing, 8259 PICs, 8254 PIT, ACPI timer, CMOS, POST codes, SMBus with the SMC, EEPROM, video encoder and thermometer, IDE with the hard disk (PIO, bus-master DMA, security lock) and the ATAPI DVD drive (XISO and redump images); `xbox run` |
| NV2A | Chip ID, interrupts (IRQ 3), PTIMER and its alarm, vblank at 60 Hz, PRAMIN, the display mode from the CRTC, PNG screenshots (`xbox run --screenshot`), PFIFO (push buffer with jumps and calls, RAMHT object binding, handle translation), Kelvin's surface clear and a first software renderer (vertex input by every path, fixed-function transform, perspective-correct Gouraud triangles, culling, depth/stencil/alpha tests, blending, write masks, Z16 and Z24S8, textures: swizzled, linear, DXT1/3/5 and palette formats, address modes, nearest and bilinear; vertex programs: the MAC/ILU microcode, 136 slots, 192 constants, relative addressing; register combiners: 8 general stages and the final combiner; mipmaps with nearest-level and trilinear filtering, fog, points and lines; the fixed-function pipeline's lights, skinning and coordinate generation; anti-aliased surfaces) |
| Everything else | Planned |

## Building

Requires a stable Rust toolchain (1.85+).

```sh
cargo build --release
cargo test --workspace
```

## Usage

```sh
xbox info <default.xbe>            # print an XBE's headers, sections and libraries
xbox info <game.iso> [--files]     # print a disc's volume (and every file) and its default.xbe
xbox run --flash <flash.bin> [--mcpx <mcpx.bin>] [--eeprom <eeprom.bin>] [--hdd <disk.img|disk.qcow2>] [--dvd <game.iso>] [--ram 64|128] [--ms N] [--screenshot out.png]
             [--debug-server [ADDR:]PORT [--port-file p.json] [--paused]]   # under a debug server
                                   # boot headless from the reset vector, print the CPU state
xbox disasm <default.xbe | file.bin> [--base A] [--start A] [--count N] [--16]
                                   # disassemble from the entry point (or a raw binary)
xbox bench [--millions N]          # CPU speed: a fixed loop, in MIPS
```

(`cargo run --release -p xbox -- <args>` during development.)

## Code Designer Studio

`xbox run --debug-server PORT` runs the console under an opt-in gRPC debug
server speaking the Console Debug Protocol, the protocol Code Designer
Studio drives every emulator with (as Ps2Emulator and NdsEmulator do):
pause, step, run-to, frame advance, execute breakpoints, memory, registers,
disassembly and screenshots. `--port-file` writes the port as JSON for a
debugger that launched it; `--paused` waits at the reset vector. Code
Designer Studio's Xbox pack launches it this way and shows the TV picture;
`tests/flash/demo.bin`, our own flash image, draws something without a
BIOS (see the doc below). The same
debugger will be served as MCP tools for AI assistants. See
[docs/codedesigner-plugin.md](docs/codedesigner-plugin.md).

## Legal

No firmware, BIOS, kernel or game is included or needed for the tests.
Booting real software will need dumps of the MCPX boot ROM, flash BIOS,
EEPROM and hard disk from your own console; they are never part of this
repository.

## Licence

GPL-3.0-or-later, see [LICENSE](LICENSE).
