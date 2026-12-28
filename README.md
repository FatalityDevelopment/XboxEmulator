<p align="center">
  <a href="https://github.com/FatalityDevelopment/CodeDesignerStudio"><img src="https://raw.githubusercontent.com/FatalityDevelopment/CodeDesignerStudio/main/docs/images/welcome.webp" alt="Code Designer Studio, the workbench that runs and debugs XboxEmulator" width="900"></a>
</p>

<h1 align="center">XboxEmulator</h1>

<p align="center">
  An original Xbox emulator written in Rust.
</p>

<p align="center">
  <a href="#status">Status</a> ·
  <a href="#building">Building</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#code-designer-studio">Code Designer Studio</a> ·
  <a href="docs/roadmap.md">Roadmap</a>
</p>

*[Code Designer Studio](https://github.com/FatalityDevelopment/CodeDesignerStudio), the workbench that runs and debugs this emulator.*

> **Early.** The console boots its own BIOS and draws, but it is far from full speed and voices are not played yet.

## Status

| Part | State |
|---|---|
| CPU (Pentium III) | An interpreter as the reference, a recompiler to x86-64 (`--jit`), and the PC's own CPU through Windows Hypervisor Platform where it is available: integer, x87, MMX, SSE, paging, exceptions and interrupts |
| NV2A graphics | The push buffer, fixed-function and programmable vertices, register combiners, texture shaders, fog, anti-aliasing. Drawn on the GPU through Vulkan, or in software |
| System | PCI, interrupt controllers, timers, SMBus and its devices, EEPROM, hard disk and DVD drive |
| USB | Both controllers and the gamepad |
| Sound | The audio processor's registers and commands; voices and the DSPs are not played yet |
| Files | Executables (XBE) and disc images (XISO and full redumps), read and made |
| Tools | Save states, a debug server, an MCP server for AI assistants, a disassembler, and the Code Designer Script compiler |
| Not there yet | Network, and browsing hard disk images |

[docs/roadmap.md](docs/roadmap.md) has the details, and [docs/architecture.md](docs/architecture.md) how the crates map
onto the hardware.

## Building

You need [Rust](https://rustup.rs), a current stable version.

```sh
cargo build --release
cargo test --workspace
```

## Usage

You need the flash BIOS, and usually the MCPX boot ROM, EEPROM and hard disk, dumped from your own console.

```sh
xbox run --flash bios.bin --mcpx mcpx.bin --eeprom eeprom.bin --hdd disk.img --dvd game.iso --window
xbox run --flash bios.bin --ms 500 --screenshot out.png    # without a window, for half a second
xbox info game.iso --files                                 # what is on a disc
xbox mkiso <folder> game.iso                               # a disc image from a game's files
xbox disasm default.xbe
xbox bench --jit                                           # CPU speed, in MIPS
```

- In the window, F1 saves the whole machine, F3 loads it, and Escape quits.
- `--hdd` opens the disk read-only; `--hdd-writable` lets the console write to it.
- `--renderer software|vulkan|auto` chooses how the picture is drawn, and `--hv` / `--no-hv` whether the PC's CPU runs the
  console's code.
- `xbox help` prints every command and option.

(`cargo run --release -p xbox -- <args>` during development.)

## Code Designer Studio

[Code Designer Studio](https://github.com/FatalityDevelopment/CodeDesignerStudio) is the window for this emulator: the game,
its code, memory, registers, breakpoints and cheats in one workbench. It starts the emulator by itself and drives it over
the Console Debug Protocol (gRPC), which it serves only when asked:

```sh
xbox run --flash bios.bin --dvd game.iso --debug-server 0 --port-file port.json
```

`xbox mcp --port-file port.json` gives an AI assistant the same debugger as MCP tools. `tests/flash/demo.bin`, our own
flash image, draws something without a BIOS. See [docs/codedesigner-plugin.md](docs/codedesigner-plugin.md).

## Legal

No firmware, BIOS, kernel or game is included or needed for the tests. Dumps come from your own console, and are never part
of this repository.

## Licence

GPL-3.0-or-later, see [LICENSE](LICENSE).
