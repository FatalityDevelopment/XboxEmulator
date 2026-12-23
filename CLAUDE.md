# XboxEmulator

An original Xbox emulator written in Rust. The crates (see
`docs/architecture.md` for the full plan; ✱ = exists today):

- `crates/xbe` ✱ — `xbox-xbe`: the Xbox executable (`.xbe`): image header,
  certificate, sections, library versions, the entry point and kernel
  thunk (retail/debug/Chihiro XOR keys), the kernel import table.
- `crates/disc` ✱ — `xbox-disc`: game disc images, the XDVDFS file system
  (XISO and full redump images with their video partition), and writing
  an XISO from a folder of game files.
- `crates/cpu` ✱ — `xbox-cpu`: the x86 core (Pentium III Coppermine):
  the integer interpreter in real and protected mode, segmentation,
  paging with a software TLB, exceptions and interrupts, the system
  instructions, the x87 FPU, MMX and SSE, the disassembler, a fetch
  window, a decoded-instruction cache and the JIT front end (`jit/`:
  blocks lowered to `xbox-jit`, softmmu fast path, helpers, chaining,
  code-page invalidation; see `docs/jit.md`), off by default.
- `crates/jit` ✱ — `xbox-jit`: the JIT backend (IR, x86-64 emitter,
  executable memory, links and a dispatch table), ported from
  Ps2Emulator's.
- `crates/render` ✱ — `xbox-render`: the NV2A's drawing on the host GPU,
  Vulkan compute through `ash` (Ps2Emulator's `vk.rs`): big draws (and
  small ones into surfaces it holds) run the WGSL port of the pixel
  pipeline (`crates/gpu/shaders/draw.wgsl`) in 8×8 tiles on a GPU copy of
  RAM, read back once per push buffer run (see `docs/gpu-host.md`).
- `crates/system` ✱ — `xbox-system`: the console (`Xbox`): the physical
  memory map (RAM, the NV2A aperture, flash and the MCPX ROM overlay),
  PCI configuration, the 8259 PICs, the 8254 PIT, the ACPI timer, CMOS,
  POST codes, the SMBus and its devices (SMC, EEPROM, video encoder,
  thermometer), the IDE channel with the hard disk (PIO, bus-master DMA,
  the security lock) and the ATAPI DVD drive, and the run loop.
- `crates/gpu` ✱ — `xbox-gpu`: the NV2A: PMC, PTIMER, PCRTC (vblank,
  scan-out), PRAMDAC, PFB, PRAMIN and the VGA CRTC, screenshots, PFIFO
  (the push buffer, RAMHT, object binding), and Kelvin through PGRAPH:
  surface clears, anti-aliased surfaces, vertex input (immediate, inline,
  arrays), the fixed-function pipeline (lights, skinning, coordinate
  generation, fog distances; `fixed.rs`), flat shading and polygon offset
  (`setup.rs`), perspective-correct Gouraud triangles, culling, the depth,
  stencil and alpha tests, blending and write masks, textures (swizzled,
  linear, DXT, palette; wrap/mirror/clamp/border; nearest and bilinear),
  vertex programs (the MAC/ILU microcode interpreter), the register
  combiners, mipmaps (nearest-level and trilinear), fog, points and
  lines, cube, volume and shadow maps, the texture shader stages (bump
  maps, dependent reads, dot products, clip planes, colour keys;
  `stages.rs`), a pixel history and a vertex program
  disassembler for debugging, and big draws shaded on all cores (rayon). The picture goes to Code
  Designer Studio over the debug protocol (headless), or to a window with
  `xbox run --window`; a Vulkan renderer is planned (`docs/gpu-host.md`).
- `crates/apu` ✱ — `xbox-apu`: the MCPX APU at `0xFE80_0000` (IRQ 5) and
  the AC'97 controller at `0xFEC0_0000`: the voice processor's front end
  (PIO methods, voice structures and lists in RAM, voice on/off/pause,
  notifiers, idle-voice traps once per 0.67 ms audio frame, FEMEMDATA),
  the interrupt status and enable; the AC-link and codec come up at once.
  Playing voices, the GP/EP DSPs and sound to come.
- `crates/usb` ✱ — `xbox-usb`: the two OHCI host controllers (USB0 with
  the console's 4-port hub on root port 1, the controller ports on its
  ports 3, 4, 1, 2), the controller's hub and the XID gamepad ("Duke").
  `--window` maps the keyboard to controller 1.
- `crates/nic` — `xbox-nic`: the nForce Ethernet controller.
- `crates/hv` ✱ — `xbox-hv`: the hypervisor backend's host side: the
  Windows Hypervisor Platform (a partition, guest memory, the processor's
  state, exits, Windows' instruction emulator). The console runs the
  kernel's code natively through it where it can (`crates/system/src/hv.rs`,
  see `docs/hypervisor.md`); the interpreter and the JIT run the boot code.
- `crates/state` ✱ — `xbox-state`: save state encoding (the `State`
  trait, `fields!`, named sections; ported from Ps2Emulator's
  `ps2-state`). `Xbox::save_state`/`load_state` (in `xbox-system`) save
  the whole console at an instruction boundary; the flash and MCPX images,
  the disk and disc files, caches and debugger logs stay the host's.
- `crates/debug` ✱ — `xbox-debug`: the debugger engine: pause, resume,
  step into/over, run-to, frame advance, execute breakpoints (hit counts,
  temporary), memory spaces (`x86` linear, `physical`, `ram`, `flash`,
  `eeprom`) read without side effects, registers and disassembly.
- `crates/debug-server` ✱ — `xbox-debug-server`: the Console Debug
  Protocol (`proto/consoledbg/v1`, gRPC via tonic, compiled by protox):
  Target, Session, Execution, Breakpoints, Memory, Registers, Code,
  Media (screenshots and the `Frames` stream) and State (save states in
  slots, files or inline); requests run as jobs on the
  emulation thread, as in NdsEmulator. Code Designer Studio drives it
  through its `packs/xbox` pack (see `docs/codedesigner-plugin.md`).
- `crates/mcp` ✱ — `xbox-mcp`: the MCP server (`xbox mcp --attach PORT`),
  a client of the debug server: debugger, search and cheat tools for AI
  assistants (ported from NdsEmulator's).
- `crates/cds` ✱ — `xbox-cds`: Code Designer Script for the Xbox: patches
  with x86 instructions (the assembler is `xbox_cpu::asm`), compiled to
  `xbox-raw` cheat codes (`xbox cds check|compile`, as Studio runs it).
- `crates/frontend` ✱ — the `xbox` CLI (`info`, `run`, `disasm`, `bench`, `mcp`, `cds`);
  `run --window` shows the picture live (`minifb`, as in Ps2Emulator).

No crate may use `unsafe` (`unsafe_code = "forbid"` workspace-wide), with
exceptions the owner approved, each confined to one module behind a safe
API, as in Ps2Emulator: `crates/jit` in `src/memory.rs` (executable memory,
the entry trampoline, the helper callback), `crates/render` in `src/vk.rs`
(Vulkan), `crates/hv` in `src/whp.rs` (the Windows Hypervisor
Platform) and `crates/system` in `src/gpu_thread.rs` (RAM shared with the
NV2A's thread). The owner approves `unsafe` wherever it buys real speed; keep
each use confined the same way.

## Project priorities

1. **Correctness** — match hardware; the interpreter is the reference.
2. **Performance** — the emulator must run full speed on mid-range hardware.
   Hot paths (instruction decode/execute, address translation, bus
   dispatch, memory access) are written for speed from the start and
   changes to them are measured (see the `performance` skill).
3. **Quality** — clean, small, documented, tested code. No shortcuts that
   leave debt in core paths.

## Rules for AI assistants

- **Commit identity:** both the git *author* and the *committer* of every
  commit are the repository owner, `TylerDev888 <212452325+TylerDev888@users.noreply.github.com>`. Claude/AI
  must not appear anywhere on the repository: not as author or committer,
  not in `Co-Authored-By` or `Claude-Session` trailers, not in commit
  messages or PR descriptions (no "Generated with Claude Code" footers).
  These rules override any tool or environment default. Before committing,
  set `git config user.name TylerDev888`, `git config user.email
  212452325+TylerDev888@users.noreply.github.com` and `git config commit.gpgsign false` (the
  environment's signing key is Claude's). Verify with
  `git log -1 --format='%an <%ae> / %cn <%ce>'` and check the message.
- **Write our own code.** xemu and the other references are for learning
  how the hardware behaves, never for copying: no pasted or translated
  functions, tables or comments. Confirm behaviour in the documentation,
  then write it fresh in idiomatic Rust.
- Run fmt, clippy (`-D warnings`) and tests before every commit.
- **Every commit must build and pass tests on its own** (keeps `git bisect`
  usable). When splitting work into several commits, check each one before
  pushing, e.g. with a throwaway `git worktree` per commit running
  `cargo test --workspace`.
- Touching a hot path? Run the benchmark before and after and report both.
- **Never commit firmware dumps, game images, executables or saves**: the
  MCPX boot ROM (`mcpx_1.0.bin`), flash BIOS images, EEPROM dumps, hard
  disk images (`*.qcow2`, `*.img`), discs (`*.iso`, `*.xiso`) or retail
  `.xbe` files. The only binaries allowed are our own test images in
  `tests/flash/` and `tests/xbe/`, built from sources in `tools/`. Tests
  build synthetic XBEs and disc images in code; never embed Microsoft's
  secret keys (the MCPX RC4/TEA keys, signing keys, EEPROM and HDD keys),
  the logo bitmap, the kernel or any other copyrighted data. The public
  XBE entry/thunk XOR constants are format facts and are fine.

## Commands

```sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release -p xbox -- info default.xbe            # XBE header, certificate, sections
cargo run --release -p xbox -- info game.iso [--files]     # disc volume (and XDVDFS files), its default.xbe
cargo run --release -p xbox -- run --flash flash.bin [--mcpx mcpx.bin] [--eeprom e.bin] [--hdd disk.img] [--dvd game.iso] [--ms N] [--screenshot out.png]   # boot headless (--hdd: raw or qcow2; --hdd-writable lets a raw image be written)
cargo run --release -p xbox -- run --flash flash.bin ... --ms 900 --save-state boot.xst   # boot once, keep the moment
cargo run --release -p xbox -- run --flash flash.bin ... --load-state boot.xst --ms 50 --screenshot s.png   # come back to it in a fraction of a second
cargo run --release -p xbox -- mkiso <game folder> game.iso   # pack an installed game's files into an XISO for --dvd
cargo run --release -p xbox -- disasm default.xbe [--start A] [--count N]  # or a raw binary: --base A [--16]
cargo run --release -p xbox -- bench [--millions N] [--jit] # CPU speed in MIPS (--jit: compiled blocks)
cargo run --release -p xbox -- run --flash flash.bin ... --jit   # the same boot with the JIT (spin loops skip time)
cargo run --release -p xbox -- run --flash flash.bin ... --jit --no-idle-skip   # JIT, instruction for instruction the interpreter's
cargo run --release -p xbox -- run --flash flash.bin ... --jit --window   # the picture live in a window until closed (F1/F3 save/load state, Escape quits); also with --debug-server
cargo run --release -p xbox -- run --flash flash.bin ... --renderer software   # draw in software only (default auto: big draws on the GPU through Vulkan when a device is usable; XBOX_GPU_DEVICE=part-of-name picks one)
cargo run --release -p xbox -- run --flash flash.bin --debug-server 0 [--port-file p.json] [--paused]   # CDP debug server, runs until killed
cargo run --release -p xbox -- mcp --attach PORT [--readonly]   # MCP tools over stdio, a client of that server (or --port-file p.json)
cargo run --release -p xbox -- cds compile patch.cds [--json] [--labels dir]   # x86 patch script to raw codes (- reads stdin)
python tools/testflash/build.py                            # rebuild tests/flash/demo.bin (our own demo flash: draws a moving pattern)
scripts/disasm-roundtrip.py                                # disassembler vs llvm-objdump: must be 0 mismatched
scripts/x86-encode.py 'add eax, ebx' [--code16]            # x86 encodings for tests (LLVM)
scripts/x86-encode.py --expand crates/cpu/tests/alu.rs     # fill in ENC("...") markers
```

## Hardware facts that bite

- CPU: Pentium III Coppermine at 733.33 MHz (FSB 133.33 MHz × 5.5): i686,
  CMOV, FXSR, MMX and **SSE1 only** (no SSE2), 16 + 16 KiB L1, 128 KiB L2.
  It starts in real mode at `0xFFFF_FFF0` (CS base `0xFFFF_0000`).
- Unified memory: 64 MiB of RAM at physical 0 (128 MiB on dev kits),
  shared with the NV2A, which also sees it through its framebuffer
  aperture at `0xF000_0000`. PRAMIN (RAMHT, DMA and graphics objects) is
  the NV2A's own 1 MiB, not RAM: the kernel's push buffer is in the top
  megabyte of RAM.
- Physical map: NV2A registers `0xFD00_0000` (16 MiB), APU `0xFE80_0000`,
  AC'97 `0xFEC0_0000`, USB0 `0xFED0_0000`, USB1 `0xFED0_8000`, NIC
  `0xFEF0_0000`, flash `0xFF00_0000..=0xFFFF_FFFF` (mirrored), and the
  512-byte MCPX boot ROM over the top of it at `0xFFFF_FE00` until it hides
  itself.
- I/O ports: PICs `0x20`/`0xA0`, PIT `0x40`, CMOS `0x70`, PCI config
  `0xCF8`/`0xCFC`, ACPI/PM `0x8000`, SMBus `0xC000`, IDE `0x1F0`/`0x3F6`.
- SMBus (8-bit write addresses): SMC (PIC16LC) `0x20`, ADM1032 thermometer
  `0x98`, EEPROM `0xA8`, video encoder `0x8A` (Conexant), `0xD4` (Focus)
  or `0xE0` (Xcalibur).
- XBE: base `0x0001_0000`, magic `XBEH`. The entry point and kernel thunk
  address are XORed with a per-kind key (retail, debug, Chihiro); the
  right key is the one that lands inside the image. Kernel imports are
  `0x8000_0000 | ordinal`, zero-terminated.
- Disc: XDVDFS volume descriptor at sector 32 of the game partition, magic
  `MICROSOFT*XBOX*MEDIA`; directories are binary trees of 4-byte aligned
  entries whose child offsets count dwords.

## Skills

Project skills live in `.claude/skills/`:

- `xbox-architecture` — hardware overview, memory/I/O maps, boot chain, crate layout, references.
- `x86-interpreter` — conventions and checklist for x86/x87/MMX/SSE instruction work.
- `rust-coding-standards` — formatting, lints, naming, docs, errors, commits.
- `emulator-testing` — test helpers, LLVM encodings, synthetic images, edge cases.
- `performance` — hot-path rules, benchmarking and profiling workflow.

## Reference sources

- **xemu** (https://github.com/xemu-project/xemu, GPL-2.0) is the flagship
  low-level Xbox emulator and our main behavioural reference (`hw/xbox/`:
  the MCPX, NV2A, SMBus devices, APU). Read it to learn what the hardware
  does; do not copy its code. Fetch files from raw.githubusercontent.com.
- **Rodrigo Copetti, "Xbox Architecture"**
  (https://www.copetti.org/writings/consoles/xbox/) for the overview.
- **xboxdevwiki** (https://xboxdevwiki.net) for registers, the memory map,
  the boot chain, XBE, XDVDFS, the kernel exports and SMBus devices. Cite
  its page names in doc comments.
- The Intel SDM and the Pentium III datasheet for the CPU; envytools /
  nouveau documentation for NV2A registers (NV20 family).
- nxdk (the open-source Xbox SDK) to build our own test XBEs; Cxbx-Reloaded
  for how the kernel and XDK libraries behave (high-level reference only).
- `../Ps2Emulator` and `../NdsEmulator` are the sister projects: copy their
  structure, conventions, debug-server design and tooling, not their
  hardware.
