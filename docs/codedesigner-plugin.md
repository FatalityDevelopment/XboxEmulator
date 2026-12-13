# Code Designer Studio integration

## Using it

Code Designer Studio (`../CodeDesignerStudio`) has an Xbox pack
(`packs/xbox/console.json`) that starts this emulator as
`xbox run --flash … [--mcpx …] [--eeprom …] [--hdd …] [--dvd game.iso]
--debug-server 0 --port-file …` and connects to it:

1. Build the emulator: `cargo build --release -p xbox`.
2. In Studio, Consoles → Xbox → Use Existing… and pick
   `target/release/xbox.exe`.
3. Settings → Xbox: the Flash BIOS and, for a retail or modded flash, the
   MCPX Boot ROM (`mcpx_1.0.bin`): the console starts in it, and it
   decrypts and runs the flash. EEPROM, Hard Disk (a raw image, or xemu's
   qcow2, read-only: the console's writes stay in memory) and RAM are
   optional. A retail kernel checks the EEPROM's signature and stops
   with a fast red LED on a blank one, so use your console's
   `eeprom.bin` (we cannot make a valid one: it is signed with
   Microsoft's key). `tests/flash/demo.bin` (our own,
   built by `tools/testflash/build.py`) needs no MCPX ROM or BIOS: it sets
   up a 640×480 display and draws a moving pattern.
4. Run and Debug → Start Emulator… → "XboxEmulator: files from Settings"
   (or a workspace: its own files, else the settings'). The Game tab
   shows the TV picture (the `Frames` stream), and
   Run and Debug pauses, steps, sets breakpoints in the Disassembly margin,
   and shows registers and memory.

Also served: every register Studio can show (the general, segment with
bases, control and debug registers, the x87 stack and its words, MMX,
XMM and MXCSR); disassembly from any memory space (`ram` and `physical`
too) or of given bytes, with instructions before the address for
scrolling up; code search (text or regular expression, and branch
targets); value searches over the game's memory (the CPU's linear
space from 0x10000; a whole-space range narrows to it), pointer chains
and snapshots with diffs and history; cheats in `xbox-raw` (CodeBreaker's
raw layout on linear addresses: writes, increments, slides, copies,
pointer writes, bitwise and conditions), run once a frame; the kernel's
threads (state, wait reason, entry, stack) and call stacks (the EBP
chain, else a scan for return addresses); the assembler (Intel syntax, the
integer, x87 and SSE1 instructions, checked against LLVM's encodings).

Breakpoints take conditions (C-like expressions over registers and
memory: `eax == 3 && u32[esi + 0x10] > 0`); watchpoints (read, write or
both, on linear ranges) pause after the instruction that made the
access, with its address, value and PC, and run the console
instruction by instruction while armed. Step out runs to the caller's
return address. Log points (either kind) send a message with
`{expression}` placeholders filled in and keep running.

Analysis of the program in memory (made when first asked, kept until
another program loads): Modules (the game's XBE with its sections, the
kernel), Symbols (the kernel's exports from its export directory, named
by ordinal; the game's imports, `__imp_Name` at their thunk slots; its
sections and entry point; the functions a code index finds, `sub_…`),
call stacks with function names, and comment hints in disassembly
(branch targets and absolute operands by name and value, the operands
at EIP worked out from the registers). Trace records instructions run
(with coverage) or memory accesses to ranges, without pausing.

Not served yet (Studio greys them out or reports UNIMPLEMENTED):
audio,
storage, symbols and modules.

## The plan

Code Designer Studio drives every emulator through the Console Debug
Protocol (`consoledbg.v1`), an opt-in gRPC server the emulator only starts
when asked. Ps2Emulator and NdsEmulator both speak it; this emulator will
too, with the Xbox described in the protocol's generic terms.

### In this repository

1. **`crates/debug`** — the debugger engine, no networking: pause, resume,
   step (into, over, out), run to, frame advance; breakpoints (execute,
   with conditions and hit counts, by virtual or physical address) and
   watchpoints (read/write ranges); memory access without side effects;
   registers; disassembly; value searches, pointer chains, snapshots. It
   costs nothing when no debugger is attached: the CPU loop checks one
   flag, as in the sister projects.
2. **`proto/consoledbg/v1`** — a copy of the console-debug-protocol
   repository's files (change them there first, then copy). The Xbox's
   description:
   - CPU: one, `x86` (Pentium III).
   - Address spaces: `VIRTUAL` (as the CPU sees memory, through the
     current page tables), `PHYSICAL`, `RAM`, `FLASH`, `MCPX_ROM`,
     `EEPROM`, `NV2A` (registers), `PRAMIN`, `APU`.
   - Registers: EAX…EDI, EIP, EFLAGS (as flags), segment registers with
     their bases and limits, CR0/CR2/CR3/CR4, DR0–DR7, x87 ST0–ST7 with
     the control/status/tag words, MM0–MM7, XMM0–XMM7, MXCSR.
   - Media: the scanned-out frame (PCRTC), audio from the APU.
   - Input: the four gamepad ports.
   - Files: the disc's XDVDFS tree (`xbox-disc`), the XBE's sections
     (`xbox-xbe`), later FATX partitions.
   - Symbols: kernel exports by ordinal, XBE section names, the XDK
     library versions from the XBE (for library signature matching).
3. **`crates/debug-server`** — tonic/prost server, loopback by default.
4. **`crates/mcp`** — `xbox mcp`, so an assistant can drive the debugger too.

### In Code Designer Studio

A new feature folder, `web/src/contrib/xbox/` (plus a host route in
`server/src/emulators/` to install and start the emulator), that only uses
the `platform/` registries, as the rules there require: run and debug
views, memory editors per address space, an x86 disassembly editor, the
screen with gamepad input, and an XBE/disc browser.

### Order

1. x86 interpreter, disassembler, system crate, LLE boot to our test
   images (the emulator has to run code before there is anything to debug).
2. `xbox-debug` and the protocol server (session, execution, points,
   memory, registers, disassembly).
3. The Studio feature on top.
4. Screens, input, searches, patches, symbols, the MCP server.
