# Architecture

How the emulator's crates map onto the original Xbox. The layout copies
Ps2Emulator's and NdsEmulator's (one crate per hardware unit, the system
crate wiring them together, the debugger as an opt-in server). Behaviour
follows xboxdevwiki, the Intel SDM and envytools, with xemu (the flagship
low-level Xbox emulator) as the closest reference: read, never copied.

## The hardware

| Unit | Role |
|---|---|
| Pentium III (Coppermine, 733.33 MHz, i686 + MMX + SSE) | The only CPU: kernel and game, in flat 32-bit protected mode with paging |
| 64 MiB DDR RAM | Unified: CPU, NV2A and MCPX all use it |
| NV2A (233 MHz) | Northbridge (memory controller, AGP-like link) and NV20-class GPU: PFIFO reads push buffers, PGRAPH draws, PCRTC/PRAMDAC scan out |
| Video encoder | Conexant / Focus / Xcalibur on SMBus, sets the output mode |
| MCPX | Southbridge: secret boot ROM, LPC flash, PICs, PIT, ACPI, SMBus, IDE, USB, Ethernet, APU (voice processor + GP/EP DSPs), AC'97 |
| SMC (PIC16LC) | Power, reset, LEDs, fan, tray, AV pack detection |
| EEPROM (256 bytes) | Keys, serial, MAC, region and user settings |
| Hard disk (8 GB, FATX) | Locked; holds the dashboard, saves and caches |
| DVD drive | XGD discs with an XDVDFS game partition; authentication via the drive's security sectors |

## Crates

✱ = exists today; the rest is the plan, in the order it is likely to land.

| Crate | Package | Contents |
|---|---|---|
| `xbe` ✱ | `xbox-xbe` | XBE header, certificate, sections, library versions, entry point and kernel thunk decoding, kernel import ordinals |
| `disc` ✱ | `xbox-disc` | XDVDFS on XISO and redump images: volume descriptor, directory trees, file reads |
| `cpu` ✱ | `xbox-cpu` | `Cpu`: the x86 interpreter (integer, x87, MMX, SSE), segmentation, paging and its TLB, exceptions and interrupts, the `Bus` trait, the disassembler |
| `system` ✱ | `xbox-system` | `Xbox`: the physical map and port space, PCI configuration, flash and the MCPX ROM overlay, PICs, PIT, CMOS, ACPI timer, SMBus with the SMC, EEPROM, thermometer and video encoder, IDE (hard disk, DVD), the scheduler, LLE boot |
| `gpu` ✱ | `xbox-gpu` | NV2A: PMC, PBUS, PTIMER, PFB, PFIFO and the push buffer, PGRAPH (fixed-function and programmable vertex, register combiners, textures, surfaces), PCRTC/PRAMDAC; a software renderer first |
| `apu` ✱ | `xbox-apu` | APU voice processor, GP/EP DSP (Motorola 56300-family), AC'97 |
| `usb` | `xbox-usb` | Two OHCI controllers, hubs, the XID gamepad |
| `nic` | `xbox-nic` | The nForce MAC and PHY; later a user-mode network backend as in Ps2Emulator |
| `fatx` | `xbox-fatx` | The hard disk's FATX partitions (formatting a fresh disk, browsing saves) |
| `debug` ✱ | `xbox-debug` | The debugger engine: execution control, breakpoints, watchpoints, memory by physical and virtual address, registers, disassembly |
| `debug-server` ✱ | `xbox-debug-server` | The opt-in gRPC server speaking the Console Debug Protocol (`proto/consoledbg/v1`) |
| `mcp` | `xbox-mcp` | The emulator MCP server (`xbox mcp`), a client of the debug server |
| `frontend` ✱ | `xbox` | The CLI: `xbox info`, `xbox run` (headless screenshots, `--debug-server`), `disasm`, `bench`; the window later |

Dependencies point down the table: `system` uses `cpu`, `gpu`, `apu`,
`usb`, `nic`, `disc`; `debug` uses `system`; nothing below `debug-server`
knows the debugger exists.

## Boot

- **LLE (the primary path, as xemu):** the user's own MCPX ROM, flash
  BIOS, EEPROM and a hard disk image. The CPU starts at the reset vector in
  the MCPX ROM and everything after that is the real software. This needs
  the hardware to be right and nothing else.
- **Test boot:** flash images we write ourselves (`tools/testflash/`) that
  start at the reset vector and exercise one device each.
- **HLE kernel (an open question for later):** a kernel of our own that
  loads an XBE directly, as Cxbx-Reloaded does, so games could boot without
  any dumps. Much larger than the DS HLE BIOS (the kernel has ~370
  exports); only after LLE boots the dashboard.

## Main loop (planned)

Scheduler time is in CPU cycles (733.33 MHz). The CPU runs to the next
event or the end of a slice, then the due events fire: the PIT and ACPI
timers, NV2A vblank and PTIMER alarms, PFIFO pulling push-buffer words,
APU frames (every 32 samples at 48 kHz), USB frames (1 ms), IDE command
completion. Devices read the exact time from the scheduler and schedule
relative to it, so nothing runs per instruction. A halted CPU (`hlt`)
skips to the next event. PGRAPH runs ahead of the CPU through the push
buffer; it only synchronises where the guest can observe it (reads of
PFIFO pointers, semaphores, notifiers, interrupts).
