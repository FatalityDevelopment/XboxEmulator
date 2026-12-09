---
name: xbox-architecture
description: Original Xbox hardware overview — memory and I/O maps, PCI devices, IRQs, the boot chain, SMBus devices, XBE and XDVDFS — and how this Rust emulator's crates map onto them, plus where to look things up (xboxdevwiki pages, xemu, Copetti). Use before designing or adding any emulated component (CPU, PCI, MCPX, flash, PIC/PIT, SMBus, IDE, NV2A, APU, USB, NIC) or when deciding which crate a change belongs in.
---

# Xbox architecture and project layout

Read `docs/architecture.md` first: it lists the hardware units, the crates
(existing and planned), the boot strategy and the main-loop design.

## The chips

| Unit | Facts |
|---|---|
| CPU | Intel Pentium III (Coppermine), 733.33 MHz, FSB 133.33 MHz; 16 KiB I + 16 KiB D L1, 128 KiB L2; MMX, SSE (not SSE2), x87 |
| RAM | 64 MiB DDR (four 16 MiB chips; 128 MiB on dev kits), unified: CPU, GPU and MCPX share it |
| NV2A | NV20-class GPU and northbridge, 233 MHz: memory controller, PFIFO (push buffer), PGRAPH (2 vertex units, 4 pixel pipelines, register combiners), PCRTC/PRAMDAC (display) |
| MCPX | nForce southbridge on HyperTransport: 512-byte secret boot ROM, LPC (flash), APU (256 voices, GP and EP DSPs), AC'97, 2 × USB OHCI (4 ports), IDE, Ethernet MAC, SMBus, PICs, PIT, ACPI |
| Flash | 1 MiB (256 KiB on later boards), mirrored over the top 16 MiB |
| Storage | 8 GB ATA hard disk (FATX, locked with a key derived from the EEPROM), custom DVD drive (XGD discs, XDVDFS) |

## Physical memory map

| Range | Contents |
|---|---|
| `0x0000_0000..0x0400_0000` | RAM, 64 MiB (`0x0800_0000` on 128 MiB dev kits) |
| `0xF000_0000..0xF800_0000` | NV2A BAR1: framebuffer aperture onto RAM |
| `0xFD00_0000..0xFE00_0000` | NV2A BAR0 registers: PMC `+0`, PBUS `+0x1000`, PFIFO `+0x2000`, PTIMER `+0x9000`, PFB `+0x10_0000`, PGRAPH `+0x40_0000`, PCRTC `+0x60_0000`, PRAMDAC `+0x68_0000`, PRAMIN `+0x70_0000`, user FIFO `+0x80_0000` |
| `0xFE80_0000` | APU (512 KiB) |
| `0xFEC0_0000` | AC'97 (ACI) |
| `0xFED0_0000` / `0xFED0_8000` | USB0 / USB1 OHCI |
| `0xFEF0_0000` | NIC |
| `0xFF00_0000..=0xFFFF_FFFF` | Flash, mirrored; the MCPX ROM overlays `0xFFFF_FE00..` until disabled through PCI config |

Kernel virtual layout once paging is on: the kernel at `0x8001_0000`,
RAM identity-mapped at `0x8000_0000`, XBEs at `0x0001_0000`, page tables at
`0xC000_0000`, the NV2A registers at the same addresses as physical.

## I/O ports

| Port | Device |
|---|---|
| `0x20`, `0xA0` | 8259 PICs (master, slave) |
| `0x40..0x43` | 8254 PIT |
| `0x61` | Port B (PIT speaker gate, refresh toggle) |
| `0x70`, `0x71` | CMOS / RTC |
| `0xCF8`, `0xCFC` | PCI configuration (mechanism #1) |
| `0x8000..` | MCPX ACPI / power management (the ACPI timer at `0x8008`) |
| `0xC000..` | SMBus host controller |
| `0x1F0..0x1F7`, `0x3F6` | Primary IDE (master: hard disk, slave: DVD drive) |
| `0xFF60..` | IDE bus master DMA |

## IRQs (8259 inputs)

0 PIT, 1 USB0, 3 NV2A, 4 NIC, 5 APU, 6 AC'97, 9 USB1, 11 SMBus,
14 IDE. Check each against xboxdevwiki and xemu before relying on it.

## SMBus devices (8-bit write address)

| Address | Device |
|---|---|
| `0x20` | SMC, a PIC16LC: power, LED, fan, tray state, AV pack, version string, reset |
| `0x8A` / `0xD4` / `0xE0` | Video encoder: Conexant CX25871 / Focus FS454 / Xcalibur (board revision dependent) |
| `0x98` | ADM1032 thermometer (CPU and board temperature) |
| `0xA8` | 256-byte EEPROM: encrypted section (HDD key, region), serial, MAC, video standard, user settings |

## Boot chain

1. Reset: the CPU runs the 512-byte MCPX ROM at `0xFFFF_FFF0` in real
   mode; it switches to flat protected mode, runs the flash's init table
   ("X-codes": memory and PCI writes that bring up the RAM and the
   chipset), then decrypts the second-stage loader (2BL) from flash
   (RC4 on MCPX 1.0, TEA-hashed FBL on 1.1) into RAM and jumps to it.
2. 2BL decrypts and decompresses the kernel from flash and starts it.
3. The kernel (NT-derived `xboxkrnl.exe`, exports by ordinal) sets up
   paging and devices, checks the DVD, then loads an XBE: the game's
   `default.xbe` or the dashboard from the hard disk.

LLE boot needs the user's own MCPX ROM, flash image, EEPROM and hard
disk; none of it is ever committed. Tests boot flash images we write
ourselves (`tools/`), which start at the reset vector like the real ROM.

## Where to look things up

| Topic | Source |
|---|---|
| Overview | Copetti "Xbox Architecture" |
| Memory / I/O map, PCI devices | xboxdevwiki "Memory", "PCI", "Hardware" |
| Boot | xboxdevwiki "Boot Process", "MCPX ROM", "2BL", "X-codes" |
| SMBus devices | xboxdevwiki "SMBus", "PIC", "EEPROM", "Video encoder" pages |
| XBE | xboxdevwiki "Xbe" |
| Discs | xboxdevwiki "XDVDFS", "Xbox Game Disc" |
| Kernel | xboxdevwiki "Kernel", its export list |
| NV2A | xboxdevwiki "NV2A", envytools (NV20), xemu `hw/xbox/nv2a/` |
| APU, USB, NIC | xemu `hw/xbox/mcpx/`, `hw/xbox/xid.c`, `hw/xbox/nvnet/` |

xemu is the flagship reference (LLE, QEMU-based). Learn from it, never
paste or translate its code: confirm behaviour, then write it fresh in
idiomatic Rust.
