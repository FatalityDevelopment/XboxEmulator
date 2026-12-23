# Roadmap

| Area | Status | Notes |
|---|---|---|
| Workspace, CI, rules, skills | ✅ Done | Same rules as Ps2Emulator and NdsEmulator |
| XBE (header, certificate, sections, thunk) | ✅ Done | `xbox info default.xbe` |
| Disc images (XDVDFS, XISO, redump) | ✅ Done | `xbox info game.iso --files` |
| x86 interpreter: real and protected mode, integer | ✅ Done | About 35 MIPS (`xbox bench`) |
| Paging, TLB, exceptions and interrupts | ✅ Done | Same-privilege delivery only (the Xbox runs in ring 0) |
| Decoded-instruction cache | ⏳ | Next: the first measured speed-up |
| Disassembler | ✅ Done | Matches llvm-objdump on a 359-instruction corpus |
| Test flash toolchain (`tools/testflash`) | ⏳ | clang + ld.lld, reset-vector images |
| System: physical map, PCI, flash/MCPX ROM, PIC, PIT, CMOS, run loop | ✅ Done | `xbox run`; boots images built in tests |
| ACPI timer, SMBus and its devices (SMC, EEPROM, thermometer, video encoder) | ✅ Done | SMC reset and power-off reach the run loop |
| x87 | ✅ Done | Exact 80-bit storage and conversions; arithmetic in f64 |
| MMX, SSE | ✅ Done | Pentium III set: SSE2 encodings raise #UD |
| IDE: hard disk (PIO, DMA, security) | ✅ Done | Raw images; `--hdd` is read-only unless `--hdd-writable` |
| IDE: DVD drive (ATAPI) | ✅ Done | Security check reported as passed; `--dvd` |
| FATX | ⏳ | Browsing and formatting hard disk images |
| NV2A: PMC, PTIMER, PCRTC, scan-out, screenshots | ✅ Done | `xbox run --screenshot` |
| NV2A: PFIFO and the push buffer | ✅ Done | RAMHT binding; Kelvin's surface clear draws |
| NV2A: vertex input, primitives, fixed-function transform, Gouraud triangles | ✅ Done | Software rasterizer, top-left fill rule |
| NV2A: depth, stencil, alpha test, blending, culling, perspective-correct colour | ✅ Done | Z16 and Z24S8 |
| NV2A: textures (formats, swizzle, DXT, palette, addressing, filtering) | ✅ Done | Top mip level; unit 0 modulates diffuse until combiners |
| NV2A: vertex programs | ✅ Done | Microcode layout as Cxbx/xemu decode it (verify against xemu) |
| NV2A: register combiners | ✅ Done | Bit positions to verify against xemu's psh.c |
| NV2A: mipmaps, fog, points and lines | ✅ Done | Fog factors from the parameters Direct3D computes; points and lines are drawn in software |
| NV2A: the fixed-function vertex pipeline (eight lights, colour material, two sides, skinning, coordinate generation, texture matrices, fog distances, point parameters) | ✅ Done | `crates/gpu/src/fixed.rs`; worked out on the CPU, the plain transform on the GPU too |
| NV2A: anti-aliased surfaces, flat shading, polygon offset, point sprites | ✅ Done | Every sample is shaded; `crates/gpu/src/setup.rs` |
| NV2A: w-buffering, floating-point depth, window clipping, logic operations, counted visibility tests | ⏳ | Visibility tests find everything visible |
| NV2A: texture shader modes (dependent reads, bump mapping, dot products, clip planes, cube and volume maps), colour keys, alpha kill | ✅ Done | In all three renderers (`crates/gpu/src/stages.rs`); BRDF reads black and DOT_ZW does not replace depth; to verify with games |
| Debugger engine + Console Debug Protocol server | ✅ Done | Execute breakpoints, stepping, memory, registers, disassembly, screenshots; watchpoints, step out, frame streams and the MCP server next |
| NV2A PGRAPH: software renderer | ⏳ | |
| USB, XID gamepad | ⏳ | |
| Window frontend, input | ⏳ | |
| APU, AC'97 | ⏳ | |
| NIC, network backend | ⏳ | System link |
| GPU backend for PGRAPH | ⏳ | Needs the owner's `unsafe` approval |
| JIT | ⏳ | Only after the interpreter is complete; needs the owner's `unsafe` approval |
