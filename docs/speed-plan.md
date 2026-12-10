# Getting to full speed

Where the time goes today, and the work that would bring the emulator to
real time on a mid-range PC (the owner's: an i7-8750H laptop, 6 cores and
12 threads). xemu reaches full speed for most games on such machines with
the same two ingredients this plan aims at: a TCG-style CPU JIT and the
Xbox GPU emulated on the host GPU.

## Today (December 2026, JIT stage 1)

Measured on the real boot (Complex 4627 BIOS, retail MCPX, EEPROM, HDD),
release build:

| Stretch | Interpreter | `--jit` | Real time |
|---|---|---|---|
| First 95 ms | 2.4–2.8 s | 1.2–1.5 s | 0.095 s |
| First 400 ms | 54.8 s | 24.3 s | 0.4 s |

With the JIT, the boot animation runs about 60× slower than real time,
roughly 1 frame per second.

Profile of the JIT run around 300 ms (main thread):
- about 40% drawing in the NV2A software renderer
  (`pgraph::Geometry::begin_end`, `Nv2a::push`), with the 12 rayon workers
  busy too;
- about 30% the JIT's dispatch loop and helpers;
- the rest the interpreter, for what blocks don't run: x87 before the
  `EXEC` helper took it, the kernel idle loop (`sti; nop; nop; cli`), REP
  string copies, port I/O.

Before the animation, most instructions are the kernel waiting for
vblank: about 14 million reads of the VGA status register
(`0xFD6013DA`) in the first 95 ms, 56 of its 70 million instructions.

**The key number: drawing alone keeps the animation about 25× slower than
real time.** That holds even with an infinitely fast CPU. No CPU work
reaches full speed while the NV2A is rendered in software.

## Track A: the GPU on the host GPU (the bigger win)

The detailed plan is `docs/gpu-host.md`.

Render the NV2A's draws with the PC's graphics card, as xemu does (it uses
OpenGL; Vulkan is the modern choice), keeping today's software renderer
as the reference for tests, the way the interpreter is for the CPU.

1. **Decisions the owner must make first:**
   - Lift "no window, no Vulkan for now". Frames could still go to Code
     Designer Studio (read back from the GPU), plus an optional native
     window for playing, where streaming adds latency.
   - Approve an `unsafe` exception for the graphics API binding, confined
     to one module behind a safe API, like `crates/jit`. Alternatively use
     a safe wrapper crate (`wgpu`) and need no exception.
2. Surfaces and clears on the GPU, then the fixed-function path:
   transform, Gouraud triangles, depth, stencil, blending, textures with
   their formats and swizzling. This covers the boot animation.
3. Vertex programs, then the register combiners, translated to shaders.
4. Copies between GPU and RAM when the CPU reads or writes a surface (the
   hard part of every Xbox emulator; xemu tracks dirty pages for it).

**Expected:** drawing drops from about 25× real time to a small fraction
of a frame. The boot animation's remaining cost is then the CPU. This needs
coordination with the session working in `crates/gpu`.

## Track B: the CPU JIT, stages 2 to 4

Each step is measured on the boot against the interpreter, with
identical results where marked.

1. **Idle and spin loops** (done: see `docs/jit.md`, "Spin loops"; the
   first 95 ms take 38% less CPU time, and the boot animation is now bound
   by the GPU drawing).
   Detect a block that only polls a device register or idles with
   interrupts on, and skip ahead to the next device event. This gives up
   instruction-exact counts against the interpreter (the waits become
   shorter in instructions, not in console time). Expected: most of the
   first 95 ms disappears, and the idle loop stops costing anything.
2. **Fewer trips back to Rust** (identical results).
   - Jumps to other pages, returns and indirect jumps go through a lookup
     table in generated code, like QEMU's `lookup_and_goto_ptr`, instead
     of the dispatch loop.
   - STI/CLI, PUSHF/POPF and REP MOVS/STOS move into blocks.

   Expected: the dispatch-loop share (about 30%) mostly goes.
3. **Better code** (identical results).
   - Keep guest registers in host registers across a block.
   - Drop flag work nobody reads.
   - Fold constants.
   - Compile x87 and the common SSE moves inline instead of through the
     interpreter.

   Expected: 2–3× on CPU-bound code (bench is already 300–475 MIPS on a
   simple loop; real code should approach that).
4. **Cheaper compilation.** Batch the `VirtualProtect` calls (two per
   block today) by writing code in larger chunks.

## Also needed to call it playable

- **Input:** the USB controllers (OHCI) and the XID gamepad (`crates/usb`,
  planned); Studio greys input out today.
- **Audio:** the APU's voice processor and DSPs, to make sound and to run
  the games that wait on them.
- **GPU and APU writes to RAM** reported to the JIT (needs a hook in
  `crates/gpu` and `crates/apu`; see `docs/jit.md`).

## Order

1. Decide on Track A's two questions and on idle-loop skipping (B1).
2. B1 and B2 in parallel with A2 (they touch different crates).
3. A3 and B3.
4. Input, then audio.

## Odds on this PC

| Goal | Odds |
|---|---|
| Boot animation and dashboard near full speed (A2 and B1–B2) | Good |
| Lighter games, once input lands | Reasonable |
| Heavy 3D games at full speed on this laptop | Possible, but that is xemu's maturity: years of GPU work there |
| Usable speed with software rendering | Low, whatever the JIT does |
