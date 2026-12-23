# The NV2A on the host GPU: plan

Track A of `docs/speed-plan.md`. The NV2A is the Xbox's GPU. Today its
draws are rasterized in software (`crates/gpu`, on all cores with rayon).
From about 300 ms into the boot, that drawing takes nearly all the time:
about five cores busy, about 60× slower than real time. With the CPU JIT
and spin skipping in place, the CPU is no longer the limit. Rendering the
same draws on the PC's graphics card, as xemu does, would make drawing a
small part of a frame.

The software renderer stays, as the interpreter does for the CPU: it is
the reference for tests, the fallback for anything the host renderer does
not do yet, and the renderer on machines without a usable GPU.

## Decisions (owner, 2026-12-10)

As in Ps2Emulator:
- **Vulkan**, raw, through `ash`, loaded at run time (`Entry::load`), so
  builds and tests run on machines without Vulkan.
  - `unsafe` is allowed only in one module, `vk.rs` of the new crate,
    behind a small safe interface. This is the same exception
    Ps2Emulator's `crates/gpu` has, and CLAUDE.md will record it when the
    crate lands.
  - Shaders are WGSL, compiled to SPIR-V by `naga`: at build time for the
    fixed ones, at run time for the ones generated per state. No Vulkan
    SDK is needed.
- **A window and a headless mode.**
  - Headless stays the default. It is what Code Designer Studio uses
    (`--debug-server`, picture through `Media.Frames`), and what `run`
    with `--ms` and screenshots uses.
  - `--window` opens a window (`minifb`, as Ps2Emulator's frontend does)
    that shows the scanned-out picture live and runs until closed. It
    combines with `--debug-server`.
  - The keyboard becomes the gamepad once the USB controller is
    emulated.
- **`--renderer software|vulkan|auto`.** `auto` (the default once the
  Vulkan renderer draws the boot animation correctly) uses Vulkan when a
  usable device exists, else software. Software stays the reference and
  the fallback.

The window does not need Vulkan. It shows the same picture scan-out
produces for Studio, so it can come first and work with either renderer.

## What was built (2026-12-10)

The first version took a shorter road than the stages below. Like
Ps2Emulator's GPU renderer, it emulates the NV2A's pixel pipeline in a
compute shader instead of translating it to graphics pipelines:

- `crates/gpu/shaders/draw.wgsl` is a port of the software renderer's
  pixel pipeline: coverage with the top-left rule, perspective-correct
  interpolation, the level of detail, every texture format and address
  mode, mipmaps, cube, volume and shadow maps, the texture shader stages
  (`stages.rs`), the register combiners, fog, the alpha, stencil and
  depth tests, blending, the write masks, and the colour and zeta surface
  formats (swizzled targets included). `crates/render/tests/stages.rs`
  draws every stage mode and most formats in software and with both
  Vulkan renderers and compares the pictures. 16-bit
  pixels are written with atomics, since two share a word.
- **Tiles.** The draw's box is cut into tiles of 8×8 pixels, and the job
  lists, per tile, the triangles whose boxes touch it, in draw order. A
  workgroup runs per tile, so each pixel walks only the triangles near it
  (about a fifth of the work of the boot's draws against walking all of
  them).
- It runs on a GPU copy of RAM at the console's own addresses, so
  surfaces, textures and palettes need no conversion.
  - Before a draw, the 4 KiB pages the draw touches that differ from a
    host-side shadow of the copy are uploaded. Pages still holding
    results of earlier draws are not compared: nothing else can have
    written them (see below).
  - **Deferred read-back.** Draws are submitted without waiting. What
    they wrote comes back to RAM only when the NV2A asks
    (`Raster::flush`): at the end of each push buffer run, before RAM
    goes back to the CPU, or before anything else in the NV2A looks at
    or writes bytes the renderer holds (`Raster::holds`: a software draw,
    a clear, vertex fetch, a semaphore release). A run's draws are then
    waited for and read back once.
- Vertex fetch, transform (vertex programs included) and triangle setup
  stay on the CPU; they are cheap here.
- The boundary is `xbox_gpu::Raster`, with the job packed by `host.rs`.
  `crates/render` (`xbox-render`) implements it with Ps2Emulator's
  `vk.rs`, the crate's only `unsafe` module.
- Draws whose triangles' boxes cover at least 16,384 pixels go to the GPU,
  and so do smaller ones that touch what the renderer holds: drawing
  them here would mean waiting for the GPU and reading back first. Other
  small draws, and every draw while a pixel's history is watched, stay in
  software. Clears and software draws bring back only when their own
  range is held.
- `--renderer auto` (the default) uses the GPU when a Vulkan device is
  usable, preferring a discrete one. It makes the renderer on another
  thread (`xbox_render::Starting`) while the console starts: opening the
  device takes 1.1 to 1.6 s on the laptop (the driver's start-up; the
  pipeline comes from the driver's cache), and the boot's first big draw,
  which waits for it, comes about half a second in. If it cannot be made,
  every draw stays in software, as before. `--renderer vulkan` still makes
  it first and stops if it cannot. The renderer prints what it did on
  stderr when the run ends (`renderer: ...`).

- **Triangle setup once.** The CPU sets up each triangle's planes (depth,
  Q = 1/w, and 1/w times each attribute, as gradients and the value at
  its first vertex, in f64) and the shader evaluates the ones a pixel
  needs, over Q: the same interpolation as the software renderer's
  barycentric weights, rounded differently. The coverage test still uses
  the vertices' positions as the software renderer does, so the same
  pixels are drawn. The owner allowed the GPU's picture to differ from
  the software renderer's slightly for this (2026-12-10); the software
  renderer stays the reference.

**Results on the real boot** (first 400 ms with the JIT, GTX 1050 Ti):
- The picture matches the software renderer's to within 4 pixels off by
  one step out of 255 (16 before the planes), and the console's state is
  the same, with and without idle skipping.
- 5,448 draws on the GPU with 77 read-backs (105 MiB): preparing 0.33 s
  (0.6 s while staging buffers were sized to each draw, and made and
  freed 175 times), waiting for the device 0.6 s, copying back 0.04 s.
  The whole run takes 6 to 7 s (29 s with the interpreter and the
  software renderer).
  Before small draws followed held surfaces, 1,595 draws needed 451
  read-backs (810 MiB); before that, a software draw read everything
  back, 950 times (1.9 GiB).
- The device is busy 2.5 s (timestamps around each submission, in the
  renderer's stats line). Of that, measured by cutting the shader short:
  about 0.6 s with a shader that returns at once (starting its 160M
  invocations), 0.25 s more for the coverage tests of about 8 triangles
  per tile, then the shading of covered pixels: about 0.35 s for the
  combiners, little for textures (a quarter of the draws sample one).
  Starting fewer, longer invocations (four pixels each) was slower (4.0
  s): the latency they hide matters more.
- Texel fetches, mip levels and the cube/plane paths each have one call
  site, in loops: the driver had inlined the texel decoder dozens of
  times (an 811 KB binary, now 104 KB). Device time went from 2.8 to 2.5
  s, and the driver's first compile of the shader from about 40 s to 4.

**What is left, by payoff:**
1. **A faster shader.** The device is busy 1.44 s (2.48 s before the
   planes, 1.64 s before the changes below), and the CPU waits about 0.6
   s for it. Cutting parts of the shader out shows where it goes: 0.07 s
   for a shader that does nothing, 0.33 s with the coverage tests, 0.71
   s with interpolation, the tests and the writes, about 0.88 s with
   texture sampling, and the rest with the register combiners. Their
   cost hardly depends on how many stages run (one stage: 1.37 s against
   1.41 s): the combiners make the shader need 128 registers (56 without
   them, 80 with them in an array in local memory), so fewer pixels run
   at once to hide memory latency. Done, each exact: texture reads
   through a read-only view of RAM rather than atomic loads (0.06 s),
   the combiner registers as variables picked by switches rather than an
   array (0.12 s), and the input and output mappings as arithmetic
   rather than branches (0.05 s). Worse: the registers in workgroup
   memory (2.55 s). Specializing the shader per state pays little: the
   boot draws with 27 states, and a shader with the commonest one's
   combiners, fog and fragment tests made constant (no textures, three
   combiner stages; 60% of the boot's pixels) cut the device's time from
   1.41 to 1.30 s, and the CPU's wait by about 0.05 s. All states would
   give perhaps 0.2 s of device time, for building shaders while the
   console runs; not worth it while the device is not what the boot
   waits for. Timed per
   submission, 170 draws of half a million pixels or more took 0.73 s:
   the costliest is a 1280×480 copy of the 1024×512 scene through four
   bilinear texture stages and six combiner stages, 17 ms each. Draws
   with many overlapping triangles over the whole 1024×512 surface take
   about 10 ms. Tried without gain: dispatching only the tiles a
   triangle touches (few are empty), fewer barriers in a submission, and
   swizzling by bit spreading rather than a loop.
2. **Startup.** Opening the device still costs the first draw 0.5 to
   1.2 s of waiting, even started early.
3. **Surfaces kept on the GPU across runs** (G4): done. A push buffer run
   no longer waits for its draws: the renderer keeps their results, and
   the device goes on drawing while the CPU runs. `Machine` brings them
   back before anything else touches those pages: CPU accesses through
   the bus check the page (one flag test while nothing is held), the JIT
   drops its direct RAM accesses after each run that leaves results
   (`Bus::ram_epoch`; the block that started the run stops), and DMA, the
   picture, the debugger and save states settle first. The APU does not
   (it never shares pages with surfaces). In the 400 ms boot, read-backs
   went from 77 to 15 and the CPU's waiting from 0.6 to 0.3 s. Results
   still come back whole when anything is touched; reading back only the
   pages asked for is next.
4. **The CPU's share of drawing.** Draws go to the device in batches of
   up to 16, sent early whenever the device is idle: 5,448 draws in about
   730 submissions, and the CPU spends 0.08 s submitting rather than 0.42
   s. The run is no faster on the laptop, as the GPU is what the
   read-backs wait for: the CPU's saving became waiting there (0.85 s).
   It will show once the shader is faster. The vertex program interpreter
   takes about 0.45 s (some 660,000 vertices at 700 ns). Transforming a
   draw's vertices on all cores, deferred until a method other than
   vertex data, gave nothing measurable: the boot's batches are a few
   hundred vertices.

The stages below are the original plan. G0 to G3 are covered by the
compute port; G4 and G5 still apply.

## The graphics pipeline renderer (2026-12-11)

The compute port above runs the software renderer's rasterizer on the GPU
and keeps RAM as the only copy of everything: exact, but on the boot
animation the GPU alone needed 11 times real time (68 s of device time for
6 s of animation). The owner asked for playable speed over exactness, so
`xbox-render` now draws through Vulkan's graphics pipeline where the
device can (Vulkan 1.3, `VK_EXT_extended_dynamic_state3`, depth clamp);
`XBOX_RENDERER=compute` asks for the compute port.

- **Draws come as vertices** (`RasterJob::vertices`): the geometry path
  still transforms, clips (now also at the near plane) and culls on the
  CPU, then hands over screen-space vertices. A fixed vertex shader
  (`gfx_vertex.wgsl`) puts them back in clip space, so the card
  interpolates perspective-correctly and depth linearly in screen space.
- **Fragment shaders are made per state** (`render/src/fragment.rs`):
  the texture stage modes, fog, the combiners' stage words and final
  combiner and the alpha test are the key; the WGSL calls the shared
  shading code (`shaders/lib/shading.wgsl`, also included by the compute
  shader) with them as constants, so the driver folds the combiners into
  straight-line code. naga compiles them at run time; the boot has about
  25. Textures are still read from the GPU copy of RAM.
- **Blending, the write mask, depth and stencil** are the card's own
  fixed-function state, set per draw as dynamic state: no pipeline per
  combination. A narrower depth clip range is clamped in the shader.
- **Surfaces are images** (RGBA8, and D24S8 for zeta), keyed by address,
  pitch, format and swizzling. They load from the RAM copy when first used
  or when RAM changed under them, and store back to it (compute shaders,
  `surface_*.wgsl`) when a draw samples them, another surface over the
  same memory is used, or at a flush, which then reads back to RAM.
  Every page is compared with RAM once per push buffer run (and after a
  flush), not once per draw.
- **Clears are image clears** (`Raster::clear`); a clear of only some
  colour channels still goes to RAM.

On the GTX 1050 Ti the boot's first 400 ms take 0.11 s of device time
(1.44 s with the compute port), and 6 s of the animation 7 s (68 s); the
pictures match the software renderer but for rounding (and one late frame
where the software renderer draws noise inside the X). What is left is
the CPU: per second of animation, about 4.7 s running vertex programs,
2.4 s assembling triangles and building jobs, 1.5 s on other methods and
6 s emulating the CPU.

**Vertex programs on the GPU** (also 2026-12-11): triangle primitives
now reach the renderer untransformed (`RasterJob::attributes`, the 16
input registers per vertex, with an index list, the program and the
constants). `render/src/vertex.rs` translates each vertex program to a
WGSL vertex shader, instruction for instruction as `vsh.rs` interprets
it (the fixed-function transform is a shader too), and the card clips,
culls (dynamic cull mode and front face) and assembles the triangles.
Programs that write constants, lighting and the rest of the
fixed-function pipeline beyond the composite matrix (`fixed.rs`),
two-sided and flat colours, polygon offset, points and lines, and a
watched pixel still go through the CPU; `XBOX_CPU_VERTICES=1` sends everything there.
Draw data is packed as words into buffers reused from batch to batch
(growing them from empty each batch cost a tenth of the run), and
`Machine` remembers which pages it found clear of held results until the
renderer next takes some on. One second of the animation from 4.2 s now
takes 11.5 s of wall time on the laptop (22–28 s before these changes,
measured the same way), with the same picture.

## Design

### Where it plugs in

`xbox-gpu` keeps everything up to the draw call: PFIFO, the push buffer,
object binding, Kelvin's method state, vertex fetch. A **renderer
boundary** is cut at "draw this primitive batch with this state":

- **The batch:** the vertices, already fetched and decoded; and the state
  (surfaces, the vertex program or the fixed-function setup, texture
  units, combiners, fog, tests, blending, masks, culling).
- **The renderer:** a trait with two implementations, the existing
  software one and a Vulkan one in its own crate (`crates/render`,
  `xbox-render`, with `ash` and `naga`; all Vulkan calls in its `vk.rs`).
  The crate keeps the new dependencies, the `unsafe`, and the work apart
  from `crates/gpu`.

This cut is the only change inside `crates/gpu`'s drawing code. It must be
coordinated with the session that works there (see "Order").

### Surfaces and RAM (the hard part)

On the Xbox the GPU draws into RAM, which the CPU shares. On the PC, a
render target lives in GPU memory, so the two copies must be kept
coherent. xemu's answer, which we follow, is a **surface cache**: render
targets live on the GPU, keyed by RAM address, pitch, format and size.
Their contents move between RAM and the GPU only when someone looks:

- **GPU → RAM (download)**:
  - at the sync points the hardware also has: the push buffer going idle,
    a fence or semaphore, a flip;
  - before scan-out (once per frame, for Studio);
  - when a draw needs the surface in another form the cache cannot
    express.
- **RAM → GPU (upload)**: when the CPU (or DMA) wrote a surface's pages
  since the last upload.
- **Tracking**: a per-page bitmap in the machine's RAM.
  - The JIT already tracks code pages this way: its fast TLB will not map
    surface pages, so CPU accesses to them go through the slow path,
    which downloads before a read and marks the page dirty on a write.
  - The interpreter does the same check in `Machine`'s RAM accessors
    (one bitmap test per access, only while surfaces are cached).

First stage: download every render target written since the last sync,
at every sync point. That is simple and correct for programs that wait for
the GPU before touching its output (what the XDK does). Page tracking
comes next.

### Textures

- The existing decoders in `texture.rs` (swizzled, linear, DXT1/3/5,
  palettes, cube maps) turn texture data into RGBA8 on the CPU. The result
  is uploaded and cached by address, format, size and the RAM pages'
  dirty bits.
- A texture whose address is a cached surface (render to texture) is used
  straight from the GPU.
- Sampling state maps onto Vulkan samplers: wrap, mirror, clamp and
  border addressing; nearest and bilinear filtering; mipmaps, trilinear.

### Drawing

The NV2A is a conventional rasterizing GPU, so it maps onto Vulkan
graphics pipelines, as in xemu's Vulkan renderer:
- Each NV2A draw becomes a Vulkan draw into the cached surface's image.
- Depth and stencil go into a matching depth image.
- Fixed state (blending, depth, stencil, culling, masks) goes into the
  pipeline; dynamic state where Vulkan allows it.

This differs from Ps2Emulator's GPU renderer, which emulates the GS in
compute shaders because the GS's rules have no GPU equivalent.

### Shaders

Generated per state as WGSL, compiled to SPIR-V by `naga`, and cached by
a hash of the state, as xemu does with GLSL:
- **Vertex programs**: the MAC/ILU microcode `vsh.rs` already decodes is
  translated to WGSL. Fixed-function transform is one generic shader
  reading the matrices and lights from uniforms.
- **Register combiners**: translated from `combiner.rs`'s model to WGSL
  fragment code: per-stage inputs and mappings, the final combiner, fog,
  alpha test.
- **Pipeline state** (blend factors and equations, depth compare, stencil
  ops, write masks, culling) maps directly onto Vulkan pipelines, cached
  too, in a pipeline cache kept between runs.

### Fallback per draw

A draw whose state the host renderer does not support yet goes to the
software renderer:
1. download the target;
2. draw it in software;
3. mark the target dirty, so it is uploaded again.

That is slow but correct. It lets the host renderer grow feature by
feature while the console keeps working, and the draw statistics already
in `crates/gpu` can count fallbacks to show what is left.

### Accuracy and tests

The host GPU computes in its own floating point, so pixels may differ by
a step from the software renderer's. That is fine for a picture, and the
software renderer stays exact for tests.
- **Differential tests**: the same method streams (synthetic ones in
  code, and push buffers captured from the boot) drawn by both renderers,
  compared per pixel with a small tolerance. They run where a Vulkan
  device exists (lavapipe, Mesa's software Vulkan, serves machines
  without a GPU) and are skipped otherwise, as Ps2Emulator's GPU tests
  are.
- **The boot**: screenshots at fixed times with both renderers, compared
  the same way.

## Stages

| Stage | Content | Expected result |
|---|---|---|
| **W1** (done) | `--window` in the frontend (`minifb`): the scanned-out picture live, paced to real time, F1/F3 save and load state (as Ps2Emulator); runs until closed, alone or with `--debug-server` | Watch the boot outside Studio. Independent of the renderer, so it can come first |
| **G0** | Renderer boundary in `crates/gpu` (software behind the trait, no behaviour change); `crates/render` with `vk.rs` (device, memory, images, submissions) loaded at run time; `--renderer` | Identical output; the cut and the unsafe module in place |
| **G1** | Surface cache with download at sync points; clears; fixed-function untextured triangles; depth, culling, blending, masks; fallback for the rest | Simple scenes on the GPU, the rest still correct |
| **G2** | Textures (decode, upload, cache, samplers, mipmaps); render to texture | Most of the boot animation's draws on the GPU |
| **G3** | Vertex programs and register combiners to WGSL, then SPIR-V; fog; alpha and stencil tests | The boot animation entirely on the GPU: drawing drops from ~25× real time to a small part of a frame |
| **G4** | Page tracking (download on CPU read, upload on write); shadow maps, cube maps, Z formats, swizzled targets, anti-aliased surfaces | Games that read back or reuse surfaces |
| **G5** | Submission on its own thread; persistent shader and pipeline caches; the window presenting straight from the GPU image (Vulkan swapchain) instead of a readback | Smoother frames; more games' effects |

After G3 the boot animation should be limited by the CPU emulation and
one readback per frame (about 1.2 MB at 640×480), not by drawing.

## Order and coordination

1. W1 at any time: it touches only `crates/frontend`.
2. G0 with the session working in `crates/gpu` (boot-screen rendering).
   Either it lands its current fixes first and then takes the cut, or the
   cut waits for it. Two sessions must not edit `pgraph.rs` at once.
3. G1 to G3 in `crates/render`, which touches nothing else, so they can
   run alongside the GPU session's correctness work in `crates/gpu`.
4. G4 needs the RAM page tracking in `crates/system` and the JIT's fast
   TLB (`crates/cpu`), both small changes on code this branch added.

## References

- xemu `hw/xbox/nv2a/` (GPL, read for behaviour only): `pgraph/gl/`, the
  surface cache and shader generators.
- envytools / nouveau documentation for NV20 3D state.
- Ps2Emulator's `crates/gpu` (`vk.rs`, its soundness argument, runtime
  loading, naga at build time) and its frontend's `--window`: the
  structure to copy.
- The Vulkan specification; `ash` documentation.

### Attributes the vertices share

A draw of untransformed vertices sends each attribute once if every
vertex has the same value, and per vertex only those that differ
(`RasterJob::varying`, a bit per attribute; the vertex shader reads the
shared value or the vertex's own). In the BIOS dashboard a draw has about
122 vertices and only the position varies in most: 16 bytes a vertex
instead of 256, which took the renderer's share of the emulation thread
from 19.5% to 12.5%.

### Vertex arrays on the GPU

DRAW_ARRAYS and ARRAY_ELEMENT vertices of a primitive the host renderer
transforms are kept as indices (`Geometry::indices`): nothing is fetched
on the CPU. The draw (`RasterJob::arrays`) carries the sixteen current
attribute values and, for each vertex array, its RAM address, stride and
format; its reads cover the arrays' ranges, so the pages go to the GPU's
copy of RAM like a texture's, and the vertex shader reads and converts
each attribute itself (floats, signed shorts, D3D and OpenGL colours,
packed normals), as the CPU fetch does. Anything else in the middle of
such a primitive (a vertex from another source, an attribute written, an
array changed) fetches the vertices kept so far first, and the primitive
goes on the usual way; so does one the renderer refuses. In the BIOS
dashboard (about 122 vertices a draw) this took 8.2 fps to 10.6.

### The render thread

The graphics renderer runs on a thread of its own (`front.rs`). The
console's side, the front, keeps track of RAM: a shadow of what the GPU's
copy holds, which pages it compared since RAM could last change, and what
draws wrote that RAM does not have yet (what it holds, answered there).
Each draw or clear goes over with the pages it needs that changed; the
thread builds it, its shaders and Vulkan's commands, and submits. Draws
and clears go in batches (128, or at the start of the next push buffer
run, or a flush): sending each one woke the thread 77,000 times a second,
which cost more than the thread saved. A flush is the one wait: the
thread finishes everything and sends back what draws wrote. With the
hypervisor running the guest, the BIOS dashboard went from 21-22 to 25-27
fps; with the JIT, from 11.5 to 14.

### The NV2A on its own thread

The push buffer runs on a thread of its own (`crates/system/src/
gpu_thread.rs`), and the chip is handed over rather than shared: a
register write that would run the push buffer (PUT, a trap acknowledged,
a flip counter moved on) only notes it (`Nv2a::set_deferred`,
`push_pending`), and the console sends the whole `Nv2a` to the thread,
which runs it and sends it back. The CPU runs on meanwhile; anything that
needs the chip (a register access, the vblank, a save state, a picture)
waits for it first (`GpuSlot::get`, `GpuSlot::with`). The run loops take
it back as soon as it is done, and on the hypervisor the thread stops the
processor so its interrupt is seen at once. Only RAM is shared, as on the
console, where the GPU and the CPU race over it the same way: that is
the module's `unsafe`.

While the chip is away, the guest's waits are not skipped (on the
hypervisor): they take their real time and overlap the GPU's work, where
skipping them would make the GPU look instant and the next vblank wait
for it. The BIOS dashboard on the hypervisor: about 34 real fps (26-30
without the thread), a few frames in a hundred slipping a vblank when the
GPU's work for a frame outlasts it; a cold boot reaches the Xbox logo at
33 fps. On the same laptop once warm, though, the extra busy thread cost
as much as it saved (28.5 fps against 30, with frames slipping), so it is
off by default: `--gpu-thread` turns it on.

Pictures (the window's, a screenshot) bring back only the scanned-out
surface's draws (`Raster::flush_range`), not everything the renderer
holds: reading it all back each frame cost the window 2.4 GB in 8 s.

### Per-draw costs

ARRAY_ELEMENT16 (0x1800, two vertex indices) is most of a game's methods
(62% in the BIOS dashboard, 2.5 million a second): the pusher hands a
non-incrementing run of it to the geometry whole (up to 256 parameters at
a time, as far as PUT, the DMA limit and the budget allow), past the
method log, the state record and Kelvin's generic dispatch (which builds
the surface description). A draw's index list is built once at its exact
size, not through iterators that grow it. The
render front remembers the last draw's write spans and surfaces: a draw
to the same ones in the same run skips checking and marking them again
(about 300 pages a draw). Together, the dashboard went from about 30 to
33 real fps.

### Pipelines build in the background

A driver can take seconds to build one of our big fragment shaders the
first time it sees it (Halo's opening movie stopped for 20 s on one; its
cache makes later runs quick). Pipelines are built on a thread of their
own (`pipelines.rs`): the emulation thread asks whether a draw's pipeline
is ready (a hash of its fragment key, vertex shader and program) and, when
it is not, asks for it once and has software draw the draw: the same
picture, slower, for the frames the build takes. The render thread takes
the built pipelines in between requests and every 5 ms while idle. A
pipeline that fails to build is marked broken: its draws stay in software.

