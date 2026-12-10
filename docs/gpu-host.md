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

## Decisions for the owner

1. **Host GPU rendering at all.** This reverses the "no Vulkan for now"
   decision of 2026-12-09.
   - The picture still goes to Code Designer Studio, through the same
     `Media.Frames` stream: frames are read back from the GPU into RAM,
     where scan-out finds them as today.
   - No window is needed. A native window for playing can come later, as
     its own decision.
2. **API: `wgpu`** (recommended). It is a safe Rust API over Vulkan, D3D12
   and Metal, so no new `unsafe` exception is needed: its unsafe code
   lives in its own crate, outside our workspace's lint. It renders
   headless, and its software adapter (WARP on Windows) lets tests run
   without a graphics card.
   - The alternative is raw Vulkan (`ash`). That means an `unsafe`
     exception confined to one module, more code, and no gain at this
     stage.
3. **Default renderer.** Software until the host renderer draws the boot
   animation correctly, then host by default, with `--renderer software`
   to fall back.
4. **Build cost.** `wgpu` adds roughly a minute to a clean build and a few
   MB to the binary. If that matters it can sit behind a cargo feature,
   on by default.

## Design

### Where it plugs in

`xbox-gpu` keeps everything up to the draw call: PFIFO, the push buffer,
object binding, Kelvin's method state, vertex fetch. A **renderer
boundary** is cut at "draw this primitive batch with this state":

- **The batch:** the vertices, already fetched and decoded; and the state
  (surfaces, the vertex program or the fixed-function setup, texture
  units, combiners, fog, tests, blending, masks, culling).
- **The renderer:** a trait with two implementations, the existing
  software one and a new host one in its own crate (`crates/render`,
  `xbox-render`, depending on `wgpu`). The crate keeps the new
  dependency, and the work, apart from `crates/gpu`.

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
- Sampling state maps onto `wgpu` samplers: wrap, mirror, clamp and border
  addressing; nearest and bilinear filtering; mipmaps, trilinear.

### Shaders

Generated per state and cached by a hash of that state, as xemu does with
GLSL:
- **Vertex programs**: the MAC/ILU microcode `vsh.rs` already decodes is
  translated to WGSL. Fixed-function transform is one generic shader
  reading the matrices and lights from uniforms.
- **Register combiners**: translated from `combiner.rs`'s model to WGSL
  fragment code: per-stage inputs and mappings, the final combiner, fog,
  alpha test.
- **Pipeline state** (blend factors and equations, depth compare, stencil
  ops, write masks, culling) maps directly onto `wgpu` pipelines, cached
  too.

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
  compared per pixel with a small tolerance. They run on `wgpu`'s
  software adapter, so no graphics card is needed.
- **The boot**: screenshots at fixed times with both renderers, compared
  the same way.

## Stages

| Stage | Content | Expected result |
|---|---|---|
| **G0** | Renderer boundary in `crates/gpu` (software behind the trait, no behaviour change); `crates/render` with a headless `wgpu` device | Identical output; the cut is in place |
| **G1** | Surface cache with download at sync points; clears; fixed-function untextured triangles; depth, culling, blending, masks; fallback for the rest | Simple scenes on the GPU, the rest still correct |
| **G2** | Textures (decode, upload, cache, samplers, mipmaps); render to texture | Most of the boot animation's draws on the GPU |
| **G3** | Vertex programs and register combiners to WGSL; fog; alpha and stencil tests | The boot animation entirely on the GPU: drawing drops from ~25× real time to a small part of a frame |
| **G4** | Page tracking (download on CPU read, upload on write); shadow maps, cube maps, Z formats, swizzled targets, anti-aliased surfaces | Games that read back or reuse surfaces |
| **G5** | Submission on its own thread; persistent shader and pipeline caches; texture shader modes (bump, dot products) | Smoother frames; more games' effects |

After G3 the boot animation should be limited by the CPU emulation and
one readback per frame (about 1.2 MB at 640×480), not by drawing.

## Order and coordination

1. Owner: the four decisions above.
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
- `wgpu` documentation and examples (headless rendering, readback).
