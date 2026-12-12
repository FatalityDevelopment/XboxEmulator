// The graphics renderer's vertex shader: vertices transformed (and
// clipped at the near plane) by the geometry path, as records of 32
// floats in `data` (see the renderer): screen x, y, depth, 1/w, the
// colour, the specular colour, fog, 3 unused, then the four texture
// coordinates. Positions go back to clip space (times w), so varyings
// interpolate perspective-correctly and depth linearly in screen space,
// as the NV2A does.

@group(0) @binding(0) var<storage, read> ram: array<u32>;
@group(0) @binding(1) var<storage, read> data: array<f32>;

struct Immediates {
    // Where the draw's state, constants, untransformed vertices and
    // indices are in `data` (words; the latter for generated vertex
    // shaders).
    state: u32,
    constants: u32,
    attributes: u32,
    indices: u32,
    // The render area's size in pixels, and 1 over the zeta format's
    // largest depth.
    width: f32,
    height: f32,
    depth_scale: f32,
    unused: u32,
}

var<immediate> imm: Immediates;

struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) specular: vec4<f32>,
    @location(2) tex0: vec4<f32>,
    @location(3) tex1: vec4<f32>,
    @location(4) tex2: vec4<f32>,
    @location(5) tex3: vec4<f32>,
    @location(6) fog: f32,
}

fn v4(b: u32) -> vec4<f32> {
    return vec4<f32>(data[b], data[b + 1u], data[b + 2u], data[b + 3u]);
}

@vertex
fn main(@builtin(vertex_index) i: u32) -> Out {
    let b = i * 32u;
    let w = 1.0 / data[b + 3u];
    let x = data[b] / imm.width * 2.0 - 1.0;
    let y = data[b + 1u] / imm.height * 2.0 - 1.0;
    let z = data[b + 2u] * imm.depth_scale;
    var o: Out;
    o.position = vec4<f32>(x * w, y * w, z * w, w);
    o.color = v4(b + 4u);
    o.specular = v4(b + 8u);
    o.fog = data[b + 12u];
    o.tex0 = v4(b + 16u);
    o.tex1 = v4(b + 20u);
    o.tex2 = v4(b + 24u);
    o.tex3 = v4(b + 28u);
    return o;
}
