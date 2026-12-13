// The NV2A's pixel pipeline for one draw call, on the GPU: a port of the
// software renderer (`pgraph.rs`, `texture.rs`, `combiner.rs`,
// `fragment.rs`), which stays the reference.
//
// One invocation per pixel of the draw's box. Each walks the draw's
// triangles in order, so overlapping triangles land as they do drawn one
// by one: coverage (edge functions, top-left rule), interpolation
// (perspective-correct through 1/w), the level of detail, the texture
// stages, the register combiners, fog, the alpha, stencil and depth tests,
// blending and the write masks, into the colour and zeta surfaces.
//
// `ram` is the console's RAM at the same addresses: surfaces, textures and
// palettes are read and written in their own formats. A 16-bit pixel
// shares a word with its neighbour, written by another invocation, so
// partial writes use atomic AND/OR on their own bytes.
//
// `job` holds the draw (layout in `host.rs`, whose offsets these
// constants mirror). Rust's float-to-integer conversions saturate and its
// `round` rounds half away from zero; the helpers below do the same.

@group(0) @binding(0) var<storage, read_write> ram: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> job: array<u32>;
// RAM again, read-only (the same buffer).
@group(0) @binding(2) var<storage, read> tex_ram: array<u32>;

struct Immediates {
    // The first invocation this dispatch handles (64 per tile of 8×8
    // pixels, the tiles row-major in the box).
    first: u32,
}

var<immediate> imm: Immediates;

// #include lib/common.wgsl

fn word(i: u32) -> u32 {
    return job[i];
}

fn fword(i: u32) -> f32 {
    return bitcast<f32>(job[i]);
}

// ---- RAM ------------------------------------------------------------------

fn ram_bytes() -> u32 {
    return arrayLength(&ram) * 4u;
}

// Whether `n` bytes at `a` are in RAM.
fn in_ram(a: u32, n: u32) -> bool {
    let len = ram_bytes();
    return n <= len && a <= len - n;
}

// `n` (1, 2 or 4) bytes at `a`, little-endian (in RAM: check first).
fn rd(a: u32, n: u32) -> u32 {
    let i = a >> 2u;
    let s = (a & 3u) * 8u;
    var v = atomicLoad(&ram[i]) >> s;
    if s != 0u && s + n * 8u > 32u {
        v = v | (atomicLoad(&ram[i + 1u]) << (32u - s));
    }
    if n == 4u {
        return v;
    }
    return v & ((1u << (n * 8u)) - 1u);
}

// As `rd`, through the read-only view of RAM, for textures and palettes:
// plain loads, which the device may cache, where `ram`'s are atomic.
// Earlier draws' writes are visible (submissions and dispatches are
// separated by barriers); a draw sampling the surface it draws to sees
// its own pixels in no particular order either way.
fn rdt(a: u32, n: u32) -> u32 {
    let i = a >> 2u;
    let s = (a & 3u) * 8u;
    var v = tex_ram[i] >> s;
    if s != 0u && s + n * 8u > 32u {
        v = v | (tex_ram[i + 1u] << (32u - s));
    }
    if n == 4u {
        return v;
    }
    return v & ((1u << (n * 8u)) - 1u);
}

// Writes the low `n` (2 or 4) bytes of `v` at `a`, aligned to `n`.
fn wr(a: u32, n: u32, v: u32) {
    let i = a >> 2u;
    if n == 4u {
        atomicStore(&ram[i], v);
        return;
    }
    let s = (a & 3u) * 8u;
    let mask = 0xFFFFu << s;
    atomicAnd(&ram[i], ~mask);
    atomicOr(&ram[i], (v << s) & mask);
}

// ---- Surfaces -------------------------------------------------------------

fn s_base() -> u32 { return word(SURFACE + 0u); }
fn s_limit() -> u32 { return word(SURFACE + 1u); }
fn s_offset() -> u32 { return word(SURFACE + 2u); }
fn s_pitch() -> u32 { return word(SURFACE + 3u); }
fn s_format() -> u32 { return word(SURFACE + 4u); }
fn z_base() -> u32 { return word(SURFACE + 9u); }
fn z_limit() -> u32 { return word(SURFACE + 10u); }
fn z_offset() -> u32 { return word(SURFACE + 11u); }
fn z_pitch() -> u32 { return word(SURFACE + 12u); }
fn z_format() -> u32 { return word(SURFACE + 13u); }

fn pixel_offset(x: u32, y: u32, pitch: u32, bpp: u32) -> u32 {
    let sw = word(SURFACE + 14u);
    if sw != 0u {
        return swizzle(x, y, sw, word(SURFACE + 15u)) * bpp;
    }
    return y * pitch + x * bpp;
}

fn color_bpp() -> u32 {
    let f = s_format() & 0xFu;
    if f >= 1u && f <= 3u {
        return 2u;
    }
    return 4u;
}

fn zeta_bpp() -> u32 {
    switch z_format() {
        case 1u: { return 2u; }
        case 2u: { return 4u; }
        default: { return 0u; }
    }
}

// A colour pixel's address, or 0xFFFFFFFF when off the surface or RAM.
fn color_at(x: i32, y: i32) -> u32 {
    let bpp = color_bpp();
    let off = s_offset() + pixel_offset(u32(x), u32(y), s_pitch(), bpp);
    if off > 0xFFFFFFFFu - (bpp - 1u) || off + bpp - 1u > s_limit() {
        return 0xFFFFFFFFu;
    }
    let a = s_base() + off;
    if !in_ram(a, bpp) {
        return 0xFFFFFFFFu;
    }
    return a;
}

fn zeta_at(x: i32, y: i32) -> u32 {
    let bpp = zeta_bpp();
    if bpp == 0u {
        return 0xFFFFFFFFu;
    }
    let off = z_offset() + pixel_offset(u32(x), u32(y), z_pitch(), bpp);
    if off > 0xFFFFFFFFu - (bpp - 1u) || off + bpp - 1u > z_limit() {
        return 0xFFFFFFFFu;
    }
    let a = z_base() + off;
    if !in_ram(a, bpp) {
        return 0xFFFFFFFFu;
    }
    return a;
}

// Depth and stencil of a zeta word.
fn decode_zeta(v: u32, bpp: u32) -> vec2<u32> {
    if bpp == 2u {
        return vec2<u32>(v & 0xFFFFu, 0u);
    }
    return vec2<u32>(v >> 8u, v & 0xFFu);
}

fn decode_color(v: u32) -> vec4<f32> {
    if color_bpp() == 4u {
        let c = vec4<u32>((v >> 16u) & 0xFFu, (v >> 8u) & 0xFFu, v & 0xFFu, v >> 24u);
        return vec4<f32>(c) / 255.0;
    }
    if (s_format() & 0xFu) == 3u {
        return vec4<f32>(f32((v >> 11u) & 31u) / 31.0, f32((v >> 5u) & 63u) / 63.0,
            f32(v & 31u) / 31.0, 1.0);
    }
    return vec4<f32>(f32((v >> 10u) & 31u) / 31.0, f32((v >> 5u) & 31u) / 31.0,
        f32(v & 31u) / 31.0, 1.0);
}

fn quantize(v: f32, max: f32) -> u32 {
    return to_u32(rround(clamp(v, 0.0, 1.0) * max));
}

fn encode_color(c: vec4<f32>) -> u32 {
    if color_bpp() == 4u {
        return (quantize(c.a, 255.0) << 24u) | (quantize(c.r, 255.0) << 16u)
            | (quantize(c.g, 255.0) << 8u) | quantize(c.b, 255.0);
    }
    if (s_format() & 0xFu) == 3u {
        return ((quantize(c.r, 31.0) << 11u) | (quantize(c.g, 63.0) << 5u) | quantize(c.b, 31.0))
            & 0xFFFFu;
    }
    return ((quantize(c.r, 31.0) << 10u) | (quantize(c.g, 31.0) << 5u) | quantize(c.b, 31.0))
        & 0xFFFFu;
}

// ---- Triangles ------------------------------------------------------------

// A vertex's position on the screen.
struct Vertex {
    x: f32,
    y: f32,
}

// A vertex's position: for the coverage test, done as the software
// renderer does it.
fn load_position(t: u32, k: u32) -> Vertex {
    let b = TRIS + t * TRI_WORDS + POSITIONS + 2u * k;
    var v: Vertex;
    v.x = fword(b);
    v.y = fword(b + 1u);
    return v;
}

// A triangle's plane `k` (see `P_*`): its gradient along x and y, and its
// value at the first vertex.
fn plane(t: u32, k: u32) -> vec3<f32> {
    let o = TRIS + t * TRI_WORDS + PLANES + 3u * k;
    return vec3<f32>(fword(o), fword(o + 1u), fword(o + 2u));
}

// A plane at (dx, dy) from the first vertex.
fn on(p: vec3<f32>, dx: f32, dy: f32) -> f32 {
    return p.x * dx + p.y * dy + p.z;
}

// Four planes from `k` at (dx, dy).
fn on4(t: u32, k: u32, dx: f32, dy: f32) -> vec4<f32> {
    return vec4<f32>(on(plane(t, k), dx, dy), on(plane(t, k + 1u), dx, dy),
        on(plane(t, k + 2u), dx, dy), on(plane(t, k + 3u), dx, dy));
}

// 1 over Q, the perspective denominator (1 where it is 0).
fn over(q: f32) -> f32 {
    return select(1.0 / q, 1.0, q == 0.0);
}


fn edge(p: Vertex, q: Vertex, x: f32, y: f32) -> f32 {
    return (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x);
}

fn top_left(p: Vertex, q: Vertex) -> bool {
    return (p.y == q.y && q.x < p.x) || q.y < p.y;
}

fn inside(p: Vertex, q: Vertex, x: f32, y: f32) -> bool {
    let e = edge(p, q, x, y);
    return e > 0.0 || (e == 0.0 && top_left(p, q));
}

// One shader for every draw: the units' setup comes from the job.
fn fixed_unit(u: u32) -> u32 {
    return 0u;
}

// #include lib/shading.wgsl

// ---- Per-fragment tests and blending --------------------------------------

fn fr(i: u32) -> u32 {
    return word(FRAGMENT + i);
}

fn alpha_test() -> bool { return fr(0u) != 0u; }
fn alpha_func() -> u32 { return fr(1u); }
fn alpha_ref() -> u32 { return fr(2u); }
fn blend_on() -> bool { return fr(3u) != 0u; }
fn sfactor() -> u32 { return fr(4u); }
fn dfactor() -> u32 { return fr(5u); }
fn blend_color() -> u32 { return fr(6u); }
fn equation() -> u32 { return fr(7u); }
fn depth_test() -> bool { return fr(8u) != 0u; }
fn depth_func() -> u32 { return fr(9u); }
fn depth_write() -> bool { return fr(10u) != 0u; }
fn stencil_test() -> bool { return fr(11u) != 0u; }
fn stencil_write() -> u32 { return fr(12u); }
fn stencil_func() -> u32 { return fr(13u); }
fn stencil_ref() -> u32 { return fr(14u); }
fn stencil_mask() -> u32 { return fr(15u); }
fn stencil_op_word(i: u32) -> u32 { return fr(16u + i); }
fn color_mask() -> u32 { return fr(19u); }

fn compare(func: u32, a: u32, b: u32) -> bool {
    switch func & 7u {
        case 0u: { return false; }
        case 1u: { return a < b; }
        case 2u: { return a == b; }
        case 3u: { return a <= b; }
        case 4u: { return a > b; }
        case 5u: { return a != b; }
        case 6u: { return a >= b; }
        default: { return true; }
    }
}

fn stencil_op(o: u32, s: u32) -> u32 {
    var v = s;
    switch o {
        case 0u: { v = 0u; }
        case 0x1E01u: { v = stencil_ref(); }
        case 0x1E02u: { v = min(s + 1u, 0xFFu); }
        case 0x1E03u: { v = select(s - 1u, 0u, s == 0u); }
        case 0x150Au: { v = ~s & 0xFFu; }
        case 0x8507u: { v = (s + 1u) & 0xFFu; }
        case 0x8508u: { v = (s - 1u) & 0xFFu; }
        default: {}
    }
    let w = stencil_write();
    return (s & ~w) | (v & w);
}

// Whether the fragment fails the stencil or depth test before shading;
// 2 when that cannot be decided early (see `Fragment::fails_early`).
fn fails_early(z: u32, has_zeta: bool, zeta: vec2<u32>) -> u32 {
    if alpha_test() && stencil_test() {
        return 2u;
    }
    if !has_zeta {
        return 0u;
    }
    let m = stencil_mask();
    let stencil_fails =
        stencil_test() && !compare(stencil_func(), stencil_ref() & m, zeta.y & m);
    return select(0u, 1u, stencil_fails || (depth_test() && !compare(depth_func(), z, zeta.x)));
}

struct Outcome {
    // Bit 0: stencil changes; bit 1: depth written; bit 2: colour kept.
    flags: u32,
    stencil: u32,
    depth: u32,
}

fn test(src: vec4<f32>, z: u32, has_zeta: bool, zeta: vec2<u32>) -> Outcome {
    var out = Outcome(0u, 0u, 0u);
    if alpha_test() {
        let a = to_u32(rround(clamp(src.a, 0.0, 1.0) * 255.0));
        if !compare(alpha_func(), a, alpha_ref()) {
            return out;
        }
    }
    if has_zeta {
        let m = stencil_mask();
        if stencil_test() && !compare(stencil_func(), stencil_ref() & m, zeta.y & m) {
            let s = stencil_op(stencil_op_word(0u), zeta.y);
            if s != zeta.y {
                out.flags = out.flags | 1u;
                out.stencil = s;
            }
            return out;
        }
        if depth_test() && !compare(depth_func(), z, zeta.x) {
            if stencil_test() {
                let s = stencil_op(stencil_op_word(1u), zeta.y);
                if s != zeta.y {
                    out.flags = out.flags | 1u;
                    out.stencil = s;
                }
            }
            return out;
        }
        if stencil_test() {
            let s = stencil_op(stencil_op_word(2u), zeta.y);
            if s != zeta.y {
                out.flags = out.flags | 1u;
                out.stencil = s;
            }
        }
        if depth_test() && depth_write() {
            out.flags = out.flags | 2u;
            out.depth = z;
        }
    }
    out.flags = out.flags | 4u;
    return out;
}

fn factor(f: u32, i: u32, src: vec4<f32>, dst: vec4<f32>, constant: vec4<f32>) -> f32 {
    switch f {
        case 0u: { return 0.0; }
        case 1u: { return 1.0; }
        case 0x300u: { return src[i]; }
        case 0x301u: { return 1.0 - src[i]; }
        case 0x302u: { return src.a; }
        case 0x303u: { return 1.0 - src.a; }
        case 0x304u: { return dst.a; }
        case 0x305u: { return 1.0 - dst.a; }
        case 0x306u: { return dst[i]; }
        case 0x307u: { return 1.0 - dst[i]; }
        case 0x308u: {
            if i == 3u {
                return 1.0;
            }
            return min(src.a, 1.0 - dst.a);
        }
        case 0x8001u: { return constant[i]; }
        case 0x8002u: { return 1.0 - constant[i]; }
        case 0x8003u: { return constant.a; }
        case 0x8004u: { return 1.0 - constant.a; }
        default: { return 1.0; }
    }
}

fn blend(src: vec4<f32>, dst: vec4<f32>) -> vec4<f32> {
    if !blend_on() {
        return src;
    }
    let constant = argb(blend_color());
    var out = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let s = src[i] * factor(sfactor(), i, src, dst, constant);
        let d = dst[i] * factor(dfactor(), i, src, dst, constant);
        var v = s + d;
        switch equation() {
            case 0x8007u: { v = min(src[i], dst[i]); }
            case 0x8008u: { v = max(src[i], dst[i]); }
            case 0x800Au: { v = s - d; }
            case 0x800Bu: { v = d - s; }
            default: {}
        }
        out[i] = clamp(v, 0.0, 1.0);
    }
    return out;
}

// ---- The pixel ------------------------------------------------------------

fn tri_word(t: u32, i: u32) -> u32 {
    return word(TRIS + t * TRI_WORDS + i);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let width = word(HEADER + 3u);
    let height = word(HEADER + 4u);
    let across = word(HEADER + 5u);
    let bins = word(HEADER + 6u);
    let n = imm.first + id.x;
    let tile = n / 64u;
    let tx = (tile % max(across, 1u)) * 8u + n % 8u;
    let ty = (tile / max(across, 1u)) * 8u + (n % 64u) / 8u;
    if width == 0u || tx >= width || ty >= height {
        return;
    }
    let x = bitcast<i32>(word(HEADER + 1u)) + i32(tx);
    let y = bitcast<i32>(word(HEADER + 2u)) + i32(ty);
    let px = f32(x) + 0.5;
    let py = f32(y) + 0.5;
    // The triangles whose boxes touch this tile, in draw order.
    let tiles = across * ((height + 7u) / 8u);
    let lists = bins + tiles + 1u;
    let first_tri = word(bins + tile);
    let last_tri = word(bins + tile + 1u);
    let z_max_default = select(f32(0xFFFFFFu), f32(0xFFFFu), z_format() == 1u);
    var z_max = z_max_default;
    if word(SHADER + 11u) != 0u {
        z_max = fword(SHADER + 10u);
    }
    let clip_min = fword(SHADER + 9u);
    let fog_on = word(SHADER + 4u) != 0u;
    let zbpp = zeta_bpp();
    for (var k = first_tri; k < last_tri; k++) {
        let t = word(lists + k);
        let min_x = bitcast<i32>(tri_word(t, 1u));
        let max_x = bitcast<i32>(tri_word(t, 2u));
        let min_y = bitcast<i32>(tri_word(t, 3u));
        let max_y = bitcast<i32>(tri_word(t, 4u));
        if x < min_x || x > max_x || y < min_y || y > max_y {
            continue;
        }
        {
            let a = load_position(t, 0u);
            let b = load_position(t, 1u);
            let c = load_position(t, 2u);
            if !(inside(b, c, px, py) && inside(c, a, px, py) && inside(a, b, px, py)) {
                continue;
            }
        }
        // The planes, from the first vertex.
        let first = load_position(t, 0u);
        let dx = px - first.x;
        let dy = py - first.y;
        let depth = on(plane(t, P_Z), dx, dy);

        // The zeta pixel.
        let za = zeta_at(x, y);
        let has_zeta = za != 0xFFFFFFFFu;
        var zeta = vec2<u32>(0u, 0u);
        if has_zeta {
            zeta = decode_zeta(rd(za, zbpp), zbpp);
        }
        let z = to_u32(rround(clamp(depth, clip_min, z_max)));
        var lit = false;
        var color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if fails_early(z, has_zeta, zeta) != 1u {
            lit = true;
            // The attributes this draw uses: each plane over Q's.
            let qp = plane(t, P_Q);
            let inv = over(on(qp, dx, dy));
            var f: Frag;
            f.color = on4(t, P_COLOR, dx, dy) * inv;
            f.specular = vec4<f32>(0.0);
            if programmed() {
                f.specular = on4(t, P_SPECULAR, dx, dy) * inv;
            }
            f.fog = 0.0;
            if fog_on {
                f.fog = on(plane(t, P_FOG), dx, dy) * inv;
            }
            f.lod = vec4<f32>(0.0);
            for (var u = 0u; u < 4u; u++) {
                let sampled = samples(u);
                if !sampled && stage_mode(u) != PASSTHRU {
                    continue;
                }
                let k = P_TEX + 4u * u;
                f.tex[u] = on4(t, k, dx, dy) * inv;
                if sampled {
                    // The level of detail, from the coordinates a pixel
                    // across and a pixel down.
                    let right = on4(t, k, dx + 1.0, dy) * over(on(qp, dx + 1.0, dy));
                    let below = on4(t, k, dx, dy + 1.0) * over(on(qp, dx, dy + 1.0));
                    let sc = u_scale(u);
                    let lx = length(vec2<f32>((right.x - f.tex[u].x) * sc.x,
                        (right.y - f.tex[u].y) * sc.y));
                    let ly = length(vec2<f32>((below.x - f.tex[u].x) * sc.x,
                        (below.y - f.tex[u].y) * sc.y));
                    f.lod[u] = log2(max(max(lx, ly), 1e-12));
                }
            }
            var textures: array<vec4<f32>, 4>;
            for (var u = 0u; u < 4u; u++) {
                if stage_mode(u) == PASSTHRU {
                    textures[u] = clamp(f.tex[u], vec4<f32>(0.0), vec4<f32>(1.0));
                } else if samples(u) {
                    textures[u] = sample_unit(u, f);
                } else {
                    textures[u] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
                }
            }
            var fog = 1.0;
            if fog_on {
                fog = fog_factor(f.fog);
            }
            color = f.color;
            if programmed() {
                color = combine(color, f.specular, textures, fog);
            } else {
                if samples(0u) {
                    color = color * textures[0];
                }
                let fog_color = argb(fog_word());
                color = vec4<f32>(fog_color.rgb + (color.rgb - fog_color.rgb) * fog, color.a);
            }
        }

        // Tests, then the zeta and colour writes.
        let out = test(color, z, has_zeta, zeta);
        if (out.flags & 3u) != 0u && has_zeta {
            var depth_out = zeta.x;
            var stencil_out = zeta.y;
            if (out.flags & 2u) != 0u {
                depth_out = out.depth;
            }
            if (out.flags & 1u) != 0u {
                stencil_out = out.stencil;
            }
            if zbpp == 2u {
                if (out.flags & 2u) != 0u {
                    wr(za, 2u, depth_out & 0xFFFFu);
                }
            } else {
                wr(za, 4u, ((depth_out & 0xFFFFFFu) << 8u) | (stencil_out & 0xFFu));
            }
        }
        if (out.flags & 4u) == 0u || !lit {
            continue;
        }
        let ca = color_at(x, y);
        if ca == 0xFFFFFFFFu {
            continue;
        }
        let bpp = color_bpp();
        let dst = decode_color(rd(ca, bpp));
        let blended = blend(color, dst);
        let m = color_mask();
        let writes = vec4<bool>((m & 0x10000u) != 0u, (m & 0x100u) != 0u, (m & 1u) != 0u,
            (m & 0x1000000u) != 0u);
        let result = select(dst, blended, writes);
        wr(ca, bpp, encode_color(result));
    }
}
