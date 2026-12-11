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

const HEADER: u32 = 0u;
const SURFACE: u32 = 16u;
const SHADER: u32 = 32u;
const FRAGMENT: u32 = 48u;
const COMBINERS: u32 = 72u;
const UNITS: u32 = 128u;
const UNIT_WORDS: u32 = 64u;
const TRIS: u32 = 384u;
const TRI_WORDS: u32 = 96u;
// In a triangle: the vertices' x and y, then the planes, in this order.
const POSITIONS: u32 = 8u;
const PLANES: u32 = 14u;
const P_Z: u32 = 0u;
const P_Q: u32 = 1u;
const P_COLOR: u32 = 2u;
const P_SPECULAR: u32 = 6u;
const P_FOG: u32 = 10u;
const P_TEX: u32 = 11u;

// Texture stage modes.
const PROJECT2D: u32 = 1u;
const PROJECT3D: u32 = 2u;
const CUBEMAP: u32 = 3u;
const PASSTHRU: u32 = 4u;

fn word(i: u32) -> u32 {
    return job[i];
}

fn fword(i: u32) -> f32 {
    return bitcast<f32>(job[i]);
}

// ---- Rust's numeric conversions -------------------------------------------

fn rround(x: f32) -> f32 {
    return sign(x) * floor(abs(x) + 0.5);
}

fn to_u32(x: f32) -> u32 {
    if !(x > 0.0) {
        return 0u;
    }
    if x >= 4294967040.0 {
        return 0xFFFFFFFFu;
    }
    return u32(x);
}

fn to_i32(x: f32) -> i32 {
    if x != x {
        return 0;
    }
    if x >= 2147483520.0 {
        return 2147483647;
    }
    if x <= -2147483648.0 {
        return -2147483647 - 1;
    }
    return i32(x);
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

// The bit-interleaved (Morton) offset of texel (x, y), x first.
fn swizzle(x: u32, y: u32, w: u32, h: u32) -> u32 {
    var offset = 0u;
    var bit = 0u;
    var mask = 1u;
    while mask < w || mask < h {
        if mask < w {
            if (x & mask) != 0u {
                offset = offset | (1u << bit);
            }
            bit += 1u;
        }
        if mask < h {
            if (y & mask) != 0u {
                offset = offset | (1u << bit);
            }
            bit += 1u;
        }
        mask = mask << 1u;
    }
    return offset;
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

struct Frag {
    color: vec4<f32>,
    specular: vec4<f32>,
    tex: array<vec4<f32>, 4>,
    lod: vec4<f32>,
    fog: f32,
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

// ---- Texture units --------------------------------------------------------

fn u_word(u: u32, i: u32) -> u32 {
    return word(UNITS + u * UNIT_WORDS + i);
}

fn u_offset(u: u32) -> u32 { return u_word(u, 0u); }
fn u_format(u: u32) -> u32 { return u_word(u, 1u); }
fn u_address(u: u32) -> u32 { return u_word(u, 2u); }
fn u_control0(u: u32) -> u32 { return u_word(u, 3u); }
fn u_control1(u: u32) -> u32 { return u_word(u, 4u); }
fn u_filter(u: u32) -> u32 { return u_word(u, 5u); }
fn u_rect(u: u32) -> u32 { return u_word(u, 6u); }
fn u_palette(u: u32) -> u32 { return u_word(u, 7u); }
fn u_border(u: u32) -> u32 { return u_word(u, 8u); }
fn u_face_stride(u: u32) -> u32 { return u_word(u, 9u); }

// Level `l`'s width, height and byte offset.
fn u_level(u: u32, l: u32) -> vec3<u32> {
    let i = 10u + min(l, 16u) * 3u;
    return vec3<u32>(u_word(u, i), u_word(u, i + 1u), u_word(u, i + 2u));
}

fn u_color(u: u32) -> u32 {
    return (u_format(u) >> 8u) & 0xFFu;
}

// Layouts: 0 swizzled, 1 linear, 2 compressed, 3 not sampleable; with the
// bytes per texel in the high half.
const SWIZZLED: u32 = 0u;
const LINEAR: u32 = 1u;
const COMPRESSED: u32 = 2u;
const NONE: u32 = 3u;

fn tex_layout(color: u32) -> vec2<u32> {
    switch color {
        case 0x00u, 0x01u, 0x0Bu, 0x19u: { return vec2<u32>(SWIZZLED, 1u); }
        case 0x02u, 0x03u, 0x04u, 0x05u, 0x1Au: { return vec2<u32>(SWIZZLED, 2u); }
        case 0x06u, 0x07u: { return vec2<u32>(SWIZZLED, 4u); }
        case 0x0Cu, 0x0Eu, 0x0Fu: { return vec2<u32>(COMPRESSED, 0u); }
        case 0x13u, 0x1Bu, 0x1Fu: { return vec2<u32>(LINEAR, 1u); }
        case 0x10u, 0x11u, 0x1Cu, 0x1Du, 0x20u: { return vec2<u32>(LINEAR, 2u); }
        case 0x12u, 0x1Eu: { return vec2<u32>(LINEAR, 4u); }
        case 0x2Cu: { return vec2<u32>(SWIZZLED, 2u); }
        case 0x2Eu: { return vec2<u32>(LINEAR, 4u); }
        case 0x30u: { return vec2<u32>(LINEAR, 2u); }
        default: { return vec2<u32>(NONE, 0u); }
    }
}

fn u_enabled(u: u32) -> bool {
    return (u_control0(u) & (1u << 30u)) != 0u && tex_layout(u_color(u)).x != NONE;
}

fn u_unnormalized(u: u32) -> bool {
    return tex_layout(u_color(u)).x == LINEAR;
}

fn u_cube(u: u32) -> bool {
    return (u_format(u) & 4u) != 0u;
}

// A depth format's stored depth and largest depth (x < 0: not depth).
fn stored_depth(color: u32, raw: u32) -> vec2<f32> {
    switch color {
        case 0x2Eu: { return vec2<f32>(f32(raw >> 8u), f32(0xFFFFFFu)); }
        case 0x30u, 0x2Cu: { return vec2<f32>(f32(raw & 0xFFFFu), f32(0xFFFFu)); }
        default: { return vec2<f32>(-1.0, 0.0); }
    }
}

fn u_depth(u: u32) -> bool {
    let c = u_color(u);
    return c == 0x2Eu || c == 0x30u || c == 0x2Cu;
}

fn u_levels(u: u32) -> u32 {
    if u_unnormalized(u) {
        return 1u;
    }
    return max((u_format(u) >> 16u) & 0xFu, 1u);
}

fn u_size(u: u32) -> vec2<u32> {
    if u_unnormalized(u) {
        let r = u_rect(u);
        return vec2<u32>(max(r >> 16u, 1u), max(r & 0xFFFFu, 1u));
    }
    return vec2<u32>(1u << ((u_format(u) >> 20u) & 0xFu), 1u << ((u_format(u) >> 24u) & 0xFu));
}

fn u_scale(u: u32) -> vec2<f32> {
    if u_unnormalized(u) {
        return vec2<f32>(1.0, 1.0);
    }
    return vec2<f32>(u_size(u));
}

fn ch(v: u32, bits: u32) -> f32 {
    return f32(v) / f32((1u << bits) - 1u);
}

fn decode_texel(color: u32, raw: u32) -> vec4<f32> {
    let b0 = ch(raw & 0xFFu, 8u);
    switch color {
        case 0x00u, 0x13u: { return vec4<f32>(b0, b0, b0, 1.0); }
        case 0x01u, 0x1Bu: { return vec4<f32>(b0); }
        case 0x02u, 0x10u: {
            return vec4<f32>(ch((raw >> 10u) & 31u, 5u), ch((raw >> 5u) & 31u, 5u),
                ch(raw & 31u, 5u), ch((raw >> 15u) & 1u, 1u));
        }
        case 0x03u, 0x1Cu: {
            return vec4<f32>(ch((raw >> 10u) & 31u, 5u), ch((raw >> 5u) & 31u, 5u),
                ch(raw & 31u, 5u), 1.0);
        }
        case 0x04u, 0x1Du: {
            return vec4<f32>(ch((raw >> 8u) & 15u, 4u), ch((raw >> 4u) & 15u, 4u),
                ch(raw & 15u, 4u), ch((raw >> 12u) & 15u, 4u));
        }
        case 0x05u, 0x11u: {
            return vec4<f32>(ch((raw >> 11u) & 31u, 5u), ch((raw >> 5u) & 63u, 6u),
                ch(raw & 31u, 5u), 1.0);
        }
        case 0x06u, 0x12u: {
            return vec4<f32>(ch((raw >> 16u) & 0xFFu, 8u), ch((raw >> 8u) & 0xFFu, 8u), b0,
                ch((raw >> 24u) & 0xFFu, 8u));
        }
        case 0x07u, 0x1Eu: {
            return vec4<f32>(ch((raw >> 16u) & 0xFFu, 8u), ch((raw >> 8u) & 0xFFu, 8u), b0, 1.0);
        }
        case 0x19u, 0x1Fu: { return vec4<f32>(0.0, 0.0, 0.0, b0); }
        case 0x1Au, 0x20u: { return vec4<f32>(b0, b0, b0, ch((raw >> 8u) & 0xFFu, 8u)); }
        default: {
            let d = stored_depth(color, raw);
            if d.x < 0.0 {
                return vec4<f32>(0.0, 0.0, 0.0, 1.0);
            }
            return vec4<f32>(d.x / d.y);
        }
    }
}

fn rgb565(v: u32) -> vec3<f32> {
    return vec3<f32>(ch((v >> 11u) & 31u, 5u), ch((v >> 5u) & 63u, 6u), ch(v & 31u, 5u));
}

fn dxt(base: u32, color: u32, w: u32, x: u32, y: u32) -> vec4<f32> {
    var block = 16u;
    if color == 0x0Cu {
        block = 8u;
    }
    let per_row = (w + 3u) / 4u;
    let at = base + ((y / 4u) * per_row + x / 4u) * block;
    if !in_ram(at, block) {
        return vec4<f32>(0.0);
    }
    let i = (y % 4u) * 4u + x % 4u;
    var colors = at;
    if color != 0x0Cu {
        colors = at + 8u;
    }
    let c0 = rdt(colors, 2u);
    let c1 = rdt(colors + 2u, 2u);
    let a = rgb565(c0);
    let b = rgb565(c1);
    let index = (rdt(colors + 4u, 4u) >> (2u * i)) & 3u;
    let punch = color == 0x0Cu && c0 <= c1;
    var rgb = vec3<f32>(0.0);
    var alpha = 0.0;
    if index == 0u {
        rgb = a;
        alpha = 1.0;
    } else if index == 1u {
        rgb = b;
        alpha = 1.0;
    } else if index == 2u && !punch {
        rgb = a + (b - a) * (1.0 / 3.0);
        alpha = 1.0;
    } else if index == 3u && !punch {
        rgb = a + (b - a) * (2.0 / 3.0);
        alpha = 1.0;
    } else if index == 2u {
        rgb = a + (b - a) * 0.5;
        alpha = 1.0;
    }
    if color == 0x0Eu {
        let lo = rdt(at, 4u);
        let hi = rdt(at + 4u, 4u);
        let shift = 4u * i;
        var bits = 0u;
        if shift < 32u {
            bits = lo >> shift;
        } else {
            bits = hi >> (shift - 32u);
        }
        alpha = ch(bits & 15u, 4u);
    } else if color == 0x0Fu {
        let a0b = rdt(at, 1u);
        let a1b = rdt(at + 1u, 1u);
        let a0 = f32(a0b) / 255.0;
        let a1 = f32(a1b) / 255.0;
        // 48 bits of 3-bit indices from byte 2.
        let lo = rdt(at + 2u, 4u);
        let hi = rdt(at + 6u, 2u);
        let shift = 3u * i;
        var k = 0u;
        if shift + 3u <= 32u {
            k = (lo >> shift) & 7u;
        } else if shift >= 32u {
            k = (hi >> (shift - 32u)) & 7u;
        } else {
            k = ((lo >> shift) | (hi << (32u - shift))) & 7u;
        }
        if k == 0u {
            alpha = a0;
        } else if k == 1u {
            alpha = a1;
        } else if a0b > a1b {
            alpha = a0 + (a1 - a0) * (f32(k - 1u) / 7.0);
        } else if k == 6u {
            alpha = 0.0;
        } else if k == 7u {
            alpha = 1.0;
        } else {
            alpha = a0 + (a1 - a0) * (f32(k - 1u) / 5.0);
        }
    }
    return vec4<f32>(rgb, alpha);
}

fn border(v: u32) -> vec4<f32> {
    return decode_texel(0x06u, v);
}

// An address mode applied to texel coordinate `c` of a level `n` wide;
// -1 for the border colour.
fn address_mode(mode: u32, c: i32, n: u32) -> i32 {
    let ni = i32(n);
    switch mode {
        case 1u: {
            return ((c % ni) + ni) % ni;
        }
        case 2u: {
            let m = ((c % (2 * ni)) + 2 * ni) % (2 * ni);
            if m < ni {
                return m;
            }
            return 2 * ni - 1 - m;
        }
        case 4u: {
            if c < 0 || c >= ni {
                return -1;
            }
            return c;
        }
        default: {
            return clamp(c, 0, ni - 1);
        }
    }
}

fn dma_base(i: u32) -> u32 {
    return word(SHADER + 2u + i);
}

// Where a texel is: (base, width, x, y), or base 0xFFFFFFFF for the
// border.
fn locate(u: u32, face: u32, level: u32, x: i32, y: i32) -> vec4<u32> {
    let lv = u_level(u, level);
    var mu = u_address(u) & 0xFu;
    var mv = (u_address(u) >> 8u) & 0xFu;
    if u_cube(u) {
        mu = 3u;
        mv = 3u;
    }
    let ax = address_mode(mu, x, lv.x);
    let ay = address_mode(mv, y, lv.y);
    if ax < 0 || ay < 0 {
        return vec4<u32>(0xFFFFFFFFu, 0u, 0u, 0u);
    }
    var dma = 0u;
    if (u_format(u) & 3u) == 2u {
        dma = 1u;
    }
    let base = dma_base(dma) + u_offset(u) + face * u_face_stride(u) + lv.z;
    return vec4<u32>(base, lv.x, u32(ax), u32(ay));
}

// A texel's raw bits; x > 0xFFFF (bit 16 of the high half) when off RAM.
fn raw_texel(u: u32, at: vec4<u32>, h: u32) -> vec2<u32> {
    let lay = tex_layout(u_color(u));
    var index = 0u;
    if lay.x == SWIZZLED {
        index = swizzle(at.z, at.w, at.y, h) * lay.y;
    } else {
        index = at.w * (u_control1(u) >> 16u) + at.z * lay.y;
    }
    let a = at.x + index;
    if !in_ram(a, lay.y) {
        return vec2<u32>(0u, 1u);
    }
    return vec2<u32>(rdt(a, lay.y), 0u);
}

fn texel(u: u32, face: u32, level: u32, x: i32, y: i32) -> vec4<f32> {
    let at = locate(u, face, level, x, y);
    if at.x == 0xFFFFFFFFu {
        return border(u_border(u));
    }
    let h = u_level(u, level).y;
    let color = u_color(u);
    if tex_layout(color).x == COMPRESSED {
        return dxt(at.x, color, at.y, at.z, at.w);
    }
    let raw = raw_texel(u, at, h);
    if raw.y != 0u {
        return vec4<f32>(0.0);
    }
    if color == 0x0Bu {
        let p = u_palette(u);
        let pal = dma_base(p & 1u) + (p & ~0x3Fu) + raw.x * 4u;
        if !in_ram(pal, 4u) {
            return vec4<f32>(0.0);
        }
        return decode_texel(0x06u, rdt(pal, 4u));
    }
    return decode_texel(color, raw.x);
}

fn bilerp(t00: vec4<f32>, t10: vec4<f32>, t01: vec4<f32>, t11: vec4<f32>, fx: f32, fy: f32)
    -> vec4<f32> {
    let top = t00 + (t10 - t00) * fx;
    let bottom = t01 + (t11 - t01) * fx;
    return top + (bottom - top) * fy;
}

fn sample_level(u: u32, face: u32, level: u32, s: f32, t: f32, tent: bool) -> vec4<f32> {
    let lv = u_level(u, level);
    var uu = s;
    var vv = t;
    if !u_unnormalized(u) {
        uu = s * f32(lv.x);
        vv = t * f32(lv.y);
    }
    // The texel nearest, or the four around (in the order bilerp takes
    // them), fetched in one loop: `texel` is big, and one call of it keeps
    // the shader small.
    var xi = 0;
    var yi = 0;
    var fx = 0.0;
    var fy = 0.0;
    var n = 1u;
    if !tent {
        xi = to_i32(floor(uu));
        yi = to_i32(floor(vv));
    } else {
        let uc = uu - 0.5;
        let vc = vv - 0.5;
        let x0 = floor(uc);
        let y0 = floor(vc);
        fx = uc - x0;
        fy = vc - y0;
        xi = to_i32(x0);
        yi = to_i32(y0);
        n = 4u;
    }
    var near: array<vec4<f32>, 4>;
    for (var i = 0u; i < n; i++) {
        near[i] = texel(u, face, level, xi + i32(i & 1u), yi + i32(i >> 1u));
    }
    if !tent {
        return near[0];
    }
    return bilerp(near[0], near[1], near[2], near[3], fx, fy);
}

fn sample_face(u: u32, face: u32, s: f32, t: f32, lod_in: f32) -> vec4<f32> {
    let filt = u_filter(u);
    let bias = bitcast<i32>((filt & 0x1FFFu) << 19u) >> 19u;
    let lod = lod_in + f32(bias) / 256.0;
    // The levels to sample (one, or two blended by `frac`) and the filter,
    // then one loop over them: `sample_level` is called once.
    var levels = vec2<u32>(0u, 0u);
    var count = 1u;
    var frac = 0.0;
    var tent = false;
    if lod <= 0.0 {
        tent = ((filt >> 24u) & 0xFu) == 2u;
    } else {
        let last = u_levels(u) - 1u;
        let minify = (filt >> 16u) & 0xFFu;
        tent = minify == 2u || minify == 4u || minify == 6u || minify == 7u;
        if minify == 3u || minify == 4u {
            levels.x = min(to_u32(rround(lod)), last);
        } else if minify == 5u || minify == 6u {
            let l0 = min(to_u32(floor(lod)), last);
            let l1 = min(l0 + 1u, last);
            frac = lod - floor(lod);
            if l0 == l1 {
                frac = 0.0;
            }
            levels = vec2<u32>(l0, l1);
            count = 2u;
        }
    }
    var sampled: array<vec4<f32>, 2>;
    for (var i = 0u; i < count; i++) {
        sampled[i] = sample_level(u, face, levels[i], s, t, tent);
    }
    if count == 1u {
        return sampled[0];
    }
    let a = sampled[0];
    let b = sampled[1];
    return a + (b - a) * frac;
}

// The cube face a direction points at, and its 0–1 coordinates on it.
fn cube_face(d: vec3<f32>) -> vec3<f32> {
    let a = abs(d);
    var face = 0.0;
    var sc = 0.0;
    var tc = 0.0;
    var ma = 0.0;
    if a.x >= a.y && a.x >= a.z {
        ma = a.x;
        if d.x >= 0.0 {
            face = 0.0;
            sc = -d.z;
            tc = -d.y;
        } else {
            face = 1.0;
            sc = d.z;
            tc = -d.y;
        }
    } else if a.y >= a.z {
        ma = a.y;
        if d.y >= 0.0 {
            face = 2.0;
            sc = d.x;
            tc = d.z;
        } else {
            face = 3.0;
            sc = d.x;
            tc = -d.z;
        }
    } else {
        ma = a.z;
        if d.z >= 0.0 {
            face = 4.0;
            sc = d.x;
            tc = -d.y;
        } else {
            face = 5.0;
            sc = -d.x;
            tc = -d.y;
        }
    }
    if ma == 0.0 {
        return vec3<f32>(face, 0.5, 0.5);
    }
    return vec3<f32>(face, (sc / ma + 1.0) / 2.0, (tc / ma + 1.0) / 2.0);
}

fn shadow_passes(func: u32, stored: f32, reference: f32) -> bool {
    switch func & 7u {
        case 0u: { return false; }
        case 1u: { return stored < reference; }
        case 2u: { return stored == reference; }
        case 3u: { return stored <= reference; }
        case 4u: { return stored > reference; }
        case 5u: { return stored != reference; }
        case 6u: { return stored >= reference; }
        default: { return true; }
    }
}

fn shadow_test(u: u32, x: i32, y: i32, h: u32, reference: f32, func: u32) -> f32 {
    let at = locate(u, 0u, 0u, x, y);
    if at.x == 0xFFFFFFFFu {
        return 1.0;
    }
    let raw = raw_texel(u, at, h);
    if raw.y != 0u {
        return 1.0;
    }
    let d = stored_depth(u_color(u), raw.x);
    if d.x < 0.0 {
        return 1.0;
    }
    let r = clamp(reference, 0.0, d.y);
    return select(0.0, 1.0, shadow_passes(func, d.x, r));
}

fn shadow(u: u32, s: f32, t: f32, reference: f32, func: u32) -> f32 {
    let lv = u_level(u, 0u);
    var uu = s;
    var vv = t;
    if !u_unnormalized(u) {
        uu = s * f32(lv.x);
        vv = t * f32(lv.y);
    }
    if ((u_filter(u) >> 24u) & 0xFu) != 2u {
        return shadow_test(u, to_i32(floor(uu)), to_i32(floor(vv)), lv.y, reference, func);
    }
    let uc = uu - 0.5;
    let vc = vv - 0.5;
    let x0 = floor(uc);
    let y0 = floor(vc);
    let fx = uc - x0;
    let fy = vc - y0;
    let xi = to_i32(x0);
    let yi = to_i32(y0);
    let c00 = vec4<f32>(shadow_test(u, xi, yi, lv.y, reference, func));
    let c10 = vec4<f32>(shadow_test(u, xi + 1, yi, lv.y, reference, func));
    let c01 = vec4<f32>(shadow_test(u, xi, yi + 1, lv.y, reference, func));
    let c11 = vec4<f32>(shadow_test(u, xi + 1, yi + 1, lv.y, reference, func));
    return bilerp(c00, c10, c01, c11, fx, fy).x;
}

// ---- Shading --------------------------------------------------------------

fn stages() -> u32 { return word(SHADER + 0u); }
fn shadow_func() -> u32 { return word(SHADER + 1u); }

fn stage_mode(u: u32) -> u32 {
    return (stages() >> (5u * u)) & 0x1Fu;
}

fn samples(u: u32) -> bool {
    let m = stage_mode(u);
    return (m == PROJECT2D || m == PROJECT3D || m == CUBEMAP) && u_enabled(u);
}

fn sample_unit(u: u32, f: Frag) -> vec4<f32> {
    let c = f.tex[u];
    let mode = stage_mode(u);
    // One call of `sample_face`, for a cube map's face or the plane.
    var face = 0u;
    var s = 0.0;
    var t = 0.0;
    var lod = 0.0;
    if mode == CUBEMAP || u_cube(u) {
        let fc = cube_face(c.xyz);
        face = u32(fc.x);
        s = fc.y;
        t = fc.z;
    } else {
        var q = c.w;
        if q == 0.0 {
            q = 1.0;
        }
        if mode == PROJECT3D && u_depth(u) {
            return vec4<f32>(shadow(u, c.x / q, c.y / q, c.z / q, shadow_func()));
        }
        s = c.x / q;
        t = c.y / q;
        lod = f.lod[u];
    }
    return sample_face(u, face, s, t, lod);
}

fn fog_factor(c_in: f32) -> f32 {
    let mode = word(SHADER + 5u);
    var c = c_in;
    if mode >= 0x802u && mode <= 0x804u {
        c = abs(c);
    }
    let x = fword(SHADER + 6u) + c * fword(SHADER + 7u);
    var f = x;
    if mode == 0x800u || mode == 0x802u {
        f = exp2(x);
    } else if mode == 0x801u || mode == 0x803u {
        f = exp2(-(x * x));
    }
    return clamp(f, 0.0, 1.0);
}

// ---- Register combiners ---------------------------------------------------

fn c_word(i: u32) -> u32 {
    return word(COMBINERS + i);
}

fn alpha_in(s: u32) -> u32 { return c_word(s); }
fn color_in(s: u32) -> u32 { return c_word(8u + s); }
fn alpha_out(s: u32) -> u32 { return c_word(16u + s); }
fn color_out(s: u32) -> u32 { return c_word(24u + s); }
fn factor0(s: u32) -> u32 { return c_word(32u + s); }
fn factor1(s: u32) -> u32 { return c_word(40u + s); }
fn c_control() -> u32 { return c_word(48u); }
fn final0() -> u32 { return c_word(49u); }
fn final1() -> u32 { return c_word(50u); }
fn fog_word() -> u32 { return c_word(51u); }
fn programmed() -> bool { return c_word(52u) != 0u; }

fn argb(v: u32) -> vec4<f32> {
    return vec4<f32>(f32((v >> 16u) & 0xFFu), f32((v >> 8u) & 0xFFu), f32(v & 0xFFu),
        f32((v >> 24u) & 0xFFu)) / 255.0;
}

// An input mapping as clamp(x, lo, hi) * scale + bias: (lo, hi, scale,
// bias), with no branch on the mapping. The unsigned identity and invert
// clamp to 0–1, the expansions and half-bias ones only below 0, the signed
// identity and negation not at all. Each scale is ±1 or ±2, so the product
// is exact and a fused multiply-add rounds as the separate operations do.
fn mapping_of(m: u32) -> vec4<f32> {
    let inf = bitcast<f32>(0x7F800000u);
    let lo = select(0.0, -inf, m >= 6u);
    let hi = select(inf, 1.0, m <= 1u);
    var scale = select(1.0, 2.0, m == 2u || m == 3u);
    scale = select(scale, -scale, (m & 1u) != 0u);
    var bias = 0.0;
    switch m {
        case 1u, 3u: { bias = 1.0; }
        case 2u: { bias = -1.0; }
        case 4u: { bias = -0.5; }
        case 5u: { bias = 0.5; }
        default: {}
    }
    return vec4<f32>(lo, hi, scale, bias);
}

fn map_input(mapping: u32, x: f32) -> f32 {
    let k = mapping_of(mapping);
    return clamp(x, k.x, k.y) * k.z + k.w;
}

fn map3(mapping: u32, x: vec3<f32>) -> vec3<f32> {
    let k = mapping_of(mapping);
    return clamp(x, vec3<f32>(k.x), vec3<f32>(k.y)) * k.z + k.w;
}

// The output mapping as (x + bias) * scale, then clamped to -1–1: the
// scales are powers of two, so this is exact.
fn op_of(w: u32) -> vec2<f32> {
    switch (w >> 15u) & 7u {
        case 1u: { return vec2<f32>(-0.5, 1.0); }
        case 2u: { return vec2<f32>(0.0, 2.0); }
        case 3u: { return vec2<f32>(-0.5, 2.0); }
        case 4u: { return vec2<f32>(0.0, 4.0); }
        case 6u: { return vec2<f32>(0.0, 0.5); }
        default: { return vec2<f32>(0.0, 1.0); }
    }
}

fn op(w: u32, x: f32) -> f32 {
    let k = op_of(w);
    return clamp((x + k.x) * k.y, -1.0, 1.0);
}

fn op3(w: u32, x: vec3<f32>) -> vec3<f32> {
    let k = op_of(w);
    return clamp((x + k.x) * k.y, vec3<f32>(-1.0), vec3<f32>(1.0));
}

// The combiners' registers, as variables rather than an array: their
// numbers come from the job, and an array indexed by them lived in local
// memory (the device was busy 0.12 s longer over the boot). The numbers
// are the same for every pixel, so the switches below do not diverge.
var<private> r0: vec4<f32>;
var<private> r1: vec4<f32>;
var<private> r2: vec4<f32>;
var<private> r3: vec4<f32>;
var<private> r4: vec4<f32>;
var<private> r5: vec4<f32>;
var<private> r6: vec4<f32>;
var<private> r7: vec4<f32>;
var<private> r8: vec4<f32>;
var<private> r9: vec4<f32>;
var<private> r10: vec4<f32>;
var<private> r11: vec4<f32>;
var<private> r12: vec4<f32>;
var<private> r13: vec4<f32>;
var<private> r14: vec4<f32>;
var<private> r15: vec4<f32>;

fn reg(i: u32) -> vec4<f32> {
    switch i {
        case 0u: { return r0; }
        case 1u: { return r1; }
        case 2u: { return r2; }
        case 3u: { return r3; }
        case 4u: { return r4; }
        case 5u: { return r5; }
        case 6u: { return r6; }
        case 7u: { return r7; }
        case 8u: { return r8; }
        case 9u: { return r9; }
        case 10u: { return r10; }
        case 11u: { return r11; }
        case 12u: { return r12; }
        case 13u: { return r13; }
        case 14u: { return r14; }
        default: { return r15; }
    }
}

fn set_reg(i: u32, v: vec4<f32>) {
    switch i {
        case 0u: { r0 = v; }
        case 1u: { r1 = v; }
        case 2u: { r2 = v; }
        case 3u: { r3 = v; }
        case 4u: { r4 = v; }
        case 5u: { r5 = v; }
        case 6u: { r6 = v; }
        case 7u: { r7 = v; }
        case 8u: { r8 = v; }
        case 9u: { r9 = v; }
        case 10u: { r10 = v; }
        case 11u: { r11 = v; }
        case 12u: { r12 = v; }
        case 13u: { r13 = v; }
        case 14u: { r14 = v; }
        default: { r15 = v; }
    }
}


fn rgb_input(b: u32) -> vec3<f32> {
    let r = reg(b & 0xFu);
    var v = r.rgb;
    if (b & 0x10u) != 0u {
        v = vec3<f32>(r.a);
    }
    return map3(b >> 5u, v);
}

fn alpha_input(b: u32) -> f32 {
    let r = reg(b & 0xFu);
    var v = r.b;
    if (b & 0x10u) != 0u {
        v = r.a;
    }
    return map_input(b >> 5u, v);
}

fn mux_cd() -> bool {
    let a = r12.a;
    if (c_control() & 0x100u) != 0u {
        return a >= 0.5;
    }
    return (to_u32(rround(clamp(a, 0.0, 1.0) * 255.0)) & 1u) != 0u;
}

fn product(x: vec3<f32>, y: vec3<f32>, dot_: bool) -> vec3<f32> {
    if dot_ {
        return vec3<f32>(x.x * y.x + x.y * y.y + x.z * y.z);
    }
    return x * y;
}

fn final_read(b: u32) -> vec4<f32> {
    let r = clamp(reg(b & 0xFu), vec4<f32>(0.0), vec4<f32>(1.0));
    var v = r;
    if (b & 0x10u) != 0u {
        v = vec4<f32>(r.a);
    }
    if ((b >> 5u) & 1u) != 0u {
        v = vec4<f32>(1.0) - v;
    }
    return v;
}

fn combine(primary: vec4<f32>, secondary: vec4<f32>, textures: array<vec4<f32>, 4>, fog: f32)
    -> vec4<f32> {
    r0 = vec4<f32>(0.0);
    r1 = vec4<f32>(0.0);
    r2 = vec4<f32>(0.0);
    r3 = vec4<f32>(argb(fog_word()).rgb, fog);
    r4 = primary;
    r5 = secondary;
    r6 = vec4<f32>(0.0);
    r7 = vec4<f32>(0.0);
    r8 = textures[0];
    r9 = textures[1];
    r10 = textures[2];
    r11 = textures[3];
    r12 = vec4<f32>(0.0, 0.0, 0.0, textures[0].a);
    r13 = vec4<f32>(0.0);
    r14 = vec4<f32>(0.0);
    r15 = vec4<f32>(0.0);
    let control = c_control();
    let count = clamp(control & 0xFFu, 1u, 8u);
    for (var s = 0u; s < count; s++) {
        var f0 = 0u;
        var f1 = 0u;
        if (control & 0x1000u) != 0u {
            f0 = s;
        }
        if (control & 0x10000u) != 0u {
            f1 = s;
        }
        r1 = argb(factor0(f0));
        r2 = argb(factor1(f1));
        let mux = mux_cd();
        let ci = color_in(s);
        let co = color_out(s);
        let a = rgb_input((ci >> 24u) & 0xFFu);
        let b = rgb_input((ci >> 16u) & 0xFFu);
        let c = rgb_input((ci >> 8u) & 0xFFu);
        let d = rgb_input(ci & 0xFFu);
        let pab = product(a, b, (co & 0x2000u) != 0u);
        let pcd = product(c, d, (co & 0x1000u) != 0u);
        let ab = op3(co, pab);
        let cd = op3(co, pcd);
        var sum = op3(co, pab + pcd);
        if (co & 0x4000u) != 0u {
            sum = select(ab, cd, mux);
        }
        let ai = alpha_in(s);
        let ao = alpha_out(s);
        let aa = alpha_input((ai >> 24u) & 0xFFu);
        let ab_ = alpha_input((ai >> 16u) & 0xFFu);
        let ac = alpha_input((ai >> 8u) & 0xFFu);
        let ad = alpha_input(ai & 0xFFu);
        let a_ab = op(ao, aa * ab_);
        let a_cd = op(ao, ac * ad);
        var a_sum = op(ao, aa * ab_ + ac * ad);
        if (ao & 0x4000u) != 0u {
            a_sum = select(a_ab, a_cd, mux);
        }
        let cd_dst = co & 0xFu;
        let ab_dst = (co >> 4u) & 0xFu;
        if ab_dst != 0u {
            var v = vec4<f32>(ab, reg(ab_dst).a);
            if (co & 0x80000u) != 0u {
                v.a = ab.z;
            }
            set_reg(ab_dst, v);
        }
        if cd_dst != 0u {
            var v = vec4<f32>(cd, reg(cd_dst).a);
            if (co & 0x40000u) != 0u {
                v.a = cd.z;
            }
            set_reg(cd_dst, v);
        }
        let sum_dst = (co >> 8u) & 0xFu;
        if sum_dst != 0u {
            set_reg(sum_dst, vec4<f32>(sum, reg(sum_dst).a));
        }
        let d1 = (ao >> 4u) & 0xFu;
        if d1 != 0u {
            set_reg(d1, vec4<f32>(reg(d1).rgb, a_ab));
        }
        let d2 = ao & 0xFu;
        if d2 != 0u {
            set_reg(d2, vec4<f32>(reg(d2).rgb, a_cd));
        }
        let d3 = (ao >> 8u) & 0xFu;
        if d3 != 0u {
            set_reg(d3, vec4<f32>(reg(d3).rgb, a_sum));
        }
    }
    // The final combiner.
    let f0w = final0();
    let f1w = final1();
    let e = final_read((f1w >> 24u) & 0xFFu);
    let f = final_read((f1w >> 16u) & 0xFFu);
    r15 = e * f;
    let flags = f1w & 0xFFu;
    var v1 = r5;
    var rr0 = r12;
    if (flags & 0x40u) != 0u {
        v1 = vec4<f32>(1.0) - v1;
    }
    if (flags & 0x20u) != 0u {
        rr0 = vec4<f32>(1.0) - rr0;
    }
    var sum = v1 + rr0;
    if (flags & 0x80u) != 0u {
        sum = clamp(sum, vec4<f32>(0.0), vec4<f32>(1.0));
    }
    r14 = sum;
    let a = final_read((f0w >> 24u) & 0xFFu);
    let b = final_read((f0w >> 16u) & 0xFFu);
    let c = final_read((f0w >> 8u) & 0xFFu);
    let d = final_read(f0w & 0xFFu);
    let g = final_read(((f1w >> 8u) & 0xFFu) | 0x10u);
    let rgb = clamp(a.rgb * b.rgb + (vec3<f32>(1.0) - a.rgb) * c.rgb + d.rgb, vec3<f32>(0.0),
        vec3<f32>(1.0));
    return vec4<f32>(rgb, g.a);
}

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
