// The NV2A's texture units, fog and register combiners, shared by the
// compute renderer (`draw.wgsl`) and the graphics renderer's fragment
// shaders. The includer defines `word`, `fword` and `rdt` (see draw.wgsl),
// and `fixed_unit(u)`: unit `u`'s colour format (7–0), cube flag (8), stage
// mode (13–9), volume flag (14), signed channels (18–15: A, R, G, B), alpha
// kill (19) and colour key mode (21–20) with bit 31 set when they are fixed
// for the shader (constants the driver folds: each shader then holds only
// the texture path its units take, not every format's), else 0 to read them
// from the job.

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
    let i = 10u + min(l, 15u) * 3u;
    return vec3<u32>(u_word(u, i), u_word(u, i + 1u), u_word(u, i + 2u));
}

fn u_color(u: u32) -> u32 {
    let k = fixed_unit(u);
    if (k >> 31u) != 0u {
        return k & 0xFFu;
    }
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
        case 0x02u, 0x03u, 0x04u, 0x05u, 0x1Au, 0x27u, 0x28u, 0x29u, 0x32u: { return vec2<u32>(SWIZZLED, 2u); }
        case 0x06u, 0x07u, 0x33u, 0x3Au, 0x3Bu, 0x3Cu: { return vec2<u32>(SWIZZLED, 4u); }
        case 0x0Cu, 0x0Eu, 0x0Fu: { return vec2<u32>(COMPRESSED, 0u); }
        case 0x13u, 0x1Bu, 0x1Fu: { return vec2<u32>(LINEAR, 1u); }
        case 0x10u, 0x11u, 0x17u, 0x1Cu, 0x1Du, 0x20u, 0x24u, 0x25u, 0x35u: {
            return vec2<u32>(LINEAR, 2u);
        }
        case 0x12u, 0x1Eu, 0x36u, 0x3Fu, 0x40u, 0x41u: { return vec2<u32>(LINEAR, 4u); }
        case 0x2Cu: { return vec2<u32>(SWIZZLED, 2u); }
        case 0x2Eu, 0x2Fu: { return vec2<u32>(LINEAR, 4u); }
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
    let k = fixed_unit(u);
    if (k >> 31u) != 0u {
        return ((k >> 8u) & 1u) != 0u;
    }
    return (u_format(u) & 4u) != 0u;
}

// A depth format's stored depth and largest depth (x < 0: not depth).
fn stored_depth(color: u32, raw: u32) -> vec2<f32> {
    switch color {
        case 0x2Eu, 0x2Fu: { return vec2<f32>(f32(raw >> 8u), f32(0xFFFFFFu)); }
        case 0x30u, 0x2Cu: { return vec2<f32>(f32(raw & 0xFFFFu), f32(0xFFFFu)); }
        default: { return vec2<f32>(-1.0, 0.0); }
    }
}

fn u_depth(u: u32) -> bool {
    let c = u_color(u);
    return c == 0x2Eu || c == 0x2Fu || c == 0x30u || c == 0x2Cu;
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

fn u_volume(u: u32) -> bool {
    let k = fixed_unit(u);
    if (k >> 31u) != 0u {
        return ((k >> 14u) & 1u) != 0u;
    }
    return ((u_format(u) >> 4u) & 0xFu) == 3u && !u_unnormalized(u) && !u_cube(u);
}

// Level 0's depth in texels: 1 for a flat texture.
fn u_depth_texels(u: u32) -> u32 {
    if !u_volume(u) {
        return 1u;
    }
    return 1u << (u_format(u) >> 28u);
}

// Which channels are two's complement: bits A, R, G, B from the lowest.
fn u_signed(u: u32) -> u32 {
    let k = fixed_unit(u);
    if (k >> 31u) != 0u {
        return (k >> 15u) & 0xFu;
    }
    return u_filter(u) >> 28u;
}

// Colour key mode (1–0) and alpha kill (2).
fn u_key_mode(u: u32) -> u32 {
    let k = fixed_unit(u);
    if (k >> 31u) != 0u {
        return ((k >> 20u) & 3u) | (((k >> 19u) & 1u) << 2u);
    }
    return u_control0(u) & 7u;
}

fn u_scale(u: u32) -> vec3<f32> {
    if u_unnormalized(u) {
        return vec3<f32>(1.0, 1.0, 0.0);
    }
    return vec3<f32>(vec2<f32>(u_size(u)), select(0.0, f32(u_depth_texels(u)), u_volume(u)));
}

fn ch(v: u32, bits: u32) -> f32 {
    return f32(v) / f32((1u << bits) - 1u);
}

// A word's bytes, lowest first, as 0–1.
fn bytes(v: u32) -> vec4<f32> {
    return vec4<f32>(ch(v & 0xFFu, 8u), ch((v >> 8u) & 0xFFu, 8u), ch((v >> 16u) & 0xFFu, 8u),
        ch((v >> 24u) & 0xFFu, 8u));
}

// Whether a format is YUV: two texels in four bytes (Y0 U Y1 V, or U Y0 V
// Y1).
fn is_yuv(color: u32) -> bool {
    return color == 0x24u || color == 0x25u;
}

// Texel `i` (0 or 1) of the pair `raw`: BT.601, studio levels, in 1/256ths.
fn decode_yuv(color: u32, raw: u32, i: u32) -> vec4<f32> {
    let luma = select(0u, 1u, color == 0x25u);
    let y = 298 * (i32((raw >> (8u * (2u * i + luma))) & 0xFFu) - 16) + 128;
    let cb = i32((raw >> (8u * (1u - luma))) & 0xFFu) - 128;
    let cr = i32((raw >> (8u * (3u - luma))) & 0xFFu) - 128;
    let rgb = vec3<i32>(y + 409 * cr, y - 100 * cb - 208 * cr, y + 516 * cb) >> vec3<u32>(8u);
    return vec4<f32>(vec3<f32>(clamp(rgb, vec3<i32>(0), vec3<i32>(255))) / 255.0, 1.0);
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
        case 0x19u, 0x1Fu: { return vec4<f32>(1.0, 1.0, 1.0, b0); }
        case 0x1Au, 0x20u: { return vec4<f32>(b0, b0, b0, ch((raw >> 8u) & 0xFFu, 8u)); }
        case 0x17u, 0x28u: {
            let b1 = ch((raw >> 8u) & 0xFFu, 8u);
            return vec4<f32>(b0, b1, b0, b1);
        }
        case 0x29u: {
            let b1 = ch((raw >> 8u) & 0xFFu, 8u);
            return vec4<f32>(b1, b0, b0, b1);
        }
        case 0x27u: {
            // R6G5B5, each channel widened to 8 bits.
            let r = (raw >> 10u) & 63u;
            let g = (raw >> 5u) & 31u;
            let b = raw & 31u;
            return vec4<f32>(ch((r << 2u) | (r >> 4u), 8u), ch((g << 3u) | (g >> 2u), 8u),
                ch((b << 3u) | (b >> 2u), 8u), 1.0);
        }
        case 0x32u, 0x35u: {
            return vec4<f32>(1.0, ch((raw >> 8u) & 0xFFu, 8u), b0, 1.0);
        }
        case 0x33u, 0x36u: { return bytes(raw).zyxw; }
        case 0x3Au, 0x3Fu: { return bytes(raw); }
        case 0x3Bu, 0x40u: { return bytes(raw).yzwx; }
        case 0x3Cu, 0x41u: { return bytes(raw).wzyx; }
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

// `group`: the slices of a volume whose blocks lie together.
fn dxt(base: u32, color: u32, w: u32, x: u32, y: u32, group: u32) -> vec4<f32> {
    var block = 16u;
    if color == 0x0Cu {
        block = 8u;
    }
    let per_row = (w + 3u) / 4u;
    let at = base + ((y / 4u) * per_row + x / 4u) * block * group;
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

// An 8-bit channel read as 0–1 taken as two's complement.
fn signed8(v: f32) -> f32 {
    let x = v * 255.0;
    return select(x, x - 256.0, x >= 128.0) / 127.0;
}

fn texel(u: u32, face: u32, level: u32, x: i32, y: i32, z: i32) -> vec4<f32> {
    var at = locate(u, face, level, x, y);
    var slice = 0;
    var group = 1u;
    let size = u_level(u, level).xy;
    let color = u_color(u);
    let lay = tex_layout(color);
    let volume = u_volume(u);
    var depth = 1u;
    if volume {
        depth = max(u_depth_texels(u) >> min(level, 15u), 1u);
        slice = address_mode((u_address(u) >> 16u) & 0xFu, z, depth);
    }
    if at.x == 0xFFFFFFFFu || slice < 0 {
        return border(u_border(u));
    }
    let zs = u32(slice);
    var c = vec4<f32>(0.0);
    if lay.x == COMPRESSED {
        if volume {
            // Groups of up to four slices, block by block.
            let first = zs / 4u * 4u;
            group = min(depth - first, 4u);
            let blocks = ((size.x + 3u) / 4u) * ((size.y + 3u) / 4u);
            at.x += (first * blocks + zs % 4u) * select(16u, 8u, color == 0x0Cu);
        }
        c = dxt(at.x, color, at.y, at.z, at.w, group);
    } else if is_yuv(color) {
        let a = at.x + at.w * (u_control1(u) >> 16u) + at.z / 2u * 4u;
        if in_ram(a, 4u) {
            c = decode_yuv(color, rdt(a, 4u), at.z % 2u);
        }
    } else {
        var raw = vec2<u32>(0u, 1u);
        if volume {
            let a = at.x + swizzle3(vec3<u32>(at.z, at.w, zs), vec3<u32>(size, depth)) * lay.y;
            if in_ram(a, lay.y) {
                raw = vec2<u32>(rdt(a, lay.y), 0u);
            }
        } else {
            raw = raw_texel(u, at, size.y);
        }
        if raw.y == 0u {
            if color == 0x0Bu {
                let p = u_palette(u);
                let pal = dma_base(p & 1u) + (p & ~0x3Fu) + raw.x * 4u;
                if in_ram(pal, 4u) {
                    c = decode_texel(0x06u, rdt(pal, 4u));
                }
            } else {
                c = decode_texel(color, raw.x);
            }
        }
    }
    let signs = u_signed(u);
    if signs != 0u {
        if (signs & 1u) != 0u { c.a = signed8(c.a); }
        if (signs & 2u) != 0u { c.r = signed8(c.r); }
        if (signs & 4u) != 0u { c.g = signed8(c.g); }
        if (signs & 8u) != 0u { c.b = signed8(c.b); }
    }
    return c;
}

fn bilerp(t00: vec4<f32>, t10: vec4<f32>, t01: vec4<f32>, t11: vec4<f32>, fx: f32, fy: f32)
    -> vec4<f32> {
    let top = t00 + (t10 - t00) * fx;
    let bottom = t01 + (t11 - t01) * fx;
    return top + (bottom - top) * fy;
}

fn sample_level(u: u32, face: u32, level: u32, at: vec3<f32>, tent: bool) -> vec4<f32> {
    let lv = u_level(u, level);
    var uu = at.x;
    var vv = at.y;
    if !u_unnormalized(u) {
        uu = at.x * f32(lv.x);
        vv = at.y * f32(lv.y);
    }
    // The texel nearest, or the four around (in the order bilerp takes
    // them; the same in the next slice of a volume), fetched in one loop:
    // `texel` is big, and one call of it keeps the shader small.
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
    var zi = 0;
    var fz = 0.0;
    if u_volume(u) {
        let depth = max(u_depth_texels(u) >> min(level, 15u), 1u);
        let p = at.z * f32(depth) - select(0.0, 0.5, tent);
        let z0 = floor(p);
        zi = to_i32(z0);
        fz = p - z0;
        if tent {
            n = 8u;
        }
    }
    var near: array<vec4<f32>, 8>;
    for (var i = 0u; i < n; i++) {
        near[i] = texel(u, face, level, xi + i32(i & 1u), yi + i32((i >> 1u) & 1u),
            zi + i32(i >> 2u));
    }
    if !tent {
        return near[0];
    }
    let here = bilerp(near[0], near[1], near[2], near[3], fx, fy);
    if n == 4u {
        return here;
    }
    let next = bilerp(near[4], near[5], near[6], near[7], fx, fy);
    return here + (next - here) * fz;
}

fn sample_face(u: u32, face: u32, at: vec3<f32>, lod_in: f32) -> vec4<f32> {
    let filt = u_filter(u);
    let bias = bitcast<i32>((filt & 0x1FFFu) << 19u) >> 19u;
    // CONTROL0's limits, in 1/256ths.
    let most = f32((u_control0(u) >> 6u) & 0xFFFu) / 256.0;
    let least = f32((u_control0(u) >> 18u) & 0xFFFu) / 256.0;
    let lod = max(min(lod_in + f32(bias) / 256.0, most), least);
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
        sampled[i] = sample_level(u, face, levels[i], at, tent);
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
    let k = fixed_unit(u);
    if (k >> 31u) != 0u {
        return (k >> 9u) & 0x1Fu;
    }
    return (stages() >> (5u * u)) & 0x1Fu;
}

// Whether a mode looks its unit's texture up.
fn mode_samples(m: u32) -> bool {
    switch m {
        case PROJECT2D, PROJECT3D, CUBEMAP, BUMPENVMAP, BUMPENVMAP_LUM, DOT_ST, DOT_RFLCT_DIFF,
            DOT_RFLCT_SPEC, DOT_STR_3D, DOT_STR_CUBE, DPNDNT_AR, DPNDNT_GB, DOT_RFLCT_SPEC_CONST: {
            return true;
        }
        default: { return false; }
    }
}

fn samples(u: u32) -> bool {
    return mode_samples(stage_mode(u)) && u_enabled(u);
}

// Whether stage `u` may drop a fragment.
fn stage_kills(u: u32) -> bool {
    let k = u_key_mode(u);
    return stage_mode(u) == CLIPPLANE || samples(u) && ((k & 4u) != 0u || (k & 3u) == 3u);
}

// Stage `u`'s level of detail where its coordinates are `here`, from those
// a pixel across and a pixel down (see `Unit::lod`): 0 for modes whose
// lookup does not follow the coordinates.
fn unit_lod(u: u32, here: vec4<f32>, across: vec4<f32>, down: vec4<f32>) -> f32 {
    let mode = stage_mode(u);
    let projects = mode == PROJECT2D || mode == PROJECT3D;
    if !projects && mode != CUBEMAP && mode != BUMPENVMAP && mode != BUMPENVMAP_LUM {
        return 0.0;
    }
    var scale = u_scale(u);
    var by = vec3<f32>(1.0);
    if mode == CUBEMAP || projects && u_cube(u) {
        // Over the axis `here` is longest on, both other coordinates run
        // from -1 to 1 across the face.
        scale = vec3<f32>(f32(u_size(u).x) / 2.0);
        let a = abs(here.xyz);
        var axis = 2u;
        if a.x >= a.y && a.x >= a.z {
            axis = 0u;
        } else if a.y >= a.z {
            axis = 1u;
        }
        by = abs(vec3<f32>(here[axis], across[axis], down[axis]));
        scale[axis] = 0.0;
    } else if projects {
        by = vec3<f32>(here.w, across.w, down.w);
    }
    by = select(by, vec3<f32>(1.0), by == vec3<f32>(0.0));
    let at = here.xyz / by.x;
    let dx = length((across.xyz / by.y - at) * scale);
    let dy = length((down.xyz / by.z - at) * scale);
    return log2(max(max(dx, dy), 1e-12));
}

// The stages' results as they are computed, stage 0 first: `texture_stage`
// for each in turn fills in its colour (from (0, 0, 0, 1)) and dot product,
// and sets `killed` when it drops the fragment.
var<private> stage_color: array<vec4<f32>, 4>;
var<private> stage_dot: array<f32, 4>;
var<private> killed: bool;

fn start_stages() {
    for (var u = 0u; u < 4u; u++) {
        stage_color[u] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        stage_dot[u] = 0.0;
    }
    killed = false;
}

// The earlier stage that stage `u`'s input is.
fn stage_input(u: u32) -> u32 {
    if u < 2u {
        return 0u;
    }
    return min((word(STAGES) >> (16u + 4u * (u - 2u))) & 0xFu, u - 1u);
}

// Which channels of stage `u`'s colour are signed (as `u_signed`).
fn stage_signed(u: u32) -> u32 {
    if samples(u) {
        return u_signed(u);
    }
    return 0u;
}

fn hemisphere(h: f32, l: f32) -> vec3<f32> {
    return vec3<f32>(h, l, sqrt(max(1.0 - h * h - l * l, 0.0)));
}

fn twos16(v: u32) -> f32 {
    return f32(bitcast<i32>(v << 16u) >> 16u);
}

// Stage `u`'s dot product: its (s, t, r) and its input's colour, among
// those of the stages before `done`, unpacked by its mapping (see
// `stages::Setup::operand`).
fn stage_dot_of(u: u32, done: u32, coords: vec3<f32>) -> f32 {
    let from_ = min(stage_input(u), max(done, 1u) - 1u);
    let c = stage_color[from_];
    var mapping = 0u;
    if u > 0u {
        mapping = (word(STAGES) >> (4u * (u - 1u))) & 7u;
    }
    let b = vec4<u32>(clamp(c, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0 + 0.5);
    let hi = (b.a << 8u) | b.r;
    let lo = (b.g << 8u) | b.b;
    let x = c.rgb * 255.0;
    var v = c.rgb;
    switch mapping {
        case 0u: {}
        case 1u: { v = (x - 128.0) / 127.0; }
        case 2u: { v = select(x + 0.5, x - 255.5, x >= vec3<f32>(128.0)) / 127.5; }
        case 3u: {
            let signs = stage_signed(from_);
            if (signs & 2u) == 0u { v.r = signed8(c.r); }
            if (signs & 4u) == 0u { v.g = signed8(c.g); }
            if (signs & 8u) == 0u { v.b = signed8(c.b); }
        }
        case 4u: { v = vec3<f32>(f32(hi) / 65535.0, f32(lo) / 65535.0, 1.0); }
        case 5u: { v = hemisphere((f32(hi) - 32768.0) / 32767.0, (f32(lo) - 32768.0) / 32767.0); }
        case 6u: {
            v = hemisphere((2.0 * twos16(hi) + 1.0) / 65535.0, (2.0 * twos16(lo) + 1.0) / 65535.0);
        }
        default: { v = hemisphere(twos16(hi) / 32767.0, twos16(lo) / 32767.0); }
    }
    return coords.x * v.x + coords.y * v.y + coords.z * v.z;
}

// Stage `u` of the texture shader (see `crates/gpu/src/stages.rs`).
fn texture_stage(u: u32, f: Frag) {
    let mode = stage_mode(u);
    let c = f.tex[u];
    if mode == 0u {
        return;
    }
    if mode == PASSTHRU {
        stage_color[u] = clamp(c, vec4<f32>(0.0), vec4<f32>(1.0));
        return;
    }
    if mode == CLIPPLANE {
        let signs = (word(STAGES + 1u) >> (4u * u)) & 0xFu;
        let dropped = vec4<bool>((signs & 1u) != 0u, (signs & 2u) != 0u, (signs & 4u) != 0u,
            (signs & 8u) != 0u);
        if any((c >= vec4<f32>(0.0)) == dropped) {
            killed = true;
        }
        stage_color[u] = vec4<f32>(0.0);
        return;
    }
    switch mode {
        case DOT_ST, DOT_ZW, DOT_RFLCT_DIFF, DOT_RFLCT_SPEC, DOT_STR_3D, DOT_STR_CUBE, DOTPRODUCT,
            DOT_RFLCT_SPEC_CONST: {
            stage_dot[u] = stage_dot_of(u, u, c.xyz);
        }
        default: {}
    }
    if !mode_samples(mode) {
        stage_color[u] = vec4<f32>(0.0);
        return;
    }
    if !u_enabled(u) {
        return;
    }
    // One call of `sample_face`, for a cube map's face, the plane or the
    // volume, at `at`.
    let first = stage_dot[max(u, 2u) - 2u];
    let second = stage_dot[max(u, 1u) - 1u];
    let own = stage_dot[u];
    var at = c.xyz;
    var cube = false;
    var luminance = 1.0;
    switch mode {
        case PROJECT2D, PROJECT3D: {
            cube = u_cube(u);
            if !cube {
                at = c.xyz / select(c.w, 1.0, c.w == 0.0);
                if mode == PROJECT3D && u_depth(u) {
                    stage_color[u] = vec4<f32>(shadow(u, at.x, at.y, at.z, shadow_func()));
                    return;
                }
                // PROJECT2D takes a volume's first slice.
                if mode == PROJECT2D {
                    at.z = 0.0;
                }
            }
        }
        case BUMPENVMAP, BUMPENVMAP_LUM: {
            let from_ = stage_input(u);
            let d = stage_color[from_];
            let signs = stage_signed(from_);
            let du = select(signed8(d.b), d.b, (signs & 8u) != 0u);
            let dv = select(signed8(d.g), d.g, (signs & 4u) != 0u);
            let m = UNITS + u * UNIT_WORDS + 58u;
            at.x += fword(m) * du + fword(m + 3u) * dv;
            at.y += fword(m + 1u) * du + fword(m + 2u) * dv;
            if mode == BUMPENVMAP_LUM {
                luminance = fword(m + 4u) * d.r + fword(m + 5u);
            }
        }
        case DOT_ST: { at = vec3<f32>(second, own, 0.0); }
        case DPNDNT_AR: {
            let d = stage_color[stage_input(u)];
            at = vec3<f32>(d.a, d.r, 0.0);
        }
        case DPNDNT_GB: {
            let d = stage_color[stage_input(u)];
            at = vec3<f32>(d.g, d.b, 0.0);
        }
        case DOT_STR_3D: { at = vec3<f32>(first, second, own); }
        case CUBEMAP: { cube = true; }
        case DOT_STR_CUBE: {
            cube = true;
            at = vec3<f32>(first, second, own);
        }
        case DOT_RFLCT_DIFF: {
            cube = true;
            let after = min(u + 1u, 3u);
            at = vec3<f32>(second, own, stage_dot_of(after, u, f.tex[after].xyz));
        }
        default: {
            // The eye vector reflected about the normal.
            cube = true;
            var e = vec3<f32>(fword(STAGES + 2u), fword(STAGES + 3u), fword(STAGES + 4u));
            if mode == DOT_RFLCT_SPEC {
                e = vec3<f32>(f.tex[max(u, 2u) - 2u].w, f.tex[max(u, 1u) - 1u].w, c.w);
            }
            let n = vec3<f32>(first, second, own);
            let nn = dot(n, n);
            at = n * select(2.0 * dot(n, e) / nn, 0.0, nn == 0.0) - e;
        }
    }
    var face = 0u;
    if cube {
        let fc = cube_face(at);
        face = u32(fc.x);
        at = vec3<f32>(fc.yz, 0.0);
    }
    var texel_ = sample_face(u, face, at, f.lod[u]);
    if mode == BUMPENVMAP_LUM {
        texel_ = vec4<f32>(texel_.rgb * luminance, texel_.a);
    }
    // The colour key, then alpha kill.
    let key = u_key_mode(u);
    if (key & 3u) != 0u {
        let b = vec4<u32>(clamp(texel_, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0 + 0.5);
        let argb8 = (b.a << 24u) | (b.r << 16u) | (b.g << 8u) | b.b;
        var mask = 0xFFFFFFFFu;
        switch u_color(u) {
            // Formats that skip their alpha bits compare without them.
            case 0x03u, 0x07u, 0x1Cu, 0x1Eu: { mask = 0xFFFFFFu; }
            default: {}
        }
        if ((argb8 ^ word(STAGES + 5u + u)) & mask) == 0u {
            switch key & 3u {
                case 1u: { texel_.a = 0.0; }
                case 2u: { texel_ = vec4<f32>(0.0); }
                default: { killed = true; }
            }
        }
    }
    if (key & 4u) != 0u && texel_.a == 0.0 {
        killed = true;
    }
    stage_color[u] = texel_;
}

fn fog_factor(c: f32) -> f32 {
    let mode = word(SHADER + 5u);
    let p0 = fword(SHADER + 6u);
    let x = c * fword(SHADER + 7u);
    var f = p0 + x - 1.0;
    if mode == 0x800u || mode == 0x802u {
        f = exp2(16.0 * x) + p0 - 1.5;
    } else if mode == 0x801u || mode == 0x803u {
        f = exp2(-32.0 * x * x) + p0 - 1.5;
    }
    if mode >= 0x802u && mode <= 0x804u {
        f = abs(f);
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

// The combiners' registers before the stages: the inputs.
fn combine_inputs(primary: vec4<f32>, secondary: vec4<f32>, textures: array<vec4<f32>, 4>,
    fog: f32) {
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
}

// General combiner stage `s` (control word `control`) with its colour and
// alpha input and output words: a caller passing constants gets them
// folded. The factors (colours) come from the job.
fn combine_stage(s: u32, control: u32, ci: u32, co: u32, ai: u32, ao: u32) {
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

// The final combiner (after the stages), on words `f0w` and `f1w`.
fn combine_final(f0w: u32, f1w: u32) -> vec4<f32> {
    // The final combiner, with its own constants.
    r1 = argb(c_word(53u));
    r2 = argb(c_word(54u));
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

fn combine(primary: vec4<f32>, secondary: vec4<f32>, textures: array<vec4<f32>, 4>, fog: f32)
    -> vec4<f32> {
    combine_inputs(primary, secondary, textures, fog);
    let control = c_control();
    let count = clamp(control & 0xFFu, 1u, 8u);
    for (var s = 0u; s < count; s++) {
        combine_stage(s, control, color_in(s), color_out(s), alpha_in(s), alpha_out(s));
    }
    return combine_final(final0(), final1());
}
