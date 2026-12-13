// The NV2A's texture units, fog and register combiners, shared by the
// compute renderer (`draw.wgsl`) and the graphics renderer's fragment
// shaders. The includer defines `word`, `fword` and `rdt` (see draw.wgsl),
// and `fixed_unit(u)`: unit `u`'s colour format (7–0), cube flag (8) and
// stage mode (13–9) with bit 31 set when they are fixed for the shader
// (constants the driver folds: each shader then holds only the texture
// path its units take, not every format's), else 0 to read them from the
// job.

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
    let k = fixed_unit(u);
    if (k >> 31u) != 0u {
        return ((k >> 8u) & 1u) != 0u;
    }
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
    let k = fixed_unit(u);
    if (k >> 31u) != 0u {
        return (k >> 9u) & 0x1Fu;
    }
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
