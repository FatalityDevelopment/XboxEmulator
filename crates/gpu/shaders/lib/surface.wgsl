// Surface conversions between RAM and the graphics renderer's images:
// where a pixel of a surface is, and its formats. The includer declares
// `ram_len()` (RAM's size in bytes).

struct Surface {
    // Where the surface's pixel (0, 0) is, its pitch in bytes, its format
    // (colour: the SET_SURFACE_FORMAT colour field; zeta: 1 Z16, 2 Z24S8),
    // and a swizzled surface's width and height (0 for pitch-linear).
    base: u32,
    pitch: u32,
    format: u32,
    sw: u32,
    sh: u32,
    // The rectangle converted.
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    // Zeta: where the stencil bytes start in the scratch buffer (words),
    // and whether depth is 32-bit float (else 24-bit integer).
    stencil: u32,
    float_depth: u32,
}

var<immediate> s: Surface;

fn surface_offset(x: u32, y: u32, bpp: u32) -> u32 {
    if s.sw != 0u {
        return swizzle(x, y, s.sw, s.sh) * bpp;
    }
    return y * s.pitch + x * bpp;
}

fn color_bpp() -> u32 {
    let f = s.format & 0xFu;
    if f >= 1u && f <= 3u {
        return 2u;
    }
    return 4u;
}

fn zeta_bpp() -> u32 {
    return select(4u, 2u, s.format == 1u);
}

// The address of pixel (x, y), or 0xFFFFFFFF outside RAM.
fn pixel_address(x: u32, y: u32, bpp: u32) -> u32 {
    let a = s.base + surface_offset(x, y, bpp);
    let len = ram_len();
    if a < s.base || bpp > len || a > len - bpp {
        return 0xFFFFFFFFu;
    }
    return a;
}

fn decode_color(v: u32) -> vec4<f32> {
    if color_bpp() == 4u {
        let c = vec4<u32>((v >> 16u) & 0xFFu, (v >> 8u) & 0xFFu, v & 0xFFu, v >> 24u);
        return vec4<f32>(c) / 255.0;
    }
    if (s.format & 0xFu) == 3u {
        return vec4<f32>(f32((v >> 11u) & 31u) / 31.0, f32((v >> 5u) & 63u) / 63.0,
            f32(v & 31u) / 31.0, 1.0);
    }
    return vec4<f32>(f32((v >> 10u) & 31u) / 31.0, f32((v >> 5u) & 31u) / 31.0,
        f32(v & 31u) / 31.0, 1.0);
}

fn quantize(v: f32, max: f32) -> u32 {
    return u32(round(clamp(v, 0.0, 1.0) * max));
}

fn encode_color(c: vec4<f32>) -> u32 {
    if color_bpp() == 4u {
        return (quantize(c.a, 255.0) << 24u) | (quantize(c.r, 255.0) << 16u)
            | (quantize(c.g, 255.0) << 8u) | quantize(c.b, 255.0);
    }
    if (s.format & 0xFu) == 3u {
        return (quantize(c.r, 31.0) << 11u) | (quantize(c.g, 63.0) << 5u) | quantize(c.b, 31.0);
    }
    return (quantize(c.r, 31.0) << 10u) | (quantize(c.g, 31.0) << 5u) | quantize(c.b, 31.0);
}

// The image's depth word (24-bit integer or float bits) of a RAM depth.
fn depth_to_image(d: u32) -> u32 {
    let max = select(16777215.0, 65535.0, s.format == 1u);
    if s.float_depth != 0u {
        return bitcast<u32>(f32(d) / max);
    }
    if s.format == 1u {
        return (d << 8u) | (d >> 8u);
    }
    return d;
}

fn depth_from_image(v: u32) -> u32 {
    let max = select(16777215.0, 65535.0, s.format == 1u);
    if s.float_depth != 0u {
        return u32(round(clamp(bitcast<f32>(v), 0.0, 1.0) * max));
    }
    let d = v & 0xFFFFFFu;
    if s.format == 1u {
        return (d + 128u) >> 8u;
    }
    return d;
}
