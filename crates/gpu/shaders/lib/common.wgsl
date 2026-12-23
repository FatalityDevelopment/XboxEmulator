// Shared by the NV2A shaders: the job layout's offsets, texture stage
// modes, Rust's numeric conversions, swizzling and a fragment's values.

const HEADER: u32 = 0u;
// The texture stages' setup: dot mappings (11–0) and other stage inputs
// (23–16), clip plane modes, the eye vector, the colour keys.
const STAGES: u32 = 7u;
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
const CLIPPLANE: u32 = 5u;
const BUMPENVMAP: u32 = 6u;
const BUMPENVMAP_LUM: u32 = 7u;
const DOT_ST: u32 = 9u;
const DOT_ZW: u32 = 10u;
const DOT_RFLCT_DIFF: u32 = 11u;
const DOT_RFLCT_SPEC: u32 = 12u;
const DOT_STR_3D: u32 = 13u;
const DOT_STR_CUBE: u32 = 14u;
const DPNDNT_AR: u32 = 15u;
const DPNDNT_GB: u32 = 16u;
const DOTPRODUCT: u32 = 17u;
const DOT_RFLCT_SPEC_CONST: u32 = 18u;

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

// The same in a volume: x's bits first, then y's, then z's.
fn swizzle3(at: vec3<u32>, size: vec3<u32>) -> u32 {
    var offset = 0u;
    var to = 1u;
    let largest = max(size.x, max(size.y, size.z));
    for (var mask = 1u; mask < largest; mask = mask << 1u) {
        for (var i = 0u; i < 3u; i++) {
            if mask < size[i] {
                if (at[i] & mask) != 0u {
                    offset = offset | to;
                }
                to = to << 1u;
            }
        }
    }
    return offset;
}

struct Frag {
    color: vec4<f32>,
    specular: vec4<f32>,
    tex: array<vec4<f32>, 4>,
    lod: vec4<f32>,
    fog: f32,
}
