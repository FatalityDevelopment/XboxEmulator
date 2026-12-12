// RAM → the scratch buffer the depth-stencil image is copied from: the
// rectangle `s` of a zeta surface, row-major and tightly packed, depth
// words first, then the stencil bytes from word `s.stencil`. Each
// invocation does four pixels, so the stencil words are its own.

@group(0) @binding(0) var<storage, read> ram: array<u32>;
@group(0) @binding(1) var<storage, read_write> scratch: array<u32>;

// #include lib/common.wgsl
// #include lib/surface.wgsl

fn ram_len() -> u32 {
    return arrayLength(&ram) * 4u;
}

fn rd(a: u32, n: u32) -> u32 {
    let v = ram[a >> 2u] >> ((a & 3u) * 8u);
    return select(v & 0xFFFFu, v, n == 4u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = s.w * s.h;
    var stencil = 0u;
    for (var k = 0u; k < 4u; k++) {
        let n = id.x * 4u + k;
        if n >= count {
            break;
        }
        let x = s.x0 + n % s.w;
        let y = s.y0 + n / s.w;
        let bpp = zeta_bpp();
        let a = pixel_address(x, y, bpp);
        var v = 0u;
        if a != 0xFFFFFFFFu {
            v = rd(a, bpp);
        }
        let depth = select(v >> 8u, v, bpp == 2u);
        let st = select(v & 0xFFu, 0u, bpp == 2u);
        scratch[n] = depth_to_image(depth);
        stencil = stencil | (st << (8u * k));
    }
    if id.x * 4u < count {
        scratch[s.stencil + id.x] = stencil;
    }
}
