// The scratch buffer the depth-stencil image was copied to → RAM: the
// reverse of `surface_zeta_load.wgsl`. 16-bit depths share words, so
// those are written with atomic AND/OR on their own half.

@group(0) @binding(0) var<storage, read_write> ram: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> scratch: array<u32>;

// #include lib/common.wgsl
// #include lib/surface.wgsl

fn ram_len() -> u32 {
    return arrayLength(&ram) * 4u;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = s.w * s.h;
    let stencil = scratch[s.stencil + id.x];
    for (var k = 0u; k < 4u; k++) {
        let n = id.x * 4u + k;
        if n >= count {
            break;
        }
        let x = s.x0 + n % s.w;
        let y = s.y0 + n / s.w;
        let bpp = zeta_bpp();
        let a = pixel_address(x, y, bpp);
        if a == 0xFFFFFFFFu {
            continue;
        }
        let depth = depth_from_image(scratch[n]);
        let i = a >> 2u;
        if bpp == 4u {
            atomicStore(&ram[i], (depth << 8u) | ((stencil >> (8u * k)) & 0xFFu));
            continue;
        }
        let shift = (a & 3u) * 8u;
        let mask = 0xFFFFu << shift;
        atomicAnd(&ram[i], ~mask);
        atomicOr(&ram[i], (depth << shift) & mask);
    }
}
