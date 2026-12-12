// A colour image → RAM: the rectangle `s` of a colour surface. A 16-bit
// pixel shares a word with its neighbour, so those are written with
// atomic AND/OR on their own half.

@group(0) @binding(0) var<storage, read_write> ram: array<atomic<u32>>;
@group(0) @binding(1) var image: texture_storage_2d<rgba8unorm, read>;

// #include lib/common.wgsl
// #include lib/surface.wgsl

fn ram_len() -> u32 {
    return arrayLength(&ram) * 4u;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= s.w || id.y >= s.h {
        return;
    }
    let x = s.x0 + id.x;
    let y = s.y0 + id.y;
    let bpp = color_bpp();
    let a = pixel_address(x, y, bpp);
    if a == 0xFFFFFFFFu {
        return;
    }
    let v = encode_color(textureLoad(image, vec2<i32>(i32(x), i32(y))));
    let i = a >> 2u;
    if bpp == 4u {
        atomicStore(&ram[i], v);
        return;
    }
    let shift = (a & 3u) * 8u;
    let mask = 0xFFFFu << shift;
    atomicAnd(&ram[i], ~mask);
    atomicOr(&ram[i], (v << shift) & mask);
}
