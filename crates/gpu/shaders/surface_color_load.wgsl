// RAM → a colour image: the rectangle `s` of a colour surface.

@group(0) @binding(0) var<storage, read> ram: array<u32>;
@group(0) @binding(1) var image: texture_storage_2d<rgba8unorm, write>;

// #include lib/common.wgsl
// #include lib/surface.wgsl

fn ram_len() -> u32 {
    return arrayLength(&ram) * 4u;
}

fn rd(a: u32, n: u32) -> u32 {
    let v = ram[a >> 2u] >> ((a & 3u) * 8u);
    return select(v & 0xFFFFu, v, n == 4u);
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
    var c = vec4<f32>(0.0);
    if a != 0xFFFFFFFFu {
        c = decode_color(rd(a, bpp));
    }
    textureStore(image, vec2<i32>(i32(x), i32(y)), c);
}
