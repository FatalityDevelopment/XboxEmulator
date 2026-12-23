//! The graphics renderer's vertex shaders: the NV2A's vertex programs
//! translated to WGSL, or its fixed-function transform.
//!
//! A vertex program is MAC/ILU microcode (see `xbox_gpu`'s `vsh.rs`, the
//! interpreter this follows instruction for instruction). Each instruction
//! becomes straight-line WGSL: its three operands read (temporaries,
//! the vertex's inputs or constants, possibly relative to a0.x), swizzled
//! and negated; the MAC and ILU operations; the masked writes to
//! temporaries, outputs and a0. The program's words are the shader's key.
//!
//! Programs (as Xbox Direct3D writes them) leave the position in screen
//! space, divided by w (with RCC), and w in oPos.w; the shader multiplies
//! back by w for clip space, so the card clips (at w > 0 too) and
//! interpolates as the NV2A does. The fixed-function transform is the
//! composite matrix (constants 0 to 3), divided by w.
//!
//! Inputs, constants and the draw's index list are read from the draw
//! data buffer, at the offsets the push constants give.

use std::fmt::Write;

/// The WGSL vertex shader for `program` (instructions to the final one),
/// or the fixed-function transform.
pub(crate) fn source(program: Option<&[[u32; 4]]>) -> String {
    let mut out = String::with_capacity(16 * 1024);
    out.push_str(HEADER);
    match program {
        Some(code) => {
            out.push_str("    var a0 = 0;\n");
            for (n, ins) in code.iter().enumerate() {
                instruction(&mut out, n, ins);
            }
            out.push_str("    let p = o0;\n");
        }
        None => out.push_str(FIXED_FUNCTION),
    }
    out.push_str(EPILOGUE);
    out
}

/// One field of an instruction (as `vsh.rs`).
fn field(ins: &[u32; 4], dword: usize, start: u32, bits: u32) -> u32 {
    (ins[dword] >> start) & ((1 << bits) - 1)
}

/// WGSL reading an operand: its source, swizzle and negation.
fn operand(neg: u32, swizzle: [u32; 4], reg: u32, mux: u32, constant: &str) -> String {
    let source = match mux {
        1 if reg == 12 => "o0".to_string(),
        1 if reg < 12 => format!("r{reg}"),
        2 => "input".to_string(),
        3 => constant.to_string(),
        _ => "vec4<f32>(0.0)".to_string(),
    };
    let lanes: String = swizzle.iter().map(|&c| ["x", "y", "z", "w"][c as usize]).collect();
    let read = format!("({source}).{lanes}");
    if neg != 0 { format!("-{read}") } else { read }
}

/// The masked write of `value` to `target` (x in mask bit 3).
fn write_masked(out: &mut String, target: &str, mask: u32, value: &str) {
    for (i, lane) in ["x", "y", "z", "w"].iter().enumerate() {
        if mask & (8 >> i) != 0 {
            let _ = writeln!(out, "        {target}.{lane} = {value}.{lane};");
        }
    }
}

/// A temporary register's variable (`r12` is oPos), or none.
fn temporary(reg: u32) -> Option<String> {
    match reg {
        12 => Some("o0".into()),
        0..12 => Some(format!("r{reg}")),
        _ => None,
    }
}

/// Appends instruction `n`.
fn instruction(out: &mut String, n: usize, ins: &[u32; 4]) {
    let f = |d, s, b| field(ins, d, s, b);
    let base = f(1, 13, 8);
    let constant =
        if f(3, 1, 1) != 0 { format!("cst({base} + a0)") } else { format!("cst({base})") };
    let vreg = f(1, 9, 4);
    let _ = writeln!(out, "    {{ // {n}");
    let _ = writeln!(out, "        let input = input_register({vreg}u);");
    let a = operand(
        f(1, 8, 1),
        [f(1, 6, 2), f(1, 4, 2), f(1, 2, 2), f(1, 0, 2)],
        f(2, 28, 4),
        f(2, 26, 2),
        &constant,
    );
    let b = operand(
        f(2, 25, 1),
        [f(2, 23, 2), f(2, 21, 2), f(2, 19, 2), f(2, 17, 2)],
        f(2, 13, 4),
        f(2, 11, 2),
        &constant,
    );
    let c_reg = f(2, 0, 2) << 2 | f(3, 30, 2);
    let c = operand(
        f(2, 10, 1),
        [f(2, 8, 2), f(2, 6, 2), f(2, 4, 2), f(2, 2, 2)],
        c_reg,
        f(3, 28, 2),
        &constant,
    );
    let _ = writeln!(out, "        let a = {a};\n        let b = {b};\n        let c = {c};");
    let (mac, ilu) = (f(1, 21, 4), f(1, 25, 3));
    let mac_value = match mac {
        1 | 13 => "a",
        2 => "a * b",
        3 => "a + c",
        4 => "a * b + c",
        5 => "vec4<f32>(a.x * b.x + a.y * b.y + a.z * b.z)",
        6 => "vec4<f32>(a.x * b.x + a.y * b.y + a.z * b.z + b.w)",
        7 => "vec4<f32>(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w)",
        8 => "vec4<f32>(1.0, a.y * b.y, a.z, b.w)",
        9 => "min(a, b)",
        10 => "max(a, b)",
        11 => "select(vec4<f32>(0.0), vec4<f32>(1.0), a < b)",
        12 => "select(vec4<f32>(0.0), vec4<f32>(1.0), a >= b)",
        _ => "vec4<f32>(0.0)",
    };
    let ilu_value = match ilu {
        1 => "c",
        2 => "vec4<f32>(1.0 / c.x)",
        3 => "rcc(c.x)",
        4 => "vec4<f32>(1.0 / sqrt(abs(c.x)))",
        5 => "vec4<f32>(exp2(floor(c.x)), c.x - floor(c.x), exp2(c.x), 1.0)",
        6 => "lg(c.x)",
        7 => "lit(c)",
        _ => "vec4<f32>(0.0)",
    };
    let _ = writeln!(out, "        let m = {mac_value};\n        let l = {ilu_value};");
    // Writes, in the interpreter's order.
    let out_r = f(3, 20, 4);
    let (mac_mask, ilu_mask) = (f(3, 24, 4), f(3, 16, 4));
    if mac != 0
        && mac != 13
        && mac_mask != 0
        && let Some(t) = temporary(out_r)
    {
        write_masked(out, &t, mac_mask, "m");
    }
    if ilu != 0 && ilu_mask != 0 {
        let target = if mac != 0 { Some("r1".to_string()) } else { temporary(out_r) };
        if let Some(t) = target {
            write_masked(out, &t, ilu_mask, "l");
        }
    }
    let o_mask = f(3, 12, 4);
    let address = f(3, 3, 8);
    if o_mask != 0 && f(3, 11, 1) != 0 && address < 16 {
        let value = if f(3, 2, 1) == 0 { "m" } else { "l" };
        write_masked(out, &format!("o{address}"), o_mask, value);
    }
    if mac == 13 {
        out.push_str("        a0 = i32(floor(a.x));\n");
    }
    out.push_str("    }\n");
}

/// The bindings, helpers and the entry point's start: the vertex's index,
/// the temporaries and outputs.
const HEADER: &str = "
@group(0) @binding(0) var<storage, read> ram: array<u32>;
@group(0) @binding(1) var<storage, read> data: array<f32>;

struct Immediates {
    state: u32,
    constants: u32,
    attributes: u32,
    indices: u32,
    width: f32,
    height: f32,
    depth_scale: f32,
    // A bit per attribute the vertices do not share, and bit 16 if they
    // are in the vertex arrays (see RasterJob).
    per_vertex: u32,
}

var<immediate> imm: Immediates;

struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) specular: vec4<f32>,
    @location(2) tex0: vec4<f32>,
    @location(3) tex1: vec4<f32>,
    @location(4) tex2: vec4<f32>,
    @location(5) tex3: vec4<f32>,
    @location(6) fog: f32,
}

var<private> vertex: u32;

fn v4(b: u32) -> vec4<f32> {
    return vec4<f32>(data[b], data[b + 1u], data[b + 2u], data[b + 3u]);
}

// The 32 bits of RAM at byte `at` (which may be unaligned).
fn ram_word(at: u32) -> u32 {
    let w = at >> 2u;
    let s = (at & 3u) * 8u;
    if s == 0u {
        return ram[w];
    }
    return (ram[w] >> s) | (ram[w + 1u] << (32u - s));
}

// A byte of a word as 0-1.
fn unorm8(v: u32, k: u32) -> f32 {
    return f32((v >> (8u * k)) & 255u) / 255.0;
}

// A signed field of `bits` bits at `shift`, normalized.
fn snorm_field(v: u32, shift: u32, bits: u32) -> f32 {
    let raw = bitcast<i32>(v << (32u - shift - bits)) >> (32u - bits);
    return f32(raw) / f32((1 << (bits - 1u)) - 1);
}

// Attribute `i` of the vertex from its vertex array in RAM, in the array's
// format (as the CPU fetch decodes it).
fn array_input(i: u32) -> vec4<f32> {
    let d = imm.attributes + 64u + i * 4u;
    let format = bitcast<u32>(data[d + 2u]);
    let at = bitcast<u32>(data[d]) + vertex * bitcast<u32>(data[d + 1u]);
    let size = min((format >> 4u) & 15u, 4u);
    var v = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    switch format & 15u {
        // UB_D3D: 0xAARRGGBB.
        case 0u: {
            let w = ram_word(at);
            v = vec4<f32>(unorm8(w, 2u), unorm8(w, 1u), unorm8(w, 0u), unorm8(w, 3u));
        }
        // S1 and S32K: signed shorts, normalized or not.
        case 1u, 5u: {
            for (var c = 0u; c < size; c++) {
                let half = (ram_word(at + 2u * c) & 0xFFFFu) << 16u;
                let s = f32(bitcast<i32>(half) >> 16u);
                v[c] = select(s, s / 32767.0, (format & 15u) == 1u);
            }
        }
        // Floats.
        case 2u: {
            for (var c = 0u; c < size; c++) {
                v[c] = bitcast<f32>(ram_word(at + 4u * c));
            }
        }
        // UB_OGL: R G B A in memory order.
        case 4u: {
            let w = ram_word(at);
            v = vec4<f32>(unorm8(w, 0u), unorm8(w, 1u), unorm8(w, 2u), unorm8(w, 3u));
        }
        // CMP: signed 11:11:10.
        case 6u: {
            let w = ram_word(at);
            v = vec4<f32>(snorm_field(w, 0u, 11u), snorm_field(w, 11u, 11u),
                snorm_field(w, 22u, 10u), 1.0);
        }
        default: {}
    }
    return v;
}

// Input register `i` of the vertex: its own value if the vertices'
// values differ (from its array, or its place in the data), else the one
// they share (at the start).
fn input_register(i: u32) -> vec4<f32> {
    let bit = 1u << i;
    if (imm.per_vertex & bit) == 0u {
        return v4(imm.attributes + i * 4u);
    }
    if (imm.per_vertex & 0x10000u) != 0u {
        return array_input(i);
    }
    let stride = countOneBits(imm.per_vertex & 0xFFFFu) * 4u;
    let at = countOneBits(imm.per_vertex & (bit - 1u)) * 4u;
    return v4(imm.attributes + 64u + vertex * stride + at);
}

// Constant `i`, clamped to the 192 there are.
fn cst(i: i32) -> vec4<f32> {
    return v4(imm.constants + u32(clamp(i, 0, 191)) * 4u);
}

fn rcc(x: f32) -> vec4<f32> {
    let r = 1.0 / x;
    let m = clamp(abs(r), 5.421011e-20, 1.8446744e19);
    return vec4<f32>(select(m, -m, r < 0.0));
}

fn lg(x: f32) -> vec4<f32> {
    let e = floor(log2(abs(x)));
    return vec4<f32>(e, abs(x) / exp2(e), log2(abs(x)), 1.0);
}

fn lit(c: vec4<f32>) -> vec4<f32> {
    let d = max(c.x, 0.0);
    let h = max(c.y, 0.0);
    let p = clamp(c.w, -128.0, 128.0);
    var s = 0.0;
    if d > 0.0 {
        s = pow(h, p);
    }
    return vec4<f32>(1.0, d, s, 1.0);
}

// A colour as it leaves a vertex: 0-1, what is not a number 1.
fn colour(c: vec4<f32>) -> vec4<f32> {
    let nan = (bitcast<vec4<u32>>(c) & vec4<u32>(0x7FFFFFFFu)) > vec4<u32>(0x7F800000u);
    return select(clamp(c, vec4<f32>(0.0), vec4<f32>(1.0)), vec4<f32>(1.0), nan);
}

@vertex
fn main(@builtin(vertex_index) n: u32) -> Out {
    vertex = bitcast<u32>(data[imm.indices + n]);
    var r0 = vec4<f32>(0.0);
    var r1 = vec4<f32>(0.0);
    var r2 = vec4<f32>(0.0);
    var r3 = vec4<f32>(0.0);
    var r4 = vec4<f32>(0.0);
    var r5 = vec4<f32>(0.0);
    var r6 = vec4<f32>(0.0);
    var r7 = vec4<f32>(0.0);
    var r8 = vec4<f32>(0.0);
    var r9 = vec4<f32>(0.0);
    var r10 = vec4<f32>(0.0);
    var r11 = vec4<f32>(0.0);
    var o0 = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var o1 = o0;
    var o2 = o0;
    var o3 = o0;
    var o4 = o0;
    var o5 = o0;
    var o6 = o0;
    var o7 = o0;
    var o8 = o0;
    var o9 = o0;
    var o10 = o0;
    var o11 = o0;
    var o12 = o0;
    var o13 = o0;
    var o14 = o0;
    var o15 = o0;
";

/// The fixed-function transform: the composite matrix, divided by w; the
/// attributes pass through.
const FIXED_FUNCTION: &str = "
    let position = input_register(0u);
    let q = vec4<f32>(dot(cst(0), position), dot(cst(1), position), dot(cst(2), position),
        dot(cst(3), position));
    let qw = select(q.w, 1.0, q.w == 0.0);
    let p = vec4<f32>(q.xy / qw + cst(59).xy, q.z / qw, qw);
    o3 = input_register(3u);
    o4 = input_register(4u);
    o5 = input_register(5u);
    o9 = input_register(9u);
    o10 = input_register(10u);
    o11 = input_register(11u);
    o12 = input_register(12u);
";

/// The position from screen space back to clip space, and the outputs.
const EPILOGUE: &str = "
    let w = select(p.w, 1.0, p.w == 0.0);
    var v: Out;
    // Four bits of fraction, as the NV2A's rasterizer has; the size is in
    // pixels, however many samples each has.
    let at = trunc(p.xy * 16.0) / 16.0 / vec2<f32>(imm.width, imm.height);
    v.position = vec4<f32>((at.x * 2.0 - 1.0) * w, (at.y * 2.0 - 1.0) * w,
        p.z * imm.depth_scale * w, w);
    v.color = colour(o3);
    // The secondary colour is black unless on, its alpha 1 unless kept (the
    // state's SHADER + 15, bits 1 and 2).
    let secondary = bitcast<u32>(data[imm.state + 47u]);
    v.specular = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (secondary & 2u) != 0u {
        v.specular = colour(o4);
    }
    if (secondary & 4u) == 0u {
        v.specular.w = 1.0;
    }
    v.fog = o5.x;
    v.tex0 = o9;
    v.tex1 = o10;
    v.tex2 = o11;
    v.tex3 = o12;
    return v;
}
";

/// Compiles WGSL `source` (a vertex shader) to SPIR-V words.
pub(crate) fn compile(source: &str) -> Result<Vec<u32>, String> {
    use naga::{
        back::spv,
        valid::{Capabilities, ValidationFlags, Validator},
    };
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::IMMEDIATES)
        .validate(&module)
        .map_err(|e| e.emit_to_string(source))?;
    // No Y flip (naga's default, for WebGPU's convention): Vulkan's.
    let options = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::LABEL_VARYINGS,
        ..spv::Options::default()
    };
    let pipeline = spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Vertex,
        entry_point: "main".into(),
    };
    spv::write_vec(&module, &info, &options, Some(&pipeline)).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    /// An instruction from its fields (as `vsh.rs`'s test encoder).
    fn ins(
        mac: u32,
        ilu: u32,
        constant: u32,
        out_mask: u32,
        out_addr: u32,
        last: bool,
    ) -> [u32; 4] {
        let mut w = [0u32; 4];
        w[1] |= ilu << 25 | mac << 21 | constant << 13;
        // A: input v0 (mux 2), identity swizzle; B: constant (mux 3).
        w[1] |= 0b00_01_10_11;
        w[2] |= 2 << 26 | 3 << 11 | (0b00_01_10_11 << 17);
        w[2] |= 0b00_01_10_11 << 2;
        w[3] |= 3 << 28;
        w[3] |= out_mask << 12 | 1 << 11 | out_addr << 3 | u32::from(last);
        w
    }

    #[test]
    fn programs_and_the_fixed_function_transform_compile() {
        super::compile(&super::source(None)).unwrap();
        // DP4 oPos.x, v0, c0 ... and every MAC and ILU operation.
        let mut program: Vec<[u32; 4]> =
            (1..=13).map(|mac| ins(mac, 0, 4, 0xF, 0, false)).collect();
        program.extend((1..=7).map(|ilu| ins(0, ilu, 4, 0xF, 3, false)));
        program.push(ins(7, 3, 4, 0x8, 0, true));
        super::compile(&super::source(Some(&program))).unwrap();
    }
}
