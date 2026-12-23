//! The graphics renderer's fragment shaders, made for each combiner and
//! texture setup at run time.
//!
//! A draw's state (the job's words up to its triangles, see
//! `xbox_gpu::host`) fixes the shape of its shader: which texture units
//! sample and how (each sampling unit's colour format, whether it is a cube
//! map or a volume, its signed channels, colour key and alpha kill), fog, whether the register combiners run and with which
//! inputs and outputs per stage, the final combiner, and the alpha test.
//! Those words are the shader's [`key`]; [`source`] writes WGSL that calls
//! the shared shading code (`xbox_gpu::SHADER_SHADING`) with them as
//! constants, so the driver folds the combiners into straight-line code
//! and keeps only the texture decoding the units need (a shader with every
//! format's decoding in it took a driver seconds to build, about seven
//! times as long). Everything else (texture addresses and sizes, colours,
//! factors, reference values) the shader still reads from the draw's state
//! at run time, so one shader serves every draw of that shape.

use std::fmt::Write;

/// Word offsets in a draw's state (as `xbox_gpu::host::at`).
mod at {
    pub(super) const SHADER: usize = 32;
    pub(super) const FRAGMENT: usize = 48;
    pub(super) const COMBINERS: usize = 72;
    pub(super) const UNITS: usize = 128;
    pub(super) const UNIT_WORDS: usize = 64;
}

/// The words of `state` that shape its fragment shader.
pub(crate) fn key(state: &[u32]) -> Vec<u32> {
    let s = |i: usize| state[at::SHADER + i];
    let f = |i: usize| state[at::FRAGMENT + i];
    let c = |i: usize| state[at::COMBINERS + i];
    let mut key = vec![s(0), s(1), s(4), s(5), f(0), f(1), u32::from(clamps_depth(state))];
    key.extend((0..32).map(c));
    key.extend([c(48), c(49), c(50), c(52)]);
    key.extend((0..4).map(|u| fixed_unit(state, u)));
    key
}

/// Unit `u`'s setup as the shading code's `fixed_unit` takes it: its colour
/// format (7–0), cube flag (8), stage mode (13–9), volume flag (14), signed
/// channels (18–15), alpha kill (19) and colour key mode (21–20), with bit
/// 31 set. A unit whose mode samples nothing has only its mode.
fn fixed_unit(state: &[u32], u: usize) -> u32 {
    let mode = stage_mode(state, u);
    let fixed = 1 << 31 | mode << 9;
    if !xbox_gpu::stage_samples(mode) {
        return fixed;
    }
    let word = |i: usize| state[at::UNITS + u * at::UNIT_WORDS + i];
    let (format, control, filter) = (word(1), word(3), word(5));
    // Linear formats and cube maps have no volumes; the shading code asks
    // the same (`u_volume`), but not of a unit whose setup is fixed.
    let volume = format >> 4 & 0xF == 3 && format & 4 == 0 && !xbox_gpu::is_linear(format >> 8);
    fixed
        | (format & 4) << 6
        | (format >> 8) & 0xFF
        | u32::from(volume) << 14
        | filter >> 28 << 15
        | (control >> 2 & 1) << 19
        | (control & 3) << 20
}

/// Whether the draw's depth clip range is narrower than its zeta
/// format's: then its fragment shader clamps depth itself.
pub(crate) fn clamps_depth(state: &[u32]) -> bool {
    let zmax = if state[16 + 13] == 1 { 65535.0 } else { 16_777_215.0 };
    let min = f32::from_bits(state[at::SHADER + 9]);
    let max = f32::from_bits(state[at::SHADER + 10]);
    min > 0.0 || state[at::SHADER + 11] != 0 && max < zmax
}

/// Whether texture stage `u` may drop a fragment: a clip plane, alpha kill
/// or the colour key's third mode.
fn kills(state: &[u32], u: usize) -> bool {
    const CLIPPLANE: u32 = 5;
    let k = fixed_unit(state, u);
    stage_mode(state, u) == CLIPPLANE || k >> 19 & 1 != 0 || k >> 20 & 3 == 3
}

/// Texture unit `u`'s stage mode.
fn stage_mode(state: &[u32], u: usize) -> u32 {
    (state[at::SHADER] >> (5 * u)) & 0x1F
}

/// The WGSL fragment shader for draws with `state`'s [`key`].
pub(crate) fn source(state: &[u32]) -> String {
    let c = |i: usize| state[at::COMBINERS + i];
    let mut out = String::with_capacity(64 * 1024);
    out.push_str(HEADER);
    out.push_str(xbox_gpu::SHADER_COMMON);
    out.push_str("fn fixed_unit(u: u32) -> u32 {\n    switch u {\n");
    for u in 0..4 {
        let _ = writeln!(out, "        case {u}u: {{ return {}u; }}", fixed_unit(state, u));
    }
    out.push_str("        default: { return 0u; }\n    }\n}\n");
    out.push_str(xbox_gpu::SHADER_SHADING);
    let clamp = clamps_depth(state);
    out.push_str(IN);
    out.push_str(if clamp { MAIN_DEPTH } else { MAIN });
    out.push_str(BODY);
    let modes: [u32; 4] = std::array::from_fn(|u| stage_mode(state, u));
    let sampled = xbox_gpu::stage_samples;
    // The levels of detail first, in uniform control flow (derivatives).
    for (u, &m) in modes.iter().enumerate() {
        if sampled(m) {
            let _ = writeln!(
                out,
                "    {{
        let c = f.tex[{u}];
        f.lod[{u}] = unit_lod({u}u, c, c + dpdxFine(c), c + dpdyFine(c));
    }}"
            );
        }
    }
    out.push_str("    start_stages();\n");
    for (u, _) in modes.iter().enumerate().filter(|&(_, &m)| m != 0) {
        let _ = writeln!(out, "    texture_stage({u}u, f);");
    }
    if (0..4).any(|u| kills(state, u)) {
        out.push_str("    if killed { discard; }\n");
    }
    let fog_on = state[at::SHADER + 4] != 0;
    if fog_on {
        out.push_str("    let fog = fog_factor(f.fog);\n");
    } else {
        out.push_str("    let fog = 1.0;\n");
    }
    let programmed = c(52) != 0;
    if programmed {
        out.push_str("    combine_inputs(f.color, f.specular, stage_color, fog);\n");
        let control = c(48);
        let count = (control & 0xFF).clamp(1, 8) as usize;
        for s in 0..count {
            let _ = writeln!(
                out,
                "    combine_stage({s}u, {control}u, {}u, {}u, {}u, {}u);",
                c(8 + s),
                c(24 + s),
                c(s),
                c(16 + s)
            );
        }
        let _ = writeln!(out, "    var color = combine_final({}u, {}u);", c(49), c(50));
    } else {
        out.push_str("    var color = f.color;\n");
        if sampled(modes[0]) {
            out.push_str("    if u_enabled(0u) { color = color * stage_color[0]; }\n");
        }
        out.push_str(
            "    let fog_color = argb(fog_word());
    color = vec4<f32>(fog_color.rgb + (color.rgb - fog_color.rgb) * fog, color.a);\n",
        );
    }
    let alpha_test = state[at::FRAGMENT] != 0;
    if alpha_test {
        let func = state[at::FRAGMENT + 1] & 7;
        let _ = writeln!(
            out,
            "    let a = to_u32(rround(clamp(color.a, 0.0, 1.0) * 255.0));
    if !passes({func}u, a, word(FRAGMENT + 2u)) {{
        discard;
    }}"
        );
    }
    if clamp {
        // The clip range, in the zeta format's units (as `depth_scale`).
        out.push_str(
            "    var o: Out;
    o.color = color;
    let lo = fword(SHADER + 9u) * imm.depth_scale;
    var hi = 1.0;
    if word(SHADER + 11u) != 0u {
        hi = fword(SHADER + 10u) * imm.depth_scale;
    }
    o.depth = clamp(position.z, lo, max(lo, hi));
    return o;
}
",
        );
    } else {
        out.push_str("    return color;\n}\n");
    }
    out
}

/// Compiles WGSL `source` to SPIR-V words.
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
        flags: spv::WriterFlags::LABEL_VARYINGS | spv::WriterFlags::CLAMP_FRAG_DEPTH,
        ..spv::Options::default()
    };
    let pipeline = spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Fragment,
        entry_point: "main".into(),
    };
    spv::write_vec(&module, &info, &options, Some(&pipeline)).map_err(|e| e.to_string())
}

/// The bindings and helpers the shading code needs.
const HEADER: &str = "
@group(0) @binding(0) var<storage, read> tex_ram: array<u32>;
@group(0) @binding(1) var<storage, read> data: array<u32>;

struct Immediates {
    state: u32,
    constants: u32,
    attributes: u32,
    indices: u32,
    width: f32,
    height: f32,
    depth_scale: f32,
    unused: u32,
}

var<immediate> imm: Immediates;

fn word(i: u32) -> u32 {
    return data[imm.state + i];
}

fn fword(i: u32) -> f32 {
    return bitcast<f32>(word(i));
}

fn in_ram(a: u32, n: u32) -> bool {
    let len = arrayLength(&tex_ram) * 4u;
    return n <= len && a <= len - n;
}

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

fn passes(func: u32, a: u32, b: u32) -> bool {
    switch func {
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
";

/// The entry point's signature.
const MAIN: &str = "
@fragment
fn main(v: In) -> @location(0) vec4<f32> {";

/// As [`MAIN`], for a shader that also writes depth.
const MAIN_DEPTH: &str = "
struct Out {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn main(v: In, @builtin(position) position: vec4<f32>) -> Out {";

const IN: &str = "
struct In {
    @location(0) color: vec4<f32>,
    @location(1) specular: vec4<f32>,
    @location(2) tex0: vec4<f32>,
    @location(3) tex1: vec4<f32>,
    @location(4) tex2: vec4<f32>,
    @location(5) tex3: vec4<f32>,
    @location(6) fog: f32,
}
";

const BODY: &str = "
    var f: Frag;
    f.color = v.color;
    f.specular = v.specular;
    f.fog = v.fog;
    f.tex = array<vec4<f32>, 4>(v.tex0, v.tex1, v.tex2, v.tex3);
    f.lod = vec4<f32>(0.0);
";

#[cfg(test)]
mod tests {
    #[test]
    fn shaders_for_common_setups_compile() {
        let mut state = vec![0u32; 384];
        // Fixed function, no texture.
        super::compile(&super::source(&state)).unwrap();
        // Unit 0 2D, fog, three combiner stages, the alpha test.
        state[32] = 1;
        state[36] = 1;
        state[37] = 0x2601;
        state[48] = 1;
        state[49] = 0x206;
        state[72 + 48] = 0x11103;
        state[72 + 52] = 1;
        state[72 + 8] = 0x3d3d_1010;
        state[72 + 24] = 0x000c_00d0;
        super::compile(&super::source(&state)).unwrap();
        // Every unit: 2D, 3D, cube, pass-through.
        state[32] = 1 | 2 << 5 | 3 << 10 | 4 << 15;
        super::compile(&super::source(&state)).unwrap();
        // Every other mode, with a volume, a colour key and alpha kill.
        for modes in
            [[1, 5, 6, 7], [1, 17, 9, 0], [1, 17, 11, 12], [15, 16, 17, 13], [1, 17, 17, 14]]
        {
            state[32] = (0..4).map(|u| modes[u] << (5 * u)).sum();
            for u in 0..4 {
                state[128 + 64 * u + 1] = 6 << 8 | 3 << 4;
                state[128 + 64 * u + 3] = 1 << 30 | 7;
                state[128 + 64 * u + 5] = 0xF << 28;
            }
            super::compile(&super::source(&state)).unwrap();
        }
        // A narrower depth clip range: the shader writes depth.
        state[32 + 9] = 100.0f32.to_bits();
        assert!(super::clamps_depth(&state));
        super::compile(&super::source(&state)).unwrap();
    }
}
