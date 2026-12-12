//! Compiles the WGSL compute shaders in `shaders/` to SPIR-V with naga,
//! validating them on the way (so CI checks every shader without a GPU):
//! the NV2A's pixel pipeline for the Vulkan renderer (`xbox-render`).
//! Files named `_*.wgsl` hold shared code and are prepended to each
//! shader; a line `// #include lib/name.wgsl` is replaced by that file
//! (`shaders/lib/` holds code shared with the renderer's run-time shaders).

use std::{env, fs, path::Path};

use naga::{
    back::spv,
    valid::{Capabilities, ValidationFlags, Validator},
};

fn main() {
    let out = env::var("OUT_DIR").expect("cargo sets OUT_DIR");
    let shaders_dir = Path::new("shaders");
    let shaders = shaders_dir;
    println!("cargo::rerun-if-changed=shaders");
    let mut entries: Vec<_> = fs::read_dir(shaders)
        .expect("shaders/ exists")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|e| e == "wgsl"))
        .collect();
    entries.sort();
    // `_name.wgsl` files are shared code, prepended to every shader (WGSL
    // has no includes).
    let (shared, shaders): (Vec<_>, Vec<_>) = entries.into_iter().partition(|path| {
        path.file_name().is_some_and(|name| name.to_string_lossy().starts_with('_'))
    });
    let prelude: String =
        shared.iter().map(|path| fs::read_to_string(path).expect("readable shader")).collect();
    for path in shaders {
        let source = prelude.clone() + &fs::read_to_string(&path).expect("readable shader");
        let source = include(&source, shaders_dir);
        let name = path.display();
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
        let capabilities = Capabilities::IMMEDIATES;
        let info = Validator::new(ValidationFlags::all(), capabilities)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
        // No Y flip (naga's default, for WebGPU's convention): Vulkan's.
        let options = spv::Options {
            lang_version: (1, 3),
            flags: spv::WriterFlags::LABEL_VARYINGS | spv::WriterFlags::CLAMP_FRAG_DEPTH,
            ..spv::Options::default()
        };
        // The stage of its `main`.
        let shader_stage = if source.contains("@vertex") {
            naga::ShaderStage::Vertex
        } else if source.contains("@fragment") {
            naga::ShaderStage::Fragment
        } else {
            naga::ShaderStage::Compute
        };
        let pipeline = spv::PipelineOptions { shader_stage, entry_point: "main".into() };
        let words = spv::write_vec(&module, &info, &options, Some(&pipeline))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let stem = path.file_stem().expect("a file name").to_string_lossy();
        fs::write(Path::new(&out).join(format!("{stem}.spv")), bytes).expect("writable OUT_DIR");
    }
}

/// `source` with each `// #include path` line replaced by the file at
/// `path` (relative to `dir`).
fn include(source: &str, dir: &Path) -> String {
    source
        .lines()
        .map(|line| match line.strip_prefix("// #include ") {
            Some(path) => {
                fs::read_to_string(dir.join(path.trim())).unwrap_or_else(|e| panic!("{path}: {e}"))
            }
            None => format!("{line}\n"),
        })
        .collect()
}
