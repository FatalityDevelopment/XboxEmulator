//! `xbox`: command-line frontend for the Xbox emulator.

mod args;
mod bench;
mod debugging;
mod disasm;
mod run;
mod window;

use std::fs::File;
use std::io::{BufReader, Read};
use std::process::ExitCode;

use args::Command;
use xbox_disc::Disc;
use xbox_xbe::{MAGIC, Xbe};

fn main() -> ExitCode {
    let command = match args::parse(std::env::args().skip(1)) {
        Ok(command) => command,
        Err(message) => {
            eprintln!("error: {message}\n\n{}", args::USAGE);
            return ExitCode::FAILURE;
        }
    };
    let result = match command {
        Command::Help => {
            println!("{}", args::USAGE);
            Ok(())
        }
        Command::Info { path, files } => info(&path, files),
        Command::Bench { millions, jit } => bench::bench(millions, jit),
        Command::Disasm(o) => disasm::disasm(&o),
        Command::Run(o) => run::run(&o),
        Command::Mkiso { folder, out } => mkiso(&folder, &out),
        Command::Mcp { attach, readonly } => debugging::mcp(&attach, readonly),
        Command::Cds { compile, path, json, labels } => {
            cds(compile, &path, json, labels.as_deref())
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

/// `xbox mkiso`: a folder of game files packed into an XISO.
fn mkiso(folder: &str, out: &str) -> Result<(), String> {
    let source = std::path::Path::new(folder);
    if !source.join("default.xbe").is_file() {
        return Err(format!("{folder} has no default.xbe: not a game folder"));
    }
    let target = std::path::Path::new(out);
    if let (Ok(s), Some(Ok(t))) =
        (source.canonicalize(), target.parent().map(std::path::Path::canonicalize))
        && t.starts_with(&s)
    {
        return Err(format!("{out} is inside {folder}: write the image somewhere else"));
    }
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(target)
        .map_err(|e| format!("creating {out}: {e}"))?;
    let mut writer = std::io::BufWriter::with_capacity(1 << 20, file);
    let started = std::time::Instant::now();
    let written = xbox_disc::write_folder(source, &mut writer).map_err(|e| {
        let _ = std::fs::remove_file(target);
        e.to_string()
    })?;
    std::io::Write::flush(&mut writer).map_err(|e| format!("writing {out}: {e}"))?;
    println!(
        "{out}: {} files in {} folders, {:.1} MiB, in {:.1} s",
        written.files,
        written.directories,
        written.bytes as f64 / f64::from(1 << 20),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// `xbox info`: an XBE's headers, or a disc's volume, files and XBE.
fn info(path: &str, files: bool) -> Result<(), String> {
    let mut file = File::open(path).map_err(|e| format!("opening {path}: {e}"))?;
    let mut magic = [0; 4];
    let is_xbe = file.read_exact(&mut magic).is_ok() && magic == MAGIC;
    if is_xbe {
        let data = std::fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
        let xbe = Xbe::new(data).map_err(|e| format!("{path}: {e}"))?;
        print_xbe(&xbe);
        return Ok(());
    }

    let mut disc = Disc::open(BufReader::new(file)).map_err(|e| format!("{path}: {e}"))?;
    let (root_sector, root_size) = disc.root();
    println!("Partition   at {:#x}", disc.partition_offset());
    println!("Root        sector {root_sector}, {root_size} bytes");
    let entries = disc.entries().map_err(|e| format!("{path}: {e}"))?;
    let count = entries.iter().filter(|e| !e.is_dir()).count();
    let bytes: u64 = entries.iter().filter(|e| !e.is_dir()).map(|e| u64::from(e.size)).sum();
    println!("Files       {count}, {} MiB", bytes >> 20);
    if files {
        println!();
        for e in &entries {
            let kind = if e.is_dir() { "dir " } else { "    " };
            println!("{kind} {:>8}  {:>10}  {}", e.sector, e.size, e.path);
        }
    }
    match disc.find("default.xbe").map_err(|e| format!("{path}: {e}"))? {
        Some(entry) => {
            let data = disc.read_file(&entry).map_err(|e| format!("{path}: {e}"))?;
            println!("\ndefault.xbe");
            match Xbe::new(data) {
                Ok(xbe) => print_xbe(&xbe),
                Err(e) => println!("  unreadable: {e}"),
            }
        }
        None => println!("\nno default.xbe"),
    }
    Ok(())
}

fn print_xbe(xbe: &Xbe) {
    let cert = xbe.certificate();
    println!("Title       {}", cert.title_name);
    println!(
        "Title ID    {} ({:#010x})  version {}  disc {}",
        cert.title_id_string(),
        cert.title_id,
        cert.version,
        cert.disc_number
    );
    println!("Region      {}", cert.region_names().join(", "));
    if let Some(xmid) = cert.xmid() {
        println!("XMID        {xmid}");
    }
    println!("Kind        {}", xbe.kind().name());
    println!(
        "Image       base {:#010x}  size {:#x}  headers {:#x}",
        xbe.base(),
        xbe.size_of_image(),
        xbe.size_of_headers()
    );
    println!("Entry       {:#010x}", xbe.entry_point());
    match xbe.kernel_imports() {
        Ok(ordinals) => {
            println!("Kernel      thunk {:#010x}, {} imports", xbe.kernel_thunk(), ordinals.len());
        }
        Err(e) => println!("Kernel      thunk {:#010x}, {e}", xbe.kernel_thunk()),
    }
    println!("\nSections");
    for s in xbe.sections() {
        println!(
            "  {:<10} {}  va {:#010x}  vsize {:#9x}  raw {:#9x}  rsize {:#9x}",
            s.name,
            s.flag_string(),
            s.virtual_address,
            s.virtual_size,
            s.raw_address,
            s.raw_size
        );
    }
    if !xbe.libraries().is_empty() {
        println!("\nLibraries");
        for l in xbe.libraries() {
            let debug = if l.is_debug() { " (debug)" } else { "" };
            println!("  {:<8} {}.{}.{}{debug}", l.name, l.major, l.minor, l.build);
        }
    }
}

/// `xbox cds`: compiles a script, printing its diagnostics (and codes).
fn cds(compile: bool, path: &str, json: bool, labels: Option<&str>) -> Result<(), String> {
    let labels =
        labels.map(|dir| xbox_cds::load_labels(std::path::Path::new(dir))).unwrap_or_default();
    let compiled = if path == "-" {
        // An editor's unsaved text: includes are relative to the working folder.
        use std::io::Read;
        let mut source = String::new();
        std::io::stdin()
            .read_to_string(&mut source)
            .map_err(|e| format!("reading standard input: {e}"))?;
        let options = xbox_cds::Options { base_dir: std::env::current_dir().ok(), labels };
        xbox_cds::compile(&source, &options)
    } else {
        xbox_cds::compile_file(std::path::Path::new(path), labels)
            .map_err(|e| format!("{path}: {e}"))?
    };
    if json {
        let mut value = compiled.to_json();
        if !compile {
            for key in ["codes", "words", "sidecars"] {
                if let Some(object) = value.as_object_mut() {
                    object.remove(key);
                }
            }
        }
        println!("{value}");
    } else {
        for d in &compiled.diagnostics {
            let severity = match d.severity {
                xbox_cds::Severity::Error => "error",
                xbox_cds::Severity::Warning => "warning",
            };
            let code = d.code.as_deref().map(|c| format!(" {c}")).unwrap_or_default();
            eprintln!("{path}:{}:{}: {severity}{code}: {}", d.line, d.column, d.message);
        }
        if compile {
            print!("{}", compiled.code_text());
        }
    }
    if compiled.has_errors() {
        return Err(format!("{path} has errors"));
    }
    Ok(())
}
