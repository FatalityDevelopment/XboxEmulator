//! Code Designer Script (CDS) for the Xbox: the patch language of Code
//! Designer, with x86 instructions, compiled to the cheat engine's raw
//! codes (`xbox-raw`), as `nds-cds` and `ps2-cds` do for the sister
//! consoles.
//!
//! The passes:
//!
//! 1. [`preprocess`] (ported from NdsEmulator's): comments, `include` (the
//!    built-in [`stdlib`] too), `const` / `alias`, macros, compile-time
//!    `if`, `scope`.
//! 2. The Xbox pass, twice (labels first, then the bytes): `address`,
//!    labels, data (`hexcode`, `halfcode`, `bytecode`, `float`, `string`,
//!    `align`) and x86 instructions in Intel syntax (`xbox_cpu::asm`).
//!    Labels are named `:label` (or bare) in operands.
//!
//! Patch bytes become raw writes (`0` 8-bit, `1` 16-bit, `2` 32-bit, on
//! linear addresses below 0x1000_0000); a line of two 8-digit hex words is
//! a code kept as written. Run-time `if`/`while` and the other statements
//! the sister dialects lower to code are not in this dialect yet: they are
//! reported, and the instructions do the same job.

mod preprocess;
pub mod stdlib;
mod text;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use preprocess::{Line, Raw, error, label_definition, warning};
use text::{first_word, try_number};

/// How bad a diagnostic is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    /// The script did not compile.
    Error,
    /// It compiled, but something is likely wrong.
    Warning,
}

/// A message about a line of the script.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    /// Error or warning.
    pub severity: Severity,
    /// Its code, like `CDS0002`.
    pub code: Option<String>,
    /// The 1-based line of the source compiled (an include's or a macro
    /// call's line for what came from one).
    pub line: usize,
    /// The 1-based column.
    pub column: usize,
    /// What is wrong; prefixed with `file(line): ` when it is in an
    /// included file.
    pub message: String,
}

/// A raw code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Code {
    /// The first word: type and address.
    pub code: u32,
    /// The second word.
    pub value: u32,
    /// The line of the source compiled that made it.
    pub line: usize,
}

/// A patch write: `size` bytes (1, 2 or 4) of `value` at `address`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word {
    /// Where (a linear address).
    pub address: u32,
    /// What, little-endian in memory.
    pub value: u32,
    /// 1, 2 or 4.
    pub size: u32,
}

/// A compiled script.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compiled {
    /// The raw codes: the patch's writes, then the codes written as codes,
    /// in source order.
    pub codes: Vec<Code>,
    /// The patch bytes, as writes.
    pub words: Vec<Word>,
    /// Errors and warnings.
    pub diagnostics: Vec<Diagnostic>,
    /// The script's own labels (`scope` ones as `Scope.label`), lower-case.
    pub labels: HashMap<String, u32>,
}

impl Compiled {
    /// Whether any diagnostic is an error.
    #[must_use]
    pub fn has_errors(&self) -> bool {
        self.diagnostics.iter().any(|d| d.severity == Severity::Error)
    }

    /// The codes, one `XXXXXXXX YYYYYYYY` per line.
    #[must_use]
    pub fn code_text(&self) -> String {
        self.codes.iter().map(|c| format!("{:08X} {:08X}\n", c.code, c.value)).collect()
    }
}

/// How to compile.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Where `include` looks first for the source compiled.
    pub base_dir: Option<PathBuf>,
    /// Labels from outside (lower-case names), such as a game's symbols.
    pub labels: HashMap<String, u32>,
}

fn read_file(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok()
}

/// Compiles a script, reading includes from disk.
#[must_use]
pub fn compile(source: &str, options: &Options) -> Compiled {
    compile_with(source, options, &read_file)
}

/// Statements of the sister dialects this one does not have yet.
const NOT_YET: [&str; 17] = [
    "if",
    "else",
    "endif",
    "while",
    "endwhile",
    "repeat",
    "endrepeat",
    "function",
    "return",
    "setreg",
    "pointer",
    "freeze",
    "cond",
    "endcond",
    "timer",
    "endtimer",
    "mem",
];

/// What a pass made.
#[derive(Default)]
struct Output {
    /// Patch bytes by address, with the line that wrote each.
    bytes: BTreeMap<u32, (u8, Line)>,
    /// Codes written as codes.
    cheats: Vec<(u32, u32, Line)>,
    labels: HashMap<String, u32>,
}

/// A value: a number, a label (`:name` or bare), or a sum of them.
fn evaluate(
    text: &str,
    labels: &HashMap<String, u32>,
    external: &HashMap<String, u32>,
) -> Result<i64, String> {
    let mut total = 0i64;
    for (k, part) in text.split('+').enumerate() {
        let part = part.trim();
        if part.is_empty() {
            return Err(format!("`{text}`: a value is missing"));
        }
        let v = if let Some(n) = try_number(part) {
            n
        } else {
            let name = part.strip_prefix(':').unwrap_or(part).to_lowercase();
            match labels.get(&name).or_else(|| external.get(&name)) {
                Some(&a) => i64::from(a),
                None => return Err(format!("`{part}` is not a number or a known label")),
            }
        };
        let _ = k;
        total = total.wrapping_add(v);
    }
    Ok(total)
}

/// A string literal's bytes: `"text"` with `\n`, `\t`, `\0`, `\\`, `\"`.
fn string_bytes(text: &str) -> Option<Vec<u8>> {
    let inner = text.trim().strip_prefix('"')?.strip_suffix('"')?;
    let mut out = Vec::new();
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        let c = if c == '\\' {
            match chars.next()? {
                'n' => '\n',
                't' => '\t',
                '0' => '\0',
                other => other,
            }
        } else {
            c
        };
        let mut buf = [0; 4];
        out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
    }
    Some(out)
}

/// One Xbox pass over the preprocessed lines. `last`: report errors.
fn pass(
    lines: &[Line],
    known: &HashMap<String, u32>,
    external: &HashMap<String, u32>,
    last: bool,
    raw: &mut Vec<Raw>,
) -> Output {
    let mut out = Output::default();
    let mut at: u32 = 0;
    let mut placed = false;
    for line in lines {
        let mut text = line.text.trim();
        if text.is_empty() {
            continue;
        }
        // Labels, then whatever follows them on the line.
        while let Some(name) = label_definition(text) {
            out.labels.insert(name.to_lowercase(), at);
            // `name:` or `:name:`: past the name's colon.
            let body = text.strip_prefix(':').unwrap_or(text);
            text = body[name.len() + 1..].trim();
        }
        if text.is_empty() {
            continue;
        }
        let word = first_word(text).to_lowercase();
        let rest = text[word.len()..].trim();
        // Errors go to `raw` after the line (only on the last pass).
        let mut errors: Vec<(&'static str, String)> = Vec::new();
        let mut fail = |code: &'static str, message: String| errors.push((code, message));
        let resolve = |name: &str| {
            let name = name.to_lowercase();
            known.get(&name).or_else(|| external.get(&name)).copied()
        };
        let put = |out: &mut Output, at: &mut u32, bytes: &[u8]| {
            for &b in bytes {
                out.bytes.insert(*at, (b, line.clone()));
                *at = at.wrapping_add(1);
            }
        };
        // A code kept as written.
        let words: Vec<&str> = text.split_whitespace().collect();
        if let [a, b] = words[..] {
            let hex = |w: &str| (w.len() == 8).then(|| u32::from_str_radix(w, 16).ok()).flatten();
            if let (Some(a), Some(b)) = (hex(a), hex(b)) {
                out.cheats.push((a, b, line.clone()));
                continue;
            }
        }
        match word.as_str() {
            "address" | "org" => match evaluate(rest, known, external) {
                Ok(v) => {
                    at = v as u32;
                    placed = true;
                }
                Err(e) if last => fail("CDS0010", e),
                // Not known yet: the next pass places it.
                Err(_) => placed = true,
            },
            "hexcode" | "halfcode" | "bytecode" => {
                let size = match word.as_str() {
                    "hexcode" => 4,
                    "halfcode" => 2,
                    _ => 1,
                };
                for value in text::split_arguments(rest) {
                    match evaluate(&value, known, external) {
                        Ok(v) => put(&mut out, &mut at, &(v as u32).to_le_bytes()[..size]),
                        Err(e) => {
                            fail("CDS0010", e);
                            put(&mut out, &mut at, &[0; 4][..size]);
                        }
                    }
                }
            }
            "float" => {
                for value in text::split_arguments(rest) {
                    match value.trim().parse::<f32>() {
                        Ok(f) => put(&mut out, &mut at, &f.to_le_bytes()),
                        Err(_) => {
                            fail("CDS0011", format!("`{value}` is not a number"));
                            put(&mut out, &mut at, &[0; 4]);
                        }
                    }
                }
            }
            "string" => match string_bytes(rest) {
                Some(mut bytes) => {
                    bytes.push(0);
                    put(&mut out, &mut at, &bytes);
                }
                None => fail("CDS0012", "string takes text in quotes: string \"text\"".into()),
            },
            "align" => match evaluate(rest, known, external) {
                Ok(n) if n > 0 && (n as u32).is_power_of_two() => {
                    let n = n as u32;
                    at = at.wrapping_add(n - 1) & !(n - 1);
                }
                _ => fail("CDS0013", format!("align {rest}: a power of two")),
            },
            w if NOT_YET.contains(&w) => fail(
                "CDS0050",
                format!(
                    "`{w}` is not in the Xbox dialect yet: write it with x86 instructions \
                     (cmp and a conditional jump, mov to memory)"
                ),
            ),
            _ => {
                if !placed && last {
                    warning(
                        raw,
                        line,
                        "CDS0020",
                        "Code before any `address`: it is placed at 0.".into(),
                    );
                    placed = true;
                }
                match xbox_cpu::assemble(text, at, &resolve) {
                    Ok(bytes) => put(&mut out, &mut at, &bytes),
                    Err(e) => fail("CDS0030", e.0),
                }
            }
        }
        if last {
            for (code, message) in errors {
                error(raw, line, code, message);
            }
        }
    }
    out
}

/// The patch bytes as writes: a 32-bit write for each aligned run of four,
/// else 16-bit, else 8-bit.
fn writes(bytes: &BTreeMap<u32, (u8, Line)>) -> Vec<(u32, u32, u32, Line)> {
    let mut out = Vec::new();
    let mut iter = bytes.iter().peekable();
    while let Some((&a, (b, line))) = iter.next() {
        let next = |k: u32| bytes.get(&a.wrapping_add(k)).map(|(v, _)| u32::from(*v));
        let (size, value) = match (a % 4, next(1), next(2), next(3)) {
            (0, Some(b1), Some(b2), Some(b3)) => (4, u32::from(*b) | b1 << 8 | b2 << 16 | b3 << 24),
            (0 | 2, Some(b1), ..) => (2, u32::from(*b) | b1 << 8),
            _ => (1, u32::from(*b)),
        };
        for _ in 1..size {
            iter.next();
        }
        out.push((a, value, size, line.clone()));
    }
    out
}

/// Compiles a script, reading includes with `read`.
pub fn compile_with(
    source: &str,
    options: &Options,
    read: &dyn Fn(&Path) -> Option<String>,
) -> Compiled {
    let mut pre = preprocess::Preprocessor::new(read, options.base_dir.as_deref());
    let lines = pre.run(source);
    let mut raw = std::mem::take(&mut pre.diagnostics);

    let external: HashMap<String, u32> =
        options.labels.iter().map(|(k, &v)| (k.to_lowercase(), v)).collect();
    let first = pass(&lines, &HashMap::new(), &external, false, &mut raw);
    let output = pass(&lines, &first.labels, &external, true, &mut raw);

    let mut codes = Vec::new();
    let mut words = Vec::new();
    for (address, value, size, line) in writes(&output.bytes) {
        words.push(Word { address, value, size });
        if address >= 0x1000_0000 {
            let message =
                format!("0x{address:08X}: raw codes reach addresses below 10000000h only.");
            error(&mut raw, &line, "CDS0040", message);
            continue;
        }
        let kind = match size {
            4 => 0x2000_0000,
            2 => 0x1000_0000,
            _ => 0,
        };
        codes.push(Code { code: kind | address, value, line: line.origin });
    }
    codes.extend(output.cheats.iter().map(|(code, value, line)| Code {
        code: *code,
        value: *value,
        line: line.origin,
    }));

    let source_lines: Vec<&str> = source.lines().collect();
    let mut diagnostics: Vec<Diagnostic> = raw
        .into_iter()
        .map(|r| {
            let line = r.at.origin.max(1);
            let column = source_lines
                .get(line - 1)
                .and_then(|t| t.find(|c: char| !c.is_whitespace()))
                .map_or(1, |byte| source_lines[line - 1][..byte].chars().count() + 1);
            let message = if r.at.file.is_empty() {
                r.message
            } else {
                format!("{}({}): {}", r.at.file, r.at.line, r.message)
            };
            Diagnostic {
                severity: if r.error { Severity::Error } else { Severity::Warning },
                code: Some(r.code.to_owned()),
                line,
                column,
                message,
            }
        })
        .collect();
    diagnostics.sort_by_key(|d| d.line);
    diagnostics.dedup();

    Compiled { codes, words, diagnostics, labels: output.labels }
}

/// Compiles a file: includes are relative to its folder.
///
/// # Errors
///
/// The file cannot be read.
pub fn compile_file(path: &Path, labels: HashMap<String, u32>) -> std::io::Result<Compiled> {
    let source = std::fs::read_to_string(path)?;
    let options = Options { base_dir: path.parent().map(Path::to_path_buf), labels };
    Ok(compile(&source, &options))
}

impl Compiled {
    /// The result as Studio's `/api/console/cds` reads it: `errors`,
    /// `cpu`, `codes`, `words`, `sidecars`, `diagnostics`.
    #[must_use]
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::json;
        let hex = |v: u32| format!("{v:08X}");
        let codes: Vec<_> = self
            .codes
            .iter()
            .map(|c| json!({"code": hex(c.code), "value": hex(c.value), "line": c.line}))
            .collect();
        let words: Vec<_> = self
            .words
            .iter()
            .map(|w| json!({"address": hex(w.address), "word": hex(w.value), "size": w.size}))
            .collect();
        let diagnostics: Vec<_> = self
            .diagnostics
            .iter()
            .map(|d| {
                json!({
                    "severity": match d.severity {
                        Severity::Error => "error",
                        Severity::Warning => "warning",
                    },
                    "code": d.code, "line": d.line, "column": d.column, "message": d.message,
                })
            })
            .collect();
        json!({
            "errors": self.has_errors(),
            "cpu": "x86",
            "codes": codes, "words": words, "sidecars": [], "diagnostics": diagnostics,
        })
    }
}

/// Labels from a folder of Studio label sets (`*.json`: `setName`,
/// `space`, `entries` of `{name, address}`): the sets for the CPU (space
/// `x86`, or none / Studio's default `ee`). Names are lower-case.
#[must_use]
pub fn load_labels(dir: &Path) -> HashMap<String, u32> {
    let mut labels = HashMap::new();
    let Ok(entries) = std::fs::read_dir(dir) else { return labels };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("json")))
        .collect();
    files.sort();
    for file in files {
        let Some(set) = std::fs::read_to_string(&file)
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        else {
            continue;
        };
        let space = set.get("space").and_then(|s| s.as_str()).unwrap_or("");
        if !matches!(space, "" | "ee" | "x86") {
            continue;
        }
        let Some(list) = set.get("entries").and_then(|e| e.as_array()) else { continue };
        for entry in list {
            let name = entry.get("name").and_then(|n| n.as_str()).unwrap_or("").trim();
            let address = entry.get("address").and_then(|a| a.as_str()).unwrap_or("").trim();
            if name.is_empty() || address.contains(':') {
                continue;
            }
            let digits = address
                .strip_prefix("0x")
                .or_else(|| address.strip_prefix("0X"))
                .or_else(|| address.strip_prefix('$'))
                .unwrap_or(address);
            if let Ok(a) = u32::from_str_radix(digits, 16) {
                labels.insert(name.to_lowercase(), a);
            }
        }
    }
    labels
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(source: &str) -> Compiled {
        compile_with(source, &Options::default(), &|_| None)
    }

    #[test]
    fn a_hook_compiles_to_writes() {
        let c = build(
            "address $00012345\n\
             jmp :cave\n\
             \n\
             address $00100000\n\
             cave:\n\
                 mov dword ptr [esi + 0x10], 0x63 // full health\n\
                 jmp $0001234A\n",
        );
        assert!(!c.has_errors(), "{:?}", c.diagnostics);
        // jmp rel32 to 0x100000 from 0x1234A.
        let jmp = 0x0010_0000u32.wrapping_sub(0x0001_234A);
        assert_eq!(c.codes[0], Code { code: 0x0001_2345, value: 0xE9, line: 2 });
        assert_eq!(c.codes[1].code, 0x1001_2346);
        assert_eq!(c.codes[1].value, jmp & 0xFFFF);
        assert_eq!(c.labels["cave"], 0x0010_0000);
        // mov dword ptr [esi + 0x10], 0x63: C7 46 10 63 00 00 00.
        assert_eq!(c.codes.iter().find(|w| w.code == 0x2010_0000).unwrap().value, 0x6310_46C7);
    }

    #[test]
    fn data_codes_and_constants() {
        let c = build(
            "const LIVES = 99\n\
             address $00200000\n\
             hexcode LIVES, $DEADBEEF\n\
             string \"Hi\"\n\
             float 1.5\n\
             2002F000 0000270F\n",
        );
        assert!(!c.has_errors(), "{:?}", c.diagnostics);
        // "Hi\0" and the float's first byte make the dword at ...08; the
        // float (1.5 = 3FC00000) ends with a 16-bit and an 8-bit write.
        assert_eq!(
            c.code_text(),
            "20200000 00000063\n20200004 DEADBEEF\n20200008 00006948\n\
             1020000C 0000C000\n0020000E 0000003F\n2002F000 0000270F\n"
        );
    }

    #[test]
    fn errors_point_at_their_lines() {
        let c = build("address $1000\nnop\nfrob eax\nif eax == 3\nendif\naddress $80000000\nnop\n");
        let lines: Vec<(usize, &str)> =
            c.diagnostics.iter().map(|d| (d.line, d.code.as_deref().unwrap_or(""))).collect();
        assert!(lines.contains(&(3, "CDS0030")), "{lines:?}");
        assert!(lines.contains(&(4, "CDS0050")), "{lines:?}");
        assert!(lines.contains(&(7, "CDS0040")), "{lines:?}");
        assert!(c.has_errors());
    }

    #[test]
    fn the_standard_library_assembles() {
        let c = build("address $00300000\ninclude \"StdLib/stdlib.cds\"\n");
        assert!(!c.has_errors(), "{:?}", c.diagnostics);
        assert!(c.labels.contains_key("memcpy") && c.labels.contains_key("strlen"));
    }
}
