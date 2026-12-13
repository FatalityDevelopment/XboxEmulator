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
//! Between them, [`lower`] turns CDS's statements into x86 (`setreg`,
//! `mem[...] op= value`, `pointer`, run-time `if`/`while`/`repeat`,
//! functions and calls), cheat codes (`freeze`, `cond`, `timer`) and
//! sidecars (`assert`, `breakpoint`, `watchpoint`, `log`).
//!
//! Patch bytes become raw writes (`0` 8-bit, `1` 16-bit, `2` 32-bit, on
//! linear addresses below 0x1000_0000); a line of two 8-digit hex words is
//! a code kept as written.

mod lower;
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
    /// Asserts, breakpoints, watchpoints and logs.
    pub sidecars: Vec<Sidecar>,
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

/// What a pass made.
#[derive(Default)]
struct Output {
    /// Patch bytes by address, with the line that wrote each.
    bytes: BTreeMap<u32, (u8, Line)>,
    /// Codes written as codes.
    cheats: Vec<(u32, u32, Line)>,
    labels: HashMap<String, u32>,
    sidecars: Vec<(Sidecar, Line)>,
}

/// A watchpoint's access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// Loads.
    Read,
    /// Stores.
    Write,
    /// Both.
    ReadWrite,
}

/// An assert's comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssertOp {
    /// `==`
    Equal,
    /// `!=`
    NotEqual,
    /// `<`: memory below the value.
    Less,
    /// `>`: memory above the value.
    Greater,
}

/// What a script asks the debugger for besides its codes.
#[allow(missing_docs)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sidecar {
    Assert { address: u32, op: AssertOp, value: u32, line: usize },
    Breakpoint { address: u32, line: usize },
    Watchpoint { address: u32, size: u32, access: Access, line: usize },
    Log { message: String, line: usize },
}

/// A `.sidecar kind rest` line (from `assert`, `breakpoint`, `watchpoint`,
/// `log`, `print`), at `at`.
fn sidecar(
    text: &str,
    at: u32,
    placed: bool,
    known: &HashMap<String, u32>,
    external: &HashMap<String, u32>,
) -> Result<Sidecar, String> {
    let kind = first_word(text);
    let rest = text[kind.len()..].trim();
    let value = |t: &str| evaluate(t, known, external).map(|v| v as u32);
    match kind {
        "log" | "print" => string_bytes(rest)
            .map(|b| Sidecar::Log { message: String::from_utf8_lossy(&b).into_owned(), line: 0 })
            .ok_or_else(|| format!("{kind} \"text\".")),
        "breakpoint" if rest.is_empty() => {
            if placed {
                Ok(Sidecar::Breakpoint { address: at, line: 0 })
            } else {
                Err("breakpoint without an address before the first address directive.".into())
            }
        }
        "breakpoint" => Ok(Sidecar::Breakpoint { address: value(rest)?, line: 0 }),
        "watchpoint" => {
            let mut parts: Vec<&str> = rest.split_whitespace().collect();
            let access = match parts.first().map(|p| p.to_lowercase()).as_deref() {
                Some("read") => Some(Access::Read),
                Some("write") => Some(Access::Write),
                Some("rw") => Some(Access::ReadWrite),
                _ => None,
            };
            if access.is_some() {
                parts.remove(0);
            }
            let address = match parts.len() {
                1 | 2 => value(parts[0])?,
                _ => return Err("watchpoint [read|write|rw] address [size].".into()),
            };
            let size = parts
                .get(1)
                .and_then(|s| s.parse().ok())
                .filter(|s| matches!(s, 1 | 2 | 4))
                .unwrap_or(4);
            Ok(Sidecar::Watchpoint {
                address,
                size,
                access: access.unwrap_or(Access::Write),
                line: 0,
            })
        }
        _ => {
            let usage = "assert mem[address] OP value, OP = == != < >.";
            let inner = rest.strip_prefix("mem").ok_or(usage)?;
            let inner =
                inner.strip_prefix(|c| c == '.').map_or(inner, |r| r.get(1..).unwrap_or(""));
            let inner = inner.strip_prefix('[').ok_or(usage)?;
            let (address, tail) = inner.split_once(']').ok_or(usage)?;
            let tail = tail.trim();
            let (op, v) = [
                ("==", AssertOp::Equal),
                ("!=", AssertOp::NotEqual),
                ("<", AssertOp::Less),
                (">", AssertOp::Greater),
            ]
            .iter()
            .find_map(|(t, op)| tail.strip_prefix(t).map(|v| (*op, v)))
            .ok_or(usage)?;
            Ok(Sidecar::Assert { address: value(address)?, op, value: value(v)?, line: 0 })
        }
    }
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
            ".equ" => {
                let args = text::split_arguments(rest);
                match (&args[..], args.get(1).map(|v| evaluate(v, known, external))) {
                    ([name, _], Some(Ok(v))) => {
                        out.labels.insert(name.to_lowercase(), v as u32);
                    }
                    (_, Some(Err(e))) => fail("CDS0010", e),
                    _ => fail("CDS0005", "extern function name(a) at ADDRESS.".into()),
                }
            }
            ".sidecar" => {
                if last {
                    match sidecar(rest, at, placed, known, external) {
                        Ok(s) => out.sidecars.push((s, line.clone())),
                        Err(e) => fail("CDS0001", e),
                    }
                }
            }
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
    let lines = lower::Lowering::new(&mut raw).run(lines);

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

    let sidecars = output
        .sidecars
        .into_iter()
        .map(|(mut s, at)| {
            match &mut s {
                Sidecar::Assert { line, .. }
                | Sidecar::Breakpoint { line, .. }
                | Sidecar::Watchpoint { line, .. }
                | Sidecar::Log { line, .. } => *line = at.origin,
            }
            s
        })
        .collect();
    let labels = output.labels.into_iter().filter(|(name, _)| !lower::is_generated(name)).collect();
    Compiled { codes, words, diagnostics, labels, sidecars }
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
        let sidecars: Vec<_> = self
            .sidecars
            .iter()
            .map(|s| match s {
                Sidecar::Assert { address, op, value, line } => json!({
                    "kind": "assert", "address": hex(*address), "equal": *op == AssertOp::Equal,
                    "op": match op {
                        AssertOp::Equal => "==",
                        AssertOp::NotEqual => "!=",
                        AssertOp::Less => "<",
                        AssertOp::Greater => ">",
                    },
                    "value": hex(*value), "line": line,
                }),
                Sidecar::Breakpoint { address, line } => {
                    json!({"kind": "breakpoint", "address": hex(*address), "line": line})
                }
                Sidecar::Watchpoint { address, size, access, line } => json!({
                    "kind": "watchpoint", "address": hex(*address), "size": size,
                    "access": match access {
                        Access::Read => "read",
                        Access::Write => "write",
                        Access::ReadWrite => "readwrite",
                    },
                    "line": line,
                }),
                Sidecar::Log { message, line } => {
                    json!({"kind": "log", "message": message, "line": line})
                }
            })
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
            "codes": codes, "words": words, "sidecars": sidecars, "diagnostics": diagnostics,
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
        let c = build("address $1000\nnop\nfrob eax\nwhile eax\nendif\naddress $80000000\nnop\n");
        let lines: Vec<(usize, &str)> =
            c.diagnostics.iter().map(|d| (d.line, d.code.as_deref().unwrap_or(""))).collect();
        assert!(lines.contains(&(3, "CDS0030")), "{lines:?}");
        assert!(lines.contains(&(4, "CDS0004")), "{lines:?}");
        assert!(lines.contains(&(5, "CDS0031")), "{lines:?}");
        assert!(lines.contains(&(7, "CDS0040")), "{lines:?}");
        assert!(c.has_errors());
    }

    #[test]
    fn the_standard_library_assembles() {
        let c = build("address $00300000\ninclude \"StdLib/stdlib.cds\"\n");
        assert!(!c.has_errors(), "{:?}", c.diagnostics);
        assert!(c.labels.contains_key("memcpy") && c.labels.contains_key("strlen"));
    }

    /// The patch's bytes from `from`, as instructions.
    fn listing(c: &Compiled, from: u32) -> Vec<String> {
        let mut bytes = Vec::new();
        for w in &c.words {
            let at = (w.address - from) as usize;
            bytes.resize(bytes.len().max(at + w.size as usize), 0);
            bytes[at..at + w.size as usize]
                .copy_from_slice(&w.value.to_le_bytes()[..w.size as usize]);
        }
        let mut out = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            let d = xbox_cpu::disassemble(&bytes[at..], from + at as u32, true);
            out.push(d.text);
            at += d.len.max(1);
        }
        out
    }

    #[test]
    fn statements_lower_to_x86() {
        let c = build(
            "address $00100000\n\
             setreg ebx, $10\n\
             mem.w[$00123456] = 99\n\
             mem.b[esi + 4] += 1\n\
             if eax == 3\n\
                 mov ecx, 1\n\
             else\n\
                 mov ecx, 2\n\
             endif\n",
        );
        assert!(!c.has_errors(), "{:?}", c.diagnostics);
        assert_eq!(
            listing(&c, 0x10_0000),
            [
                "mov ebx, 0x10",
                "mov dword ptr [0x123456], 0x63",
                "add byte ptr [esi + 0x4], 0x1",
                "cmp eax, 0x3",
                "jne 0x100026",
                "mov ecx, 0x1",
                "jmp 0x10002b",
                "mov ecx, 0x2",
            ]
        );
    }

    #[test]
    fn loops_functions_and_pointers() {
        let c = build(
            "address $00100000\n\
             repeat 3\n\
                 inc eax\n\
             endrepeat\n\
             add2(1, 2)\n\
             pointer $00200000 + $10 + 4 = 7\n\
             ret\n\
             function add2(a, b) {\n\
                 mov eax, a\n\
                 add eax, b\n\
                 return\n\
             }\n",
        );
        assert!(!c.has_errors(), "{:?}", c.diagnostics);
        let l = listing(&c, 0x10_0000);
        let text = l.join("\n");
        for expected in [
            "push ecx\nmov ecx, 0x3\npush ecx\ninc eax\npop ecx\ndec ecx\njne",
            "push 0x2\npush 0x1\ncall",
            "add esp, 0x8",
            "push eax\nmov eax, dword ptr [0x200000]\ntest eax, eax\nje",
            "mov eax, dword ptr [eax + 0x10]\ntest eax, eax\nje",
            "mov dword ptr [eax + 0x4], 0x7\npop eax",
            "push ebp\nmov ebp, esp\nmov eax, dword ptr [ebp + 0x8]\nadd eax, dword ptr [ebp + 0xc]\nmov esp, ebp\npop ebp\nret",
        ] {
            assert!(text.contains(expected), "{expected}\nin\n{text}");
        }
        assert!(c.labels.contains_key("add2"));
        assert!(!c.labels.keys().any(|k| k.starts_with("__cds")));
    }

    #[test]
    fn cheat_statements_and_sidecars() {
        let c = build(
            "freeze half $00200000 = $270F\n\
             cond mem[$00200010] == 1\n\
                 freeze byte $00200020 = 5\n\
                 00200024 00000001\n\
             endcond\n\
             timer 4\n\
                 freeze $00200030 = $12345678\n\
             endtimer\n\
             extern function SetHealth(v) at $00012000\n\
             address $00100000\n\
             call :SetHealth\n\
             breakpoint\n\
             watchpoint rw $00200000 2\n\
             assert mem[$00200000] == 9999\n\
             log \"done\"\n",
        );
        assert!(!c.has_errors(), "{:?}", c.diagnostics);
        let text = c.code_text();
        assert!(
            text.ends_with(
                "10200000 0000270F\nE0020001 00200010\n00200020 00000005\n00200024 00000001\n\
                 C0010000 00000003\n20200030 12345678\n"
            ),
            "{text}"
        );
        assert_eq!(c.labels["sethealth"], 0x12000);
        let json = c.to_json();
        let sidecars = json["sidecars"].as_array().unwrap();
        assert_eq!(sidecars.len(), 4);
        assert_eq!(sidecars[0]["kind"], "breakpoint");
        assert_eq!(sidecars[0]["address"], "00100005");
        assert_eq!(sidecars[1]["access"], "readwrite");
        assert_eq!(sidecars[2]["value"], "0000270F");
        assert_eq!(sidecars[3]["message"], "done");
    }
}
