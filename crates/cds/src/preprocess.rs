//! The first pass: text in, lines out.
//!
//! - Comments: `//`, `;` and `@` to the end of the line, `/* */` across
//!   lines (not inside `"strings"`). `#` is not a comment marker (the
//!   sister dialects' immediates use it). Ported from NdsEmulator's CDS.
//! - `include "file.cds"`: relative to the including file, then the
//!   standard library (`StdLib/` in the name is optional). Each file is
//!   inlined once.
//! - `const NAME = value` / `const NAME value`, `alias name = esi`: replaced
//!   as text from there on.
//! - `macro name(a, b)` / `macro name a, b` ... `endmacro`, used as
//!   `name(x, y)` or `name x, y`.
//! - `if CONST [op value]` ... `else` ... `endif` whose left side is not a
//!   register: decided here (an unknown name is 0). A register condition is
//!   left for [`crate::lower`].
//! - `scope Name { ... }`: labels defined inside become `Name.label`; from
//!   outside, `:Name.label`.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use xbox_cpu::asm::is_register;

use crate::stdlib;
use crate::text::{
    dir_of, first_word, join_path, replace_identifiers, split_arguments, try_number,
};

/// A line after a pass, still knowing where it came from.
#[derive(Clone, Debug)]
pub(crate) struct Line {
    /// The file it is in (`""` for the source compiled).
    pub(crate) file: String,
    /// Its 1-based line in that file.
    pub(crate) line: usize,
    /// The line of the source compiled it belongs to (an include's or a
    /// macro call's).
    pub(crate) origin: usize,
    pub(crate) text: String,
}

impl Line {
    pub(crate) fn with(&self, text: impl Into<String>) -> Self {
        Self { text: text.into(), ..self.clone() }
    }
}

/// A diagnostic while compiling.
#[derive(Clone, Debug)]
pub(crate) struct Raw {
    pub(crate) error: bool,
    pub(crate) code: &'static str,
    pub(crate) at: Line,
    pub(crate) message: String,
}

pub(crate) fn error(out: &mut Vec<Raw>, at: &Line, code: &'static str, message: String) {
    out.push(Raw { error: true, code, at: at.clone(), message });
}

pub(crate) fn warning(out: &mut Vec<Raw>, at: &Line, code: &'static str, message: String) {
    out.push(Raw { error: false, code, at: at.clone(), message });
}

const MAX_DEPTH: usize = 32;
const COMPARISONS: [&str; 10] = ["<=u", ">=u", "<u", ">u", "==", "!=", "<=", ">=", "<", ">"];

struct Conditional {
    compile_time: bool,
    active: bool,
    taken: bool,
    parent_active: bool,
}

struct Macro {
    name: String,
    parameters: Vec<String>,
    body: Vec<Line>,
}

pub(crate) struct Preprocessor<'a> {
    read: &'a dyn Fn(&Path) -> Option<String>,
    /// Where the source compiled includes from.
    base_dir: String,
    included: HashSet<String>,
    symbols: HashMap<String, String>,
    macros: HashMap<String, Macro>,
    pub(crate) diagnostics: Vec<Raw>,
}

impl<'a> Preprocessor<'a> {
    pub(crate) fn new(read: &'a dyn Fn(&Path) -> Option<String>, base_dir: Option<&Path>) -> Self {
        Self {
            read,
            base_dir: base_dir.map(|d| d.to_string_lossy().into_owned()).unwrap_or_default(),
            included: HashSet::new(),
            symbols: HashMap::new(),
            macros: HashMap::new(),
            diagnostics: Vec::new(),
        }
    }

    pub(crate) fn run(&mut self, source: &str) -> Vec<Line> {
        let mut out = Vec::new();
        self.process(strip_comments(source, ""), &mut out, 0);
        out
    }

    fn process(&mut self, lines: Vec<Line>, out: &mut Vec<Line>, depth: usize) {
        if depth > MAX_DEPTH {
            if let Some(first) = lines.first() {
                let message = "Includes or macros nest too deeply (more than 32 levels).".into();
                error(&mut self.diagnostics, first, "CDS0001", message);
            }
            return;
        }
        let mut conditions: Vec<Conditional> = Vec::new();
        let mut i = 0;
        while i < lines.len() {
            let line = &lines[i];
            i += 1;
            if line.text.is_empty() {
                continue;
            }
            let word = first_word(&line.text).to_owned();
            let rest = line.text[word.len()..].trim().to_owned();
            let active = conditions.last().is_none_or(|c| c.active);

            // Conditional compilation is tracked even inside inactive branches.
            match word.as_str() {
                "if" => {
                    let condition = self.substitute(&rest);
                    if is_register_condition(&condition) {
                        conditions.push(Conditional {
                            compile_time: false,
                            active,
                            taken: false,
                            parent_active: active,
                        });
                        if active {
                            out.push(line.with(format!("if {condition}")));
                        }
                    } else {
                        let value = active && self.evaluate(&condition, line);
                        conditions.push(Conditional {
                            compile_time: true,
                            active: active && value,
                            taken: value,
                            parent_active: active,
                        });
                    }
                    continue;
                }
                "else" => {
                    match conditions.last_mut() {
                        None => {
                            error(
                                &mut self.diagnostics,
                                line,
                                "CDS0031",
                                "else without if.".into(),
                            );
                        }
                        Some(c) if !c.compile_time => {
                            if c.parent_active {
                                out.push(line.clone());
                            }
                        }
                        Some(c) => {
                            c.active = c.parent_active && !c.taken;
                            c.taken = true;
                        }
                    }
                    continue;
                }
                "endif" => {
                    match conditions.pop() {
                        None => error(
                            &mut self.diagnostics,
                            line,
                            "CDS0031",
                            "endif without if.".into(),
                        ),
                        Some(c) if !c.compile_time && c.parent_active => out.push(line.clone()),
                        Some(_) => {}
                    }
                    continue;
                }
                _ => {}
            }
            if !active {
                continue;
            }
            match word.as_str() {
                "include" => self.include(&rest, line, out, depth),
                "const" | "alias" => self.define(&rest, line, &word),
                "macro" => i = self.define_macro(&lines, i - 1, &rest) + 1,
                "endmacro" => {
                    error(&mut self.diagnostics, line, "CDS0031", "endmacro without macro.".into());
                }
                "scope" => i = self.scope(&lines, i - 1, &rest, out, depth) + 1,
                _ => {
                    let substituted = self.substitute(&line.text);
                    if !self.expand_macro(&substituted, line, out, depth) {
                        out.push(line.with(substituted));
                    }
                }
            }
        }
        if let Some(last) = lines.last() {
            for _ in &conditions {
                error(&mut self.diagnostics, last, "CDS0031", "if without endif.".into());
            }
        }
    }

    fn include(&mut self, rest: &str, line: &Line, out: &mut Vec<Line>, depth: usize) {
        let name = rest.trim().trim_matches(['"', '<', '>']);
        if name.is_empty() {
            error(
                &mut self.diagnostics,
                line,
                "CDS0001",
                "include needs a file name in quotes.".into(),
            );
            return;
        }
        let dir = if line.file.is_empty() {
            self.base_dir.clone()
        } else {
            dir_of(&line.file).to_owned()
        };
        let mut found: Option<(String, String)> = None;
        if !dir.is_empty() {
            let full = join_path(&dir, name);
            if let Some(text) = (self.read)(Path::new(&full)) {
                found = Some((full, text));
            }
        }
        if found.is_none() {
            let bare = name
                .strip_prefix("StdLib/")
                .or_else(|| name.strip_prefix("StdLib\\"))
                .or_else(|| name.strip_prefix("stdlib/"))
                .unwrap_or(name);
            found = [name, bare]
                .iter()
                .find_map(|n| stdlib::file(n))
                .map(|(n, text)| (format!("StdLib/{n}"), text.to_owned()));
        }
        let Some((key, text)) = found else {
            error(
                &mut self.diagnostics,
                line,
                "CDS0030",
                format!("Can't find the include file \"{name}\"."),
            );
            return;
        };
        if !self.included.insert(key.to_lowercase()) {
            return; // each file once
        }
        // An include's lines belong, for the source compiled, to the include line.
        let lines = strip_comments(&text, &key)
            .into_iter()
            .map(|l| Line { origin: line.origin, ..l })
            .collect();
        self.process(lines, out, depth + 1);
    }

    fn define(&mut self, rest: &str, line: &Line, kind: &str) {
        let name_end =
            rest.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(rest.len());
        let name = &rest[..name_end];
        let after = rest[name_end..].trim_start();
        let value = after.strip_prefix('=').map_or(after, str::trim_start).trim();
        let valid = name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && !value.is_empty()
            && (after.starts_with('=') || rest[name_end..].starts_with(char::is_whitespace));
        if !valid {
            let message = format!("{kind} needs a name and a value: {kind} NAME = value.");
            error(&mut self.diagnostics, line, "CDS0001", message);
            return;
        }
        let value = self.substitute(value);
        self.symbols.insert(name.to_owned(), value);
    }

    /// Constants and aliases replaced (whole identifiers, not inside
    /// strings or after `:` / `.`).
    fn substitute(&self, text: &str) -> String {
        if self.symbols.is_empty() || text.is_empty() {
            return text.to_owned();
        }
        replace_identifiers(text, true, |id| self.symbols.get(id).cloned())
    }

    fn evaluate(&mut self, condition: &str, line: &Line) -> bool {
        for op in COMPARISONS {
            let Some(at) = condition.find(op).filter(|&at| at > 0) else { continue };
            let (Some(a), Some(b)) =
                (try_number(&condition[..at]), try_number(&condition[at + op.len()..]))
            else {
                let message = format!(
                    "\"{condition}\" is not a constant condition (use const values, or a register for \
                     a run-time if)."
                );
                error(&mut self.diagnostics, line, "CDS0001", message);
                return false;
            };
            let (ua, ub) = (a as u32, b as u32);
            return match op {
                "==" => a == b,
                "!=" => a != b,
                "<" => a < b,
                ">" => a > b,
                "<=" => a <= b,
                ">=" => a >= b,
                "<u" => ua < ub,
                ">u" => ua > ub,
                "<=u" => ua <= ub,
                _ => ua >= ub,
            };
        }
        if let Some(v) = try_number(condition) {
            return v != 0;
        }
        // An unknown name is false, so "if DEBUG" works without defining DEBUG.
        let t = condition.trim();
        if t.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && t.chars().all(|c| c.is_alphanumeric() || c == '_')
        {
            return false;
        }
        error(
            &mut self.diagnostics,
            line,
            "CDS0001",
            format!("\"{condition}\" is not a constant condition."),
        );
        false
    }

    /// Reads a macro from `lines[i]` to its `endmacro`; the index of that.
    fn define_macro(&mut self, lines: &[Line], i: usize, rest: &str) -> usize {
        let header = &lines[i];
        let name_end =
            rest.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(rest.len());
        let name = &rest[..name_end];
        if !name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
            error(
                &mut self.diagnostics,
                header,
                "CDS0001",
                "macro needs a name: macro name(a, b).".into(),
            );
            return skip_to(lines, i, "endmacro");
        }
        let after = rest[name_end..].trim();
        let parameters = after.strip_prefix('(').and_then(|p| p.strip_suffix(')')).unwrap_or(after);
        let parameters = parameters
            .split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(str::to_owned)
            .collect();
        let mut j = i + 1;
        while j < lines.len() && first_word(&lines[j].text) != "endmacro" {
            j += 1;
        }
        if j >= lines.len() {
            error(
                &mut self.diagnostics,
                header,
                "CDS0031",
                format!("macro {name} has no endmacro."),
            );
        }
        let body = lines[i + 1..j.min(lines.len())].to_vec();
        self.macros.insert(name.to_lowercase(), Macro { name: name.to_owned(), parameters, body });
        j
    }

    fn expand_macro(&mut self, text: &str, line: &Line, out: &mut Vec<Line>, depth: usize) -> bool {
        let name = first_word(text);
        let Some(m) = self.macros.get(&name.to_lowercase()) else { return false };
        let mut args = text[name.len()..].trim();
        if let Some(inner) = args.strip_prefix('(').and_then(|a| a.strip_suffix(')')) {
            args = inner;
        }
        let values = split_arguments(args);
        if values.len() != m.parameters.len() {
            let message = format!(
                "macro {} takes {} argument(s), got {}.",
                m.name,
                m.parameters.len(),
                values.len()
            );
            error(&mut self.diagnostics, line, "CDS0032", message);
            return true;
        }
        let body = m
            .body
            .iter()
            .map(|b| {
                let text = replace_identifiers(&b.text, false, |id| {
                    m.parameters.iter().position(|p| p == id).map(|k| values[k].clone())
                });
                Line { file: line.file.clone(), line: line.line, origin: line.origin, text }
            })
            .collect();
        self.process(body, out, depth + 1);
        true
    }

    /// Reads a scope from `lines[i]` to its `}`; the index of that.
    fn scope(
        &mut self,
        lines: &[Line],
        i: usize,
        rest: &str,
        out: &mut Vec<Line>,
        depth: usize,
    ) -> usize {
        let header = &lines[i];
        let name = rest.trim_end_matches('{').trim();
        if name.is_empty()
            || !name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            || !name.chars().all(|c| c.is_alphanumeric() || c == '_')
        {
            error(
                &mut self.diagnostics,
                header,
                "CDS0001",
                "scope needs a name: scope Name { ... }.".into(),
            );
            return i;
        }
        let mut j = i + 1;
        if !rest.ends_with('{') {
            while j < lines.len() && lines[j].text.is_empty() {
                j += 1;
            }
            if j >= lines.len() || lines[j].text != "{" {
                error(
                    &mut self.diagnostics,
                    header,
                    "CDS0031",
                    format!("scope {name} needs a {{ ... }} block."),
                );
                return i;
            }
            j += 1;
        }
        let start = j;
        let mut braces = 1;
        while j < lines.len() {
            let t = &lines[j].text;
            if t == "}" {
                braces -= 1;
                if braces == 0 {
                    break;
                }
            }
            if t.ends_with('{') {
                braces += 1;
            }
            j += 1;
        }
        if j >= lines.len() {
            error(
                &mut self.diagnostics,
                header,
                "CDS0031",
                format!("scope {name} is not closed with }}."),
            );
        }
        let mut inner = Vec::new();
        self.process(lines[start..j.min(lines.len())].to_vec(), &mut inner, depth + 1);
        let local: HashSet<String> =
            inner.iter().filter_map(|l| label_definition(&l.text)).collect();
        for l in inner {
            let mut t = l.text.clone();
            if let Some(def) = label_definition(&t).filter(|d| local.contains(d)) {
                let bare = t.strip_prefix(':').unwrap_or(&t);
                let after = bare[def.len() + 1..].trim().to_owned();
                t = format!("{name}.{def}: {after}").trim_end().to_owned();
            }
            t = qualify_references(&t, name, &local);
            out.push(l.with(t));
        }
        j
    }
}

/// `name:` (or `:name:`) at the start of a line, followed by whitespace or
/// nothing: the name.
pub(crate) fn label_definition(text: &str) -> Option<String> {
    let t = text.strip_prefix(':').unwrap_or(text);
    let end = t.find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.'))?;
    let name = &t[..end];
    let after = &t[end..];
    let valid = name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && after.starts_with(':')
        && after[1..].chars().next().is_none_or(char::is_whitespace);
    valid.then(|| name.to_owned())
}

/// `:label` references (not after a word character or `.`) to labels in
/// `local` become `:scope.label`.
fn qualify_references(text: &str, scope: &str, local: &HashSet<String>) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev: Option<char> = None;
    let mut i = 0;
    while i < text.len() {
        let c = text[i..].chars().next().unwrap_or(' ');
        if c == ':' && !prev.is_some_and(|p| p.is_alphanumeric() || p == '_' || p == '.') {
            let rest = &text[i + 1..];
            let end = rest
                .find(|ch: char| !(ch.is_alphanumeric() || ch == '_' || ch == '.'))
                .unwrap_or(rest.len());
            let name = &rest[..end];
            if name.starts_with(|ch: char| ch.is_ascii_alphabetic() || ch == '_') {
                if local.contains(name) {
                    out.push_str(&format!(":{scope}.{name}"));
                } else {
                    out.push(':');
                    out.push_str(name);
                }
                prev = name.chars().last();
                i += 1 + end;
                continue;
            }
        }
        out.push(c);
        prev = Some(c);
        i += c.len_utf8();
    }
    out
}

fn skip_to(lines: &[Line], i: usize, end: &str) -> usize {
    (i + 1..lines.len()).find(|&j| first_word(&lines[j].text) == end).unwrap_or(lines.len())
}

/// A run-time `if`: its left side is a register.
pub(crate) fn is_register_condition(condition: &str) -> bool {
    let mut left = condition.trim();
    for op in COMPARISONS {
        if let Some(at) = left.find(op).filter(|&at| at > 0) {
            left = &left[..at];
            break;
        }
    }
    is_register(left.trim())
}

/// The lines of a file with their comments removed, trimmed.
pub(crate) fn strip_comments(source: &str, file: &str) -> Vec<Line> {
    let mut lines = Vec::new();
    let mut block = false;
    for (n, line) in source.replace("\r\n", "\n").split('\n').enumerate() {
        let mut text = String::new();
        let mut quote = false;
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            let next = chars.get(i + 1).copied();
            i += 1;
            if block {
                if c == '*' && next == Some('/') {
                    block = false;
                    i += 1;
                }
                continue;
            }
            if quote {
                text.push(c);
                if c == '\\' && next.is_some() {
                    text.push(chars[i]);
                    i += 1;
                } else if c == '"' {
                    quote = false;
                }
                continue;
            }
            match (c, next) {
                ('"', _) => {
                    quote = true;
                    text.push(c);
                }
                ('/', Some('*')) => {
                    block = true;
                    i += 1;
                }
                ('/', Some('/')) | (';' | '@', _) => break,
                _ => text.push(c),
            }
        }
        lines.push(Line {
            file: file.to_owned(),
            line: n + 1,
            origin: n + 1,
            text: text.trim().to_owned(),
        });
    }
    lines
}
