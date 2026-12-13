//! The lowering pass: CDS's statements as x86 instructions, cheat codes
//! and sidecars, before the Xbox pass assembles them. Plain instructions
//! and directives pass through. Generated labels are `__cds<n>`.
//!
//! - `setreg reg, value` / `li`: `mov reg, value`; `la reg, :label`.
//! - `mem[.b|.h|.w][address] OP value`, OP one of `= += -= |= &= ^= <<=
//!   >>=`: one instruction on the operand (`address` as an x86 memory
//!   operand: `$00123456`, `esi + 0x10`).
//! - `pointer[.b|.h|.w] base + off ... + off = value`: reads the pointer at
//!   `base`, adds each offset and reads again, and writes `value` at the
//!   last; skipped when a pointer on the way is 0. Uses EAX, saved around.
//! - `if reg OP value` ... `else` ... `endif` (`== != < > <= >=` signed,
//!   `<u >u <=u >=u` unsigned), `while` ... `endwhile`, `repeat N` ...
//!   `endrepeat` (ECX counts, saved around the loop and each pass).
//! - `function name(a, b) {` ... `}` (cdecl: arguments on the stack, an
//!   EBP frame, parameters by name, `return [value]` in EAX), `extern
//!   function name(a) at ADDRESS`, and calls `name(arg, ...)`: pushed
//!   right to left, popped by the caller.
//! - Cheat codes: `freeze [byte|half|word] address = value` (a write each
//!   frame), `cond mem[.b][address] OP value` ... `endcond` (the codes
//!   inside run while memory compares so: 16 bits, or 8 with `.b`; `== !=
//!   < >`), `timer N` ... `endtimer` (every Nth frame, N a power of two).
//! - Sidecars for the debugger: `assert mem[address] OP value`,
//!   `breakpoint [address]`, `watchpoint [read|write|rw] address [size]`,
//!   `log "text"` / `print`.

use std::collections::HashMap;

use crate::preprocess::{Line, Raw, error, warning};
use crate::text::{first_word, replace_identifiers, split_arguments, try_number};

/// What lowering hands the Xbox pass: lines, with the sidecars' as
/// directives it reads (`.sidecar kind ...`).
pub(crate) struct Lowering<'a> {
    raw: &'a mut Vec<Raw>,
    next_label: usize,
    functions: HashMap<String, usize>,
}

/// Comparison, jump when it holds, jump when it does not.
const COMPARISONS: [(&str, &str, &str); 10] = [
    ("<=u", "jbe", "ja"),
    (">=u", "jae", "jb"),
    ("<u", "jb", "jae"),
    (">u", "ja", "jbe"),
    ("==", "je", "jne"),
    ("!=", "jne", "je"),
    ("<=", "jle", "jg"),
    (">=", "jge", "jl"),
    ("<", "jl", "jge"),
    (">", "jg", "jle"),
];

/// An open block.
enum Block {
    If { otherwise: String, end: String, has_else: bool },
    While { top: String, end: String },
    Repeat { top: String },
    Function { parameters: Vec<String> },
    Cond { at: usize, count: usize },
    Timer { at: usize, count: usize },
}

fn size_of(suffix: Option<&str>) -> (&'static str, u32) {
    match suffix {
        Some("b") => ("byte", 1),
        Some("h") => ("word", 2),
        _ => ("dword", 4),
    }
}

/// `mem[.b|.h|.w][inside]`: the size suffix and what is inside.
fn mem_operand(text: &str) -> Option<(Option<&str>, &str, &str)> {
    let rest = text.strip_prefix("mem")?;
    let (suffix, rest) = match rest.strip_prefix('.') {
        Some(r) => {
            let s = r.get(..1)?;
            (Some(s), &r[1..])
        }
        None => (None, rest),
    };
    let rest = rest.strip_prefix('[')?;
    let close = rest.find(']')?;
    Some((suffix, rest[..close].trim(), rest[close + 1..].trim()))
}

/// An address for a memory operand: `$hex` numbers become `0x`.
fn x86_address(text: &str) -> String {
    let t = text.trim();
    match try_number(t) {
        Some(n) => format!("{:#x}", n as u32),
        None => t.replace('$', "0x"),
    }
}

/// A value for an instruction operand.
fn x86_value(text: &str) -> String {
    let t = text.trim();
    match try_number(t) {
        Some(n) => format!("{:#x}", n as u32),
        None => t.to_owned(),
    }
}

/// Splits `left OP right` at the first comparison.
fn comparison(text: &str) -> Option<(&str, &'static str, &'static str, &str)> {
    COMPARISONS.iter().find_map(|&(op, yes, no)| {
        let at = text.find(op).filter(|&at| at > 0)?;
        Some((text[..at].trim(), yes, no, text[at + op.len()..].trim()))
    })
}

impl<'a> Lowering<'a> {
    pub(crate) fn new(raw: &'a mut Vec<Raw>) -> Self {
        Self { raw, next_label: 0, functions: HashMap::new() }
    }

    fn label(&mut self) -> String {
        self.next_label += 1;
        format!("__cds{}", self.next_label)
    }

    pub(crate) fn run(&mut self, lines: Vec<Line>) -> Vec<Line> {
        // Functions first, so calls before a definition are known.
        for line in &lines {
            let t = line.text.trim();
            let decl = t.strip_prefix("extern ").map_or(t, str::trim);
            if let Some(rest) = decl.strip_prefix("function ") {
                if let Some(open) = rest.find('(') {
                    let name = rest[..open].trim().to_lowercase();
                    let close = rest.find(')').unwrap_or(rest.len());
                    let arguments = split_arguments(&rest[open + 1..close]).len();
                    self.functions.insert(name, arguments);
                }
            }
        }
        let mut out = Vec::new();
        let mut blocks: Vec<(Block, Line)> = Vec::new();
        for line in lines {
            let text = line.text.trim().to_owned();
            if text.is_empty() {
                continue;
            }
            // Function parameters by name inside a function.
            let text = match blocks.iter().rev().find_map(|(b, _)| match b {
                Block::Function { parameters } => Some(parameters.clone()),
                _ => None,
            }) {
                Some(parameters) if !parameters.is_empty() => {
                    replace_identifiers(&text, true, |word| {
                        let k = parameters.iter().position(|p| p.eq_ignore_ascii_case(word))?;
                        Some(format!("dword ptr [ebp + {}]", 8 + 4 * k))
                    })
                }
                _ => text,
            };
            let word = first_word(&text).to_lowercase();
            let rest = text[first_word(&text).len()..].trim().to_owned();
            let emit = |out: &mut Vec<Line>, t: String| out.push(line.with(t));
            match word.as_str() {
                "setreg" | "li" | "la" => {
                    let args = split_arguments(&rest);
                    if let [reg, value] = &args[..] {
                        emit(&mut out, format!("mov {reg}, {}", x86_value(value)));
                    } else {
                        error(self.raw, &line, "CDS0002", format!("{word} reg, value."));
                    }
                }
                _ if text.starts_with("mem") && mem_operand(&text).is_some() => {
                    self.mem(&line, &text, &mut out);
                }
                _ if word.starts_with("pointer") => self.pointer(&line, &text, &mut out),
                "if" => {
                    let (otherwise, end) = (self.label(), self.label());
                    match comparison(&rest) {
                        Some((left, _, no, right)) => {
                            emit(&mut out, format!("cmp {left}, {}", x86_value(right)));
                            emit(&mut out, format!("{no} :{otherwise}"));
                        }
                        None => error(self.raw, &line, "CDS0004", "if reg OP value.".into()),
                    }
                    blocks.push((Block::If { otherwise, end, has_else: false }, line.clone()));
                }
                "else" => match blocks.last_mut() {
                    Some((Block::If { otherwise, end, has_else }, _)) if !*has_else => {
                        *has_else = true;
                        let (o, e) = (otherwise.clone(), end.clone());
                        emit(&mut out, format!("jmp :{e}"));
                        emit(&mut out, format!("{o}:"));
                    }
                    _ => error(self.raw, &line, "CDS0031", "else without if.".into()),
                },
                "endif" => match blocks.pop() {
                    Some((Block::If { otherwise, end, has_else }, _)) => {
                        if !has_else {
                            emit(&mut out, format!("{otherwise}:"));
                        }
                        emit(&mut out, format!("{end}:"));
                    }
                    other => self.mismatch(&line, "endif", other, &mut blocks),
                },
                "while" => {
                    let (top, end) = (self.label(), self.label());
                    emit(&mut out, format!("{top}:"));
                    match comparison(&rest) {
                        Some((left, _, no, right)) => {
                            emit(&mut out, format!("cmp {left}, {}", x86_value(right)));
                            emit(&mut out, format!("{no} :{end}"));
                        }
                        None => error(self.raw, &line, "CDS0004", "while reg OP value.".into()),
                    }
                    blocks.push((Block::While { top, end }, line.clone()));
                }
                "endwhile" => match blocks.pop() {
                    Some((Block::While { top, end }, _)) => {
                        emit(&mut out, format!("jmp :{top}"));
                        emit(&mut out, format!("{end}:"));
                    }
                    other => self.mismatch(&line, "endwhile", other, &mut blocks),
                },
                "repeat" => {
                    let top = self.label();
                    warning(
                        self.raw,
                        &line,
                        "CDS0003",
                        "repeat counts in ECX (saved around the loop and each pass).".into(),
                    );
                    emit(&mut out, "push ecx".into());
                    emit(&mut out, format!("mov ecx, {}", x86_value(&rest)));
                    emit(&mut out, format!("{top}:"));
                    emit(&mut out, "push ecx".into());
                    blocks.push((Block::Repeat { top }, line.clone()));
                }
                "endrepeat" => match blocks.pop() {
                    Some((Block::Repeat { top }, _)) => {
                        for t in ["pop ecx".to_owned(), "dec ecx".into(), format!("jne :{top}")] {
                            emit(&mut out, t);
                        }
                        emit(&mut out, "pop ecx".into());
                    }
                    other => self.mismatch(&line, "endrepeat", other, &mut blocks),
                },
                "function" => {
                    let (name, parameters) = function_head(&rest);
                    if name.is_empty() {
                        error(self.raw, &line, "CDS0005", "function name(a, b) {.".into());
                    }
                    for t in [format!("{name}:"), "push ebp".into(), "mov ebp, esp".into()] {
                        emit(&mut out, t);
                    }
                    blocks.push((Block::Function { parameters }, line.clone()));
                }
                "return" => {
                    if !blocks.iter().any(|(b, _)| matches!(b, Block::Function { .. })) {
                        error(self.raw, &line, "CDS0005", "return outside a function.".into());
                    }
                    if !rest.is_empty() {
                        emit(&mut out, format!("mov eax, {}", x86_value(&rest)));
                    }
                    for t in ["mov esp, ebp", "pop ebp", "ret"] {
                        emit(&mut out, t.into());
                    }
                }
                "}" | "endfunction" => match blocks.pop() {
                    Some((Block::Function { .. }, _)) => {
                        for t in ["mov esp, ebp", "pop ebp", "ret"] {
                            emit(&mut out, t.into());
                        }
                    }
                    other => self.mismatch(&line, "}", other, &mut blocks),
                },
                "{" => {}
                "extern" => {
                    let lower = rest.to_lowercase();
                    match (lower.strip_prefix("function "), lower.rfind(" at ")) {
                        (Some(_), Some(at)) => {
                            let (name, _) = function_head(&rest["function ".len()..]);
                            let address = rest[at + 4..].trim();
                            emit(&mut out, format!(".equ {name}, {address}"));
                        }
                        _ => error(
                            self.raw,
                            &line,
                            "CDS0005",
                            "extern function name(a) at ADDRESS.".into(),
                        ),
                    }
                }
                "freeze" => self.freeze(&line, &rest, &mut out, &mut blocks),
                "cond" | "timer" => {
                    self.open_cheat_block(&line, &word, &rest, &mut out, &mut blocks);
                }
                "endcond" | "endtimer" => {
                    let kind = &word[3..];
                    match blocks.pop() {
                        Some((Block::Cond { at, count }, _)) if kind == "cond" => {
                            close_cheat_block(&mut out, at, count, &line, self.raw);
                        }
                        Some((Block::Timer { at, count }, _)) if kind == "timer" => {
                            close_cheat_block(&mut out, at, count, &line, self.raw);
                        }
                        other => self.mismatch(&line, &word, other, &mut blocks),
                    }
                }
                "assert" | "breakpoint" | "watchpoint" | "log" | "print" => {
                    emit(&mut out, format!(".sidecar {word} {rest}"));
                }
                _ => {
                    if let Some((name, args)) = call(&text) {
                        if let Some(&expected) = self.functions.get(&name.to_lowercase()) {
                            let args = split_arguments(args);
                            if args.len() != expected {
                                let message = format!(
                                    "{name} takes {expected} arguments, not {}.",
                                    args.len()
                                );
                                warning(self.raw, &line, "CDS0006", message);
                            }
                            for a in args.iter().rev() {
                                emit(&mut out, format!("push {}", x86_value(a)));
                            }
                            emit(&mut out, format!("call :{name}"));
                            if !args.is_empty() {
                                emit(&mut out, format!("add esp, {}", 4 * args.len()));
                            }
                            continue;
                        }
                    }
                    // Codes inside a cond or timer block are counted.
                    if let Some((Block::Cond { count, .. } | Block::Timer { count, .. }, _)) =
                        blocks.last_mut()
                    {
                        if is_code_line(&text) {
                            *count += 1;
                        }
                    }
                    emit(&mut out, text);
                }
            }
        }
        for (block, line) in blocks {
            let what = match block {
                Block::If { .. } => "if without endif.",
                Block::While { .. } => "while without endwhile.",
                Block::Repeat { .. } => "repeat without endrepeat.",
                Block::Function { .. } => "function without its closing }.",
                Block::Cond { .. } => "cond without endcond.",
                Block::Timer { .. } => "timer without endtimer.",
            };
            error(self.raw, &line, "CDS0031", what.into());
        }
        out
    }

    fn mismatch(
        &mut self,
        line: &Line,
        end: &str,
        open: Option<(Block, Line)>,
        blocks: &mut Vec<(Block, Line)>,
    ) {
        error(self.raw, line, "CDS0031", format!("{end} does not close the block open here."));
        if let Some(open) = open {
            blocks.push(open);
        }
    }

    fn mem(&mut self, line: &Line, text: &str, out: &mut Vec<Line>) {
        let Some((suffix, inside, rest)) = mem_operand(text) else { return };
        let (size, _) = size_of(suffix);
        let ops = [
            ("<<=", "shl"),
            (">>=", "shr"),
            ("+=", "add"),
            ("-=", "sub"),
            ("|=", "or"),
            ("&=", "and"),
            ("^=", "xor"),
            ("=", "mov"),
        ];
        let Some((op, mnemonic)) = ops.iter().find(|(op, _)| rest.starts_with(op)) else {
            error(
                self.raw,
                line,
                "CDS0002",
                "mem[address] OP value, OP = += -= |= &= ^= <<= >>=.".into(),
            );
            return;
        };
        let value = x86_value(&rest[op.len()..]);
        out.push(line.with(format!("{mnemonic} {size} ptr [{}], {value}", x86_address(inside))));
    }

    fn pointer(&mut self, line: &Line, text: &str, out: &mut Vec<Line>) {
        let head = first_word(text);
        let suffix = head.strip_prefix("pointer.").map(|s| &s[..1]);
        let rest = &text[head.len()..];
        let Some((path, value)) = rest.split_once('=') else {
            error(self.raw, line, "CDS0002", "pointer base + offset ... = value.".into());
            return;
        };
        let terms: Vec<&str> = path.split('+').map(str::trim).collect();
        if terms.len() < 2 || terms.iter().any(|t| t.is_empty()) {
            error(self.raw, line, "CDS0002", "pointer base + offset ... = value.".into());
            return;
        }
        let value = x86_value(value);
        if value.eq_ignore_ascii_case("eax") {
            error(self.raw, line, "CDS0003", "pointer uses EAX: the value cannot be it.".into());
            return;
        }
        let skip = self.label();
        let (size, _) = size_of(suffix);
        let emit = |out: &mut Vec<Line>, t: String| out.push(line.with(t));
        emit(out, "push eax".into());
        emit(out, format!("mov eax, dword ptr [{}]", x86_address(terms[0])));
        for offset in &terms[1..terms.len() - 1] {
            emit(out, "test eax, eax".into());
            emit(out, format!("je :{skip}"));
            emit(out, format!("mov eax, dword ptr [eax + {}]", x86_value(offset)));
        }
        emit(out, "test eax, eax".into());
        emit(out, format!("je :{skip}"));
        let last = x86_value(terms[terms.len() - 1]);
        emit(out, format!("mov {size} ptr [eax + {last}], {value}"));
        emit(out, format!("{skip}:"));
        emit(out, "pop eax".into());
    }

    fn freeze(
        &mut self,
        line: &Line,
        rest: &str,
        out: &mut Vec<Line>,
        blocks: &mut [(Block, Line)],
    ) {
        let mut words = rest.splitn(2, char::is_whitespace);
        let first = words.next().unwrap_or("").to_lowercase();
        let (bytes, rest) = match first.as_str() {
            "byte" => (1, words.next().unwrap_or("")),
            "half" => (2, words.next().unwrap_or("")),
            "word" => (4, words.next().unwrap_or("")),
            _ => (4, rest),
        };
        let parsed = rest
            .split_once('=')
            .and_then(|(a, v)| Some((try_number(a.trim())? as u32, try_number(v.trim())? as u32)));
        let Some((address, value)) = parsed else {
            error(self.raw, line, "CDS0040", "freeze [byte|half|word] address = value.".into());
            return;
        };
        if bytes < 4 && value >> (bytes * 8) != 0 {
            error(self.raw, line, "CDS0014", format!("{value:#x} doesn't fit in {bytes} bytes."));
            return;
        }
        if address > 0x0FFF_FFFF {
            error(
                self.raw,
                line,
                "CDS0040",
                "raw codes reach addresses below 10000000h only.".into(),
            );
            return;
        }
        let kind = match bytes {
            1 => 0,
            2 => 1,
            _ => 2,
        };
        out.push(line.with(format!("{:08X} {value:08X}", kind << 28 | address)));
        if let Some((Block::Cond { count, .. } | Block::Timer { count, .. }, _)) = blocks.last_mut()
        {
            *count += 1;
        }
    }

    fn open_cheat_block(
        &mut self,
        line: &Line,
        kind: &str,
        rest: &str,
        out: &mut Vec<Line>,
        blocks: &mut Vec<(Block, Line)>,
    ) {
        if blocks.iter().any(|(b, _)| matches!(b, Block::Cond { .. } | Block::Timer { .. })) {
            error(self.raw, line, "CDS0040", format!("{kind} can't be nested."));
            return;
        }
        let at = out.len();
        if kind == "timer" {
            let n = match try_number(rest) {
                Some(n) if (1..=0x1_0000).contains(&n) && n & (n - 1) == 0 => n as u32,
                _ => {
                    error(self.raw, line, "CDS0040", "timer N: a power of two to 65536.".into());
                    1
                }
            };
            // The count is filled in at endtimer.
            out.push(line.with(format!("C0000000 {:08X}", n - 1)));
            blocks.push((Block::Timer { at, count: 0 }, line.clone()));
            return;
        }
        let parsed = mem_operand(rest).and_then(|(suffix, inside, tail)| {
            let (op, value) = ["==", "!=", "<", ">"]
                .iter()
                .find_map(|op| tail.strip_prefix(op).map(|v| (*op, v.trim())))?;
            Some((suffix, try_number(inside)? as u32, op, try_number(value)? as u32))
        });
        let Some((suffix, address, op, value)) = parsed else {
            error(
                self.raw,
                line,
                "CDS0040",
                "cond mem[.b][address] OP value, OP = == != < >.".into(),
            );
            return;
        };
        let eight = suffix == Some("b");
        if value > if eight { 0xFF } else { 0xFFFF } || address > 0x0FFF_FFFF {
            let message = "cond compares 16 bits (8 with mem.b) below address 10000000h.";
            error(self.raw, line, "CDS0040", message.into());
            return;
        }
        let c = match op {
            "==" => 0,
            "!=" => 1,
            "<" => 2,
            _ => 3,
        } | if eight { 8 } else { 0 };
        out.push(line.with(format!("E0000000 {:08X}", (c << 28) | address)));
        // The value goes in the first word with the count, at endcond.
        out.push(line.with(format!(".condvalue {value:#x}")));
        blocks.push((Block::Cond { at, count: 0 }, line.clone()));
    }
}

/// Fills in a cheat block's line count (and a cond's value).
fn close_cheat_block(out: &mut [Line], at: usize, count: usize, line: &Line, raw: &mut Vec<Raw>) {
    if count == 0 {
        warning(raw, line, "CDS0040", "the block has no codes inside.".into());
    }
    let words: Vec<String> = out[at].text.split_whitespace().map(str::to_owned).collect();
    let (Some(first), Some(second)) = (words.first(), words.get(1)) else { return };
    let first = u32::from_str_radix(first, 16).unwrap_or(0);
    let count = (count as u32).min(0xFFF);
    let value = out
        .get(at + 1)
        .and_then(|l| l.text.strip_prefix(".condvalue "))
        .and_then(try_number)
        .map(|v| v as u32);
    let first = match value {
        Some(v) => first & 0xF000_0000 | count << 16 | v,
        None => first & 0xF000_0000 | count << 16,
    };
    out[at] = out[at].with(format!("{first:08X} {second}"));
    if value.is_some() {
        out[at + 1] = out[at + 1].with(String::new());
    }
}

/// `name(a, b) {`: the name and the parameters.
fn function_head(text: &str) -> (String, Vec<String>) {
    let Some(open) = text.find('(') else { return (String::new(), Vec::new()) };
    let close = text.find(')').unwrap_or(text.len());
    let name = text[..open].trim().to_owned();
    let parameters =
        split_arguments(&text[open + 1..close]).into_iter().filter(|p| !p.is_empty()).collect();
    (name, parameters)
}

/// `name(args)` on its own.
fn call(text: &str) -> Option<(&str, &str)> {
    let open = text.find('(')?;
    let name = text[..open].trim();
    let args = text[open + 1..].trim().strip_suffix(')')?;
    (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .then_some((name, args))
}

/// Two 8-digit hex words.
fn is_code_line(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    words.len() == 2
        && words.iter().all(|w| w.len() == 8 && w.chars().all(|c| c.is_ascii_hexdigit()))
}

/// Labels the lowering made are not the script's own.
pub(crate) fn is_generated(name: &str) -> bool {
    name.starts_with("__cds")
}
