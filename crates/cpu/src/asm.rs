//! An x86 assembler for 32-bit code, in Intel syntax as the disassembler
//! prints it (`mov dword ptr [esp + 8], 0x10`): what code patches and the
//! debugger's Assemble need.
//!
//! It covers the integer instructions (moves, arithmetic and logic, shifts,
//! multiply and divide, stack, branches, calls, flags, string operations,
//! set and conditional moves, control and debug register moves), the
//! common x87 loads, stores and arithmetic, and the scalar and packed SSE
//! moves and arithmetic. Encodings are the short ones LLVM picks: an
//! 8-bit immediate or displacement when the value fits, the accumulator
//! forms, `A1` for `mov eax, [disp32]`.
//!
//! Operands may name symbols (labels): [`assemble`] asks `resolve` for
//! them. A symbol's value is not known on a first pass, so an operand with
//! a symbol always takes its longest form (a 32-bit immediate or
//! displacement, a near branch): the size does not change between passes.
//!
//! Reference: Intel SDM Volume 2 (instruction formats, ModRM and SIB).

use std::fmt;

/// Why a line did not assemble.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsmError(pub String);

impl fmt::Display for AsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AsmError {}

type Result<T> = std::result::Result<T, AsmError>;

fn err<T>(text: impl Into<String>) -> Result<T> {
    Err(AsmError(text.into()))
}

/// Operand sizes in bytes (10 for an x87 tbyte, 16 for an XMM operand).
type Size = u8;

/// A register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reg {
    /// A general register: number and size (1, 2, 4).
    Gpr(u8, Size),
    /// ES CS SS DS FS GS.
    Seg(u8),
    /// ST(i).
    St(u8),
    /// MM0–MM7.
    Mm(u8),
    /// XMM0–XMM7.
    Xmm(u8),
    /// CR0–CR4.
    Cr(u8),
    /// DR0–DR7.
    Dr(u8),
}

const GPR32: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];
const GPR16: [&str; 8] = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di"];
const GPR8: [&str; 8] = ["al", "cl", "dl", "bl", "ah", "ch", "dh", "bh"];
const SEGS: [&str; 6] = ["es", "cs", "ss", "ds", "fs", "gs"];

/// Whether `name` is a register (for a compiler telling registers from
/// symbols).
#[must_use]
pub fn is_register(name: &str) -> bool {
    register(&name.to_ascii_lowercase()).is_some()
}

fn register(name: &str) -> Option<Reg> {
    let n = |list: &[&str]| list.iter().position(|r| *r == name).map(|i| i as u8);
    let numbered =
        |prefix: &str, max: u8| name.strip_prefix(prefix)?.parse::<u8>().ok().filter(|&i| i < max);
    if let Some(i) = n(&GPR32) {
        return Some(Reg::Gpr(i, 4));
    }
    if let Some(i) = n(&GPR16) {
        return Some(Reg::Gpr(i, 2));
    }
    if let Some(i) = n(&GPR8) {
        return Some(Reg::Gpr(i, 1));
    }
    if let Some(i) = n(&SEGS) {
        return Some(Reg::Seg(i));
    }
    if name == "st" {
        return Some(Reg::St(0));
    }
    if let Some(i) = name.strip_prefix("st(").and_then(|r| r.strip_suffix(')')) {
        return i.trim().parse::<u8>().ok().filter(|&i| i < 8).map(Reg::St);
    }
    if let Some(i) = numbered("xmm", 8) {
        return Some(Reg::Xmm(i));
    }
    if let Some(i) = numbered("mm", 8) {
        return Some(Reg::Mm(i));
    }
    if let Some(i) = numbered("st", 8) {
        return Some(Reg::St(i));
    }
    if let Some(i) = numbered("cr", 5) {
        return Some(Reg::Cr(i));
    }
    numbered("dr", 8).map(Reg::Dr)
}

/// A value: a number plus symbols, and whether a symbol was in it (its
/// encoding must not depend on the value).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Value {
    n: i64,
    symbolic: bool,
}

/// A memory operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Mem {
    size: Option<Size>,
    seg: Option<u8>,
    base: Option<u8>,
    index: Option<(u8, u8)>,
    disp: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operand {
    Reg(Reg),
    Mem(Mem),
    Imm(Value),
}

/// Evaluates `+`/`-` separated terms: numbers (`0x10`, `$10`, `10h`,
/// decimal, `'c'`) and symbols.
fn value(text: &str, resolve: &dyn Fn(&str) -> Option<u32>) -> Result<Value> {
    let text = text.trim();
    if text.is_empty() {
        return err("a value is missing");
    }
    let mut total = Value { n: 0, symbolic: false };
    let mut sign = 1i64;
    let mut term = String::new();
    for c in text.chars().chain(std::iter::once('+')) {
        if c != '+' && c != '-' {
            term.push(c);
            continue;
        }
        let t = term.trim();
        if t.is_empty() {
            // A sign of its own: `-4`, `+ -4`.
            if c == '-' {
                sign = -sign;
            }
            continue;
        }
        let n = match number(t) {
            Some(n) => n,
            None => {
                let symbol = t.strip_prefix(':').unwrap_or(t);
                if !symbol.chars().all(|c| c.is_ascii_alphanumeric() || "_.@$".contains(c)) {
                    return err(format!("`{t}` is not a number or a label"));
                }
                total.symbolic = true;
                i64::from(resolve(symbol).unwrap_or(0))
            }
        };
        total.n = total.n.wrapping_add(sign * n);
        term.clear();
        sign = if c == '-' { -1 } else { 1 };
    }
    Ok(total)
}

/// A number: `0x10`, `$10`, `10h`, `0b101`, decimal, `'c'`.
fn number(t: &str) -> Option<i64> {
    let t = t.replace('_', "");
    let lower = t.to_ascii_lowercase();
    if let Some(h) = lower.strip_prefix("0x").or_else(|| lower.strip_prefix('$')) {
        return u64::from_str_radix(h, 16).ok().map(|v| v as i64);
    }
    if let Some(b) = lower.strip_prefix("0b") {
        return u64::from_str_radix(b, 2).ok().map(|v| v as i64);
    }
    if let Some(h) = lower.strip_suffix('h') {
        if lower.starts_with(|c: char| c.is_ascii_digit()) {
            return u64::from_str_radix(h, 16).ok().map(|v| v as i64);
        }
    }
    if t.len() == 3 && t.starts_with('\'') && t.ends_with('\'') {
        return Some(i64::from(t.as_bytes()[1]));
    }
    lower.parse::<i64>().ok()
}

fn size_keyword(word: &str) -> Option<Size> {
    Some(match word {
        "byte" => 1,
        "word" => 2,
        "dword" => 4,
        "qword" | "mmword" => 8,
        "tbyte" | "tword" => 10,
        "xmmword" | "oword" => 16,
        _ => return None,
    })
}

fn operand(text: &str, resolve: &dyn Fn(&str) -> Option<u32>) -> Result<Operand> {
    let t = text.trim().to_ascii_lowercase();
    if let Some(r) = register(&t.replace(' ', "")) {
        return Ok(Operand::Reg(r));
    }
    let mut rest = t.as_str();
    let mut size = None;
    if let Some((word, after)) = rest.split_once(' ') {
        if let Some(s) = size_keyword(word) {
            size = Some(s);
            rest = after.trim_start();
            rest = rest.strip_prefix("ptr").unwrap_or(rest).trim_start();
        }
    }
    if let Some(after) = rest.strip_prefix("offset ").or_else(|| rest.strip_prefix("offset:")) {
        return Ok(Operand::Imm(value(after, resolve)?));
    }
    let mut seg = None;
    if let Some((s, after)) = rest.split_once(':') {
        if let Some(Reg::Seg(i)) = register(s.trim()) {
            seg = Some(i);
            rest = after.trim_start();
        }
    }
    let Some(inner) = rest.strip_prefix('[').and_then(|r| r.strip_suffix(']')) else {
        if size.is_some() || seg.is_some() {
            return err(format!("`{text}`: a memory operand is in brackets"));
        }
        return Ok(Operand::Imm(value(&t, resolve)?));
    };
    let mut mem = Mem { size, seg, base: None, index: None, disp: Value { n: 0, symbolic: false } };
    let mut disp = String::new();
    // Terms with their signs: registers go to base and index.
    let mut sign = '+';
    let mut term = String::new();
    let mut terms = Vec::new();
    for c in inner.chars().chain(std::iter::once('+')) {
        if (c == '+' || c == '-') && !term.trim().is_empty() {
            terms.push((sign, std::mem::take(&mut term)));
            sign = c;
        } else if c == '-' {
            sign = if sign == '-' { '+' } else { '-' };
        } else if c != '+' {
            term.push(c);
        }
    }
    for (sign, term) in terms {
        let term = term.trim();
        let (reg, scale) = match term.split_once('*') {
            Some((a, b)) => {
                let (a, b) = (a.trim(), b.trim());
                match (register(a), register(b)) {
                    (Some(r), None) => (Some(r), b.parse::<u8>().ok()),
                    (None, Some(r)) => (Some(r), a.parse::<u8>().ok()),
                    _ => (None, None),
                }
            }
            None => (register(term), None),
        };
        match (reg, scale) {
            (Some(Reg::Gpr(r, 4)), scale) if sign == '+' => {
                let scale = match scale {
                    None => 1,
                    Some(s @ (1 | 2 | 4 | 8)) => s,
                    Some(s) => return err(format!("scale {s}: 1, 2, 4 or 8")),
                };
                if scale == 1 && mem.base.is_none() {
                    mem.base = Some(r);
                } else if mem.index.is_none() {
                    if r == 4 {
                        return err("esp cannot be an index");
                    }
                    mem.index = Some((r, scale));
                } else {
                    return err(format!("`{text}`: too many registers"));
                }
            }
            (Some(_), _) => return err(format!("`{text}`: addresses use 32-bit registers, added")),
            (None, _) => {
                disp.push(sign);
                disp.push_str(term);
            }
        }
    }
    // [base + esp]: esp can only be the base.
    if let (Some(b), Some((4, 1))) = (mem.base, mem.index) {
        mem.base = Some(4);
        mem.index = Some((b, 1));
    }
    if !disp.is_empty() {
        mem.disp = value(&disp, resolve)?;
    }
    Ok(Operand::Mem(mem))
}

/// Splits operands at top-level commas.
fn split_operands(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0;
    let mut current = String::new();
    for c in text.chars() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(std::mem::take(&mut current));
                continue;
            }
            _ => {}
        }
        current.push(c);
    }
    if !current.trim().is_empty() {
        out.push(current);
    }
    out.into_iter().map(|s| s.trim().to_string()).collect()
}

/// The bytes being built.
struct Out {
    bytes: Vec<u8>,
}

impl Out {
    fn byte(&mut self, b: u8) {
        self.bytes.push(b);
    }

    fn bytes(&mut self, b: &[u8]) {
        self.bytes.extend_from_slice(b);
    }

    fn imm(&mut self, v: i64, size: Size) {
        self.bytes.extend_from_slice(&(v as u32).to_le_bytes()[..usize::from(size.min(4))]);
    }

    /// ModRM (and SIB and displacement) for `reg` and `rm`.
    fn modrm(&mut self, reg: u8, rm: &Operand) -> Result<()> {
        match rm {
            Operand::Reg(r) => {
                self.byte(0xC0 | (reg & 7) << 3 | reg_number(*r));
                Ok(())
            }
            Operand::Mem(m) => {
                self.mem(reg, m);
                Ok(())
            }
            Operand::Imm(_) => err("an immediate cannot be a register or memory operand"),
        }
    }

    fn mem(&mut self, reg: u8, m: &Mem) {
        let reg = (reg & 7) << 3;
        let d = m.disp.n as i32;
        let small = !m.disp.symbolic && (-128..=127).contains(&d);
        match (m.base, m.index) {
            (None, None) => {
                self.byte(reg | 0b101);
                self.imm(d.into(), 4);
            }
            (Some(base), None) if base != 4 => {
                let (mode, size) = mode(base, d, m.disp.symbolic, small);
                self.byte(mode | reg | base);
                self.imm(d.into(), size);
            }
            (base, index) => {
                let (i, scale) = index.unwrap_or((4, 1));
                let ss = match scale {
                    1 => 0,
                    2 => 1,
                    4 => 2,
                    _ => 3,
                };
                match base {
                    None => {
                        self.byte(reg | 0b100);
                        self.byte(ss << 6 | i << 3 | 0b101);
                        self.imm(d.into(), 4);
                    }
                    Some(base) => {
                        let (mode, size) = mode(base, d, m.disp.symbolic, small);
                        self.byte(mode | reg | 0b100);
                        self.byte(ss << 6 | i << 3 | base);
                        self.imm(d.into(), size);
                    }
                }
            }
        }
    }
}

/// The ModRM mode and displacement size for a base register.
fn mode(base: u8, d: i32, symbolic: bool, small: bool) -> (u8, Size) {
    if d == 0 && !symbolic && base != 5 {
        (0x00, 0)
    } else if small {
        (0x40, 1)
    } else {
        (0x80, 4)
    }
}

fn reg_number(r: Reg) -> u8 {
    match r {
        Reg::Gpr(n, _)
        | Reg::Seg(n)
        | Reg::St(n)
        | Reg::Mm(n)
        | Reg::Xmm(n)
        | Reg::Cr(n)
        | Reg::Dr(n) => n,
    }
}

const ALU: [&str; 8] = ["add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"];
const SHIFTS: [&str; 8] = ["rol", "ror", "rcl", "rcr", "shl", "shr", "sal", "sar"];
const CONDITIONS: [(&str, u8); 30] = [
    ("o", 0),
    ("no", 1),
    ("b", 2),
    ("c", 2),
    ("nae", 2),
    ("ae", 3),
    ("nb", 3),
    ("nc", 3),
    ("e", 4),
    ("z", 4),
    ("ne", 5),
    ("nz", 5),
    ("be", 6),
    ("na", 6),
    ("a", 7),
    ("nbe", 7),
    ("s", 8),
    ("ns", 9),
    ("p", 10),
    ("pe", 10),
    ("np", 11),
    ("po", 11),
    ("l", 12),
    ("nge", 12),
    ("ge", 13),
    ("nl", 13),
    ("le", 14),
    ("ng", 14),
    ("g", 15),
    ("nle", 15),
];

fn condition(suffix: &str) -> Option<u8> {
    CONDITIONS.iter().find(|(name, _)| *name == suffix).map(|&(_, c)| c)
}

/// Instructions with no operands: their bytes.
const PLAIN: [(&str, &[u8]); 47] = [
    ("nop", &[0x90]),
    ("ret", &[0xC3]),
    ("retn", &[0xC3]),
    ("retf", &[0xCB]),
    ("leave", &[0xC9]),
    ("int3", &[0xCC]),
    ("into", &[0xCE]),
    ("iretd", &[0xCF]),
    ("iret", &[0xCF]),
    ("hlt", &[0xF4]),
    ("cmc", &[0xF5]),
    ("clc", &[0xF8]),
    ("stc", &[0xF9]),
    ("cli", &[0xFA]),
    ("sti", &[0xFB]),
    ("cld", &[0xFC]),
    ("std", &[0xFD]),
    ("cdq", &[0x99]),
    ("cwde", &[0x98]),
    ("cbw", &[0x66, 0x98]),
    ("cwd", &[0x66, 0x99]),
    ("pushad", &[0x60]),
    ("pusha", &[0x60]),
    ("popad", &[0x61]),
    ("popa", &[0x61]),
    ("pushfd", &[0x9C]),
    ("pushf", &[0x9C]),
    ("popfd", &[0x9D]),
    ("popf", &[0x9D]),
    ("sahf", &[0x9E]),
    ("lahf", &[0x9F]),
    ("wait", &[0x9B]),
    ("fwait", &[0x9B]),
    ("movsb", &[0xA4]),
    ("movsw", &[0x66, 0xA5]),
    ("cmpsb", &[0xA6]),
    ("stosb", &[0xAA]),
    ("stosw", &[0x66, 0xAB]),
    ("stosd", &[0xAB]),
    ("lodsb", &[0xAC]),
    ("lodsd", &[0xAD]),
    ("scasb", &[0xAE]),
    ("scasd", &[0xAF]),
    ("rdtsc", &[0x0F, 0x31]),
    ("cpuid", &[0x0F, 0xA2]),
    ("ud2", &[0x0F, 0x0B]),
    ("wbinvd", &[0x0F, 0x09]),
];

/// x87 instructions with no operands.
const X87_PLAIN: [(&str, [u8; 2]); 20] = [
    ("fld1", [0xD9, 0xE8]),
    ("fldz", [0xD9, 0xEE]),
    ("fldpi", [0xD9, 0xEB]),
    ("fchs", [0xD9, 0xE0]),
    ("fabs", [0xD9, 0xE1]),
    ("ftst", [0xD9, 0xE4]),
    ("fsqrt", [0xD9, 0xFA]),
    ("fsin", [0xD9, 0xFE]),
    ("fcos", [0xD9, 0xFF]),
    ("frndint", [0xD9, 0xFC]),
    ("fninit", [0xDB, 0xE3]),
    ("fnclex", [0xDB, 0xE2]),
    ("fcompp", [0xDE, 0xD9]),
    ("fucompp", [0xDA, 0xE9]),
    ("faddp", [0xDE, 0xC1]),
    ("fsubp", [0xDE, 0xE9]),
    ("fsubrp", [0xDE, 0xE1]),
    ("fmulp", [0xDE, 0xC9]),
    ("fdivp", [0xDE, 0xF9]),
    ("fdivrp", [0xDE, 0xF1]),
];

/// SSE instructions `xmm, xmm/m`: (name, mandatory prefix, opcode).
const SSE: [(&str, Option<u8>, u8); 28] = [
    ("sqrtss", Some(0xF3), 0x51),
    ("sqrtps", None, 0x51),
    ("rsqrtss", Some(0xF3), 0x52),
    ("rcpss", Some(0xF3), 0x53),
    ("andps", None, 0x54),
    ("andnps", None, 0x55),
    ("orps", None, 0x56),
    ("xorps", None, 0x57),
    ("addss", Some(0xF3), 0x58),
    ("addps", None, 0x58),
    ("mulss", Some(0xF3), 0x59),
    ("mulps", None, 0x59),
    ("subss", Some(0xF3), 0x5C),
    ("subps", None, 0x5C),
    ("minss", Some(0xF3), 0x5D),
    ("minps", None, 0x5D),
    ("divss", Some(0xF3), 0x5E),
    ("divps", None, 0x5E),
    ("maxss", Some(0xF3), 0x5F),
    ("maxps", None, 0x5F),
    ("unpcklps", None, 0x14),
    ("unpckhps", None, 0x15),
    ("ucomiss", None, 0x2E),
    ("comiss", None, 0x2F),
    ("rcpps", None, 0x53),
    ("rsqrtps", None, 0x52),
    ("cvtps2pd", None, 0x5A),
    ("movhlps", None, 0x12),
];

/// x87 memory forms: (name, [m32 or m16 opcode and /digit, m64 opcode and
/// /digit, m80 opcode and /digit]).
type X87Mem = (&'static str, [Option<(u8, u8)>; 3]);
const X87_MEM: [X87Mem; 15] = [
    ("fld", [Some((0xD9, 0)), Some((0xDD, 0)), Some((0xDB, 5))]),
    ("fst", [Some((0xD9, 2)), Some((0xDD, 2)), None]),
    ("fstp", [Some((0xD9, 3)), Some((0xDD, 3)), Some((0xDB, 7))]),
    ("fadd", [Some((0xD8, 0)), Some((0xDC, 0)), None]),
    ("fmul", [Some((0xD8, 1)), Some((0xDC, 1)), None]),
    ("fcom", [Some((0xD8, 2)), Some((0xDC, 2)), None]),
    ("fcomp", [Some((0xD8, 3)), Some((0xDC, 3)), None]),
    ("fsub", [Some((0xD8, 4)), Some((0xDC, 4)), None]),
    ("fsubr", [Some((0xD8, 5)), Some((0xDC, 5)), None]),
    ("fdiv", [Some((0xD8, 6)), Some((0xDC, 6)), None]),
    ("fdivr", [Some((0xD8, 7)), Some((0xDC, 7)), None]),
    // Integers: m16 in the first slot is word, m32 dword.
    ("fild", [Some((0xDB, 0)), Some((0xDF, 5)), None]),
    ("fistp", [Some((0xDB, 3)), Some((0xDF, 7)), None]),
    ("fist", [Some((0xDB, 2)), None, None]),
    ("fisttp", [Some((0xDB, 1)), Some((0xDD, 1)), None]),
];

/// Assembles one instruction at `address`; `resolve` gives symbols'
/// values (`None`: not known yet, taken as 0).
///
/// # Errors
///
/// An instruction or operand it does not know, or that does not encode.
pub fn assemble(
    text: &str,
    address: u32,
    resolve: &dyn Fn(&str) -> Option<u32>,
) -> std::result::Result<Vec<u8>, AsmError> {
    let text = text.trim();
    let (mut mnemonic, rest) = match text.find(char::is_whitespace) {
        Some(i) => (text[..i].to_ascii_lowercase(), text[i..].trim()),
        None => (text.to_ascii_lowercase(), ""),
    };
    let mut out = Out { bytes: Vec::new() };
    let mut rest = rest.to_string();
    // Prefixes written before the mnemonic.
    loop {
        let prefix = match mnemonic.as_str() {
            "rep" | "repe" | "repz" => 0xF3,
            "repne" | "repnz" => 0xF2,
            "lock" => 0xF0,
            _ => break,
        };
        out.byte(prefix);
        let r = rest.trim().to_string();
        let (m, after) = match r.find(char::is_whitespace) {
            Some(i) => (r[..i].to_ascii_lowercase(), r[i..].trim().to_string()),
            None => (r.to_ascii_lowercase(), String::new()),
        };
        mnemonic = m;
        rest = after;
    }
    let ops: Vec<Operand> =
        split_operands(&rest).iter().map(|o| operand(o, resolve)).collect::<Result<_>>()?;
    encode(&mut out, &mnemonic, &ops, address)?;
    Ok(out.bytes)
}

/// The size of an operand when it says it.
fn size_of(o: &Operand) -> Option<Size> {
    match o {
        Operand::Reg(Reg::Gpr(_, s)) => Some(*s),
        Operand::Reg(Reg::Seg(_)) => Some(2),
        Operand::Mem(m) => m.size,
        _ => None,
    }
}

/// Whether `v`, taken at operand size `size`, is a sign-extended byte
/// (0xFFFF_FFFE is -2 for a dword).
fn fits8(v: Value, size: Size) -> bool {
    let n = match size {
        2 => i64::from(v.n as i16),
        4 => i64::from(v.n as i32),
        _ => v.n,
    };
    !v.symbolic && (-128..=127).contains(&n)
}

/// The operand-size prefix and the "wide" opcode bit for a size.
fn sized(out: &mut Out, size: Size) -> Result<u8> {
    match size {
        1 => Ok(0),
        2 => {
            out.byte(0x66);
            Ok(1)
        }
        4 => Ok(1),
        s => err(format!("a {s}-byte operand does not fit this instruction")),
    }
}

/// Writes a segment override for a memory operand.
fn segment(out: &mut Out, ops: &[Operand]) {
    for o in ops {
        if let Operand::Mem(Mem { seg: Some(s), .. }) = o {
            out.byte([0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65][usize::from(*s)]);
        }
    }
}

fn is_rm(o: &Operand) -> bool {
    matches!(o, Operand::Reg(Reg::Gpr(..)) | Operand::Mem(_))
}

#[allow(clippy::too_many_lines)]
fn encode(out: &mut Out, m: &str, ops: &[Operand], address: u32) -> Result<()> {
    use Operand::{Imm, Mem as M, Reg as R};
    if ops.is_empty() {
        if let Some((_, bytes)) = PLAIN.iter().find(|(n, _)| *n == m) {
            out.bytes(bytes);
            return Ok(());
        }
        if let Some((_, bytes)) = X87_PLAIN.iter().find(|(n, _)| *n == m) {
            out.bytes(bytes);
            return Ok(());
        }
        match m {
            "movsd" => {
                out.byte(0xA5);
                return Ok(());
            }
            "cmpsd" => {
                out.byte(0xA7);
                return Ok(());
            }
            "fxch" => {
                out.bytes(&[0xD9, 0xC9]);
                return Ok(());
            }
            _ => {}
        }
    }
    segment(out, ops);
    // The size an instruction works on: a register's, or a memory
    // operand's ptr size.
    let size = ops.iter().find_map(size_of);

    if let Some(n) = ALU.iter().position(|a| *a == m) {
        let n = n as u8;
        return match ops {
            [dst, R(Reg::Gpr(r, s))] if is_rm(dst) => {
                let w = sized(out, *s)?;
                out.byte(n << 3 | w);
                out.modrm(*r, dst)
            }
            [R(Reg::Gpr(r, s)), src @ M(_)] => {
                let w = sized(out, *s)?;
                out.byte(n << 3 | 2 | w);
                out.modrm(*r, src)
            }
            [dst, Imm(v)] if is_rm(dst) => {
                let s =
                    size.ok_or_else(|| AsmError(format!("{m}: say byte, word or dword ptr")))?;
                let w = sized(out, s)?;
                if s != 1 && fits8(*v, s) {
                    out.byte(0x83);
                    out.modrm(n, dst)?;
                    out.imm(v.n, 1);
                } else if matches!(dst, R(Reg::Gpr(0, _))) {
                    out.byte(n << 3 | 4 | w);
                    out.imm(v.n, s);
                } else {
                    out.byte(0x80 | w);
                    out.modrm(n, dst)?;
                    out.imm(v.n, s);
                }
                Ok(())
            }
            _ => err(format!("{m}: operands it does not take")),
        };
    }
    if let Some(n) = SHIFTS.iter().position(|a| *a == m) {
        let n = if m == "sal" { 4 } else { n as u8 };
        let s = size.ok_or_else(|| AsmError(format!("{m}: say byte, word or dword ptr")))?;
        return match ops {
            [dst] => {
                let w = sized(out, s)?;
                out.byte(0xD0 | w);
                out.modrm(n, dst)
            }
            [dst, Imm(v)] if v.n == 1 && !v.symbolic => {
                let w = sized(out, s)?;
                out.byte(0xD0 | w);
                out.modrm(n, dst)
            }
            [dst, Imm(v)] => {
                let w = sized(out, s)?;
                out.byte(0xC0 | w);
                out.modrm(n, dst)?;
                out.imm(v.n, 1);
                Ok(())
            }
            [dst, R(Reg::Gpr(1, 1))] => {
                let w = sized(out, s)?;
                out.byte(0xD2 | w);
                out.modrm(n, dst)
            }
            _ => err(format!("{m}: shifts by 1, an immediate or cl")),
        };
    }
    if let Some(cc) = m.strip_prefix('j').and_then(condition) {
        return branch(out, ops, address, Some(cc), m);
    }
    if let Some(cc) = m.strip_prefix("set").and_then(condition) {
        let [dst] = ops else { return err(format!("{m} takes one byte operand")) };
        out.bytes(&[0x0F, 0x90 | cc]);
        return out.modrm(0, dst);
    }
    if let Some(cc) = m.strip_prefix("cmov").and_then(condition) {
        let [R(Reg::Gpr(r, s)), src] = ops else { return err(format!("{m} reg, r/m")) };
        sized(out, *s)?;
        out.bytes(&[0x0F, 0x40 | cc]);
        return out.modrm(*r, src);
    }
    if let Some((_, prefix, op)) = SSE.iter().find(|(n, ..)| *n == m) {
        let [R(Reg::Xmm(r)), src] = ops else { return err(format!("{m} xmm, xmm/m")) };
        if let Some(p) = prefix {
            out.byte(*p);
        }
        out.bytes(&[0x0F, *op]);
        return out.modrm(*r, src);
    }
    if let (Some((_, forms)), [M(_)]) = (X87_MEM.iter().find(|(n, _)| *n == m), ops) {
        return x87(out, m, forms, ops);
    }
    match (m, ops) {
        ("mov", [R(Reg::Gpr(0, s)), M(mem)]) | ("mov", [M(mem), R(Reg::Gpr(0, s))])
            if mem.base.is_none() && mem.index.is_none() =>
        {
            let w = sized(out, *s)?;
            let store = matches!(ops[0], M(_));
            out.byte(0xA0 | u8::from(store) << 1 | w);
            out.imm(mem.disp.n, 4);
            Ok(())
        }
        ("mov", [dst, R(Reg::Gpr(r, s))]) if is_rm(dst) => {
            let w = sized(out, *s)?;
            out.byte(0x88 | w);
            out.modrm(*r, dst)
        }
        ("mov", [R(Reg::Gpr(r, s)), src @ M(_)]) => {
            let w = sized(out, *s)?;
            out.byte(0x8A | w);
            out.modrm(*r, src)
        }
        ("mov", [R(Reg::Gpr(r, s)), Imm(v)]) => {
            let w = sized(out, *s)?;
            out.byte(0xB0 | w << 3 | r);
            out.imm(v.n, *s);
            Ok(())
        }
        ("mov", [dst @ M(_), Imm(v)]) => {
            let s = size.ok_or_else(|| AsmError("mov: say byte, word or dword ptr".into()))?;
            let w = sized(out, s)?;
            out.byte(0xC6 | w);
            out.modrm(0, dst)?;
            out.imm(v.n, s);
            Ok(())
        }
        // As LLVM: no operand-size prefix to store a selector, one to load
        // it from a 16-bit register.
        ("mov", [dst, R(Reg::Seg(sr))]) if is_rm(dst) => {
            out.byte(0x8C);
            out.modrm(*sr, dst)
        }
        ("mov", [R(Reg::Seg(sr)), src]) if is_rm(src) => {
            if matches!(src, R(Reg::Gpr(_, 2))) {
                out.byte(0x66);
            }
            out.byte(0x8E);
            out.modrm(*sr, src)
        }
        ("mov", [R(Reg::Gpr(r, 4)), R(Reg::Cr(c))]) => {
            out.bytes(&[0x0F, 0x20, 0xC0 | c << 3 | r]);
            Ok(())
        }
        ("mov", [R(Reg::Cr(c)), R(Reg::Gpr(r, 4))]) => {
            out.bytes(&[0x0F, 0x22, 0xC0 | c << 3 | r]);
            Ok(())
        }
        ("mov", [R(Reg::Gpr(r, 4)), R(Reg::Dr(d))]) => {
            out.bytes(&[0x0F, 0x21, 0xC0 | d << 3 | r]);
            Ok(())
        }
        ("mov", [R(Reg::Dr(d)), R(Reg::Gpr(r, 4))]) => {
            out.bytes(&[0x0F, 0x23, 0xC0 | d << 3 | r]);
            Ok(())
        }
        ("test", [dst, R(Reg::Gpr(r, s))]) if is_rm(dst) => {
            let w = sized(out, *s)?;
            out.byte(0x84 | w);
            out.modrm(*r, dst)
        }
        ("test", [dst, Imm(v)]) if is_rm(dst) => {
            let s = size.ok_or_else(|| AsmError("test: say byte, word or dword ptr".into()))?;
            let w = sized(out, s)?;
            if matches!(dst, R(Reg::Gpr(0, _))) {
                out.byte(0xA8 | w);
            } else {
                out.byte(0xF6 | w);
                out.modrm(0, dst)?;
            }
            out.imm(v.n, s);
            Ok(())
        }
        ("inc" | "dec", [dst]) => {
            let n = u8::from(m == "dec");
            let s = size.ok_or_else(|| AsmError(format!("{m}: say byte, word or dword ptr")))?;
            if let R(Reg::Gpr(r, rs)) = dst {
                if *rs != 1 {
                    sized(out, *rs)?;
                    out.byte(0x40 | n << 3 | r);
                    return Ok(());
                }
            }
            let w = sized(out, s)?;
            out.byte(0xFE | w);
            out.modrm(n, dst)
        }
        ("not" | "neg" | "mul" | "imul" | "div" | "idiv", [dst]) => {
            let n = match m {
                "not" => 2,
                "neg" => 3,
                "mul" => 4,
                "imul" => 5,
                "div" => 6,
                _ => 7,
            };
            let s = size.ok_or_else(|| AsmError(format!("{m}: say byte, word or dword ptr")))?;
            let w = sized(out, s)?;
            out.byte(0xF6 | w);
            out.modrm(n, dst)
        }
        ("imul", [R(Reg::Gpr(r, s)), src]) if is_rm(src) => {
            sized(out, *s)?;
            out.bytes(&[0x0F, 0xAF]);
            out.modrm(*r, src)
        }
        ("imul", [R(Reg::Gpr(r, s)), src, Imm(v)]) | ("imul", [R(Reg::Gpr(r, s)), Imm(v), src])
            if is_rm(src) =>
        {
            sized(out, *s)?;
            if fits8(*v, *s) {
                out.byte(0x6B);
                out.modrm(*r, src)?;
                out.imm(v.n, 1);
            } else {
                out.byte(0x69);
                out.modrm(*r, src)?;
                out.imm(v.n, *s);
            }
            Ok(())
        }
        ("imul", [R(Reg::Gpr(r, s)), Imm(v)]) => {
            let me = R(Reg::Gpr(*r, *s));
            encode(out, "imul", &[me, me, Imm(*v)], address)
        }
        ("push", [R(Reg::Gpr(r, s))]) if *s != 1 => {
            sized(out, *s)?;
            out.byte(0x50 | r);
            Ok(())
        }
        ("pop", [R(Reg::Gpr(r, s))]) if *s != 1 => {
            sized(out, *s)?;
            out.byte(0x58 | r);
            Ok(())
        }
        ("push", [Imm(v)]) => {
            if fits8(*v, 4) {
                out.byte(0x6A);
                out.imm(v.n, 1);
            } else {
                out.byte(0x68);
                out.imm(v.n, 4);
            }
            Ok(())
        }
        ("push", [dst @ M(_)]) => {
            out.byte(0xFF);
            out.modrm(6, dst)
        }
        ("pop", [dst @ M(_)]) => {
            out.byte(0x8F);
            out.modrm(0, dst)
        }
        ("push" | "pop", [R(Reg::Seg(sr))]) => {
            let pop = u8::from(m == "pop");
            match sr {
                0..=3 => out.byte(sr << 3 | 0x06 | pop),
                _ => out.bytes(&[0x0F, 0xA0 | (sr - 4) << 3 | pop]),
            }
            Ok(())
        }
        ("lea", [R(Reg::Gpr(r, s)), src @ M(_)]) => {
            sized(out, *s)?;
            out.byte(0x8D);
            out.modrm(*r, src)
        }
        ("movzx" | "movsx", [R(Reg::Gpr(r, s)), src]) if is_rm(src) => {
            sized(out, *s)?;
            let from =
                size_of(src).ok_or_else(|| AsmError(format!("{m}: say byte or word ptr")))?;
            let base = if m == "movzx" { 0xB6 } else { 0xBE };
            out.bytes(&[0x0F, base | u8::from(from == 2)]);
            out.modrm(*r, src)
        }
        ("xchg", [R(Reg::Gpr(0, 4)), R(Reg::Gpr(r, 4))])
        | ("xchg", [R(Reg::Gpr(r, 4)), R(Reg::Gpr(0, 4))]) => {
            out.byte(0x90 | r);
            Ok(())
        }
        // Two registers: the first in ModRM's reg field, as LLVM.
        ("xchg", [R(Reg::Gpr(r, s)), a @ R(Reg::Gpr(..))])
        | ("xchg", [a @ M(_), R(Reg::Gpr(r, s))])
        | ("xchg", [R(Reg::Gpr(r, s)), a @ M(_)]) => {
            let w = sized(out, *s)?;
            out.byte(0x86 | w);
            out.modrm(*r, a)
        }
        ("call", _) | ("jmp", _) | ("loop" | "jecxz", _) => branch(out, ops, address, None, m),
        ("ret" | "retn", [Imm(v)]) => {
            out.byte(0xC2);
            out.imm(v.n, 2);
            Ok(())
        }
        ("int", [Imm(v)]) => {
            if v.n == 3 && !v.symbolic {
                out.byte(0xCC);
            } else {
                out.byte(0xCD);
                out.imm(v.n, 1);
            }
            Ok(())
        }
        ("bswap", [R(Reg::Gpr(r, 4))]) => {
            out.bytes(&[0x0F, 0xC8 | r]);
            Ok(())
        }
        ("bt" | "bts" | "btr" | "btc", [dst, R(Reg::Gpr(r, s))]) if is_rm(dst) => {
            sized(out, *s)?;
            let op = match m {
                "bt" => 0xA3,
                "bts" => 0xAB,
                "btr" => 0xB3,
                _ => 0xBB,
            };
            out.bytes(&[0x0F, op]);
            out.modrm(*r, dst)
        }
        ("bsf" | "bsr", [R(Reg::Gpr(r, s)), src]) if is_rm(src) => {
            sized(out, *s)?;
            out.bytes(&[0x0F, if m == "bsf" { 0xBC } else { 0xBD }]);
            out.modrm(*r, src)
        }
        (
            "fld" | "fst" | "fstp" | "fxch" | "fcom" | "fcomp" | "fucom" | "fucomp",
            [R(Reg::St(i))],
        ) => {
            let (a, b) = match m {
                "fld" => (0xD9, 0xC0),
                "fst" => (0xDD, 0xD0),
                "fstp" => (0xDD, 0xD8),
                "fxch" => (0xD9, 0xC8),
                "fcom" => (0xD8, 0xD0),
                "fcomp" => (0xD8, 0xD8),
                "fucom" => (0xDD, 0xE0),
                _ => (0xDD, 0xE8),
            };
            out.bytes(&[a, b | i]);
            Ok(())
        }
        ("fadd" | "fmul" | "fsub" | "fsubr" | "fdiv" | "fdivr", [R(Reg::St(a)), R(Reg::St(b))]) => {
            let n = ["fadd", "fmul", "", "", "fsub", "fsubr", "fdiv", "fdivr"]
                .iter()
                .position(|x| *x == m)
                .unwrap_or(0) as u8;
            if *a == 0 {
                out.bytes(&[0xD8, 0xC0 | n << 3 | b]);
            } else if *b == 0 {
                // To ST(i): the reversed forms swap sub/subr, div/divr.
                let n = match n {
                    4 => 5,
                    5 => 4,
                    6 => 7,
                    7 => 6,
                    n => n,
                };
                out.bytes(&[0xDC, 0xC0 | n << 3 | a]);
            } else {
                return err(format!("{m}: one of the operands is st(0)"));
            }
            Ok(())
        }
        (
            "faddp" | "fmulp" | "fsubp" | "fsubrp" | "fdivp" | "fdivrp",
            [R(Reg::St(i)), R(Reg::St(0))],
        ) => {
            let b = match m {
                "faddp" => 0xC0,
                "fmulp" => 0xC8,
                "fsubrp" => 0xE0,
                "fsubp" => 0xE8,
                "fdivrp" => 0xF0,
                _ => 0xF8,
            };
            out.bytes(&[0xDE, b | i]);
            Ok(())
        }
        ("fldcw" | "fnstcw", [dst @ M(_)]) => {
            out.byte(0xD9);
            out.modrm(if m == "fldcw" { 5 } else { 7 }, dst)
        }
        ("fnstsw", [R(Reg::Gpr(0, 2))]) => {
            out.bytes(&[0xDF, 0xE0]);
            Ok(())
        }
        ("fnstsw", [dst @ M(_)]) => {
            out.byte(0xDD);
            out.modrm(7, dst)
        }
        ("movss", [R(Reg::Xmm(r)), src]) => {
            out.bytes(&[0xF3, 0x0F, 0x10]);
            out.modrm(*r, src)
        }
        ("movss", [dst @ M(_), R(Reg::Xmm(r))]) => {
            out.bytes(&[0xF3, 0x0F, 0x11]);
            out.modrm(*r, dst)
        }
        ("movaps" | "movups", [R(Reg::Xmm(r)), src]) => {
            out.bytes(&[0x0F, if m == "movaps" { 0x28 } else { 0x10 }]);
            out.modrm(*r, src)
        }
        ("movaps" | "movups", [dst @ M(_), R(Reg::Xmm(r))]) => {
            out.bytes(&[0x0F, if m == "movaps" { 0x29 } else { 0x11 }]);
            out.modrm(*r, dst)
        }
        ("movlps" | "movhps", [R(Reg::Xmm(r)), src @ M(_)]) => {
            out.bytes(&[0x0F, if m == "movlps" { 0x12 } else { 0x16 }]);
            out.modrm(*r, src)
        }
        ("movlps" | "movhps", [dst @ M(_), R(Reg::Xmm(r))]) => {
            out.bytes(&[0x0F, if m == "movlps" { 0x13 } else { 0x17 }]);
            out.modrm(*r, dst)
        }
        ("shufps", [R(Reg::Xmm(r)), src, Imm(v)]) => {
            out.bytes(&[0x0F, 0xC6]);
            out.modrm(*r, src)?;
            out.imm(v.n, 1);
            Ok(())
        }
        ("cvtsi2ss", [R(Reg::Xmm(r)), src]) if is_rm(src) => {
            out.bytes(&[0xF3, 0x0F, 0x2A]);
            out.modrm(*r, src)
        }
        ("cvttss2si" | "cvtss2si", [R(Reg::Gpr(r, 4)), src]) => {
            out.bytes(&[0xF3, 0x0F, if m == "cvttss2si" { 0x2C } else { 0x2D }]);
            out.modrm(*r, src)
        }
        ("movd", [R(Reg::Mm(r)), src]) if is_rm(src) => {
            out.bytes(&[0x0F, 0x6E]);
            out.modrm(*r, src)
        }
        ("movd", [dst, R(Reg::Mm(r))]) if is_rm(dst) => {
            out.bytes(&[0x0F, 0x7E]);
            out.modrm(*r, dst)
        }
        ("movq", [R(Reg::Mm(r)), src]) => {
            out.bytes(&[0x0F, 0x6F]);
            out.modrm(*r, src)
        }
        ("movq", [dst @ M(_), R(Reg::Mm(r))]) => {
            out.bytes(&[0x0F, 0x7F]);
            out.modrm(*r, dst)
        }
        ("emms", []) => {
            out.bytes(&[0x0F, 0x77]);
            Ok(())
        }
        _ => err(format!("`{m}` with these operands is not something it assembles")),
    }
}

/// x87 instructions with a memory operand, by its size.
fn x87(out: &mut Out, m: &str, forms: &[Option<(u8, u8)>; 3], ops: &[Operand]) -> Result<()> {
    let [dst @ Operand::Mem(mem)] = ops else {
        return err(format!("{m}: a memory operand (or st(i))"));
    };
    let integer = m.starts_with("fi");
    let slot = match (mem.size, integer) {
        (Some(4), false) | (Some(2 | 4), true) => 0,
        (Some(8), _) => 1,
        (Some(10), false) => 2,
        _ => return err(format!("{m}: say dword, qword or tbyte ptr")),
    };
    let Some((op, digit)) = forms[slot] else {
        return err(format!("{m} does not take that size"));
    };
    // fild/fist on words use DF/DF.
    let op = if integer && mem.size == Some(2) {
        match m {
            "fild" => 0xDF,
            "fistp" | "fist" => 0xDF,
            "fisttp" => 0xDF,
            _ => op,
        }
    } else {
        op
    };
    out.byte(op);
    out.modrm(digit, dst)
}

/// Calls, jumps, conditional branches and loops to an address (relative)
/// or through a register or memory.
fn branch(out: &mut Out, ops: &[Operand], address: u32, cc: Option<u8>, m: &str) -> Result<()> {
    let target = match ops {
        [Operand::Imm(v)] => *v,
        [rm] if is_rm(rm) && cc.is_none() && matches!(m, "call" | "jmp") => {
            out.byte(0xFF);
            return out.modrm(if m == "call" { 2 } else { 4 }, rm);
        }
        _ => return err(format!("{m}: an address or label")),
    };
    // From the end of the instruction.
    let rel = |len: u32| (target.n as u32).wrapping_sub(address.wrapping_add(len)) as i32;
    let short_ok = |len: u32| !target.symbolic && (-128..=127).contains(&rel(len));
    match (m, cc) {
        ("call", _) => {
            out.byte(0xE8);
            out.imm(rel(5).into(), 4);
        }
        ("loop" | "jecxz", _) => {
            if !short_ok(2) {
                return err(format!("{m}: the target is more than 128 bytes away"));
            }
            out.byte(if m == "loop" { 0xE2 } else { 0xE3 });
            out.imm(rel(2).into(), 1);
        }
        (_, None) => {
            if short_ok(2) {
                out.byte(0xEB);
                out.imm(rel(2).into(), 1);
            } else {
                out.byte(0xE9);
                out.imm(rel(5).into(), 4);
            }
        }
        (_, Some(c)) => {
            if short_ok(2) {
                out.byte(0x70 | c);
                out.imm(rel(2).into(), 1);
            } else {
                out.bytes(&[0x0F, 0x80 | c]);
                out.imm(rel(6).into(), 4);
            }
        }
    }
    Ok(())
}

/// A listing assembled: its bytes, the errors by line (1-based) and each
/// line's address.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Listing {
    /// The code.
    pub bytes: Vec<u8>,
    /// (line, message) for each line that did not assemble.
    pub errors: Vec<(u32, String)>,
    /// (line, address) for each line with an instruction.
    pub lines: Vec<(u32, u32)>,
}

/// Assembles lines of source at `address`: an instruction per line,
/// `label:` before it or on its own line, comments after `;` or `//`.
/// Labels and `symbols` (lower-case names) can be named in operands. Two
/// passes: the first finds the labels.
#[must_use]
pub fn assemble_lines(
    source: &str,
    address: u32,
    symbols: &std::collections::HashMap<String, u32>,
) -> Listing {
    let mut labels: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut listing = Listing::default();
    for pass in 0..2 {
        listing = Listing::default();
        let mut at = address;
        for (i, raw) in source.lines().enumerate() {
            let line = i as u32 + 1;
            let mut text = raw;
            for marker in [";", "//"] {
                if let Some(k) = text.find(marker) {
                    text = &text[..k];
                }
            }
            let mut text = text.trim();
            while let Some(k) = text.find(':') {
                let name = text[..k].trim();
                if name.is_empty()
                    || !name.chars().all(|c| c.is_ascii_alphanumeric() || "_.@$".contains(c))
                    || is_register(name)
                {
                    break;
                }
                if pass == 0 {
                    labels.insert(name.to_ascii_lowercase(), at);
                }
                text = text[k + 1..].trim();
            }
            if text.is_empty() {
                continue;
            }
            let resolve = |name: &str| {
                let name = name.to_ascii_lowercase();
                labels.get(&name).or_else(|| symbols.get(&name)).copied()
            };
            match assemble(text, at, &resolve) {
                Ok(bytes) => {
                    listing.lines.push((line, at));
                    at = at.wrapping_add(bytes.len() as u32);
                    listing.bytes.extend(bytes);
                }
                Err(e) => listing.errors.push((line, e.0)),
            }
        }
    }
    listing
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asm(text: &str) -> Vec<u8> {
        assemble(text, 0x1000, &|_| None).unwrap_or_else(|e| panic!("{text}: {e}"))
    }

    #[test]
    fn branches_are_relative_and_short_when_they_can_be() {
        assert_eq!(asm("jmp 0x1010"), [0xEB, 0x0E]);
        assert_eq!(asm("jmp 0x2000"), [0xE9, 0xFB, 0x0F, 0, 0]);
        assert_eq!(asm("jne 0x0FF0"), [0x75, 0xEE]);
        assert_eq!(asm("je 0x3000"), [0x0F, 0x84, 0xFA, 0x1F, 0, 0]);
        assert_eq!(asm("call 0x1000"), [0xE8, 0xFB, 0xFF, 0xFF, 0xFF]);
        assert_eq!(asm("loop 0x1000"), [0xE2, 0xFE]);
        assert_eq!(asm("call eax"), [0xFF, 0xD0]);
        assert_eq!(asm("jmp dword ptr [0x2000]"), [0xFF, 0x25, 0, 0x20, 0, 0]);
    }

    #[test]
    fn symbols_take_the_long_forms() {
        let at = |name: &str| (name == "target").then_some(0x1010);
        assert_eq!(assemble("jmp target", 0x1000, &at).unwrap(), [0xE9, 0x0B, 0, 0, 0]);
        assert_eq!(assemble("add eax, target", 0x1000, &at).unwrap(), [0x05, 0x10, 0x10, 0, 0]);
        assert_eq!(
            assemble("mov ecx, dword ptr [ebx + target]", 0, &at).unwrap(),
            [0x8B, 0x8B, 0x10, 0x10, 0, 0]
        );
        // Unknown yet: 0, the same size.
        assert_eq!(assemble("jmp later", 0x1000, &|_| None).unwrap().len(), 5);
    }

    #[test]
    fn errors_say_what() {
        let e = |t: &str| assemble(t, 0, &|_| None).unwrap_err().0;
        assert!(e("frob eax").contains("frob"));
        assert!(e("add [eax], 1").contains("ptr"));
        assert!(e("mov eax, [esp*2]").contains("esp"));
        assert!(e("loop 0x9000").contains("128"));
    }

    #[test]
    fn registers_are_known() {
        assert!(is_register("EAX") && is_register("xmm7") && is_register("st(3)"));
        assert!(!is_register("player"));
    }

    #[test]
    fn listings_resolve_labels_both_ways() {
        let source = "start:\n  mov ecx, 10 ; count\nloop_top: dec ecx\n  jne loop_top\n  jmp done\n  nop\ndone: ret";
        let l = assemble_lines(source, 0x1000, &std::collections::HashMap::new());
        assert!(l.errors.is_empty(), "{:?}", l.errors);
        assert_eq!(
            l.bytes,
            [
                0xB9, 10, 0, 0, 0, 0x49, 0x0F, 0x85, 0xF9, 0xFF, 0xFF, 0xFF, 0xE9, 1, 0, 0, 0,
                0x90, 0xC3
            ]
        );
        assert_eq!(l.lines[0], (2, 0x1000));
        let bad = assemble_lines("nop\nfrob", 0, &std::collections::HashMap::new());
        assert_eq!(bad.errors.len(), 1);
        assert_eq!(bad.errors[0].0, 2);
    }
}
