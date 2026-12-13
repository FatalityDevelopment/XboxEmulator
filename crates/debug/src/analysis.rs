//! Static analysis of the running program, from memory: what is loaded
//! (the game's XBE and the kernel), names (the kernel's exports, the
//! game's imports, its sections and entry point, the functions found) and
//! a code index (every call, jump, branch and data reference to an
//! address, and function boundaries), as Ps2Emulator's analysis gives a
//! PS2 debugger.
//!
//! - The kernel is a PE image at 0x8001_0000: its export directory maps
//!   ordinals to addresses, named by `xbox_xbe::export_name`.
//! - The XBE's headers are loaded at its base (0x1_0000): its sections,
//!   entry point and kernel thunk table, whose slots the kernel filled in
//!   with its exports' addresses (so each import is named by where it
//!   points).
//! - The index is one linear pass over each code section (executable and
//!   not writable: XBEs mark `.data` executable as well): branch
//!   and call targets, absolute memory operands (read or written) and
//!   immediates that point into the image. Functions start at call targets,
//!   at `push ebp; mov ebp, esp` and at the entry point, and run to the
//!   next start.

use std::collections::{BTreeSet, HashMap};

use xbox_system::Xbox;
use xbox_xbe::{XBE_BASE, Xbe, export_name, flags, is_data_export};

/// Where the kernel's image is.
pub const KERNEL_BASE: u32 = 0x8001_0000;

/// The largest function the index believes (a longer stretch is code
/// followed by data).
const MAX_FUNCTION: u32 = 0x1_0000;

/// What a symbol names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKind {
    /// Code.
    Function,
    /// A variable or table.
    Data,
    /// A place (a section's start).
    Label,
}

/// A name for an address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    /// The name.
    pub name: String,
    /// Its linear address.
    pub address: u32,
    /// Its size in bytes (0 when not known).
    pub size: u32,
    /// What it names.
    pub kind: SymbolKind,
    /// Where it came from (`xboxkrnl`, `xbe`, `index`).
    pub source: &'static str,
}

/// A loaded image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Module {
    /// Its name (`default.xbe`, `xboxkrnl.exe`).
    pub name: String,
    /// Where it starts.
    pub base: u32,
    /// Its size in memory.
    pub size: u32,
    /// Its sections: name, address, size.
    pub sections: Vec<(String, u32, u32)>,
}

/// How an instruction refers to an address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RefKind {
    /// A call.
    Call,
    /// An unconditional jump.
    Jump,
    /// A conditional branch.
    Branch,
    /// A load from it.
    Read,
    /// A store to it.
    Write,
    /// Its address as a value (a pointer being built or passed).
    Address,
}

/// A reference: the instruction at `from` refers to `to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Ref {
    /// The address referred to.
    pub to: u32,
    /// The instruction's address.
    pub from: u32,
    /// How.
    pub kind: RefKind,
}

/// A function the index found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Function {
    /// Its first instruction.
    pub start: u32,
    /// One past its last byte (the next function's start).
    pub end: u32,
}

/// What is known about the program in memory.
#[derive(Debug, Clone, Default)]
pub struct Program {
    /// The images loaded.
    pub modules: Vec<Module>,
    /// Names, sorted by address.
    pub symbols: Vec<Symbol>,
    /// Functions found, sorted.
    pub functions: Vec<Function>,
    /// References, sorted by the address referred to.
    pub refs: Vec<Ref>,
    /// The XBE's timestamp and entry point, to tell when another program
    /// is loaded.
    pub stamp: Option<(u32, u32)>,
}

fn read(x: &mut Xbox, at: u32, len: usize) -> Option<Vec<u8>> {
    let (data, holes) = crate::read(x, crate::CPU, at.into(), len)?;
    holes.is_empty().then_some(data)
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// The kernel's module and its exports by address.
/// The kernel's exports by address: ordinal and name.
type Exports = HashMap<u32, (u32, &'static str)>;

fn kernel(x: &mut Xbox) -> Option<(Module, Exports)> {
    let head = read(x, KERNEL_BASE, 0x400)?;
    if &head[..2] != b"MZ" {
        return None;
    }
    let pe = u32_at(&head, 0x3C)? as usize;
    if head.get(pe..pe + 4)? != b"PE\0\0" {
        return None;
    }
    let optional = pe + 24;
    let size = u32_at(&head, optional + 56)?;
    let export_rva = u32_at(&head, optional + 96)?;
    let mut exports = HashMap::new();
    if export_rva != 0 {
        let dir = read(x, KERNEL_BASE + export_rva, 40)?;
        let (base, count, functions) = (u32_at(&dir, 16)?, u32_at(&dir, 20)?, u32_at(&dir, 28)?);
        let table = read(x, KERNEL_BASE + functions, 4 * count.min(1024) as usize)?;
        for i in 0..count.min(1024) {
            let rva = u32_at(&table, 4 * i as usize)?;
            let ordinal = base + i;
            if let (Some(name), true) = (export_name(ordinal), rva != 0) {
                exports.insert(KERNEL_BASE + rva, (ordinal, name));
            }
        }
    }
    let module =
        Module { name: "xboxkrnl.exe".into(), base: KERNEL_BASE, size, sections: Vec::new() };
    Some((module, exports))
}

/// The XBE as loaded (its headers at its base).
fn xbe(x: &mut Xbox) -> Option<Xbe> {
    let head = read(x, XBE_BASE, 0x178)?;
    if &head[..4] != b"XBEH" {
        return None;
    }
    let size_of_headers = u32_at(&head, 0x108)?.clamp(0x178, 0x10_0000);
    Xbe::from_headers(read(x, XBE_BASE, size_of_headers as usize)?).ok()
}

/// Analyses the program in memory (a few hundred milliseconds for a game's
/// code).
#[must_use]
pub fn analyze(x: &mut Xbox) -> Program {
    let mut program = Program::default();
    let mut symbols = Vec::new();
    let mut kernel_exports = HashMap::new();
    if let Some((module, exports)) = kernel(x) {
        for (&address, &(_, name)) in &exports {
            let kind = if is_data_export(name) { SymbolKind::Data } else { SymbolKind::Function };
            symbols.push(Symbol { name: name.into(), address, size: 0, kind, source: "xboxkrnl" });
        }
        kernel_exports = exports;
        program.modules.push(module);
    }
    let Some(xbe) = xbe(x) else {
        symbols.sort_by_key(|s| s.address);
        program.symbols = symbols;
        return program;
    };
    program.stamp = Some((xbe.timestamp(), xbe.entry_point()));
    program.modules.insert(
        0,
        Module {
            name: "default.xbe".into(),
            base: xbe.base(),
            size: xbe.size_of_image(),
            sections: xbe
                .sections()
                .iter()
                .map(|s| (s.name.clone(), s.virtual_address, s.virtual_size))
                .collect(),
        },
    );
    for s in xbe.sections() {
        symbols.push(Symbol {
            name: s.name.clone(),
            address: s.virtual_address,
            size: s.virtual_size,
            kind: SymbolKind::Label,
            source: "xbe",
        });
    }
    symbols.push(Symbol {
        name: "start".into(),
        address: xbe.entry_point(),
        size: 0,
        kind: SymbolKind::Function,
        source: "xbe",
    });
    // The thunk table: each slot holds the export the kernel put there.
    let mut slots = HashMap::new();
    for i in 0..400u32 {
        let slot = xbe.kernel_thunk().wrapping_add(4 * i);
        let Some(v) = read(x, slot, 4).and_then(|b| u32_at(&b, 0)) else { break };
        if v == 0 {
            break;
        }
        if let Some(&(_, name)) = kernel_exports.get(&v) {
            symbols.push(Symbol {
                name: format!("__imp_{name}"),
                address: slot,
                size: 4,
                kind: SymbolKind::Data,
                source: "xbe",
            });
            slots.insert(slot, v);
        }
    }
    // The index, over the executable sections.
    let image = xbe.base()..xbe.base().saturating_add(xbe.size_of_image());
    let mut starts = BTreeSet::from([xbe.entry_point()]);
    let mut refs = Vec::new();
    let mut code = Vec::new();
    // Executable and not writable: XBEs mark `.data` executable too.
    let is_code =
        |s: &&xbox_xbe::Section| s.flags & flags::EXECUTABLE != 0 && s.flags & flags::WRITABLE == 0;
    for s in xbe.sections().iter().filter(is_code) {
        let len = s.virtual_size.min(32 << 20) as usize;
        let Some(bytes) = read(x, s.virtual_address, len) else { continue };
        code.push((s.virtual_address, s.virtual_address + len as u32));
        index(&bytes, s.virtual_address, &image, &slots, &mut starts, &mut refs);
    }
    let in_code = |a: u32| code.iter().any(|&(lo, hi)| (lo..hi).contains(&a));
    let starts: Vec<u32> = starts.into_iter().filter(|&a| in_code(a)).collect();
    for (k, &start) in starts.iter().enumerate() {
        let section_end =
            code.iter().find(|&&(lo, hi)| (lo..hi).contains(&start)).map_or(start, |c| c.1);
        let end = starts.get(k + 1).copied().filter(|&n| n <= section_end).unwrap_or(section_end);
        program.functions.push(Function { start, end });
        if start != xbe.entry_point() {
            symbols.push(Symbol {
                name: format!("sub_{start:08X}"),
                address: start,
                size: end - start,
                kind: SymbolKind::Function,
                source: "index",
            });
        }
    }
    refs.sort_unstable();
    refs.dedup();
    program.refs = refs;
    symbols.sort_by(|a, b| a.address.cmp(&b.address).then(a.source.cmp(b.source)));
    program.symbols = symbols;
    program
}

/// Mnemonics whose first operand is written.
const WRITES: [&str; 22] = [
    "mov", "add", "sub", "and", "or", "xor", "adc", "sbb", "inc", "dec", "neg", "not", "shl",
    "shr", "sar", "rol", "ror", "movss", "movaps", "movups", "fstp", "fst",
];

/// Indexes one stretch of code at `base`.
fn index(
    bytes: &[u8],
    base: u32,
    image: &std::ops::Range<u32>,
    slots: &HashMap<u32, u32>,
    starts: &mut BTreeSet<u32>,
    refs: &mut Vec<Ref>,
) {
    let mut at = 0usize;
    while at < bytes.len() {
        let from = base + at as u32;
        let window = &bytes[at..bytes.len().min(at + 15)];
        if window.starts_with(&[0x55, 0x8B, 0xEC]) {
            starts.insert(from);
        }
        let d = xbox_cpu::disassemble(window, from, true);
        let len = d.len.max(1);
        let (mnemonic, operands) = d.text.split_once(' ').unwrap_or((d.text.as_str(), ""));
        match window[0] {
            0xE8 if len == 5 => {
                let to = from.wrapping_add(5).wrapping_add(u32_at(window, 1).unwrap_or(0));
                refs.push(Ref { to, from, kind: RefKind::Call });
                if image.contains(&to) {
                    starts.insert(to);
                }
            }
            0xE9 | 0xEB | 0x70..=0x7F | 0xE0..=0xE3 => {
                if let Some(to) = hex_operand(operands) {
                    let kind = if matches!(window[0], 0xE9 | 0xEB) {
                        RefKind::Jump
                    } else {
                        RefKind::Branch
                    };
                    refs.push(Ref { to, from, kind });
                }
            }
            0x0F if window.get(1).is_some_and(|b| (0x80..=0x8F).contains(b)) => {
                if let Some(to) = hex_operand(operands) {
                    refs.push(Ref { to, from, kind: RefKind::Branch });
                }
            }
            _ => {
                // Absolute memory operands and immediates into the image.
                for (k, operand) in operands.split(", ").enumerate() {
                    if let Some(address) = absolute(operand) {
                        let call = matches!(mnemonic, "call" | "jmp");
                        let kind = if k == 0 && WRITES.contains(&mnemonic) {
                            RefKind::Write
                        } else {
                            RefKind::Read
                        };
                        refs.push(Ref { to: address, from, kind });
                        // A call through an import slot calls the export.
                        if let (true, Some(&target)) = (call, slots.get(&address)) {
                            let kind =
                                if mnemonic == "call" { RefKind::Call } else { RefKind::Jump };
                            refs.push(Ref { to: target, from, kind });
                        }
                    } else if let Some(v) = hex_operand(operand) {
                        if image.contains(&v) && v >= image.start + 0x1000 {
                            refs.push(Ref { to: v, from, kind: RefKind::Address });
                        }
                    }
                }
            }
        }
        at += len;
    }
}

/// An operand that is just a hex number.
fn hex_operand(operand: &str) -> Option<u32> {
    u32::from_str_radix(operand.trim().strip_prefix("0x")?, 16).ok()
}

/// The address of an absolute memory operand (`dword ptr [0x1234]`, with
/// a segment or not), not one with registers.
fn absolute(operand: &str) -> Option<u32> {
    let inner = operand.split_once('[')?.1.strip_suffix(']')?;
    hex_operand(inner)
}

impl Program {
    /// The references to `address`.
    #[must_use]
    pub fn refs_to(&self, address: u32) -> &[Ref] {
        let lo = self.refs.partition_point(|r| r.to < address);
        let hi = self.refs.partition_point(|r| r.to <= address);
        &self.refs[lo..hi]
    }

    /// The symbol for `address`: one there, else the function holding it.
    #[must_use]
    pub fn symbol_at(&self, address: u32) -> Option<(&Symbol, u32)> {
        let k = self.symbols.partition_point(|s| s.address <= address);
        let exact = self.symbols[..k].iter().rev().take_while(|s| s.address == address);
        if let Some(s) = exact.min_by_key(|s| s.source == "index") {
            return Some((s, 0));
        }
        // Inside a function (one that runs past 64 KiB is the last before
        // data, not code), else inside a section.
        let inside = |s: &&Symbol| address < s.address.saturating_add(s.size);
        let before = || self.symbols[..k].iter().rev();
        before()
            .filter(|s| s.kind == SymbolKind::Function && s.size <= MAX_FUNCTION)
            .find(inside)
            .or_else(|| before().filter(|s| s.kind == SymbolKind::Label).find(inside))
            .map(|s| (s, address - s.address))
    }

    /// A symbol by name (case ignored).
    #[must_use]
    pub fn symbol_named(&self, name: &str) -> Option<&Symbol> {
        self.symbols.iter().find(|s| s.name.eq_ignore_ascii_case(name))
    }

    /// The function holding `address`.
    #[must_use]
    pub fn function_at(&self, address: u32) -> Option<Function> {
        let k = self.functions.partition_point(|f| f.start <= address);
        self.functions[..k].last().copied().filter(|f| address < f.end)
    }

    /// `name+0x10` for an address, if a symbol covers it.
    #[must_use]
    pub fn describe(&self, address: u32) -> Option<String> {
        let (s, offset) = self.symbol_at(address)?;
        Some(if offset == 0 { s.name.clone() } else { format!("{}+{offset:#x}", s.name) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_index_finds_calls_branches_data_and_functions() {
        // 0x11000: push ebp; mov ebp, esp; call 0x11010; mov [0x12000], eax;
        // jne 0x11000; ret. 0x11010: push 0x12004; call [0x13000]; ret.
        let mut code = vec![0x55, 0x8B, 0xEC, 0xE8, 0x08, 0, 0, 0];
        code.extend([0xA3, 0x00, 0x20, 0x01, 0x00, 0x75, 0xF1, 0xC3]);
        code.extend([0x68, 0x04, 0x20, 0x01, 0x00, 0xFF, 0x15, 0x00, 0x30, 0x01, 0x00, 0xC3]);
        let image = 0x1_0000..0x1_4000;
        let slots = HashMap::from([(0x1_3000, 0x8002_0000)]);
        let (mut starts, mut refs) = (BTreeSet::new(), Vec::new());
        index(&code, 0x1_1000, &image, &slots, &mut starts, &mut refs);
        assert!(starts.contains(&0x1_1000) && starts.contains(&0x1_1010));
        let has = |to, from, kind| refs.contains(&Ref { to, from, kind });
        assert!(has(0x1_1010, 0x1_1003, RefKind::Call));
        assert!(has(0x1_2000, 0x1_1008, RefKind::Write), "{refs:?}");
        assert!(has(0x1_1000, 0x1_100D, RefKind::Branch));
        assert!(has(0x1_2004, 0x1_1010, RefKind::Address));
        assert!(has(0x1_3000, 0x1_1015, RefKind::Read));
        assert!(has(0x8002_0000, 0x1_1015, RefKind::Call), "an import call");
    }

    #[test]
    fn symbols_cover_their_functions() {
        let program = Program {
            symbols: vec![
                Symbol {
                    name: "sub_1000".into(),
                    address: 0x1000,
                    size: 0x20,
                    kind: SymbolKind::Function,
                    source: "index",
                },
                Symbol {
                    name: "start".into(),
                    address: 0x1000,
                    size: 0,
                    kind: SymbolKind::Function,
                    source: "xbe",
                },
            ],
            ..Program::default()
        };
        assert_eq!(program.describe(0x1000).as_deref(), Some("start"));
        assert_eq!(program.describe(0x1010).as_deref(), Some("sub_1000+0x10"));
        assert_eq!(program.describe(0x2000), None);
        let with_section = Program {
            symbols: vec![
                Symbol {
                    name: ".data".into(),
                    address: 0x1000,
                    size: 0x10_0000,
                    kind: SymbolKind::Label,
                    source: "xbe",
                },
                Symbol {
                    name: "sub_2000".into(),
                    address: 0x2000,
                    size: 0x8_0000,
                    kind: SymbolKind::Function,
                    source: "index",
                },
            ],
            ..Program::default()
        };
        assert_eq!(
            with_section.describe(0x3000).as_deref(),
            Some(".data+0x2000"),
            "too long a function"
        );
    }
}
