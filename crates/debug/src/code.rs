//! Disassembly at linear addresses, with each instruction's control flow
//! and static target.

use xbox_system::Xbox;

use crate::memory::linear_byte;

/// How an instruction moves control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    /// Falls through.
    Normal,
    /// A conditional branch or loop.
    Branch,
    /// A call.
    Call,
    /// A return.
    Return,
    /// An unconditional jump.
    Jump,
    /// A software interrupt.
    Syscall,
    /// Not an instruction.
    Invalid,
}

/// A disassembled instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    /// Its linear address.
    pub address: u32,
    /// Its bytes.
    pub bytes: Vec<u8>,
    /// The mnemonic (with any prefixes such as `rep` or `lock`).
    pub mnemonic: String,
    /// The operands.
    pub operands: String,
    /// The whole text.
    pub text: String,
    /// A branch's static target.
    pub target: Option<u32>,
    /// Its control flow.
    pub flow: Flow,
}

/// Classifies a mnemonic.
fn flow(mnemonic: &str) -> Flow {
    let m = mnemonic.rsplit(' ').next().unwrap_or(mnemonic);
    match m {
        "(bad)" => Flow::Invalid,
        "call" | "lcall" => Flow::Call,
        "ret" | "retf" | "iret" | "iretd" => Flow::Return,
        "jmp" | "ljmp" => Flow::Jump,
        "int" | "int3" | "into" | "int1" | "sysenter" => Flow::Syscall,
        _ if m.starts_with('j') || m.starts_with("loop") => Flow::Branch,
        _ => Flow::Normal,
    }
}

/// Disassembles `count` instructions from linear `address`, in the CPU's
/// current code size.
pub fn disassemble(x: &mut Xbox, address: u32, count: usize) -> Vec<Instruction> {
    let code32 = x.cpu.segment(xbox_cpu::Seg::Cs).big;
    decode(address, count, code32, |at| linear_byte(x, at))
}

/// Disassembles `count` instructions from `address` of a memory space
/// (`ram` or `physical` as well as `x86`: code a game loaded but has not
/// mapped, or a dump's view of it), in the CPU's current code size. Branch
/// targets are in the same space. `None` for an unknown space.
pub fn disassemble_in(
    x: &mut Xbox,
    space: &str,
    address: u64,
    count: usize,
) -> Option<Vec<Instruction>> {
    if space == crate::CPU {
        return Some(disassemble(x, address as u32, count));
    }
    let code32 = x.cpu.segment(xbox_cpu::Seg::Cs).big;
    // Enough bytes for `count` of the longest instructions.
    let len = (count * 15).min(1 << 20);
    let (data, holes) = crate::read(x, space, address, len)?;
    let readable = holes.first().map_or(data.len(), |&(offset, _)| offset as usize);
    let base = address as u32;
    Some(decode(base, count, code32, |at| {
        data.get(at.wrapping_sub(base) as usize)
            .copied()
            .filter(|_| (at.wrapping_sub(base) as usize) < readable)
    }))
}

/// Disassembles `bytes` as if they were at `address`.
#[must_use]
pub fn disassemble_bytes(bytes: &[u8], address: u32, code32: bool) -> Vec<Instruction> {
    decode(address, usize::MAX, code32, |at| bytes.get(at.wrapping_sub(address) as usize).copied())
}

/// Decodes up to `count` instructions from `address`, each from the bytes
/// `byte` gives (stopping at the first it cannot).
fn decode(
    address: u32,
    count: usize,
    code32: bool,
    mut byte: impl FnMut(u32) -> Option<u8>,
) -> Vec<Instruction> {
    let mut out = Vec::new();
    let mut at = address;
    while out.len() < count {
        let bytes: Vec<u8> = (0..15).map_while(|i| byte(at.wrapping_add(i))).collect();
        if bytes.is_empty() {
            break;
        }
        let d = xbox_cpu::disassemble(&bytes, at, code32);
        let (mnemonic, operands) = split(&d.text);
        let f = flow(&mnemonic);
        let target = matches!(f, Flow::Branch | Flow::Call | Flow::Jump)
            .then(|| operands.strip_prefix("0x").and_then(|h| u32::from_str_radix(h, 16).ok()))
            .flatten();
        let len = d.len.clamp(1, bytes.len());
        out.push(Instruction {
            address: at,
            bytes: bytes[..len].to_vec(),
            mnemonic,
            operands,
            text: d.text,
            target,
            flow: f,
        });
        at = at.wrapping_add(len as u32);
    }
    out
}

/// What [`search`] looks for.
#[derive(Debug, Clone)]
pub enum CodePattern {
    /// Text anywhere in the line, ignoring case.
    Text(String),
    /// A regular expression.
    Regex(regex::Regex),
    /// Nothing (only targets match).
    None,
}

impl CodePattern {
    /// A pattern from a request: `regex` or text; empty matches nothing.
    ///
    /// # Errors
    ///
    /// A bad regular expression.
    pub fn new(pattern: &str, regex: bool) -> Result<Self, String> {
        Ok(match (pattern.is_empty(), regex) {
            (true, _) => Self::None,
            (false, true) => Self::Regex(
                regex::RegexBuilder::new(pattern)
                    .case_insensitive(true)
                    .build()
                    .map_err(|e| e.to_string())?,
            ),
            (false, false) => Self::Text(pattern.to_lowercase()),
        })
    }

    fn matches(&self, line: &str) -> bool {
        match self {
            Self::Text(t) => line.to_lowercase().contains(t.as_str()),
            Self::Regex(r) => r.is_match(line),
            Self::None => false,
        }
    }
}

/// The most bytes one code search covers.
pub const MAX_CODE_SEARCH: u64 = 64 << 20;

/// The addresses of instructions in `address..address + length` of
/// `space` whose line (`"<address> <mnemonic> <operands>"`) matches
/// `pattern`, or whose branch target is in one of `targets`; at most
/// `limit`, and whether more matched. The range is decoded from its start,
/// one instruction after another.
///
/// # Errors
///
/// An unknown space or too long a range.
pub fn search(
    x: &mut Xbox,
    space: &str,
    address: u64,
    length: u64,
    pattern: &CodePattern,
    targets: &[std::ops::Range<u64>],
    limit: usize,
) -> Result<(Vec<u64>, bool), String> {
    if length > MAX_CODE_SEARCH {
        return Err(format!("{length:#x} bytes is more than one code search covers"));
    }
    let code32 = x.cpu.segment(xbox_cpu::Seg::Cs).big;
    let (data, holes) = crate::read(x, space, address, length as usize)
        .ok_or_else(|| format!("no memory space {space:?}"))?;
    let base = address as u32;
    let mut found = Vec::new();
    // Each readable run, decoded on its own.
    let mut runs = Vec::new();
    let mut start = 0usize;
    for &(offset, n) in &holes {
        runs.push(start..offset as usize);
        start = (offset + n) as usize;
    }
    runs.push(start..data.len());
    for run in runs.into_iter().filter(|r| !r.is_empty()) {
        let bytes = &data[run.clone()];
        let at = base.wrapping_add(run.start as u32);
        for i in disassemble_bytes(bytes, at, code32) {
            let line = format!("{:08x} {} {}", i.address, i.mnemonic, i.operands);
            let hit = pattern.matches(line.trim_end())
                || i.target.is_some_and(|t| targets.iter().any(|r| r.contains(&u64::from(t))));
            if hit {
                if found.len() == limit {
                    return Ok((found, true));
                }
                found.push(u64::from(i.address));
            }
        }
    }
    Ok((found, false))
}

/// Splits disassembly text into mnemonic (prefixes included) and operands.
fn split(text: &str) -> (String, String) {
    let mut words = text.split(' ').peekable();
    let mut mnemonic = Vec::new();
    for w in words.by_ref() {
        mnemonic.push(w);
        if !matches!(w, "rep" | "repne" | "lock") {
            break;
        }
    }
    (mnemonic.join(" "), words.collect::<Vec<_>>().join(" "))
}

#[cfg(test)]
mod tests {
    use super::{CodePattern, Flow, disassemble_bytes, flow, split};

    #[test]
    fn splits_prefixes_into_the_mnemonic() {
        assert_eq!(split("rep movsb byte ptr es:[edi], byte ptr [esi]").0, "rep movsb");
        assert_eq!(split("add eax, 0x1"), ("add".into(), "eax, 0x1".into()));
        assert_eq!(split("ret"), ("ret".into(), String::new()));
    }

    #[test]
    fn classifies_flow() {
        assert_eq!(flow("call"), Flow::Call);
        assert_eq!(flow("jne"), Flow::Branch);
        assert_eq!(flow("loop"), Flow::Branch);
        assert_eq!(flow("jmp"), Flow::Jump);
        assert_eq!(flow("iretd"), Flow::Return);
        assert_eq!(flow("mov"), Flow::Normal);
    }

    #[test]
    fn bytes_disassemble_as_if_at_an_address() {
        let code = [0x55, 0x89, 0xE5, 0xE8, 0x00, 0x00, 0x00, 0x00, 0xC3];
        let i = disassemble_bytes(&code, 0x1_0000, true);
        assert_eq!(i.len(), 4);
        assert_eq!(i[2].flow, Flow::Call);
        assert_eq!(i[2].target, Some(0x1_0008));
        assert_eq!(i[3].address, 0x1_0008);
    }

    #[test]
    fn patterns_match_lines() {
        let text = CodePattern::new("CALL", false).unwrap();
        assert!(text.matches("00010003 call 0x10008"));
        let re = CodePattern::new(r"^0001.* ret$", true).unwrap();
        assert!(re.matches("00010008 ret"));
        assert!(CodePattern::new("(", true).is_err());
        assert!(!CodePattern::new("", false).unwrap().matches("anything"));
    }
}
