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
    let mut out = Vec::with_capacity(count);
    let mut at = address;
    for _ in 0..count {
        let bytes: Vec<u8> = (0..15).map_while(|i| linear_byte(x, at.wrapping_add(i))).collect();
        if bytes.is_empty() {
            break;
        }
        let d = xbox_cpu::disassemble(&bytes, at, code32);
        let (mnemonic, operands) = split(&d.text);
        let f = flow(&mnemonic);
        let target = matches!(f, Flow::Branch | Flow::Call | Flow::Jump)
            .then(|| operands.strip_prefix("0x").and_then(|h| u32::from_str_radix(h, 16).ok()))
            .flatten();
        out.push(Instruction {
            address: at,
            bytes: bytes[..d.len.min(bytes.len())].to_vec(),
            mnemonic,
            operands,
            text: d.text,
            target,
            flow: f,
        });
        at = at.wrapping_add(d.len as u32);
    }
    out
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
    use super::{Flow, flow, split};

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
}
