//! Comment hints for disassembly: what an instruction refers to, by name
//! and value.
//!
//! - Addresses: a branch or call's target by name (`-> NtReadFile`), an
//!   absolute memory operand's name and the value there now, and an
//!   immediate that points into the program by name.
//! - Full: also, for the instruction the CPU is at, each memory operand
//!   with registers worked out from them (`[esi+0x10] = 0x0012FF40 ->
//!   0x63`).

use xbox_system::Xbox;

use crate::analysis::Program;
use crate::{CPU, Flow, Instruction, expr};

/// How much to say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HintLevel {
    /// Nothing.
    None,
    /// Places: targets, absolute addresses and pointers.
    Addresses,
    /// Also the values the instruction at the CPU's PC sees.
    Full,
}

fn read32(x: &mut Xbox, at: u32) -> Option<u32> {
    let (b, holes) = crate::read(x, CPU, at.into(), 4)?;
    holes.is_empty().then(|| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// A name for `address`, from the program's symbols.
fn name(program: Option<&Program>, address: u32) -> Option<String> {
    program?.describe(address)
}

/// The hint for each instruction (empty when there is nothing to say).
pub fn hints(
    x: &mut Xbox,
    program: Option<&Program>,
    instructions: &[Instruction],
    level: HintLevel,
) -> Vec<String> {
    if level == HintLevel::None {
        return vec![String::new(); instructions.len()];
    }
    let pc = crate::pc(x);
    instructions
        .iter()
        .map(|i| {
            let mut parts: Vec<String> = Vec::new();
            if let (Some(t), Flow::Branch | Flow::Call | Flow::Jump) = (i.target, i.flow) {
                if let Some(n) = name(program, t) {
                    parts.push(format!("-> {n}"));
                }
            }
            for operand in i.operands.split(", ") {
                if let Some(inner) = operand.split_once('[').and_then(|(_, r)| r.strip_suffix(']'))
                {
                    let absolute =
                        inner.strip_prefix("0x").and_then(|h| u32::from_str_radix(h, 16).ok());
                    match absolute {
                        Some(a) => {
                            let label = name(program, a).unwrap_or_else(|| format!("{a:#010x}"));
                            match read32(x, a) {
                                Some(v) => {
                                    let to = if matches!(i.flow, Flow::Call | Flow::Jump) {
                                        name(program, v)
                                            .map(|n| format!(" ({n})"))
                                            .unwrap_or_default()
                                    } else {
                                        String::new()
                                    };
                                    parts.push(format!("[{label}] = {v:#x}{to}"));
                                }
                                None => parts.push(format!("[{label}]")),
                            }
                        }
                        None if level == HintLevel::Full && i.address == pc => {
                            let mut env = crate::Env { x, access: None };
                            if let Ok(a) = expr::Expr::parse(inner).and_then(|e| e.eval(&mut env)) {
                                let a = a as u32;
                                let value =
                                    read32(x, a).map_or_else(|| "?".into(), |v| format!("{v:#x}"));
                                let label =
                                    name(program, a).map(|n| format!(" {n}")).unwrap_or_default();
                                parts.push(format!("[{inner}] = {a:#010x}{label} -> {value}"));
                            }
                        }
                        None => {}
                    }
                } else if i.target.is_none() {
                    let imm =
                        operand.strip_prefix("0x").and_then(|h| u32::from_str_radix(h, 16).ok());
                    if let Some(n) = imm.filter(|&v| v >= 0x1_0000).and_then(|v| name(program, v)) {
                        parts.push(format!("&{n}"));
                    }
                }
            }
            parts.join("; ")
        })
        .collect()
}
