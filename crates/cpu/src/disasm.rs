//! An x86 disassembler for the Pentium III's instruction set (integer,
//! system, x87, MMX, SSE), in the Intel syntax llvm-objdump prints, so its
//! output can be checked against LLVM (`scripts/disasm-roundtrip.py`).
//!
//! It is independent of the interpreter: a pure function from bytes to
//! text, for the debugger and `xbox disasm`. Encodings the Pentium III
//! does not have decode as `(bad)`.
//!
//! Reference: Intel SDM volume 2, appendix A "Opcode Map".

use std::fmt::Write;

/// One decoded instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Disassembly {
    /// Its length in bytes (1 for an undecodable byte).
    pub len: usize,
    /// The instruction, e.g. `add eax, dword ptr [ebx + 4*ecx + 0x8]`.
    pub text: String,
}

/// Disassembles the instruction at the start of `bytes`, which is at
/// `address`, in 32-bit (`code32`) or 16-bit code.
#[must_use]
pub fn disassemble(bytes: &[u8], address: u32, code32: bool) -> Disassembly {
    let mut d = Decoder::new(bytes, address, code32);
    match d.decode() {
        Some(text) if d.pos <= 15 => Disassembly { len: d.pos, text },
        _ => Disassembly { len: 1, text: "(bad)".into() },
    }
}

const REG32: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];
const REG16: [&str; 8] = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di"];
const REG8: [&str; 8] = ["al", "cl", "dl", "bl", "ah", "ch", "dh", "bh"];
const SREG: [&str; 6] = ["es", "cs", "ss", "ds", "fs", "gs"];
const ALU: [&str; 8] = ["add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"];
const SHIFT: [&str; 8] = ["rol", "ror", "rcl", "rcr", "shl", "shr", "shl", "sar"];
const CC: [&str; 16] =
    ["o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l", "ge", "le", "g"];

/// An operand size, for register names and `ptr` keywords.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sz {
    B,
    W,
    D,
    Q,
    T,
    X,
    /// No size keyword (LEA, FXSAVE, FLDENV...).
    None,
}

impl Sz {
    fn ptr(self) -> &'static str {
        match self {
            Self::B => "byte ptr ",
            Self::W => "word ptr ",
            Self::D => "dword ptr ",
            Self::Q => "qword ptr ",
            Self::T => "tbyte ptr ",
            Self::X => "xmmword ptr ",
            Self::None => "",
        }
    }
}

/// Register files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum File {
    Gpr(Sz),
    Mmx,
    Xmm,
    Seg,
    Cr,
    Dr,
}

fn reg_name(file: File, n: u8) -> String {
    let n = usize::from(n & 7);
    match file {
        File::Gpr(Sz::B) => REG8[n].into(),
        File::Gpr(Sz::W) => REG16[n].into(),
        File::Gpr(_) => REG32[n].into(),
        File::Mmx => format!("mm{n}"),
        File::Xmm => format!("xmm{n}"),
        File::Seg => SREG.get(n).copied().unwrap_or("?").into(),
        File::Cr => format!("cr{n}"),
        File::Dr => format!("dr{n}"),
    }
}

fn hex(v: u32) -> String {
    format!("{v:#x}")
}

fn shex(v: i32) -> String {
    if v < 0 { format!("-{:#x}", v.unsigned_abs()) } else { format!("{v:#x}") }
}

/// A decoded ModRM.
struct ModRm {
    md: u8,
    reg: u8,
    rm: u8,
    /// The memory operand's text without size or segment, when `md != 3`.
    mem: String,
    /// The default segment is SS (no override needed to print).
    _ss: bool,
}

struct Decoder<'a> {
    bytes: &'a [u8],
    pos: usize,
    address: u32,
    code32: bool,
    op32: bool,
    addr32: bool,
    seg: Option<usize>,
    rep: u8,
    lock: bool,
    has66: bool,
}

impl<'a> Decoder<'a> {
    fn new(bytes: &'a [u8], address: u32, code32: bool) -> Self {
        Self {
            bytes,
            pos: 0,
            address,
            code32,
            op32: code32,
            addr32: code32,
            seg: None,
            rep: 0,
            lock: false,
            has66: false,
        }
    }

    fn u8(&mut self) -> Option<u8> {
        let b = *self.bytes.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes([self.u8()?, self.u8()?]))
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes([self.u8()?, self.u8()?, self.u8()?, self.u8()?]))
    }

    fn osz(&self) -> Sz {
        if self.op32 { Sz::D } else { Sz::W }
    }

    /// An immediate of the operand size.
    fn imm(&mut self, sz: Sz) -> Option<u32> {
        match sz {
            Sz::B => self.u8().map(u32::from),
            Sz::W => self.u16().map(u32::from),
            _ => self.u32(),
        }
    }

    /// An immediate of `sz` as LLVM prints it: bytes signed, wider unsigned.
    fn imm_text(&mut self, sz: Sz) -> Option<String> {
        if sz == Sz::B { self.simm8() } else { self.imm(sz).map(hex) }
    }

    /// A sign-extended imm8, as LLVM prints it (signed).
    fn simm8(&mut self) -> Option<String> {
        Some(shex(i32::from(self.u8()? as i8)))
    }

    fn modrm(&mut self) -> Option<ModRm> {
        let b = self.u8()?;
        let (md, reg, rm) = (b >> 6, (b >> 3) & 7, b & 7);
        if md == 3 {
            return Some(ModRm { md, reg, rm, mem: String::new(), _ss: false });
        }
        let mut parts: Vec<String> = Vec::new();
        let mut disp: i64 = 0;
        let mut absolute = false;
        if self.addr32 {
            if rm == 4 {
                let sib = self.u8()?;
                let (scale, index, base) = (sib >> 6, (sib >> 3) & 7, sib & 7);
                if base == 5 && md == 0 {
                    disp = i64::from(self.u32()? as i32);
                    absolute = true;
                } else {
                    parts.push(REG32[usize::from(base)].into());
                }
                if index != 4 {
                    let r = REG32[usize::from(index)];
                    parts.push(if scale == 0 { r.into() } else { format!("{}*{r}", 1 << scale) });
                    absolute = false;
                }
            } else if rm == 5 && md == 0 {
                disp = i64::from(self.u32()?);
                absolute = true;
            } else {
                parts.push(REG32[usize::from(rm)].into());
            }
            match md {
                1 => disp = i64::from(self.u8()? as i8),
                2 => disp = i64::from(self.u32()? as i32),
                _ => {}
            }
        } else {
            const BASES: [&str; 8] =
                ["bx + si", "bx + di", "bp + si", "bp + di", "si", "di", "bp", "bx"];
            if rm == 6 && md == 0 {
                disp = i64::from(self.u16()?);
                absolute = true;
            } else {
                parts.push(BASES[usize::from(rm)].into());
            }
            match md {
                1 => disp = i64::from(self.u8()? as i8),
                2 => disp = i64::from(self.u16()? as i16),
                _ => {}
            }
        }
        let mut mem = String::from("[");
        mem.push_str(&parts.join(" + "));
        if parts.is_empty() {
            let v = if absolute { disp as u32 } else { disp as i32 as u32 };
            mem.push_str(&hex(v));
        } else if disp != 0 || (parts.len() == 1 && parts[0].contains('*') && absolute) {
            let d = disp as i32;
            let _ = if d < 0 {
                write!(mem, " - {:#x}", d.unsigned_abs())
            } else {
                write!(mem, " + {d:#x}")
            };
        }
        mem.push(']');
        Some(ModRm { md, reg, rm, mem, _ss: false })
    }

    /// The r/m operand as text.
    fn rm(&self, m: &ModRm, file: File, sz: Sz) -> String {
        if m.md == 3 {
            return reg_name(file, m.rm);
        }
        self.mem(m, sz)
    }

    /// A memory operand with its size keyword and segment override.
    fn mem(&self, m: &ModRm, sz: Sz) -> String {
        let seg = self.seg.map(|s| format!("{}:", SREG[s])).unwrap_or_default();
        format!("{}{}{}", sz.ptr(), seg, m.mem)
    }

    fn gpr(sz: Sz, n: u8) -> String {
        reg_name(File::Gpr(sz), n)
    }

    /// A relative branch target.
    fn target(&self, disp: i32) -> String {
        let next = self.address.wrapping_add(self.pos as u32);
        let t = next.wrapping_add(disp as u32);
        hex(if self.op32 { t } else { t & 0xFFFF })
    }

    fn decode(&mut self) -> Option<String> {
        loop {
            let b = self.u8()?;
            match b {
                0x26 | 0x2E | 0x36 | 0x3E => self.seg = Some(usize::from((b >> 3) & 3)),
                0x64 => self.seg = Some(4),
                0x65 => self.seg = Some(5),
                0x66 => {
                    self.op32 = !self.code32;
                    self.has66 = true;
                }
                0x67 => self.addr32 = !self.code32,
                0xF0 => self.lock = true,
                0xF2 | 0xF3 => self.rep = b,
                0x0F => {
                    let op = self.u8()?;
                    let text = self.two(op)?;
                    return Some(self.prefixed(text));
                }
                _ => {
                    let text = self.one(b)?;
                    return Some(self.prefixed(text));
                }
            }
        }
    }

    fn prefixed(&self, text: String) -> String {
        if self.lock { format!("lock {text}") } else { text }
    }

    /// `op a, b`.
    fn ins(op: &str, operands: &[String]) -> String {
        if operands.is_empty() { op.into() } else { format!("{op} {}", operands.join(", ")) }
    }

    fn one(&mut self, b: u8) -> Option<String> {
        let os = self.osz();
        let byte_or = |b: u8| if b & 1 == 0 { Sz::B } else { os };
        Some(match b {
            0x00..=0x3F if b & 7 < 6 => {
                let op = ALU[usize::from(b >> 3)];
                let sz = byte_or(b);
                match b & 7 {
                    0 | 1 => {
                        let m = self.modrm()?;
                        Self::ins(op, &[self.rm(&m, File::Gpr(sz), sz), Self::gpr(sz, m.reg)])
                    }
                    2 | 3 => {
                        let m = self.modrm()?;
                        Self::ins(op, &[Self::gpr(sz, m.reg), self.rm(&m, File::Gpr(sz), sz)])
                    }
                    _ => {
                        let v = self.imm_text(sz)?;
                        Self::ins(op, &[Self::gpr(sz, 0), v])
                    }
                }
            }
            0x06 | 0x0E | 0x16 | 0x1E => format!("push {}", SREG[usize::from(b >> 3)]),
            0x07 | 0x17 | 0x1F => format!("pop {}", SREG[usize::from(b >> 3)]),
            0x27 => "daa".into(),
            0x2F => "das".into(),
            0x37 => "aaa".into(),
            0x3F => "aas".into(),
            0x40..=0x47 => format!("inc {}", Self::gpr(os, b & 7)),
            0x48..=0x4F => format!("dec {}", Self::gpr(os, b & 7)),
            0x50..=0x57 => format!("push {}", Self::gpr(os, b & 7)),
            0x58..=0x5F => format!("pop {}", Self::gpr(os, b & 7)),
            0x60 => (if self.op32 { "pushal" } else { "pushaw" }).into(),
            0x61 => (if self.op32 { "popal" } else { "popaw" }).into(),
            0x62 => {
                let m = self.modrm()?;
                if m.md == 3 {
                    return None;
                }
                Self::ins("bound", &[Self::gpr(os, m.reg), self.mem(&m, os)])
            }
            0x63 => {
                let m = self.modrm()?;
                Self::ins("arpl", &[self.rm(&m, File::Gpr(Sz::W), Sz::W), Self::gpr(Sz::W, m.reg)])
            }
            0x68 => {
                let v = self.imm(os)?;
                format!("push {}", hex(v))
            }
            0x6A => format!("push {}", self.simm8()?),
            0x69 | 0x6B => {
                let m = self.modrm()?;
                let src = self.rm(&m, File::Gpr(os), os);
                let v = if b == 0x69 { hex(self.imm(os)?) } else { self.simm8()? };
                Self::ins("imul", &[Self::gpr(os, m.reg), src, v])
            }
            0x6C..=0x6F | 0xA4..=0xA7 | 0xAA..=0xAF => self.string(b)?,
            0x70..=0x7F => {
                let d = i32::from(self.u8()? as i8);
                format!("j{} {}", CC[usize::from(b & 15)], self.target(d))
            }
            0x80..=0x83 => {
                let sz = byte_or(b);
                let m = self.modrm()?;
                let dst = self.rm(&m, File::Gpr(sz), sz);
                let v = if b == 0x83 { self.simm8()? } else { self.imm_text(sz)? };
                Self::ins(ALU[usize::from(m.reg)], &[dst, v])
            }
            0x84 | 0x85 => {
                let sz = byte_or(b);
                let m = self.modrm()?;
                Self::ins("test", &[self.rm(&m, File::Gpr(sz), sz), Self::gpr(sz, m.reg)])
            }
            0x86 | 0x87 => {
                let sz = byte_or(b);
                let m = self.modrm()?;
                Self::ins("xchg", &[self.rm(&m, File::Gpr(sz), sz), Self::gpr(sz, m.reg)])
            }
            0x88..=0x8B => {
                let sz = byte_or(b);
                let m = self.modrm()?;
                let (r, x) = (Self::gpr(sz, m.reg), self.rm(&m, File::Gpr(sz), sz));
                if b & 2 == 0 { Self::ins("mov", &[x, r]) } else { Self::ins("mov", &[r, x]) }
            }
            0x8C => {
                let m = self.modrm()?;
                if m.reg > 5 {
                    return None;
                }
                Self::ins("mov", &[self.rm(&m, File::Gpr(os), Sz::W), reg_name(File::Seg, m.reg)])
            }
            0x8D => {
                let m = self.modrm()?;
                if m.md == 3 {
                    return None;
                }
                Self::ins("lea", &[Self::gpr(os, m.reg), self.mem(&m, Sz::None)])
            }
            0x8E => {
                let m = self.modrm()?;
                if m.reg > 5 || m.reg == 1 {
                    return None;
                }
                Self::ins(
                    "mov",
                    &[reg_name(File::Seg, m.reg), self.rm(&m, File::Gpr(Sz::W), Sz::W)],
                )
            }
            0x8F => {
                let m = self.modrm()?;
                if m.reg != 0 {
                    return None;
                }
                format!("pop {}", self.rm(&m, File::Gpr(os), os))
            }
            0x90 if self.rep == 0xF3 => "pause".into(),
            0x90 => "nop".into(),
            0x91..=0x97 => Self::ins("xchg", &[Self::gpr(os, b & 7), Self::gpr(os, 0)]),
            0x98 => (if self.op32 { "cwde" } else { "cbw" }).into(),
            0x99 => (if self.op32 { "cdq" } else { "cwd" }).into(),
            0x9A | 0xEA => {
                let off = self.imm(os)?;
                let sel = self.u16()?;
                let op = if b == 0x9A { "lcall" } else { "ljmp" };
                format!("{op} {}, {}", hex(u32::from(sel)), hex(off))
            }
            0x9B => "wait".into(),
            0x9C => (if self.op32 { "pushfd" } else { "pushf" }).into(),
            0x9D => (if self.op32 { "popfd" } else { "popf" }).into(),
            0x9E => "sahf".into(),
            0x9F => "lahf".into(),
            0xA0..=0xA3 => {
                let sz = byte_or(b);
                let off = if self.addr32 { self.u32()? } else { u32::from(self.u16()?) };
                let seg = self.seg.map(|s| format!("{}:", SREG[s])).unwrap_or_default();
                let mem = format!("{}{seg}[{}]", sz.ptr(), hex(off));
                let r = Self::gpr(sz, 0);
                if b & 2 == 0 { Self::ins("mov", &[r, mem]) } else { Self::ins("mov", &[mem, r]) }
            }
            0xA8 | 0xA9 => {
                let sz = byte_or(b);
                let v = self.imm_text(sz)?;
                Self::ins("test", &[Self::gpr(sz, 0), v])
            }
            0xB0..=0xB7 => {
                let v = self.simm8()?;
                Self::ins("mov", &[Self::gpr(Sz::B, b & 7), v])
            }
            0xB8..=0xBF => {
                let v = self.imm(os)?;
                Self::ins("mov", &[Self::gpr(os, b & 7), hex(v)])
            }
            0xC0 | 0xC1 | 0xD0..=0xD3 => {
                let sz = byte_or(b);
                let m = self.modrm()?;
                let dst = self.rm(&m, File::Gpr(sz), sz);
                let op = SHIFT[usize::from(m.reg)];
                match b {
                    0xC0 | 0xC1 => {
                        let v = self.u8()?;
                        Self::ins(op, &[dst, hex(u32::from(v))])
                    }
                    0xD0 | 0xD1 => Self::ins(op, &[dst]),
                    _ => Self::ins(op, &[dst, "cl".into()]),
                }
            }
            0xC2 => format!("ret {}", hex(u32::from(self.u16()?))),
            0xC3 => "ret".into(),
            0xC4 | 0xC5 => {
                let m = self.modrm()?;
                if m.md == 3 {
                    return None;
                }
                let op = if b == 0xC4 { "les" } else { "lds" };
                Self::ins(op, &[Self::gpr(os, m.reg), self.far_mem(&m)])
            }
            0xC6 | 0xC7 => {
                let sz = byte_or(b);
                let m = self.modrm()?;
                if m.reg != 0 {
                    return None;
                }
                let dst = self.rm(&m, File::Gpr(sz), sz);
                Self::ins("mov", &[dst, self.imm_text(sz)?])
            }
            0xC8 => {
                let frame = self.u16()?;
                let level = self.u8()?;
                format!("enter {}, {}", hex(u32::from(frame)), hex(u32::from(level)))
            }
            0xC9 => "leave".into(),
            0xCA => format!("retf {}", hex(u32::from(self.u16()?))),
            0xCB => "retf".into(),
            0xCC => "int3".into(),
            0xCD => format!("int {}", hex(u32::from(self.u8()?))),
            0xCE => "into".into(),
            0xCF => (if self.op32 { "iretd" } else { "iret" }).into(),
            0xD4 | 0xD5 => {
                let base = self.u8()?;
                let op = if b == 0xD4 { "aam" } else { "aad" };
                if base == 10 { op.into() } else { format!("{op} {}", hex(u32::from(base))) }
            }
            0xD6 => "salc".into(),
            0xD7 => "xlatb".into(),
            0xD8..=0xDF => self.x87(b)?,
            0xE0..=0xE3 => {
                let d = i32::from(self.u8()? as i8);
                let op = match b {
                    0xE0 => "loopne",
                    0xE1 => "loope",
                    0xE2 => "loop",
                    _ if self.addr32 => "jecxz",
                    _ => "jcxz",
                };
                format!("{op} {}", self.target(d))
            }
            0xE4 | 0xE5 => {
                let p = self.u8()?;
                Self::ins("in", &[Self::gpr(byte_or(b), 0), hex(u32::from(p))])
            }
            0xE6 | 0xE7 => {
                let p = self.u8()?;
                Self::ins("out", &[hex(u32::from(p)), Self::gpr(byte_or(b), 0)])
            }
            0xEC | 0xED => Self::ins("in", &[Self::gpr(byte_or(b), 0), "dx".into()]),
            0xEE | 0xEF => Self::ins("out", &["dx".into(), Self::gpr(byte_or(b), 0)]),
            0xE8 | 0xE9 => {
                let d = if self.op32 { self.u32()? as i32 } else { i32::from(self.u16()? as i16) };
                let op = if b == 0xE8 { "call" } else { "jmp" };
                format!("{op} {}", self.target(d))
            }
            0xEB => {
                let d = i32::from(self.u8()? as i8);
                format!("jmp {}", self.target(d))
            }
            0xF1 => "int1".into(),
            0xF4 => "hlt".into(),
            0xF5 => "cmc".into(),
            0xF6 | 0xF7 => {
                let sz = byte_or(b);
                let m = self.modrm()?;
                let dst = self.rm(&m, File::Gpr(sz), sz);
                const OPS: [&str; 8] = ["test", "test", "not", "neg", "mul", "imul", "div", "idiv"];
                if m.reg < 2 {
                    Self::ins("test", &[dst, self.imm_text(sz)?])
                } else {
                    Self::ins(OPS[usize::from(m.reg)], &[dst])
                }
            }
            0xF8 => "clc".into(),
            0xF9 => "stc".into(),
            0xFA => "cli".into(),
            0xFB => "sti".into(),
            0xFC => "cld".into(),
            0xFD => "std".into(),
            0xFE => {
                let m = self.modrm()?;
                let op = match m.reg {
                    0 => "inc",
                    1 => "dec",
                    _ => return None,
                };
                Self::ins(op, &[self.rm(&m, File::Gpr(Sz::B), Sz::B)])
            }
            0xFF => {
                let m = self.modrm()?;
                match m.reg {
                    0 => format!("inc {}", self.rm(&m, File::Gpr(os), os)),
                    1 => format!("dec {}", self.rm(&m, File::Gpr(os), os)),
                    2 => format!("call {}", self.rm(&m, File::Gpr(os), os)),
                    4 => format!("jmp {}", self.rm(&m, File::Gpr(os), os)),
                    3 | 5 if m.md != 3 => {
                        let op = if m.reg == 3 { "call" } else { "jmp" };
                        format!("{op} {}", self.far_mem(&m))
                    }
                    6 => format!("push {}", self.rm(&m, File::Gpr(os), os)),
                    _ => return None,
                }
            }
            _ => return None,
        })
    }

    /// A far pointer in memory, which LLVM prints without a size.
    fn far_mem(&self, m: &ModRm) -> String {
        self.mem(m, Sz::None)
    }

    /// String instructions with LLVM's explicit operands.
    fn string(&mut self, b: u8) -> Option<String> {
        let sz = if b & 1 == 0 { Sz::B } else { self.osz() };
        let suffix = match sz {
            Sz::B => "b",
            Sz::W => "w",
            _ => "d",
        };
        let (si, di) = if self.addr32 { ("esi", "edi") } else { ("si", "di") };
        let src_seg = SREG[self.seg.unwrap_or(3)];
        let src = format!("{}{src_seg}:[{si}]", sz.ptr());
        let src = if self.seg.is_none() { format!("{}[{si}]", sz.ptr()) } else { src };
        let dst = format!("{}es:[{di}]", sz.ptr());
        let acc = Self::gpr(sz, 0);
        let (name, ops): (&str, Vec<String>) = match b {
            0x6C | 0x6D => ("ins", vec![dst, "dx".into()]),
            0x6E | 0x6F => ("outs", vec!["dx".into(), src]),
            0xA4 | 0xA5 => ("movs", vec![dst, src]),
            0xA6 | 0xA7 => ("cmps", vec![src, dst]),
            0xAA | 0xAB => ("stos", vec![dst, acc]),
            0xAC | 0xAD => ("lods", vec![acc, src]),
            _ => ("scas", vec![acc, dst]),
        };
        let rep = match self.rep {
            0xF3 => "rep ",
            0xF2 => "repne ",
            _ => "",
        };
        Some(format!("{rep}{name}{suffix} {}", ops.join(", ")))
    }

    fn two(&mut self, b: u8) -> Option<String> {
        let os = self.osz();
        Some(match b {
            0x00 => {
                let m = self.modrm()?;
                const OPS: [&str; 6] = ["sldt", "str", "lldt", "ltr", "verr", "verw"];
                let op = *OPS.get(usize::from(m.reg))?;
                let sz = if m.md == 3 && m.reg < 2 { os } else { Sz::W };
                format!("{op} {}", self.rm(&m, File::Gpr(sz), Sz::W))
            }
            0x01 => {
                let m = self.modrm()?;
                match (m.reg, m.md == 3) {
                    (0..=3, false) => {
                        const OPS: [&str; 4] = ["sgdt", "sidt", "lgdt", "lidt"];
                        let suffix = if self.op32 { "d" } else { "w" };
                        format!("{}{suffix} {}", OPS[usize::from(m.reg)], self.mem(&m, Sz::None))
                    }
                    (4, _) => format!("smsw {}", self.rm(&m, File::Gpr(os), Sz::W)),
                    (6, _) => format!("lmsw {}", self.rm(&m, File::Gpr(Sz::W), Sz::W)),
                    (7, false) => format!("invlpg {}", self.mem(&m, Sz::B)),
                    _ => return None,
                }
            }
            0x02 | 0x03 => {
                let m = self.modrm()?;
                let op = if b == 2 { "lar" } else { "lsl" };
                Self::ins(op, &[Self::gpr(os, m.reg), self.rm(&m, File::Gpr(os), Sz::W)])
            }
            0x06 => "clts".into(),
            0x08 => "invd".into(),
            0x09 => "wbinvd".into(),
            0x0B => "ud2".into(),
            0x18 => {
                let m = self.modrm()?;
                const OPS: [&str; 4] = ["prefetchnta", "prefetcht0", "prefetcht1", "prefetcht2"];
                if m.md == 3 || m.reg > 3 {
                    return None;
                }
                format!("{} {}", OPS[usize::from(m.reg)], self.mem(&m, Sz::B))
            }
            0x1F => {
                let m = self.modrm()?;
                format!("nop {}", self.rm(&m, File::Gpr(os), os))
            }
            0x20..=0x23 => {
                let m = self.modrm()?;
                let file = if b & 1 == 0 { File::Cr } else { File::Dr };
                let (special, gpr) = (reg_name(file, m.reg), REG32[usize::from(m.rm)].to_string());
                if b & 2 == 0 {
                    Self::ins("mov", &[gpr, special])
                } else {
                    Self::ins("mov", &[special, gpr])
                }
            }
            0x30 => "wrmsr".into(),
            0x31 => "rdtsc".into(),
            0x32 => "rdmsr".into(),
            0x33 => "rdpmc".into(),
            0x34 => "sysenter".into(),
            0x35 => "sysexit".into(),
            0x40..=0x4F => {
                let m = self.modrm()?;
                Self::ins(
                    &format!("cmov{}", CC[usize::from(b & 15)]),
                    &[Self::gpr(os, m.reg), self.rm(&m, File::Gpr(os), os)],
                )
            }
            0x80..=0x8F => {
                let d = if self.op32 { self.u32()? as i32 } else { i32::from(self.u16()? as i16) };
                format!("j{} {}", CC[usize::from(b & 15)], self.target(d))
            }
            0x90..=0x9F => {
                let m = self.modrm()?;
                format!("set{} {}", CC[usize::from(b & 15)], self.rm(&m, File::Gpr(Sz::B), Sz::B))
            }
            0xA0 => "push fs".into(),
            0xA1 => "pop fs".into(),
            0xA8 => "push gs".into(),
            0xA9 => "pop gs".into(),
            0xA2 => "cpuid".into(),
            0xA3 | 0xAB | 0xB3 | 0xBB => {
                let m = self.modrm()?;
                const OPS: [&str; 4] = ["bt", "bts", "btr", "btc"];
                Self::ins(
                    OPS[usize::from((b >> 3) & 3)],
                    &[self.rm(&m, File::Gpr(os), os), Self::gpr(os, m.reg)],
                )
            }
            0xBA => {
                let m = self.modrm()?;
                if m.reg < 4 {
                    return None;
                }
                const OPS: [&str; 4] = ["bt", "bts", "btr", "btc"];
                let dst = self.rm(&m, File::Gpr(os), os);
                Self::ins(OPS[usize::from(m.reg - 4)], &[dst, hex(u32::from(self.u8()?))])
            }
            0xA4 | 0xA5 | 0xAC | 0xAD => {
                let m = self.modrm()?;
                let op = if b < 0xA8 { "shld" } else { "shrd" };
                let dst = self.rm(&m, File::Gpr(os), os);
                let count = if b & 1 == 0 { hex(u32::from(self.u8()?)) } else { "cl".into() };
                Self::ins(op, &[dst, Self::gpr(os, m.reg), count])
            }
            0xAF => {
                let m = self.modrm()?;
                Self::ins("imul", &[Self::gpr(os, m.reg), self.rm(&m, File::Gpr(os), os)])
            }
            0xB0 | 0xB1 | 0xC0 | 0xC1 => {
                let sz = if b & 1 == 0 { Sz::B } else { os };
                let m = self.modrm()?;
                let op = if b < 0xC0 { "cmpxchg" } else { "xadd" };
                Self::ins(op, &[self.rm(&m, File::Gpr(sz), sz), Self::gpr(sz, m.reg)])
            }
            0xB2 | 0xB4 | 0xB5 => {
                let m = self.modrm()?;
                if m.md == 3 {
                    return None;
                }
                let op = match b {
                    0xB2 => "lss",
                    0xB4 => "lfs",
                    _ => "lgs",
                };
                Self::ins(op, &[Self::gpr(os, m.reg), self.far_mem(&m)])
            }
            0xB6 | 0xB7 | 0xBE | 0xBF => {
                let m = self.modrm()?;
                let src = if b & 1 == 0 { Sz::B } else { Sz::W };
                let op = if b < 0xB8 { "movzx" } else { "movsx" };
                Self::ins(op, &[Self::gpr(os, m.reg), self.rm(&m, File::Gpr(src), src)])
            }
            0xBC | 0xBD => {
                let m = self.modrm()?;
                let op = if b == 0xBC { "bsf" } else { "bsr" };
                Self::ins(op, &[Self::gpr(os, m.reg), self.rm(&m, File::Gpr(os), os)])
            }
            0xC7 => {
                let m = self.modrm()?;
                if m.reg != 1 || m.md == 3 {
                    return None;
                }
                format!("cmpxchg8b {}", self.mem(&m, Sz::Q))
            }
            0xC8..=0xCF => format!("bswap {}", REG32[usize::from(b & 7)]),
            _ => return self.simd(b),
        })
    }

    /// MMX and SSE.
    fn simd(&mut self, b: u8) -> Option<String> {
        if self.has66 || self.rep == 0xF2 {
            return None;
        }
        let ss = self.rep == 0xF3;
        if b == 0x77 && !ss {
            return Some("emms".into());
        }
        let m = self.modrm()?;
        let x = |d: &Self, sz: Sz| d.rm(&m, File::Xmm, sz);
        let mm = |d: &Self| d.rm(&m, File::Mmx, Sz::Q);
        let xr = reg_name(File::Xmm, m.reg);
        let mr = reg_name(File::Mmx, m.reg);
        let packed = |name: &str| format!("{name}{}", if ss { "ss" } else { "ps" });
        let scalar_sz = if ss { Sz::D } else { Sz::X };
        if ss
            && !matches!(b, 0x10 | 0x11 | 0x2A | 0x2C | 0x2D | 0x51..=0x53 | 0x58 | 0x59 | 0x5C..=0x5F | 0xC2)
        {
            return None;
        }
        Some(match b {
            0x10 => Self::ins(if ss { "movss" } else { "movups" }, &[xr, x(self, scalar_sz)]),
            0x11 => Self::ins(if ss { "movss" } else { "movups" }, &[x(self, scalar_sz), xr]),
            0x12 if m.md == 3 => Self::ins("movhlps", &[xr, x(self, Sz::X)]),
            0x16 if m.md == 3 => Self::ins("movlhps", &[xr, x(self, Sz::X)]),
            0x12 | 0x16 => {
                Self::ins(if b == 0x12 { "movlps" } else { "movhps" }, &[xr, self.mem(&m, Sz::Q)])
            }
            0x13 | 0x17 if m.md != 3 => {
                Self::ins(if b == 0x13 { "movlps" } else { "movhps" }, &[self.mem(&m, Sz::Q), xr])
            }
            0x14 => Self::ins("unpcklps", &[xr, x(self, Sz::X)]),
            0x15 => Self::ins("unpckhps", &[xr, x(self, Sz::X)]),
            0x28 => Self::ins("movaps", &[xr, x(self, Sz::X)]),
            0x29 => Self::ins("movaps", &[x(self, Sz::X), xr]),
            0x2B if m.md != 3 => Self::ins("movntps", &[self.mem(&m, Sz::X), xr]),
            0x2A if ss => Self::ins("cvtsi2ss", &[xr, self.rm(&m, File::Gpr(Sz::D), Sz::D)]),
            0x2A => Self::ins("cvtpi2ps", &[xr, mm(self)]),
            0x2C | 0x2D => {
                let t = if b == 0x2C { "t" } else { "" };
                if ss {
                    Self::ins(
                        &format!("cvt{t}ss2si"),
                        &[REG32[usize::from(m.reg)].into(), x(self, Sz::D)],
                    )
                } else {
                    Self::ins(&format!("cvt{t}ps2pi"), &[mr, x(self, Sz::Q)])
                }
            }
            0x2E => Self::ins("ucomiss", &[xr, x(self, Sz::D)]),
            0x2F => Self::ins("comiss", &[xr, x(self, Sz::D)]),
            0x50 if m.md == 3 => {
                Self::ins("movmskps", &[REG32[usize::from(m.reg)].into(), x(self, Sz::X)])
            }
            0x51 => Self::ins(&packed("sqrt"), &[xr, x(self, scalar_sz)]),
            0x52 => Self::ins(&packed("rsqrt"), &[xr, x(self, scalar_sz)]),
            0x53 => Self::ins(&packed("rcp"), &[xr, x(self, scalar_sz)]),
            0x54 => Self::ins("andps", &[xr, x(self, Sz::X)]),
            0x55 => Self::ins("andnps", &[xr, x(self, Sz::X)]),
            0x56 => Self::ins("orps", &[xr, x(self, Sz::X)]),
            0x57 => Self::ins("xorps", &[xr, x(self, Sz::X)]),
            0x58 | 0x59 | 0x5C..=0x5F => {
                let name = match b {
                    0x58 => "add",
                    0x59 => "mul",
                    0x5C => "sub",
                    0x5D => "min",
                    0x5E => "div",
                    _ => "max",
                };
                Self::ins(&packed(name), &[xr, x(self, scalar_sz)])
            }
            0xC2 => {
                let src = x(self, scalar_sz);
                let p = self.u8()?;
                const PRED: [&str; 8] = ["eq", "lt", "le", "unord", "neq", "nlt", "nle", "ord"];
                let name =
                    format!("cmp{}{}", PRED.get(usize::from(p))?, if ss { "ss" } else { "ps" });
                Self::ins(&name, &[xr, src])
            }
            0xC6 => {
                let src = x(self, Sz::X);
                Self::ins("shufps", &[xr, src, hex(u32::from(self.u8()?))])
            }
            0xAE => match (m.reg, m.md == 3) {
                (0, false) => format!("fxsave {}", self.mem(&m, Sz::None)),
                (1, false) => format!("fxrstor {}", self.mem(&m, Sz::None)),
                (2, false) => format!("ldmxcsr {}", self.mem(&m, Sz::D)),
                (3, false) => format!("stmxcsr {}", self.mem(&m, Sz::D)),
                (7, true) => "sfence".into(),
                _ => return None,
            },
            0x6E => Self::ins("movd", &[mr, self.rm(&m, File::Gpr(Sz::D), Sz::D)]),
            0x7E => Self::ins("movd", &[self.rm(&m, File::Gpr(Sz::D), Sz::D), mr]),
            0x6F => Self::ins("movq", &[mr, mm(self)]),
            0x7F => Self::ins("movq", &[mm(self), mr]),
            0xE7 if m.md != 3 => Self::ins("movntq", &[self.mem(&m, Sz::Q), mr]),
            0x70 => {
                let src = mm(self);
                Self::ins("pshufw", &[mr, src, hex(u32::from(self.u8()?))])
            }
            0x71..=0x73 if m.md == 3 => {
                let name = match (b, m.reg) {
                    (0x71, 2) => "psrlw",
                    (0x71, 4) => "psraw",
                    (0x71, 6) => "psllw",
                    (0x72, 2) => "psrld",
                    (0x72, 4) => "psrad",
                    (0x72, 6) => "pslld",
                    (0x73, 2) => "psrlq",
                    (0x73, 6) => "psllq",
                    _ => return None,
                };
                Self::ins(name, &[reg_name(File::Mmx, m.rm), hex(u32::from(self.u8()?))])
            }
            0xC4 => {
                let src = self.rm(&m, File::Gpr(Sz::D), Sz::W);
                Self::ins("pinsrw", &[mr, src, hex(u32::from(self.u8()?))])
            }
            0xC5 if m.md == 3 => {
                let src = reg_name(File::Mmx, m.rm);
                Self::ins(
                    "pextrw",
                    &[REG32[usize::from(m.reg)].into(), src, hex(u32::from(self.u8()?))],
                )
            }
            0xD7 if m.md == 3 => Self::ins(
                "pmovmskb",
                &[REG32[usize::from(m.reg)].into(), reg_name(File::Mmx, m.rm)],
            ),
            0xF7 if m.md == 3 => Self::ins("maskmovq", &[mr, reg_name(File::Mmx, m.rm)]),
            _ => Self::ins(mmx_name(b)?, &[mr, mm(self)]),
        })
    }

    /// x87 instructions.
    fn x87(&mut self, b: u8) -> Option<String> {
        let m = self.modrm()?;
        let r = m.reg;
        if m.md != 3 {
            const ARITH: [&str; 8] =
                ["fadd", "fmul", "fcom", "fcomp", "fsub", "fsubr", "fdiv", "fdivr"];
            const IARITH: [&str; 8] =
                ["fiadd", "fimul", "ficom", "ficomp", "fisub", "fisubr", "fidiv", "fidivr"];
            let (name, sz) = match b {
                0xD8 => (ARITH[usize::from(r)], Sz::D),
                0xDC => (ARITH[usize::from(r)], Sz::Q),
                0xDA => (IARITH[usize::from(r)], Sz::D),
                0xDE => (IARITH[usize::from(r)], Sz::W),
                0xD9 => match r {
                    0 => ("fld", Sz::D),
                    2 => ("fst", Sz::D),
                    3 => ("fstp", Sz::D),
                    4 => ("fldenv", Sz::None),
                    5 => ("fldcw", Sz::W),
                    6 => ("fnstenv", Sz::None),
                    7 => ("fnstcw", Sz::W),
                    _ => return None,
                },
                0xDB => match r {
                    0 => ("fild", Sz::D),
                    2 => ("fist", Sz::D),
                    3 => ("fistp", Sz::D),
                    5 => ("fld", Sz::T),
                    7 => ("fstp", Sz::T),
                    _ => return None,
                },
                0xDD => match r {
                    0 => ("fld", Sz::Q),
                    2 => ("fst", Sz::Q),
                    3 => ("fstp", Sz::Q),
                    4 => ("frstor", Sz::None),
                    6 => ("fnsave", Sz::None),
                    7 => ("fnstsw", Sz::W),
                    _ => return None,
                },
                _ => match r {
                    0 => ("fild", Sz::W),
                    2 => ("fist", Sz::W),
                    3 => ("fistp", Sz::W),
                    4 => ("fbld", Sz::T),
                    5 => ("fild", Sz::Q),
                    6 => ("fbstp", Sz::T),
                    7 => ("fistp", Sz::Q),
                    _ => return None,
                },
            };
            return Some(format!("{name} {}", self.mem(&m, sz)));
        }
        let i = m.rm;
        let st = |i: u8| format!("st({i})");
        Some(match (b, r) {
            (0xD8, 2 | 3) => format!("{} {}", if r == 2 { "fcom" } else { "fcomp" }, st(i)),
            (0xD8, _) => {
                const OPS: [&str; 8] = ["fadd", "fmul", "", "", "fsub", "fsubr", "fdiv", "fdivr"];
                format!("{} st, {}", OPS[usize::from(r)], st(i))
            }
            (0xD9, 0) => format!("fld {}", st(i)),
            (0xD9, 1) => format!("fxch {}", st(i)),
            (0xD9, 2) if i == 0 => "fnop".into(),
            (0xD9, 4..=7) => {
                const OPS: [&str; 32] = [
                    "fchs", "fabs", "", "", "ftst", "fxam", "", "", "fld1", "fldl2t", "fldl2e",
                    "fldpi", "fldlg2", "fldln2", "fldz", "", "f2xm1", "fyl2x", "fptan", "fpatan",
                    "fxtract", "fprem1", "fdecstp", "fincstp", "fprem", "fyl2xp1", "fsqrt",
                    "fsincos", "frndint", "fscale", "fsin", "fcos",
                ];
                let op = OPS[usize::from((r - 4) * 8 + i)];
                if op.is_empty() {
                    return None;
                }
                op.into()
            }
            (0xDA, 0..=3) | (0xDB, 0..=3) => {
                const CCS: [&str; 4] = ["b", "e", "be", "u"];
                let neg = if b == 0xDB { "n" } else { "" };
                format!("fcmov{neg}{} st, {}", CCS[usize::from(r)], st(i))
            }
            (0xDA, 5) if i == 1 => "fucompp".into(),
            (0xDB, 4) => match i {
                2 => "fnclex".into(),
                3 => "fninit".into(),
                _ => return None,
            },
            (0xDB, 5) => format!("fucomi st, {}", st(i)),
            (0xDB, 6) => format!("fcomi st, {}", st(i)),
            (0xDC, 0 | 1 | 4..=7) => {
                const OPS: [&str; 8] = ["fadd", "fmul", "", "", "fsubr", "fsub", "fdivr", "fdiv"];
                format!("{} {}, st", OPS[usize::from(r)], st(i))
            }
            (0xDD, 0) => format!("ffree {}", st(i)),
            (0xDD, 2) => format!("fst {}", st(i)),
            (0xDD, 3) => format!("fstp {}", st(i)),
            (0xDD, 4) => format!("fucom {}", st(i)),
            (0xDD, 5) => format!("fucomp {}", st(i)),
            (0xDE, 3) if i == 1 => "fcompp".into(),
            (0xDE, 0 | 1 | 4..=7) => {
                const OPS: [&str; 8] =
                    ["faddp", "fmulp", "", "", "fsubrp", "fsubp", "fdivrp", "fdivp"];
                format!("{} {}, st", OPS[usize::from(r)], st(i))
            }
            (0xDF, 4) if i == 0 => "fnstsw ax".into(),
            (0xDF, 5) => format!("fucompi st, {}", st(i)),
            (0xDF, 6) => format!("fcomip st, {}", st(i)),
            _ => return None,
        })
    }
}

/// The binary MMX operations' names.
fn mmx_name(b: u8) -> Option<&'static str> {
    Some(match b {
        0x60 => "punpcklbw",
        0x61 => "punpcklwd",
        0x62 => "punpckldq",
        0x63 => "packsswb",
        0x64 => "pcmpgtb",
        0x65 => "pcmpgtw",
        0x66 => "pcmpgtd",
        0x67 => "packuswb",
        0x68 => "punpckhbw",
        0x69 => "punpckhwd",
        0x6A => "punpckhdq",
        0x6B => "packssdw",
        0x74 => "pcmpeqb",
        0x75 => "pcmpeqw",
        0x76 => "pcmpeqd",
        0xD1 => "psrlw",
        0xD2 => "psrld",
        0xD3 => "psrlq",
        0xD5 => "pmullw",
        0xD8 => "psubusb",
        0xD9 => "psubusw",
        0xDA => "pminub",
        0xDB => "pand",
        0xDC => "paddusb",
        0xDD => "paddusw",
        0xDE => "pmaxub",
        0xDF => "pandn",
        0xE0 => "pavgb",
        0xE1 => "psraw",
        0xE2 => "psrad",
        0xE3 => "pavgw",
        0xE4 => "pmulhuw",
        0xE5 => "pmulhw",
        0xE8 => "psubsb",
        0xE9 => "psubsw",
        0xEA => "pminsw",
        0xEB => "por",
        0xEC => "paddsb",
        0xED => "paddsw",
        0xEE => "pmaxsw",
        0xEF => "pxor",
        0xF1 => "psllw",
        0xF2 => "pslld",
        0xF3 => "psllq",
        0xF5 => "pmaddwd",
        0xF6 => "psadbw",
        0xF8 => "psubb",
        0xF9 => "psubw",
        0xFA => "psubd",
        0xFC => "paddb",
        0xFD => "paddw",
        0xFE => "paddd",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::disassemble;

    fn dis(bytes: &[u8]) -> String {
        let d = disassemble(bytes, 0x1000, true);
        assert_eq!(d.len, bytes.len(), "length of {bytes:02x?}");
        d.text
    }

    #[test]
    fn integer_forms() {
        assert_eq!(dis(&[0x03, 0x44, 0x8b, 0x08]), "add eax, dword ptr [ebx + 4*ecx + 0x8]");
        assert_eq!(dis(&[0x80, 0x40, 0xf0, 0x05]), "add byte ptr [eax - 0x10], 0x5");
        assert_eq!(dis(&[0x6a, 0xff]), "push -0x1");
        assert_eq!(dis(&[0x75, 0x1e]), "jne 0x1020");
        assert_eq!(dis(&[0xf3, 0xa4]), "rep movsb byte ptr es:[edi], byte ptr [esi]");
        assert_eq!(dis(&[0xb3, 0x80]), "mov bl, -0x80");
        assert_eq!(dis(&[0xf0, 0x83, 0x00, 0x01]), "lock add dword ptr [eax], 0x1");
        assert_eq!(dis(&[0x64, 0xa1, 0x10, 0, 0, 0]), "mov eax, dword ptr fs:[0x10]");
    }

    #[test]
    fn bad_bytes_are_one_byte_long() {
        let d = disassemble(&[0x0f, 0x0d, 0x00], 0, true);
        assert_eq!((d.len, d.text.as_str()), (1, "(bad)"));
        assert_eq!(disassemble(&[0x66, 0x0f, 0x58, 0xc1], 0, true).text, "(bad)", "SSE2");
        assert_eq!(disassemble(&[0xb8, 0x00], 0, true).text, "(bad)", "truncated");
    }
}
