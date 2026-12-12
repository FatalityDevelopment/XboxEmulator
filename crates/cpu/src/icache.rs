//! The decoded-instruction cache.
//!
//! The common integer instructions, and the x87 ones (D8 to DF, run by
//! [`Cpu::x87_decoded`]), decode once into a [`Decoded`]: the
//! prefixes, the operation, the operand size, the ModRM `reg` field, the
//! `r/m` operand's addressing form (registers are read when it runs) and
//! the immediate. [`Cpu::run_decoded`] runs them; it is the only
//! implementation of those instructions, so the cached and uncached paths
//! cannot differ. Everything else goes through the opcode maps.
//!
//! Entries are keyed by physical address and keep the instruction's bytes;
//! a hit is used only when RAM still holds those bytes (the bus hands them
//! out with [`Bus::code`]). Code changed by anyone — the CPU, disk DMA, the
//! GPU — is decoded again, with no write tracking. Only instructions
//! wholly inside the fetch window (one page, inside the code segment's
//! limit) are cached, and an entry also records the code segment's default
//! size, which decoding depends on.

use crate::decode::{Form, Mem, NO_REG, Prefixes, Rep, Size};
use crate::error::{Result, ud};
use crate::segment::Seg;
use crate::{Bus, Cpu, reg};

/// A decoded instruction's operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// ALU operation `n` (ADD OR ADC SBB AND SUB XOR CMP): r/m ← r/m op reg.
    AluRmReg(u8),
    /// reg ← reg op r/m.
    AluRegRm(u8),
    /// r/m ← r/m op imm (the accumulator forms use r/m = register 0).
    AluRmImm(u8),
    /// TEST r/m, reg.
    TestRmReg,
    /// TEST r/m, imm.
    TestRmImm,
    /// MOV r/m, reg.
    MovRmReg,
    /// MOV reg, r/m.
    MovRegRm,
    /// MOV r/m, imm (and MOV reg, imm).
    MovRmImm,
    /// LEA reg, m.
    Lea,
    /// INC r/m.
    Inc,
    /// DEC r/m.
    Dec,
    /// PUSH r/m.
    Push,
    /// PUSH imm.
    PushImm,
    /// POP reg.
    Pop,
    /// Jcc rel (the displacement in `imm`, sign-extended).
    Jcc(u8),
    /// JMP rel.
    Jmp,
    /// CALL rel.
    Call,
    /// RET, releasing `imm` more bytes.
    Ret,
    /// CALL r/m (near).
    CallRm,
    /// JMP r/m (near).
    JmpRm,
    /// MOVZX/MOVSX reg, r/m of `from`.
    Movx { from: Size, signed: bool },
    /// SETcc r/m8.
    Setcc(u8),
    /// CMOVcc reg, r/m.
    Cmov(u8),
    /// Group 2 shift or rotate `reg` of r/m by `imm`.
    Shift,
    /// The same, by CL.
    ShiftCl,
    /// Group 3 operation `reg` on r/m (TEST takes `imm`).
    Group3,
    /// IMUL reg, r/m.
    Imul2,
    /// IMUL reg, r/m, imm.
    Imul3,
    /// An x87 instruction, opcode D8 to DF (the ModRM byte in `imm`).
    X87(u8),
    /// NOP, PREFETCHh and the hint NOPs (`0F 18`–`1F`, whose operand is
    /// never touched).
    Nop,
    /// LEAVE.
    Leave,
    /// MOVQ mm, mm/m64 (`6F`), MOVQ mm/m64, mm (`7F`) or MOVNTQ m64, mm
    /// (`E7`).
    MovQ(u8),
    /// An encoding of one of these opcodes that raises #UD.
    Ud,
}

/// A decoded instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Decoded {
    pub(crate) kind: Kind,
    pub(crate) size: Size,
    pub(crate) reg: u8,
    pub(crate) rm: Form,
    pub(crate) imm: u32,
    pub(crate) p: Prefixes,
    /// The length in bytes, prefixes included.
    pub(crate) len: u8,
}

/// Cache entries.
const ENTRIES: usize = 1 << 14;

/// A cached instruction.
#[derive(Debug, Clone, Copy)]
struct Entry {
    phys: u32,
    /// The code segment's default size when it was decoded.
    code32: bool,
    bytes: [u8; 15],
    d: Decoded,
}

/// The cache: direct-mapped by physical address.
#[derive(Debug, Clone)]
pub(crate) struct ICache {
    entries: Box<[Option<Entry>]>,
}

impl ICache {
    pub(crate) fn new() -> Self {
        Self { entries: vec![None; ENTRIES].into_boxed_slice() }
    }
}

#[inline]
fn slot(phys: u32) -> usize {
    (phys ^ (phys >> 14)) as usize & (ENTRIES - 1)
}

impl Cpu {
    /// The cached instruction at EIP, if its bytes are still in RAM.
    #[inline]
    pub(crate) fn cached<B: Bus>(&mut self, bus: &mut B) -> Option<Decoded> {
        let off = self.eip.wrapping_sub(self.fetch.start);
        if off >= self.fetch.len {
            return None;
        }
        let phys = self.eip.wrapping_add(self.fetch.delta);
        let e = self.icache.entries[slot(phys)].as_ref()?;
        let len = usize::from(e.d.len);
        if e.phys != phys
            || e.code32 != self.segs[Seg::Cs as usize].big
            || ((self.fetch.len - off) as usize) < len
        {
            return None;
        }
        let code = bus.code(phys)?;
        (code.get(..len)? == &e.bytes[..len]).then_some(e.d)
    }

    /// Runs the cached instruction `d` at EIP.
    #[inline]
    pub(crate) fn run_cached<B: Bus>(&mut self, bus: &mut B, d: &Decoded) -> Result<()> {
        self.p = d.p;
        self.ilen = d.len;
        self.eip = self.eip.wrapping_add(u32::from(d.len));
        if !self.segs[Seg::Cs as usize].big {
            self.eip &= 0xFFFF;
        }
        self.run_decoded(bus, d)
    }

    /// Caches `d`, the instruction just decoded at the step's start, if it
    /// lies wholly in the fetch window and in RAM.
    pub(crate) fn remember<B: Bus>(&mut self, bus: &mut B, d: &Decoded) {
        let off = self.start_eip.wrapping_sub(self.fetch.start);
        let len = usize::from(d.len);
        if off >= self.fetch.len || ((self.fetch.len - off) as usize) < len {
            return;
        }
        let phys = self.start_eip.wrapping_add(self.fetch.delta);
        let Some(code) = bus.code(phys).and_then(|c| c.get(..len)) else { return };
        let mut bytes = [0; 15];
        bytes[..len].copy_from_slice(code);
        let code32 = self.segs[Seg::Cs as usize].big;
        self.icache.entries[slot(phys)] = Some(Entry { phys, code32, bytes, d: *d });
    }

    /// Decodes the rest of a one-byte (`two` false) or `0F` instruction
    /// whose prefixes and opcode `op` are fetched, if it is one the cache
    /// handles; `None` (nothing more fetched) otherwise.
    pub(crate) fn decode_op<B: Bus>(
        &mut self,
        bus: &mut B,
        two: bool,
        op: u8,
    ) -> Result<Option<Decoded>> {
        let os = self.osize();
        let byte_or = |op: u8| if op & 1 == 0 { Size::Byte } else { os };
        let mut d = Decoded {
            kind: Kind::Nop,
            size: os,
            reg: 0,
            rm: Form::Reg(0),
            imm: 0,
            p: self.p,
            len: 0,
        };
        if two {
            match op {
                0x40..=0x4F => {
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.kind = Kind::Cmov(op & 0xF);
                }
                0x80..=0x8F => {
                    d.imm = os.sext(self.fetch_imm(bus, os)?);
                    d.kind = Kind::Jcc(op & 0xF);
                }
                0x90..=0x9F => {
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.size = Size::Byte;
                    d.kind = Kind::Setcc(op & 0xF);
                }
                0xAF => {
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.kind = Kind::Imul2;
                }
                0x18..=0x1F => {
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.kind = Kind::Nop;
                }
                // MMX takes no 66, F2 or F3.
                0x6F | 0x7F | 0xE7 if !self.p.has66 && self.p.rep == Rep::None => {
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.kind = if op == 0xE7 && matches!(d.rm, Form::Reg(_)) {
                        Kind::Ud
                    } else {
                        Kind::MovQ(op)
                    };
                }
                0xB6 | 0xB7 | 0xBE | 0xBF => {
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    let from = if op & 1 == 0 { Size::Byte } else { Size::Word };
                    d.kind = Kind::Movx { from, signed: op >= 0xBE };
                }
                _ => return Ok(None),
            }
        } else {
            match op {
                0x00..=0x3F if op & 7 < 6 => {
                    let k = op >> 3;
                    d.size = byte_or(op);
                    match op & 7 {
                        0 | 1 => {
                            (d.reg, d.rm) = self.modrm_form(bus)?;
                            d.kind = Kind::AluRmReg(k);
                        }
                        2 | 3 => {
                            (d.reg, d.rm) = self.modrm_form(bus)?;
                            d.kind = Kind::AluRegRm(k);
                        }
                        _ => {
                            d.imm = self.fetch_imm(bus, d.size)?;
                            d.kind = Kind::AluRmImm(k);
                        }
                    }
                }
                0x40..=0x4F => {
                    d.rm = Form::Reg(op & 7);
                    d.kind = if op < 0x48 { Kind::Inc } else { Kind::Dec };
                }
                0x50..=0x57 => {
                    d.rm = Form::Reg(op & 7);
                    d.kind = Kind::Push;
                }
                0x58..=0x5F => {
                    d.reg = op & 7;
                    d.kind = Kind::Pop;
                }
                0x68 | 0x6A => {
                    d.imm =
                        if op == 0x68 { self.fetch_imm(bus, os)? } else { self.fetch_simm8(bus)? };
                    d.kind = Kind::PushImm;
                }
                0x69 | 0x6B => {
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.imm =
                        if op == 0x69 { self.fetch_imm(bus, os)? } else { self.fetch_simm8(bus)? };
                    d.kind = Kind::Imul3;
                }
                0x70..=0x7F => {
                    d.imm = self.fetch_simm8(bus)?;
                    d.kind = Kind::Jcc(op & 0xF);
                }
                0x80..=0x83 => {
                    d.size = byte_or(op);
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.imm = if op == 0x83 {
                        self.fetch_simm8(bus)?
                    } else {
                        self.fetch_imm(bus, d.size)?
                    };
                    d.kind = Kind::AluRmImm(d.reg);
                }
                0x84 | 0x85 => {
                    d.size = byte_or(op);
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.kind = Kind::TestRmReg;
                }
                0x88..=0x8B => {
                    d.size = byte_or(op);
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.kind = if op & 2 == 0 { Kind::MovRmReg } else { Kind::MovRegRm };
                }
                0x8D => {
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.kind = if matches!(d.rm, Form::Mem(_)) { Kind::Lea } else { Kind::Ud };
                }
                0x90 => d.kind = Kind::Nop,
                0xA0..=0xA3 => {
                    d.size = byte_or(op);
                    let offset = if self.p.addr32 {
                        self.fetch32(bus)?
                    } else {
                        u32::from(self.fetch16(bus)?)
                    };
                    d.rm = Form::Mem(Mem {
                        seg: self.p.seg.unwrap_or(Seg::Ds),
                        base: NO_REG,
                        index: NO_REG,
                        scale: 0,
                        disp: offset,
                        addr32: self.p.addr32,
                    });
                    d.kind = if op & 2 == 0 { Kind::MovRegRm } else { Kind::MovRmReg };
                }
                0xA8 | 0xA9 => {
                    d.size = byte_or(op);
                    d.imm = self.fetch_imm(bus, d.size)?;
                    d.kind = Kind::TestRmImm;
                }
                0xB0..=0xBF => {
                    d.size = if op < 0xB8 { Size::Byte } else { os };
                    d.rm = Form::Reg(op & 7);
                    d.imm = self.fetch_imm(bus, d.size)?;
                    d.kind = Kind::MovRmImm;
                }
                0xC0 | 0xC1 | 0xD0..=0xD3 => {
                    d.size = byte_or(op);
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.kind = Kind::Shift;
                    match op {
                        0xC0 | 0xC1 => d.imm = u32::from(self.fetch8(bus)?),
                        0xD0 | 0xD1 => d.imm = 1,
                        _ => d.kind = Kind::ShiftCl,
                    }
                }
                0xD8..=0xDF => {
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.imm = u32::from(self.last_modrm);
                    d.kind = Kind::X87(op);
                }
                0xC9 => d.kind = Kind::Leave,
                0xC2 | 0xC3 => {
                    if op == 0xC2 {
                        d.imm = u32::from(self.fetch16(bus)?);
                    }
                    d.kind = Kind::Ret;
                }
                0xC6 | 0xC7 => {
                    d.size = byte_or(op);
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    if d.reg == 0 {
                        d.imm = self.fetch_imm(bus, d.size)?;
                        d.kind = Kind::MovRmImm;
                    } else {
                        d.kind = Kind::Ud;
                    }
                }
                0xE8 | 0xE9 => {
                    d.imm = os.sext(self.fetch_imm(bus, os)?);
                    d.kind = if op == 0xE8 { Kind::Call } else { Kind::Jmp };
                }
                0xEB => {
                    d.imm = self.fetch_simm8(bus)?;
                    d.kind = Kind::Jmp;
                }
                0xF6 | 0xF7 => {
                    d.size = byte_or(op);
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    if d.reg <= 1 {
                        d.imm = self.fetch_imm(bus, d.size)?;
                    }
                    d.kind = Kind::Group3;
                }
                0xFE => {
                    d.size = Size::Byte;
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.kind = match d.reg {
                        0 => Kind::Inc,
                        1 => Kind::Dec,
                        _ => Kind::Ud,
                    };
                }
                0xFF => {
                    // The far forms (3, 5) stay with the opcode map.
                    let r = (self.peek8(bus)? >> 3) & 7;
                    if r == 3 || r == 5 {
                        return Ok(None);
                    }
                    (d.reg, d.rm) = self.modrm_form(bus)?;
                    d.kind = match d.reg {
                        0 => Kind::Inc,
                        1 => Kind::Dec,
                        2 => Kind::CallRm,
                        4 => Kind::JmpRm,
                        6 => Kind::Push,
                        _ => Kind::Ud,
                    };
                }
                _ => return Ok(None),
            }
        }
        d.len = self.ilen;
        Ok(Some(d))
    }

    /// Runs a decoded instruction (EIP already past it, `self.p` its
    /// prefixes). Register writes come after the last access that can
    /// fault, as in the opcode maps.
    pub(crate) fn run_decoded<B: Bus>(&mut self, bus: &mut B, d: &Decoded) -> Result<()> {
        let size = d.size;
        let rm = self.operand(d.rm);
        match d.kind {
            Kind::AluRmReg(k) => {
                let a = self.read_op(bus, size, rm)?;
                let r = self.alu(k, size, a, self.get(size, d.reg));
                if k != 7 {
                    self.write_op(bus, size, rm, r)?;
                }
            }
            Kind::AluRegRm(k) => {
                let b = self.read_op(bus, size, rm)?;
                let r = self.alu(k, size, self.get(size, d.reg), b);
                if k != 7 {
                    self.set(size, d.reg, r);
                }
            }
            Kind::AluRmImm(k) => {
                let a = self.read_op(bus, size, rm)?;
                let r = self.alu(k, size, a, d.imm);
                if k != 7 {
                    self.write_op(bus, size, rm, r)?;
                }
            }
            Kind::TestRmReg => {
                let a = self.read_op(bus, size, rm)?;
                self.logic(size, a & self.get(size, d.reg));
            }
            Kind::TestRmImm => {
                let a = self.read_op(bus, size, rm)?;
                self.logic(size, a & d.imm);
            }
            Kind::MovRmReg => self.write_op(bus, size, rm, self.get(size, d.reg))?,
            Kind::MovRegRm => {
                let v = self.read_op(bus, size, rm)?;
                self.set(size, d.reg, v);
            }
            Kind::MovRmImm => self.write_op(bus, size, rm, d.imm)?,
            Kind::Lea => {
                if let Form::Mem(m) = &d.rm {
                    self.set(size, d.reg, self.effective(m));
                }
            }
            Kind::Inc | Kind::Dec => {
                let a = self.read_op(bus, size, rm)?;
                let r = if d.kind == Kind::Inc { self.inc(size, a) } else { self.dec(size, a) };
                self.write_op(bus, size, rm, r)?;
            }
            Kind::Push => {
                let v = self.read_op(bus, size, rm)?;
                self.push(bus, size, v)?;
            }
            Kind::PushImm => self.push(bus, size, d.imm)?,
            Kind::Pop => {
                let v = self.pop(bus, size)?;
                self.set(size, d.reg, v);
            }
            Kind::Leave => {
                let bp = self.regs[reg::EBP];
                let sp = if self.segs[Seg::Ss as usize].big { bp } else { bp & 0xFFFF };
                let v = self.read(bus, Seg::Ss, sp, size)?;
                self.set_sp(sp.wrapping_add(size.bytes()));
                self.set(size, reg::EBP as u8, v);
            }
            Kind::Jcc(cc) => {
                if self.flags.cond(cc) {
                    self.jump_relative(d.imm)?;
                }
            }
            Kind::Jmp => self.jump_relative(d.imm)?,
            Kind::Call => {
                let ret = self.eip;
                self.jump(ret.wrapping_add(d.imm))?;
                self.push(bus, size, ret)?;
            }
            Kind::Ret => {
                let target = self.peek_stack(bus, 0, size)?;
                self.jump(target)?;
                self.set_sp(self.sp().wrapping_add(size.bytes()).wrapping_add(d.imm));
            }
            Kind::CallRm => {
                let target = self.read_op(bus, size, rm)?;
                let ret = self.eip;
                self.jump(target)?;
                self.push(bus, size, ret)?;
            }
            Kind::JmpRm => {
                let target = self.read_op(bus, size, rm)?;
                self.jump(target)?;
            }
            Kind::Movx { from, signed } => {
                let v = self.read_op(bus, from, rm)?;
                self.set(size, d.reg, if signed { from.sext(v) } else { v });
            }
            Kind::Setcc(cc) => {
                let v = u32::from(self.flags.cond(cc));
                self.write_op(bus, Size::Byte, rm, v)?;
            }
            Kind::Cmov(cc) => {
                // The source is read whether or not the move happens.
                let v = self.read_op(bus, size, rm)?;
                if self.flags.cond(cc) {
                    self.set(size, d.reg, v);
                }
            }
            Kind::Shift | Kind::ShiftCl => {
                let count = if d.kind == Kind::ShiftCl { self.regs[reg::ECX] } else { d.imm } & 31;
                let a = self.read_op(bus, size, rm)?;
                if let Some(r) = self.shift(d.reg, size, a, count) {
                    self.write_op(bus, size, rm, r)?;
                }
            }
            Kind::Group3 => {
                let a = self.read_op(bus, size, rm)?;
                match d.reg {
                    0 | 1 => {
                        self.logic(size, a & d.imm);
                    }
                    2 => self.write_op(bus, size, rm, !a & size.mask())?,
                    3 => {
                        let r = self.neg(size, a);
                        self.write_op(bus, size, rm, r)?;
                    }
                    4 => self.mul(size, a),
                    5 => self.imul1(size, a),
                    6 => self.div(size, a)?,
                    _ => self.idiv(size, a)?,
                }
            }
            Kind::Imul2 => {
                let b = self.read_op(bus, size, rm)?;
                let r = self.imul(size, self.get(size, d.reg), b);
                self.set(size, d.reg, r);
            }
            Kind::Imul3 => {
                let a = self.read_op(bus, size, rm)?;
                let r = self.imul(size, a, d.imm);
                self.set(size, d.reg, r);
            }
            Kind::X87(op) => {
                self.fpu_available()?;
                self.x87_decoded(bus, op, d.reg, rm, d.imm as u8)?;
            }
            Kind::MovQ(op) => {
                self.mmx_available()?;
                self.mmx_move(bus, op, crate::decode::ModRm { reg: d.reg, op: rm })?;
            }
            Kind::Nop => {}
            Kind::Ud => return ud(),
        }
        Ok(())
    }
}
