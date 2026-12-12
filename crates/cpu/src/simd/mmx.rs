//! MMX, and the SSE integer instructions on MMX registers (PSHUFW,
//! PINSRW, PEXTRW, PMOVMSKB, PMINUB/PMAXUB, PMINSW/PMAXSW, PAVGB/PAVGW,
//! PMULHUW, PSADBW, MOVNTQ, MASKMOVQ).
//!
//! Reference: Intel SDM volume 2, each instruction.

use crate::cpu::reg;
use crate::decode::{ModRm, Operand, Size};
use crate::error::{Result, ud};
use crate::segment::Seg;
use crate::{Bus, Cpu};

/// Applies `f` to each byte lane.
fn lanes8(a: u64, b: u64, f: impl Fn(u8, u8) -> u8) -> u64 {
    let (a, b) = (a.to_le_bytes(), b.to_le_bytes());
    u64::from_le_bytes(std::array::from_fn(|i| f(a[i], b[i])))
}

/// Applies `f` to each 16-bit lane.
fn lanes16(a: u64, b: u64, f: impl Fn(u16, u16) -> u16) -> u64 {
    (0..4).fold(0, |r, i| {
        let s = 16 * i;
        r | (u64::from(f((a >> s) as u16, (b >> s) as u16)) << s)
    })
}

/// Applies `f` to each 32-bit lane.
fn lanes32(a: u64, b: u64, f: impl Fn(u32, u32) -> u32) -> u64 {
    (0..2).fold(0, |r, i| {
        let s = 32 * i;
        r | (u64::from(f((a >> s) as u32, (b >> s) as u32)) << s)
    })
}

/// All ones when `c`.
fn mask<T: From<u8> + std::ops::Not<Output = T>>(c: bool) -> T {
    if c { !T::from(0) } else { T::from(0) }
}

/// Interleaves the lanes of the low (`high` false) or high halves.
fn unpack(a: u64, b: u64, bits: u32, high: bool) -> u64 {
    let n = 32 / bits;
    let lane = |v: u64, i: u32| (v >> (bits * i)) & ((1u64 << bits) - 1);
    let base = if high { n } else { 0 };
    (0..n).fold(0, |r, i| {
        r | (lane(a, base + i) << (2 * bits * i)) | (lane(b, base + i) << (2 * bits * i + bits))
    })
}

/// A shift of each lane by a 64-bit count (logical, or arithmetic right).
fn shift(a: u64, count: u64, bits: u32, kind: Shift) -> u64 {
    let over = count >= u64::from(bits);
    let c = count.min(u64::from(bits - 1)) as u32;
    let f = |x: u64| -> u64 {
        let m = u64::MAX >> (64 - bits);
        match kind {
            Shift::Left if over => 0,
            Shift::Right if over => 0,
            Shift::Left => (x << c) & m,
            Shift::Right => x >> c,
            Shift::Arith => {
                let s = ((x << (64 - bits)) as i64) >> (64 - bits);
                let c = if over { bits - 1 } else { c };
                ((s >> c) as u64) & m
            }
        }
    };
    if bits == 64 {
        return f(a);
    }
    (0..64 / bits).fold(0, |r, i| {
        let s = bits * i;
        r | (f((a >> s) & ((1u64 << bits) - 1)) << s)
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shift {
    Left,
    Right,
    Arith,
}

fn sat_i8(v: i16) -> u8 {
    v.clamp(-128, 127) as i8 as u8
}

fn sat_u8(v: i16) -> u8 {
    v.clamp(0, 255) as u8
}

fn sat_i16(v: i32) -> u16 {
    v.clamp(-32768, 32767) as i16 as u16
}

/// `dest = dest op src` for the binary MMX operations; `None` for opcodes
/// that are not one (or are SSE2).
fn binary(op: u8, a: u64, b: u64) -> Option<u64> {
    let w = |v: u64, i: u32| (v >> (16 * i)) as u16 as i16;
    let d = |v: u64, i: u32| (v >> (32 * i)) as u32 as i32;
    Some(match op {
        0x60 => unpack(a, b, 8, false),
        0x61 => unpack(a, b, 16, false),
        0x62 => unpack(a, b, 32, false),
        0x68 => unpack(a, b, 8, true),
        0x69 => unpack(a, b, 16, true),
        0x6A => unpack(a, b, 32, true),
        0x63 | 0x67 => {
            let sat = if op == 0x63 { sat_i8 } else { sat_u8 };
            let bytes: [u8; 8] =
                std::array::from_fn(|i| sat(w(if i < 4 { a } else { b }, i as u32 % 4)));
            u64::from_le_bytes(bytes)
        }
        0x6B => (0..4).fold(0, |r, i| {
            let v = d(if i < 2 { a } else { b }, i % 2);
            r | (u64::from(sat_i16(v)) << (16 * i))
        }),
        0x64 => lanes8(a, b, |x, y| mask((x as i8) > (y as i8))),
        0x65 => lanes16(a, b, |x, y| mask((x as i16) > (y as i16))),
        0x66 => lanes32(a, b, |x, y| mask((x as i32) > (y as i32))),
        0x74 => lanes8(a, b, |x, y| mask(x == y)),
        0x75 => lanes16(a, b, |x, y| mask(x == y)),
        0x76 => lanes32(a, b, |x, y| mask(x == y)),
        0xD1 => shift(a, b, 16, Shift::Right),
        0xD2 => shift(a, b, 32, Shift::Right),
        0xD3 => shift(a, b, 64, Shift::Right),
        0xE1 => shift(a, b, 16, Shift::Arith),
        0xE2 => shift(a, b, 32, Shift::Arith),
        0xF1 => shift(a, b, 16, Shift::Left),
        0xF2 => shift(a, b, 32, Shift::Left),
        0xF3 => shift(a, b, 64, Shift::Left),
        0xD5 => lanes16(a, b, u16::wrapping_mul),
        0xE5 => lanes16(a, b, |x, y| ((i32::from(x as i16) * i32::from(y as i16)) >> 16) as u16),
        0xE4 => lanes16(a, b, |x, y| ((u32::from(x) * u32::from(y)) >> 16) as u16),
        0xF5 => (0..2).fold(0, |r, i| {
            let p = |k: u32| i32::from(w(a, k)) * i32::from(w(b, k));
            r | (u64::from(p(2 * i).wrapping_add(p(2 * i + 1)) as u32) << (32 * i))
        }),
        0xD8 => lanes8(a, b, u8::saturating_sub),
        0xD9 => lanes16(a, b, u16::saturating_sub),
        0xDC => lanes8(a, b, u8::saturating_add),
        0xDD => lanes16(a, b, u16::saturating_add),
        0xE8 => lanes8(a, b, |x, y| (x as i8).saturating_sub(y as i8) as u8),
        0xE9 => lanes16(a, b, |x, y| (x as i16).saturating_sub(y as i16) as u16),
        0xEC => lanes8(a, b, |x, y| (x as i8).saturating_add(y as i8) as u8),
        0xED => lanes16(a, b, |x, y| (x as i16).saturating_add(y as i16) as u16),
        0xF8 => lanes8(a, b, u8::wrapping_sub),
        0xF9 => lanes16(a, b, u16::wrapping_sub),
        0xFA => lanes32(a, b, u32::wrapping_sub),
        0xFC => lanes8(a, b, u8::wrapping_add),
        0xFD => lanes16(a, b, u16::wrapping_add),
        0xFE => lanes32(a, b, u32::wrapping_add),
        0xDB => a & b,
        0xDF => !a & b,
        0xEB => a | b,
        0xEF => a ^ b,
        0xDA => lanes8(a, b, u8::min),
        0xDE => lanes8(a, b, u8::max),
        0xEA => lanes16(a, b, |x, y| (x as i16).min(y as i16) as u16),
        0xEE => lanes16(a, b, |x, y| (x as i16).max(y as i16) as u16),
        0xE0 => lanes8(a, b, |x, y| ((u16::from(x) + u16::from(y) + 1) >> 1) as u8),
        0xE3 => lanes16(a, b, |x, y| ((u32::from(x) + u32::from(y) + 1) >> 1) as u16),
        0xF6 => {
            let (x, y) = (a.to_le_bytes(), b.to_le_bytes());
            (0..8).map(|i| u64::from(x[i].abs_diff(y[i]))).sum()
        }
        _ => return None,
    })
}

impl Cpu {
    /// MOVQ (`6F`, `7F`) and MOVNTQ (`E7`). Availability has been checked.
    pub(crate) fn mmx_move<B: Bus>(&mut self, bus: &mut B, op: u8, m: ModRm) -> Result<()> {
        if op == 0x6F {
            let v = self.mm_source(bus, m)?;
            self.fpu.mmx_enter();
            self.fpu.set_mm(m.reg, v);
            return Ok(());
        }
        let v = self.fpu.mm(m.reg);
        match m.op {
            Operand::Reg(r) if op == 0x7F => self.fpu.set_mm(r, v),
            Operand::Mem(seg, off) => self.write_mem64(bus, seg, off, v)?,
            Operand::Reg(_) => return ud(),
        }
        self.fpu.mmx_enter();
        Ok(())
    }

    /// The MMX opcodes. Availability has been checked.
    pub(super) fn mmx<B: Bus>(&mut self, bus: &mut B, op: u8) -> Result<()> {
        if op == 0x77 {
            self.fpu.emms();
            return Ok(());
        }
        let m = self.modrm(bus)?;
        match op {
            0x6E => {
                let v = self.read_op(bus, Size::Dword, m.op)?;
                self.fpu.mmx_enter();
                self.fpu.set_mm(m.reg, u64::from(v));
            }
            0x7E => {
                let v = self.fpu.mm(m.reg) as u32;
                self.write_op(bus, Size::Dword, m.op, v)?;
                self.fpu.mmx_enter();
            }
            0x6F | 0x7F | 0xE7 => self.mmx_move(bus, op, m)?,
            0x70 => {
                let src = self.mm_source(bus, m)?;
                let imm = u32::from(self.fetch8(bus)?);
                let v = (0..4).fold(0, |r, i| {
                    let pick = (imm >> (2 * i)) & 3;
                    r | (((src >> (16 * pick)) & 0xFFFF) << (16 * i))
                });
                self.fpu.mmx_enter();
                self.fpu.set_mm(m.reg, v);
            }
            0x71..=0x73 => {
                let Operand::Reg(r) = m.op else { return ud() };
                let count = u64::from(self.fetch8(bus)?);
                let bits = match op {
                    0x71 => 16,
                    0x72 => 32,
                    _ => 64,
                };
                let kind = match m.reg {
                    2 => Shift::Right,
                    4 if bits != 64 => Shift::Arith,
                    6 => Shift::Left,
                    _ => return ud(),
                };
                self.fpu.mmx_enter();
                let v = shift(self.fpu.mm(r), count, bits, kind);
                self.fpu.set_mm(r, v);
            }
            0xC4 => {
                let v = match m.op {
                    Operand::Reg(r) => self.get(Size::Word, r),
                    Operand::Mem(seg, off) => self.read(bus, seg, off, Size::Word)?,
                };
                let lane = 16 * u32::from(self.fetch8(bus)? & 3);
                self.fpu.mmx_enter();
                let old = self.fpu.mm(m.reg);
                self.fpu.set_mm(m.reg, (old & !(0xFFFF << lane)) | (u64::from(v) << lane));
            }
            0xC5 => {
                let Operand::Reg(r) = m.op else { return ud() };
                let lane = 16 * u32::from(self.fetch8(bus)? & 3);
                self.fpu.mmx_enter();
                let v = (self.fpu.mm(r) >> lane) as u32 & 0xFFFF;
                self.set(Size::Dword, m.reg, v);
            }
            0xD7 => {
                let Operand::Reg(r) = m.op else { return ud() };
                self.fpu.mmx_enter();
                let bytes = self.fpu.mm(r).to_le_bytes();
                let v = (0..8).fold(0, |a, i| a | (u32::from(bytes[i] >> 7) << i));
                self.set(Size::Dword, m.reg, v);
            }
            0xF7 => {
                let Operand::Reg(r) = m.op else { return ud() };
                let (data, select) =
                    (self.fpu.mm(m.reg).to_le_bytes(), self.fpu.mm(r).to_le_bytes());
                let seg = self.p.seg.unwrap_or(Seg::Ds);
                let base = self.regs[reg::EDI] & self.addr_mask();
                for i in 0..8 {
                    if select[i] & 0x80 != 0 {
                        let at = base.wrapping_add(i as u32) & self.addr_mask();
                        self.write(bus, seg, at, Size::Byte, u32::from(data[i]))?;
                    }
                }
                self.fpu.mmx_enter();
            }
            _ => {
                let src = self.mm_source(bus, m)?;
                let Some(v) = binary(op, self.fpu.mm(m.reg), src) else { return ud() };
                self.fpu.mmx_enter();
                self.fpu.set_mm(m.reg, v);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Shift, binary, shift, unpack};

    #[test]
    fn unpacks_interleave() {
        assert_eq!(
            unpack(0x0706_0504_0302_0100, 0x1716_1514_1312_1110, 8, false),
            0x1303_1202_1101_1000
        );
        assert_eq!(
            unpack(0x0706_0504_0302_0100, 0x1716_1514_1312_1110, 32, true),
            0x1716_1514_0706_0504
        );
    }

    #[test]
    fn shifts_past_the_lane_width() {
        assert_eq!(shift(0x8000_0001_8000_0001, 33, 32, Shift::Left), 0);
        assert_eq!(shift(0x8000_0000_0000_0001, 40, 32, Shift::Arith), 0xFFFF_FFFF_0000_0000);
        assert_eq!(shift(1, 63, 64, Shift::Left), 1 << 63);
    }

    #[test]
    fn saturating_packs() {
        // Words 300, -300, 5, -5 → signed bytes 127, -128, 5, -5.
        let a = 0xFFFB_0005_FED4_012C;
        assert_eq!(binary(0x63, a, 0).unwrap() & 0xFFFF_FFFF, 0xFB05_807F);
        assert_eq!(binary(0x67, a, 0).unwrap() & 0xFFFF_FFFF, 0x0005_00FF);
    }

    #[test]
    fn pmaddwd_and_psadbw() {
        assert_eq!(
            binary(0xF5, 0x0004_0003_0002_0001, 0x0001_0001_0003_0002).unwrap(),
            0x7_0000_0008
        );
        assert_eq!(binary(0xF6, 0x0102_0304_0506_0708, 0x0807_0605_0403_0201).unwrap(), 32);
    }
}
