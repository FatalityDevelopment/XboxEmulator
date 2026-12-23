//! SSE: packed and scalar single precision, moves, shuffles, compares and
//! conversions.
//!
//! Reference: Intel SDM volume 2, each instruction; volume 1 section 11.5
//! for the SIMD floating-point exceptions.

use super::mxcsr::{DE, FZ, IE, MASK_SHIFT, OE, PE, UE, ZE};
use crate::decode::{ModRm, Operand, Rep, Size};
use crate::error::{Result, ud};
use crate::flags::eflags;
use crate::{Bus, Cpu};

/// The QNaN that masked invalid operations return.
const QNAN: f32 = f32::from_bits(0xFFC0_0000);

fn split(v: u128) -> [f32; 4] {
    std::array::from_fn(|i| f32::from_bits((v >> (32 * i)) as u32))
}

fn join(l: [f32; 4]) -> u128 {
    l.iter().enumerate().fold(0, |r, (i, f)| r | (u128::from(f.to_bits()) << (32 * i)))
}

fn is_snan(f: f32) -> bool {
    f.is_nan() && f.to_bits() & 0x0040_0000 == 0
}

fn quiet(f: f32) -> f32 {
    f32::from_bits(f.to_bits() | 0x0040_0000)
}

/// The arithmetic operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Add,
    Mul,
    Sub,
    Min,
    Div,
    Max,
    Sqrt,
    Rsqrt,
    Rcp,
}

impl Op {
    fn from_opcode(op: u8) -> Option<Self> {
        Some(match op {
            0x51 => Self::Sqrt,
            0x52 => Self::Rsqrt,
            0x53 => Self::Rcp,
            0x58 => Self::Add,
            0x59 => Self::Mul,
            0x5C => Self::Sub,
            0x5D => Self::Min,
            0x5E => Self::Div,
            0x5F => Self::Max,
            _ => return None,
        })
    }
}

/// One lane of an arithmetic operation, accumulating MXCSR flags.
fn lane(op: Op, a: f32, b: f32, csr: u32, flags: &mut u32) -> f32 {
    let unary = matches!(op, Op::Sqrt | Op::Rsqrt | Op::Rcp);
    let (x, y) = if unary { (b, b) } else { (a, b) };
    if matches!(op, Op::Min | Op::Max) {
        if x.is_nan() || y.is_nan() {
            *flags |= IE;
            return y;
        }
        if x.is_subnormal() || y.is_subnormal() {
            *flags |= DE;
        }
        let take_x = if op == Op::Min { x < y } else { x > y };
        return if take_x { x } else { y };
    }
    if x.is_nan() || y.is_nan() {
        if (!unary && is_snan(x)) || is_snan(y) {
            *flags |= IE;
        }
        return quiet(if !unary && x.is_nan() { x } else { y });
    }
    if x.is_subnormal() || y.is_subnormal() {
        *flags |= DE;
    }
    let (r, wide) = match op {
        Op::Add => (x + y, f64::from(x) + f64::from(y)),
        Op::Sub => (x - y, f64::from(x) - f64::from(y)),
        Op::Mul => (x * y, f64::from(x) * f64::from(y)),
        Op::Div => {
            if y == 0.0 && x != 0.0 && x.is_finite() {
                *flags |= ZE;
            }
            (x / y, f64::from(x) / f64::from(y))
        }
        Op::Sqrt => (y.sqrt(), f64::from(y).sqrt()),
        // Exact where the hardware approximates to 12 bits; no flags but
        // for a zero divisor.
        Op::Rcp => return 1.0 / y,
        Op::Rsqrt => return 1.0 / y.sqrt(),
        Op::Min | Op::Max => unreachable!("handled above"),
    };
    if r.is_nan() {
        *flags |= IE;
        return QNAN;
    }
    if r.is_infinite() && wide.is_finite() {
        *flags |= OE | PE;
    } else if wide != 0.0 && wide.abs() < f64::from(f32::MIN_POSITIVE) {
        let inexact = f64::from(r) != wide;
        if inexact {
            *flags |= UE | PE;
        }
        // Flush to zero only applies with underflow masked.
        if csr & FZ != 0 && csr & (UE << MASK_SHIFT) != 0 {
            *flags |= UE | PE;
            return if r.is_sign_negative() { -0.0 } else { 0.0 };
        }
    } else if r.is_finite() && f64::from(r) != wide {
        *flags |= PE;
    }
    r
}

/// Rounds to i32 with the MXCSR rounding (or truncation): the integer
/// indefinite and IE for NaN or out of range, PE when inexact.
fn to_i32(f: f32, csr: u32, truncate: bool, flags: &mut u32) -> u32 {
    let r = if truncate {
        f.trunc()
    } else {
        match (csr >> 13) & 3 {
            0 => f.round_ties_even(),
            1 => f.floor(),
            2 => f.ceil(),
            _ => f.trunc(),
        }
    };
    if f.is_nan() || !(-2_147_483_648.0..2_147_483_648.0).contains(&r) {
        *flags |= IE;
        return 0x8000_0000;
    }
    if r != f {
        *flags |= PE;
    }
    r as i32 as u32
}

/// CMPPS/CMPSS predicate `p` (0–7): the result, and whether a QNaN
/// operand is invalid for it.
fn compare(p: u8, a: f32, b: f32, flags: &mut u32) -> bool {
    let unordered = a.is_nan() || b.is_nan();
    let signals_on_qnan = matches!(p & 3, 1 | 2);
    if (unordered && signals_on_qnan) || is_snan(a) || is_snan(b) {
        *flags |= IE;
    }
    match p & 7 {
        0 => a == b,
        1 => a < b,
        2 => a <= b,
        3 => unordered,
        4 => a != b,
        5 => a >= b || unordered,
        6 => a > b || unordered,
        _ => !unordered,
    }
}

impl Cpu {
    /// The SSE opcodes. Availability has been checked.
    pub(super) fn sse<B: Bus>(&mut self, bus: &mut B, op: u8) -> Result<()> {
        let scalar = self.p.rep == Rep::Repe;
        if scalar
            && !matches!(op, 0x10 | 0x11 | 0x2A | 0x2C | 0x2D | 0x51..=0x53 | 0x58 | 0x59 | 0x5C..=0x5F | 0xC2)
        {
            return ud();
        }
        let m = self.modrm(bus)?;
        let d = usize::from(m.reg);
        match op {
            0x10 | 0x28 => {
                let v = match (scalar, m.op) {
                    (true, Operand::Mem(seg, off)) => {
                        u128::from(self.read(bus, seg, off, Size::Dword)?)
                    }
                    (true, Operand::Reg(r)) => {
                        (self.sse.xmm[d] & !0xFFFF_FFFF)
                            | (self.sse.xmm[usize::from(r)] & 0xFFFF_FFFF)
                    }
                    (false, _) => self.xmm_source(bus, m, op == 0x28)?,
                };
                self.sse.xmm[d] = v;
            }
            0x11 | 0x29 | 0x2B => {
                let v = self.sse.xmm[d];
                match (scalar, m.op) {
                    (true, Operand::Mem(seg, off)) => {
                        self.write(bus, seg, off, Size::Dword, v as u32)?;
                    }
                    (true, Operand::Reg(r)) => {
                        let r = usize::from(r);
                        self.sse.xmm[r] = (self.sse.xmm[r] & !0xFFFF_FFFF) | (v & 0xFFFF_FFFF);
                    }
                    (false, Operand::Mem(seg, off)) => {
                        self.write_u128(bus, seg, off, v, op != 0x11)?;
                    }
                    (false, Operand::Reg(_)) if op == 0x2B => return ud(),
                    (false, Operand::Reg(r)) => self.sse.xmm[usize::from(r)] = v,
                }
            }
            0x12 | 0x16 => {
                // Memory: MOVLPS / MOVHPS loads; register: MOVHLPS / MOVLHPS.
                let half = match m.op {
                    Operand::Mem(seg, off) => u128::from(self.read_u64(bus, seg, off)?),
                    Operand::Reg(r) => {
                        let s = self.sse.xmm[usize::from(r)];
                        if op == 0x12 { s >> 64 } else { s & u128::from(u64::MAX) }
                    }
                };
                let x = &mut self.sse.xmm[d];
                *x = if op == 0x12 {
                    (*x & !u128::from(u64::MAX)) | half
                } else {
                    (*x & u128::from(u64::MAX)) | (half << 64)
                };
            }
            0x13 | 0x17 => {
                let Operand::Mem(seg, off) = m.op else { return ud() };
                let v = self.sse.xmm[d];
                let half = if op == 0x13 { v as u64 } else { (v >> 64) as u64 };
                self.write_mem64(bus, seg, off, half)?;
            }
            0x14 | 0x15 => {
                let (a, b) = (split(self.sse.xmm[d]), split(self.xmm_source(bus, m, true)?));
                let base = if op == 0x14 { 0 } else { 2 };
                self.sse.xmm[d] = join([a[base], b[base], a[base + 1], b[base + 1]]);
            }
            0x2A => {
                let mut flags = 0;
                if scalar {
                    let v = self.read_op(bus, Size::Dword, m.op)? as i32;
                    let f = v as f32;
                    if f64::from(f) != f64::from(v) {
                        flags |= PE;
                    }
                    self.simd_exceptions(flags)?;
                    self.sse.xmm[d] = (self.sse.xmm[d] & !0xFFFF_FFFF) | u128::from(f.to_bits());
                } else {
                    let v = self.mm_source(bus, m)?;
                    let l: [f32; 2] = std::array::from_fn(|i| {
                        let n = (v >> (32 * i)) as u32 as i32;
                        let f = n as f32;
                        if f64::from(f) != f64::from(n) {
                            flags |= PE;
                        }
                        f
                    });
                    self.simd_exceptions(flags)?;
                    self.fpu.mmx_enter();
                    let low = u128::from(l[0].to_bits()) | (u128::from(l[1].to_bits()) << 32);
                    self.sse.xmm[d] = (self.sse.xmm[d] & !u128::from(u64::MAX)) | low;
                }
            }
            0x2C | 0x2D => {
                let truncate = op == 0x2C;
                let mut flags = 0;
                let csr = self.sse.mxcsr;
                if scalar {
                    let src = match m.op {
                        Operand::Reg(r) => self.sse.xmm[usize::from(r)] as u32,
                        Operand::Mem(seg, off) => self.read(bus, seg, off, Size::Dword)?,
                    };
                    let v = to_i32(f32::from_bits(src), csr, truncate, &mut flags);
                    self.simd_exceptions(flags)?;
                    self.set(Size::Dword, m.reg, v);
                } else {
                    let src = match m.op {
                        Operand::Reg(r) => self.sse.xmm[usize::from(r)] as u64,
                        Operand::Mem(seg, off) => self.read_u64(bus, seg, off)?,
                    };
                    let lo = to_i32(f32::from_bits(src as u32), csr, truncate, &mut flags);
                    let hi = to_i32(f32::from_bits((src >> 32) as u32), csr, truncate, &mut flags);
                    self.simd_exceptions(flags)?;
                    self.fpu.mmx_enter();
                    self.fpu.set_mm(m.reg, u64::from(lo) | (u64::from(hi) << 32));
                }
            }
            0x2E | 0x2F => {
                let a = f32::from_bits(self.sse.xmm[d] as u32);
                let b = f32::from_bits(match m.op {
                    Operand::Reg(r) => self.sse.xmm[usize::from(r)] as u32,
                    Operand::Mem(seg, off) => self.read(bus, seg, off, Size::Dword)?,
                });
                let unordered = a.is_nan() || b.is_nan();
                let mut flags = 0;
                if (op == 0x2F && unordered) || is_snan(a) || is_snan(b) {
                    flags |= IE;
                }
                if a.is_subnormal() || b.is_subnormal() {
                    flags |= DE;
                }
                self.simd_exceptions(flags)?;
                let bits = if unordered {
                    eflags::ZF | eflags::PF | eflags::CF
                } else if a < b {
                    eflags::CF
                } else if a == b {
                    eflags::ZF
                } else {
                    0
                };
                self.flags.set_arith(bits);
            }
            0x50 => {
                let Operand::Reg(r) = m.op else { return ud() };
                let v = self.sse.xmm[usize::from(r)];
                let mask = (0..4).fold(0, |a, i| a | ((((v >> (32 * i + 31)) & 1) as u32) << i));
                self.set(Size::Dword, m.reg, mask);
            }
            0x54..=0x57 => {
                let (a, b) = (self.sse.xmm[d], self.xmm_source(bus, m, true)?);
                self.sse.xmm[d] = match op {
                    0x54 => a & b,
                    0x55 => !a & b,
                    0x56 => a | b,
                    _ => a ^ b,
                };
            }
            0xC2 => {
                let (a, b, lanes) = self.operands(bus, m, scalar)?;
                let p = self.fetch8(bus)?;
                if p > 7 {
                    return ud();
                }
                let mut flags = 0;
                let r: [f32; 4] = std::array::from_fn(|i| {
                    if i < lanes {
                        f32::from_bits(if compare(p, a[i], b[i], &mut flags) {
                            u32::MAX
                        } else {
                            0
                        })
                    } else {
                        a[i]
                    }
                });
                self.simd_exceptions(flags)?;
                self.sse.xmm[d] = join(r);
            }
            0xC6 => {
                let (a, b) = (split(self.sse.xmm[d]), split(self.xmm_source(bus, m, true)?));
                let imm = usize::from(self.fetch8(bus)?);
                self.sse.xmm[d] =
                    join([a[imm & 3], a[(imm >> 2) & 3], b[(imm >> 4) & 3], b[imm >> 6]]);
            }
            _ => {
                let Some(arith) = Op::from_opcode(op) else { return ud() };
                let (a, b, lanes) = self.operands(bus, m, scalar)?;
                let mut flags = 0;
                let csr = self.sse.mxcsr;
                let r: [f32; 4] = std::array::from_fn(|i| {
                    if i < lanes { lane(arith, a[i], b[i], csr, &mut flags) } else { a[i] }
                });
                self.simd_exceptions(flags)?;
                self.sse.xmm[d] = join(r);
            }
        }
        Ok(())
    }

    /// The destination's and source's lanes, and how many take part (1 for
    /// scalar forms, whose memory operand is 32 bits and unaligned).
    fn operands<B: Bus>(
        &mut self,
        bus: &mut B,
        m: ModRm,
        scalar: bool,
    ) -> Result<([f32; 4], [f32; 4], usize)> {
        let a = split(self.sse.xmm[usize::from(m.reg)]);
        let b = match (scalar, m.op) {
            (true, Operand::Mem(seg, off)) => u128::from(self.read(bus, seg, off, Size::Dword)?),
            _ => self.xmm_source(bus, m, true)?,
        };
        Ok((a, split(b), if scalar { 1 } else { 4 }))
    }
}

#[cfg(test)]
mod tests {
    use super::{Op, compare, lane, to_i32};
    use crate::simd::mxcsr::{IE, PE, RESET, ZE};

    #[test]
    fn arithmetic_flags() {
        let mut f = 0;
        assert_eq!(lane(Op::Div, 1.0, 0.0, RESET, &mut f), f32::INFINITY);
        assert_eq!(f, ZE);
        f = 0;
        assert!(lane(Op::Sub, f32::INFINITY, f32::INFINITY, RESET, &mut f).is_nan());
        assert_eq!(f, IE);
        f = 0;
        assert_eq!(lane(Op::Div, 1.0, 3.0, RESET, &mut f), 1.0 / 3.0);
        assert_eq!(f, PE);
    }

    #[test]
    fn min_and_max_return_the_source_on_nan_and_equal() {
        let mut f = 0;
        assert_eq!(lane(Op::Min, f32::NAN, 2.0, RESET, &mut f), 2.0);
        assert_eq!(lane(Op::Max, 0.0, -0.0, RESET, &mut f).to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn conversions_round_and_saturate() {
        let mut f = 0;
        assert_eq!(to_i32(2.5, RESET, false, &mut f), 2);
        assert_eq!(to_i32(-2.5, RESET | (1 << 13), false, &mut f), (-3i32) as u32);
        assert_eq!(to_i32(-2.7, RESET, true, &mut f), (-2i32) as u32);
        assert_eq!(to_i32(3e9, RESET, false, &mut f), 0x8000_0000);
        assert_ne!(f & IE, 0);
    }

    #[test]
    fn compare_predicates() {
        let mut f = 0;
        assert!(compare(1, 1.0, 2.0, &mut f));
        assert!(compare(3, f32::NAN, 2.0, &mut f));
        assert!(compare(6, 3.0, 2.0, &mut f));
    }
}
