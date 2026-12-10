//! The x87 80-bit extended-precision format: sign, 15-bit exponent (bias
//! 16383) and a 64-bit significand with an explicit integer bit.
//!
//! Conversions to and from integers, f32/f64 and memory are exact (or
//! correctly rounded), and so are comparisons, scaling and rounding to an
//! integer, so values that only pass through the FPU (FILD/FISTP of 64-bit
//! integers, FLD/FSTP of 80-bit values) are bit-exact. Arithmetic is done
//! in f64 by the caller.
//!
//! Reference: Intel SDM volume 1, "Floating-Point Data Types".

use std::cmp::Ordering;

/// An 80-bit extended-precision value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct F80 {
    /// Sign (bit 15) and biased exponent (bits 14–0).
    pub(crate) se: u16,
    /// The significand, integer bit at bit 63.
    pub(crate) m: u64,
}

const BIAS: i32 = 16383;
const EXP_MAX: u16 = 0x7FFF;
const INT_BIT: u64 = 1 << 63;

/// x87 rounding control (control word bits 11–10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rounding {
    /// To nearest, ties to even.
    Nearest,
    /// Toward negative infinity.
    Down,
    /// Toward positive infinity.
    Up,
    /// Toward zero.
    Truncate,
}

impl Rounding {
    /// From the two RC bits.
    pub(crate) fn from_bits(rc: u16) -> Self {
        match rc & 3 {
            0 => Self::Nearest,
            1 => Self::Down,
            2 => Self::Up,
            _ => Self::Truncate,
        }
    }
}

impl F80 {
    /// +0.
    pub(crate) const ZERO: Self = Self { se: 0, m: 0 };
    /// +1.
    pub(crate) const ONE: Self = Self { se: 0x3FFF, m: INT_BIT };
    /// The "real indefinite" QNaN that masked invalid operations return.
    pub(crate) const INDEFINITE: Self = Self { se: 0xFFFF, m: 0xC000_0000_0000_0000 };

    /// Whether the sign bit is set.
    pub(crate) fn negative(self) -> bool {
        self.se & 0x8000 != 0
    }

    /// The biased exponent.
    pub(crate) fn exp(self) -> u16 {
        self.se & EXP_MAX
    }

    /// This value with the sign flipped.
    pub(crate) fn neg(self) -> Self {
        Self { se: self.se ^ 0x8000, ..self }
    }

    /// This value with the sign cleared.
    pub(crate) fn abs(self) -> Self {
        Self { se: self.se & EXP_MAX, ..self }
    }

    /// A NaN (quiet or signalling).
    pub(crate) fn is_nan(self) -> bool {
        self.exp() == EXP_MAX && self.m << 1 != 0
    }

    /// A signalling NaN (quiet bit, bit 62, clear).
    pub(crate) fn is_snan(self) -> bool {
        self.is_nan() && self.m & (1 << 62) == 0
    }

    /// ±infinity.
    pub(crate) fn is_inf(self) -> bool {
        self.exp() == EXP_MAX && self.m << 1 == 0
    }

    /// ±0.
    pub(crate) fn is_zero(self) -> bool {
        self.exp() == 0 && self.m == 0
    }

    /// A denormal (or pseudo-denormal).
    pub(crate) fn is_denormal(self) -> bool {
        self.exp() == 0 && self.m != 0
    }

    /// An unnormal or pseudo-NaN/infinity: a non-zero exponent without the
    /// integer bit. The P6 treats these as invalid operands.
    pub(crate) fn is_unsupported(self) -> bool {
        self.exp() != 0 && self.m & INT_BIT == 0
    }

    /// The unbiased exponent and the significand shifted so bit 63 is set
    /// (value = m × 2^(e − 63)); `None` for zero.
    fn normalized(self) -> Option<(i32, u64)> {
        if self.m == 0 {
            return None;
        }
        let e = if self.exp() == 0 { 1 - BIAS } else { i32::from(self.exp()) - BIAS };
        let lz = self.m.leading_zeros();
        Some((e - lz as i32, self.m << lz))
    }

    /// Builds a value from a sign, unbiased exponent and normalized
    /// significand (bit 63 set); infinity on overflow, a denormal or zero
    /// (truncated) on underflow.
    fn from_parts(negative: bool, e: i32, m: u64) -> Self {
        let sign = if negative { 0x8000 } else { 0 };
        let biased = e + BIAS;
        if biased >= i32::from(EXP_MAX) {
            return Self { se: sign | EXP_MAX, m: INT_BIT };
        }
        if biased <= 0 {
            let shift = (1 - biased) as u32;
            let m = if shift >= 64 { 0 } else { m >> shift };
            return Self { se: sign, m };
        }
        Self { se: sign | biased as u16, m }
    }

    /// Converts an f64 exactly.
    pub(crate) fn from_f64(x: f64) -> Self {
        let bits = x.to_bits();
        let sign = if bits >> 63 != 0 { 0x8000 } else { 0 };
        let e = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & ((1 << 52) - 1);
        match e {
            0x7FF => Self { se: sign | EXP_MAX, m: INT_BIT | (frac << 11) },
            0 if frac == 0 => Self { se: sign, m: 0 },
            0 => {
                let lz = frac.leading_zeros();
                Self::from_parts(sign != 0, -1074 + 63 - lz as i32, frac << lz)
            }
            _ => Self { se: sign | (e - 1023 + BIAS) as u16, m: INT_BIT | (frac << 11) },
        }
    }

    /// Converts an f32 exactly.
    pub(crate) fn from_f32(x: f32) -> Self {
        Self::from_f64(f64::from(x))
    }

    /// Rounds to f64 (to nearest, ties to even).
    pub(crate) fn to_f64(self) -> f64 {
        let sign = if self.negative() { 1u64 << 63 } else { 0 };
        if self.is_nan() || self.is_unsupported() {
            let payload = (self.m >> 11) & ((1 << 52) - 1);
            return f64::from_bits(sign | (0x7FF << 52) | payload | (1 << 51));
        }
        if self.is_inf() {
            return f64::from_bits(sign | (0x7FF << 52));
        }
        let Some((e, m)) = self.normalized() else { return f64::from_bits(sign) };
        // Value = m × 2^(e − 63). f64 keeps 53 bits; below 2^-1022 fewer.
        let shift = if e < -1022 { 11 + (-1022 - e) as u32 } else { 11 };
        let r = round_shift(m, shift);
        let bits = if e < -1022 {
            // Denormal (rounding may carry into the smallest normal).
            r
        } else {
            // r is 53 bits, or 2^53 after a carry.
            let (r, e) = if r >> 53 != 0 { (r >> 1, e + 1) } else { (r, e) };
            if e > 1023 {
                return f64::from_bits(sign | (0x7FF << 52));
            }
            ((e + 1023) as u64) << 52 | (r & ((1 << 52) - 1))
        };
        f64::from_bits(sign | bits)
    }

    /// Rounds to f32.
    pub(crate) fn to_f32(self) -> f32 {
        self.to_f64() as f32
    }

    /// Converts an integer exactly.
    pub(crate) fn from_i64(i: i64) -> Self {
        let mut v = Self::from_u64(i.unsigned_abs());
        if i < 0 {
            v = v.neg();
        }
        v
    }

    fn from_u64(u: u64) -> Self {
        if u == 0 {
            return Self::ZERO;
        }
        let lz = u.leading_zeros();
        Self { se: (BIAS + 63 - lz as i32) as u16, m: u << lz }
    }

    /// Rounds to an integer with `rc`: the integer, and whether it was
    /// inexact. `None` for NaN, infinity or a magnitude of 2^64 or more.
    pub(crate) fn round_int(self, rc: Rounding) -> Option<(i128, bool)> {
        if self.is_nan() || self.is_inf() || self.is_unsupported() {
            return None;
        }
        let Some((e, m)) = self.normalized() else { return Some((0, false)) };
        if e > 63 {
            return None;
        }
        let shift = (63 - e) as u32;
        let (int, half, rest) = match shift {
            0 => (m, false, false),
            1..=64 => {
                let int = if shift == 64 { 0 } else { m >> shift };
                let rem = if shift == 64 { m } else { m & ((1 << shift) - 1) };
                let half = 1u64 << (shift - 1);
                (int, rem & half != 0, rem & (half - 1) != 0)
            }
            _ => (0, false, true),
        };
        let inexact = half || rest;
        let up = match rc {
            Rounding::Nearest => half && (rest || int & 1 != 0),
            Rounding::Down => self.negative() && inexact,
            Rounding::Up => !self.negative() && inexact,
            Rounding::Truncate => false,
        };
        let magnitude = i128::from(int) + i128::from(up);
        Some((if self.negative() { -magnitude } else { magnitude }, inexact))
    }

    /// Rounds to an integer value in this format (FRNDINT).
    pub(crate) fn round(self, rc: Rounding) -> (Self, bool) {
        match self.normalized() {
            Some((e, _)) if e < 63 && !self.is_nan() && !self.is_inf() => {
                let (i, inexact) = self.round_int(rc).expect("finite, below 2^63");
                let v = Self::from_u64(i.unsigned_abs() as u64);
                // Keep the sign of a value that rounds to zero.
                (if self.negative() { v.neg() } else { v }, inexact)
            }
            _ => (self, false),
        }
    }

    /// Compares two values; `None` if either is a NaN. ±0 are equal.
    pub(crate) fn compare(self, other: Self) -> Option<Ordering> {
        if self.is_nan() || other.is_nan() {
            return None;
        }
        let key = |v: Self| -> (i32, u64) {
            if v.is_inf() {
                return (i32::MAX, 0);
            }
            v.normalized().unwrap_or((i32::MIN, 0))
        };
        let (a, b) = (key(self), key(other));
        let (an, bn) = (self.negative() && a.0 != i32::MIN, other.negative() && b.0 != i32::MIN);
        Some(match (an, bn) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => a.cmp(&b),
            (true, true) => b.cmp(&a),
        })
    }

    /// Multiplies by 2^n exactly (FSCALE), saturating to infinity or zero.
    pub(crate) fn scale(self, n: i32) -> Self {
        if self.is_nan() || self.is_inf() {
            return self;
        }
        match self.normalized() {
            None => self,
            Some((e, m)) => Self::from_parts(self.negative(), e.saturating_add(n), m),
        }
    }

    /// Splits into exponent and significand (FXTRACT): `(exponent,
    /// significand)` with the significand in [1, 2). `None` for zero.
    pub(crate) fn extract(self) -> Option<(Self, Self)> {
        let (e, m) = self.normalized()?;
        let sign = self.se & 0x8000;
        Some((Self::from_i64(i64::from(e)), Self { se: sign | BIAS as u16, m }))
    }

    /// The x87 class for FXAM: C3, C2, C0 as bits 2, 1, 0.
    pub(crate) fn class(self) -> u8 {
        if self.is_unsupported() {
            0b000
        } else if self.is_nan() {
            0b001
        } else if self.is_inf() {
            0b011
        } else if self.is_zero() {
            0b100
        } else if self.is_denormal() {
            0b110
        } else {
            0b010
        }
    }
}

/// Shifts `m` right by `shift`, rounding to nearest, ties to even.
fn round_shift(m: u64, shift: u32) -> u64 {
    if shift == 0 {
        return m;
    }
    if shift > 64 {
        return 0;
    }
    let int = if shift == 64 { 0 } else { m >> shift };
    let rem = if shift == 64 { m } else { m & ((1 << shift) - 1) };
    let half = 1u64 << (shift - 1);
    if rem > half || (rem == half && int & 1 != 0) { int + 1 } else { int }
}

xbox_state::fields!(F80 { se, m });

#[cfg(test)]
mod tests {
    use super::{F80, Rounding};
    use std::cmp::Ordering;

    #[test]
    fn f64_round_trips() {
        for x in [0.0, -0.0, 1.0, -2.5, 1e300, 1e-300, 5e-324, f64::MAX, f64::MIN_POSITIVE, 0.1] {
            let v = F80::from_f64(x);
            assert_eq!(v.to_f64().to_bits(), x.to_bits(), "{x}");
        }
        assert_eq!(F80::from_f64(1.0), F80::ONE);
        assert!(F80::from_f64(f64::INFINITY).is_inf());
        assert!(F80::from_f64(f64::NAN).is_nan());
    }

    #[test]
    fn rounds_to_f64_to_nearest_even() {
        // 1 + 2^-53 is a tie between 1 and 1 + 2^-52: rounds to even (1).
        let tie = F80 { se: 0x3FFF, m: (1 << 63) | (1 << 10) };
        assert_eq!(tie.to_f64(), 1.0);
        let above = F80 { se: 0x3FFF, m: (1 << 63) | (1 << 10) | 1 };
        assert_eq!(above.to_f64(), 1.0 + f64::EPSILON);
        let huge = F80 { se: 0x7FFE, m: 1 << 63 };
        assert_eq!(huge.to_f64(), f64::INFINITY);
    }

    #[test]
    fn integers_are_exact() {
        for i in [0, 1, -1, i64::MAX, i64::MIN, 0x1234_5678_9ABC_DEF0] {
            let v = F80::from_i64(i);
            assert_eq!(v.round_int(Rounding::Nearest), Some((i128::from(i), false)), "{i}");
        }
    }

    #[test]
    fn rounding_modes() {
        let v = F80::from_f64(-2.5);
        assert_eq!(v.round_int(Rounding::Nearest), Some((-2, true)));
        assert_eq!(v.round_int(Rounding::Down), Some((-3, true)));
        assert_eq!(v.round_int(Rounding::Up), Some((-2, true)));
        assert_eq!(v.round_int(Rounding::Truncate), Some((-2, true)));
        assert_eq!(F80::from_f64(0.25).round_int(Rounding::Up), Some((1, true)));
        assert_eq!(F80::from_f64(3.5).round(Rounding::Nearest).0, F80::from_f64(4.0));
    }

    #[test]
    fn compares_exactly() {
        let one = F80::ONE;
        let next = F80 { se: 0x3FFF, m: (1 << 63) | 1 };
        assert_eq!(one.compare(next), Some(Ordering::Less));
        assert_eq!(F80::ZERO.compare(F80::ZERO.neg()), Some(Ordering::Equal));
        assert_eq!(one.neg().compare(one), Some(Ordering::Less));
        assert_eq!(F80::from_f64(-3.0).compare(F80::from_f64(-2.0)), Some(Ordering::Less));
        assert_eq!(one.compare(F80::INDEFINITE), None);
    }

    #[test]
    fn scale_and_extract() {
        assert_eq!(F80::from_f64(3.0).scale(4), F80::from_f64(48.0));
        let (e, s) = F80::from_f64(48.0).extract().unwrap();
        assert_eq!((e, s), (F80::from_f64(5.0), F80::from_f64(1.5)));
    }
}
