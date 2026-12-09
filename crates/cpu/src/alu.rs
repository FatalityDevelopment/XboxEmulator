//! Integer arithmetic: the eight ALU operations, INC/DEC/NEG, shifts and
//! rotates, multiplies and divides, bit scans and BCD adjustments. Each
//! computes its result and sets the flags; callers write the result.
//!
//! Where the SDM leaves flags undefined, these follow common P6 practice:
//! after shifts AF is clear, after MUL/IMUL SF/ZF/PF follow the low half of
//! the result, after DIV/IDIV all flags are unchanged, and OF is computed
//! with the count-1 formula for any shift count.
//!
//! Reference: Intel SDM volume 2, each instruction's "Flags Affected".

use crate::decode::Size;
use crate::error::{Fault, Result};
use crate::flags::eflags::{AF, CF, OF};
use crate::{Cpu, reg, vector};

/// The divide error.
fn de<T>() -> Result<T> {
    Err(Fault::Exception(vector::DE, None))
}

impl Cpu {
    /// ADD, OR, ADC, SBB, AND, SUB, XOR or CMP (`op` = bits 5–3 of the
    /// opcode, or the group-1 `reg` field). Returns the result (CMP's is
    /// the difference, not written by the caller).
    #[inline]
    pub(crate) fn alu(&mut self, op: u8, size: Size, a: u32, b: u32) -> u32 {
        let m = size.mask();
        let (a, b) = (a & m, b & m);
        match op {
            0 => {
                let r = a.wrapping_add(b) & m;
                self.flags.add(size, a, b, r);
                r
            }
            1 => self.logic(size, a | b),
            2 => {
                let c = self.flags.cf();
                let r = a.wrapping_add(b).wrapping_add(u32::from(c)) & m;
                self.flags.adc(size, a, b, c, r);
                r
            }
            3 => {
                let c = self.flags.cf();
                let r = a.wrapping_sub(b).wrapping_sub(u32::from(c)) & m;
                self.flags.sbb(size, a, b, c, r);
                r
            }
            4 => self.logic(size, a & b),
            6 => self.logic(size, a ^ b),
            _ => {
                let r = a.wrapping_sub(b) & m;
                self.flags.sub(size, a, b, r);
                r
            }
        }
    }

    /// Flags of a logical operation: CF, OF, AF clear.
    #[inline]
    pub(crate) fn logic(&mut self, size: Size, r: u32) -> u32 {
        self.flags.result(size, r, 0);
        r
    }

    /// INC (keeps CF).
    pub(crate) fn inc(&mut self, size: Size, a: u32) -> u32 {
        let r = a.wrapping_add(1) & size.mask();
        let mut aux = self.carry_bit();
        if r == size.sign() {
            aux |= OF;
        }
        if r & 0xF == 0 {
            aux |= AF;
        }
        self.flags.result(size, r, aux);
        r
    }

    /// DEC (keeps CF).
    pub(crate) fn dec(&mut self, size: Size, a: u32) -> u32 {
        let a = a & size.mask();
        let r = a.wrapping_sub(1) & size.mask();
        let mut aux = self.carry_bit();
        if a == size.sign() {
            aux |= OF;
        }
        if a & 0xF == 0 {
            aux |= AF;
        }
        self.flags.result(size, r, aux);
        r
    }

    /// NEG: `0 - a`.
    pub(crate) fn neg(&mut self, size: Size, a: u32) -> u32 {
        self.alu(5, size, 0, a)
    }

    fn carry_bit(&self) -> u32 {
        if self.flags.cf() { CF } else { 0 }
    }

    /// Sets CF and OF alone (rotates, which keep SF, ZF, PF and AF).
    fn set_cf_of(&mut self, cf: bool, of: bool) {
        let mut bits = self.flags.arith() & !(CF | OF);
        if cf {
            bits |= CF;
        }
        if of {
            bits |= OF;
        }
        self.flags.set_arith(bits);
    }

    /// Sets CF alone (BT and friends).
    pub(crate) fn set_cf(&mut self, cf: bool) {
        let bits = self.flags.arith() & !CF;
        self.flags.set_arith(if cf { bits | CF } else { bits });
    }

    /// Sets ZF alone (BSF, BSR, CMPXCHG8B, ARPL).
    pub(crate) fn set_zf(&mut self, zf: bool) {
        let bits = self.flags.arith() & !crate::eflags::ZF;
        self.flags.set_arith(if zf { bits | crate::eflags::ZF } else { bits });
    }

    /// Group 2: ROL, ROR, RCL, RCR, SHL, SHR, SAL, SAR by `count` (already
    /// masked to 5 bits). `None` when the count is 0: nothing changes.
    pub(crate) fn shift(&mut self, op: u8, size: Size, a: u32, count: u32) -> Option<u32> {
        if count == 0 {
            return None;
        }
        let bits = size.bits();
        let m = size.mask();
        let sign = size.sign();
        let a = a & m;
        let msb = |v: u32| v & sign != 0;
        Some(match op {
            0 => {
                let n = count % bits;
                let r = if n == 0 { a } else { ((a << n) | (a >> (bits - n))) & m };
                self.set_cf_of(r & 1 != 0, msb(r) != (r & 1 != 0));
                r
            }
            1 => {
                let n = count % bits;
                let r = if n == 0 { a } else { ((a >> n) | (a << (bits - n))) & m };
                self.set_cf_of(msb(r), msb(r) != (r & (sign >> 1) != 0));
                r
            }
            2 => {
                let mut cf = self.flags.cf();
                let mut r = a;
                for _ in 0..count % (bits + 1) {
                    let out = msb(r);
                    r = ((r << 1) | u32::from(cf)) & m;
                    cf = out;
                }
                self.set_cf_of(cf, msb(r) != cf);
                r
            }
            3 => {
                let mut cf = self.flags.cf();
                let of = msb(a) != cf;
                let mut r = a;
                for _ in 0..count % (bits + 1) {
                    let out = r & 1 != 0;
                    r = (r >> 1) | (u32::from(cf) << (bits - 1));
                    cf = out;
                }
                self.set_cf_of(cf, of);
                r
            }
            4 | 6 => {
                let wide = u64::from(a) << count;
                let r = wide as u32 & m;
                let cf = (wide >> bits) & 1 != 0;
                self.shift_flags(size, r, cf, msb(r) != cf);
                r
            }
            5 => {
                let cf = (a >> (count - 1)) & 1 != 0;
                let r = a >> count;
                self.shift_flags(size, r, cf, msb(a));
                r
            }
            _ => {
                let s = size.sext(a) as i32;
                let r = (s >> count.min(31)) as u32 & m;
                let cf = (s >> (count - 1).min(31)) & 1 != 0;
                self.shift_flags(size, r, cf, false);
                r
            }
        })
    }

    fn shift_flags(&mut self, size: Size, r: u32, cf: bool, of: bool) {
        let aux = if cf { CF } else { 0 } | if of { OF } else { 0 };
        self.flags.result(size, r, aux);
    }

    /// SHLD (`left`) or SHRD: shifts `a`, filling from `b`. `None` when the
    /// count (masked to 5 bits) is 0.
    pub(crate) fn double_shift(
        &mut self,
        left: bool,
        size: Size,
        a: u32,
        b: u32,
        count: u32,
    ) -> Option<u32> {
        if count == 0 {
            return None;
        }
        let bits = size.bits();
        let m = u64::from(size.mask());
        let (a, b) = (u64::from(a) & m, u64::from(b) & m);
        let (r, cf) = if left {
            let wide = ((a << bits) | b) << count;
            // The last bit out is bit `bits - count` of `a` (for a 16-bit
            // count above 16, undefined: it comes from `b`).
            let out = if count <= bits { a >> (bits - count) } else { b >> (2 * bits - count) };
            ((wide >> bits) & m, out & 1 != 0)
        } else {
            let wide = (b << bits) | a;
            ((wide >> count) & m, (wide >> (count - 1)) & 1 != 0)
        };
        let r = r as u32;
        let of = (r ^ a as u32) & size.sign() != 0;
        self.shift_flags(size, r, cf, of);
        Some(r)
    }

    /// Sets the flags of a multiply: CF = OF = `overflow`.
    fn mul_flags(&mut self, size: Size, low: u32, overflow: bool) {
        self.flags.result(size, low, if overflow { CF | OF } else { 0 });
    }

    /// MUL: AL/AX/EAX × `b` into AX, DX:AX or EDX:EAX.
    pub(crate) fn mul(&mut self, size: Size, b: u32) {
        let a = u64::from(self.get(size, 0));
        let p = a * u64::from(b & size.mask());
        self.store_wide(size, p);
        let high = p >> size.bits();
        self.mul_flags(size, p as u32 & size.mask(), high != 0);
    }

    /// One-operand IMUL.
    pub(crate) fn imul1(&mut self, size: Size, b: u32) {
        let a = i64::from(size.sext(self.get(size, 0)) as i32);
        let p = a * i64::from(size.sext(b) as i32);
        self.store_wide(size, p as u64);
        let low = size.sext(p as u32) as i32;
        self.mul_flags(size, p as u32 & size.mask(), i64::from(low) != p);
    }

    /// Two- and three-operand IMUL: the truncated product.
    pub(crate) fn imul(&mut self, size: Size, a: u32, b: u32) -> u32 {
        let p = i64::from(size.sext(a) as i32) * i64::from(size.sext(b) as i32);
        let r = p as u32 & size.mask();
        self.mul_flags(size, r, i64::from(size.sext(r) as i32) != p);
        r
    }

    /// Writes a double-width product to AX, DX:AX or EDX:EAX.
    fn store_wide(&mut self, size: Size, p: u64) {
        match size {
            Size::Byte => self.set(Size::Word, 0, p as u32),
            _ => {
                self.set(size, reg::EAX as u8, p as u32);
                self.set(size, reg::EDX as u8, (p >> size.bits()) as u32);
            }
        }
    }

    /// The double-width dividend: AX, DX:AX or EDX:EAX.
    fn dividend(&self, size: Size) -> u64 {
        match size {
            Size::Byte => u64::from(self.get(Size::Word, 0)),
            _ => {
                u64::from(self.get(size, reg::EAX as u8))
                    | (u64::from(self.get(size, reg::EDX as u8)) << size.bits())
            }
        }
    }

    /// Writes a quotient and remainder (AL/AH, AX/DX, EAX/EDX).
    fn store_division(&mut self, size: Size, q: u32, r: u32) {
        match size {
            Size::Byte => self.set(Size::Word, 0, (q & 0xFF) | ((r & 0xFF) << 8)),
            _ => {
                self.set(size, reg::EAX as u8, q);
                self.set(size, reg::EDX as u8, r);
            }
        }
    }

    /// DIV: #DE on a zero divisor or a quotient that does not fit.
    pub(crate) fn div(&mut self, size: Size, b: u32) -> Result<()> {
        let b = u64::from(b & size.mask());
        if b == 0 {
            return de();
        }
        let n = self.dividend(size);
        let q = n / b;
        if q > u64::from(size.mask()) {
            return de();
        }
        self.store_division(size, q as u32, (n % b) as u32);
        Ok(())
    }

    /// IDIV: #DE on a zero divisor or a quotient that does not fit.
    pub(crate) fn idiv(&mut self, size: Size, b: u32) -> Result<()> {
        let b = i64::from(size.sext(b) as i32);
        let bits = 2 * size.bits();
        let n = ((self.dividend(size) << (64 - bits)) as i64) >> (64 - bits);
        let (Some(q), Some(r)) = (n.checked_div(b), n.checked_rem(b)) else { return de() };
        let half = i64::from(size.sign());
        if q < -half || q >= half {
            return de();
        }
        self.store_division(size, q as u32 & size.mask(), r as u32 & size.mask());
        Ok(())
    }

    /// BSF (`forward`) or BSR: the bit index, or `None` (ZF set, the
    /// destination unchanged) for a zero source.
    pub(crate) fn bit_scan(&mut self, forward: bool, size: Size, v: u32) -> Option<u32> {
        let v = v & size.mask();
        self.set_zf(v == 0);
        (v != 0).then(|| if forward { v.trailing_zeros() } else { 31 - v.leading_zeros() })
    }

    /// DAA (`subtract` false) or DAS.
    pub(crate) fn decimal_adjust(&mut self, subtract: bool) {
        let old_al = self.get(Size::Byte, 0);
        let old_cf = self.flags.cf();
        let mut al = old_al;
        let mut cf = false;
        let af = al & 0xF > 9 || self.flags.af();
        if af {
            al = if subtract { al.wrapping_sub(6) } else { al + 6 } & 0xFF;
            cf = old_cf || (!subtract && old_al > 0xF9) || (subtract && old_al < 6);
        }
        if old_al > 0x99 || old_cf {
            al = if subtract { al.wrapping_sub(0x60) } else { al + 0x60 } & 0xFF;
            cf = true;
        }
        self.set(Size::Byte, 0, al);
        let aux = if cf { CF } else { 0 } | if af { AF } else { 0 };
        self.flags.result(Size::Byte, al, aux);
    }

    /// AAA (`subtract` false) or AAS.
    pub(crate) fn ascii_adjust(&mut self, subtract: bool) {
        let ax = self.get(Size::Word, 0);
        let adjust = ax & 0xF > 9 || self.flags.af();
        let ax = if adjust {
            if subtract {
                let t = ax.wrapping_sub(6) & 0xFFFF;
                (t & 0xFF) | (((t >> 8).wrapping_sub(1) & 0xFF) << 8)
            } else {
                ax.wrapping_add(0x106)
            }
        } else {
            ax
        };
        let ax = ax & 0xFF0F;
        self.set(Size::Word, 0, ax);
        self.flags.result(Size::Byte, ax & 0xFF, if adjust { CF | AF } else { 0 });
    }

    /// AAM: AH = AL / base, AL = AL % base.
    pub(crate) fn aam(&mut self, base: u8) -> Result<()> {
        if base == 0 {
            return de();
        }
        let al = self.get(Size::Byte, 0) as u8;
        let (q, r) = (al / base, al % base);
        self.set(Size::Word, 0, u32::from(q) << 8 | u32::from(r));
        self.flags.result(Size::Byte, u32::from(r), 0);
        Ok(())
    }

    /// AAD: AL = AL + AH × base, AH = 0.
    pub(crate) fn aad(&mut self, base: u8) {
        let ax = self.get(Size::Word, 0);
        let al = ((ax & 0xFF) + (ax >> 8) * u32::from(base)) & 0xFF;
        self.set(Size::Word, 0, al);
        self.flags.result(Size::Byte, al, 0);
    }
}
