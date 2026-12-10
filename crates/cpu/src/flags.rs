//! EFLAGS, with the six arithmetic flags evaluated lazily.
//!
//! Arithmetic instructions run far more often than anything reads their
//! flags, so ADD/ADC/SUB/SBB (and CMP) record their operands and result and
//! the flags are computed on demand. Other instructions store CF, OF and AF
//! directly and keep only the result for SF, ZF and PF. Instructions that
//! set flags one by one (POPF, SAHF, rotates, BT...) store all six.

use crate::decode::Size;

/// EFLAGS bits.
pub mod eflags {
    /// Carry.
    pub const CF: u32 = 1 << 0;
    /// Always reads as 1.
    pub const FIXED: u32 = 1 << 1;
    /// Parity of the low byte.
    pub const PF: u32 = 1 << 2;
    /// Auxiliary (BCD) carry.
    pub const AF: u32 = 1 << 4;
    /// Zero.
    pub const ZF: u32 = 1 << 6;
    /// Sign.
    pub const SF: u32 = 1 << 7;
    /// Trap (single step).
    pub const TF: u32 = 1 << 8;
    /// Interrupt enable.
    pub const IF: u32 = 1 << 9;
    /// Direction (string operations count down).
    pub const DF: u32 = 1 << 10;
    /// Overflow.
    pub const OF: u32 = 1 << 11;
    /// I/O privilege level (2 bits).
    pub const IOPL: u32 = 3 << 12;
    /// Nested task.
    pub const NT: u32 = 1 << 14;
    /// Resume (suppresses instruction breakpoints once).
    pub const RF: u32 = 1 << 16;
    /// Virtual-8086 mode.
    pub const VM: u32 = 1 << 17;
    /// Alignment check.
    pub const AC: u32 = 1 << 18;
    /// CPUID is supported (software can toggle it).
    pub const ID: u32 = 1 << 21;
    /// The six arithmetic flags.
    pub const ARITH: u32 = CF | PF | AF | ZF | SF | OF;
}

use eflags::{AF, ARITH, CF, FIXED, OF, PF, SF, ZF};

/// How the arithmetic flags are currently held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    /// `res = a + b`.
    Add,
    /// `res = a + b + carry`, the carry-in in `aux`.
    Adc,
    /// `res = a - b`.
    Sub,
    /// `res = a - b - borrow`, the borrow-in in `aux`.
    Sbb,
    /// CF, OF and AF in `aux`; SF, ZF and PF from `res`.
    Stored,
    /// All six in `aux`.
    Explicit,
}

/// EFLAGS.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Flags {
    /// Every bit outside [`eflags::ARITH`].
    pub(crate) other: u32,
    op: Op,
    size: Size,
    res: u32,
    a: u32,
    b: u32,
    aux: u32,
}

impl Flags {
    /// EFLAGS after reset: everything clear but the fixed bit.
    pub(crate) const fn new() -> Self {
        Self { other: FIXED, op: Op::Explicit, size: Size::Dword, res: 0, a: 0, b: 0, aux: 0 }
    }

    /// Records `a + b` (masked to `size`).
    #[inline]
    pub(crate) fn add(&mut self, size: Size, a: u32, b: u32, res: u32) {
        *self = Self { op: Op::Add, size, res, a, b, ..*self };
    }

    /// Records `a + b + carry`.
    #[inline]
    pub(crate) fn adc(&mut self, size: Size, a: u32, b: u32, carry: bool, res: u32) {
        *self = Self { op: Op::Adc, size, res, a, b, aux: u32::from(carry), ..*self };
    }

    /// Records `a - b`.
    #[inline]
    pub(crate) fn sub(&mut self, size: Size, a: u32, b: u32, res: u32) {
        *self = Self { op: Op::Sub, size, res, a, b, ..*self };
    }

    /// Records `a - b - borrow`.
    #[inline]
    pub(crate) fn sbb(&mut self, size: Size, a: u32, b: u32, borrow: bool, res: u32) {
        *self = Self { op: Op::Sbb, size, res, a, b, aux: u32::from(borrow), ..*self };
    }

    /// Records a result whose CF, OF and AF are given (as EFLAGS bits).
    #[inline]
    pub(crate) fn result(&mut self, size: Size, res: u32, cf_of_af: u32) {
        *self = Self { op: Op::Stored, size, res, aux: cf_of_af, ..*self };
    }

    /// Sets all six arithmetic flags (EFLAGS bits; others ignored).
    #[inline]
    pub(crate) fn set_arith(&mut self, bits: u32) {
        self.op = Op::Explicit;
        self.aux = bits & ARITH;
    }

    /// Carry.
    #[inline]
    pub(crate) fn cf(&self) -> bool {
        match self.op {
            Op::Add => self.res < self.a,
            Op::Adc => {
                if self.aux != 0 {
                    self.res <= self.a
                } else {
                    self.res < self.a
                }
            }
            Op::Sub => self.a < self.b,
            Op::Sbb => {
                if self.aux != 0 {
                    self.a <= self.b
                } else {
                    self.a < self.b
                }
            }
            Op::Stored | Op::Explicit => self.aux & CF != 0,
        }
    }

    /// Overflow.
    #[inline]
    pub(crate) fn of(&self) -> bool {
        let sign = self.size.sign();
        match self.op {
            Op::Add | Op::Adc => (self.a ^ self.res) & (self.b ^ self.res) & sign != 0,
            Op::Sub | Op::Sbb => (self.a ^ self.b) & (self.a ^ self.res) & sign != 0,
            Op::Stored | Op::Explicit => self.aux & OF != 0,
        }
    }

    /// Auxiliary carry.
    #[inline]
    pub(crate) fn af(&self) -> bool {
        match self.op {
            Op::Add | Op::Adc | Op::Sub | Op::Sbb => (self.a ^ self.b ^ self.res) & 0x10 != 0,
            Op::Stored | Op::Explicit => self.aux & AF != 0,
        }
    }

    /// Zero.
    #[inline]
    pub(crate) fn zf(&self) -> bool {
        match self.op {
            Op::Explicit => self.aux & ZF != 0,
            _ => self.res == 0,
        }
    }

    /// Sign.
    #[inline]
    pub(crate) fn sf(&self) -> bool {
        match self.op {
            Op::Explicit => self.aux & SF != 0,
            _ => self.res & self.size.sign() != 0,
        }
    }

    /// Parity: set when the low byte has an even number of ones.
    #[inline]
    pub(crate) fn pf(&self) -> bool {
        match self.op {
            Op::Explicit => self.aux & PF != 0,
            _ => (self.res as u8).count_ones() % 2 == 0,
        }
    }

    /// The six arithmetic flags as EFLAGS bits.
    pub(crate) fn arith(&self) -> u32 {
        if self.op == Op::Explicit {
            return self.aux;
        }
        let bit = |set: bool, bit: u32| if set { bit } else { 0 };
        bit(self.cf(), CF)
            | bit(self.pf(), PF)
            | bit(self.af(), AF)
            | bit(self.zf(), ZF)
            | bit(self.sf(), SF)
            | bit(self.of(), OF)
    }

    /// The whole register.
    pub(crate) fn get(&self) -> u32 {
        self.other | self.arith() | FIXED
    }

    /// Sets the whole register (bit 1 stays set).
    pub(crate) fn set(&mut self, value: u32) {
        self.other = (value & !ARITH) | FIXED;
        // One form for the same flags: the unused lazy fields cleared.
        (self.size, self.res, self.a, self.b) = (Size::Dword, 0, 0, 0);
        self.set_arith(value);
    }

    /// Condition `cc` (the low nibble of Jcc/SETcc/CMOVcc).
    #[inline]
    pub(crate) fn cond(&self, cc: u8) -> bool {
        let r = match cc >> 1 {
            0 => self.of(),
            1 => self.cf(),
            2 => self.zf(),
            3 => self.cf() || self.zf(),
            4 => self.sf(),
            5 => self.pf(),
            6 => self.sf() != self.of(),
            _ => self.zf() || self.sf() != self.of(),
        };
        r != (cc & 1 != 0)
    }
}

/// The lazy representation as the JIT keeps it in its state slots: the
/// codes of [`Flags`]'s modes and the raw fields.
pub(crate) mod lazy {
    /// `res = a + b`.
    pub(crate) const ADD: u8 = 0;
    /// `res = a + b + aux`.
    pub(crate) const ADC: u8 = 1;
    /// `res = a - b`.
    pub(crate) const SUB: u8 = 2;
    /// `res = a - b - aux`.
    pub(crate) const SBB: u8 = 3;
    /// CF, OF and AF in `aux`; SF, ZF and PF from `res`.
    pub(crate) const STORED: u8 = 4;
    /// All six in `aux`.
    pub(crate) const EXPLICIT: u8 = 5;
}

impl Flags {
    /// The arithmetic flags in lazy form, for the JIT: the mode's [`lazy`]
    /// code, the size, and the result, operands and aux fields.
    pub(crate) fn lazy(&self) -> (u8, Size, u32, u32, u32, u32) {
        let code = match self.op {
            Op::Add => lazy::ADD,
            Op::Adc => lazy::ADC,
            Op::Sub => lazy::SUB,
            Op::Sbb => lazy::SBB,
            Op::Stored => lazy::STORED,
            Op::Explicit => lazy::EXPLICIT,
        };
        (code, self.size, self.res, self.a, self.b, self.aux)
    }

    /// The arithmetic flags as the JIT left them: mode `code` (a [`lazy`]
    /// code) of `size` with its fields; the other bits as they are.
    pub(crate) fn set_lazy(&mut self, code: u8, size: Size, res: u32, a: u32, b: u32, aux: u32) {
        let op = match code {
            lazy::ADD => Op::Add,
            lazy::ADC => Op::Adc,
            lazy::SUB => Op::Sub,
            lazy::SBB => Op::Sbb,
            lazy::STORED => Op::Stored,
            _ => Op::Explicit,
        };
        *self = Self { op, size, res, a, b, aux, ..*self };
    }
}

xbox_state::unit_enum!(Op { Op::Add, Op::Adc, Op::Sub, Op::Sbb, Op::Stored, Op::Explicit });
xbox_state::fields!(Flags { other, op, size, res, a, b, aux });

#[cfg(test)]
mod tests {
    use super::{Flags, eflags};
    use crate::decode::Size;

    #[test]
    fn lazy_add_matches_the_definitions() {
        let mut f = Flags::new();
        f.add(Size::Byte, 0x7F, 0x01, 0x80);
        assert!(f.of() && f.sf() && !f.cf() && !f.zf() && f.af() && !f.pf());
        f.add(Size::Byte, 0xFF, 0x01, 0x00);
        assert!(f.cf() && f.zf() && !f.of() && f.pf());
    }

    #[test]
    fn lazy_sub_and_borrow() {
        let mut f = Flags::new();
        f.sub(Size::Dword, 0, 1, u32::MAX);
        assert!(f.cf() && f.sf() && !f.of());
        f.sbb(Size::Word, 5, 5, true, 0xFFFF);
        assert!(f.cf());
        f.sbb(Size::Word, 5, 4, true, 0);
        assert!(!f.cf() && f.zf());
    }

    #[test]
    fn round_trips_through_the_register() {
        let mut f = Flags::new();
        f.set(eflags::CF | eflags::ZF | eflags::IF | eflags::DF);
        assert_eq!(f.get(), eflags::CF | eflags::ZF | eflags::IF | eflags::DF | eflags::FIXED);
        assert!(f.cond(0x4) && f.cond(0x2) && !f.cond(0x5));
    }
}
