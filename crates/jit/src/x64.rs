//! A small x86-64 assembler: the instructions the block compiler emits,
//! with labels for jumps. It only produces bytes, on any host.

/// A general-purpose register (its encoding number).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

/// Two-operand integer operations `destination = destination op source`
/// (`Cmp` and `Test` only set the flags); the value is the opcode of the
/// `r/m64, r64` form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Alu {
    Add = 0x01,
    Or = 0x09,
    And = 0x21,
    Sub = 0x29,
    Xor = 0x31,
    Cmp = 0x39,
    Test = 0x85,
}

/// Shifts; the value is the opcode extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shift {
    Left = 4,
    Right = 5,
    RightArithmetic = 7,
}

/// Jump conditions (the low nibble of the `Jcc` opcode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Condition {
    /// Unsigned less than (carry set).
    Below = 2,
    Zero = 4,
    NotZero = 5,
    /// Unsigned greater than.
    Above = 7,
    /// Signed less than.
    Less = 0xc,
}

/// Bytes moved by a memory access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Size {
    Byte,
    Half,
    Word,
    Double,
}

/// The memory operand `[base + index * scale + displacement]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Indexed {
    pub(crate) base: Reg,
    pub(crate) index: Reg,
    /// 1, 2, 4 or 8.
    pub(crate) scale: u8,
    pub(crate) displacement: i32,
}

/// A jump target, bound to a position with [`Assembler::bind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AsmLabel(usize);

/// Why [`Assembler::finish`] failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsmError {
    /// A jump refers to a label that was never bound.
    UnboundLabel,
    /// A label was bound twice.
    DuplicateLabel,
}

/// Machine code under construction.
#[derive(Debug, Default)]
pub(crate) struct Assembler {
    code: Vec<u8>,
    /// Position of each label, once bound.
    labels: Vec<Option<usize>>,
    /// Positions of 32-bit displacements to patch, with their label.
    fixups: Vec<(usize, AsmLabel)>,
    duplicate: bool,
}

impl Assembler {
    /// A new, unbound label.
    pub(crate) fn label(&mut self) -> AsmLabel {
        self.labels.push(None);
        AsmLabel(self.labels.len() - 1)
    }

    /// Binds `label` to the current position.
    pub(crate) fn bind(&mut self, label: AsmLabel) {
        self.duplicate |= self.labels[label.0].replace(self.code.len()).is_some();
    }

    /// `mov destination, immediate` (the short zero-extending form when the
    /// value fits 32 bits).
    pub(crate) fn mov_immediate(&mut self, destination: Reg, value: u64) {
        let register = destination as u8;
        if let Ok(value) = u32::try_from(value) {
            if register >= 8 {
                self.code.push(0x41);
            }
            self.code.push(0xb8 + (register & 7));
            self.code.extend(value.to_le_bytes());
        } else {
            self.code.push(0x48 | (register >> 3));
            self.code.push(0xb8 + (register & 7));
            self.code.extend(value.to_le_bytes());
        }
    }

    /// `mov destination, immediate` in the long form whatever the value,
    /// so the code's length does not depend on it.
    pub(crate) fn mov_immediate64(&mut self, destination: Reg, value: u64) {
        let register = destination as u8;
        self.code.push(0x48 | (register >> 3));
        self.code.push(0xb8 + (register & 7));
        self.code.extend(value.to_le_bytes());
    }

    /// `jmp qword [base]`. Not for RSP, RBP, R12 or R13, whose plain forms
    /// encode other addressing modes.
    pub(crate) fn jump_through(&mut self, base: Reg) {
        let base = base as u8;
        debug_assert!(!matches!(base & 7, 4 | 5), "no plain [base] form");
        if base >= 8 {
            self.code.push(0x41);
        }
        self.code.extend([0xff, 0x20 | (base & 7)]);
    }

    /// `call qword [base + displacement]`.
    pub(crate) fn call_through(&mut self, base: Reg, displacement: i32) {
        let base = base as u8;
        if base >= 8 {
            self.code.push(0x41);
        }
        self.code.extend([0xff, 0x90 | (base & 7)]);
        // RSP and R12 as a base are spelled with a SIB byte.
        if base & 7 == 4 {
            self.code.push(0x24);
        }
        self.code.extend(displacement.to_le_bytes());
    }

    /// The position the next instruction is assembled at.
    pub(crate) fn position(&self) -> usize {
        self.code.len()
    }

    /// `imul destination, source` (64-bit, low half of the product).
    pub(crate) fn imul(&mut self, destination: Reg, source: Reg) {
        let (reg, rm) = (destination as u8, source as u8);
        self.code.extend([
            0x48 | ((reg >> 3) << 2) | (rm >> 3),
            0x0f,
            0xaf,
            0xc0 | ((reg & 7) << 3) | (rm & 7),
        ]);
    }

    /// `mov destination, source`.
    pub(crate) fn mov(&mut self, destination: Reg, source: Reg) {
        self.register_form(0x89, source, destination);
    }

    /// `mov destination, [base + displacement]` (64 bits).
    pub(crate) fn load(&mut self, destination: Reg, base: Reg, displacement: i32) {
        self.memory_form(0x8b, destination, base, displacement);
    }

    /// `mov [base + displacement], source` (64 bits).
    pub(crate) fn store(&mut self, base: Reg, displacement: i32, source: Reg) {
        self.memory_form(0x89, source, base, displacement);
    }

    /// `operation destination, source` (64 bits).
    pub(crate) fn alu(&mut self, operation: Alu, destination: Reg, source: Reg) {
        self.register_form(operation as u8, source, destination);
    }

    /// `shl`/`shr`/`sar destination, count` (64 bits; `count` < 64).
    pub(crate) fn shift(&mut self, shift: Shift, destination: Reg, count: u8) {
        let register = destination as u8;
        self.code.extend([
            0x48 | (register >> 3),
            0xc1,
            0xc0 | ((shift as u8) << 3) | (register & 7),
        ]);
        self.code.push(count);
    }

    /// Shifts `destination` by `cl` (its low 6 bits).
    pub(crate) fn shift_by_cl(&mut self, shift: Shift, destination: Reg) {
        let register = destination as u8;
        self.code.extend([
            0x48 | (register >> 3),
            0xd3,
            0xc0 | ((shift as u8) << 3) | (register & 7),
        ]);
    }

    /// `jmp label`.
    pub(crate) fn jump(&mut self, label: AsmLabel) {
        self.code.push(0xe9);
        self.displacement_to(label);
    }

    /// `jcc label`.
    pub(crate) fn jump_if(&mut self, condition: Condition, label: AsmLabel) {
        self.code.extend([0x0f, 0x80 | condition as u8]);
        self.displacement_to(label);
    }

    /// `ret`.
    pub(crate) fn ret(&mut self) {
        self.code.push(0xc3);
    }

    /// `movsxd destination, source32`: the low word of `source`,
    /// sign-extended.
    pub(crate) fn sign_extend32(&mut self, destination: Reg, source: Reg) {
        self.register_form(0x63, destination, source);
    }

    /// `mov destination32, source32`: the low word of `source`,
    /// zero-extended.
    pub(crate) fn zero_extend32(&mut self, destination: Reg, source: Reg) {
        let (reg, rm) = (source as u8, destination as u8);
        let rex = 0x40 | ((reg >> 3) << 2) | (rm >> 3);
        if rex != 0x40 {
            self.code.push(rex);
        }
        self.code.extend([0x89, 0xc0 | ((reg & 7) << 3) | (rm & 7)]);
    }

    /// `and destination, immediate` (sign-extended to 64 bits).
    pub(crate) fn and_immediate(&mut self, destination: Reg, immediate: i32) {
        self.immediate_form(4, destination, immediate);
    }

    /// `cmp destination, immediate` (sign-extended to 64 bits).
    pub(crate) fn cmp_immediate(&mut self, destination: Reg, immediate: i32) {
        self.immediate_form(7, destination, immediate);
    }

    /// `destination = condition ? 1 : 0` from the flags, through `cl`.
    pub(crate) fn set_if(&mut self, condition: Condition, destination: Reg) {
        // setcc cl
        self.code.extend([0x0f, 0x90 | condition as u8, 0xc1]);
        // movzx destination, cl
        let register = destination as u8;
        self.code.extend([
            0x48 | ((register >> 3) << 2),
            0x0f,
            0xb6,
            0xc0 | ((register & 7) << 3) | 1,
        ]);
    }

    /// Loads `size` bytes at `address` into `destination`, zero- or
    /// sign-extended to 64 bits.
    pub(crate) fn load_indexed(
        &mut self,
        size: Size,
        signed: bool,
        destination: Reg,
        address: Indexed,
    ) {
        let (wide, opcode): (bool, &[u8]) = match (size, signed) {
            (Size::Byte, false) => (true, &[0x0f, 0xb6]),
            (Size::Byte, true) => (true, &[0x0f, 0xbe]),
            (Size::Half, false) => (true, &[0x0f, 0xb7]),
            (Size::Half, true) => (true, &[0x0f, 0xbf]),
            // A 32-bit `mov` clears the upper half.
            (Size::Word, false) => (false, &[0x8b]),
            (Size::Word, true) => (true, &[0x63]),
            (Size::Double, _) => (true, &[0x8b]),
        };
        self.indexed_form(None, wide, false, opcode, destination, address);
    }

    /// Stores the low `size` bytes of `source` at `address`.
    pub(crate) fn store_indexed(&mut self, size: Size, address: Indexed, source: Reg) {
        match size {
            // A REX prefix selects `sil`/`dil` rather than `dh`/`bh`.
            Size::Byte => self.indexed_form(None, false, true, &[0x88], source, address),
            Size::Half => self.indexed_form(Some(0x66), false, false, &[0x89], source, address),
            Size::Word => self.indexed_form(None, false, false, &[0x89], source, address),
            Size::Double => self.indexed_form(None, true, false, &[0x89], source, address),
        }
    }

    /// `movq xmm, source` (`xmm` 0 to 7).
    pub(crate) fn movq_to_xmm(&mut self, xmm: u8, source: Reg) {
        let rm = source as u8;
        self.code.extend([0x66, 0x48 | (rm >> 3), 0x0f, 0x6e, 0xc0 | ((xmm & 7) << 3) | (rm & 7)]);
    }

    /// `movq destination, xmm` (`xmm` 0 to 7).
    pub(crate) fn movq_from_xmm(&mut self, destination: Reg, xmm: u8) {
        let rm = destination as u8;
        self.code.extend([0x66, 0x48 | (rm >> 3), 0x0f, 0x7e, 0xc0 | ((xmm & 7) << 3) | (rm & 7)]);
    }

    /// `movd destination32, xmm` (`xmm` 0 to 7): the low 32 bits,
    /// zero-extended.
    pub(crate) fn movd_from_xmm(&mut self, destination: Reg, xmm: u8) {
        let rm = destination as u8;
        self.code.push(0x66);
        if rm >= 8 {
            self.code.push(0x41);
        }
        self.code.extend([0x0f, 0x7e, 0xc0 | ((xmm & 7) << 3) | (rm & 7)]);
    }

    /// A scalar double operation `xmm destination = destination op
    /// source` (`F2 0F opcode`: 58 add, 59 mul, 5C sub, 5E div; 5A
    /// converts the source to single precision).
    pub(crate) fn scalar_double(&mut self, opcode: u8, destination: u8, source: u8) {
        self.code.extend([0xf2, 0x0f, opcode, 0xc0 | ((destination & 7) << 3) | (source & 7)]);
    }

    /// A scalar single operation `xmm destination = destination op
    /// source` (`F3 0F opcode`; 5A converts the source to double
    /// precision).
    pub(crate) fn scalar_single(&mut self, opcode: u8, destination: u8, source: u8) {
        self.code.extend([0xf3, 0x0f, opcode, 0xc0 | ((destination & 7) << 3) | (source & 7)]);
    }

    /// Resolves the jumps and returns the code.
    pub(crate) fn finish(mut self) -> Result<Vec<u8>, AsmError> {
        if self.duplicate {
            return Err(AsmError::DuplicateLabel);
        }
        for &(at, label) in &self.fixups {
            let target = self.labels[label.0].ok_or(AsmError::UnboundLabel)?;
            // Relative to the end of the 4-byte displacement.
            let relative = target as i64 - (at as i64 + 4);
            let relative = i32::try_from(relative).expect("blocks are far smaller than 2 GiB");
            self.code[at..at + 4].copy_from_slice(&relative.to_le_bytes());
        }
        Ok(self.code)
    }

    /// A 32-bit displacement to `label`, patched by [`Self::finish`].
    fn displacement_to(&mut self, label: AsmLabel) {
        self.fixups.push((self.code.len(), label));
        self.code.extend([0; 4]);
    }

    /// `REX.W 81 /extension id`.
    fn immediate_form(&mut self, extension: u8, destination: Reg, immediate: i32) {
        let register = destination as u8;
        self.code.extend([0x48 | (register >> 3), 0x81, 0xc0 | (extension << 3) | (register & 7)]);
        self.code.extend(immediate.to_le_bytes());
    }

    /// `[prefix] [REX] opcode /r` with an indexed memory operand.
    fn indexed_form(
        &mut self,
        prefix: Option<u8>,
        wide: bool,
        force_rex: bool,
        opcode: &[u8],
        reg: Reg,
        address: Indexed,
    ) {
        let (reg, base, index) = (reg as u8, address.base as u8, address.index as u8);
        debug_assert_ne!(index, Reg::Rsp as u8, "rsp cannot be an index");
        let scale = match address.scale {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => unreachable!("scales are 1, 2, 4 or 8"),
        };
        self.code.extend(prefix);
        let rex =
            0x40 | (u8::from(wide) << 3) | ((reg >> 3) << 2) | ((index >> 3) << 1) | (base >> 3);
        if rex != 0x40 || (force_rex && (4..8).contains(&reg)) {
            self.code.push(rex);
        }
        self.code.extend(opcode);
        // mod 10 (32-bit displacement), r/m 100 (a SIB byte follows).
        self.code.push(0x84 | ((reg & 7) << 3));
        self.code.push((scale << 6) | ((index & 7) << 3) | (base & 7));
        self.code.extend(address.displacement.to_le_bytes());
    }

    fn register_form(&mut self, opcode: u8, reg: Reg, rm: Reg) {
        let (reg, rm) = (reg as u8, rm as u8);
        self.code.extend([
            0x48 | ((reg >> 3) << 2) | (rm >> 3),
            opcode,
            0xc0 | ((reg & 7) << 3) | (rm & 7),
        ]);
    }

    /// `REX.W opcode /r` with `[base + disp32]` as `r/m`.
    fn memory_form(&mut self, opcode: u8, reg: Reg, base: Reg, displacement: i32) {
        let (reg, base) = (reg as u8, base as u8);
        self.code.extend([
            0x48 | ((reg >> 3) << 2) | (base >> 3),
            opcode,
            0x80 | ((reg & 7) << 3) | (base & 7),
        ]);
        // RSP and R12 as a base are spelled with a SIB byte.
        if base & 7 == 4 {
            self.code.push(0x24);
        }
        self.code.extend(displacement.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assemble(build: impl FnOnce(&mut Assembler)) -> Vec<u8> {
        let mut assembler = Assembler::default();
        build(&mut assembler);
        assembler.finish().unwrap()
    }

    #[test]
    fn scalar_double_encodings_match_llvm() {
        // From clang and llvm-objdump (x86-64, Intel syntax).
        assert_eq!(assemble(|a| a.movq_to_xmm(0, Reg::Rax)), [0x66, 0x48, 0x0f, 0x6e, 0xc0]);
        assert_eq!(assemble(|a| a.movq_to_xmm(1, Reg::R13)), [0x66, 0x49, 0x0f, 0x6e, 0xcd]);
        assert_eq!(assemble(|a| a.movq_from_xmm(Reg::R15, 0)), [0x66, 0x49, 0x0f, 0x7e, 0xc7]);
        assert_eq!(assemble(|a| a.movq_from_xmm(Reg::Rdx, 0)), [0x66, 0x48, 0x0f, 0x7e, 0xc2]);
        assert_eq!(assemble(|a| a.movd_from_xmm(Reg::Rax, 0)), [0x66, 0x0f, 0x7e, 0xc0]);
        assert_eq!(assemble(|a| a.movd_from_xmm(Reg::R12, 0)), [0x66, 0x41, 0x0f, 0x7e, 0xc4]);
        for (opcode, name) in [(0x58, "addsd"), (0x59, "mulsd"), (0x5c, "subsd"), (0x5e, "divsd")] {
            assert_eq!(
                assemble(|a| a.scalar_double(opcode, 0, 1)),
                [0xf2, 0x0f, opcode, 0xc1],
                "{name}"
            );
        }
        assert_eq!(assemble(|a| a.scalar_double(0x5a, 0, 0)), [0xf2, 0x0f, 0x5a, 0xc0]);
        let at = Indexed { base: Reg::Rbx, index: Reg::Rcx, scale: 8, displacement: 0x100 };
        assert_eq!(
            assemble(|a| a.store_indexed(Size::Double, at, Reg::R9)),
            [0x4c, 0x89, 0x8c, 0xcb, 0, 1, 0, 0]
        );
    }

    #[test]
    fn encodings_follow_the_instruction_formats() {
        // Encoded by hand from the Intel manual (REX.W, ModRM, SIB).
        assert_eq!(assemble(|a| a.load(Reg::Rax, Reg::Rdi, 8)), [0x48, 0x8b, 0x87, 8, 0, 0, 0]);
        assert_eq!(
            assemble(|a| a.store(Reg::Rdi, 0x10, Reg::R9)),
            [0x4c, 0x89, 0x8f, 0x10, 0, 0, 0]
        );
        assert_eq!(
            assemble(|a| a.load(Reg::R10, Reg::R12, -8)),
            [0x4d, 0x8b, 0x94, 0x24, 0xf8, 0xff, 0xff, 0xff],
            "R12 base takes a SIB byte"
        );
        assert_eq!(assemble(|a| a.alu(Alu::Add, Reg::Rcx, Reg::Rdx)), [0x48, 0x01, 0xd1]);
        assert_eq!(assemble(|a| a.alu(Alu::Xor, Reg::R8, Reg::Rax)), [0x49, 0x31, 0xc0]);
        assert_eq!(assemble(|a| a.alu(Alu::Test, Reg::R11, Reg::R11)), [0x4d, 0x85, 0xdb]);
        assert_eq!(assemble(|a| a.mov(Reg::R15, Reg::R12)), [0x4d, 0x89, 0xe7]);
        assert_eq!(assemble(|a| a.mov_immediate(Reg::Rcx, 5)), [0xb9, 5, 0, 0, 0]);
        assert_eq!(assemble(|a| a.mov_immediate(Reg::R9, 5)), [0x41, 0xb9, 5, 0, 0, 0]);
        assert_eq!(
            assemble(|a| a.mov_immediate(Reg::R8, 0x1122_3344_5566_7788)),
            [0x49, 0xb8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11]
        );
        assert_eq!(assemble(|a| a.shift(Shift::Left, Reg::Rdx, 3)), [0x48, 0xc1, 0xe2, 3]);
        assert_eq!(
            assemble(|a| a.shift(Shift::RightArithmetic, Reg::R10, 63)),
            [0x49, 0xc1, 0xfa, 63]
        );
        assert_eq!(assemble(Assembler::ret), [0xc3]);
        assert_eq!(assemble(|a| a.imul(Reg::R9, Reg::R11)), [0x4d, 0x0f, 0xaf, 0xcb]);
    }

    #[test]
    fn extensions_compares_and_indexed_accesses() {
        let memory = Indexed { base: Reg::Rsi, index: Reg::Rcx, scale: 1, displacement: 0 };
        let slots = Indexed { base: Reg::Rdi, index: Reg::Rcx, scale: 8, displacement: 0x10 };
        assert_eq!(assemble(|a| a.sign_extend32(Reg::Rax, Reg::Rdx)), [0x48, 0x63, 0xc2]);
        assert_eq!(assemble(|a| a.zero_extend32(Reg::Rax, Reg::Rax)), [0x89, 0xc0]);
        assert_eq!(assemble(|a| a.zero_extend32(Reg::R8, Reg::R8)), [0x45, 0x89, 0xc0]);
        assert_eq!(assemble(|a| a.shift_by_cl(Shift::Left, Reg::Rdx)), [0x48, 0xd3, 0xe2]);
        assert_eq!(
            assemble(|a| a.and_immediate(Reg::Rcx, 0x7f)),
            [0x48, 0x81, 0xe1, 0x7f, 0, 0, 0]
        );
        // cmp rcx, 0x1000
        assert_eq!(
            assemble(|a| a.cmp_immediate(Reg::Rcx, 0x1000)),
            [0x48, 0x81, 0xf9, 0, 0x10, 0, 0]
        );
        assert_eq!(
            assemble(|a| a.set_if(Condition::Less, Reg::R8)),
            [0x0f, 0x9c, 0xc1, 0x4c, 0x0f, 0xb6, 0xc1]
        );
        assert_eq!(
            assemble(|a| a.load_indexed(Size::Byte, true, Reg::Rax, memory)),
            [0x48, 0x0f, 0xbe, 0x84, 0x0e, 0, 0, 0, 0]
        );
        assert_eq!(
            assemble(|a| a.load_indexed(Size::Word, false, Reg::R10, memory)),
            [0x44, 0x8b, 0x94, 0x0e, 0, 0, 0, 0]
        );
        assert_eq!(
            assemble(|a| a.load_indexed(Size::Double, false, Reg::Rdx, slots)),
            [0x48, 0x8b, 0x94, 0xcf, 0x10, 0, 0, 0]
        );
        assert_eq!(
            assemble(|a| a.store_indexed(Size::Byte, memory, Reg::Rdx)),
            [0x88, 0x94, 0x0e, 0, 0, 0, 0]
        );
        assert_eq!(
            assemble(|a| a.store_indexed(Size::Half, memory, Reg::R9)),
            [0x66, 0x44, 0x89, 0x8c, 0x0e, 0, 0, 0, 0]
        );
    }

    #[test]
    fn calls_and_indirect_jumps() {
        // call [rbp + 0x40] / jmp [rcx] / jmp [r11]
        assert_eq!(assemble(|a| a.call_through(Reg::Rbp, 0x40)), [0xff, 0x95, 0x40, 0, 0, 0]);
        assert_eq!(assemble(|a| a.jump_through(Reg::Rcx)), [0xff, 0x21]);
        assert_eq!(assemble(|a| a.jump_through(Reg::R11)), [0x41, 0xff, 0x23]);
        assert_eq!(
            assemble(|a| a.mov_immediate64(Reg::Rcx, 1)),
            [0x48, 0xb9, 1, 0, 0, 0, 0, 0, 0, 0]
        );
        // mov rsi, [rbp + 8]
        assert_eq!(assemble(|a| a.load(Reg::Rsi, Reg::Rbp, 8)), [0x48, 0x8b, 0xb5, 8, 0, 0, 0]);
    }

    #[test]
    fn jumps_are_resolved_in_both_directions() {
        let code = assemble(|a| {
            let (back, forward) = (a.label(), a.label());
            a.bind(back);
            a.jump_if(Condition::NotZero, forward); // 6 bytes: skips the jmp
            a.jump(back); // 5 bytes: back to offset 0
            a.bind(forward);
            a.ret();
        });
        assert_eq!(code, [0x0f, 0x85, 5, 0, 0, 0, 0xe9, 0xf5, 0xff, 0xff, 0xff, 0xc3]);
    }

    #[test]
    fn labels_must_be_bound_exactly_once() {
        let mut unbound = Assembler::default();
        let label = unbound.label();
        unbound.jump(label);
        assert_eq!(unbound.finish(), Err(AsmError::UnboundLabel));

        let mut twice = Assembler::default();
        let label = twice.label();
        twice.bind(label);
        twice.bind(label);
        assert_eq!(twice.finish(), Err(AsmError::DuplicateLabel));
    }
}
