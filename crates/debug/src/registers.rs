//! The CPU's registers as a debugger sees them, by protocol id.

use xbox_cpu::{Seg, Segment};
use xbox_system::Xbox;

/// What kind of register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// General purpose.
    General,
    /// The program counter.
    Pc,
    /// The stack pointer.
    Sp,
    /// Flags.
    Flags,
    /// Control and segment registers.
    Control,
}

/// A register's description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisterInfo {
    /// Its id (and name).
    pub id: &'static str,
    /// Its group id.
    pub group: &'static str,
    /// Width in bits.
    pub bits: u32,
    /// Its kind.
    pub kind: Kind,
}

const fn r(id: &'static str, group: &'static str, bits: u32, kind: Kind) -> RegisterInfo {
    RegisterInfo { id, group, bits, kind }
}

/// Every register, grouped (`gpr`, `pc`, `flags`, `segments`, `control`).
pub const REGISTERS: [RegisterInfo; 20] = [
    r("eax", "gpr", 32, Kind::General),
    r("ecx", "gpr", 32, Kind::General),
    r("edx", "gpr", 32, Kind::General),
    r("ebx", "gpr", 32, Kind::General),
    r("esp", "gpr", 32, Kind::Sp),
    r("ebp", "gpr", 32, Kind::General),
    r("esi", "gpr", 32, Kind::General),
    r("edi", "gpr", 32, Kind::General),
    r("eip", "pc", 32, Kind::Pc),
    r("eflags", "flags", 32, Kind::Flags),
    r("es", "segments", 16, Kind::Control),
    r("cs", "segments", 16, Kind::Control),
    r("ss", "segments", 16, Kind::Control),
    r("ds", "segments", 16, Kind::Control),
    r("fs", "segments", 16, Kind::Control),
    r("gs", "segments", 16, Kind::Control),
    r("cr0", "control", 32, Kind::Control),
    r("cr2", "control", 32, Kind::Control),
    r("cr3", "control", 32, Kind::Control),
    r("cr4", "control", 32, Kind::Control),
];

/// The EFLAGS fields for Describe: (name, bit).
pub const EFLAGS_FIELDS: [(&str, u32); 9] = [
    ("CF", 0),
    ("PF", 2),
    ("AF", 4),
    ("ZF", 6),
    ("SF", 7),
    ("TF", 8),
    ("IF", 9),
    ("DF", 10),
    ("OF", 11),
];

fn gpr(id: &str) -> Option<usize> {
    ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"].iter().position(|r| *r == id)
}

fn seg(id: &str) -> Option<Seg> {
    ["es", "cs", "ss", "ds", "fs", "gs"]
        .iter()
        .position(|r| *r == id)
        .and_then(|i| Seg::from_index(i as u8))
}

/// A register's value, or `None` for an unknown id.
#[must_use]
pub fn read_register(x: &Xbox, id: &str) -> Option<u32> {
    if let Some(i) = gpr(id) {
        return Some(x.cpu.reg(i));
    }
    if let Some(s) = seg(id) {
        return Some(u32::from(x.cpu.segment(s).selector));
    }
    Some(match id {
        "eip" => x.cpu.eip(),
        "eflags" => x.cpu.eflags(),
        "cr0" => x.cpu.cr0(),
        "cr2" => x.cpu.cr2(),
        "cr3" => x.cpu.cr3(),
        "cr4" => x.cpu.cr4(),
        _ => return None,
    })
}

/// Writes a register; false for an unknown id. A segment write changes
/// only the selector (the descriptor cache stays, as a debugger poking
/// the visible register expects), except in real mode, where the base
/// follows.
pub fn write_register(x: &mut Xbox, id: &str, v: u32) -> bool {
    if let Some(i) = gpr(id) {
        x.cpu.set_reg(i, v);
        return true;
    }
    if let Some(s) = seg(id) {
        let old = *x.cpu.segment(s);
        let real = x.cpu.cr0() & xbox_cpu::cr0::PE == 0;
        let base = if real { (v & 0xFFFF) << 4 } else { old.base };
        x.cpu.set_segment(s, Segment { selector: v as u16, base, ..old });
        return true;
    }
    match id {
        "eip" => x.cpu.set_eip(v),
        "eflags" => x.cpu.set_eflags(v),
        "cr0" => x.cpu.set_cr0(v),
        "cr3" => x.cpu.set_cr3(v),
        "cr4" => x.cpu.set_cr4(v),
        _ => return false,
    }
    true
}
