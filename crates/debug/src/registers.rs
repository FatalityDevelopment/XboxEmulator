//! The CPU's registers as a debugger sees them, by protocol id: the
//! general registers, EIP and EFLAGS, the segment registers with their
//! bases, the control and debug registers, the x87 stack and its control,
//! status and tag words, MMX and SSE.
//!
//! Values are little-endian bytes of the register's width (ST0–ST7 are
//! 80 bits: the significand, then sign and exponent; XMM is 128 bits).

use xbox_cpu::{Arch, Seg, Segment};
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
    /// Floating point (x87).
    Float,
    /// Vector (MMX, SSE).
    Vector,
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
    /// Whether a debugger may write it.
    pub writable: bool,
}

const fn r(id: &'static str, group: &'static str, bits: u32, kind: Kind) -> RegisterInfo {
    RegisterInfo { id, group, bits, kind, writable: true }
}

const fn ro(id: &'static str, group: &'static str, bits: u32, kind: Kind) -> RegisterInfo {
    RegisterInfo { id, group, bits, kind, writable: false }
}

/// The register groups: (id, name), in Describe's order.
pub const GROUPS: [(&str, &str); 9] = [
    ("gpr", "General"),
    ("pc", "Program counter"),
    ("flags", "Flags"),
    ("segments", "Segments"),
    ("control", "Control"),
    ("debug", "Debug"),
    ("x87", "x87"),
    ("mmx", "MMX"),
    ("sse", "SSE"),
];

/// Every register, grouped as [`GROUPS`].
pub const REGISTERS: [RegisterInfo; 69] = [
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
    ro("es.base", "segments", 32, Kind::Control),
    ro("cs.base", "segments", 32, Kind::Control),
    ro("ss.base", "segments", 32, Kind::Control),
    ro("ds.base", "segments", 32, Kind::Control),
    ro("fs.base", "segments", 32, Kind::Control),
    ro("gs.base", "segments", 32, Kind::Control),
    ro("gdtr.base", "segments", 32, Kind::Control),
    ro("gdtr.limit", "segments", 16, Kind::Control),
    ro("idtr.base", "segments", 32, Kind::Control),
    ro("idtr.limit", "segments", 16, Kind::Control),
    r("cr0", "control", 32, Kind::Control),
    // CR2 only reports the last page fault's address.
    ro("cr2", "control", 32, Kind::Control),
    r("cr3", "control", 32, Kind::Control),
    r("cr4", "control", 32, Kind::Control),
    r("dr0", "debug", 32, Kind::Control),
    r("dr1", "debug", 32, Kind::Control),
    r("dr2", "debug", 32, Kind::Control),
    r("dr3", "debug", 32, Kind::Control),
    r("dr6", "debug", 32, Kind::Control),
    r("dr7", "debug", 32, Kind::Control),
    r("st0", "x87", 80, Kind::Float),
    r("st1", "x87", 80, Kind::Float),
    r("st2", "x87", 80, Kind::Float),
    r("st3", "x87", 80, Kind::Float),
    r("st4", "x87", 80, Kind::Float),
    r("st5", "x87", 80, Kind::Float),
    r("st6", "x87", 80, Kind::Float),
    r("st7", "x87", 80, Kind::Float),
    r("fcw", "x87", 16, Kind::Control),
    r("fsw", "x87", 16, Kind::Flags),
    r("ftw", "x87", 8, Kind::Control),
    ro("fop", "x87", 16, Kind::Control),
    ro("fip", "x87", 32, Kind::Control),
    ro("fdp", "x87", 32, Kind::Control),
    r("mm0", "mmx", 64, Kind::Vector),
    r("mm1", "mmx", 64, Kind::Vector),
    r("mm2", "mmx", 64, Kind::Vector),
    r("mm3", "mmx", 64, Kind::Vector),
    r("mm4", "mmx", 64, Kind::Vector),
    r("mm5", "mmx", 64, Kind::Vector),
    r("mm6", "mmx", 64, Kind::Vector),
    r("mm7", "mmx", 64, Kind::Vector),
    r("xmm0", "sse", 128, Kind::Vector),
    r("xmm1", "sse", 128, Kind::Vector),
    r("xmm2", "sse", 128, Kind::Vector),
    r("xmm3", "sse", 128, Kind::Vector),
    r("xmm4", "sse", 128, Kind::Vector),
    r("xmm5", "sse", 128, Kind::Vector),
    r("xmm6", "sse", 128, Kind::Vector),
    r("xmm7", "sse", 128, Kind::Vector),
    r("mxcsr", "sse", 32, Kind::Control),
    // Not a register of its own: x87 TOP, for reading ST against MMX.
    ro("ftop", "x87", 8, Kind::Control),
    ro("tsc", "control", 64, Kind::Control),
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

/// The register with id `id`.
#[must_use]
pub fn register(id: &str) -> Option<&'static RegisterInfo> {
    REGISTERS.iter().find(|r| r.id == id)
}

fn index(id: &str, prefix: &str, n: usize) -> Option<usize> {
    id.strip_prefix(prefix)?.parse().ok().filter(|&i| i < n)
}

fn gpr(id: &str) -> Option<usize> {
    ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"].iter().position(|r| *r == id)
}

fn seg(id: &str) -> Option<Seg> {
    ["es", "cs", "ss", "ds", "fs", "gs"]
        .iter()
        .position(|r| *r == id)
        .and_then(|i| Seg::from_index(i as u8))
}

fn dr(id: &str) -> Option<usize> {
    index(id, "dr", 8).filter(|&i| !matches!(i, 4 | 5))
}

/// x87 TOP from the status word.
fn top(a: &Arch) -> usize {
    usize::from((a.x87.sw >> 11) & 7)
}

/// The 80-bit register: significand, then sign and exponent.
fn f80_bytes((m, se): (u64, u16)) -> Vec<u8> {
    let mut b = m.to_le_bytes().to_vec();
    b.extend_from_slice(&se.to_le_bytes());
    b
}

/// The low `n` bytes of `bytes`, zero-padded.
fn take<const N: usize>(bytes: &[u8]) -> [u8; N] {
    let mut out = [0; N];
    let n = bytes.len().min(N);
    out[..n].copy_from_slice(&bytes[..n]);
    out
}

/// A register's value as little-endian bytes of its width, or `None` for
/// an unknown id.
#[must_use]
pub fn read_register(x: &Xbox, id: &str) -> Option<Vec<u8>> {
    let info = register(id)?;
    let a = x.cpu.arch();
    let word = |v: u64| v.to_le_bytes()[..(info.bits as usize).div_ceil(8)].to_vec();
    if let Some(i) = gpr(id) {
        return Some(word(a.regs[i].into()));
    }
    if let Some(s) = seg(id) {
        return Some(word(a.segs[s as usize].selector.into()));
    }
    if let Some(s) = id.strip_suffix(".base").and_then(seg) {
        return Some(word(a.segs[s as usize].base.into()));
    }
    if let Some(i) = dr(id) {
        return Some(word(a.dr[i].into()));
    }
    if let Some(i) = index(id, "st", 8) {
        return Some(f80_bytes(a.x87.st[i]));
    }
    if let Some(i) = index(id, "mm", 8) {
        // MMX register i is physical register i: ST((i - TOP) mod 8).
        return Some(word(a.x87.st[(i + 8 - top(&a)) & 7].0));
    }
    if let Some(i) = index(id, "xmm", 8) {
        return Some(a.xmm[i].to_le_bytes().to_vec());
    }
    let v: u64 = match id {
        "eip" => a.eip.into(),
        "eflags" => a.eflags.into(),
        "gdtr.base" => a.gdtr.base.into(),
        "gdtr.limit" => a.gdtr.limit.into(),
        "idtr.base" => a.idtr.base.into(),
        "idtr.limit" => a.idtr.limit.into(),
        "cr0" => a.cr[0].into(),
        "cr2" => a.cr[1].into(),
        "cr3" => a.cr[2].into(),
        "cr4" => a.cr[3].into(),
        "fcw" => a.x87.cw.into(),
        "fsw" => a.x87.sw.into(),
        "ftw" => a.x87.tags.into(),
        "fop" => a.x87.fop.into(),
        "fip" => a.x87.fip.into(),
        "fdp" => a.x87.fdp.into(),
        "ftop" => top(&a) as u64,
        "mxcsr" => a.mxcsr.into(),
        "tsc" => a.tsc,
        _ => return None,
    };
    Some(word(v))
}

/// A register as a number, when it fits in 64 bits.
#[must_use]
pub fn register_u64(bytes: &[u8]) -> Option<u64> {
    (bytes.len() <= 8).then(|| u64::from_le_bytes(take::<8>(bytes)))
}

/// Writes a register from little-endian `bytes` (missing high bytes are
/// zero); false for an unknown or read-only id. A segment write changes
/// only the selector (the descriptor cache stays, as a debugger poking
/// the visible register expects), except in real mode, where the base
/// follows.
pub fn write_register(x: &mut Xbox, id: &str, bytes: &[u8]) -> bool {
    let Some(info) = register(id) else { return false };
    if !info.writable {
        return false;
    }
    let v64 = u64::from_le_bytes(take::<8>(bytes));
    let v = v64 as u32;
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
        _ => {
            // The rest through the architectural state.
            let mut a = x.cpu.arch();
            if let Some(i) = dr(id) {
                a.dr[i] = v;
            } else if let Some(i) = index(id, "st", 8) {
                let b = take::<10>(bytes);
                a.x87.st[i] = (u64::from_le_bytes(take::<8>(&b)), u16::from_le_bytes([b[8], b[9]]));
            } else if let Some(i) = index(id, "mm", 8) {
                // Writing MMX sets the exponent to all ones, as MOVQ does.
                a.x87.st[(i + 8 - top(&a)) & 7] = (v64, 0xFFFF);
            } else if let Some(i) = index(id, "xmm", 8) {
                a.xmm[i] = u128::from_le_bytes(take::<16>(bytes));
            } else {
                match id {
                    "fcw" => a.x87.cw = v as u16,
                    "fsw" => a.x87.sw = v as u16,
                    "ftw" => a.x87.tags = v as u8,
                    "mxcsr" => a.mxcsr = v,
                    _ => return false,
                }
            }
            x.cpu.set_arch(&a);
        }
    }
    true
}
