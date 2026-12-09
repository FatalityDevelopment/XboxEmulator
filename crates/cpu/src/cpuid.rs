//! CPUID: what the Xbox's Pentium III reports.
//!
//! The Xbox CPU is a Coppermine-core Pentium III with a 128 KiB L2 cache
//! (family 6, model 8). The stepping and cache descriptors below follow
//! the Intel documentation for that core; check them against a real
//! console's CPUID dump when one is available.
//!
//! Reference: Intel SDM volume 2, "CPUID"; Intel AP-485 "Processor
//! Identification and the CPUID Instruction".

/// Family 6, model 8, stepping 3 (also left in EDX at reset).
pub(crate) const SIGNATURE: u32 = 0x0683;

/// Leaf 1 EDX: FPU, VME, DE, PSE, TSC, MSR, PAE, MCE, CX8, SEP, MTRR, PGE,
/// MCA, CMOV, PAT, PSE-36, MMX, FXSR, SSE. No local APIC is enabled on the
/// Xbox.
const FEATURES: u32 = (1 << 0)
    | (1 << 1)
    | (1 << 2)
    | (1 << 3)
    | (1 << 4)
    | (1 << 5)
    | (1 << 6)
    | (1 << 7)
    | (1 << 8)
    | (1 << 11)
    | (1 << 12)
    | (1 << 13)
    | (1 << 14)
    | (1 << 15)
    | (1 << 16)
    | (1 << 17)
    | (1 << 23)
    | (1 << 24)
    | (1 << 25);

/// EAX, EBX, ECX, EDX for leaf `eax`.
pub(crate) fn cpuid(eax: u32) -> [u32; 4] {
    match eax {
        // Highest leaf 2, "GenuineIntel".
        0 => [2, 0x756E_6547, 0x6C65_746E, 0x4965_6E69],
        1 => [SIGNATURE, 0, 0, FEATURES],
        // Cache and TLB descriptors: one iteration; instruction TLBs 01h,
        // 02h, data TLBs 03h, 04h, 16 KiB L1 I 08h, 16 KiB L1 D 0Ch,
        // 128 KiB L2 41h.
        2 => [0x0302_0101, 0, 0, 0x0C04_0841],
        // Leaves above the highest return the highest one's data.
        _ => cpuid(2),
    }
}
