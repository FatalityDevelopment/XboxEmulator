//! Model-specific registers.
//!
//! Only the time-stamp counter has behaviour here; the others the Pentium
//! III has (MTRRs, PAT, SYSENTER, machine check, performance counters,
//! microcode) are stored so the kernel can program and read them back. An
//! MSR the Pentium III does not have raises #GP.
//!
//! Reference: Intel SDM volume 4, "MSRs in the P6 Family Processors".

use std::collections::BTreeMap;

/// The time-stamp counter.
pub(crate) const TSC: u32 = 0x10;
/// PAT's reset value.
const PAT_RESET: u64 = 0x0007_0406_0007_0406;

/// The stored MSRs.
#[derive(Debug, Clone)]
pub(crate) struct Msrs {
    values: BTreeMap<u32, u64>,
    /// RDTSC returns the cycle count plus this.
    pub(crate) tsc_offset: u64,
}

impl Msrs {
    pub(crate) fn new() -> Self {
        Self { values: BTreeMap::new(), tsc_offset: 0 }
    }

    /// Whether the Pentium III has `msr`.
    fn exists(msr: u32) -> bool {
        matches!(msr,
            0x00 | 0x01             // machine check address/type
            | 0x10                  // TSC
            | 0x17                  // platform ID
            | 0x1B                  // APIC base
            | 0x2A                  // power-on configuration
            | 0x79                  // microcode update trigger
            | 0x88..=0x8B           // L2 control / microcode signature
            | 0xC1 | 0xC2           // performance counters
            | 0xFE                  // MTRR capabilities
            | 0x116..=0x11E         // L2 cache control
            | 0x174..=0x176         // SYSENTER CS/ESP/EIP
            | 0x179..=0x17B         // machine check global
            | 0x186 | 0x187         // performance event select
            | 0x1D9..=0x1DE         // debug control, last branch/exception
            | 0x200..=0x20F         // variable MTRRs
            | 0x250 | 0x258 | 0x259 | 0x268..=0x26F // fixed MTRRs
            | 0x277                 // PAT
            | 0x2FF                 // MTRR default type
            | 0x400..=0x413         // machine check banks
        )
    }

    /// Reads `msr` (not the TSC), or `None` when it does not exist.
    pub(crate) fn read(&self, msr: u32) -> Option<u64> {
        if !Self::exists(msr) {
            return None;
        }
        let default = match msr {
            0x277 => PAT_RESET,
            // Variable MTRR count 8, fixed MTRRs and write-combining.
            0xFE => 0x508,
            _ => 0,
        };
        Some(self.values.get(&msr).copied().unwrap_or(default))
    }

    /// Writes `msr` (not the TSC); false when it does not exist.
    pub(crate) fn write(&mut self, msr: u32, value: u64) -> bool {
        if !Self::exists(msr) || msr == 0xFE {
            return false;
        }
        self.values.insert(msr, value);
        true
    }
}

xbox_state::fields!(Msrs { values, tsc_offset });
