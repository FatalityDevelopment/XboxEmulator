//! The architectural state, for another engine to run the CPU (the
//! hypervisor backend): everything a program can see, none of the
//! emulator's caches.

use crate::cpu::Cpu;
use crate::segment::{DescriptorTable, Segment};
use crate::x87::f80::F80;

/// The x87 state, as FXSAVE lays it out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct X87 {
    /// The control word.
    pub cw: u16,
    /// The status word, TOP included.
    pub sw: u16,
    /// The abridged tag word: a bit per physical register, set if full.
    pub tags: u8,
    /// The last instruction's opcode (11 bits), CS:EIP and DS:offset.
    pub fop: u16,
    /// See [`X87::fop`].
    pub fip: u32,
    /// See [`X87::fop`].
    pub fcs: u16,
    /// See [`X87::fop`].
    pub fdp: u32,
    /// See [`X87::fop`].
    pub fds: u16,
    /// ST(0) to ST(7) (stack order): significand, then sign and exponent.
    pub st: [(u64, u16); 8],
}

/// Everything a program can see of the CPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arch {
    /// EAX to EDI ([`crate::reg`] order).
    pub regs: [u32; 8],
    /// EIP.
    pub eip: u32,
    /// EFLAGS.
    pub eflags: u32,
    /// ES, CS, SS, DS, FS, GS ([`crate::Seg`] order).
    pub segs: [Segment; 6],
    /// LDTR and TR.
    pub ldtr: Segment,
    /// See [`Arch::ldtr`].
    pub tr: Segment,
    /// GDTR and IDTR.
    pub gdtr: DescriptorTable,
    /// See [`Arch::gdtr`].
    pub idtr: DescriptorTable,
    /// CR0, CR2, CR3, CR4.
    pub cr: [u32; 4],
    /// DR0 to DR7.
    pub dr: [u32; 8],
    /// The x87 (and MMX) state.
    pub x87: X87,
    /// XMM0 to XMM7.
    pub xmm: [u128; 8],
    /// MXCSR.
    pub mxcsr: u32,
    /// The time stamp counter.
    pub tsc: u64,
    /// SYSENTER_CS, SYSENTER_ESP, SYSENTER_EIP.
    pub sysenter: [u64; 3],
    /// Halted (HLT, waiting for an interrupt).
    pub halted: bool,
    /// In an interrupt shadow (after STI or MOV SS).
    pub shadow: bool,
}

impl Cpu {
    /// The architectural state.
    #[must_use]
    pub fn arch(&self) -> Arch {
        let f = &self.fpu;
        let msr = |m: u32| self.msrs.read(m).unwrap_or(0);
        Arch {
            regs: self.regs,
            eip: self.eip,
            eflags: self.flags.get(),
            segs: self.segs,
            ldtr: self.ldtr,
            tr: self.tr,
            gdtr: self.gdtr,
            idtr: self.idtr,
            cr: [self.cr0, self.cr2, self.cr3, self.cr4],
            dr: self.dr,
            x87: X87 {
                cw: f.cw,
                sw: f.status(),
                tags: !f.empty,
                fop: f.fop,
                fip: f.fip,
                fcs: f.fcs,
                fdp: f.fdp,
                fds: f.fds,
                st: std::array::from_fn(|i| {
                    let r = f.regs[(usize::from(f.top) + i) & 7];
                    (r.m, r.se)
                }),
            },
            xmm: self.sse.xmm,
            mxcsr: self.sse.mxcsr,
            tsc: self.tsc(),
            sysenter: [msr(0x174), msr(0x175), msr(0x176)],
            halted: self.halted,
            shadow: self.shadow,
        }
    }

    /// Takes on `a`, as the engine that ran the CPU left it. The caches go:
    /// the TLB and the fetch window (memory may have changed; the bus's
    /// RAM epoch tells compiled code).
    pub fn set_arch(&mut self, a: &Arch) {
        self.regs = a.regs;
        self.eip = a.eip;
        self.flags.set(a.eflags);
        self.segs = a.segs;
        self.ldtr = a.ldtr;
        self.tr = a.tr;
        self.gdtr = a.gdtr;
        self.idtr = a.idtr;
        [self.cr0, self.cr2, self.cr3, self.cr4] = a.cr;
        self.dr = a.dr;
        let x = &a.x87;
        let top = ((x.sw >> 11) & 7) as u8;
        let f = &mut self.fpu;
        f.cw = x.cw;
        f.top = top;
        f.sw = x.sw & !crate::x87::sw::TOP;
        f.empty = !x.tags;
        (f.fop, f.fip, f.fcs, f.fdp, f.fds) = (x.fop, x.fip, x.fcs, x.fdp, x.fds);
        for (i, &(m, se)) in x.st.iter().enumerate() {
            f.regs[(usize::from(top) + i) & 7] = F80 { se, m };
        }
        self.sse.xmm = a.xmm;
        self.sse.mxcsr = a.mxcsr;
        self.msrs.tsc_offset = a.tsc.wrapping_sub(self.cycles);
        for (k, &v) in a.sysenter.iter().enumerate() {
            self.msrs.write(0x174 + k as u32, v);
        }
        self.halted = a.halted;
        self.shadow = a.shadow;
        self.cpl = if self.protected() { (self.segs[1].selector & 3) as u8 } else { 0 };
        self.tlb.flush(false);
        self.fetch.len = 0;
    }

    /// CPUID's answer for leaf `eax` (the Pentium III's).
    #[must_use]
    pub fn cpuid_leaf(eax: u32) -> [u32; 4] {
        crate::cpuid::cpuid(eax)
    }

    /// RDMSR of `msr`: its value, or `None` (#GP).
    #[must_use]
    pub fn read_msr(&self, msr: u32) -> Option<u64> {
        if msr == crate::msr::TSC { Some(self.tsc()) } else { self.msrs.read(msr) }
    }

    /// WRMSR; false if `msr` cannot be written (#GP).
    pub fn write_msr(&mut self, msr: u32, value: u64) -> bool {
        if msr == crate::msr::TSC {
            self.msrs.tsc_offset = value.wrapping_sub(self.cycles);
            true
        } else {
            self.msrs.write(msr, value)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Cpu, Seg, Segment, cr0};

    #[test]
    fn the_state_goes_out_and_back_unchanged() {
        let mut cpu = Cpu::new();
        for r in 0..8 {
            cpu.set_reg(r, 0x1111_1111 * (r as u32 + 1));
        }
        let flat = |access| Segment {
            selector: 8,
            base: 0,
            limit: u32::MAX,
            access,
            big: true,
            usable: true,
        };
        cpu.set_cr0(cr0::PE | cr0::PG);
        cpu.set_segment(Seg::Cs, flat(0x9B));
        cpu.set_segment(Seg::Ds, flat(0x93));
        cpu.set_cr3(0x1000);
        cpu.fpu.regs[3] = crate::x87::f80::F80::from_f64(2.5);
        cpu.fpu.top = 3;
        cpu.fpu.empty = 0xF7;
        cpu.sse.xmm[5] = 0x0123_4567_89AB_CDEF_0011_2233_4455_6677;
        cpu.write_msr(0x174, 0x10);
        let a = cpu.arch();
        assert_eq!(a.x87.st[0], (cpu.fpu.regs[3].m, cpu.fpu.regs[3].se));
        assert_eq!(a.x87.tags, 0x08);
        let mut other = Cpu::new();
        other.set_arch(&a);
        assert_eq!(other.arch(), a);
        assert_eq!(other.cpl(), 0);
    }
}
