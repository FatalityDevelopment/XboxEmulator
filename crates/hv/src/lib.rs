//! The Xbox's x86 code on the host CPU, through the Windows Hypervisor
//! Platform (WHPX): a partition with one virtual processor, the console's
//! RAM mapped into it, and every access to anything else (devices, ports)
//! coming back as an exit for the emulator to handle, with Windows'
//! instruction emulator decoding the access.
//!
//! `whp` holds the foreign calls (the only `unsafe` in the crate); the
//! rest, and the API, is safe.

#[cfg(windows)]
mod whp;

#[cfg(windows)]
pub use whp::{ExitContext, GuestMemory, Partition, present};

/// A hypervisor call that failed: what was asked, and the HRESULT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    /// The call.
    pub what: &'static str,
    /// Its result.
    pub code: i32,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let hint = match self.code as u32 {
            // ERROR_NOT_SUPPORTED, E_NOTIMPL, the hypervisor's own codes:
            // the feature is off.
            0x8007_0032 | 0x8000_4001 | 0xC035_0000..=0xC035_FFFF => {
                " (turn on Windows Hypervisor Platform in Windows Features and restart)"
            }
            _ => "",
        };
        write!(f, "{} failed: {:#010x}{hint}", self.what, self.code as u32)
    }
}

impl std::error::Error for Error {}

/// Why the virtual processor stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    /// An access to unmapped guest-physical memory at `gpa` (a write or a
    /// read): a device, or a page taken away.
    Memory {
        /// The address.
        gpa: u64,
        /// Whether it writes.
        write: bool,
    },
    /// IN, OUT, INS or OUTS on `port`.
    Io {
        /// The port.
        port: u16,
    },
    /// CPUID with EAX and ECX.
    Cpuid {
        /// The leaf.
        eax: u32,
        /// The subleaf.
        ecx: u32,
    },
    /// RDMSR or WRMSR (`value` is EDX:EAX for a write).
    Msr {
        /// The MSR.
        msr: u32,
        /// Whether it writes.
        write: bool,
        /// The value written.
        value: u64,
    },
    /// RDTSC.
    Rdtsc,
    /// HLT.
    Halt,
    /// The processor can take an interrupt (asked for with
    /// [`Partition::want_interrupt_window`]).
    InterruptWindow,
    /// [`Partition::cancel`] was called.
    Canceled,
    /// An exception the partition asked to see.
    Exception {
        /// The vector.
        vector: u8,
        /// Its error code.
        error: u32,
    },
    /// The processor shut down (a triple fault).
    TripleFault,
    /// Anything else (the raw reason).
    Other(i32),
}

/// A segment register as the hypervisor holds it: the attributes are the
/// descriptor's access byte in bits 0–7, then AVL, L, D/B and G in bits
/// 12–15.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SegmentReg {
    /// The base.
    pub base: u32,
    /// The limit, in bytes.
    pub limit: u32,
    /// The selector.
    pub selector: u16,
    /// The attributes.
    pub attributes: u16,
}

/// The x87 state (FXSAVE's layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FpState {
    /// The control word.
    pub fcw: u16,
    /// The status word.
    pub fsw: u16,
    /// The abridged tag word (a bit per physical register, set if full).
    pub ftw: u8,
    /// The last instruction's opcode.
    pub fop: u16,
    /// The last instruction's EIP.
    pub fip: u32,
    /// Its CS.
    pub fcs: u16,
    /// The last data pointer.
    pub fdp: u32,
    /// Its selector.
    pub fds: u16,
    /// ST(0) to ST(7): significand, then sign and exponent.
    pub st: [(u64, u16); 8],
}

/// The virtual processor's state (32-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VcpuState {
    /// EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI.
    pub gprs: [u32; 8],
    /// EIP.
    pub eip: u32,
    /// EFLAGS.
    pub eflags: u32,
    /// ES, CS, SS, DS, FS, GS.
    pub segs: [SegmentReg; 6],
    /// LDTR.
    pub ldtr: SegmentReg,
    /// TR.
    pub tr: SegmentReg,
    /// GDTR: base and limit.
    pub gdtr: (u32, u16),
    /// IDTR: base and limit.
    pub idtr: (u32, u16),
    /// CR0, CR2, CR3, CR4.
    pub cr: [u32; 4],
    /// DR0–DR3, DR6, DR7.
    pub dr: [u32; 6],
    /// The x87 state.
    pub fp: FpState,
    /// MXCSR.
    pub mxcsr: u32,
    /// XMM0–XMM7.
    pub xmm: [u128; 8],
    /// SYSENTER_CS, SYSENTER_ESP, SYSENTER_EIP.
    pub sysenter: [u64; 3],
    /// In an interrupt shadow.
    pub shadow: bool,
}

/// What the guest reaches outside RAM: the console's devices.
pub trait Devices {
    /// Reads `data.len()` bytes at guest-physical `gpa`.
    fn read(&mut self, gpa: u64, data: &mut [u8]);
    /// Writes `data` at guest-physical `gpa`.
    fn write(&mut self, gpa: u64, data: &[u8]);
    /// IN of `size` bytes from `port`.
    fn port_in(&mut self, port: u16, size: u8) -> u32;
    /// OUT of `size` bytes of `value` to `port`.
    fn port_out(&mut self, port: u16, size: u8, value: u32);
}
