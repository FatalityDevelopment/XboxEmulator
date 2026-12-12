//! The Windows Hypervisor Platform's calls, behind a safe API: the only
//! `unsafe` code of the crate. Every block says why it is sound; the rest
//! of the crate and its users see plain Rust types.
#![allow(unsafe_code)]

use std::ffi::c_void;

use windows_sys::Win32::System::Hypervisor as hv;
use windows_sys::Win32::System::Memory as mem;

use crate::{Devices, Error, Exit, FpState, SegmentReg, VcpuState};

/// A register value on a 16-byte boundary, as WHPX's headers declare
/// them (the bindings do not, and the platform faults on misaligned ones).
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
struct Aligned(hv::WHV_REGISTER_VALUE);

/// The most register values one call passes.
const MOST: usize = 64;

/// An exit context on a 16-byte boundary (see [`Aligned`]).
#[repr(C, align(16))]
#[derive(Default)]
struct AlignedExit(hv::WHV_RUN_VP_EXIT_CONTEXT);

fn check(what: &'static str, code: i32) -> Result<(), Error> {
    if code < 0 { Err(Error { what, code }) } else { Ok(()) }
}

/// Whether the hypervisor is there.
///
/// # Errors
///
/// If WHPX cannot even be asked (the platform's DLL is missing).
pub fn present() -> Result<bool, Error> {
    let mut present: i32 = 0;
    let mut written = 0u32;
    // SAFETY: the buffer is a BOOL-sized local, its size given.
    let r = unsafe {
        hv::WHvGetCapability(
            hv::WHvCapabilityCodeHypervisorPresent,
            (&raw mut present).cast::<c_void>(),
            4,
            &raw mut written,
        )
    };
    check("WHvGetCapability", r)?;
    Ok(present != 0)
}

/// The extended exits the host offers (`WHV_EXTENDED_VM_EXITS` bits).
fn extended_exits() -> u64 {
    let mut exits: u64 = 0;
    let mut written = 0u32;
    // SAFETY: a u64 buffer, its size given.
    let r = unsafe {
        hv::WHvGetCapability(
            hv::WHvCapabilityCodeExtendedVmExits,
            (&raw mut exits).cast::<c_void>(),
            8,
            &raw mut written,
        )
    };
    if r < 0 { 0 } else { exits }
}

/// Page-aligned host memory for guest RAM or ROM, zeroed.
pub struct GuestMemory {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the memory is owned by this value alone (like a Box<[u8]>).
unsafe impl Send for GuestMemory {}

impl GuestMemory {
    /// `len` bytes (rounded up to pages).
    ///
    /// # Panics
    ///
    /// If the host has no memory for it.
    #[must_use]
    pub fn new(len: usize) -> Self {
        let len = len.next_multiple_of(4096).max(4096);
        // SAFETY: a fresh reservation; checked for null below.
        let ptr = unsafe {
            mem::VirtualAlloc(
                std::ptr::null(),
                len,
                mem::MEM_COMMIT | mem::MEM_RESERVE,
                mem::PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!ptr.is_null(), "VirtualAlloc of {len} bytes failed");
        Self { ptr, len }
    }

    /// The bytes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is `len` committed bytes owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// The bytes.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, borrowed mutably through `self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Its length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Never: at least a page.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }
}

impl Drop for GuestMemory {
    fn drop(&mut self) {
        // SAFETY: allocated by VirtualAlloc in `new`; released once.
        unsafe { mem::VirtualFree(self.ptr.cast(), 0, mem::MEM_RELEASE) };
    }
}

/// The raw exit, kept for the instruction emulator.
#[repr(C, align(16))]
pub struct ExitContext(hv::WHV_RUN_VP_EXIT_CONTEXT);

impl ExitContext {
    /// EIP of the instruction that exited.
    #[must_use]
    pub fn rip(&self) -> u64 {
        self.0.VpContext.Rip
    }

    /// RFLAGS when it exited.
    #[must_use]
    pub fn rflags(&self) -> u64 {
        self.0.VpContext.Rflags
    }

    /// The exiting instruction's length (CPUID, RDMSR, WRMSR, RDTSC).
    #[must_use]
    pub fn instruction_length(&self) -> u64 {
        u64::from(self.0.VpContext._bitfield & 0xF)
    }

    /// Whether an injected interrupt is still waiting to be delivered
    /// (another must not be injected over it).
    #[must_use]
    pub fn interruption_pending(&self) -> bool {
        // SAFETY: the execution state as its u16; bit 6 is
        // InterruptionPending.
        let state = unsafe { self.0.VpContext.ExecutionState.AsUINT16 };
        state & (1 << 6) != 0
    }

    /// Whether the processor was in an interrupt shadow.
    #[must_use]
    pub fn interrupt_shadow(&self) -> bool {
        // SAFETY: the execution state as its u16; bit 12 is InterruptShadow.
        let state = unsafe { self.0.VpContext.ExecutionState.AsUINT16 };
        state & (1 << 12) != 0
    }
}

/// Register names, in [`VcpuState`] order.
const STATE_NAMES: [hv::WHV_REGISTER_NAME; 50] = [
    hv::WHvX64RegisterRax,
    hv::WHvX64RegisterRcx,
    hv::WHvX64RegisterRdx,
    hv::WHvX64RegisterRbx,
    hv::WHvX64RegisterRsp,
    hv::WHvX64RegisterRbp,
    hv::WHvX64RegisterRsi,
    hv::WHvX64RegisterRdi,
    hv::WHvX64RegisterRip,
    hv::WHvX64RegisterRflags,
    hv::WHvX64RegisterEs,
    hv::WHvX64RegisterCs,
    hv::WHvX64RegisterSs,
    hv::WHvX64RegisterDs,
    hv::WHvX64RegisterFs,
    hv::WHvX64RegisterGs,
    hv::WHvX64RegisterLdtr,
    hv::WHvX64RegisterTr,
    hv::WHvX64RegisterGdtr,
    hv::WHvX64RegisterIdtr,
    hv::WHvX64RegisterCr0,
    hv::WHvX64RegisterCr2,
    hv::WHvX64RegisterCr3,
    hv::WHvX64RegisterCr4,
    hv::WHvX64RegisterDr0,
    hv::WHvX64RegisterDr1,
    hv::WHvX64RegisterDr2,
    hv::WHvX64RegisterDr3,
    hv::WHvX64RegisterDr6,
    hv::WHvX64RegisterDr7,
    hv::WHvX64RegisterFpControlStatus,
    hv::WHvX64RegisterXmmControlStatus,
    hv::WHvX64RegisterFpMmx0,
    hv::WHvX64RegisterFpMmx1,
    hv::WHvX64RegisterFpMmx2,
    hv::WHvX64RegisterFpMmx3,
    hv::WHvX64RegisterFpMmx4,
    hv::WHvX64RegisterFpMmx5,
    hv::WHvX64RegisterFpMmx6,
    hv::WHvX64RegisterFpMmx7,
    hv::WHvX64RegisterXmm0,
    hv::WHvX64RegisterXmm1,
    hv::WHvX64RegisterXmm2,
    hv::WHvX64RegisterXmm3,
    hv::WHvX64RegisterXmm4,
    hv::WHvX64RegisterXmm5,
    hv::WHvX64RegisterXmm6,
    hv::WHvX64RegisterXmm7,
    hv::WHvX64RegisterSysenterCs,
    hv::WHvX64RegisterSysenterEsp,
];

/// More names, set apart: SYSENTER_EIP, the interrupt state.
const MORE_NAMES: [hv::WHV_REGISTER_NAME; 2] =
    [hv::WHvX64RegisterSysenterEip, hv::WHvRegisterInterruptState];

fn segment_out(v: &hv::WHV_REGISTER_VALUE) -> SegmentReg {
    // SAFETY: read from a segment register's value.
    let s = unsafe { v.Segment };
    // SAFETY: the attributes as their u16.
    let attributes = unsafe { s.Anonymous.Attributes };
    SegmentReg { base: s.Base as u32, limit: s.Limit, selector: s.Selector, attributes }
}

fn segment_in(s: &SegmentReg) -> hv::WHV_REGISTER_VALUE {
    let mut v = hv::WHV_REGISTER_VALUE::default();
    v.Segment = hv::WHV_X64_SEGMENT_REGISTER {
        Base: u64::from(s.base),
        Limit: s.limit,
        Selector: s.selector,
        Anonymous: hv::WHV_X64_SEGMENT_REGISTER_0 { Attributes: s.attributes },
    };
    v
}

fn u128_of(v: &hv::WHV_REGISTER_VALUE) -> u128 {
    // SAFETY: a 128-bit register's value, read as its two halves.
    let r = unsafe { v.Reg128.Anonymous };
    u128::from(r.Low64) | (u128::from(r.High64) << 64)
}

fn of_u128(x: u128) -> hv::WHV_REGISTER_VALUE {
    let mut v = hv::WHV_REGISTER_VALUE::default();
    v.Reg128 = hv::WHV_UINT128 {
        Anonymous: hv::WHV_UINT128_0 { Low64: x as u64, High64: (x >> 64) as u64 },
    };
    v
}

fn of_u64(x: u64) -> hv::WHV_REGISTER_VALUE {
    let mut v = hv::WHV_REGISTER_VALUE::default();
    v.Reg64 = x;
    v
}

fn u64_of(v: &hv::WHV_REGISTER_VALUE) -> u64 {
    // SAFETY: a 64-bit register's value.
    unsafe { v.Reg64 }
}

/// A partition with one virtual processor and the instruction emulator.
pub struct Partition {
    handle: hv::WHV_PARTITION_HANDLE,
    emulator: *mut c_void,
    /// The exits asked for: CPUID, MSR, RDTSC.
    exits: u64,
}

// SAFETY: WHPX handles may be used from any thread (cancel is meant to be
// called from another one); the emulator is used only through `&self`
// calls that do not overlap with themselves (`emulate` takes `&self` but
// the run loop calls it from one thread).
unsafe impl Send for Partition {}
// SAFETY: as above; the only call made from another thread is `cancel`.
unsafe impl Sync for Partition {}

/// What the emulator's callbacks need.
struct EmulatorContext<'a> {
    partition: hv::WHV_PARTITION_HANDLE,
    devices: &'a mut dyn Devices,
}

unsafe extern "system" fn io_callback(
    context: *const c_void,
    access: *mut hv::WHV_EMULATOR_IO_ACCESS_INFO,
) -> i32 {
    // SAFETY: `context` is the EmulatorContext `emulate` passed, alive for
    // the call; `access` is the emulator's, valid for this callback.
    let (cx, a) = unsafe { (&mut *(context as *mut EmulatorContext<'_>), &mut *access) };
    let size = a.AccessSize as u8;
    if a.Direction == 0 {
        a.Data = cx.devices.port_in(a.Port, size);
    } else {
        cx.devices.port_out(a.Port, size, a.Data);
    }
    0
}

unsafe extern "system" fn memory_callback(
    context: *const c_void,
    access: *mut hv::WHV_EMULATOR_MEMORY_ACCESS_INFO,
) -> i32 {
    // SAFETY: as in `io_callback`.
    let (cx, a) = unsafe { (&mut *(context as *mut EmulatorContext<'_>), &mut *access) };
    let n = usize::from(a.AccessSize).min(8);
    if a.Direction == 0 {
        cx.devices.read(a.GpaAddress, &mut a.Data[..n]);
    } else {
        cx.devices.write(a.GpaAddress, &a.Data[..n]);
    }
    0
}

unsafe extern "system" fn get_registers(
    context: *const c_void,
    names: *const hv::WHV_REGISTER_NAME,
    count: u32,
    values: *mut hv::WHV_REGISTER_VALUE,
) -> i32 {
    // SAFETY: as in `io_callback`; the arrays are the emulator's, `count`
    // long, passed straight through.
    unsafe {
        let cx = &*(context as *const EmulatorContext<'_>);
        hv::WHvGetVirtualProcessorRegisters(cx.partition, 0, names, count, values)
    }
}

unsafe extern "system" fn set_registers(
    context: *const c_void,
    names: *const hv::WHV_REGISTER_NAME,
    count: u32,
    values: *const hv::WHV_REGISTER_VALUE,
) -> i32 {
    // SAFETY: as in `get_registers`.
    unsafe {
        let cx = &*(context as *const EmulatorContext<'_>);
        hv::WHvSetVirtualProcessorRegisters(cx.partition, 0, names, count, values)
    }
}

unsafe extern "system" fn translate(
    context: *const c_void,
    gva: u64,
    flags: hv::WHV_TRANSLATE_GVA_FLAGS,
    result: *mut hv::WHV_TRANSLATE_GVA_RESULT_CODE,
    gpa: *mut u64,
) -> i32 {
    // SAFETY: as in `get_registers`; the out-parameters are the emulator's.
    unsafe {
        let cx = &*(context as *const EmulatorContext<'_>);
        let mut r = hv::WHV_TRANSLATE_GVA_RESULT::default();
        let hr = hv::WHvTranslateGva(cx.partition, 0, gva, flags, &raw mut r, gpa);
        *result = r.ResultCode;
        hr
    }
}

impl Partition {
    /// Creates and sets up the partition, its processor and the instruction
    /// emulator, with CPUID, MSR and RDTSC exits where the host has them.
    ///
    /// # Errors
    ///
    /// If WHPX refuses (most often: the feature is off).
    pub fn new() -> Result<Self, Error> {
        let mut handle: hv::WHV_PARTITION_HANDLE = 0;
        // SAFETY: an out-parameter local.
        check("WHvCreatePartition", unsafe { hv::WHvCreatePartition(&raw mut handle) })?;
        let mut partition = Self { handle, emulator: std::ptr::null_mut(), exits: 0 };
        let count: u32 = 1;
        // SAFETY: a u32 property, its size given.
        check("WHvSetPartitionProperty(ProcessorCount)", unsafe {
            hv::WHvSetPartitionProperty(
                handle,
                hv::WHvPartitionPropertyCodeProcessorCount,
                (&raw const count).cast(),
                4,
            )
        })?;
        // CPUID (bit 0), MSR (bit 1) and RDTSC (bit 3) exits.
        let exits = extended_exits() & 0b1011;
        // SAFETY: a u64 property, its size given.
        check("WHvSetPartitionProperty(ExtendedVmExits)", unsafe {
            hv::WHvSetPartitionProperty(
                handle,
                hv::WHvPartitionPropertyCodeExtendedVmExits,
                (&raw const exits).cast(),
                8,
            )
        })?;
        partition.exits = exits;
        // SAFETY: a created partition.
        check("WHvSetupPartition", unsafe { hv::WHvSetupPartition(handle) })?;
        // SAFETY: a set-up partition; processor 0.
        check("WHvCreateVirtualProcessor", unsafe { hv::WHvCreateVirtualProcessor(handle, 0, 0) })?;
        let callbacks = hv::WHV_EMULATOR_CALLBACKS {
            Size: size_of::<hv::WHV_EMULATOR_CALLBACKS>() as u32,
            Reserved: 0,
            WHvEmulatorIoPortCallback: Some(io_callback),
            WHvEmulatorMemoryCallback: Some(memory_callback),
            WHvEmulatorGetVirtualProcessorRegisters: Some(get_registers),
            WHvEmulatorSetVirtualProcessorRegisters: Some(set_registers),
            WHvEmulatorTranslateGvaPage: Some(translate),
        };
        // SAFETY: the callbacks are 'static functions; the emulator handle
        // is an out-parameter.
        check("WHvEmulatorCreateEmulator", unsafe {
            hv::WHvEmulatorCreateEmulator(&raw const callbacks, &raw mut partition.emulator)
        })?;
        Ok(partition)
    }

    /// Whether RDTSC exits (the guest's time stamp counter is ours).
    #[must_use]
    pub fn traps_rdtsc(&self) -> bool {
        self.exits & 8 != 0
    }

    /// Whether CPUID exits.
    #[must_use]
    pub fn traps_cpuid(&self) -> bool {
        self.exits & 1 != 0
    }

    /// Whether RDMSR and WRMSR exit.
    #[must_use]
    pub fn traps_msrs(&self) -> bool {
        self.exits & 2 != 0
    }

    /// Maps `memory` at guest-physical `gpa`, writable or not.
    ///
    /// # Errors
    ///
    /// If WHPX refuses.
    ///
    /// The memory must outlive the partition, or be unmapped first: the
    /// guest reads and writes it while the processor runs. Callers keep the
    /// two together (the console owns both and drops the partition first).
    pub fn map(&self, memory: &GuestMemory, gpa: u64, writable: bool) -> Result<(), Error> {
        self.map_part(memory, 0, memory.len, gpa, writable)
    }

    /// Maps `len` bytes of `memory` from `offset` at `gpa` (page-aligned).
    ///
    /// # Errors
    ///
    /// If WHPX refuses.
    ///
    /// # Panics
    ///
    /// If the range is not inside `memory` or not page-aligned.
    pub fn map_part(
        &self,
        memory: &GuestMemory,
        offset: usize,
        len: usize,
        gpa: u64,
        writable: bool,
    ) -> Result<(), Error> {
        assert!(offset % 4096 == 0 && len % 4096 == 0, "page-aligned");
        assert!(offset + len <= memory.len, "a range inside the memory");
        let mut flags = hv::WHvMapGpaRangeFlagRead | hv::WHvMapGpaRangeFlagExecute;
        if writable {
            flags |= hv::WHvMapGpaRangeFlagWrite;
        }
        // SAFETY: inside `memory`, page-aligned (checked above); its
        // lifetime is the caller's to keep (see `map`).
        check("WHvMapGpaRange", unsafe {
            hv::WHvMapGpaRange(self.handle, memory.ptr.add(offset).cast(), gpa, len as u64, flags)
        })
    }

    /// Unmaps `len` bytes at `gpa` (page-aligned): accesses there exit.
    ///
    /// # Errors
    ///
    /// If WHPX refuses.
    pub fn unmap(&self, gpa: u64, len: u64) -> Result<(), Error> {
        // SAFETY: a valid partition; unmapping only takes memory away.
        check("WHvUnmapGpaRange", unsafe { hv::WHvUnmapGpaRange(self.handle, gpa, len) })
    }

    fn get_raw(&self, names: &[i32], values: &mut [hv::WHV_REGISTER_VALUE]) -> Result<(), Error> {
        assert!(names.len() == values.len() && names.len() <= MOST);
        let mut aligned = [Aligned::default(); MOST];
        // SAFETY: `Aligned` is a register value with a stricter alignment
        // (repr C, same size), so the array is one of register values, at
        // least `names.len()` long.
        check("WHvGetVirtualProcessorRegisters", unsafe {
            hv::WHvGetVirtualProcessorRegisters(
                self.handle,
                0,
                names.as_ptr(),
                names.len() as u32,
                aligned.as_mut_ptr().cast(),
            )
        })?;
        for (v, a) in values.iter_mut().zip(&aligned) {
            *v = a.0;
        }
        Ok(())
    }

    fn set_raw(&self, names: &[i32], values: &[hv::WHV_REGISTER_VALUE]) -> Result<(), Error> {
        assert!(names.len() == values.len() && names.len() <= MOST);
        let mut aligned = [Aligned::default(); MOST];
        for (a, v) in aligned.iter_mut().zip(values) {
            a.0 = *v;
        }
        // SAFETY: as in `get_raw`.
        check("WHvSetVirtualProcessorRegisters", unsafe {
            hv::WHvSetVirtualProcessorRegisters(
                self.handle,
                0,
                names.as_ptr(),
                names.len() as u32,
                aligned.as_ptr().cast(),
            )
        })
    }

    /// The processor's state.
    ///
    /// # Errors
    ///
    /// If WHPX refuses.
    pub fn state(&self) -> Result<VcpuState, Error> {
        let mut v = [hv::WHV_REGISTER_VALUE::default(); STATE_NAMES.len()];
        self.get_raw(&STATE_NAMES, &mut v)?;
        let mut more = [hv::WHV_REGISTER_VALUE::default(); MORE_NAMES.len()];
        self.get_raw(&MORE_NAMES, &mut more)?;
        let table = |v: &hv::WHV_REGISTER_VALUE| {
            // SAFETY: a table register's value.
            let t = unsafe { v.Table };
            (t.Base as u32, t.Limit)
        };
        // SAFETY: the x87 control and status register's value.
        let fc = unsafe { v[30].FpControlStatus.Anonymous };
        // SAFETY: the x87 instruction pointer and selector, as 32-bit.
        let last_ip = unsafe { fc.Anonymous.Anonymous };
        // SAFETY: the SSE control and status register's value.
        let xc = unsafe { v[31].XmmControlStatus.Anonymous };
        // SAFETY: the x87 data pointer and selector, as 32-bit.
        let last_dp = unsafe { xc.Anonymous.Anonymous };
        let st = std::array::from_fn(|i| {
            // SAFETY: an x87 register's value.
            let r = unsafe { v[32 + i].Fp.Anonymous };
            (r.Mantissa, (r._bitfield & 0xFFFF) as u16)
        });
        Ok(VcpuState {
            gprs: std::array::from_fn(|i| u64_of(&v[i]) as u32),
            eip: u64_of(&v[8]) as u32,
            eflags: u64_of(&v[9]) as u32,
            segs: std::array::from_fn(|i| segment_out(&v[10 + i])),
            ldtr: segment_out(&v[16]),
            tr: segment_out(&v[17]),
            gdtr: table(&v[18]),
            idtr: table(&v[19]),
            cr: [20, 21, 22, 23].map(|i| u64_of(&v[i]) as u32),
            dr: [24, 25, 26, 27, 28, 29].map(|i| u64_of(&v[i]) as u32),
            fp: FpState {
                fcw: fc.FpControl,
                fsw: fc.FpStatus,
                ftw: fc.FpTag,
                fop: fc.LastFpOp,
                fip: last_ip.LastFpEip,
                fcs: last_ip.LastFpCs,
                fdp: last_dp.LastFpDp,
                fds: last_dp.LastFpDs,
                st,
            },
            mxcsr: xc.XmmStatusControl,
            xmm: std::array::from_fn(|i| u128_of(&v[40 + i])),
            sysenter: [u64_of(&v[48]), u64_of(&v[49]), u64_of(&more[0])],
            shadow: u64_of(&more[1]) & 1 != 0,
        })
    }

    /// Sets the processor's state.
    ///
    /// # Errors
    ///
    /// If WHPX refuses a value.
    pub fn set_state(&self, s: &VcpuState) -> Result<(), Error> {
        let mut v = [hv::WHV_REGISTER_VALUE::default(); STATE_NAMES.len()];
        for (slot, &r) in v.iter_mut().zip(&s.gprs) {
            *slot = of_u64(u64::from(r));
        }
        v[8] = of_u64(u64::from(s.eip));
        v[9] = of_u64(u64::from(s.eflags));
        for (slot, seg) in v[10..16].iter_mut().zip(&s.segs) {
            *slot = segment_in(seg);
        }
        v[16] = segment_in(&s.ldtr);
        v[17] = segment_in(&s.tr);
        let table = |(base, limit): (u32, u16)| {
            let mut t = hv::WHV_REGISTER_VALUE::default();
            t.Table =
                hv::WHV_X64_TABLE_REGISTER { Pad: [0; 3], Limit: limit, Base: u64::from(base) };
            t
        };
        v[18] = table(s.gdtr);
        v[19] = table(s.idtr);
        for (k, i) in [20, 21, 22, 23].into_iter().enumerate() {
            v[i] = of_u64(u64::from(s.cr[k]));
        }
        for (k, i) in [24, 25, 26, 27, 28, 29].into_iter().enumerate() {
            v[i] = of_u64(u64::from(s.dr[k]));
        }
        let f = &s.fp;
        v[30].FpControlStatus = hv::WHV_X64_FP_CONTROL_STATUS_REGISTER {
            Anonymous: hv::WHV_X64_FP_CONTROL_STATUS_REGISTER_0 {
                FpControl: f.fcw,
                FpStatus: f.fsw,
                FpTag: f.ftw,
                Reserved: 0,
                LastFpOp: f.fop,
                Anonymous: hv::WHV_X64_FP_CONTROL_STATUS_REGISTER_0_0 {
                    Anonymous: hv::WHV_X64_FP_CONTROL_STATUS_REGISTER_0_0_0 {
                        LastFpEip: f.fip,
                        LastFpCs: f.fcs,
                        Reserved2: 0,
                    },
                },
            },
        };
        v[31].XmmControlStatus = hv::WHV_X64_XMM_CONTROL_STATUS_REGISTER {
            Anonymous: hv::WHV_X64_XMM_CONTROL_STATUS_REGISTER_0 {
                Anonymous: hv::WHV_X64_XMM_CONTROL_STATUS_REGISTER_0_0 {
                    Anonymous: hv::WHV_X64_XMM_CONTROL_STATUS_REGISTER_0_0_0 {
                        LastFpDp: f.fdp,
                        LastFpDs: f.fds,
                        Reserved: 0,
                    },
                },
                XmmStatusControl: s.mxcsr,
                // The host's mask; zero keeps it.
                XmmStatusControlMask: 0,
            },
        };
        for i in 0..8 {
            v[32 + i].Fp = hv::WHV_X64_FP_REGISTER {
                Anonymous: hv::WHV_X64_FP_REGISTER_0 {
                    Mantissa: f.st[i].0,
                    _bitfield: u64::from(f.st[i].1),
                },
            };
            v[40 + i] = of_u128(s.xmm[i]);
        }
        v[48] = of_u64(s.sysenter[0]);
        v[49] = of_u64(s.sysenter[1]);
        self.set_raw(&STATE_NAMES, &v)?;
        let more = [of_u64(s.sysenter[2]), of_u64(u64::from(s.shadow))];
        self.set_raw(&MORE_NAMES, &more)
    }

    /// The general registers, EIP and EFLAGS (cheaper than
    /// [`Partition::state`]).
    ///
    /// # Errors
    ///
    /// If WHPX refuses.
    pub fn registers(&self) -> Result<[u32; 10], Error> {
        let mut v = [hv::WHV_REGISTER_VALUE::default(); 10];
        self.get_raw(&STATE_NAMES[..10], &mut v)?;
        Ok(v.map(|r| u64_of(&r) as u32))
    }

    /// MTRRdefType: the memory type of what no MTRR covers, and whether
    /// MTRRs are on.
    ///
    /// # Errors
    ///
    /// If WHPX refuses.
    pub fn default_memory_type(&self) -> Result<u64, Error> {
        let mut v = [hv::WHV_REGISTER_VALUE::default()];
        self.get_raw(&[hv::WHvX64RegisterMsrMtrrDefType], &mut v)?;
        Ok(u64_of(&v[0]))
    }

    /// Makes all memory write-back for the processor (MTRRs on, default
    /// type WB). The guest's own MTRR writes exit to the CPU model, so
    /// without this the processor's MTRRs stay off, which makes every
    /// access uncached.
    ///
    /// # Errors
    ///
    /// If WHPX refuses.
    pub fn cache_everything(&self) -> Result<(), Error> {
        self.set_raw(&[hv::WHvX64RegisterMsrMtrrDefType], &[of_u64((1 << 11) | 6)])
    }

    /// Sets EIP and the general registers given (a number in
    /// [`VcpuState::gprs`] order, and its value): for completing an
    /// instruction the run loop handled.
    ///
    /// # Errors
    ///
    /// If WHPX refuses.
    pub fn complete(&self, eip: u64, gprs: &[(usize, u64)]) -> Result<(), Error> {
        let mut names = vec![hv::WHvX64RegisterRip];
        let mut values = vec![of_u64(eip)];
        for &(r, value) in gprs {
            names.push(STATE_NAMES[r]);
            values.push(of_u64(value));
        }
        self.set_raw(&names, &values)
    }

    /// Delivers external interrupt `vector` now (the processor can take
    /// it: IF set, no shadow).
    ///
    /// # Errors
    ///
    /// If WHPX refuses.
    pub fn inject_interrupt(&self, vector: u8) -> Result<(), Error> {
        // Pending (bit 0), type external interrupt (0), the vector in bits
        // 16–31.
        let pending = 1 | (u64::from(vector) << 16);
        let mut v = hv::WHV_REGISTER_VALUE::default();
        v.PendingInterruption = hv::WHV_X64_PENDING_INTERRUPTION_REGISTER { AsUINT64: pending };
        self.set_raw(&[hv::WHvRegisterPendingInterruption], &[v])
    }

    /// Whether an interrupt [`Partition::inject_interrupt`] gave the
    /// processor is still waiting to be taken. It stays in the processor
    /// from one [`Partition::run`] to the next.
    ///
    /// # Errors
    ///
    /// If WHPX refuses.
    pub fn injection_pending(&self) -> Result<bool, Error> {
        let mut v = [hv::WHV_REGISTER_VALUE::default()];
        self.get_raw(&[hv::WHvRegisterPendingInterruption], &mut v)?;
        // SAFETY: the value of the register asked for.
        Ok(unsafe { v[0].PendingInterruption.AsUINT64 } & 1 != 0)
    }

    /// Asks for an exit when the processor can take an interrupt (or
    /// stops asking).
    ///
    /// # Errors
    ///
    /// If WHPX refuses.
    pub fn want_interrupt_window(&self, on: bool) -> Result<(), Error> {
        let mut v = hv::WHV_REGISTER_VALUE::default();
        v.DeliverabilityNotifications =
            hv::WHV_X64_DELIVERABILITY_NOTIFICATIONS_REGISTER { AsUINT64: u64::from(on) << 1 };
        self.set_raw(&[hv::WHvX64RegisterDeliverabilityNotifications], &[v])
    }

    /// Runs the processor until it exits.
    ///
    /// # Errors
    ///
    /// If WHPX fails.
    pub fn run(&self) -> Result<(Exit, ExitContext), Error> {
        let mut aligned = AlignedExit::default();
        // SAFETY: an exit context buffer of its full size, 16-byte aligned.
        check("WHvRunVirtualProcessor", unsafe {
            hv::WHvRunVirtualProcessor(
                self.handle,
                0,
                (&raw mut aligned.0).cast(),
                size_of::<hv::WHV_RUN_VP_EXIT_CONTEXT>() as u32,
            )
        })?;
        let exit = aligned.0;
        // SAFETY: each arm reads the union member its exit reason fills.
        let kind = unsafe {
            match exit.ExitReason {
                hv::WHvRunVpExitReasonMemoryAccess => {
                    let m = exit.Anonymous.MemoryAccess;
                    Exit::Memory { gpa: m.Gpa, write: m.AccessInfo.AsUINT32 & 3 == 1 }
                }
                hv::WHvRunVpExitReasonX64IoPortAccess => {
                    let io = exit.Anonymous.IoPortAccess;
                    Exit::Io { port: io.PortNumber }
                }
                hv::WHvRunVpExitReasonX64Cpuid => {
                    let c = exit.Anonymous.CpuidAccess;
                    Exit::Cpuid { eax: c.Rax as u32, ecx: c.Rcx as u32 }
                }
                hv::WHvRunVpExitReasonX64MsrAccess => {
                    let m = exit.Anonymous.MsrAccess;
                    Exit::Msr {
                        msr: m.MsrNumber,
                        write: m.AccessInfo.AsUINT32 & 1 != 0,
                        value: (m.Rax & 0xFFFF_FFFF) | (m.Rdx << 32),
                    }
                }
                hv::WHvRunVpExitReasonX64Rdtsc => Exit::Rdtsc,
                hv::WHvRunVpExitReasonX64Halt => Exit::Halt,
                hv::WHvRunVpExitReasonX64InterruptWindow => Exit::InterruptWindow,
                hv::WHvRunVpExitReasonCanceled => Exit::Canceled,
                hv::WHvRunVpExitReasonException => {
                    let e = exit.Anonymous.VpException;
                    Exit::Exception { vector: e.ExceptionType, error: e.ErrorCode }
                }
                hv::WHvRunVpExitReasonUnrecoverableException => Exit::TripleFault,
                other => Exit::Other(other),
            }
        };
        Ok((kind, ExitContext(exit)))
    }

    /// Emulates the memory or port access `exit` stopped at, through
    /// `devices`, and moves the processor past it; false if the emulator
    /// could not.
    ///
    /// # Errors
    ///
    /// If WHPX fails.
    pub fn emulate(&self, exit: &ExitContext, devices: &mut dyn Devices) -> Result<bool, Error> {
        let mut cx = EmulatorContext { partition: self.handle, devices };
        let context = (&raw mut cx).cast::<c_void>();
        let mut status = hv::WHV_EMULATOR_STATUS::default();
        let e = &exit.0;
        // SAFETY: the context lives across the call, which is the only one
        // using it; the exit context is the run's, read-only. The union
        // member read is the one the exit reason fills.
        let r = unsafe {
            match e.ExitReason {
                hv::WHvRunVpExitReasonMemoryAccess => hv::WHvEmulatorTryMmioEmulation(
                    self.emulator,
                    context,
                    &raw const e.VpContext,
                    &raw const e.Anonymous.MemoryAccess,
                    &raw mut status,
                ),
                hv::WHvRunVpExitReasonX64IoPortAccess => hv::WHvEmulatorTryIoEmulation(
                    self.emulator,
                    context,
                    &raw const e.VpContext,
                    &raw const e.Anonymous.IoPortAccess,
                    &raw mut status,
                ),
                _ => return Ok(false),
            }
        };
        check("WHvEmulatorTry*Emulation", r)?;
        // SAFETY: the status as its u32; bit 0 is EmulationSuccessful.
        Ok(unsafe { status.AsUINT32 } & 1 != 0)
    }

    /// Makes [`Partition::run`] return soon (from another thread).
    pub fn cancel(&self) {
        // SAFETY: a valid partition; harmless if the processor is not running.
        unsafe { hv::WHvCancelRunVirtualProcessor(self.handle, 0, 0) };
    }
}

impl Drop for Partition {
    fn drop(&mut self) {
        // SAFETY: created in `new`, destroyed once; the emulator first.
        unsafe {
            if !self.emulator.is_null() {
                hv::WHvEmulatorDestroyEmulator(self.emulator);
            }
            hv::WHvDeletePartition(self.handle);
        }
    }
}
