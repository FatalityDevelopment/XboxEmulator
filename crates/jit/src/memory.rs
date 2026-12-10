//! Executable memory: the workspace's only `unsafe` code.
//!
//! [`Code`] maps a region of pages that blocks of machine code are
//! appended to. Pages are writable only while code is being copied into
//! them and read-and-execute otherwise (never writable and executable at
//! once). The region is private to the `Code` and unmapped when it is
//! dropped.
#![allow(unsafe_code)]

use std::{io, ptr::NonNull};

/// Mapping granularity: lengths are rounded up to whole pages.
const PAGE: usize = 4096;

/// A region of executable memory.
#[derive(Debug)]
pub(crate) struct Code {
    start: NonNull<u8>,
    /// Mapped length in bytes (a multiple of [`PAGE`]).
    mapped: usize,
}

// SAFETY: the mapping is owned by this value alone and changed only
// through `&mut self` (`write`), so moving it to another thread or running
// it from several at once is fine.
unsafe impl Send for Code {}
// SAFETY: see `Send`; shared references only run the code.
unsafe impl Sync for Code {}

/// What a running block reaches its world through: the pointers and
/// lengths of its state and memories, the arguments of a helper call and
/// the context helpers run on. The block keeps its address in `rbp`.
///
/// Field offsets are part of the block compiler's contract (see
/// [`frame`]).
#[repr(C)]
pub(crate) struct Frame {
    state: *mut u64,
    memory: *mut u8,
    second: *mut u8,
    /// The helper number and its three arguments, written by the block
    /// before a call.
    args: [u64; 4],
    /// The `&mut C` the run was given, as a raw pointer.
    context: *mut (),
    /// `call_helper::<C>`.
    callback: extern "sysv64" fn(*mut Frame) -> u64,
    /// The lengths the block was compiled for.
    slots: usize,
    memory_len: usize,
    second_len: usize,
}

/// Byte offsets of [`Frame`]'s fields, for the block compiler.
pub(crate) mod frame {
    /// The state pointer.
    pub(crate) const STATE: i32 = 0;
    /// The memory pointer.
    pub(crate) const MEMORY: i32 = 8;
    /// The second memory's pointer.
    pub(crate) const SECOND: i32 = 16;
    /// The helper number, then its arguments.
    pub(crate) const ARGS: i32 = 24;
    /// The helper callback.
    pub(crate) const CALLBACK: i32 = 64;
}

/// The entry trampoline at the start of every region, a System V
/// `fn(frame, entry) -> u64`: it saves `rbx`, `rbp` and `r12` to `r15`,
/// puts the frame's address in `rbp` and the state pointer in `rbx`, calls
/// the block at `entry`, restores the six registers and returns the
/// block's result. Blocks may write `r12` to `r15` (they hold temporaries)
/// because of this; the six pushes and the call leave the stack 16-byte
/// aligned in the block, as its own calls need.
const TRAMPOLINE: [u8; 30] = [
    0x53, // push rbx
    0x55, // push rbp
    0x41, 0x54, // push r12
    0x41, 0x55, // push r13
    0x41, 0x56, // push r14
    0x41, 0x57, // push r15
    0x48, 0x89, 0xfd, // mov rbp, rdi
    0x48, 0x8b, 0x5d, 0x00, // mov rbx, [rbp + 0]
    0xff, 0xd6, // call rsi
    0x41, 0x5f, // pop r15
    0x41, 0x5e, // pop r14
    0x41, 0x5d, // pop r13
    0x41, 0x5c, // pop r12
    0x5d, // pop rbp
    0x5b, // pop rbx
    0xc3, // ret
];

use crate::block::Context;

/// Points the frame at `context`'s state and memories, checking their
/// lengths against what the block was compiled for.
///
/// # Panics
///
/// If a length differs (the block's accesses rely on them).
fn refresh<C: Context>(frame: &mut Frame, context: &mut C) {
    let state = context.state();
    assert!(state.len() >= frame.slots, "a block was given too few state slots");
    frame.state = state.as_mut_ptr();
    let memory = context.memory();
    assert_eq!(memory.len(), frame.memory_len, "a block was given the wrong memory size");
    frame.memory = memory.as_mut_ptr();
    let second = context.second();
    assert_eq!(second.len(), frame.second_len, "a block was given the wrong second memory");
    frame.second = second.as_mut_ptr();
}

/// The helper callback blocks call through [`Frame::callback`]: runs the
/// helper on the context and points the frame at the state and memories
/// again, since the helper had them all.
///
/// A panic in a helper cannot unwind through generated code: this
/// function's ABI does not unwind, so the process aborts.
extern "sysv64" fn call_helper<C: Context>(frame: *mut Frame) -> u64 {
    // SAFETY: blocks pass the frame pointer they were entered with
    // (`rbp`, which they never write), and `run_verified` keeps that
    // frame alive and otherwise unused for the whole run.
    let frame = unsafe { &mut *frame };
    // SAFETY: `context` is the `&mut C` given to `run_verified`, alive
    // and unused by it during the run. The block does not touch the state
    // or memories while it waits for the call, and only uses the pointers
    // `refresh` derives below afterwards.
    let context = unsafe { &mut *frame.context.cast::<C>() };
    let [helper, a, b, c] = frame.args;
    let result = context.call(helper, [a, b, c]);
    refresh(frame, context);
    result
}

impl Code {
    /// Bytes at the start of the region taken by the trampoline: code is
    /// written after them.
    pub(crate) const RESERVED: usize = TRAMPOLINE.len();

    /// Maps a region of at least `capacity` bytes, with the trampoline.
    pub(crate) fn new(capacity: usize) -> io::Result<Self> {
        let mapped = (capacity + Self::RESERVED).max(1).div_ceil(PAGE) * PAGE;
        let start = NonNull::new(os::map_writable(mapped)?)
            .ok_or_else(|| io::Error::other("the system mapped code at address zero"))?;
        let mut code = Self { start, mapped };
        // On failure `code` is dropped here, which unmaps the pages.
        os::make_executable(start.as_ptr(), mapped)?;
        code.write(0, &TRAMPOLINE)?;
        Ok(code)
    }

    /// The region's length in bytes.
    pub(crate) fn capacity(&self) -> usize {
        self.mapped
    }

    /// The address of the byte at `offset`, for code that jumps there.
    pub(crate) fn address(&self, offset: usize) -> u64 {
        debug_assert!(offset < self.mapped, "inside the region");
        (self.start.as_ptr() as usize + offset) as u64
    }

    /// Copies `bytes` to `offset`.
    ///
    /// Writing code is harmless; what makes running it sound is the
    /// contract of [`Code::run_verified`], so only `block.rs` calls this,
    /// with code it has generated and checked, at offsets from
    /// [`Code::RESERVED`] (and `new`, for the trampoline).
    ///
    /// # Panics
    ///
    /// If the bytes do not fit the region.
    pub(crate) fn write(&mut self, offset: usize, bytes: &[u8]) -> io::Result<()> {
        let end = offset.checked_add(bytes.len()).filter(|&end| end <= self.mapped);
        let end = end.expect("code fits its region");
        // The whole pages the bytes touch.
        let first = offset / PAGE * PAGE;
        let length = end.div_ceil(PAGE) * PAGE - first;
        // SAFETY: `first + length <= mapped`, so the range lies in this
        // mapping, whose pages are always mapped.
        let pages = unsafe { self.start.as_ptr().add(first) };
        os::make_writable(pages, length)?;
        // SAFETY: `offset..end` lies in the mapping, which `&mut self`
        // keeps anything else from running or reading, and `bytes` cannot
        // overlap it (it is never handed out as data).
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.start.as_ptr().add(offset),
                bytes.len(),
            );
        }
        os::make_executable(pages, length)
    }

    /// Runs the code at `offset` on `context`'s state and memories (which
    /// must have at least `slots` slots, exactly `memory_len` and
    /// `second_len` bytes) and returns its result.
    ///
    /// The caller (`Arena::run`) guarantees that `offset` is the entry of
    /// code produced by the block compiler for those lengths: a function
    /// entered with the frame in `rbp` and the state pointer in `rbx`
    /// that reads and writes only the slots and bytes the frame points at
    /// (loading the memory pointers from the frame where it uses them and
    /// the state pointer again after each call), writes caller-saved
    /// registers and `r12` to `r15` only (never `rbx` but to reload it,
    /// never `rbp`, no SSE register or `MXCSR`), uses the stack only for
    /// its calls, which go to [`Frame::callback`] with the frame as
    /// argument, jumps only inside itself or, through its arena's link
    /// table, to other such code compiled for the same lengths, and
    /// returns.
    ///
    /// It is called through [`TRAMPOLINE`], written at offset 0 by
    /// [`Code::new`] and never overwritten (code is written after
    /// [`Code::RESERVED`]), which saves and restores what the System V
    /// convention says it must.
    pub(crate) fn run_verified<C: Context>(
        &self,
        offset: usize,
        context: &mut C,
        slots: usize,
        memory_len: usize,
        second_len: usize,
    ) -> u64 {
        assert!(
            (Self::RESERVED..self.mapped).contains(&offset),
            "entry inside the region, after the trampoline"
        );
        let mut frame = Frame {
            state: std::ptr::null_mut(),
            memory: std::ptr::null_mut(),
            second: std::ptr::null_mut(),
            args: [0; 4],
            context: std::ptr::null_mut(),
            callback: call_helper::<C>,
            slots,
            memory_len,
            second_len,
        };
        refresh(&mut frame, context);
        frame.context = std::ptr::from_mut(context).cast();
        // SAFETY: `offset` lies in the mapping (checked above).
        let entry = unsafe { self.start.as_ptr().add(offset) };
        // SAFETY: offset 0 holds `TRAMPOLINE` (written by `new`; `write`
        // is only given offsets from `RESERVED` by `block.rs`), a function
        // with the signature below. A function pointer and a data pointer
        // have the same size and representation on x86-64.
        let trampoline: extern "sysv64" fn(*mut Frame, *const u8) -> u64 =
            unsafe { std::mem::transmute::<*mut u8, _>(self.start.as_ptr()) };
        // The code only touches what the frame points at: the context's
        // state and memories, derived from `context`, which is borrowed
        // mutably for the call and reached by helpers only through the
        // frame; and `entry` is code with the contract above.
        trampoline(&mut frame, entry)
    }
}

impl Drop for Code {
    fn drop(&mut self) {
        os::unmap(self.start.as_ptr(), self.mapped);
    }
}

#[cfg(windows)]
mod os {
    use std::{ffi::c_void, io};

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(address: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
        fn VirtualProtect(address: *mut c_void, size: usize, protect: u32, old: *mut u32) -> i32;
        fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
        fn FlushInstructionCache(process: *mut c_void, address: *const c_void, size: usize) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
    }

    /// Maps `length` bytes of private, zeroed, read-write memory.
    pub(super) fn map_writable(length: usize) -> io::Result<*mut u8> {
        // SAFETY: a fresh reservation at an address the system chooses
        // affects no existing memory.
        let start = unsafe {
            VirtualAlloc(std::ptr::null_mut(), length, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        };
        if start.is_null() { Err(io::Error::last_os_error()) } else { Ok(start.cast()) }
    }

    /// Makes whole pages of a mapping from [`map_writable`]
    /// read-and-execute only.
    pub(super) fn make_executable(start: *mut u8, length: usize) -> io::Result<()> {
        let mut old = 0;
        // SAFETY: `start`/`length` are whole pages of a mapping from
        // `map_writable` (the callers in `Code` pass nothing else), `old`
        // is a valid out-pointer, and flushing the instruction cache of our
        // own process for that range has no other effect.
        let changed = unsafe {
            VirtualProtect(start.cast(), length, PAGE_EXECUTE_READ, &mut old) != 0
                && FlushInstructionCache(GetCurrentProcess(), start.cast(), length) != 0
        };
        if changed { Ok(()) } else { Err(io::Error::last_os_error()) }
    }

    /// Makes whole pages of a mapping from [`map_writable`] read-write.
    pub(super) fn make_writable(start: *mut u8, length: usize) -> io::Result<()> {
        let mut old = 0;
        // SAFETY: as for `make_executable`; nothing runs the pages while
        // they are writable (`Code::write` holds `&mut`).
        let changed =
            unsafe { VirtualProtect(start.cast(), length, PAGE_READWRITE, &mut old) != 0 };
        if changed { Ok(()) } else { Err(io::Error::last_os_error()) }
    }

    /// Unmaps a mapping from [`map_writable`].
    pub(super) fn unmap(start: *mut u8, _length: usize) {
        // SAFETY: `start` is the base of a mapping from `map_writable`
        // that its owner is giving up; nothing refers to it any more.
        unsafe { VirtualFree(start.cast(), 0, MEM_RELEASE) };
    }
}

#[cfg(unix)]
mod os {
    use std::{ffi::c_void, io};

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_PRIVATE: i32 = 2;
    #[cfg(target_os = "linux")]
    const MAP_ANONYMOUS: i32 = 0x20;
    #[cfg(not(target_os = "linux"))]
    const MAP_ANONYMOUS: i32 = 0x1000;

    unsafe extern "C" {
        fn mmap(
            address: *mut c_void,
            length: usize,
            protection: i32,
            flags: i32,
            file: i32,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(address: *mut c_void, length: usize, protection: i32) -> i32;
        fn munmap(address: *mut c_void, length: usize) -> i32;
    }

    /// Maps `length` bytes of private, zeroed, read-write memory.
    pub(super) fn map_writable(length: usize) -> io::Result<*mut u8> {
        // SAFETY: a fresh anonymous mapping at an address the system
        // chooses affects no existing memory.
        let start = unsafe {
            mmap(
                std::ptr::null_mut(),
                length,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        // MAP_FAILED is all ones.
        if start as usize == usize::MAX {
            Err(io::Error::last_os_error())
        } else {
            Ok(start.cast())
        }
    }

    /// Makes whole pages of a mapping from [`map_writable`]
    /// read-and-execute only.
    pub(super) fn make_executable(start: *mut u8, length: usize) -> io::Result<()> {
        // SAFETY: `start`/`length` are whole pages of a mapping from
        // `map_writable` (the callers in `Code` pass nothing else). x86-64
        // needs no instruction cache flush.
        let changed = unsafe { mprotect(start.cast(), length, PROT_READ | PROT_EXEC) == 0 };
        if changed { Ok(()) } else { Err(io::Error::last_os_error()) }
    }

    /// Makes whole pages of a mapping from [`map_writable`] read-write.
    pub(super) fn make_writable(start: *mut u8, length: usize) -> io::Result<()> {
        // SAFETY: as for `make_executable`; nothing runs the pages while
        // they are writable (`Code::write` holds `&mut`).
        let changed = unsafe { mprotect(start.cast(), length, PROT_READ | PROT_WRITE) == 0 };
        if changed { Ok(()) } else { Err(io::Error::last_os_error()) }
    }

    /// Unmaps a mapping from [`map_writable`].
    pub(super) fn unmap(start: *mut u8, length: usize) {
        // SAFETY: `start`/`length` are a whole mapping from `map_writable`
        // that its owner is giving up; nothing refers to it any more.
        unsafe { munmap(start.cast(), length) };
    }
}

#[cfg(not(any(windows, unix)))]
mod os {
    use std::io;

    pub(super) fn map_writable(_length: usize) -> io::Result<*mut u8> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "no executable memory on this system"))
    }

    pub(super) fn make_executable(_start: *mut u8, _length: usize) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "no executable memory on this system"))
    }

    pub(super) fn make_writable(_start: *mut u8, _length: usize) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "no executable memory on this system"))
    }

    pub(super) fn unmap(_start: *mut u8, _length: usize) {}
}
