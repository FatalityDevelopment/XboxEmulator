//! The kernel's threads and call stacks, read from its structures in
//! memory (xboxkrnl.h's layouts, as nxdk publishes them).
//!
//! The processor control region is at FS's base: its `PrcbData` starts at
//! 0x28 with the current thread. A thread's `ApcState.Process` (0x44)
//! leads to the one process, whose thread list (0x08) links every thread
//! through its `ThreadListEntry`: 0x100 into the thread, or 0x104 when the
//! kernel aligns its 64-bit fields (the walk tries both and keeps the one
//! whose threads lead back to the process). The `ETHREAD` around each
//! `KTHREAD` adds the thread's id and start address.
//!
//! A call stack follows EBP from frame to frame; code built without frame
//! pointers leaves that chain short, and then the stack is scanned for
//! words that are return addresses: just after a call instruction.

use xbox_system::Xbox;

/// A thread's state, as the protocol has them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadState {
    /// On the CPU now.
    Running,
    /// Waiting for the CPU.
    Ready,
    /// Waiting for something.
    Waiting,
    /// Waiting and suspended.
    WaitingSuspended,
    /// Created and not started, or exited.
    Dormant,
}

/// A thread the kernel knows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadInfo {
    /// The kernel's id for it (its handle value).
    pub id: u32,
    /// Where its `KTHREAD` is.
    pub kthread: u32,
    /// Its state.
    pub state: ThreadState,
    /// Its priority (higher runs first).
    pub priority: i8,
    /// Where it runs (the CPU's EIP for the running thread) or will
    /// resume (the return address its saved stack holds), 0 if not known.
    pub pc: u32,
    /// Its stack pointer: ESP for the running thread, the saved one else.
    pub sp: u32,
    /// Where it started.
    pub entry: u32,
    /// Its kernel stack: limit (lowest address) and base (one past the
    /// top).
    pub stack: (u32, u32),
    /// What it waits for, when waiting.
    pub wait: String,
    /// Whether it is the thread on the CPU.
    pub current: bool,
}

/// A call stack's frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// The PC for the innermost frame, the return address for the others.
    pub pc: u32,
    /// The stack pointer in it (EBP for chained frames).
    pub sp: u32,
}

const KTHREAD_STACK_BASE: u32 = 0x1C;
const KTHREAD_STACK_LIMIT: u32 = 0x20;
const KTHREAD_KERNEL_STACK: u32 = 0x24;
const KTHREAD_STATE: u32 = 0x2C;
const KTHREAD_PRIORITY: u32 = 0x32;
const KTHREAD_PROCESS: u32 = 0x44;
const KTHREAD_WAIT_REASON: u32 = 0x57;
const KTHREAD_SUSPEND_COUNT: u32 = 0x75;
const KPROCESS_THREADS: u32 = 0x08;
/// The most threads listed (a broken list is not followed forever).
const MAX_THREADS: usize = 256;
/// The most frames in a call stack.
const MAX_FRAMES: usize = 64;

/// The kernel's wait reasons, by number.
const WAIT_REASONS: [&str; 27] = [
    "executive",
    "free page",
    "page in",
    "pool allocation",
    "delay",
    "suspended",
    "user request",
    "executive",
    "free page",
    "page in",
    "pool allocation",
    "delay",
    "suspended",
    "user request",
    "event pair",
    "queue",
    "LPC receive",
    "LPC reply",
    "virtual memory",
    "page out",
    "rendezvous",
    "file system cache in",
    "file system cache out",
    "spare",
    "spare",
    "spare",
    "kernel",
];

fn read32(x: &mut Xbox, at: u32) -> Option<u32> {
    let (b, holes) = crate::read(x, "x86", at.into(), 4)?;
    holes.is_empty().then(|| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read8(x: &mut Xbox, at: u32) -> Option<u8> {
    let (b, holes) = crate::read(x, "x86", at.into(), 1)?;
    holes.is_empty().then_some(b[0])
}

/// Whether the kernel looks up: paging on, FS based in kernel space.
fn kernel_up(x: &Xbox) -> Option<u32> {
    let pcr = x.cpu.segment(xbox_cpu::Seg::Fs).base;
    (x.cpu.cr0() & xbox_cpu::cr0::PG != 0 && pcr >= 0x8000_0000).then_some(pcr)
}

/// The thread list's layout: the offset of `ThreadListEntry` in a
/// `KTHREAD` and of `UniqueThread` in an `ETHREAD` (`StartAddress`
/// follows it).
fn layout(x: &mut Xbox, process: u32, first: u32) -> Option<(u32, u32)> {
    [(0x100, 0x124), (0x104, 0x12C)].into_iter().find(|&(link, _)| {
        read32(x, first.wrapping_sub(link).wrapping_add(KTHREAD_PROCESS)) == Some(process)
    })
}

/// The threads of the kernel's process, the running one first; empty
/// while the kernel is not up.
#[must_use]
pub fn threads(x: &mut Xbox) -> Vec<ThreadInfo> {
    let Some(pcr) = kernel_up(x) else { return Vec::new() };
    let Some(current) = read32(x, pcr + 0x28).filter(|&t| t >= 0x8000_0000) else {
        return Vec::new();
    };
    let Some(process) = read32(x, current + KTHREAD_PROCESS) else { return Vec::new() };
    let head = process + KPROCESS_THREADS;
    let Some(first) = read32(x, head) else { return Vec::new() };
    let Some((link, unique)) = layout(x, process, first) else { return Vec::new() };
    let mut out = Vec::new();
    let mut entry = first;
    while entry != head && out.len() < MAX_THREADS {
        let t = entry.wrapping_sub(link);
        if let Some(info) = thread(x, t, unique, t == current) {
            out.push(info);
        }
        match read32(x, entry) {
            Some(next) => entry = next,
            None => break,
        }
    }
    out.sort_by_key(|t| !t.current);
    out
}

fn thread(x: &mut Xbox, t: u32, unique: u32, current: bool) -> Option<ThreadInfo> {
    let state = read8(x, t + KTHREAD_STATE)?;
    let suspended = read8(x, t + KTHREAD_SUSPEND_COUNT).unwrap_or(0) != 0;
    let state = match state {
        2 => ThreadState::Running,
        1 | 3 | 6 => ThreadState::Ready,
        5 if suspended => ThreadState::WaitingSuspended,
        5 => ThreadState::Waiting,
        _ => ThreadState::Dormant,
    };
    let wait = if matches!(state, ThreadState::Waiting | ThreadState::WaitingSuspended) {
        let reason = read8(x, t + KTHREAD_WAIT_REASON).unwrap_or(0);
        WAIT_REASONS.get(usize::from(reason)).copied().unwrap_or("unknown").to_string()
    } else {
        String::new()
    };
    let stack = (
        read32(x, t + KTHREAD_STACK_LIMIT).unwrap_or(0),
        read32(x, t + KTHREAD_STACK_BASE).unwrap_or(0),
    );
    let (pc, sp) = if current {
        (crate::pc(x), x.cpu.reg(xbox_cpu::reg::ESP))
    } else {
        let sp = read32(x, t + KTHREAD_KERNEL_STACK).unwrap_or(0);
        // The context switch left a return address near the saved stack
        // pointer: the first word there that returns after a call.
        let words: Vec<u32> = (0..8).filter_map(|k| read32(x, sp.wrapping_add(4 * k))).collect();
        let pc = words.into_iter().find(|&w| returns_after_call(x, w)).unwrap_or(0);
        (pc, sp)
    };
    Some(ThreadInfo {
        id: read32(x, t + unique).unwrap_or(t),
        kthread: t,
        state: if current { ThreadState::Running } else { state },
        priority: read8(x, t + KTHREAD_PRIORITY).unwrap_or(0) as i8,
        pc,
        sp,
        entry: read32(x, t + unique + 4).unwrap_or(0),
        stack,
        wait,
        current,
    })
}

/// Whether `ret` follows a call instruction (so it is a return address):
/// `call rel32`, or `call r/m32` through a register, a pointer or a
/// displacement.
fn returns_after_call(x: &mut Xbox, ret: u32) -> bool {
    if ret < 0x1_0000 {
        return false;
    }
    let Some((b, holes)) = crate::read(x, "x86", u64::from(ret.wrapping_sub(7)), 7) else {
        return false;
    };
    if !holes.is_empty() {
        return false;
    }
    // b[k] is the byte at ret - 7 + k.
    let at = |back: usize| b[7 - back];
    let ff_call = |back: usize, modrm: u8| at(back) == 0xFF && (modrm >> 3) & 7 == 2;
    at(5) == 0xE8
        // FF /2 with a register: FF D0+r.
        || ff_call(2, at(1)) && at(1) >> 6 == 3
        // [reg]: FF 10+r (not ESP's SIB form or a displacement).
        || ff_call(2, at(1)) && at(1) >> 6 == 0 && !matches!(at(1) & 7, 4 | 5)
        // [reg + disp8]: FF 50+r d8.
        || ff_call(3, at(2)) && at(2) >> 6 == 1 && at(2) & 7 != 4
        // [esp + disp8] through a SIB: FF 54 sib d8.
        || ff_call(4, at(3)) && at(3) >> 6 == 1 && at(3) & 7 == 4
        // [disp32]: FF 15 d32; [reg + disp32]: FF 90+r d32.
        || ff_call(6, at(5)) && (at(5) == 0x15 || at(5) >> 6 == 2 && at(5) & 7 != 4)
        // [sib + disp32]: FF 94 sib d32.
        || ff_call(7, at(6)) && at(6) >> 6 == 2 && at(6) & 7 == 4
}

/// The calls a thread is in, innermost first: `thread` from [`threads`]
/// (its id), or the CPU as it is now for `None`.
#[must_use]
pub fn call_stack(x: &mut Xbox, thread: Option<u32>) -> Vec<Frame> {
    let (pc, sp, ebp, stack) = match thread {
        None => {
            let sp = x.cpu.reg(xbox_cpu::reg::ESP);
            (crate::pc(x), sp, x.cpu.reg(xbox_cpu::reg::EBP), None)
        }
        Some(id) => {
            let Some(t) = threads(x).into_iter().find(|t| t.id == id) else {
                return Vec::new();
            };
            if t.current {
                let sp = x.cpu.reg(xbox_cpu::reg::ESP);
                (t.pc, sp, x.cpu.reg(xbox_cpu::reg::EBP), Some(t.stack))
            } else {
                // A switched-out thread's EBP is somewhere in its saved
                // frame: scan instead.
                (t.pc, t.sp, 0, Some(t.stack))
            }
        }
    };
    let mut frames = vec![Frame { pc, sp }];
    // The EBP chain, while it climbs the stack.
    let mut bp = ebp;
    while bp != 0 && bp >= sp && frames.len() < MAX_FRAMES {
        let in_stack = stack.is_none_or(|(lo, hi)| (lo..hi).contains(&bp));
        let (Some(next), Some(ret)) = (read32(x, bp), read32(x, bp + 4)) else { break };
        if !in_stack || ret == 0 || !returns_after_call(x, ret) {
            break;
        }
        frames.push(Frame { pc: ret, sp: bp });
        if next <= bp {
            break;
        }
        bp = next;
    }
    if frames.len() > 2 {
        return frames;
    }
    // Too short: scan the stack for return addresses.
    frames.truncate(1);
    let top = stack.map_or(sp.saturating_add(0x4000), |(_, hi)| hi);
    let mut at = sp;
    while at < top && at.wrapping_sub(sp) < 0x10000 && frames.len() < MAX_FRAMES {
        match read32(x, at) {
            Some(w) if returns_after_call(x, w) => frames.push(Frame { pc: w, sp: at }),
            Some(_) => {}
            None => break,
        }
        at += 4;
    }
    frames
}

#[cfg(test)]
mod tests {
    use super::*;

    fn console() -> Xbox {
        Xbox::new(xbox_system::Machine::new(64, vec![0xF4; 256 << 10], None))
    }

    #[test]
    fn no_threads_before_the_kernel() {
        let mut x = console();
        assert!(threads(&mut x).is_empty());
    }

    #[test]
    fn return_addresses_follow_calls() {
        let mut x = console();
        // Real mode at reset: linear = physical for RAM.
        crate::write(&mut x, "ram", 0x2_0000, &[0xE8, 1, 2, 3, 4, 0x90]);
        crate::write(&mut x, "ram", 0x2_0100, &[0xFF, 0xD0, 0x90]);
        crate::write(&mut x, "ram", 0x2_0200, &[0xFF, 0x55, 0x08, 0x90]);
        crate::write(&mut x, "ram", 0x2_0300, &[0xFF, 0x15, 1, 2, 3, 4, 0x90]);
        assert!(returns_after_call(&mut x, 0x2_0005));
        assert!(returns_after_call(&mut x, 0x2_0102));
        assert!(returns_after_call(&mut x, 0x2_0203));
        assert!(returns_after_call(&mut x, 0x2_0306));
        assert!(!returns_after_call(&mut x, 0x2_0004));
        assert!(!returns_after_call(&mut x, 0x2_0101));
    }
}
