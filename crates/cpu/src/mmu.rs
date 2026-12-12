//! Memory access: segment checks, paging and the software TLB, and the
//! stack.
//!
//! Translation uses 32-bit two-level paging: a page directory at CR3 whose
//! entries map 4 MiB pages (with CR4.PSE) or point to page tables of 4 KiB
//! pages. The walk sets the accessed and dirty bits as the hardware does.
//! A direct-mapped TLB of 1024 entries caches translations with their
//! rights; it is flushed on CR3 writes (keeping global pages with
//! CR4.PGE), on paging-related CR0/CR4 changes, and per page by INVLPG.
//!
//! Reference: Intel SDM volume 3, "Paging" (32-bit paging), "Segment-Level
//! Protection".

use crate::cpu::{cr0, cr4, reg};
use crate::decode::Size;
use crate::error::{Fault, Result, fault, gp, unimplemented};
use crate::segment::Seg;
use crate::{Bus, Cpu, vector};

/// Page table entry bits.
mod pte {
    pub(super) const PRESENT: u32 = 1 << 0;
    pub(super) const WRITABLE: u32 = 1 << 1;
    pub(super) const USER: u32 = 1 << 2;
    pub(super) const ACCESSED: u32 = 1 << 5;
    pub(super) const DIRTY: u32 = 1 << 6;
    /// In a directory entry: a 4 MiB page.
    pub(super) const LARGE: u32 = 1 << 7;
    pub(super) const GLOBAL: u32 = 1 << 8;
}

/// Rights cached in a TLB entry.
mod right {
    pub(super) const USER: u8 = 1 << 0;
    pub(super) const WRITE_SUPERVISOR: u8 = 1 << 1;
    pub(super) const WRITE_USER: u8 = 1 << 2;
    pub(super) const DIRTY: u8 = 1 << 3;
    pub(super) const GLOBAL: u8 = 1 << 4;
}

pub(crate) const TLB_SIZE: usize = 1024;
const VALID: u32 = 1;

#[derive(Debug, Clone, Copy, Default)]
struct TlbEntry {
    /// The linear page address | [`VALID`].
    tag: u32,
    /// The physical page address.
    phys: u32,
    rights: u8,
}

/// The software TLB.
///
/// It also holds the JIT's view of it, [`Tlb::fast`]: per index, a read
/// and a write entry for supervisor accesses to pages of RAM, which
/// compiled blocks look up inline. A fast entry is a subset of the entry
/// at its index (the JIT fills it from there), so whatever drops or
/// replaces an entry drops the fast ones with it.
#[derive(Debug, Clone)]
pub(crate) struct Tlb {
    entries: Box<[TlbEntry]>,
    /// Counts flushes and invalidations: translations cached elsewhere
    /// (the fetch window) are good while it stays the same.
    pub(crate) generation: u32,
    /// The fast entries, little-endian `u64`s: [`TLB_SIZE`] for reads,
    /// then as many for writes. Each is `phys_page << 32 | linear_page |
    /// 1`, or 0.
    pub(crate) fast: Box<[u8]>,
    /// Whether any fast entry may be set (so flushes of a CPU without the
    /// JIT skip clearing them).
    pub(crate) fast_used: bool,
}

/// Bytes of [`Tlb::fast`].
pub(crate) const FAST_BYTES: usize = 2 * TLB_SIZE * 8;

impl Tlb {
    pub(crate) fn new() -> Self {
        Self {
            entries: vec![TlbEntry::default(); TLB_SIZE].into_boxed_slice(),
            generation: 0,
            fast: vec![0; FAST_BYTES].into_boxed_slice(),
            fast_used: false,
        }
    }

    /// Drops every entry, or every non-global one.
    pub(crate) fn flush(&mut self, keep_global: bool) {
        self.generation = self.generation.wrapping_add(1);
        for e in self.entries.iter_mut() {
            if !keep_global || e.rights & right::GLOBAL == 0 {
                e.tag = 0;
            }
        }
        if self.fast_used {
            self.fast.fill(0);
            self.fast_used = false;
        }
    }

    /// Drops the entry for one linear address (INVLPG).
    pub(crate) fn invalidate(&mut self, linear: u32) {
        self.generation = self.generation.wrapping_add(1);
        let i = index(linear);
        let e = &mut self.entries[i];
        if e.tag == (linear & !0xFFF) | VALID {
            e.tag = 0;
        }
        self.drop_fast(i);
    }

    /// Drops the fast entries at index `i`.
    #[inline]
    fn drop_fast(&mut self, i: usize) {
        if self.fast_used {
            self.fast[i * 8..i * 8 + 8].fill(0);
            let w = (TLB_SIZE + i) * 8;
            self.fast[w..w + 8].fill(0);
        }
    }

    /// Drops every fast entry.
    pub(crate) fn drop_all_fast(&mut self) {
        if self.fast_used {
            self.fast.fill(0);
            self.fast_used = false;
        }
    }

    /// Drops the fast write entries that map physical page `page`.
    pub(crate) fn drop_fast_writes(&mut self, page: u32) {
        if !self.fast_used {
            return;
        }
        for e in self.fast[TLB_SIZE * 8..].chunks_exact_mut(8) {
            let entry = u64::from_le_bytes(e.try_into().expect("8 bytes"));
            if entry & 1 != 0 && (entry >> 32) as u32 == page {
                e.fill(0);
            }
        }
    }

    /// The physical page a supervisor access to `linear` of this kind may
    /// use without a walk, if the TLB holds it.
    pub(crate) fn lookup(&self, linear: u32, write: bool) -> Option<u32> {
        let e = self.entries[index(linear)];
        (e.tag == (linear & !0xFFF) | VALID && allows(e.rights, write, false)).then_some(e.phys)
    }

    /// Sets the fast entry for supervisor `write`s (or reads) of the page
    /// of `linear`, at physical page `phys`.
    pub(crate) fn set_fast(&mut self, linear: u32, phys: u32, write: bool) {
        let i = index(linear) + if write { TLB_SIZE } else { 0 };
        let entry = (u64::from(phys & !0xFFF) << 32) | u64::from((linear & !0xFFF) | VALID);
        self.fast[i * 8..i * 8 + 8].copy_from_slice(&entry.to_le_bytes());
        self.fast_used = true;
    }
}

#[inline]
fn index(linear: u32) -> usize {
    (linear >> 12) as usize & (TLB_SIZE - 1)
}

/// Whether a cached translation allows the access without a walk.
#[inline]
fn allows(rights: u8, write: bool, user: bool) -> bool {
    if user {
        rights & right::USER != 0
            && (!write
                || rights & (right::WRITE_USER | right::DIRTY) == right::WRITE_USER | right::DIRTY)
    } else {
        !write
            || rights & (right::WRITE_SUPERVISOR | right::DIRTY)
                == right::WRITE_SUPERVISOR | right::DIRTY
    }
}

impl Cpu {
    /// Translates a linear address to a physical one.
    #[inline]
    pub(crate) fn translate<B: Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        write: bool,
        user: bool,
    ) -> Result<u32> {
        if self.cr0 & cr0::PG == 0 {
            return Ok(linear);
        }
        let e = self.tlb.entries[index(linear)];
        if e.tag == (linear & !0xFFF) | VALID && allows(e.rights, write, user) {
            return Ok(e.phys | (linear & 0xFFF));
        }
        self.walk(bus, linear, write, user)
    }

    /// Translates a linear address for a debugger: the same page walk,
    /// without setting accessed or dirty bits, filling the TLB or faulting.
    /// `None` when the page is not present.
    pub fn debug_translate<B: Bus>(&self, bus: &mut B, linear: u32) -> Option<u32> {
        if self.cr0 & cr0::PG == 0 {
            return Some(linear);
        }
        let pde = bus.read32((self.cr3 & !0xFFF) | ((linear >> 22) << 2));
        if pde & pte::PRESENT == 0 {
            return None;
        }
        if pde & pte::LARGE != 0 && self.cr4 & cr4::PSE != 0 {
            return Some((pde & 0xFFC0_0000) | (linear & 0x003F_FFFF));
        }
        let entry = bus.read32((pde & !0xFFF) | (((linear >> 12) & 0x3FF) << 2));
        (entry & pte::PRESENT != 0).then_some((entry & !0xFFF) | (linear & 0xFFF))
    }

    #[inline(never)]
    fn walk<B: Bus>(&mut self, bus: &mut B, linear: u32, write: bool, user: bool) -> Result<u32> {
        if self.cr4 & cr4::PAE != 0 {
            return unimplemented("PAE paging");
        }
        let wp = self.cr0 & cr0::WP != 0;
        let pde_addr = (self.cr3 & !0xFFF) | ((linear >> 22) << 2);
        let pde = bus.read32(pde_addr);
        if pde & pte::PRESENT == 0 {
            return self.page_fault(linear, false, write, user);
        }
        let large = pde & pte::LARGE != 0 && self.cr4 & cr4::PSE != 0;
        let (leaf, leaf_addr, rights_bits, phys) = if large {
            (pde, pde_addr, pde, (pde & 0xFFC0_0000) | (linear & 0x003F_F000))
        } else {
            let pte_addr = (pde & !0xFFF) | (((linear >> 12) & 0x3FF) << 2);
            let entry = bus.read32(pte_addr);
            if entry & pte::PRESENT == 0 {
                return self.page_fault(linear, false, write, user);
            }
            (entry, pte_addr, pde & entry, entry & !0xFFF)
        };
        let user_ok = rights_bits & pte::USER != 0;
        let writable = rights_bits & pte::WRITABLE != 0;
        let allowed =
            if user { user_ok && (!write || writable) } else { !write || !wp || writable };
        if !allowed {
            return self.page_fault(linear, true, write, user);
        }

        if !large && pde & pte::ACCESSED == 0 {
            bus.write32(pde_addr, pde | pte::ACCESSED);
        }
        let mut updated = leaf | pte::ACCESSED;
        if write {
            updated |= pte::DIRTY;
        }
        if updated != leaf {
            bus.write32(leaf_addr, updated);
        }

        let mut rights = 0;
        if user_ok {
            rights |= right::USER;
        }
        if !wp || writable {
            rights |= right::WRITE_SUPERVISOR;
        }
        if user_ok && writable {
            rights |= right::WRITE_USER;
        }
        if updated & pte::DIRTY != 0 {
            rights |= right::DIRTY;
        }
        if updated & pte::GLOBAL != 0 && self.cr4 & cr4::PGE != 0 {
            rights |= right::GLOBAL;
        }
        self.tlb.entries[index(linear)] = TlbEntry { tag: (linear & !0xFFF) | VALID, phys, rights };
        self.tlb.drop_fast(index(linear));
        Ok(phys | (linear & 0xFFF))
    }

    #[cold]
    fn page_fault<T>(&mut self, linear: u32, present: bool, write: bool, user: bool) -> Result<T> {
        self.cr2 = linear;
        let code = u32::from(present) | (u32::from(write) << 1) | (u32::from(user) << 2);
        fault(vector::PF, code)
    }

    /// Reads at a linear address. `user` is the access's privilege (CPL 3
    /// for ordinary accesses, false for descriptor tables).
    pub(crate) fn read_linear<B: Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        size: Size,
        user: bool,
    ) -> Result<u32> {
        let n = size.bytes();
        if (linear & 0xFFF) + n <= 0x1000 {
            let phys = self.translate(bus, linear, false, user)?;
            return Ok(match size {
                Size::Byte => u32::from(bus.read8(phys)),
                Size::Word => u32::from(bus.read16(phys)),
                Size::Dword => bus.read32(phys),
            });
        }
        let (first, second) = self.split(bus, linear, false, user)?;
        let mut value = 0;
        for i in 0..n {
            let byte = if (linear & 0xFFF) + i < 0x1000 {
                bus.read8(first + i)
            } else {
                bus.read8(second + (linear & 0xFFF) + i - 0x1000)
            };
            value |= u32::from(byte) << (8 * i);
        }
        Ok(value)
    }

    /// Writes at a linear address. A write that crosses a page translates
    /// both pages before writing either, so a fault leaves memory unchanged.
    pub(crate) fn write_linear<B: Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        size: Size,
        value: u32,
        user: bool,
    ) -> Result<()> {
        let n = size.bytes();
        if (linear & 0xFFF) + n <= 0x1000 {
            let phys = self.translate(bus, linear, true, user)?;
            match size {
                Size::Byte => bus.write8(phys, value as u8),
                Size::Word => bus.write16(phys, value as u16),
                Size::Dword => bus.write32(phys, value),
            }
            return Ok(());
        }
        let (first, second) = self.split(bus, linear, true, user)?;
        for i in 0..n {
            let byte = (value >> (8 * i)) as u8;
            if (linear & 0xFFF) + i < 0x1000 {
                bus.write8(first + i, byte);
            } else {
                bus.write8(second + (linear & 0xFFF) + i - 0x1000, byte);
            }
        }
        Ok(())
    }

    /// The physical addresses of both pages of a page-crossing access.
    fn split<B: Bus>(
        &mut self,
        bus: &mut B,
        linear: u32,
        write: bool,
        user: bool,
    ) -> Result<(u32, u32)> {
        let first = self.translate(bus, linear, write, user)?;
        let next = (linear | 0xFFF).wrapping_add(1);
        let second = self.translate(bus, next, write, user)?;
        Ok((first, second))
    }

    /// Checks an access through a segment and returns its linear address.
    #[inline]
    pub(crate) fn linear(&self, seg: Seg, offset: u32, size: Size, write: bool) -> Result<u32> {
        let s = &self.segs[seg as usize];
        let fail = || if seg == Seg::Ss { fault(vector::SS, 0) } else { gp(0) };
        // Real mode checks limits only.
        if self.protected() && (!s.usable || (write && !s.writable()) || (!write && !s.readable()))
        {
            return fail();
        }
        let last = offset.wrapping_add(size.bytes() - 1);
        if s.expand_down() {
            let top = if s.big { u32::MAX } else { 0xFFFF };
            if offset <= s.limit || last > top || last < offset {
                return fail();
            }
        } else if last > s.limit || (last < offset && s.limit != u32::MAX) {
            return fail();
        }
        Ok(s.base.wrapping_add(offset))
    }

    /// Reads through a segment.
    #[inline]
    pub(crate) fn read<B: Bus>(
        &mut self,
        bus: &mut B,
        seg: Seg,
        offset: u32,
        size: Size,
    ) -> Result<u32> {
        let linear = self.linear(seg, offset, size, false)?;
        let user = self.cpl == 3;
        self.read_linear(bus, linear, size, user)
    }

    /// Writes through a segment.
    #[inline]
    pub(crate) fn write<B: Bus>(
        &mut self,
        bus: &mut B,
        seg: Seg,
        offset: u32,
        size: Size,
        value: u32,
    ) -> Result<()> {
        let linear = self.linear(seg, offset, size, true)?;
        let user = self.cpl == 3;
        self.write_linear(bus, linear, size, value, user)
    }

    /// The stack pointer masked to the stack size (SS.B).
    #[inline]
    pub(crate) fn sp(&self) -> u32 {
        if self.segs[Seg::Ss as usize].big {
            self.regs[reg::ESP]
        } else {
            self.regs[reg::ESP] & 0xFFFF
        }
    }

    /// Sets the stack pointer, keeping ESP's high half on a 16-bit stack.
    #[inline]
    pub(crate) fn set_sp(&mut self, sp: u32) {
        if self.segs[Seg::Ss as usize].big {
            self.regs[reg::ESP] = sp;
        } else {
            self.regs[reg::ESP] = (self.regs[reg::ESP] & 0xFFFF_0000) | (sp & 0xFFFF);
        }
    }

    /// Pushes a value of `size` (Word or Dword).
    #[inline]
    pub(crate) fn push<B: Bus>(&mut self, bus: &mut B, size: Size, value: u32) -> Result<()> {
        let sp = self.sp().wrapping_sub(size.bytes());
        let sp = if self.segs[Seg::Ss as usize].big { sp } else { sp & 0xFFFF };
        self.write(bus, Seg::Ss, sp, size, value)?;
        self.set_sp(sp);
        Ok(())
    }

    /// Pops a value of `size`.
    #[inline]
    pub(crate) fn pop<B: Bus>(&mut self, bus: &mut B, size: Size) -> Result<u32> {
        let sp = self.sp();
        let value = self.read(bus, Seg::Ss, sp, size)?;
        self.set_sp(sp.wrapping_add(size.bytes()));
        Ok(value)
    }

    /// Reads the value `depth` bytes above the top of the stack without
    /// popping it.
    pub(crate) fn peek_stack<B: Bus>(
        &mut self,
        bus: &mut B,
        depth: u32,
        size: Size,
    ) -> Result<u32> {
        let sp = self.sp().wrapping_add(depth);
        let sp = if self.segs[Seg::Ss as usize].big { sp } else { sp & 0xFFFF };
        self.read(bus, Seg::Ss, sp, size)
    }
}

/// A [`Fault`] for a privileged instruction run outside ring 0.
pub(crate) fn require_ring0(cpu: &Cpu) -> Result<()> {
    if cpu.protected() && cpu.cpl != 0 {
        Err(Fault::Exception(vector::GP, Some(0)))
    } else {
        Ok(())
    }
}
