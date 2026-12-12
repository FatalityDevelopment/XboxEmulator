//! Blocks: small register-machine programs compiled to native code.

use std::fmt;

use crate::x64::{Alu, AsmError, AsmLabel, Assembler, Condition, Indexed, Reg, Shift, Size};

/// Number of temporaries a block can use.
pub const TEMPS: usize = 10;

/// Temporaries a [`Op::Call`] keeps: `Temp(6)` to `Temp(9)` (the others,
/// in caller-saved registers, are clobbered).
pub const KEPT: u8 = 6;

/// The host registers of the temporaries: caller-saved in the System V
/// convention, then `r12` to `r15`, which the entry trampoline
/// (`memory.rs`) saves and restores and helpers keep.
const TEMP_REGISTERS: [Reg; TEMPS] = [
    Reg::Rax,
    Reg::Rdx,
    Reg::R8,
    Reg::R9,
    Reg::R10,
    Reg::R11,
    Reg::R12,
    Reg::R13,
    Reg::R14,
    Reg::R15,
];
/// The register holding the state pointer (set by the trampoline, and
/// again from the frame after each call).
const STATE: Reg = Reg::Rbx;
/// The register holding the frame's address (set by the trampoline).
const FRAME: Reg = Reg::Rbp;
/// The register a memory's pointer is loaded into for an access.
const BASE: Reg = Reg::Rsi;
/// Scratch register for shift counts, flags and addresses (caller-saved,
/// never a temporary).
const SCRATCH: Reg = Reg::Rcx;
/// Largest memory a block can address: masks and bounds must fit a signed
/// 32-bit immediate.
const MAX_MEMORY: usize = 1 << 30;

/// A 64-bit temporary, `Temp(0)` to `Temp(TEMPS - 1)`. Temporaries start
/// with unspecified values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Temp(pub u8);

/// A jump target inside a block, numbered by the block's author.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label(pub u16);

/// Bytes moved by a memory access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Width {
    /// 1 byte.
    Byte,
    /// 2 bytes.
    Half,
    /// 4 bytes.
    Word,
    /// 8 bytes.
    Double,
}

impl Width {
    /// The access size in bytes.
    pub const fn bytes(self) -> usize {
        match self {
            Self::Byte => 1,
            Self::Half => 2,
            Self::Word => 4,
            Self::Double => 8,
        }
    }

    const fn size(self) -> Size {
        match self {
            Self::Byte => Size::Byte,
            Self::Half => Size::Half,
            Self::Word => Size::Word,
            Self::Double => Size::Double,
        }
    }
}

/// An arithmetic operation on doubles ([`Op::Float`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Float {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division.
    Div,
}

/// What a block works on: `slots` 64-bit state slots, `memory` bytes of
/// memory and `second` bytes of a second memory (each 0, or a power of two
/// from 8 to 1 GiB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// State slots.
    pub slots: usize,
    /// Memory bytes.
    pub memory: usize,
    /// Second memory bytes.
    pub second: usize,
}

/// Which of a block's two memories an access goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Region {
    /// The memory ([`Layout::memory`]).
    Main,
    /// The second memory ([`Layout::second`]).
    Second,
}

/// One operation of a block. Arithmetic is 64-bit and wraps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// `temp = value`.
    Const(Temp, u64),
    /// `temp = state[slot]`.
    Load(Temp, usize),
    /// `state[slot] = temp`.
    Store(usize, Temp),
    /// `destination = source`.
    Move(Temp, Temp),
    /// `destination += source`.
    Add(Temp, Temp),
    /// `temp += value` (sign-extended).
    AddConst(Temp, i32),
    /// `destination -= source`.
    Sub(Temp, Temp),
    /// `destination *= source` (the low 64 bits of the product).
    Mul(Temp, Temp),
    /// `destination &= source`.
    And(Temp, Temp),
    /// `temp &= value` (sign-extended).
    AndConst(Temp, i32),
    /// `destination |= source`.
    Or(Temp, Temp),
    /// `destination ^= source`.
    Xor(Temp, Temp),
    /// `temp <<= count` (`count` < 64).
    ShiftLeft(Temp, u8),
    /// `temp >>= count`, filling with zeros.
    ShiftRight(Temp, u8),
    /// `temp >>= count`, filling with the sign bit.
    ShiftRightArithmetic(Temp, u8),
    /// `destination <<= count % 64`.
    ShiftLeftBy(Temp, Temp),
    /// `destination >>= count % 64`, filling with zeros.
    ShiftRightBy(Temp, Temp),
    /// `destination >>= count % 64`, filling with the sign bit.
    ShiftRightArithmeticBy(Temp, Temp),
    /// `temp = temp as i32 as u64`.
    SignExtend32(Temp),
    /// `temp = temp as u32 as u64`.
    ZeroExtend32(Temp),
    /// `destination = (destination as i64) < (source as i64)` (0 or 1).
    SetLess(Temp, Temp),
    /// `destination = destination < source` (0 or 1).
    SetLessUnsigned(Temp, Temp),
    /// Reads `width` bytes of memory `region` (little-endian), zero- or
    /// sign-extended. The offset is `address` wrapped to the region's
    /// size and rounded down to a multiple of the width.
    LoadMemory {
        /// Destination.
        temp: Temp,
        /// Byte offset.
        address: Temp,
        /// Access size.
        width: Width,
        /// Sign-extend rather than zero-extend.
        signed: bool,
        /// The memory read.
        region: Region,
    },
    /// `temp = state[base + (index & 7)]`: one of eight slots from `base`.
    LoadIndexed {
        /// Destination.
        temp: Temp,
        /// The first of the eight slots.
        base: usize,
        /// Which one (its low three bits).
        index: Temp,
    },
    /// `state[base + (index & 7)] = value`.
    StoreIndexed {
        /// The first of the eight slots.
        base: usize,
        /// Which one (its low three bits).
        index: Temp,
        /// Value written.
        value: Temp,
    },
    /// `destination = destination op source`, both holding the bits of
    /// IEEE doubles, rounded to nearest (the host's default mode).
    Float(Float, Temp, Temp),
    /// `temp` = the bits of the single nearest to the double whose bits it
    /// holds (zero-extended), as Rust's `as f32`.
    DoubleToSingle(Temp),
    /// `temp` = the bits of the double equal to the single in its low 32
    /// bits, as Rust's `as f64` (a signalling NaN comes out quiet).
    SingleToDouble(Temp),
    /// Writes the low `width` bytes of `value` to memory `region`, at an
    /// offset formed as for [`Op::LoadMemory`].
    StoreMemory {
        /// Byte offset.
        address: Temp,
        /// Value written.
        value: Temp,
        /// Access size.
        width: Width,
        /// The memory written.
        region: Region,
    },
    /// Reads `width` bytes of memory `region` at offset `address`, which
    /// need not be aligned, zero-extended; if the bytes are not all inside
    /// the region, continues at `outside` instead, reading nothing.
    LoadChecked {
        /// Destination.
        temp: Temp,
        /// Byte offset.
        address: Temp,
        /// Access size.
        width: Width,
        /// The memory read.
        region: Region,
        /// Where an access outside the region goes.
        outside: Label,
    },
    /// Writes the low `width` bytes of `value` to memory `region` at offset
    /// `address`, checked as for [`Op::LoadChecked`].
    StoreChecked {
        /// Byte offset.
        address: Temp,
        /// Value written.
        value: Temp,
        /// Access size.
        width: Width,
        /// The memory written.
        region: Region,
        /// Where an access outside the region goes.
        outside: Label,
    },
    /// Marks the position jumps to this label go to.
    Label(Label),
    /// Continues at the label.
    Jump(Label),
    /// Continues at the label if `temp` is zero.
    JumpIfZero(Temp, Label),
    /// Continues at the label if `temp` is not zero.
    JumpIfNotZero(Temp, Label),
    /// Leaves the block with `temp` as its result.
    Return(Temp),
    /// Calls helper `helper` of the block's [`Context`] with the values of
    /// `args`, putting what it returns in `result`. Temporaries below
    /// [`KEPT`] other than `result` are clobbered.
    Call {
        /// The helper's number, given to [`Context::call`].
        helper: u32,
        /// The arguments.
        args: [Temp; 3],
        /// Where the helper's result goes.
        result: Temp,
    },
    /// Leaves the block for the block registered under `temp`'s value in
    /// the arena's dispatch table ([`Arena::set_dispatch`]), which runs on
    /// the same context; if none is, returns `temp`, as [`Op::Return`]
    /// does. Temporaries below [`KEPT`] are clobbered either way.
    Dispatch(Temp),
    /// Leaves the block for the block this exit is linked to
    /// ([`Arena::link`]), which runs on the same context. While the exit
    /// is linked to none (as when compiled), returns `value | (n + 1) <<
    /// 44`, where `n` is the exit's link index (see
    /// [`Arena::returned_link`]); `value` must fit 44 bits.
    Link(u64),
}

/// What a block runs on: its state slots, its two memories and the
/// helpers it calls. The slices must keep the lengths the block was
/// compiled for (they are checked when the block starts and after each
/// call, which panics otherwise). A helper may change anything, the
/// slices included: the block looks at them again after each call.
pub trait Context {
    /// The state slots.
    fn state(&mut self) -> &mut [u64];
    /// The memory.
    fn memory(&mut self) -> &mut [u8];
    /// The second memory.
    fn second(&mut self) -> &mut [u8];
    /// Runs helper `helper` (an [`Op::Call`]) on `args`.
    fn call(&mut self, helper: u64, args: [u64; 3]) -> u64;
}

/// Why a block could not be compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// An operation names a state slot the block was not given.
    SlotOutOfRange {
        /// The slot named.
        slot: usize,
        /// The number of slots the block was compiled for.
        slots: usize,
    },
    /// An operation names a temporary that does not exist.
    NoSuchTemp(u8),
    /// A shift count of 64 or more.
    ShiftTooLong(u8),
    /// A memory size that is not 0 or a power of two from 8 to 1 GiB, or
    /// a memory access in a block without that memory.
    BadMemorySize(usize),
    /// A jump to a label the block does not contain.
    UnboundLabel,
    /// A label marked twice.
    DuplicateLabel,
    /// The arena has no room left for the block.
    Full,
    /// The system refused to provide executable memory.
    Memory(std::io::ErrorKind),
    /// There is no backend for this processor.
    UnsupportedHost,
    /// A [`Op::Link`] value wider than 44 bits.
    BadLinkValue(u64),
    /// A block using [`Op::Dispatch`] works on another layout than the
    /// arena's dispatch table.
    DispatchLayout,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SlotOutOfRange { slot, slots } => {
                write!(f, "state slot {slot} is outside the block's {slots} slots")
            }
            Self::NoSuchTemp(temp) => write!(f, "temporary {temp} does not exist ({TEMPS} do)"),
            Self::ShiftTooLong(count) => write!(f, "shift by {count} bits"),
            Self::BadMemorySize(size) => write!(f, "memory of {size} bytes"),
            Self::UnboundLabel => f.write_str("jump to a label the block does not contain"),
            Self::DuplicateLabel => f.write_str("label marked twice"),
            Self::Full => f.write_str("no room left for the block"),
            Self::Memory(kind) => write!(f, "no executable memory: {kind}"),
            Self::UnsupportedHost => f.write_str("no native code backend for this processor"),
            Self::BadLinkValue(value) => write!(f, "link exit value {value:#x} is too wide"),
            Self::DispatchLayout => {
                f.write_str("a dispatching block works on another layout than its arena's table")
            }
        }
    }
}

impl std::error::Error for Error {}

/// Names a block of an [`Arena`]. Ids of blocks dropped by
/// [`Arena::clear`] are refused by [`Arena::run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockId {
    index: u32,
    epoch: u32,
}

/// Names a [`Op::Link`] exit of a block of an [`Arena`], to point at
/// another block. Like [`BlockId`]s, ids from before [`Arena::clear`] are
/// refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinkId {
    index: u32,
    epoch: u32,
}

/// An exit's slot in the link table.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
struct LinkSlot {
    /// Address of the exit's return stub, where an unlinked exit goes.
    stub: u64,
    /// What the block owning the exit works on.
    layout: Layout,
}

/// Largest number of link exits: results keep `index + 1` in bits 44-63.
const MAX_LINKS: usize = (1 << 20) - 1;

/// Entries of an arena's dispatch table ([`Op::Dispatch`]), a power of
/// two: a key is looked up at entry `(key >> 2) % DISPATCH_ENTRIES`.
pub const DISPATCH_ENTRIES: usize = 8192;

/// Bytes the arena keeps at the start of its code for the dispatch table's
/// miss stub, a lone `ret`.
#[cfg(target_arch = "x86_64")]
const MISS_STUB: usize = 16;

/// Where a block's code starts and what it works on.
#[derive(Debug, Clone, Copy)]
struct Entry {
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    offset: usize,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    len: usize,
    layout: Layout,
}

/// Native code for many blocks in one region of executable memory.
///
/// Blocks can be linked: an [`Op::Link`] exit jumps through its slot in
/// the arena's link table, which holds the address of the exit's own
/// return stub or of the entry of a block with the same [`Layout`]
/// ([`Arena::link`]). The table never moves, so code refers to its slots
/// by address.
///
/// An [`Op::Dispatch`] exit looks its value up in the arena's dispatch
/// table instead: [`DISPATCH_ENTRIES`] pairs of a code address and a key,
/// direct-mapped. Each code address is the entry of a block of the table's
/// one layout or the *miss stub*, a `ret` at the start of the arena's code.
/// Free entries hold the miss stub with key 0, so a lookup of 0 that finds
/// one returns 0, which is what a miss returns anyway.
pub struct Arena {
    #[cfg(target_arch = "x86_64")]
    code: crate::memory::Code,
    /// Bytes of the region in use.
    used: usize,
    blocks: Vec<Entry>,
    /// Jump targets of the link exits, read by the native code.
    links: Box<[u64]>,
    /// The link slots in use.
    link_slots: Vec<LinkSlot>,
    /// The dispatch table: per entry, the code address, then the key.
    dispatch: Box<[u64]>,
    /// What the blocks the dispatch table names and the blocks that
    /// dispatch work on, once one of either exists.
    dispatch_layout: Option<Layout>,
    /// Bumped by [`Arena::clear`], so older ids are refused.
    epoch: u32,
}

impl fmt::Debug for Arena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Arena")
            .field("used", &self.used)
            .field("blocks", &self.blocks.len())
            .field("links", &self.link_slots.len())
            .field("epoch", &self.epoch)
            .finish_non_exhaustive()
    }
}

impl Arena {
    /// Maps a region of at least `capacity` bytes.
    pub fn new(capacity: usize) -> Result<Self, Error> {
        #[cfg(target_arch = "x86_64")]
        {
            let code =
                crate::memory::Code::new(capacity).map_err(|error| Error::Memory(error.kind()))?;
            // A link exit is more than 16 bytes of code, so this many
            // slots are never what fills an arena.
            let links = vec![0; (code.capacity() / 16).min(MAX_LINKS)].into_boxed_slice();
            let used = crate::memory::Code::RESERVED;
            let mut arena = Self {
                code,
                used,
                blocks: Vec::new(),
                links,
                link_slots: Vec::new(),
                dispatch: vec![0; 2 * DISPATCH_ENTRIES].into_boxed_slice(),
                dispatch_layout: None,
                epoch: 0,
            };
            if arena.code.capacity() < used + MISS_STUB {
                return Err(Error::Full);
            }
            // The miss stub: `ret`, with the value already in `rax`.
            arena.code.write(used, &[0xc3]).map_err(|error| Error::Memory(error.kind()))?;
            arena.used = used + MISS_STUB;
            arena.clear_dispatch();
            Ok(arena)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = capacity;
            Err(Error::UnsupportedHost)
        }
    }

    /// Compiles `ops` for `layout` into the arena. Execution starts at the
    /// first operation; running off the end returns 0. Its link exits
    /// start unlinked.
    pub fn add(&mut self, ops: &[Op], layout: Layout) -> Result<BlockId, Error> {
        let first = self.link_slots.len();
        let exits = ops.iter().filter(|op| matches!(op, Op::Link(_))).count();
        if first + exits > self.links.len() {
            return Err(Error::Full);
        }
        if ops.iter().any(|op| matches!(op, Op::Dispatch(_))) {
            match self.dispatch_layout {
                Some(dispatch) if dispatch != layout => return Err(Error::DispatchLayout),
                _ => self.dispatch_layout = Some(layout),
            }
        }
        let table = Links { address: self.links.as_ptr() as usize as u64, first };
        let dispatch = self.dispatch.as_ptr() as usize as u64;
        let Emitted { code: bytes, stubs } = emit(ops, layout, table, dispatch)?;
        #[cfg(target_arch = "x86_64")]
        {
            // Blocks start on 16-byte boundaries, which suits the fetcher.
            let offset = self.used.next_multiple_of(16);
            if offset + bytes.len() > self.code.capacity() {
                return Err(Error::Full);
            }
            let index = u32::try_from(self.blocks.len()).map_err(|_| Error::Full)?;
            // `emit` has checked every slot and memory access against
            // `layout`, which is what `run` relies on.
            self.code.write(offset, &bytes).map_err(|error| Error::Memory(error.kind()))?;
            self.used = offset + bytes.len();
            for stub in stubs {
                let stub = self.code.address(offset + stub);
                self.links[self.link_slots.len()] = stub;
                self.link_slots.push(LinkSlot { stub, layout });
            }
            self.blocks.push(Entry { offset, len: bytes.len(), layout });
            Ok(BlockId { index, epoch: self.epoch })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (bytes, stubs);
            Err(Error::UnsupportedHost)
        }
    }

    /// Points link exit `from` at block `to`: taking the exit runs `to`.
    ///
    /// # Panics
    ///
    /// If either id is not of this arena since its last clear, or the two
    /// blocks work on different layouts.
    pub fn link(&mut self, from: LinkId, to: BlockId) {
        let slot = self.link_slot(from);
        let entry = self.entry(to);
        assert_eq!(slot.layout, entry.layout, "linked blocks work on the same layout");
        #[cfg(target_arch = "x86_64")]
        {
            self.links[from.index as usize] = self.code.address(entry.offset);
        }
    }

    /// Makes link exit `from` return again, as when it was compiled.
    ///
    /// # Panics
    ///
    /// If `from` is not of this arena since its last clear.
    pub fn unlink(&mut self, from: LinkId) {
        let slot = self.link_slot(from);
        self.links[from.index as usize] = slot.stub;
    }

    /// Registers block `to` under `key` in the dispatch table: an
    /// [`Op::Dispatch`] exit with that value runs it. It replaces whatever
    /// shared its entry. With `None`, only takes `key` out.
    ///
    /// # Panics
    ///
    /// If `to` is not a block of this arena since its last clear, or works
    /// on another layout than the blocks that dispatch.
    pub fn set_dispatch(&mut self, key: u64, to: Option<BlockId>) {
        let at = 2 * ((key >> 2) as usize % DISPATCH_ENTRIES);
        let Some(to) = to else {
            if self.dispatch[at + 1] == key {
                self.dispatch[at] = self.miss_stub();
                self.dispatch[at + 1] = 0;
            }
            return;
        };
        let entry = self.entry(to);
        let layout = *self.dispatch_layout.get_or_insert(entry.layout);
        assert_eq!(layout, entry.layout, "dispatched blocks work on the dispatching layout");
        #[cfg(target_arch = "x86_64")]
        {
            self.dispatch[at] = self.code.address(entry.offset);
            self.dispatch[at + 1] = key;
        }
    }

    /// Empties the dispatch table: every [`Op::Dispatch`] returns.
    pub fn clear_dispatch(&mut self) {
        let miss = self.miss_stub();
        for pair in self.dispatch.chunks_exact_mut(2) {
            pair.copy_from_slice(&[miss, 0]);
        }
    }

    /// Address of the miss stub.
    fn miss_stub(&self) -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            self.code.address(crate::memory::Code::RESERVED)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    }

    /// The unlinked exit that returned `result`, if any: blocks that link
    /// keep bits 44-63 of their other results clear.
    pub fn returned_link(&self, result: u64) -> Option<LinkId> {
        let index = u32::try_from(result >> 44).ok()?.checked_sub(1)?;
        let exists = (index as usize) < self.link_slots.len();
        exists.then_some(LinkId { index, epoch: self.epoch })
    }

    /// Where block `id`'s host code is: its address and length in bytes
    /// (for profilers).
    ///
    /// # Panics
    ///
    /// If `id` is not a block of this arena since its last clear.
    #[cfg(target_arch = "x86_64")]
    #[must_use]
    pub fn code_range(&self, id: BlockId) -> (u64, usize) {
        let e = self.entry(id);
        (self.code.address(e.offset), e.len)
    }

    /// What block `id` works on.
    ///
    /// # Panics
    ///
    /// If `id` is not a block of this arena since its last clear.
    pub fn layout(&self, id: BlockId) -> Layout {
        self.entry(id).layout
    }

    /// Runs block `id` on `context` and returns its result.
    ///
    /// # Panics
    ///
    /// If `id` is not a block of this arena since its last clear, or the
    /// context's state is shorter or its memories of other sizes than the
    /// block was compiled for, when it starts or after a call.
    #[inline]
    pub fn run<C: Context>(&self, id: BlockId, context: &mut C) -> u64 {
        let entry = self.entry(id);
        #[cfg(target_arch = "x86_64")]
        {
            let Layout { slots, memory, second } = entry.layout;
            self.code.run_verified(entry.offset, context, slots, memory, second)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (entry, context);
            unreachable!("blocks only exist where there is a backend")
        }
    }

    /// Drops every block, making room for new ones.
    pub fn clear(&mut self) {
        self.blocks.clear();
        // The slots' targets are stale, but only code compiled from now on
        // (which sets its slots first) can reach them.
        self.link_slots.clear();
        self.clear_dispatch();
        #[cfg(target_arch = "x86_64")]
        {
            // The miss stub stays.
            self.used = crate::memory::Code::RESERVED + MISS_STUB;
        }
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Number of blocks.
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Whether the arena holds no blocks.
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Bytes of code in the arena.
    pub fn used(&self) -> usize {
        self.used
    }

    fn entry(&self, id: BlockId) -> Entry {
        let entry = self.blocks.get(id.index as usize).filter(|_| id.epoch == self.epoch);
        *entry.expect("the block belongs to this arena")
    }

    fn link_slot(&self, id: LinkId) -> LinkSlot {
        let slot = self.link_slots.get(id.index as usize).filter(|_| id.epoch == self.epoch);
        *slot.expect("the link belongs to this arena")
    }
}

/// The link table a block is compiled against.
#[derive(Debug, Clone, Copy)]
struct Links {
    /// Address of the table.
    address: u64,
    /// The slot of the block's first link exit; the others follow.
    first: usize,
}

/// A block's code.
struct Emitted {
    code: Vec<u8>,
    /// Offsets of the return stubs of the link exits, in order.
    stubs: Vec<usize>,
}

/// A single block in an arena of its own.
#[derive(Debug)]
pub struct Block {
    arena: Arena,
    id: BlockId,
}

impl Block {
    /// Compiles `ops` for `layout`. Execution starts at the first
    /// operation; running off the end returns 0.
    pub fn compile(ops: &[Op], layout: Layout) -> Result<Self, Error> {
        let size = emit(ops, layout, Links { address: 0, first: 0 }, 0)?.code.len();
        #[cfg(target_arch = "x86_64")]
        let size = size + (crate::memory::Code::RESERVED + MISS_STUB).next_multiple_of(16);
        let mut arena = Arena::new(size)?;
        let id = arena.add(ops, layout)?;
        Ok(Self { arena, id })
    }

    /// What the block works on.
    pub fn layout(&self) -> Layout {
        self.arena.layout(self.id)
    }

    /// Runs the block on `context` and returns its result.
    ///
    /// # Panics
    ///
    /// As [`Arena::run`].
    pub fn run<C: Context>(&self, context: &mut C) -> u64 {
        self.arena.run(self.id, context)
    }
}

/// Checks `ops` and translates them to x86-64 code: a function entered
/// with the frame (`memory.rs`) in [`FRAME`] and the state pointer in
/// [`STATE`] that reads and writes only slots below `layout.slots`, bytes
/// below `layout.memory` of the memory and bytes below `layout.second` of
/// the second memory (loading the memories' pointers from the frame for
/// each access, and the state pointer again after each call), writes only
/// [`TEMP_REGISTERS`], [`SCRATCH`], [`BASE`], `xmm0`, `xmm1` and the
/// argument register of its calls (caller-saved, or saved by the
/// trampoline), calls only the
/// frame's callback with the frame as argument, jumps only inside itself
/// or through its slots of the link table `links` (whose targets [`Arena`]
/// keeps to its own stubs and blocks of the same layout) or through the
/// dispatch table at `dispatch` (whose targets [`Arena`] keeps to its miss
/// stub and blocks of the layout of every block that dispatches), and always
/// returns unless the program loops forever. `Arena::run` is sound because
/// of exactly these properties, so each arm below must keep them.
fn emit(ops: &[Op], layout: Layout, links: Links, dispatch: u64) -> Result<Emitted, Error> {
    let Layout { slots, memory, second } = layout;
    for size in [memory, second] {
        if size != 0 && !(size.is_power_of_two() && (8..=MAX_MEMORY).contains(&size)) {
            return Err(Error::BadMemorySize(size));
        }
    }
    let register = |temp: Temp| {
        TEMP_REGISTERS.get(usize::from(temp.0)).copied().ok_or(Error::NoSuchTemp(temp.0))
    };
    // Byte offset of a slot, which must fit the 32-bit displacement.
    let offset = |slot: usize| {
        let in_range = slot < slots;
        let offset = slot.checked_mul(8).and_then(|bytes| i32::try_from(bytes).ok());
        offset.filter(|_| in_range).ok_or(Error::SlotOutOfRange { slot, slots })
    };
    let count = |count: u8| if count < 64 { Ok(count) } else { Err(Error::ShiftTooLong(count)) };
    let region_of = |region: Region| match region {
        Region::Main => (memory, crate::memory::frame::MEMORY),
        Region::Second => (second, crate::memory::frame::SECOND),
    };
    // Mask keeping a `width` access inside its memory: wrapped to the
    // size, rounded down to the width. Both are powers of two, so the
    // access ends at or before the memory's end. And the address form.
    let memory_access = |width: Width, region: Region| {
        let (size, pointer) = region_of(region);
        let bytes = width.bytes();
        if size < bytes || size < 8 {
            return Err(Error::BadMemorySize(size));
        }
        let mask = i32::try_from((size - 1) & !(bytes - 1)).expect("memory is at most 1 GiB");
        Ok((mask, pointer))
    };
    // The last offset a checked `width` access may start at: accesses at
    // offsets above it (as unsigned 64-bit numbers) are refused.
    let checked_access = |width: Width, region: Region| {
        let (size, pointer) = region_of(region);
        if size < 8 {
            return Err(Error::BadMemorySize(size));
        }
        let last = i32::try_from(size - width.bytes()).expect("memory is at most 1 GiB");
        Ok((last, pointer))
    };
    // The access, through the memory's pointer loaded into BASE.
    let at = Indexed { base: BASE, index: SCRATCH, scale: 1, displacement: 0 };

    let mut stubs = Vec::new();

    let mut assembler = Assembler::default();
    let mut labels = std::collections::HashMap::<Label, AsmLabel>::new();
    let mut target = |assembler: &mut Assembler, label: Label| {
        *labels.entry(label).or_insert_with(|| assembler.label())
    };
    for &op in ops {
        match op {
            Op::Const(temp, value) => assembler.mov_immediate(register(temp)?, value),
            Op::Load(temp, slot) => assembler.load(register(temp)?, STATE, offset(slot)?),
            Op::Store(slot, temp) => assembler.store(STATE, offset(slot)?, register(temp)?),
            Op::Move(destination, source) => {
                assembler.mov(register(destination)?, register(source)?);
            }
            Op::Add(destination, source) => {
                assembler.alu(Alu::Add, register(destination)?, register(source)?);
            }
            Op::AddConst(temp, value) => {
                assembler.mov_immediate(SCRATCH, i64::from(value) as u64);
                assembler.alu(Alu::Add, register(temp)?, SCRATCH);
            }
            Op::Sub(destination, source) => {
                assembler.alu(Alu::Sub, register(destination)?, register(source)?);
            }
            Op::Mul(destination, source) => {
                assembler.imul(register(destination)?, register(source)?);
            }
            Op::And(destination, source) => {
                assembler.alu(Alu::And, register(destination)?, register(source)?);
            }
            Op::AndConst(temp, value) => assembler.and_immediate(register(temp)?, value),
            Op::Or(destination, source) => {
                assembler.alu(Alu::Or, register(destination)?, register(source)?);
            }
            Op::Xor(destination, source) => {
                assembler.alu(Alu::Xor, register(destination)?, register(source)?);
            }
            Op::ShiftLeft(temp, bits) => {
                assembler.shift(Shift::Left, register(temp)?, count(bits)?);
            }
            Op::ShiftRight(temp, bits) => {
                assembler.shift(Shift::Right, register(temp)?, count(bits)?);
            }
            Op::ShiftRightArithmetic(temp, bits) => {
                assembler.shift(Shift::RightArithmetic, register(temp)?, count(bits)?);
            }
            Op::ShiftLeftBy(destination, by)
            | Op::ShiftRightBy(destination, by)
            | Op::ShiftRightArithmeticBy(destination, by) => {
                let shift = match op {
                    Op::ShiftLeftBy(..) => Shift::Left,
                    Op::ShiftRightBy(..) => Shift::Right,
                    _ => Shift::RightArithmetic,
                };
                assembler.mov(SCRATCH, register(by)?);
                assembler.shift_by_cl(shift, register(destination)?);
            }
            Op::SignExtend32(temp) => {
                let register = register(temp)?;
                assembler.sign_extend32(register, register);
            }
            Op::ZeroExtend32(temp) => {
                let register = register(temp)?;
                assembler.zero_extend32(register, register);
            }
            Op::SetLess(destination, source) | Op::SetLessUnsigned(destination, source) => {
                let destination = register(destination)?;
                assembler.alu(Alu::Cmp, destination, register(source)?);
                let condition =
                    if matches!(op, Op::SetLess(..)) { Condition::Less } else { Condition::Below };
                assembler.set_if(condition, destination);
            }
            Op::LoadMemory { temp, address, width, signed, region } => {
                let (mask, pointer) = memory_access(width, region)?;
                assembler.load(BASE, FRAME, pointer);
                assembler.mov(SCRATCH, register(address)?);
                assembler.and_immediate(SCRATCH, mask);
                assembler.load_indexed(width.size(), signed, register(temp)?, at);
            }
            Op::StoreMemory { address, value, width, region } => {
                let (mask, pointer) = memory_access(width, region)?;
                assembler.load(BASE, FRAME, pointer);
                assembler.mov(SCRATCH, register(address)?);
                assembler.and_immediate(SCRATCH, mask);
                assembler.store_indexed(width.size(), at, register(value)?);
            }
            // An unsigned compare of the whole 64-bit offset with the last
            // allowed one (positive, so its sign extension is itself): the
            // access happens only when it ends inside the region.
            Op::LoadChecked { temp, address, width, region, outside } => {
                let (last, pointer) = checked_access(width, region)?;
                let (temp, outside) = (register(temp)?, target(&mut assembler, outside));
                assembler.load(BASE, FRAME, pointer);
                assembler.mov(SCRATCH, register(address)?);
                assembler.cmp_immediate(SCRATCH, last);
                assembler.jump_if(Condition::Above, outside);
                assembler.load_indexed(width.size(), false, temp, at);
            }
            Op::StoreChecked { address, value, width, region, outside } => {
                let (last, pointer) = checked_access(width, region)?;
                let (value, outside) = (register(value)?, target(&mut assembler, outside));
                assembler.load(BASE, FRAME, pointer);
                assembler.mov(SCRATCH, register(address)?);
                assembler.cmp_immediate(SCRATCH, last);
                assembler.jump_if(Condition::Above, outside);
                assembler.store_indexed(width.size(), at, value);
            }
            // The index is masked into SCRATCH: the access is one of the
            // eight slots from `base`, all checked to be inside the state.
            Op::LoadIndexed { temp, base, index }
            | Op::StoreIndexed { base, index, value: temp } => {
                let displacement = offset(base)?;
                offset(base + 7)?;
                assembler.mov(SCRATCH, register(index)?);
                assembler.and_immediate(SCRATCH, 7);
                let at = Indexed { base: STATE, index: SCRATCH, scale: 8, displacement };
                if matches!(op, Op::LoadIndexed { .. }) {
                    assembler.load_indexed(Size::Double, false, register(temp)?, at);
                } else {
                    assembler.store_indexed(Size::Double, at, register(temp)?);
                }
            }
            // Through xmm0 and xmm1, caller-saved in every convention (the
            // trampoline's caller keeps nothing there); the rounding mode
            // in MXCSR is the host's, left as it is.
            Op::Float(operation, destination, source) => {
                let opcode = match operation {
                    Float::Add => 0x58,
                    Float::Mul => 0x59,
                    Float::Sub => 0x5c,
                    Float::Div => 0x5e,
                };
                let destination = register(destination)?;
                assembler.movq_to_xmm(0, destination);
                assembler.movq_to_xmm(1, register(source)?);
                assembler.scalar_double(opcode, 0, 1);
                assembler.movq_from_xmm(destination, 0);
            }
            Op::DoubleToSingle(temp) => {
                let temp = register(temp)?;
                assembler.movq_to_xmm(0, temp);
                assembler.scalar_double(0x5a, 0, 0);
                assembler.movd_from_xmm(temp, 0);
            }
            Op::SingleToDouble(temp) => {
                let temp = register(temp)?;
                assembler.movq_to_xmm(0, temp);
                assembler.scalar_single(0x5a, 0, 0);
                assembler.movq_from_xmm(temp, 0);
            }
            Op::Label(label) => {
                let label = target(&mut assembler, label);
                assembler.bind(label);
            }
            Op::Jump(label) => {
                let label = target(&mut assembler, label);
                assembler.jump(label);
            }
            Op::JumpIfZero(temp, label) | Op::JumpIfNotZero(temp, label) => {
                let register = register(temp)?;
                let label = target(&mut assembler, label);
                let condition = if matches!(op, Op::JumpIfZero(..)) {
                    Condition::Zero
                } else {
                    Condition::NotZero
                };
                assembler.alu(Alu::Test, register, register);
                assembler.jump_if(condition, label);
            }
            Op::Return(temp) => {
                let register = register(temp)?;
                if register != Reg::Rax {
                    assembler.mov(Reg::Rax, register);
                }
                assembler.ret();
            }
            // The arguments go to the frame, through SCRATCH; the callback
            // is called with the frame (in `rdi`, caller-saved) and the
            // stack as the trampoline left it, 16-byte aligned. It may
            // clobber every caller-saved register, so the state pointer is
            // loaded again; temporaries from KEPT up are callee-saved.
            Op::Call { helper, args, result } => {
                use crate::memory::frame::{ARGS, CALLBACK};
                let result = register(result)?;
                assembler.mov_immediate(SCRATCH, u64::from(helper));
                assembler.store(FRAME, ARGS, SCRATCH);
                for (n, arg) in (1..).zip(args) {
                    assembler.store(FRAME, ARGS + 8 * n, register(arg)?);
                }
                assembler.mov(Reg::Rdi, FRAME);
                assembler.call_through(FRAME, CALLBACK);
                assembler.load(STATE, FRAME, crate::memory::frame::STATE);
                if result != Reg::Rax {
                    assembler.mov(result, Reg::Rax);
                }
            }
            Op::Dispatch(temp) => {
                // The value goes to `rax` first: a miss, or the miss stub,
                // returns it. `rcx` and `rdx` (a temporary below KEPT,
                // clobbered) then address the entry; the key is compared
                // and the jump goes through the entry's code address.
                let value = register(temp)?;
                if value != Reg::Rax {
                    assembler.mov(Reg::Rax, value);
                }
                let mask = i32::try_from((DISPATCH_ENTRIES - 1) << 4).expect("a small table");
                assembler.mov(SCRATCH, Reg::Rax);
                assembler.shift(Shift::Left, SCRATCH, 2);
                assembler.and_immediate(SCRATCH, mask);
                assembler.mov_immediate64(Reg::Rdx, dispatch);
                assembler.alu(Alu::Add, Reg::Rdx, SCRATCH);
                assembler.load(SCRATCH, Reg::Rdx, 8);
                assembler.alu(Alu::Cmp, SCRATCH, Reg::Rax);
                let miss = assembler.label();
                assembler.jump_if(Condition::NotZero, miss);
                assembler.jump_through(Reg::Rdx);
                assembler.bind(miss);
                assembler.ret();
            }
            Op::Link(value) => {
                if value >> 44 != 0 {
                    return Err(Error::BadLinkValue(value));
                }
                let index = links.first + stubs.len();
                let slot = links.address + 8 * index as u64;
                assembler.mov_immediate64(SCRATCH, slot);
                assembler.jump_through(SCRATCH);
                stubs.push(assembler.position());
                assembler.mov_immediate(Reg::Rax, ((index as u64 + 1) << 44) | value);
                assembler.ret();
            }
        }
    }
    // Running off the end returns 0 rather than executing what follows.
    assembler.mov_immediate(Reg::Rax, 0);
    assembler.ret();
    let code = assembler.finish().map_err(|error| match error {
        AsmError::UnboundLabel => Error::UnboundLabel,
        AsmError::DuplicateLabel => Error::DuplicateLabel,
    })?;
    Ok(Emitted { code, stubs })
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Temp = Temp(0);
    const B: Temp = Temp(1);
    const C: Temp = Temp(2);

    const fn slots(slots: usize) -> Layout {
        Layout { slots, memory: 0, second: 0 }
    }

    #[test]
    fn rejects_programs_that_could_leave_their_state() {
        let compile =
            |ops: &[Op], layout| emit(ops, layout, Links { address: 0, first: 0 }, 0).map(|_| ());
        assert_eq!(
            compile(&[Op::Load(A, 4)], slots(4)),
            Err(Error::SlotOutOfRange { slot: 4, slots: 4 })
        );
        assert_eq!(
            compile(&[Op::Store(usize::MAX / 4, A)], slots(usize::MAX)),
            Err(Error::SlotOutOfRange { slot: usize::MAX / 4, slots: usize::MAX }),
            "the offset does not fit the instruction"
        );
        let load = Op::LoadMemory {
            temp: A,
            address: B,
            width: Width::Double,
            signed: false,
            region: Region::Main,
        };
        assert_eq!(compile(&[load], slots(0)), Err(Error::BadMemorySize(0)), "no memory");
        let checked = Op::LoadChecked {
            temp: A,
            address: B,
            width: Width::Word,
            region: Region::Second,
            outside: Label(0),
        };
        let with_label = [checked, Op::Label(Label(0))];
        assert_eq!(compile(&with_label, slots(0)), Err(Error::BadMemorySize(0)));
        assert_eq!(
            compile(&[], Layout { slots: 0, memory: 24, second: 0 }),
            Err(Error::BadMemorySize(24))
        );
        assert_eq!(compile(&[Op::Const(Temp(10), 0)], slots(1)), Err(Error::NoSuchTemp(10)));
        assert_eq!(
            compile(&[Op::LoadIndexed { temp: A, base: 2, index: B }], slots(9)),
            Err(Error::SlotOutOfRange { slot: 9, slots: 9 }),
            "all eight slots must be inside"
        );
        assert!(compile(&[Op::StoreIndexed { base: 2, index: B, value: A }], slots(10)).is_ok());
        assert_eq!(compile(&[Op::ShiftLeft(A, 64)], slots(1)), Err(Error::ShiftTooLong(64)));
        assert_eq!(compile(&[Op::Jump(Label(1))], slots(1)), Err(Error::UnboundLabel));
        let twice = [Op::Label(Label(1)), Op::Label(Label(1))];
        assert_eq!(compile(&twice, slots(1)), Err(Error::DuplicateLabel));
    }

    #[cfg(target_arch = "x86_64")]
    mod native {
        use super::*;

        /// A context of plain vectors whose helper 1 adds its arguments
        /// and helper 2 grows the state (which the block must survive).
        #[derive(Default)]
        struct Plain {
            state: Vec<u64>,
            memory: Vec<u8>,
            second: Vec<u8>,
            calls: Vec<(u64, [u64; 3])>,
        }

        impl Context for Plain {
            fn state(&mut self) -> &mut [u64] {
                &mut self.state
            }
            fn memory(&mut self) -> &mut [u8] {
                &mut self.memory
            }
            fn second(&mut self) -> &mut [u8] {
                &mut self.second
            }
            fn call(&mut self, helper: u64, args: [u64; 3]) -> u64 {
                self.calls.push((helper, args));
                if helper == 2 {
                    // Moves the state elsewhere.
                    let mut moved = self.state.clone();
                    moved.reserve(1 << 12);
                    self.state = moved;
                }
                args[0].wrapping_add(args[1]).wrapping_add(args[2])
            }
        }

        fn with_state(state: &[u64]) -> Plain {
            Plain { state: state.to_vec(), ..Plain::default() }
        }

        /// Runs `ops` on no state and returns the result.
        fn result(ops: &[Op]) -> u64 {
            Block::compile(ops, slots(0)).unwrap().run(&mut Plain::default())
        }

        #[test]
        fn computes_on_the_state_and_returns_a_value() {
            let ops =
                [Op::Load(A, 0), Op::Load(B, 1), Op::Add(A, B), Op::Store(2, A), Op::Return(B)];
            let block = Block::compile(&ops, slots(3)).unwrap();
            let mut context = with_state(&[40, 2, 0, 99]);
            assert_eq!(block.run(&mut context), 2);
            assert_eq!(context.state, [40, 2, 42, 99], "slot 3 is outside the block");
            assert_eq!(block.layout(), slots(3));
        }

        #[test]
        fn every_operation_matches_rust_arithmetic() {
            let (x, y) = (0xfedc_ba98_7654_3210u64, 0x0123_4567_89ab_cdefu64);
            type Binary = fn(Temp, Temp) -> Op;
            let binary: [(Binary, u64); 8] = [
                (Op::Add, x.wrapping_add(y)),
                (Op::Sub, x.wrapping_sub(y)),
                (Op::Mul, x.wrapping_mul(y)),
                (Op::And, x & y),
                (Op::Or, x | y),
                (Op::Xor, x ^ y),
                (Op::SetLess, 1),
                (Op::SetLessUnsigned, 0),
            ];
            for (op, expected) in binary {
                assert_eq!(
                    result(&[Op::Const(A, x), Op::Const(B, y), op(A, B), Op::Return(A)]),
                    expected
                );
            }
            assert_eq!(
                result(&[Op::Const(C, x), Op::AddConst(C, -0x10), Op::Return(C)]),
                x.wrapping_sub(0x10)
            );
            assert_eq!(result(&[Op::Const(C, x), Op::AndConst(C, -16), Op::Return(C)]), x & !15);
            type ByConstant = fn(Temp, u8) -> Op;
            let shifts: [(ByConstant, u8, u64); 4] = [
                (Op::ShiftLeft, 12, x << 12),
                (Op::ShiftRight, 12, x >> 12),
                (Op::ShiftRightArithmetic, 12, ((x as i64) >> 12) as u64),
                (Op::ShiftRightArithmetic, 63, u64::MAX),
            ];
            for (op, bits, expected) in shifts {
                assert_eq!(result(&[Op::Const(C, x), op(C, bits), Op::Return(C)]), expected);
            }
            // Counts wrap to 6 bits; the count temporary is left alone.
            let by: [(Binary, u64); 3] = [
                (Op::ShiftLeftBy, x << 12),
                (Op::ShiftRightBy, x >> 12),
                (Op::ShiftRightArithmeticBy, ((x as i64) >> 12) as u64),
            ];
            for (op, expected) in by {
                let ops = [
                    Op::Const(A, x),
                    Op::Const(B, 64 + 12),
                    op(A, B),
                    Op::Sub(A, B),
                    Op::Return(A),
                ];
                assert_eq!(result(&ops), expected.wrapping_sub(76));
            }
            assert_eq!(result(&[Op::Const(A, x), Op::SignExtend32(A), Op::Return(A)]), 0x7654_3210);
            assert_eq!(
                result(&[Op::Const(A, y), Op::SignExtend32(A), Op::Return(A)]),
                0xffff_ffff_89ab_cdef
            );
            assert_eq!(result(&[Op::Const(A, y), Op::ZeroExtend32(A), Op::Return(A)]), 0x89ab_cdef);
        }

        #[test]
        fn indexed_slots_wrap_to_eight() {
            let ops = [
                Op::Const(A, 13),
                Op::LoadIndexed { temp: B, base: 1, index: A },
                Op::AddConst(A, 1),
                Op::StoreIndexed { base: 1, index: A, value: B },
                Op::Return(B),
            ];
            let block = Block::compile(&ops, slots(10)).unwrap();
            let state: Vec<u64> = (0..10).map(|n| 100 + n).collect();
            let mut context = with_state(&state);
            // 13 & 7 = 5: slot 6; then slot 7 gets it.
            assert_eq!(block.run(&mut context), 106);
            assert_eq!(context.state[7], 106);
            assert_eq!(context.state[9], 109, "slot 9 is not one of the eight");
        }

        #[test]
        fn doubles_compute_as_in_rust() {
            let values = [1.5f64, -0.1, 3.0e300, 1.0e-310, 0.0, -0.0, f64::INFINITY, f64::NAN, 7.0];
            type Rust = fn(f64, f64) -> f64;
            let operations: [(Float, Rust); 4] = [
                (Float::Add, |x, y| x + y),
                (Float::Sub, |x, y| x - y),
                (Float::Mul, |x, y| x * y),
                (Float::Div, |x, y| x / y),
            ];
            for x in values {
                for y in values {
                    for (operation, rust) in operations {
                        let ops = [
                            Op::Const(A, x.to_bits()),
                            Op::Const(Temp(7), y.to_bits()),
                            Op::Float(operation, A, Temp(7)),
                            Op::Return(A),
                        ];
                        let got = f64::from_bits(result(&ops));
                        let want = rust(x, y);
                        assert!(
                            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                            "{x} {operation:?} {y}: {got} against {want}"
                        );
                    }
                }
                let ops = [
                    Op::Const(Temp(9), x.to_bits()),
                    Op::DoubleToSingle(Temp(9)),
                    Op::Return(Temp(9)),
                ];
                let single = (x as f32).to_bits();
                let back = [
                    Op::Const(Temp(9), u64::from(single) | 0xDEAD_0000_0000_0000),
                    Op::SingleToDouble(Temp(9)),
                    Op::Return(Temp(9)),
                ];
                let wide = f64::from_bits(result(&back));
                let want = f64::from(f32::from_bits(single));
                assert!(
                    wide.to_bits() == want.to_bits() || (wide.is_nan() && want.is_nan()),
                    "{x} as f32 as f64"
                );
                let got = result(&ops);
                assert!(got >> 32 == 0, "zero-extended");
                let want = x as f32;
                assert!(
                    got as u32 == want.to_bits()
                        || (want.is_nan() && f32::from_bits(got as u32).is_nan()),
                    "{x} as f32"
                );
            }
        }

        #[test]
        fn every_temporary_is_a_distinct_register() {
            let temps = (0..TEMPS as u8).map(Temp);
            let value = |n: u8| 0x1_0000_0001 * (u64::from(n) + 1);
            let mut ops: Vec<Op> = temps.clone().map(|t| Op::Const(t, value(t.0))).collect();
            ops.extend(temps.map(|t| Op::Store(usize::from(t.0), t)));
            let mut context = with_state(&[0; TEMPS]);
            Block::compile(&ops, slots(TEMPS)).unwrap().run(&mut context);
            let expected: Vec<u64> = (0..TEMPS as u8).map(value).collect();
            assert_eq!(context.state, expected);
        }

        #[test]
        fn calls_reach_the_helpers_and_keep_the_upper_temporaries() {
            let kept: Vec<Temp> = (KEPT..TEMPS as u8).map(Temp).collect();
            let mut ops: Vec<Op> =
                kept.iter().map(|&t| Op::Const(t, 100 + u64::from(t.0))).collect();
            ops.extend([
                Op::Const(A, 1),
                Op::Const(B, 2),
                Op::Const(C, 3),
                // Helper 2 moves the state: the store after must follow.
                Op::Call { helper: 2, args: [A, B, C], result: Temp(5) },
                Op::Store(0, Temp(5)),
            ]);
            ops.extend(kept.iter().map(|&t| Op::Store(usize::from(t.0), t)));
            let mut context = with_state(&[0; TEMPS]);
            Block::compile(&ops, slots(TEMPS)).unwrap().run(&mut context);
            assert_eq!(context.calls, [(2, [1, 2, 3])]);
            assert_eq!(context.state[0], 6);
            for t in kept {
                assert_eq!(context.state[usize::from(t.0)], 100 + u64::from(t.0));
            }
        }

        #[test]
        fn masked_memory_wraps_to_its_size() {
            let layout = Layout { slots: 0, memory: 16, second: 0 };
            let mut context = Plain { memory: vec![0; 16], ..Plain::default() };
            let store = |address: u64, value: u64, width| {
                let ops = [
                    Op::Const(A, address),
                    Op::Const(B, value),
                    Op::StoreMemory { address: A, value: B, width, region: Region::Main },
                ];
                Block::compile(&ops, layout).unwrap()
            };
            store(17, 0x1122_3344_5566_7788, Width::Byte).run(&mut context);
            assert_eq!(context.memory[1], 0x88, "wrapped to 1");
            store(0x1f, u64::MAX, Width::Double).run(&mut context);
            assert_eq!(context.memory[8..], [0xff; 8], "wrapped and rounded down to 8");
        }

        #[test]
        fn checked_accesses_stay_inside_or_branch_away() {
            let layout = Layout { slots: 1, memory: 0, second: 16 };
            let mut context =
                Plain { state: vec![0], second: (0..16).collect(), ..Plain::default() };
            let out = Label(7);
            let load = |address: u64| {
                let ops = [
                    Op::Const(B, address),
                    Op::LoadChecked {
                        temp: A,
                        address: B,
                        width: Width::Word,
                        region: Region::Second,
                        outside: out,
                    },
                    Op::Return(A),
                    Op::Label(out),
                    Op::Const(A, 0xdead),
                    Op::Return(A),
                ];
                Block::compile(&ops, layout).unwrap()
            };
            assert_eq!(load(3).run(&mut context), 0x0605_0403, "unaligned");
            assert_eq!(load(12).run(&mut context), 0x0f0e_0d0c, "the last word");
            for outside in [13, 16, u64::MAX, 1 << 63] {
                assert_eq!(load(outside).run(&mut context), 0xdead, "{outside:#x}");
            }
            let store = |address: u64| {
                let ops = [
                    Op::Const(A, address),
                    Op::Const(B, 0xaabb),
                    Op::StoreChecked {
                        address: A,
                        value: B,
                        width: Width::Half,
                        region: Region::Second,
                        outside: out,
                    },
                    Op::Label(out),
                ];
                Block::compile(&ops, layout).unwrap()
            };
            store(15).run(&mut context);
            store(u64::MAX).run(&mut context);
            assert_eq!(context.second, (0..16).collect::<Vec<u8>>(), "nothing written outside");
            store(7).run(&mut context);
            assert_eq!(&context.second[6..10], [6, 0xbb, 0xaa, 9]);
        }

        #[test]
        fn dispatch_jumps_to_registered_blocks() {
            let mut arena = Arena::new(1 << 12).unwrap();
            let target = arena.add(&[Op::Const(A, 9), Op::Return(A)], slots(1)).unwrap();
            let from = arena.add(&[Op::Load(B, 0), Op::Dispatch(B)], slots(1)).unwrap();
            let mut context = with_state(&[0x40]);
            assert_eq!(arena.run(from, &mut context), 0x40, "a miss returns the key");
            arena.set_dispatch(0x40, Some(target));
            assert_eq!(arena.run(from, &mut context), 9);
            context.state[0] = 0x44;
            assert_eq!(arena.run(from, &mut context), 0x44, "another key misses");
            arena.set_dispatch(0x40, None);
            context.state[0] = 0x40;
            assert_eq!(arena.run(from, &mut context), 0x40, "taken out");
            arena.set_dispatch(0x40, Some(target));
            arena.clear_dispatch();
            assert_eq!(arena.run(from, &mut context), 0x40, "cleared");
        }

        #[test]
        fn links_chain_blocks_until_unlinked() {
            let mut arena = Arena::new(1 << 12).unwrap();
            let first =
                arena.add(&[Op::Const(A, 5), Op::Store(0, A), Op::Link(0x77)], slots(1)).unwrap();
            let second = arena.add(&[Op::Const(A, 9), Op::Return(A)], slots(1)).unwrap();
            let mut context = with_state(&[0]);
            let result = arena.run(first, &mut context);
            assert_eq!(result & ((1 << 44) - 1), 0x77);
            let exit = arena.returned_link(result).unwrap();
            assert_eq!(arena.returned_link(0x77), None);
            arena.link(exit, second);
            assert_eq!(arena.run(first, &mut context), 9);
            arena.unlink(exit);
            assert_eq!(arena.returned_link(arena.run(first, &mut context)), Some(exit));
            arena.clear();
            assert!(arena.is_empty());
            let stale = std::panic::catch_unwind(move || arena.run(first, &mut context));
            assert!(stale.is_err());
        }
    }
}
