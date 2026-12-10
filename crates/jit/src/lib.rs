//! xbox-jit — the native code backend.
//!
//! This is the one crate of the workspace allowed to use `unsafe` (an
//! exception the owner approved for the JIT), and inside it only
//! `memory.rs` does: it maps executable memory and jumps into it.
//! Everything the other crates see is safe to call, and stays sound
//! because of what a [`Block`] can express:
//!
//! - A block is compiled from [`Op`]s, a small register-machine program.
//!   Its only windows on the world are a state slice of `u64` slots and
//!   two memory slices of bytes (its [`Layout`]). Every slot an operation
//!   names is checked against the slot count the block was compiled for;
//!   every memory access is either masked to its memory's size
//!   ([`Op::LoadMemory`]) or bounds-checked against it, branching away when
//!   outside ([`Op::LoadChecked`]); and [`Arena::run`] refuses a shorter
//!   state or memories of other sizes.
//! - The code it becomes writes caller-saved registers (`xmm0` and `xmm1`
//!   among them, for [`Op::Float`]) and `r12`–`r15` only, so it cannot
//!   disturb its caller: it is entered through a
//!   trampoline that saves the registers the System V convention wants
//!   kept and restores them after.
//! - Its only calls ([`Op::Call`]) go to one callback, which runs a helper
//!   of the block's [`Context`] and then derives the state and memory
//!   pointers afresh from the context (checking their lengths again), so
//!   the block never uses a pointer across the helper's `&mut` access.
//! - Jumps go to labels inside the block, all bound exactly once, or
//!   through the block's slots of its arena's link table ([`Op::Link`]),
//!   which only ever hold its own return stubs or entries of blocks
//!   compiled for the same layout ([`Arena::link`]).
//!
//! So a wrong program computes wrong values in its own state, as a wrong
//! interpreter would; it cannot touch other memory. The front end (the x86
//! block compiler in `xbox-cpu`) lowers decoded instructions to these
//! operations and keeps the interpreter as the oracle for differential
//! tests.
//!
//! Blocks live in an [`Arena`]: one region of executable memory that is
//! writable only while a block is copied in. [`Block`] is a single block
//! in an arena of its own.
//!
//! The backend emits x86-64 ([`Arena::new`] reports
//! [`Error::UnsupportedHost`] elsewhere, where the interpreter remains in
//! use). It was ported from the PS2 emulator's backend, keeping only what
//! the x86 front end needs, plus unaligned bounds-checked accesses, more
//! temporaries and helper calls (see `docs/jit.md`). Operations blocks still need are added here, each with the
//! argument for why it keeps the above true.

mod block;
#[cfg(target_arch = "x86_64")]
mod memory;
mod x64;

pub use block::{
    Arena, Block, BlockId, Context, DISPATCH_ENTRIES, Error, Float, KEPT, Label, Layout, LinkId,
    Op, Region, TEMPS, Temp, Width,
};
