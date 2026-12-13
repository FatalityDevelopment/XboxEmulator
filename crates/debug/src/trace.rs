//! Traces: every instruction run (in chosen ranges), or every access to
//! chosen ranges, recorded without pausing; and coverage, the addresses
//! run with their counts. One trace at a time: starting one ends the
//! last. While one runs, the console runs instruction by instruction.

use std::collections::HashMap;

use crate::Access;

/// What a trace records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceKind {
    /// Instructions run.
    Execution,
    /// Data accesses to the ranges.
    Access,
}

/// One record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceRecord {
    /// Its number, from 0.
    pub index: u64,
    /// The frame it was made in.
    pub frame: u64,
    /// The instruction's linear address.
    pub pc: u32,
    /// For access traces: the access.
    pub access: Option<Access>,
}

/// A trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trace {
    /// Its id.
    pub id: u64,
    /// What it records.
    pub kind: TraceKind,
    /// Linear ranges (start, end): the code traced (all when empty), or
    /// the memory watched.
    pub ranges: Vec<(u32, u32)>,
    /// What it recorded, at most `limit`.
    pub records: Vec<TraceRecord>,
    /// The most records kept.
    pub limit: usize,
    /// Execution traces: each address run, with how many times.
    pub coverage: HashMap<u32, u64>,
    /// Still recording.
    pub running: bool,
}

/// Records kept by default and at most.
pub const DEFAULT_LIMIT: usize = 100_000;
/// The most records one trace keeps.
pub const MAX_LIMIT: usize = 5_000_000;

impl Trace {
    pub(crate) fn new(id: u64, kind: TraceKind, ranges: Vec<(u32, u32)>, limit: usize) -> Self {
        let limit = if limit == 0 { DEFAULT_LIMIT } else { limit.min(MAX_LIMIT) };
        Self {
            id,
            kind,
            ranges,
            records: Vec::new(),
            limit,
            coverage: HashMap::new(),
            running: true,
        }
    }

    /// Notes an instruction about to run (execution traces).
    pub(crate) fn instruction(&mut self, pc: u32, frame: u64) {
        if !self.running || self.kind != TraceKind::Execution {
            return;
        }
        if !self.ranges.is_empty() && !self.ranges.iter().any(|&(lo, hi)| (lo..hi).contains(&pc)) {
            return;
        }
        *self.coverage.entry(pc).or_insert(0) += 1;
        self.push(pc, frame, None);
    }

    /// Notes an access (access traces).
    pub(crate) fn access(&mut self, access: Access, frame: u64) {
        if self.running && self.kind == TraceKind::Access {
            self.push(access.pc, frame, Some(access));
        }
    }

    fn push(&mut self, pc: u32, frame: u64, access: Option<Access>) {
        if self.records.len() < self.limit {
            let index = self.records.len() as u64;
            self.records.push(TraceRecord { index, frame, pc, access });
        }
    }
}
