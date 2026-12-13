//! Memory searches, as a cheat search does them: a first scan over a
//! range for values of a type, then next scans that narrow the results by
//! comparing with a value or with what each address held last time; plus
//! pointer chains that lead to an address, and snapshots of memory to
//! compare over time.
//!
//! Values are little-endian bytes of their type, as the Console Debug
//! Protocol sends them. Memory is read without side effects (as
//! [`memory::read`] does). The structure follows NdsEmulator's engine.

use std::{cmp::Ordering, collections::BTreeMap, ops::Range};

use xbox_system::Xbox;

use crate::memory::{self, SpaceInfo as Space};

/// The most bytes one search or snapshot covers (a development kit's
/// RAM).
pub const MAX_RANGE: u64 = 128 << 20;
/// Snapshots kept at most.
pub const MAX_SNAPSHOTS: usize = 16;
/// Bytes each side of a changed span shows.
pub const SPAN_BYTES: usize = 64;

/// What a search looks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueType {
    /// An integer of 1, 2, 4 or 8 bytes.
    Int {
        /// Its size in bytes.
        size: u8,
        /// Whether it compares as signed.
        signed: bool,
    },
    /// A 32-bit float.
    F32,
    /// A 64-bit float.
    F64,
    /// Exact bytes (a pattern, or text): only equal and changed and their
    /// opposites compare.
    Bytes,
}

/// How a scan compares each address's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compare {
    /// Equal to the value.
    Equal,
    /// Not equal to the value.
    NotEqual,
    /// Greater than the value.
    Greater,
    /// Less than the value.
    Less,
    /// Between the value and the second value, both included.
    Between,
    /// Different from the last scan.
    Changed,
    /// The same as the last scan.
    Unchanged,
    /// Greater than at the last scan.
    Increased,
    /// Less than at the last scan.
    Decreased,
    /// The last scan's value plus the value.
    IncreasedBy,
    /// The last scan's value minus the value.
    DecreasedBy,
    /// Anything (a first scan, to compare later).
    Unknown,
}

impl Compare {
    /// Whether it compares with the last scan.
    fn needs_previous(self) -> bool {
        matches!(
            self,
            Self::Changed
                | Self::Unchanged
                | Self::Increased
                | Self::Decreased
                | Self::IncreasedBy
                | Self::DecreasedBy
        )
    }

    /// Whether it needs a value.
    fn needs_value(self) -> bool {
        !self.needs_previous() && self != Self::Unknown
            || matches!(self, Self::IncreasedBy | Self::DecreasedBy)
    }
}

/// One scan's question.
#[derive(Clone, Debug, PartialEq)]
pub struct Query {
    /// How to compare.
    pub compare: Compare,
    /// The value, as little-endian bytes of the type (the pattern for
    /// [`ValueType::Bytes`]).
    pub value: Vec<u8>,
    /// For [`Compare::Between`]: the upper bound.
    pub value_to: Vec<u8>,
}

/// A value read as a number, for ordering.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Number {
    Int(i128),
    Float(f64),
}

impl Number {
    fn of(value_type: ValueType, bytes: &[u8]) -> Option<Self> {
        let mut word = [0u8; 8];
        let n = bytes.len().min(8);
        word[..n].copy_from_slice(&bytes[..n]);
        let raw = u64::from_le_bytes(word);
        Some(match value_type {
            ValueType::Int { size, signed } => {
                let bits = u32::from(size) * 8;
                let raw = if bits == 64 { raw } else { raw & ((1 << bits) - 1) };
                if signed {
                    let shift = 64 - bits;
                    Self::Int(i128::from(((raw << shift) as i64) >> shift))
                } else {
                    Self::Int(i128::from(raw))
                }
            }
            ValueType::F32 => Self::Float(f64::from(f32::from_bits(raw as u32))),
            ValueType::F64 => Self::Float(f64::from_bits(raw)),
            ValueType::Bytes => return None,
        })
    }

    fn minus(self, other: Self) -> Self {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => Self::Int(a - b),
            (Self::Float(a), Self::Float(b)) => Self::Float(a - b),
            _ => Self::Float(f64::NAN),
        }
    }
}

/// Why a search request was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchError(pub String);

impl std::fmt::Display for SearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SearchError {}

fn error<T>(text: impl Into<String>) -> Result<T, SearchError> {
    Err(SearchError(text.into()))
}

/// The addresses still in a search, and the value each held at the last
/// scan.
#[derive(Clone, Debug)]
enum Candidates {
    /// Every `step`th offset of the range, with the range's bytes then.
    All { memory: Vec<u8> },
    /// These offsets, with their values (`width` bytes each).
    Some { offsets: Vec<u32>, values: Vec<u8> },
}

/// A search over one range of a memory space.
#[derive(Clone, Debug)]
pub struct Search {
    space: &'static Space,
    base: u64,
    length: u64,
    value_type: ValueType,
    /// Bytes each value takes.
    width: usize,
    /// Between candidate offsets on a first scan.
    step: usize,
    candidates: Candidates,
    undo: Option<Candidates>,
    scans: u32,
}

/// One search result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    /// Its address in the search's space.
    pub address: u64,
    /// What it holds now.
    pub value: Vec<u8>,
    /// What it held at the last scan.
    pub previous: Vec<u8>,
}

/// Reads `range` of `space` without side effects.
fn read(x: &mut Xbox, space: &Space, range: &Range<u64>) -> Vec<u8> {
    let len = (range.end - range.start) as usize;
    memory::read(x, space.id, range.start, len).map_or_else(|| vec![0; len], |r| r.0)
}

/// A range of `space` checked against its size and [`MAX_RANGE`]; a zero
/// length means to the end of the space.
pub fn checked_range(
    x: &Xbox,
    space: &Space,
    address: u64,
    length: u64,
) -> Result<Range<u64>, SearchError> {
    let size = memory::size(x, space.id);
    if address >= size {
        return error(format!("{:#x} is past the end of {}", address, space.id));
    }
    let length = if length == 0 { size - address } else { length.min(size - address) };
    if length > MAX_RANGE {
        return error(format!(
            "{length:#x} bytes is more than one search or snapshot covers ({MAX_RANGE:#x}): \
             name a smaller range"
        ));
    }
    Ok(address..address + length)
}

/// Whether `now` (and `previous`, the last scan's value) answer `query`.
fn matches(value_type: ValueType, query: &Query, now: &[u8], previous: Option<&[u8]>) -> bool {
    let compare = query.compare;
    if value_type == ValueType::Bytes {
        return match compare {
            Compare::Equal => now == query.value.as_slice(),
            Compare::NotEqual => now != query.value.as_slice(),
            Compare::Changed => previous.is_some_and(|p| p != now),
            Compare::Unchanged => previous.is_some_and(|p| p == now),
            _ => compare == Compare::Unknown,
        };
    }
    let number = |bytes: &[u8]| Number::of(value_type, bytes);
    let (Some(now), value) = (number(now), number(&query.value)) else { return false };
    let previous = previous.and_then(number);
    let ordering = |other: Option<Number>| other.and_then(|o| now.partial_cmp(&o));
    match compare {
        Compare::Equal => ordering(value) == Some(Ordering::Equal),
        Compare::NotEqual => ordering(value) != Some(Ordering::Equal),
        Compare::Greater => ordering(value) == Some(Ordering::Greater),
        Compare::Less => ordering(value) == Some(Ordering::Less),
        Compare::Between => {
            let to = number(&query.value_to);
            ordering(value).is_some_and(Ordering::is_ge)
                && ordering(to).is_some_and(Ordering::is_le)
        }
        Compare::Changed => ordering(previous).is_some_and(Ordering::is_ne),
        Compare::Unchanged => ordering(previous) == Some(Ordering::Equal),
        Compare::Increased => ordering(previous) == Some(Ordering::Greater),
        Compare::Decreased => ordering(previous) == Some(Ordering::Less),
        Compare::IncreasedBy => previous.zip(value).is_some_and(|(p, v)| now.minus(p) == v),
        Compare::DecreasedBy => previous.zip(value).is_some_and(|(p, v)| p.minus(now) == v),
        Compare::Unknown => true,
    }
}

impl Search {
    /// A first scan of `range` of `space` for `value_type` values answering
    /// `query`. `aligned` looks only at addresses aligned to the value's
    /// size (patterns are looked for at every byte).
    pub fn start(
        x: &mut Xbox,
        space: &'static Space,
        range: Range<u64>,
        value_type: ValueType,
        query: &Query,
        aligned: bool,
    ) -> Result<Self, SearchError> {
        let width = match value_type {
            ValueType::Int { size, .. } => usize::from(size),
            ValueType::F32 => 4,
            ValueType::F64 => 8,
            ValueType::Bytes if query.value.is_empty() => {
                return error("a pattern search needs the bytes to look for");
            }
            ValueType::Bytes => query.value.len(),
        };
        if query.compare.needs_previous() {
            return error("a first scan has nothing to compare with: scan for a value, or unknown");
        }
        let step = if aligned && value_type != ValueType::Bytes { width } else { 1 };
        let memory = read(x, space, &range);
        let mut search = Self {
            space,
            base: range.start,
            length: range.end - range.start,
            value_type,
            width,
            step,
            candidates: Candidates::Some { offsets: Vec::new(), values: Vec::new() },
            undo: None,
            scans: 1,
        };
        let all = Candidates::All { memory };
        search.candidates = match (&all, query.compare) {
            (_, Compare::Unknown) => all,
            (Candidates::All { memory }, _) => search.filter(&all, query, memory),
            (Candidates::Some { .. }, _) => unreachable!("made above"),
        };
        Ok(search)
    }

    /// Narrows the results: keeps the addresses whose value now answers
    /// `query`.
    pub fn next(&mut self, x: &mut Xbox, query: &Query) -> Result<(), SearchError> {
        if query.compare == Compare::Unknown {
            return error("unknown is for the first scan");
        }
        if self.value_type == ValueType::Bytes
            && query.compare.needs_value()
            && query.value.len() != self.width
        {
            return error(format!("the pattern is {} bytes long", self.width));
        }
        let memory = read(x, self.space, &(self.base..self.base + self.length));
        let next = self.filter(&self.candidates, query, &memory);
        self.undo = Some(std::mem::replace(&mut self.candidates, next));
        self.scans += 1;
        Ok(())
    }

    /// The candidates of `from` whose value in `now` (the range's bytes)
    /// answers `query`, with that value.
    fn filter(&self, from: &Candidates, query: &Query, now: &[u8]) -> Candidates {
        let width = self.width;
        let (mut offsets, mut values) = (Vec::new(), Vec::new());
        let mut test = |offset: u32, previous: &[u8]| {
            let value = &now[offset as usize..offset as usize + width];
            if matches(self.value_type, query, value, Some(previous)) {
                offsets.push(offset);
                values.extend_from_slice(value);
            }
        };
        match from {
            Candidates::All { memory } if memory.len() >= width => {
                for offset in (0..=memory.len() - width).step_by(self.step) {
                    test(offset as u32, &memory[offset..offset + width]);
                }
            }
            Candidates::All { .. } => {}
            Candidates::Some { offsets: old, values: old_values } => {
                for (k, &offset) in old.iter().enumerate() {
                    test(offset, &old_values[k * self.width..(k + 1) * self.width]);
                }
            }
        }
        Candidates::Some { offsets, values }
    }

    /// Goes back to the results before the last next scan.
    pub fn undo(&mut self) -> Result<(), SearchError> {
        let Some(undo) = self.undo.take() else { return error("there is no scan to undo") };
        self.candidates = undo;
        self.scans -= 1;
        Ok(())
    }

    /// How many addresses are left.
    #[must_use]
    pub fn count(&self) -> u64 {
        match &self.candidates {
            Candidates::All { memory } if memory.len() >= self.width => {
                ((memory.len() - self.width) / self.step + 1) as u64
            }
            Candidates::All { .. } => 0,
            Candidates::Some { offsets, .. } => offsets.len() as u64,
        }
    }

    /// How many scans made the results.
    #[must_use]
    pub fn scans(&self) -> u32 {
        self.scans
    }

    /// The space searched.
    #[must_use]
    pub fn space(&self) -> &'static Space {
        self.space
    }

    /// `limit` results from the `skip`th, with what they hold now.
    pub fn results(&self, x: &mut Xbox, skip: u64, limit: usize) -> Vec<Found> {
        let page: Vec<(u32, Vec<u8>)> = match &self.candidates {
            Candidates::All { memory } => (skip..self.count())
                .take(limit)
                .map(|k| {
                    let offset = k as usize * self.step;
                    (offset as u32, memory[offset..offset + self.width].to_vec())
                })
                .collect(),
            Candidates::Some { offsets, values } => offsets
                .iter()
                .enumerate()
                .skip(skip as usize)
                .take(limit)
                .map(|(k, &o)| (o, values[k * self.width..(k + 1) * self.width].to_vec()))
                .collect(),
        };
        page.into_iter()
            .map(|(offset, previous)| {
                let address = self.base + u64::from(offset);
                let at = address..address + self.width as u64;
                Found { address, value: read(x, self.space, &at), previous }
            })
            .collect()
    }
}

// ── Pointer chains ──────────────────────────────────────────────────────

/// A chain of pointers that leads to an address: read the word at `base`,
/// add the first offset, read the word there, add the next, and so on;
/// the last sum is the address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chain {
    /// Where the first pointer is.
    pub base: u32,
    /// What to add after each read.
    pub offsets: Vec<u32>,
}

/// What [`pointer_chains`] looks for.
#[derive(Clone, Copy, Debug)]
pub struct PointerQuery {
    /// The bus address the chains lead to.
    pub target: u32,
    /// Most pointer reads per chain.
    pub max_depth: usize,
    /// Most bytes a pointer may point below the next step.
    pub max_offset: u32,
    /// Most chains.
    pub limit: usize,
}

/// Pointer chains to `query.target`, with pointers looked for in the words
/// of `range` of `space` (whose address `space_base` maps on the bus),
/// shortest first. Addresses are bus addresses.
pub fn pointer_chains(
    x: &mut Xbox,
    space: &Space,
    range: Range<u64>,
    space_base: u32,
    query: PointerQuery,
) -> Vec<Chain> {
    let PointerQuery { target, max_depth, max_offset, limit } = query;
    let memory = read(x, space, &range);
    // Every aligned word, by the value it holds.
    let mut words: Vec<(u32, u32)> = memory
        .chunks_exact(4)
        .enumerate()
        .map(|(k, w)| {
            let at = space_base.wrapping_add(range.start as u32).wrapping_add(4 * k as u32);
            (u32::from_le_bytes([w[0], w[1], w[2], w[3]]), at)
        })
        .filter(|&(value, _)| value != 0)
        .collect();
    words.sort_unstable();
    // Breadth first from the target: each level's addresses, with the
    // chain from them to the target.
    let mut chains = Vec::new();
    let mut level: Vec<(u32, Vec<u32>)> = vec![(target, Vec::new())];
    for _ in 0..max_depth {
        let mut next = Vec::new();
        for (address, rest) in &level {
            let low = address.saturating_sub(max_offset);
            let from = words.partition_point(|&(value, _)| value < low);
            for &(value, at) in words[from..].iter().take_while(|&&(value, _)| value <= *address) {
                let mut offsets = vec![address - value];
                offsets.extend_from_slice(rest);
                chains.push(Chain { base: at, offsets: offsets.clone() });
                if chains.len() >= limit {
                    return chains;
                }
                next.push((at, offsets));
            }
        }
        if next.is_empty() {
            break;
        }
        level = next;
    }
    chains
}

/// Follows `chain`: the address it leads to, if every read can be made.
pub fn follow(x: &mut Xbox, space: &Space, chain: &Chain) -> Option<u32> {
    let mut address = chain.base;
    for &offset in &chain.offsets {
        let (bytes, unreadable) = memory::read(x, space.id, u64::from(address), 4)?;
        if !unreadable.is_empty() {
            return None;
        }
        address = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]).wrapping_add(offset);
    }
    Some(address)
}

// ── Snapshots ───────────────────────────────────────────────────────────

/// A copy of a range of memory.
#[derive(Clone, Debug)]
pub struct Snapshot {
    /// Its name, as given.
    pub name: String,
    /// The space.
    pub space: &'static Space,
    /// Where the copy starts in it.
    pub base: u64,
    /// The frame it was taken in.
    pub frame: u64,
    /// When, Unix time in milliseconds.
    pub taken_ms: u64,
    /// The bytes.
    pub data: Vec<u8>,
}

impl Snapshot {
    /// Copies `range` of `space`.
    pub fn take(x: &mut Xbox, name: String, space: &'static Space, range: Range<u64>) -> Self {
        let taken_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        let data = read(x, space, &range);
        Self { name, space, base: range.start, frame: x.frames(), taken_ms, data }
    }

    /// The same range as memory holds it now.
    #[must_use]
    pub fn now(&self, x: &mut Xbox) -> Vec<u8> {
        read(x, self.space, &(self.base..self.base + self.data.len() as u64))
    }

    /// The bytes of `range` (addresses of the space) if it holds them all.
    #[must_use]
    pub fn bytes(&self, range: &Range<u64>) -> Option<&[u8]> {
        let start = range.start.checked_sub(self.base)? as usize;
        self.data.get(start..start + (range.end - range.start) as usize)
    }
}

/// A run of bytes two copies differ in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    /// Its first byte's offset.
    pub offset: usize,
    /// How many bytes.
    pub length: usize,
}

/// Where `before` and `after` differ: runs of changed bytes (closer than
/// 4 bytes apart joined), counting all of them but keeping at most
/// `limit`.
#[must_use]
pub fn diff(before: &[u8], after: &[u8], limit: usize) -> (Vec<Change>, u64) {
    let mut changes: Vec<Change> = Vec::new();
    let mut total = 0;
    let mut open: Option<Change> = None;
    for (k, (a, b)) in before.iter().zip(after).enumerate() {
        if a == b {
            continue;
        }
        match &mut open {
            Some(change) if k - (change.offset + change.length) < 4 => {
                change.length = k + 1 - change.offset;
            }
            _ => {
                if let Some(done) = open.take() {
                    total += 1;
                    if changes.len() < limit {
                        changes.push(done);
                    }
                }
                open = Some(Change { offset: k, length: 1 });
            }
        }
    }
    if let Some(done) = open {
        total += 1;
        if changes.len() < limit {
            changes.push(done);
        }
    }
    (changes, total)
}

/// Snapshots by id, oldest first.
#[derive(Debug, Default)]
pub struct Snapshots {
    taken: BTreeMap<u64, Snapshot>,
    next_id: u64,
}

impl Snapshots {
    /// Keeps `snapshot`; returns its id. Refused past [`MAX_SNAPSHOTS`].
    pub fn add(&mut self, snapshot: Snapshot) -> Result<u64, SearchError> {
        if self.taken.len() >= MAX_SNAPSHOTS {
            return error(format!("{MAX_SNAPSHOTS} snapshots are kept: drop one first"));
        }
        self.next_id += 1;
        self.taken.insert(self.next_id, snapshot);
        Ok(self.next_id)
    }

    /// Snapshot `id`.
    pub fn get(&self, id: u64) -> Result<&Snapshot, SearchError> {
        self.taken.get(&id).ok_or_else(|| SearchError(format!("no snapshot {id}")))
    }

    /// Forgets snapshot `id`.
    pub fn remove(&mut self, id: u64) -> Result<(), SearchError> {
        self.taken.remove(&id).map(drop).ok_or_else(|| SearchError(format!("no snapshot {id}")))
    }

    /// The snapshots, oldest first.
    pub fn iter(&self) -> impl Iterator<Item = (u64, &Snapshot)> {
        self.taken.iter().map(|(&id, s)| (id, s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(compare: Compare, value: &[u8]) -> Query {
        Query { compare, value: value.to_vec(), value_to: Vec::new() }
    }

    const U16: ValueType = ValueType::Int { size: 2, signed: false };
    const I8: ValueType = ValueType::Int { size: 1, signed: true };

    #[test]
    fn comparisons() {
        let q = |c, v: &[u8]| query(c, v);
        assert!(matches(U16, &q(Compare::Equal, &[5, 0]), &[5, 0], None));
        assert!(matches(U16, &q(Compare::Greater, &[5, 0]), &[0, 1], None));
        assert!(matches(I8, &q(Compare::Less, &[0]), &[0xFF], None), "-1 < 0");
        assert!(!matches(
            ValueType::Int { size: 1, signed: false },
            &q(Compare::Less, &[0]),
            &[0xFF],
            None
        ));
        let between = Query { compare: Compare::Between, value: vec![2, 0], value_to: vec![4, 0] };
        assert!(matches(U16, &between, &[4, 0], None));
        assert!(!matches(U16, &between, &[5, 0], None));
        assert!(matches(U16, &q(Compare::IncreasedBy, &[3, 0]), &[8, 0], Some(&[5, 0])));
        assert!(matches(U16, &q(Compare::DecreasedBy, &[3, 0]), &[2, 0], Some(&[5, 0])));
        assert!(matches(U16, &q(Compare::Decreased, &[]), &[2, 0], Some(&[5, 0])));
        assert!(!matches(U16, &q(Compare::Changed, &[]), &[2, 0], Some(&[2, 0])));
        let half = 1.5f32.to_le_bytes();
        assert!(matches(ValueType::F32, &q(Compare::Greater, &1.0f32.to_le_bytes()), &half, None));
        assert!(matches(ValueType::Bytes, &q(Compare::Equal, b"DS"), b"DS", None));
        assert!(!matches(ValueType::Bytes, &q(Compare::Greater, b"DS"), b"DT", None));
    }

    fn ram(x: &mut Xbox, offset: u64, bytes: &[u8]) {
        memory::write(x, "ram", offset, bytes);
    }

    fn console() -> Xbox {
        Xbox::new(xbox_system::Machine::new(64, vec![0xF4; 256 << 10], None))
    }

    fn space(id: &str) -> &'static Space {
        memory::SPACES.iter().find(|s| s.id == id).unwrap()
    }

    #[test]
    fn first_and_next_scans() {
        let mut x = console();
        let main = space("ram");
        ram(&mut x, 0x100, &[100, 0]);
        ram(&mut x, 0x200, &[100, 0]);
        ram(&mut x, 0x301, &[100, 0]);
        let range = checked_range(&x, main, 0, 0x1000).unwrap();
        let mut search = Search::start(
            &mut x,
            main,
            range.clone(),
            U16,
            &query(Compare::Equal, &[100, 0]),
            true,
        )
        .unwrap();
        assert_eq!(search.count(), 2, "the unaligned one is left out");
        ram(&mut x, 0x200, &[95, 0]);
        search.next(&mut x, &query(Compare::DecreasedBy, &[5, 0])).unwrap();
        let found = search.results(&mut x, 0, 10);
        assert_eq!(found, [Found { address: 0x200, value: vec![95, 0], previous: vec![95, 0] }]);
        search.undo().unwrap();
        assert_eq!((search.count(), search.scans()), (2, 1));
        assert!(search.undo().is_err());

        // Unknown, then changed.
        let mut search =
            Search::start(&mut x, main, range, U16, &query(Compare::Unknown, &[]), false).unwrap();
        assert_eq!(search.count(), 0x1000 - 1);
        ram(&mut x, 0x400, &[1]);
        search.next(&mut x, &query(Compare::Changed, &[])).unwrap();
        let addresses: Vec<_> = search.results(&mut x, 0, 10).iter().map(|f| f.address).collect();
        assert_eq!(addresses, [0x3FF, 0x400]);
        assert!(
            Search::start(&mut x, main, 0..4, U16, &query(Compare::Changed, &[]), true).is_err()
        );
    }

    #[test]
    fn a_whole_ram_scan_finds_the_last_word() {
        let mut x = console();
        let main = space("ram");
        ram(&mut x, 0x3FF_FFFC, &0xDEAD_BEEFu32.to_le_bytes());
        let range = checked_range(&x, main, 0, 0).unwrap();
        let search = Search::start(
            &mut x,
            main,
            range,
            ValueType::Int { size: 4, signed: false },
            &query(Compare::Equal, &0xDEAD_BEEFu32.to_le_bytes()),
            true,
        )
        .unwrap();
        assert_eq!(search.results(&mut x, 0, 10)[0].address, 0x3FF_FFFC);
    }

    #[test]
    fn pointer_chains_lead_to_the_target() {
        let mut x = console();
        let main = space("ram");
        // 0x10 -> 0x100; 0x100 + 8 -> 0x200; target 0x204 (real mode:
        // linear = physical).
        ram(&mut x, 0x10, &0x100u32.to_le_bytes());
        ram(&mut x, 0x100, &0x200u32.to_le_bytes());
        let query = PointerQuery { target: 0x204, max_depth: 3, max_offset: 0x10, limit: 10 };
        let chains = pointer_chains(&mut x, main, 0..0x1000, 0, query);
        assert_eq!(chains[0], Chain { base: 0x100, offsets: vec![4] });
        let two = Chain { base: 0x10, offsets: vec![0, 4] };
        assert!(chains.contains(&two), "{chains:?}");
        assert_eq!(follow(&mut x, space("x86"), &two), Some(0x204));
    }

    #[test]
    fn snapshots_and_diffs() {
        let mut x = console();
        let main = space("ram");
        let before = Snapshot::take(&mut x, "a".into(), main, 0x100..0x200);
        ram(&mut x, 0x110, &[1, 0, 0, 2]);
        ram(&mut x, 0x180, &[3]);
        let (changes, total) = diff(&before.data, &before.now(&mut x), 1);
        assert_eq!((changes, total), (vec![Change { offset: 0x10, length: 4 }], 2));
        assert_eq!(before.bytes(&(0x110..0x112)), Some(&[0u8, 0][..]));
        assert_eq!(before.bytes(&(0x1FF..0x201)), None);
        let mut snapshots = Snapshots::default();
        let id = snapshots.add(before).unwrap();
        assert_eq!(snapshots.get(id).unwrap().name, "a");
        snapshots.remove(id).unwrap();
        assert!(snapshots.get(id).is_err());
    }
}
