//! Search (value scans and pointer chains), Snapshots (copies of memory
//! to compare), Cheats (codes run every frame) and Threads (the kernel's
//! threads and call stacks), as the sister emulators serve them.
//!
//! One search at a time per server: starting one ends the last. Scans and
//! copies run on the emulation thread between slices.

use tonic::{Request, Response, Status};
use xbox_debug::{
    CPU, SPACES, SpaceInfo,
    cheats::Cheat,
    search::{
        self, Compare, MAX_RANGE, Query, SPAN_BYTES, Search as Scan, SearchError, Snapshot,
        ValueType,
    },
    threads::{self, ThreadState},
};

use crate::{
    cdp::{Cdp, Reply},
    proto::{
        self as cdp, ScanComparison, ScanValueType, cheats_server::Cheats, search_server::Search,
        snapshots_server::Snapshots, threads_server::Threads,
    },
};

/// Results a page returns by default and at most.
const DEFAULT_PAGE: u32 = 100;
const MAX_PAGE: u32 = 10_000;
/// Pointer search limits.
const DEFAULT_DEPTH: u32 = 3;
const MAX_DEPTH: u32 = 6;
const DEFAULT_CHAINS: u32 = 1000;
const MAX_CHAINS: u32 = 100_000;
const DEFAULT_POINTER_OFFSET: u64 = 0x1000;
/// Changes a diff returns by default and at most.
const DEFAULT_CHANGES: u32 = 1000;
const MAX_CHANGES: u32 = 100_000;
/// Bytes an address's history shows at most.
const MAX_HISTORY: u64 = 64;
/// Where a game's memory starts in the CPU's linear space (its XBE loads
/// here; its heap and stacks follow, below the kernel's half).
const USER_BASE: u64 = 0x0001_0000;

fn search_error(error: SearchError) -> Status {
    Status::invalid_argument(error.0)
}

fn value_type(t: ScanValueType) -> ValueType {
    use ScanValueType as T;
    let int = |size, signed| ValueType::Int { size, signed };
    match t {
        T::U8 => int(1, false),
        T::U16 => int(2, false),
        T::U32 | T::Unspecified => int(4, false),
        T::U64 => int(8, false),
        T::I8 => int(1, true),
        T::I16 => int(2, true),
        T::I32 => int(4, true),
        T::I64 => int(8, true),
        T::F32 => ValueType::F32,
        T::F64 => ValueType::F64,
        T::Bytes | T::String => ValueType::Bytes,
    }
}

fn comparison(c: ScanComparison) -> Compare {
    use ScanComparison as C;
    match c {
        C::Equal | C::Unspecified => Compare::Equal,
        C::NotEqual => Compare::NotEqual,
        C::Greater => Compare::Greater,
        C::Less => Compare::Less,
        C::Between => Compare::Between,
        C::Changed => Compare::Changed,
        C::Unchanged => Compare::Unchanged,
        C::Increased => Compare::Increased,
        C::Decreased => Compare::Decreased,
        C::IncreasedBy => Compare::IncreasedBy,
        C::DecreasedBy => Compare::DecreasedBy,
        C::Unknown => Compare::Unknown,
    }
}

/// A value's little-endian bytes (from `u64` when it has none).
fn value_bytes(value: Option<&cdp::Value>) -> Vec<u8> {
    match value {
        Some(v) if !v.bytes.is_empty() => v.bytes.clone(),
        Some(v) => v.u64.map(|n| n.to_le_bytes().to_vec()).unwrap_or_default(),
        None => Vec::new(),
    }
}

pub(crate) fn wire_value(bytes: Vec<u8>) -> cdp::Value {
    let u64 = (bytes.len() <= 8).then(|| {
        let mut word = [0u8; 8];
        word[..bytes.len()].copy_from_slice(&bytes);
        u64::from_le_bytes(word)
    });
    cdp::Value { bytes, u64 }
}

/// A space by id; the CPU's linear space when empty.
fn find_space(id: &str) -> Result<&'static SpaceInfo, Status> {
    let id = if id.is_empty() { CPU } else { id };
    SPACES
        .iter()
        .find(|s| s.id == id)
        .ok_or_else(|| Status::not_found(format!("no memory space {id:?}")))
}

/// The one range a request names: the game's memory when none, or when a
/// range of the CPU's 4 GiB is more than a search covers.
fn one_range(
    ranges: &[cdp::AddressRange],
    ram: u64,
) -> Result<(&'static SpaceInfo, u64, u64), Status> {
    let (space, address, length) = match ranges {
        [] => (find_space("")?, 0, 0),
        [r] => (find_space(&r.space)?, r.address, r.length),
        _ => return Err(Status::invalid_argument("name one range")),
    };
    if space.id == CPU && (length == 0 || length > MAX_RANGE) {
        let start = address.max(USER_BASE);
        return Ok((space, start, (USER_BASE + ram).saturating_sub(start).max(1)));
    }
    Ok((space, address, length))
}

fn status(scan: &Scan) -> cdp::SearchStatus {
    cdp::SearchStatus { results: scan.count(), scans: scan.scans() }
}

/// `None` (no search started) or the search's own error, as a status.
fn no_search(error: Option<SearchError>) -> Status {
    match error {
        Some(error) => search_error(error),
        None => Status::failed_precondition("no search has been started"),
    }
}

#[tonic::async_trait]
impl Search for Cdp {
    async fn start(&self, request: Request<cdp::StartSearchRequest>) -> Reply<cdp::SearchStatus> {
        let r = request.into_inner();
        if r.big_endian == Some(true) {
            return Err(Status::invalid_argument("the Xbox's memory is little-endian"));
        }
        let value_type = value_type(r.r#type());
        let query = Query {
            compare: comparison(r.comparison()),
            value: value_bytes(r.value.as_ref()),
            value_to: value_bytes(r.value_to.as_ref()),
        };
        let aligned = r.aligned;
        let reply = self
            .host
            .call(move |m| {
                m.search = None;
                let ram = m.xbox.machine.ram().len() as u64;
                let (space, address, length) =
                    one_range(&r.ranges, ram).map_err(|s| SearchError(s.message().into()))?;
                let range = search::checked_range(&m.xbox, space, address, length)?;
                let scan = Scan::start(&mut m.xbox, space, range, value_type, &query, aligned)?;
                let reply = status(&scan);
                m.search = Some(scan);
                Ok(reply)
            })
            .await?
            .map_err(search_error)?;
        Ok(Response::new(reply))
    }

    async fn next(&self, request: Request<cdp::NextSearchRequest>) -> Reply<cdp::SearchStatus> {
        let r = request.into_inner();
        let query = Query {
            compare: comparison(r.comparison()),
            value: value_bytes(r.value.as_ref()),
            value_to: value_bytes(r.value_to.as_ref()),
        };
        let reply = self
            .host
            .call(move |m| {
                let scan = m.search.as_mut().ok_or(None)?;
                scan.next(&mut m.xbox, &query).map_err(Some)?;
                Ok(status(scan))
            })
            .await?
            .map_err(no_search)?;
        Ok(Response::new(reply))
    }

    async fn undo(&self, _: Request<cdp::UndoSearchRequest>) -> Reply<cdp::SearchStatus> {
        let reply = self
            .host
            .call(|m| {
                let scan = m.search.as_mut().ok_or(None)?;
                scan.undo().map_err(Some)?;
                Ok(status(scan))
            })
            .await?
            .map_err(no_search)?;
        Ok(Response::new(reply))
    }

    async fn results(
        &self,
        request: Request<cdp::SearchResultsRequest>,
    ) -> Reply<cdp::SearchResultsReply> {
        let r = request.into_inner();
        let limit = if r.limit == 0 { DEFAULT_PAGE } else { r.limit.min(MAX_PAGE) } as usize;
        let reply = self
            .host
            .call(move |m| {
                let scan = m.search.as_ref().ok_or(None)?;
                let space = scan.space().id;
                let results = scan
                    .results(&mut m.xbox, r.offset, limit)
                    .into_iter()
                    .map(|found| cdp::SearchResult {
                        address: Some(cdp::Address { space: space.into(), address: found.address }),
                        value: Some(wire_value(found.value)),
                        previous: Some(wire_value(found.previous)),
                    })
                    .collect();
                Ok(cdp::SearchResultsReply { results, total: scan.count() })
            })
            .await?
            .map_err(no_search)?;
        Ok(Response::new(reply))
    }

    async fn end(&self, _: Request<cdp::EndSearchRequest>) -> Reply<cdp::EndSearchReply> {
        self.host.call(|m| m.search = None).await?;
        Ok(Response::new(cdp::EndSearchReply {}))
    }

    async fn find_pointers(
        &self,
        request: Request<cdp::FindPointersRequest>,
    ) -> Reply<cdp::FindPointersReply> {
        let r = request.into_inner();
        let target = r.target.ok_or_else(|| Status::invalid_argument("no target given"))?;
        let target = u32::try_from(target.address)
            .map_err(|_| Status::invalid_argument("addresses are 32-bit"))?;
        let depth = if r.max_depth == 0 { DEFAULT_DEPTH } else { r.max_depth.min(MAX_DEPTH) };
        let offset = if r.max_offset == 0 { DEFAULT_POINTER_OFFSET } else { r.max_offset };
        let offset = offset.min(u64::from(u32::MAX)) as u32;
        let limit = if r.limit == 0 { DEFAULT_CHAINS } else { r.limit.min(MAX_CHAINS) };
        let (space, chains) = self
            .host
            .call(move |m| {
                let ram = m.xbox.machine.ram().len() as u64;
                // Pointers hold linear addresses: they are looked for in the
                // CPU's space, the game's memory unless a range is named.
                let ranges: Vec<_> = r
                    .ranges
                    .iter()
                    .map(|range| cdp::AddressRange { space: CPU.into(), ..range.clone() })
                    .collect();
                let (space, address, length) =
                    one_range(&ranges, ram).map_err(|s| SearchError(s.message().into()))?;
                let range = search::checked_range(&m.xbox, space, address, length)?;
                let chains = search::pointer_chains(
                    &mut m.xbox,
                    space,
                    range,
                    0,
                    search::PointerQuery {
                        target,
                        max_depth: depth as usize,
                        max_offset: offset,
                        limit: limit as usize,
                    },
                );
                Ok((space.id, chains))
            })
            .await?
            .map_err(search_error)?;
        let chains = chains
            .into_iter()
            .map(|c| cdp::PointerChain {
                base: Some(cdp::Address { space: space.into(), address: u64::from(c.base) }),
                offsets: c.offsets.into_iter().map(i64::from).collect(),
            })
            .collect();
        Ok(Response::new(cdp::FindPointersReply { chains }))
    }
}

// ── Snapshots ───────────────────────────────────────────────────────────

fn snapshot_info(id: u64, s: &Snapshot) -> cdp::SnapshotInfo {
    cdp::SnapshotInfo {
        id: id.to_string(),
        name: s.name.clone(),
        frame: s.frame,
        bytes: s.data.len() as u64,
        taken_ms: s.taken_ms,
    }
}

fn snapshot_id(id: &str) -> Result<u64, Status> {
    id.parse().map_err(|_| Status::not_found(format!("no snapshot {id:?}")))
}

#[tonic::async_trait]
impl Snapshots for Cdp {
    async fn take(&self, request: Request<cdp::TakeSnapshotRequest>) -> Reply<cdp::SnapshotInfo> {
        let r = request.into_inner();
        let info = self
            .host
            .call(move |m| {
                let ram = m.xbox.machine.ram().len() as u64;
                let (space, address, length) =
                    one_range(&r.ranges, ram).map_err(|s| SearchError(s.message().into()))?;
                let range = search::checked_range(&m.xbox, space, address, length)?;
                let snapshot = Snapshot::take(&mut m.xbox, r.name, space, range);
                let info = |id| snapshot_info(id, &snapshot);
                let id = m.snapshots.add(snapshot.clone())?;
                Ok(info(id))
            })
            .await?
            .map_err(search_error)?;
        Ok(Response::new(info))
    }

    async fn list(&self, _: Request<cdp::ListSnapshotsRequest>) -> Reply<cdp::ListSnapshotsReply> {
        let snapshots = self
            .host
            .call(|m| m.snapshots.iter().map(|(id, s)| snapshot_info(id, s)).collect())
            .await?;
        Ok(Response::new(cdp::ListSnapshotsReply { snapshots }))
    }

    async fn drop(
        &self,
        request: Request<cdp::DropSnapshotRequest>,
    ) -> Reply<cdp::DropSnapshotReply> {
        let id = snapshot_id(&request.into_inner().id)?;
        self.host
            .call(move |m| m.snapshots.remove(id))
            .await?
            .map_err(|e| Status::not_found(e.0))?;
        Ok(Response::new(cdp::DropSnapshotReply {}))
    }

    async fn diff(
        &self,
        request: Request<cdp::DiffSnapshotsRequest>,
    ) -> Reply<cdp::DiffSnapshotsReply> {
        let r = request.into_inner();
        let from = snapshot_id(&r.from)?;
        let to = if r.to.is_empty() { None } else { Some(snapshot_id(&r.to)?) };
        let limit = if r.limit == 0 { DEFAULT_CHANGES } else { r.limit.min(MAX_CHANGES) } as usize;
        let reply = self
            .host
            .call(move |m| {
                let before = m.snapshots.get(from).map_err(|e| Status::not_found(e.0))?;
                let after = match to {
                    None => before.now(&mut m.xbox),
                    Some(id) => {
                        let after = m.snapshots.get(id).map_err(|e| Status::not_found(e.0))?;
                        let same = after.space.id == before.space.id
                            && after.base == before.base
                            && after.data.len() == before.data.len();
                        if !same {
                            return Err(Status::invalid_argument(
                                "the snapshots are not of the same range",
                            ));
                        }
                        after.data.clone()
                    }
                };
                let (changes, total) = search::diff(&before.data, &after, limit);
                let side = |data: &[u8], c: &search::Change| {
                    data[c.offset..c.offset + c.length.min(SPAN_BYTES)].to_vec()
                };
                let changes = changes
                    .iter()
                    .map(|c| cdp::SnapshotChange {
                        range: Some(cdp::AddressRange {
                            space: before.space.id.into(),
                            address: before.base + c.offset as u64,
                            length: c.length as u64,
                        }),
                        before: side(&before.data, c),
                        after: side(&after, c),
                    })
                    .collect();
                Ok(cdp::DiffSnapshotsReply { changes, total })
            })
            .await??;
        Ok(Response::new(reply))
    }

    async fn history(
        &self,
        request: Request<cdp::SnapshotHistoryRequest>,
    ) -> Reply<cdp::SnapshotHistoryReply> {
        let range =
            request.into_inner().range.ok_or_else(|| Status::invalid_argument("no range given"))?;
        if range.length == 0 || range.length > MAX_HISTORY {
            return Err(Status::invalid_argument(format!("ask for 1 to {MAX_HISTORY} bytes")));
        }
        let space = find_space(&range.space)?;
        let wanted = range.address..range.address + range.length;
        let values = self
            .host
            .call(move |m| {
                m.snapshots
                    .iter()
                    .filter(|(_, s)| s.space.id == space.id)
                    .filter_map(|(id, s)| {
                        Some(cdp::SnapshotValue {
                            snapshot: Some(snapshot_info(id, s)),
                            data: s.bytes(&wanted)?.to_vec(),
                        })
                    })
                    .collect()
            })
            .await?;
        Ok(Response::new(cdp::SnapshotHistoryReply { values }))
    }
}

// ── Cheats ──────────────────────────────────────────────────────────────

fn cheat_message(cheat: &Cheat) -> cdp::Cheat {
    cdp::Cheat {
        id: cheat.id.clone(),
        name: cheat.name.clone(),
        format: cheat.format.clone(),
        code: cheat.text.clone(),
        enabled: cheat.enabled,
    }
}

#[tonic::async_trait]
impl Cheats for Cdp {
    async fn list(&self, _: Request<cdp::ListCheatsRequest>) -> Reply<cdp::ListCheatsReply> {
        let cheats =
            self.host.call(|m| m.cheats.list().iter().map(cheat_message).collect()).await?;
        Ok(Response::new(cdp::ListCheatsReply { cheats }))
    }

    async fn add(&self, request: Request<cdp::AddCheatRequest>) -> Reply<cdp::AddCheatReply> {
        let cheat =
            request.into_inner().cheat.ok_or_else(|| Status::invalid_argument("no cheat"))?;
        if cheat.name.is_empty() && cheat.id.is_empty() {
            return Err(Status::invalid_argument("a cheat needs a name"));
        }
        let reply = self
            .host
            .call(move |m| {
                match m.cheats.add(
                    &cheat.id,
                    &cheat.name,
                    &cheat.format,
                    &cheat.code,
                    cheat.enabled,
                ) {
                    Ok(added) => cdp::AddCheatReply {
                        cheat: Some(cheat_message(added)),
                        errors: Default::default(),
                    },
                    Err(errors) => {
                        cdp::AddCheatReply { cheat: None, errors: errors.into_iter().collect() }
                    }
                }
            })
            .await?;
        Ok(Response::new(reply))
    }

    async fn remove(
        &self,
        request: Request<cdp::RemoveCheatRequest>,
    ) -> Reply<cdp::RemoveCheatReply> {
        let id = request.into_inner().id;
        if !self.host.call(move |m| m.cheats.remove(&id)).await? {
            return Err(Status::not_found("no such cheat"));
        }
        Ok(Response::new(cdp::RemoveCheatReply {}))
    }

    async fn set_enabled(
        &self,
        request: Request<cdp::SetCheatEnabledRequest>,
    ) -> Reply<cdp::SetCheatEnabledReply> {
        let cdp::SetCheatEnabledRequest { id, enabled } = request.into_inner();
        let name = id.clone();
        if !self.host.call(move |m| m.cheats.set_enabled(&id, enabled)).await? {
            return Err(Status::not_found(format!("no cheat {name:?}")));
        }
        Ok(Response::new(cdp::SetCheatEnabledReply {}))
    }
}

// ── Threads ─────────────────────────────────────────────────────────────

fn thread_message(t: &threads::ThreadInfo) -> cdp::Thread {
    let state = match t.state {
        ThreadState::Running => cdp::ThreadState::Running,
        ThreadState::Ready => cdp::ThreadState::Ready,
        ThreadState::Waiting => cdp::ThreadState::Waiting,
        ThreadState::WaitingSuspended => cdp::ThreadState::WaitingSuspended,
        ThreadState::Dormant => cdp::ThreadState::Dormant,
    };
    let (limit, base) = t.stack;
    cdp::Thread {
        id: t.id.to_string(),
        cpu: CPU.into(),
        name: format!("thread {:08x}", t.kthread),
        state: state.into(),
        pc: t.pc.into(),
        sp: t.sp.into(),
        entry: t.entry.into(),
        // The protocol's priorities run lowest first on some consoles; the
        // kernel's 0–31 (higher first) is shown as it is.
        priority: u32::from(t.priority as u8),
        wait: t.wait.clone(),
        stack: (base > limit).then(|| cdp::AddressRange {
            space: CPU.into(),
            address: limit.into(),
            length: u64::from(base - limit),
        }),
    }
}

fn check_cpu(id: &str) -> Result<(), Status> {
    if id.is_empty() || id == CPU {
        Ok(())
    } else {
        Err(Status::not_found(format!("no CPU {id:?} (x86)")))
    }
}

#[tonic::async_trait]
impl Threads for Cdp {
    async fn list(
        &self,
        request: Request<cdp::ListThreadsRequest>,
    ) -> Reply<cdp::ListThreadsReply> {
        check_cpu(&request.into_inner().cpu)?;
        let threads = self
            .host
            .call(|m| threads::threads(&mut m.xbox).iter().map(thread_message).collect())
            .await?;
        Ok(Response::new(cdp::ListThreadsReply { threads }))
    }

    async fn call_stack(
        &self,
        request: Request<cdp::CallStackRequest>,
    ) -> Reply<cdp::CallStackReply> {
        let r = request.into_inner();
        check_cpu(&r.cpu)?;
        let thread = if r.thread.is_empty() {
            None
        } else {
            Some(r.thread.parse::<u32>().map_err(|_| Status::not_found("no such thread"))?)
        };
        let frames = self
            .host
            .call(move |m| {
                let frames = threads::call_stack(&mut m.xbox, thread);
                let program = crate::program::program(m);
                let named: Vec<_> = frames
                    .iter()
                    .map(|f| {
                        let function = program.function_at(f.pc).map(|f| f.start);
                        let name = program.describe(f.pc).unwrap_or_default();
                        (function, name)
                    })
                    .collect();
                frames
                    .windows(2)
                    .map(|w| (w[0], w[1].sp.saturating_sub(w[0].sp)))
                    .chain(frames.last().map(|&f| (f, 0)))
                    .zip(named)
                    .map(|((f, size), (function, name))| cdp::StackFrame {
                        pc: f.pc.into(),
                        sp: f.sp.into(),
                        function: function.map(u64::from),
                        function_name: name,
                        frame_size: size,
                    })
                    .collect()
            })
            .await?;
        Ok(Response::new(cdp::CallStackReply { frames }))
    }
}

/// Runs the cheats if a frame has finished since they last ran.
pub(crate) fn run_cheats(m: &mut crate::Machine) {
    let frame = m.xbox.frames();
    if frame != m.cheat_frame {
        m.cheat_frame = frame;
        if m.cheats.any_enabled() {
            m.cheats.run(&mut m.xbox, frame);
        }
    }
}
