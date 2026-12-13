//! Symbols, Modules and Trace: what the analysis of the program in memory
//! knows (`xbox_debug::analysis`), and traces of execution and memory
//! accesses (`xbox_debug::trace`).
//!
//! The analysis is made when first asked for and kept until another
//! program is loaded (the XBE header at 0x10000 changes).

use std::pin::Pin;

use tokio_stream::Stream;
use tonic::{Request, Response, Status};
use xbox_debug::{
    CPU,
    analysis::{self, Program, SymbolKind},
    trace::TraceKind,
};

use crate::{
    Machine,
    cdp::{Cdp, Reply},
    proto::{
        self as cdp, lookup_symbol_request::Key, modules_server::Modules, symbols_server::Symbols,
        trace_server::Trace,
    },
};

/// Symbols a list returns by default.
const DEFAULT_SYMBOLS: usize = 10_000;

/// What tells one loaded program from another: the XBE header's
/// timestamp and (encoded) entry point.
fn stamp(m: &mut Machine) -> Option<[u8; 24]> {
    let (bytes, holes) = xbox_debug::read(&mut m.xbox, CPU, 0x1_0114, 24)?;
    holes.is_empty().then(|| bytes.try_into().ok()).flatten()
}

/// Makes sure `m.program` is the analysis of the program in memory now.
pub(crate) fn ensure_program(m: &mut Machine) {
    let now = stamp(m);
    let fresh = m.program.as_ref().is_some_and(|(s, p)| *s == now && !p.modules.is_empty());
    if !fresh {
        let program = analysis::analyze(&mut m.xbox);
        m.program = Some((now, program));
    }
}

/// The analysis of the program in memory.
pub(crate) fn program(m: &mut Machine) -> &Program {
    ensure_program(m);
    &m.program.as_ref().expect("made above").1
}

fn symbol_message(s: &analysis::Symbol) -> cdp::Symbol {
    let kind = match s.kind {
        SymbolKind::Function => cdp::SymbolKind::Function,
        SymbolKind::Data => cdp::SymbolKind::Data,
        SymbolKind::Label => cdp::SymbolKind::Label,
    };
    cdp::Symbol {
        name: s.name.clone(),
        address: Some(cdp::Address { space: CPU.into(), address: u64::from(s.address) }),
        size: u64::from(s.size),
        kind: kind.into(),
        source: s.source.into(),
    }
}

#[tonic::async_trait]
impl Symbols for Cdp {
    async fn list(
        &self,
        request: Request<cdp::ListSymbolsRequest>,
    ) -> Reply<cdp::ListSymbolsReply> {
        let r = request.into_inner();
        let filter = r.filter.to_lowercase();
        let limit = if r.limit == 0 { DEFAULT_SYMBOLS } else { r.limit as usize };
        let symbols = self
            .host
            .call(move |m| {
                program(m)
                    .symbols
                    .iter()
                    .filter(|s| filter.is_empty() || s.name.to_lowercase().contains(&filter))
                    .take(limit)
                    .map(symbol_message)
                    .collect()
            })
            .await?;
        Ok(Response::new(cdp::ListSymbolsReply { symbols }))
    }

    async fn lookup(
        &self,
        request: Request<cdp::LookupSymbolRequest>,
    ) -> Reply<cdp::LookupSymbolReply> {
        let key = request.into_inner().key.ok_or_else(|| Status::invalid_argument("no key"))?;
        let symbol = self
            .host
            .call(move |m| {
                let p = program(m);
                match key {
                    Key::Name(name) => p.symbol_named(&name).map(symbol_message),
                    Key::Address(a) => u32::try_from(a.address)
                        .ok()
                        .and_then(|a| p.symbol_at(a))
                        .map(|(s, _)| symbol_message(s)),
                }
            })
            .await?;
        Ok(Response::new(cdp::LookupSymbolReply { symbol }))
    }
}

#[tonic::async_trait]
impl Modules for Cdp {
    async fn list(
        &self,
        request: Request<cdp::ListModulesRequest>,
    ) -> Reply<cdp::ListModulesReply> {
        let cpu = request.into_inner().cpu;
        if !cpu.is_empty() && cpu != CPU {
            return Err(Status::not_found(format!("no CPU {cpu:?} (x86)")));
        }
        let modules = self
            .host
            .call(|m| {
                program(m)
                    .modules
                    .iter()
                    .map(|module| cdp::Module {
                        id: format!("{}@{:#x}", module.name, module.base),
                        name: module.name.clone(),
                        cpu: CPU.into(),
                        sections: module
                            .sections
                            .iter()
                            .map(|(name, address, size)| cdp::ModuleSection {
                                name: name.clone(),
                                range: Some(cdp::AddressRange {
                                    space: CPU.into(),
                                    address: u64::from(*address),
                                    length: u64::from(*size),
                                }),
                            })
                            .collect(),
                        ..cdp::Module::default()
                    })
                    .collect()
            })
            .await?;
        Ok(Response::new(cdp::ListModulesReply { modules }))
    }
}

fn trace_id(id: &str) -> Result<u64, Status> {
    id.parse().map_err(|_| Status::not_found(format!("no trace {id:?}")))
}

type Streamed<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

#[tonic::async_trait]
impl Trace for Cdp {
    async fn start(&self, request: Request<cdp::StartTraceRequest>) -> Reply<cdp::StartTraceReply> {
        let r = request.into_inner();
        if !r.cpus.is_empty() && r.cpus.iter().any(|c| c != CPU) {
            return Err(Status::not_found("the Xbox has one CPU (x86)"));
        }
        let kind = match r.kind() {
            cdp::TraceKind::Access => TraceKind::Access,
            cdp::TraceKind::Execution | cdp::TraceKind::Unspecified => TraceKind::Execution,
        };
        let mut ranges = Vec::new();
        for range in &r.ranges {
            if !range.space.is_empty() && range.space != CPU {
                return Err(Status::invalid_argument("traces are on linear (x86) addresses"));
            }
            let lo = u32::try_from(range.address)
                .map_err(|_| Status::invalid_argument("addresses are 32-bit"))?;
            ranges.push((lo, lo.saturating_add(range.length.min(u64::from(u32::MAX)) as u32)));
        }
        if kind == TraceKind::Access && ranges.is_empty() {
            return Err(Status::invalid_argument("an access trace needs ranges to watch"));
        }
        let limit = usize::try_from(r.limit).unwrap_or(usize::MAX);
        let id = self.host.call(move |m| m.debugger.start_trace(kind, ranges, limit)).await?;
        Ok(Response::new(cdp::StartTraceReply { id: id.to_string() }))
    }

    async fn stop(&self, request: Request<cdp::StopTraceRequest>) -> Reply<cdp::StopTraceReply> {
        let id = trace_id(&request.into_inner().id)?;
        let records = self
            .host
            .call(move |m| m.debugger.stop_trace(id))
            .await?
            .ok_or_else(|| Status::not_found("no such trace"))?;
        Ok(Response::new(cdp::StopTraceReply { records: records as u64 }))
    }

    type RecordsStream = Streamed<cdp::TraceRecord>;

    async fn records(
        &self,
        request: Request<cdp::TraceRecordsRequest>,
    ) -> Reply<Self::RecordsStream> {
        let r = request.into_inner();
        let id = trace_id(&r.id)?;
        let records = self
            .host
            .call(move |m| {
                ensure_program(m);
                let modules =
                    m.program.as_ref().map(|(_, p)| p.modules.clone()).unwrap_or_default();
                let t = m.debugger.trace(id)?;
                let limit = if r.limit == 0 { usize::MAX } else { r.limit as usize };
                Some(
                    t.records
                        .iter()
                        .skip(r.offset as usize)
                        .take(limit)
                        .map(|rec| {
                            let module = modules.iter().find(|md| {
                                (md.base..md.base.saturating_add(md.size)).contains(&rec.pc)
                            });
                            cdp::TraceRecord {
                                index: rec.index,
                                frame: rec.frame,
                                cpu: CPU.into(),
                                pc: u64::from(rec.pc),
                                access: rec.access.map(|a| cdp::AccessRecord {
                                    address: Some(cdp::Address {
                                        space: CPU.into(),
                                        address: u64::from(a.address),
                                    }),
                                    length: u32::from(a.size),
                                    write: a.write,
                                    value: Some(crate::analysis::wire_value(
                                        a.value.to_le_bytes()[..usize::from(a.size)].to_vec(),
                                    )),
                                }),
                                module: module
                                    .map(|md| format!("{}@{:#x}", md.name, md.base))
                                    .unwrap_or_default(),
                                module_offset: module.map_or(0, |md| u64::from(rec.pc - md.base)),
                            }
                        })
                        .collect::<Vec<_>>(),
                )
            })
            .await?
            .ok_or_else(|| Status::not_found("no such trace"))?;
        Ok(Response::new(Box::pin(tokio_stream::iter(records.into_iter().map(Ok)))))
    }

    async fn coverage(&self, request: Request<cdp::CoverageRequest>) -> Reply<cdp::CoverageReply> {
        let id = trace_id(&request.into_inner().id)?;
        let entries = self
            .host
            .call(move |m| {
                let t = m.debugger.trace(id)?;
                let mut entries: Vec<_> = t
                    .coverage
                    .iter()
                    .map(|(&a, &count)| cdp::CoverageEntry {
                        cpu: CPU.into(),
                        address: u64::from(a),
                        count,
                    })
                    .collect();
                entries.sort_by_key(|e| e.address);
                Some(entries)
            })
            .await?
            .ok_or_else(|| Status::not_found("no such trace"))?;
        Ok(Response::new(cdp::CoverageReply { entries }))
    }
}
