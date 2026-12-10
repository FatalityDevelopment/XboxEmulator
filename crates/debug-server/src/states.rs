//! CDP's State service: save states of the whole console
//! ([`Xbox::save_state`](xbox_system::Xbox::save_state)), in numbered
//! slots kept in the emulator for the session, in files on this machine,
//! or inline in the reply.
//!
//! A state holds everything the console holds (the CPU, RAM, every device,
//! transfers in flight, the hard disk's writes not yet in its file); the
//! flash and MCPX images and the disk and disc files stay the host's, and
//! a state that needs other firmware is refused with the console
//! unchanged. Loading works paused or running: it happens between
//! instructions on the emulation thread, and a paused console stays paused
//! at the loaded moment.
//!
//! States carry no thumbnail (`with_screenshot` is ignored) and no game
//! hash. Slots last as long as the emulator; files outlive it (load one
//! into a rebuilt emulator to come back to the same moment).
//!
//! Ported from Ps2Emulator's debug server.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Mutex, PoisonError},
};

use tonic::{Request, Response, Status};
use xbox_system::STATE_MAGIC as MAGIC;

use crate::Machine;
use crate::cdp::{Cdp, Reply};
use crate::proto::{
    self as cdp, delete_state_request, load_state_request, save_state_request, state_server::State,
};

/// Slots kept, numbered `0..SLOTS` (each holds a whole state, ~65 MiB).
pub(crate) const SLOTS: u32 = 10;

/// A state in a slot.
struct Slot {
    created_ms: u64,
    data: Vec<u8>,
}

/// The slots, by number.
#[derive(Default)]
pub(crate) struct Slots(Mutex<BTreeMap<u32, Slot>>);

impl std::fmt::Debug for Slots {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.lock().keys()).finish()
    }
}

impl Slots {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<u32, Slot>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn check_slot(slot: u32) -> Result<u32, Status> {
    if slot < SLOTS {
        Ok(slot)
    } else {
        Err(Status::out_of_range(format!("slots are 0 to {}", SLOTS - 1)))
    }
}

fn entry(slot: Option<u32>, path: &Path, created_ms: u64, size: usize) -> cdp::StateEntry {
    cdp::StateEntry {
        slot,
        path: path.display().to_string(),
        created_unix_ms: created_ms,
        size: size as u64,
        ..Default::default()
    }
}

/// Writes `data` to `path` through a temporary file, so a failed write
/// leaves an earlier state there whole.
fn write_file(path: &Path, data: &[u8]) -> Result<(), Status> {
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".tmp");
    std::fs::write(&temporary, data)
        .and_then(|()| std::fs::rename(&temporary, path))
        .map_err(|e| Status::unavailable(format!("cannot write {}: {e}", path.display())))
}

/// Whether the file at `path` is a save state (only those are deleted).
fn is_state_file(path: &Path) -> Result<bool, Status> {
    use std::io::Read;
    let mut magic = [0; MAGIC.len()];
    let mut file = std::fs::File::open(path)
        .map_err(|e| Status::not_found(format!("{}: {e}", path.display())))?;
    Ok(file.read_exact(&mut magic).is_ok() && &magic == MAGIC)
}

impl Cdp {
    /// The whole console, saved on the emulation thread.
    async fn save_machine(&self) -> Result<Vec<u8>, Status> {
        self.host.call(|m: &mut Machine| m.xbox.save_state()).await
    }

    /// Loads `data` on the emulation thread.
    async fn load_machine(&self, data: Vec<u8>) -> Result<(), Status> {
        self.host
            .call(move |m: &mut Machine| m.xbox.load_state(&data))
            .await?
            .map_err(|e| Status::failed_precondition(format!("cannot load the state: {e}")))
    }
}

#[tonic::async_trait]
impl State for Cdp {
    async fn save(&self, request: Request<cdp::SaveStateRequest>) -> Reply<cdp::SaveStateReply> {
        use save_state_request::Target;
        let target = request.into_inner().target.ok_or_else(|| {
            Status::invalid_argument("say where to save: a slot, a path or inline")
        })?;
        if let Target::Slot(slot) = target {
            check_slot(slot)?;
        }
        let data = self.save_machine().await?;
        let created_ms = now_ms();
        let size = data.len();
        let reply = match target {
            Target::Slot(slot) => {
                self.shared.states.lock().insert(slot, Slot { created_ms, data });
                cdp::SaveStateReply {
                    state: Some(entry(Some(slot), Path::new(""), created_ms, size)),
                    data: Vec::new(),
                }
            }
            Target::Path(path) => {
                let path = PathBuf::from(path);
                write_file(&path, &data)?;
                cdp::SaveStateReply {
                    state: Some(entry(None, &path, created_ms, size)),
                    data: Vec::new(),
                }
            }
            Target::Inline(_) => cdp::SaveStateReply {
                state: Some(entry(None, Path::new(""), created_ms, size)),
                data,
            },
        };
        Ok(Response::new(reply))
    }

    async fn load(&self, request: Request<cdp::LoadStateRequest>) -> Reply<cdp::LoadStateReply> {
        use load_state_request::Source;
        let data = match request.into_inner().source {
            Some(Source::Slot(slot)) => {
                let slot = check_slot(slot)?;
                let slots = self.shared.states.lock();
                let saved = slots
                    .get(&slot)
                    .ok_or_else(|| Status::not_found(format!("slot {slot} is empty")))?;
                saved.data.clone()
            }
            Some(Source::Path(path)) => {
                std::fs::read(&path).map_err(|e| Status::not_found(format!("{path}: {e}")))?
            }
            Some(Source::Data(data)) => data,
            None => {
                return Err(Status::invalid_argument(
                    "say what to load: a slot, a path or the state's bytes",
                ));
            }
        };
        self.load_machine(data).await?;
        Ok(Response::new(cdp::LoadStateReply {}))
    }

    async fn list(&self, _: Request<cdp::ListStatesRequest>) -> Reply<cdp::ListStatesReply> {
        let states = self
            .shared
            .states
            .lock()
            .iter()
            .map(|(&slot, s)| entry(Some(slot), Path::new(""), s.created_ms, s.data.len()))
            .collect();
        Ok(Response::new(cdp::ListStatesReply { states }))
    }

    async fn delete(
        &self,
        request: Request<cdp::DeleteStateRequest>,
    ) -> Reply<cdp::DeleteStateReply> {
        use delete_state_request::Target;
        match request.into_inner().target {
            Some(Target::Slot(slot)) => {
                let slot = check_slot(slot)?;
                if self.shared.states.lock().remove(&slot).is_none() {
                    return Err(Status::not_found(format!("slot {slot} is empty")));
                }
            }
            Some(Target::Path(path)) => {
                let path = PathBuf::from(path);
                if !is_state_file(&path)? {
                    return Err(Status::failed_precondition(format!(
                        "{} is not a save state; it was left alone",
                        path.display()
                    )));
                }
                std::fs::remove_file(&path)
                    .map_err(|e| Status::unavailable(format!("{}: {e}", path.display())))?;
            }
            None => return Err(Status::invalid_argument("say which state: a slot or a path")),
        }
        Ok(Response::new(cdp::DeleteStateReply {}))
    }
}
