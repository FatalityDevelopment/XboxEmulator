//! The server: its runtime thread, the job queue the emulation thread
//! serves, and the event channel.

use std::{
    io,
    net::{SocketAddr, TcpListener},
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc::{Receiver, RecvTimeoutError, Sender, channel},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use tokio::sync::{broadcast, oneshot};
use tonic::{Status, transport::server::TcpIncoming};
use xbox_debug::Debugger;
use xbox_system::Xbox;

use crate::{cdp::Cdp, proto::event};

/// Largest request or reply message (all of a development kit's RAM fits).
pub const MAX_MESSAGE_BYTES: usize = 160 << 20;
/// How long open streams may hold up stopping the server.
const SHUTDOWN_GRACE: Duration = Duration::from_millis(500);
/// Events a slow subscriber may fall behind by before it loses some.
const EVENT_BACKLOG: usize = 1024;

/// The console under the debugger, owned by the emulation thread.
pub struct Machine {
    /// The console.
    pub xbox: Xbox,
    /// The debugger clients control.
    pub debugger: Debugger,
    /// The disc image in the drive, if any.
    pub disc: Option<String>,
}

impl std::fmt::Debug for Machine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Machine").field("disc", &self.disc).finish_non_exhaustive()
    }
}

impl Machine {
    /// A console under a debugger with nothing set.
    #[must_use]
    pub fn new(xbox: Xbox) -> Self {
        Self { xbox, debugger: Debugger::new(), disc: None }
    }
}

/// Work for the emulation thread.
pub(crate) type Job = Box<dyn FnOnce(&mut Machine) + Send>;

/// What the handlers share with the emulation thread.
#[derive(Debug)]
pub(crate) struct Shared {
    /// Debugger events, without sequence numbers (those are per stream).
    pub(crate) events: broadcast::Sender<event::Kind>,
    /// The last frame published.
    pub(crate) frame: AtomicU64,
}

/// The handlers' way to the emulation thread.
#[derive(Debug, Clone)]
pub(crate) struct Host {
    jobs: Sender<Job>,
    pending: Arc<AtomicUsize>,
}

impl Host {
    /// Runs `work` on the emulation thread and returns its result.
    pub(crate) async fn call<R: Send + 'static>(
        &self,
        work: impl FnOnce(&mut Machine) -> R + Send + 'static,
    ) -> Result<R, Status> {
        let (reply, result) = oneshot::channel();
        self.pending.fetch_add(1, Ordering::Relaxed);
        let job: Job = Box::new(move |machine| {
            // A client that has gone needs no answer.
            let _ = reply.send(work(machine));
        });
        if self.jobs.send(job).is_err() {
            self.pending.fetch_sub(1, Ordering::Relaxed);
            return Err(stopped());
        }
        result.await.map_err(|_| stopped())
    }
}

fn stopped() -> Status {
    Status::unavailable("the emulator has stopped")
}

/// A running debug server.
pub struct Server {
    jobs: Receiver<Job>,
    pending: Arc<AtomicUsize>,
    shared: Arc<Shared>,
    addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    thread: Option<JoinHandle<()>>,
    /// When the last request was served.
    last_request: Option<Instant>,
}

impl std::fmt::Debug for Server {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Server").field("addr", &self.addr).finish_non_exhaustive()
    }
}

impl Server {
    /// Starts serving on `addr` (port 0 picks a free port; see
    /// [`Server::local_addr`]).
    ///
    /// # Errors
    ///
    /// The address cannot be bound, or the runtime cannot start.
    pub fn start(addr: SocketAddr) -> io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let (jobs_in, jobs) = channel();
        let pending = Arc::new(AtomicUsize::new(0));
        let shared = Arc::new(Shared {
            events: broadcast::channel(EVENT_BACKLOG).0,
            frame: AtomicU64::new(0),
        });
        let service = Cdp {
            host: Host { jobs: jobs_in, pending: Arc::clone(&pending) },
            shared: Arc::clone(&shared),
        };
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        let (shutdown, stop) = oneshot::channel::<()>();
        let thread = std::thread::Builder::new().name("debug-server".into()).spawn(move || {
            runtime.block_on(async move {
                let listener = match tokio::net::TcpListener::from_std(listener) {
                    Ok(listener) => listener,
                    Err(error) => {
                        eprintln!("debug server: {error}");
                        return;
                    }
                };
                let incoming = TcpIncoming::from(listener).with_nodelay(Some(true));
                let (finish, finished) = oneshot::channel::<()>();
                let router = tonic::transport::Server::builder().add_routes(service.routes());
                let served = tokio::spawn(router.serve_with_incoming_shutdown(incoming, async {
                    let _ = finished.await;
                }));
                let _ = stop.await;
                let _ = finish.send(());
                // An open event stream would hold a graceful shutdown up
                // for ever; it is cut after a short grace.
                if let Ok(Ok(Err(error))) = tokio::time::timeout(SHUTDOWN_GRACE, served).await {
                    eprintln!("debug server: {error}");
                }
            });
            runtime.shutdown_background();
        })?;
        Ok(Self {
            jobs,
            pending,
            shared,
            addr,
            shutdown: Some(shutdown),
            thread: Some(thread),
            last_request: None,
        })
    }

    /// Where the server listens.
    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Whether a request is waiting, or one was served within `window`: a
    /// client is active and more requests are likely.
    #[must_use]
    pub fn active(&self, window: Duration) -> bool {
        self.pending.load(Ordering::Relaxed) != 0
            || self.last_request.is_some_and(|at| at.elapsed() < window)
    }

    /// Runs every waiting request, then publishes the debugger's events.
    pub fn serve(&mut self, machine: &mut Machine) {
        while let Ok(job) = self.jobs.try_recv() {
            self.run(job, machine);
        }
        self.publish(machine);
    }

    /// Like [`Server::serve`], first waiting up to `timeout` for a request
    /// (while paused, so a paused console answers at once without
    /// spinning).
    pub fn serve_waiting(&mut self, machine: &mut Machine, timeout: Duration) {
        match self.jobs.recv_timeout(timeout) {
            Ok(job) => self.run(job, machine),
            Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => {}
        }
        self.serve(machine);
    }

    fn run(&mut self, job: Job, machine: &mut Machine) {
        self.pending.fetch_sub(1, Ordering::Relaxed);
        job(machine);
        self.last_request = Some(Instant::now());
    }

    /// Sends the debugger's events to `Events` subscribers.
    fn publish(&mut self, machine: &mut Machine) {
        self.shared.frame.store(machine.xbox.frames(), Ordering::Relaxed);
        for e in machine.debugger.take_events() {
            // No subscriber is not an error.
            let _ = self.shared.events.send(crate::cdp::event_kind(&e));
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
