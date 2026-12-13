//! The NV2A on a thread of its own, handed over rather than shared.
//!
//! When a register write asks the NV2A to run its push buffer, the
//! console sends the whole chip (by value) to the GPU thread, which runs
//! the push buffer and sends it back; the CPU goes on running meanwhile,
//! as the real console's does while its GPU draws. Anything that needs the
//! chip (a register access, the vblank, a save state, a picture) waits for
//! it to come back first ([`GpuSlot::get`]). Only RAM is shared: the GPU
//! thread reads the push buffer, vertices and textures and writes what it
//! draws, while the CPU and the other devices use RAM too, as on the
//! hardware, where the GPU and CPU race the same way.
//!
//! That sharing is the module's `unsafe` (approved by the owner for
//! speed): the GPU thread makes a slice of RAM from its address while the
//! console keeps its own. No Rust code reads what the other thread
//! writes through anything but plain loads and stores of bytes, and RAM
//! outlives the thread (the machine owns both and joins the thread before
//! dropping RAM).
#![allow(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::thread::JoinHandle;

use xbox_gpu::Nv2a;

/// RAM's address and length, for the GPU thread.
#[derive(Clone, Copy)]
pub(crate) struct RamView {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: see the module's documentation: RAM outlives every use, and the
// sharing is that of the hardware.
unsafe impl Send for RamView {}

impl RamView {
    pub(crate) fn of(ram: &mut [u8]) -> Self {
        Self { ptr: ram.as_mut_ptr(), len: ram.len() }
    }
}

/// Something to call when the chip comes back (to stop the CPU so the run
/// loop sees it at once).
pub(crate) type Notify = Arc<dyn Fn() + Send + Sync>;

struct Worker {
    send: Sender<(Box<Nv2a>, RamView)>,
    recv: Receiver<Box<Nv2a>>,
    /// Set by the thread when it sends the chip back.
    back: Arc<AtomicBool>,
    #[cfg_attr(not(windows), allow(dead_code))]
    notify: Arc<std::sync::Mutex<Option<Notify>>>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    fn new() -> Self {
        let (send, jobs) = channel::<(Box<Nv2a>, RamView)>();
        let (done, recv) = channel();
        let back = Arc::new(AtomicBool::new(false));
        let notify: Arc<std::sync::Mutex<Option<Notify>>> = Arc::new(std::sync::Mutex::new(None));
        let (b, n) = (back.clone(), notify.clone());
        let thread = std::thread::Builder::new()
            .name("xbox-nv2a".into())
            .spawn(move || {
                while let Ok((mut gpu, ram)) = jobs.recv() {
                    // SAFETY: see the module's documentation.
                    let ram = unsafe { std::slice::from_raw_parts_mut(ram.ptr, ram.len) };
                    gpu.run_pending(ram);
                    b.store(true, Ordering::Release);
                    if done.send(gpu).is_err() {
                        return;
                    }
                    if let Some(f) = n.lock().ok().and_then(|f| f.clone()) {
                        f();
                    }
                }
            })
            .expect("the NV2A thread starts");
        Self { send, recv, back, notify, thread: Some(thread) }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the job channel ends the thread (after the job it has).
        let (send, _) = channel();
        drop(std::mem::replace(&mut self.send, send));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The NV2A, here or on its thread.
pub struct GpuSlot {
    here: std::cell::RefCell<Option<Box<Nv2a>>>,
    worker: Option<Worker>,
    /// It came back since [`GpuSlot::take_returned`] last looked.
    returned: bool,
}

impl GpuSlot {
    pub(crate) fn new(gpu: Nv2a) -> Self {
        Self { here: std::cell::RefCell::new(Some(Box::new(gpu))), worker: None, returned: false }
    }

    /// The chip, waiting for it if it is on its thread.
    pub fn get(&mut self) -> &mut Nv2a {
        if self.here.get_mut().is_none() {
            self.wait();
            self.returned = true;
        }
        self.here.get_mut().as_deref_mut().expect("here")
    }

    /// Waits for the chip to come back.
    fn wait(&self) {
        let w = self.worker.as_ref().expect("away only with a worker");
        let gpu = w.recv.recv().expect("the NV2A thread sends the chip back");
        w.back.store(false, Ordering::Release);
        *self.here.borrow_mut() = Some(gpu);
    }

    /// Calls `f` with the chip, waiting for it if it is on its thread (for
    /// readers holding the console shared: a save state).
    pub fn with<R>(&self, f: impl FnOnce(&Nv2a) -> R) -> R {
        if self.here.borrow().is_none() {
            self.wait();
        }
        f(self.here.borrow().as_deref().expect("here"))
    }

    /// Whether the chip is on its thread.
    #[must_use]
    pub fn away(&self) -> bool {
        self.here.borrow().is_none()
    }

    /// Takes the chip back if its thread is done with it (without
    /// waiting); whether it came back since the last call.
    pub(crate) fn take_returned(&mut self) -> bool {
        if self.here.get_mut().is_none()
            && let Some(w) = &self.worker
        {
            match w.recv.try_recv() {
                Ok(gpu) => {
                    w.back.store(false, Ordering::Release);
                    *self.here.get_mut() = Some(gpu);
                    self.returned = true;
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => {}
            }
        }
        std::mem::take(&mut self.returned)
    }

    /// Whether the thread has finished with the chip (cheap: for the CPU's
    /// loops to look often).
    pub(crate) fn done(&self) -> bool {
        self.worker.as_ref().is_some_and(|w| w.back.load(Ordering::Acquire))
    }

    /// Runs the push buffer on the thread, if the chip asked for a run and
    /// the thread is on; else nothing (the chip runs it itself).
    pub(crate) fn kick(&mut self, ram: &mut [u8]) {
        if self.worker.is_none() {
            return;
        }
        let Some(gpu) = self.here.get_mut().take() else { return };
        if !gpu.push_pending() {
            *self.here.get_mut() = Some(gpu);
            return;
        }
        let view = RamView::of(ram);
        let w = self.worker.as_ref().expect("checked");
        if let Err(e) = w.send.send((gpu, view)) {
            *self.here.get_mut() = Some(e.0.0);
        }
    }

    /// Whether the thread is on.
    pub(crate) fn threaded(&self) -> bool {
        self.worker.is_some()
    }

    /// Turns the thread on or off.
    pub(crate) fn set_threaded(&mut self, on: bool) {
        self.get();
        self.worker = on.then(Worker::new);
        if let Some(g) = self.here.get_mut().as_deref_mut() {
            g.set_deferred(on);
        }
    }

    /// What to call when the chip comes back.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn set_notify(&mut self, f: Option<Notify>) {
        if let Some(w) = &self.worker
            && let Ok(mut n) = w.notify.lock()
        {
            *n = f;
        }
    }
}
