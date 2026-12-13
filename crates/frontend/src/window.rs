//! `--window`: the console's picture, live.
//!
//! The console runs on a worker thread, one video frame at a time, alone
//! or under the debug server. After each frame it offers the scanned-out
//! picture to the window, which lives on the main thread (Windows delivers
//! a window's messages to the thread that made it). Pictures are offered
//! with `try_send`, so emulation never waits for the window and the window
//! never waits for a slow emulator.
//!
//! Emulation is paced to a real console: a frame that finishes early
//! waits for its time, and one that finishes late does not make the next
//! ones hurry. The title shows frames per second, the speed relative to a
//! real console and EIP. Escape or closing the window stops the console.
//!
//! F1 saves the whole console to the save state file and F3 loads it; the
//! worker does it between frames.
//!
//! The keyboard is the controller in port 1 ([`pad`]): W A S D the left
//! stick, the arrows the right one, K L J I the A B X Y buttons, U and O
//! Black and White, Q and E the left and right triggers, Enter Start,
//! Backspace Back, T F G H the d-pad, Z and X the stick presses.

use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, Ordering},
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    thread,
    time::{Duration, Instant},
};

use minifb::{Key, KeyRepeat, ScaleMode, Window, WindowOptions};
use xbox_debug_server::Session;
use xbox_system::usb::{PadState, analog, buttons};
use xbox_system::{FRAME_CYCLES, Xbox};

/// The window's size before the console sets a display mode.
const WIDTH: usize = 640;
const HEIGHT: usize = 480;
/// A real console's frame rate (NTSC), for pacing and the speed figure.
const FRAMES_PER_SECOND: f64 = 60.0;
/// How often the title's figures refresh.
const TITLE_INTERVAL: Duration = Duration::from_millis(500);

/// What the window asks the worker to do with the save state file (F1 and
/// F3), in a shared [`AtomicU8`].
mod request {
    pub(super) const NONE: u8 = 0;
    pub(super) const SAVE: u8 = 1;
    pub(super) const LOAD: u8 = 2;
}

/// What runs: the console alone, or under the debug server.
pub(crate) enum Console {
    /// Alone.
    Plain(Box<Xbox>),
    /// Under the debug server.
    Debugged(Box<Session>),
}

impl Console {
    fn xbox(&self) -> &Xbox {
        match self {
            Self::Plain(x) => x,
            Self::Debugged(s) => &s.machine.xbox,
        }
    }

    fn xbox_mut(&mut self) -> &mut Xbox {
        match self {
            Self::Plain(x) => x,
            Self::Debugged(s) => &mut s.machine.xbox,
        }
    }
}

/// What the worker reports after each frame.
struct Update {
    /// The scanned-out picture, as `0RGB` words, if the display is on.
    picture: Option<Image>,
    frames: u64,
    /// Pictures the game finished (see `Nv2a::presented`).
    presented: u64,
    eip: u32,
}

struct Image {
    width: usize,
    height: usize,
    pixels: Vec<u32>,
}

/// The console after the window closed, and how the run ended.
pub(crate) struct Outcome {
    pub(crate) console: Console,
    pub(crate) result: Result<(), String>,
}

/// Runs `console` (for `cycles`, or until the window closes) while
/// showing its picture in a window. F1 and F3 save to and load from
/// `state`.
pub(crate) fn run(
    console: Console,
    cycles: Option<u64>,
    state: PathBuf,
) -> Result<Outcome, String> {
    let options = WindowOptions {
        resize: true,
        scale_mode: ScaleMode::AspectRatioStretch,
        ..Default::default()
    };
    let mut window = Window::new("xbox", WIDTH, HEIGHT, options)
        .map_err(|e| format!("cannot open a window: {e}"))?;
    window.set_target_fps(60);
    println!("save state: F1 saves, F3 loads ({}); Escape quits", state.display());

    println!(
        "controller 1: WASD/arrows sticks, K L J I = A B X Y, U O = Black White, \
         Q E = triggers, Enter Start, Backspace Back, TFGH d-pad, Z X stick presses"
    );
    let stop = Arc::new(AtomicBool::new(false));
    let requested = Arc::new(AtomicU8::new(request::NONE));
    let pad = Arc::new(Mutex::new(PadState::default()));
    let (sender, receiver) = sync_channel(1);
    let worker = {
        let worker = Worker {
            stop: Arc::clone(&stop),
            request: Arc::clone(&requested),
            state,
            sender,
            pad: Arc::clone(&pad),
        };
        thread::Builder::new()
            .name("console".into())
            .spawn(move || emulate(console, cycles, &worker))
            .map_err(|e| format!("cannot start the console's thread: {e}"))?
    };
    let shown = show(&mut window, &requested, &pad, &receiver, &worker);
    stop.store(true, Ordering::Relaxed);
    let outcome = worker.join().map_err(|_| "the console's thread panicked".to_string())?;
    shown.map(|()| outcome)
}

/// Presents pictures until the window closes, Escape is pressed or the
/// worker finishes.
fn show(
    window: &mut Window,
    requested: &AtomicU8,
    pad: &Mutex<PadState>,
    receiver: &Receiver<Update>,
    worker: &thread::JoinHandle<Outcome>,
) -> Result<(), String> {
    let mut image = Image { width: WIDTH, height: HEIGHT, pixels: vec![0; WIDTH * HEIGHT] };
    let mut last_title = Instant::now();
    let mut last_frames = None;
    loop {
        if !window.is_open() || window.is_key_down(Key::Escape) || worker.is_finished() {
            return Ok(());
        }
        if window.is_key_pressed(Key::F1, KeyRepeat::No) {
            requested.store(request::SAVE, Ordering::Relaxed);
        } else if window.is_key_pressed(Key::F3, KeyRepeat::No) {
            requested.store(request::LOAD, Ordering::Relaxed);
        }
        let held = keyboard_pad(|k| window.is_key_down(k));
        if let Ok(mut p) = pad.lock() {
            *p = held;
        }
        if let Some(update) = receiver.try_iter().last() {
            if let Some(picture) = update.picture {
                image = picture;
            }
            let since = last_title.elapsed();
            let (frames, presented) = *last_frames.get_or_insert((update.frames, update.presented));
            if since >= TITLE_INTERVAL {
                let secs = since.as_secs_f64();
                // Speed: vblanks against a real console's 60; fps: the
                // pictures the game finished.
                let rate = update.frames.saturating_sub(frames) as f64 / secs;
                let fps = update.presented.saturating_sub(presented) as f64 / secs;
                window.set_title(&format!(
                    "xbox | {fps:.1} fps ({:.0}% speed) | eip {:08x}",
                    100.0 * rate / FRAMES_PER_SECOND,
                    update.eip
                ));
                (last_title, last_frames) =
                    (Instant::now(), Some((update.frames, update.presented)));
            }
        }
        window
            .update_with_buffer(&image.pixels, image.width, image.height)
            .map_err(|e| format!("cannot draw the window: {e}"))?;
    }
}

/// What the worker shares with the window.
struct Worker {
    stop: Arc<AtomicBool>,
    /// A [`request`] from the window.
    request: Arc<AtomicU8>,
    /// The save state file.
    state: PathBuf,
    sender: SyncSender<Update>,
    /// What the keyboard holds, for controller port 1.
    pad: Arc<Mutex<PadState>>,
}

/// The keyboard as a controller (see the module docs); `down` says whether
/// a key is held.
fn keyboard_pad(down: impl Fn(Key) -> bool) -> PadState {
    const FULL: i16 = i16::MAX;
    let axis = |minus: Key, plus: Key| match (down(minus), down(plus)) {
        (true, false) => -FULL,
        (false, true) => FULL,
        _ => 0,
    };
    let digital = [
        (Key::T, buttons::UP),
        (Key::G, buttons::DOWN),
        (Key::F, buttons::LEFT),
        (Key::H, buttons::RIGHT),
        (Key::Enter, buttons::START),
        (Key::Backspace, buttons::BACK),
        (Key::Z, buttons::LEFT_STICK),
        (Key::X, buttons::RIGHT_STICK),
    ];
    let pressed = [
        (Key::K, analog::A),
        (Key::L, analog::B),
        (Key::J, analog::X),
        (Key::I, analog::Y),
        (Key::U, analog::BLACK),
        (Key::O, analog::WHITE),
        (Key::Q, analog::LEFT_TRIGGER),
        (Key::E, analog::RIGHT_TRIGGER),
    ];
    let mut state = PadState {
        buttons: digital.iter().filter(|(k, _)| down(*k)).fold(0, |b, (_, bit)| b | bit),
        analog: [0; 8],
        sticks: [
            axis(Key::A, Key::D),
            axis(Key::S, Key::W),
            axis(Key::Left, Key::Right),
            axis(Key::Down, Key::Up),
        ],
    };
    for (k, i) in pressed {
        if down(k) {
            state.analog[i] = 0xFF;
        }
    }
    state
}

/// The worker: runs a frame at a time, no faster than a real console,
/// until `cycles` (if given), an error, the console switching off, or
/// `stop`.
fn emulate(mut console: Console, cycles: Option<u64>, worker: &Worker) -> Outcome {
    let frame_time = Duration::from_secs_f64(1.0 / FRAMES_PER_SECOND);
    let end = cycles.map(|c| console.xbox().cycles().saturating_add(c));
    let mut due = Instant::now();
    let mut shown = console.xbox().frames();
    let mut result = Ok(());
    while !worker.stop.load(Ordering::Relaxed) {
        match worker.request.swap(request::NONE, Ordering::Relaxed) {
            request::SAVE => report(save(console.xbox_mut(), &worker.state)),
            request::LOAD => {
                report(load(console.xbox_mut(), &worker.state));
                // A state saved without a controller in port 1 gets one.
                console.xbox_mut().machine.plug_pad(1);
                // The loaded console's time starts now.
                due = Instant::now();
            }
            _ => {}
        }
        if let Ok(p) = worker.pad.lock() {
            console.xbox_mut().machine.set_pad(1, *p);
        }
        match &mut console {
            Console::Plain(x) => {
                let now = x.cycles();
                let slice = end.map_or(FRAME_CYCLES, |end| FRAME_CYCLES.min(end - now));
                result = x.run(slice).map_err(|e| e.to_string());
                if result.is_err() || x.powered_off() || end.is_some_and(|end| x.cycles() >= end) {
                    break;
                }
            }
            Console::Debugged(session) => session.tick(),
        }
        let x = console.xbox_mut();
        if x.frames() == shown {
            continue;
        }
        shown = x.frames();
        let picture = x.machine.picture().map(|p| Image {
            width: p.width as usize,
            height: p.height as usize,
            pixels: words(&p.rgb),
        });
        let update = Update {
            picture,
            frames: shown,
            presented: x.machine.gpu.get().presented(),
            eip: x.cpu.eip(),
        };
        // A full channel means the window has not shown the last picture
        // yet: drop this one rather than wait.
        let _ = worker.sender.try_send(update);
        due += frame_time;
        let now = Instant::now();
        match due.checked_duration_since(now) {
            Some(early) => thread::sleep(early),
            None => due = now,
        }
    }
    Outcome { console, result }
}

/// RGB bytes as the window's `0RGB` words.
fn words(rgb: &[u8]) -> Vec<u32> {
    rgb.as_chunks::<3>().0.iter().map(|c| u32::from_be_bytes([0, c[0], c[1], c[2]])).collect()
}

fn save(x: &mut Xbox, path: &PathBuf) -> Result<String, String> {
    std::fs::write(path, x.save_state())
        .map(|()| format!("saved the console to {}", path.display()))
        .map_err(|e| format!("writing {}: {e}", path.display()))
}

fn load(x: &mut Xbox, path: &PathBuf) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    x.load_state(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!("loaded the console from {}", path.display()))
}

/// Prints how a save or load went.
fn report(outcome: Result<String, String>) {
    match outcome {
        Ok(message) => println!("{message}"),
        Err(message) => eprintln!("save state: {message}"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn pictures_become_0rgb_words() {
        assert_eq!(super::words(&[0x12, 0x34, 0x56, 0xFF, 0, 0x80]), [0x0012_3456, 0x00FF_0080]);
    }
}
