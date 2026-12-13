//! `xbox run`: boots a flash image (and the MCPX ROM, if given) headless
//! for a while and reports where the CPU got to.

use xbox_system::atapi::{ImageMedium, Medium};
use xbox_system::cpu::{Seg, disassemble};
use xbox_system::disk;
use xbox_system::{CPU_HZ, Machine, Xbox};

/// What to run.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Options {
    /// The flash image (a power-of-two size).
    pub(crate) flash: String,
    /// The MCPX boot ROM (512 bytes).
    pub(crate) mcpx: Option<String>,
    /// The EEPROM (256 bytes).
    pub(crate) eeprom: Option<String>,
    /// A raw hard disk image, and whether the guest may write it.
    pub(crate) hdd: Option<(String, bool)>,
    /// A disc image (XISO or redump) in the DVD drive.
    pub(crate) dvd: Option<String>,
    /// Where to save the scanned-out picture as a PNG.
    pub(crate) screenshot: Option<String>,
    /// RAM in MiB (64, or 128 for a development kit).
    pub(crate) ram: usize,
    /// How long to run, in milliseconds of console time (default 100, or
    /// with a window until it closes).
    pub(crate) ms: Option<u64>,
    /// Serve the Console Debug Protocol here and run until stopped.
    pub(crate) debug_server: Option<std::net::SocketAddr>,
    /// Where to write the debug server's port file.
    pub(crate) port_file: Option<String>,
    /// Start the debug session paused at the reset vector.
    pub(crate) paused: bool,
    /// A save state to start from (saved with the same flash and MCPX).
    pub(crate) load_state: Option<String>,
    /// Where to save the console's state when the run ends.
    pub(crate) save_state: Option<String>,
    /// Run the CPU's compiled blocks.
    pub(crate) jit: bool,
    /// With the JIT, skip time in spin loops.
    pub(crate) idle_skip: bool,
    /// Run the NV2A's push buffer on a thread of its own (`--gpu-thread`).
    pub(crate) gpu_thread: bool,
    /// Run the kernel on the hypervisor: `--hv` (or fail), `--no-hv`, or
    /// where the host offers one (`None`).
    pub(crate) hv: Option<bool>,
    /// Show the picture in a window.
    pub(crate) window: bool,
    /// Where the NV2A draws.
    pub(crate) renderer: Renderer,
}

/// Where the NV2A's draws are done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Renderer {
    /// The software renderer only.
    Software,
    /// Big draws on the GPU through Vulkan; fail without a device.
    Vulkan,
    /// Vulkan if a device is usable, else software.
    Auto,
}

/// Sets the console's renderer as asked.
fn set_renderer(x: &mut Xbox, renderer: Renderer) -> Result<(), String> {
    if renderer == Renderer::Software {
        return Ok(());
    }
    if renderer == Renderer::Auto {
        // Made while the console starts; software if it cannot be.
        let starting = xbox_render::Starting::new(None, |made| match made {
            Ok(r) => eprintln!("renderer: vulkan on {}", r.device()),
            Err(e) => eprintln!("renderer: software (no Vulkan: {e})"),
        });
        x.machine.gpu.get().set_raster(Some(Box::new(starting)));
        return Ok(());
    }
    match xbox_render::VulkanRaster::new(None) {
        Ok(r) => {
            eprintln!("renderer: vulkan on {}", r.device());
            x.machine.gpu.get().set_raster(Some(Box::new(r)));
            Ok(())
        }
        Err(e) => Err(format!("the Vulkan renderer: {e}")),
    }
}

/// Runs `xbox run`.
pub(crate) fn run(o: &Options) -> Result<(), String> {
    let flash = std::fs::read(&o.flash).map_err(|e| format!("reading {}: {e}", o.flash))?;
    if !flash.len().is_power_of_two() {
        return Err(format!("{}: the flash size must be a power of two", o.flash));
    }
    let mcpx = match &o.mcpx {
        Some(p) => {
            let rom = std::fs::read(p).map_err(|e| format!("reading {p}: {e}"))?;
            if rom.len() != 512 {
                return Err(format!("{p}: the MCPX ROM is 512 bytes"));
            }
            Some(rom)
        }
        None => None,
    };
    let mut machine = Machine::new(o.ram, flash, mcpx);
    if let Some(p) = &o.eeprom {
        let e = std::fs::read(p).map_err(|e| format!("reading {p}: {e}"))?;
        if e.len() != 256 {
            return Err(format!("{p}: the EEPROM is 256 bytes"));
        }
        machine = machine.with_eeprom(&e);
    }
    if let Some((p, writable)) = &o.hdd {
        let disk = disk::open(p, *writable).map_err(|e| format!("opening {p}: {e}"))?;
        machine = machine.with_disk(disk);
    }
    // The drive is always there; the disc is optional.
    let disc: Option<Box<dyn Medium>> = match &o.dvd {
        Some(p) => Some(Box::new(ImageMedium::open(p)?)),
        None => None,
    };
    machine = machine.with_dvd(disc);
    let mut x = Xbox::new(machine);
    // A controller in port 1 (the window's keyboard, the debugger's input).
    x.machine.plug_pad(1);
    x.cpu.set_jit(o.jit);
    x.machine.set_gpu_thread(o.gpu_thread);
    match o.hv {
        Some(false) => {}
        #[cfg(windows)]
        Some(true) => {
            x.set_hypervisor(true).map_err(|e| format!("--hv: {e}"))?;
            eprintln!("cpu: hypervisor");
        }
        #[cfg(windows)]
        None => match x.set_hypervisor(true) {
            Ok(()) => eprintln!("cpu: hypervisor"),
            Err(e) => eprintln!("cpu: no hypervisor ({e})"),
        },
        #[cfg(not(windows))]
        Some(true) => return Err("--hv needs Windows Hypervisor Platform".into()),
        #[cfg(not(windows))]
        None => {}
    }
    x.cpu.set_idle_skip(o.idle_skip);
    set_renderer(&mut x, o.renderer)?;
    if let Some(path) = &o.load_state {
        let state = std::fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
        x.load_state(&state).map_err(|e| format!("{path}: {e}"))?;
        x.machine.plug_pad(1);
    }
    if let Some(addr) = o.debug_server {
        let session = crate::debugging::start(x, addr, o)?;
        if o.window {
            let console = crate::window::Console::Debugged(Box::new(session));
            return crate::window::run(console, None, state_file(o)).and_then(|out| out.result);
        }
        crate::debugging::serve(session);
    }
    let (mut x, result) = if o.window {
        let cycles = o.ms.map(|ms| ms * (CPU_HZ / 1000));
        let out =
            crate::window::run(crate::window::Console::Plain(Box::new(x)), cycles, state_file(o))?;
        let crate::window::Console::Plain(x) = out.console else {
            unreachable!("a plain console comes back plain")
        };
        (*x, out.result)
    } else {
        let (start, frames, shown) =
            (std::time::Instant::now(), x.frames(), x.machine.gpu.get().presented());
        let result = x.run(o.ms.unwrap_or(100) * (CPU_HZ / 1000)).map_err(|e| e.to_string());
        // The speed: vblanks per second of ours (a real console has 60),
        // and the pictures the game finished in that time (its fps).
        let took = start.elapsed().as_secs_f64();
        let (vblanks, shown) = (x.frames() - frames, x.machine.gpu.get().presented() - shown);
        eprintln!(
            "speed: {vblanks} vblanks in {took:.2} s ({:.1} a second), {shown} pictures \
             presented ({:.1} fps)",
            vblanks as f64 / took,
            shown as f64 / took
        );
        (x, result)
    };
    report(&mut x);
    #[cfg(windows)]
    if let Some(s) = x.hypervisor_stats() {
        eprintln!("hypervisor {s}");
    }
    if let Some(s) = x.cpu.jit_stats() {
        println!("jit {s:?}");
    }
    if let Some(s) = x.machine.gpu.get().raster_stats() {
        eprintln!("renderer: {s}");
    }
    if let Some(path) = &o.screenshot {
        match x.machine.picture() {
            Some(p) => {
                std::fs::write(path, p.to_png()).map_err(|e| format!("writing {path}: {e}"))?;
            }
            None => eprintln!("no screenshot: the display is not set up yet"),
        }
    }
    if let Some(path) = &o.save_state {
        std::fs::write(path, x.save_state()).map_err(|e| format!("writing {path}: {e}"))?;
    }
    result
}

/// The window's save state file: `--save-state`'s, or `xbox.xst`.
fn state_file(o: &Options) -> std::path::PathBuf {
    o.save_state.as_deref().unwrap_or("xbox.xst").into()
}

fn report(x: &mut Xbox) {
    let cpu = &x.cpu;
    let names = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];
    for (i, n) in names.iter().enumerate() {
        print!("{n} {:08x}  ", cpu.reg(i));
        if i % 4 == 3 {
            println!();
        }
    }
    let cs = cpu.segment(Seg::Cs);
    println!(
        "eip {:08x}  eflags {:08x}  cs {:04x} (base {:08x})  cr0 {:08x}  {}",
        cpu.eip(),
        cpu.eflags(),
        cs.selector,
        cs.base,
        cpu.cr0(),
        if x.powered_off() {
            "powered off"
        } else if cpu.is_halted() {
            "halted"
        } else {
            "running"
        }
    );
    println!("time {:.3} ms ({} cycles)", x.cycles() as f64 * 1000.0 / CPU_HZ as f64, x.cycles());
    let codes: Vec<String> = x.machine.post_codes.iter().map(|c| format!("{c:02x}")).collect();
    println!("post codes [{}]", codes.join(" "));
    println!("mcpx rom {}", if x.machine.mcpx_visible() { "visible" } else { "hidden" });
    match x.machine.gpu.get().mode() {
        Some(m) => println!(
            "display {}x{} {} bpp, pitch {}, at {:#010x}",
            m.width,
            m.height,
            m.depth,
            m.pitch,
            x.machine.gpu.get().framebuffer()
        ),
        None => println!("display off"),
    }
    let (methods, count) = x.machine.gpu.get().methods();
    if count > 0 {
        let mut classes: Vec<u32> = methods.iter().map(|m| m.class).collect();
        classes.sort_unstable();
        classes.dedup();
        let names: Vec<String> = classes.iter().map(|c| format!("{c:#04x}")).collect();
        println!("gpu methods {count}; recent classes: {}", names.join(", "));
    }
    let u = &x.machine.unhandled;
    if u.memory + u.ports > 0 {
        let first: Vec<String> = u
            .first
            .iter()
            .take(8)
            .map(|&(port, at)| if port { format!("port {at:#06x}") } else { format!("{at:#010x}") })
            .collect();
        println!(
            "unhandled {} memory, {} port accesses; first: {}",
            u.memory,
            u.ports,
            first.join(", ")
        );
    }
    // The next instructions, when CS maps straight to memory.
    let linear = cs.base.wrapping_add(cpu.eip());
    let bytes: Vec<u8> = (0..16)
        .map(|i| xbox_system::cpu::Bus::read8(&mut x.machine, linear.wrapping_add(i)))
        .collect();
    let d = disassemble(&bytes, x.cpu.eip(), x.cpu.segment(Seg::Cs).big);
    println!("next {:08x}: {}", x.cpu.eip(), d.text);
}
