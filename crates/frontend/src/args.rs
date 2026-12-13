//! Command-line parsing. Hand-written: the commands are few and a parser
//! dependency would cost more build time than it saves.

/// What `xbox` was asked to do.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Command {
    /// Print the usage text.
    Help,
    /// Describe an XBE or a disc image.
    Info {
        /// The `.xbe` or disc image.
        path: String,
        /// Also list the disc's files.
        files: bool,
    },
    /// Boot a flash image headless.
    Run(Box<crate::run::Options>),
    /// Disassemble an XBE or a raw binary.
    Disasm(crate::disasm::Options),
    /// Pack a folder (a game's files) into a disc image.
    Mkiso {
        /// The folder.
        folder: String,
        /// The image to write (must not exist yet).
        out: String,
    },
    /// Serve the debugger's MCP tools over stdio, as a client of a running
    /// debug server.
    Mcp {
        /// Where the debug server is.
        attach: Attach,
        /// Leave out the tools that change the game's state.
        readonly: bool,
    },
    /// Compile a Code Designer Script: `check` reports its diagnostics,
    /// `compile` also prints its raw codes.
    Cds {
        /// `compile` rather than `check`.
        compile: bool,
        /// The script, or `-` for standard input.
        path: String,
        /// Print the result as JSON (for Code Designer Studio).
        json: bool,
        /// A folder of Studio label sets the script's `:refs` may name.
        labels: Option<String>,
    },
    /// Measure the CPU's speed.
    Bench {
        /// Millions of instructions to run.
        millions: u64,
        /// Run compiled blocks.
        jit: bool,
    },
}

/// Where `xbox mcp` finds the debug server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Attach {
    /// At this address.
    Address(std::net::SocketAddr),
    /// At the port `xbox run --port-file` wrote here (on loopback).
    PortFile(String),
}

/// A debug server's address: `PORT` (on localhost) or `ADDR:PORT`.
fn listen_address(v: &str) -> Result<std::net::SocketAddr, String> {
    if let Ok(port) = v.parse::<u16>() {
        return Ok(std::net::SocketAddr::from(([127, 0, 0, 1], port)));
    }
    v.parse().map_err(|_| format!("bad --debug-server {v} (PORT or ADDR:PORT)"))
}

/// The usage text.
pub(crate) const USAGE: &str = "\
usage:
  xbox info <default.xbe | game.iso> [--files]
                    print an XBE's headers, or a disc image's volume (with
                    --files, every file) and its default.xbe
  xbox run --flash <flash.bin> [--mcpx <mcpx.bin>] [--eeprom <eeprom.bin>]
           [--hdd <disk.img|disk.qcow2> | --hdd-writable <disk.img>] [--dvd <game.iso>]
           [--ram 64|128] [--ms N] [--screenshot out.png]
           [--load-state in.xst] [--save-state out.xst] [--jit | --no-jit]
           [--no-idle-skip] [--hv | --no-hv] [--gpu-thread] [--window]
           [--renderer software|vulkan|auto]
           [--debug-server [ADDR:]PORT [--port-file PATH] [--paused]]
                    boot from the reset vector for N ms (default 100, with
                    --window until the window closes) and print the CPU
                    state, POST codes and unhandled accesses; --window
                    shows the picture live, at most at a real console's
                    speed (F1 saves to the --save-state file, default
                    xbox.xst, F3 loads it; Escape quits), also with
                    --debug-server; --renderer draws big NV2A draws on the
                    GPU through Vulkan (vulkan: or fail; auto, the default:
                    Vulkan if a device is usable, else software);
                    with --debug-server, run until stopped under a Console
                    Debug Protocol server (port 0 picks one; --port-file
                    writes it as JSON; --paused waits at the reset vector);
                    --load-state starts from a save state (same flash and
                    MCPX; N ms then count from there), --save-state saves
                    one when the run ends; --jit runs the CPU's compiled
                    blocks (same results, faster) instead of interpreting
                    (the default with --debug-server, where armed
                    breakpoints still run the interpreter; --no-jit for
                    the interpreter alone); with the JIT, loops spinning on
                    a device or waiting for an interrupt skip time ahead,
                    unless --no-idle-skip (then the run is instruction for
                    instruction the interpreter's); the kernel's code runs
                    on the host CPU through Windows Hypervisor Platform
                    where it can (protected mode with paging; the JIT or
                    the interpreter before that, and under breakpoints):
                    --hv insists on it, --no-hv turns it off; --gpu-thread
                    runs the NV2A's push buffer on a thread of its own
                    while the CPU runs on (faster where the host has cores
                    to spare; a few frames may slip a vblank)
  xbox mcp (--attach [ADDR:]PORT | --port-file p.json) [--readonly]
                    serve the debugger's MCP tools over stdio, for an AI
                    assistant, as a client of a running debug server
                    (`xbox run ... --debug-server`); --readonly leaves out
                    the tools that change the game (memory, registers,
                    buttons, cheats)
  xbox cds check|compile <file | -> [--json] [--labels <dir>]
                    compile a Code Designer Script (x86 patches): check
                    reports its errors, compile prints its raw cheat codes
                    (xbox-raw); --json as Code Designer Studio reads it
  xbox mkiso <folder> <game.iso>
                    pack a folder of game files (default.xbe and the rest,
                    as installed to a console's hard disk) into an XISO
                    disc image for --dvd; the image must not exist yet
  xbox disasm <file> [--base ADDR] [--start ADDR] [--count N] [--16] [--plain]
                    disassemble an XBE from its entry point, or a raw binary
                    loaded at --base (default 0)
  xbox bench [--millions N] [--jit]
                    CPU speed on a fixed loop (default 100 million
                    instructions), in MIPS; --jit with compiled blocks
  xbox help         this text";

/// Parses the arguments after the program name.
pub(crate) fn parse(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let Some(command) = args.next() else { return Ok(Command::Help) };
    match command.as_str() {
        "help" | "-h" | "--help" => Ok(Command::Help),
        "info" => {
            let mut path = None;
            let mut files = false;
            for arg in args {
                match arg.as_str() {
                    "--files" => files = true,
                    flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
                    _ if path.is_some() => return Err(format!("unexpected argument {arg}")),
                    _ => path = Some(arg),
                }
            }
            let path = path.ok_or("info needs an XBE or a disc image")?;
            Ok(Command::Info { path, files })
        }
        "run" => {
            let mut o = crate::run::Options {
                flash: String::new(),
                mcpx: None,
                eeprom: None,
                hdd: None,
                dvd: None,
                screenshot: None,
                ram: 64,
                ms: None,
                debug_server: None,
                port_file: None,
                paused: false,
                load_state: None,
                save_state: None,
                jit: false,
                idle_skip: true,
                hv: None,
                gpu_thread: false,
                window: false,
                renderer: crate::run::Renderer::Auto,
            };
            let mut jit = None;
            while let Some(arg) = args.next() {
                let mut value = || args.next().ok_or(format!("{arg} needs a value"));
                match arg.as_str() {
                    "--flash" => o.flash = value()?,
                    "--mcpx" => o.mcpx = Some(value()?),
                    "--eeprom" => o.eeprom = Some(value()?),
                    "--hdd" => o.hdd = Some((value()?, false)),
                    "--hdd-writable" => o.hdd = Some((value()?, true)),
                    "--dvd" => o.dvd = Some(value()?),
                    "--screenshot" => o.screenshot = Some(value()?),
                    "--debug-server" => o.debug_server = Some(listen_address(&value()?)?),
                    "--port-file" => o.port_file = Some(value()?),
                    "--paused" => o.paused = true,
                    "--load-state" => o.load_state = Some(value()?),
                    "--save-state" => o.save_state = Some(value()?),
                    "--jit" => jit = Some(true),
                    "--no-jit" => jit = Some(false),
                    "--hv" => o.hv = Some(true),
                    "--no-hv" => o.hv = Some(false),
                    "--gpu-thread" => o.gpu_thread = true,
                    "--no-gpu-thread" => o.gpu_thread = false,
                    "--no-idle-skip" => o.idle_skip = false,
                    "--window" => o.window = true,
                    "--renderer" => {
                        o.renderer = match value()?.as_str() {
                            "software" => crate::run::Renderer::Software,
                            "vulkan" => crate::run::Renderer::Vulkan,
                            "auto" => crate::run::Renderer::Auto,
                            other => {
                                return Err(format!(
                                    "--renderer is software, vulkan or auto, not {other}"
                                ));
                            }
                        };
                    }
                    "--ram" => {
                        o.ram = match value()?.as_str() {
                            "64" => 64,
                            "128" => 128,
                            other => return Err(format!("--ram is 64 or 128, not {other}")),
                        };
                    }
                    "--ms" => {
                        let v = value()?;
                        o.ms = Some(v.parse().map_err(|_| format!("bad --ms {v}"))?);
                    }
                    _ => return Err(format!("unexpected argument {arg}")),
                }
            }
            if o.flash.is_empty() {
                return Err("run needs --flash".into());
            }
            // Debugging runs compiled blocks unless told not to: the
            // debugger interprets only while a breakpoint is armed.
            o.jit = jit.unwrap_or(o.debug_server.is_some());
            if o.debug_server.is_none() && (o.port_file.is_some() || o.paused) {
                return Err("--port-file and --paused need --debug-server".into());
            }
            if o.debug_server.is_some() && o.ms.is_some() {
                return Err("--ms is for a timed run (the debug server runs until stopped)".into());
            }
            if o.debug_server.is_some() && o.save_state.is_some() {
                return Err("--save-state is for a timed run (with --debug-server, use the                             debugger's State service)"
                    .into());
            }
            Ok(Command::Run(Box::new(o)))
        }
        "disasm" => {
            let mut o = crate::disasm::Options {
                path: String::new(),
                base: 0,
                start: None,
                count: None,
                code16: false,
                plain: false,
            };
            let number = |v: Option<String>, what: &str| -> Result<u32, String> {
                let v = v.ok_or(format!("{what} needs a value"))?;
                let parsed = match v.strip_prefix("0x") {
                    Some(h) => u32::from_str_radix(h, 16),
                    None => v.parse(),
                };
                parsed.map_err(|_| format!("bad {what} {v}"))
            };
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--base" => o.base = number(args.next(), "--base")?,
                    "--start" => o.start = Some(number(args.next(), "--start")?),
                    "--count" => o.count = Some(number(args.next(), "--count")? as usize),
                    "--16" => o.code16 = true,
                    "--plain" => o.plain = true,
                    flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
                    _ if !o.path.is_empty() => return Err(format!("unexpected argument {arg}")),
                    _ => o.path = arg,
                }
            }
            if o.path.is_empty() {
                return Err("disasm needs a file".into());
            }
            Ok(Command::Disasm(o))
        }
        "mkiso" => {
            let mut paths = Vec::new();
            for arg in args {
                if arg.starts_with("--") {
                    return Err(format!("unknown option {arg}"));
                }
                paths.push(arg);
            }
            let [folder, out]: [String; 2] =
                paths.try_into().map_err(|_| "mkiso needs a folder and an image to write")?;
            Ok(Command::Mkiso { folder, out })
        }
        "mcp" => {
            let mut attach = None;
            let mut readonly = false;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--attach" => {
                        let value = args.next().ok_or("--attach needs PORT or ADDR:PORT")?;
                        attach = Some(Attach::Address(listen_address(&value)?));
                    }
                    "--port-file" => {
                        let value = args.next().ok_or("--port-file needs a file name")?;
                        attach = Some(Attach::PortFile(value));
                    }
                    "--readonly" => readonly = true,
                    other => return Err(format!("unexpected argument {other}")),
                }
            }
            let attach = attach.ok_or("mcp needs --attach or --port-file")?;
            Ok(Command::Mcp { attach, readonly })
        }
        "cds" => {
            let usage = "usage: xbox cds check|compile <file | -> [--json] [--labels <dir>]";
            let compile = match args.next().as_deref() {
                Some("check") => false,
                Some("compile") => true,
                _ => return Err(usage.into()),
            };
            let (mut path, mut json, mut labels) = (None, false, None);
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--json" => json = true,
                    "--labels" => labels = Some(args.next().ok_or("--labels needs a folder")?),
                    flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
                    _ if path.is_some() => return Err(format!("unexpected argument {arg}")),
                    _ => path = Some(arg),
                }
            }
            let path = path.ok_or(usage)?;
            Ok(Command::Cds { compile, path, json, labels })
        }
        "bench" => {
            let mut millions = 100;
            let mut jit = false;
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--jit" => jit = true,
                    "--millions" => {
                        let n = args.next().ok_or("--millions needs a number")?;
                        millions = n
                            .parse()
                            .ok()
                            .filter(|&n| n > 0)
                            .ok_or(format!("bad instruction count {n}"))?;
                    }
                    _ => return Err(format!("unexpected argument {arg}")),
                }
            }
            Ok(Command::Bench { millions, jit })
        }
        other => Err(format!("unknown command {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::{Attach, Command, parse};

    fn parse_str(s: &str) -> Result<Command, String> {
        parse(s.split_whitespace().map(String::from))
    }

    #[test]
    fn parses_mkiso() {
        assert_eq!(
            parse_str("mkiso games/halo halo.iso"),
            Ok(Command::Mkiso { folder: "games/halo".into(), out: "halo.iso".into() })
        );
        assert!(parse_str("mkiso games/halo").is_err());
        assert!(parse_str("mkiso a b c").is_err());
        assert!(parse_str("mkiso a b --force").is_err());
    }

    #[test]
    fn parses_info() {
        assert_eq!(
            parse_str("info game.iso --files"),
            Ok(Command::Info { path: "game.iso".into(), files: true })
        );
        assert_eq!(
            parse_str("info default.xbe"),
            Ok(Command::Info { path: "default.xbe".into(), files: false })
        );
    }

    #[test]
    fn info_needs_one_path() {
        assert!(parse_str("info").is_err());
        assert!(parse_str("info a.xbe b.xbe").is_err());
        assert!(parse_str("info a.xbe --verbose").is_err());
    }

    #[test]
    fn parses_disasm() {
        let Ok(Command::Disasm(o)) = parse_str("disasm a.bin --base 0x1000 --count 5 --16") else {
            panic!("not parsed");
        };
        assert_eq!((o.path.as_str(), o.base, o.count, o.code16), ("a.bin", 0x1000, Some(5), true));
        assert!(parse_str("disasm").is_err());
        assert!(parse_str("disasm a.bin --base zz").is_err());
    }

    #[test]
    fn parses_run() {
        let Ok(Command::Run(o)) = parse_str("run --flash f.bin --mcpx m.bin --ms 5") else {
            panic!("not parsed");
        };
        assert_eq!(
            (o.flash.as_str(), o.mcpx.as_deref(), o.ram, o.ms, o.window),
            ("f.bin", Some("m.bin"), 64, Some(5), false)
        );
        assert!(parse_str("run").is_err());
        assert!(parse_str("run --flash f.bin --ram 32").is_err());
        let Ok(Command::Run(o)) = parse_str("run --flash f.bin --window --debug-server 0") else {
            panic!("not parsed");
        };
        assert!(o.window && o.debug_server.is_some() && o.ms.is_none());
        assert!(parse_str("run --flash f.bin --debug-server 0 --ms 5").is_err());
    }

    #[test]
    fn parses_the_debug_server() {
        let Ok(Command::Run(o)) =
            parse_str("run --flash f.bin --debug-server 9000 --port-file p.json --paused")
        else {
            panic!("not parsed");
        };
        assert_eq!(o.debug_server, Some(([127, 0, 0, 1], 9000).into()));
        assert_eq!((o.port_file.as_deref(), o.paused), (Some("p.json"), true));
        let Ok(Command::Run(o)) = parse_str("run --flash f.bin --debug-server 0.0.0.0:1") else {
            panic!("not parsed");
        };
        assert_eq!(o.debug_server, Some(([0, 0, 0, 0], 1).into()));
        assert!(parse_str("run --flash f.bin --debug-server nope").is_err());
        assert!(parse_str("run --flash f.bin --paused").is_err(), "needs --debug-server");
    }

    #[test]
    fn the_jit_is_on_for_debugging_unless_refused() {
        let jit = |s: &str| match parse_str(s) {
            Ok(Command::Run(o)) => o.jit,
            other => panic!("{other:?}"),
        };
        assert!(!jit("run --flash f.bin"));
        assert!(jit("run --flash f.bin --jit"));
        assert!(jit("run --flash f.bin --debug-server 0"));
        assert!(!jit("run --flash f.bin --debug-server 0 --no-jit"));
    }

    #[test]
    fn parses_save_states() {
        let Ok(Command::Run(o)) =
            parse_str("run --flash f.bin --load-state a.xst --save-state b.xst --ms 50")
        else {
            panic!("not parsed");
        };
        assert_eq!(
            (o.load_state.as_deref(), o.save_state.as_deref()),
            (Some("a.xst"), Some("b.xst"))
        );
        let Ok(Command::Run(o)) =
            parse_str("run --flash f.bin --load-state a.xst --debug-server 0")
        else {
            panic!("a debug session can start from a state");
        };
        assert_eq!(o.load_state.as_deref(), Some("a.xst"));
        assert!(
            parse_str("run --flash f.bin --save-state b.xst --debug-server 0").is_err(),
            "a debug session saves through its State service"
        );
    }

    #[test]
    fn parses_bench() {
        assert_eq!(parse_str("bench"), Ok(Command::Bench { millions: 100, jit: false }));
        assert_eq!(
            parse_str("mcp --attach 7000 --readonly"),
            Ok(Command::Mcp {
                attach: Attach::Address(([127, 0, 0, 1], 7000).into()),
                readonly: true
            })
        );
        assert_eq!(
            parse_str("mcp --port-file p.json"),
            Ok(Command::Mcp { attach: Attach::PortFile("p.json".into()), readonly: false })
        );
        assert!(parse_str("mcp").is_err());
        assert_eq!(
            parse_str("cds compile - --json --labels l"),
            Ok(Command::Cds {
                compile: true,
                path: "-".into(),
                json: true,
                labels: Some("l".into())
            })
        );
        assert!(parse_str("cds build x.cds").is_err());
        assert_eq!(
            parse_str("bench --millions 5 --jit"),
            Ok(Command::Bench { millions: 5, jit: true })
        );
        assert!(parse_str("bench --millions 0").is_err());
        assert!(parse_str("bench --millions").is_err());
    }

    #[test]
    fn no_arguments_prints_help() {
        assert_eq!(parse_str(""), Ok(Command::Help));
    }
}
