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
}

/// The usage text.
pub(crate) const USAGE: &str = "\
usage:
  xbox info <default.xbe | game.iso> [--files]
                    print an XBE's headers, or a disc image's volume (with
                    --files, every file) and its default.xbe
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
        other => Err(format!("unknown command {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::{Command, parse};

    fn parse_str(s: &str) -> Result<Command, String> {
        parse(s.split_whitespace().map(String::from))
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
    fn no_arguments_prints_help() {
        assert_eq!(parse_str(""), Ok(Command::Help));
    }
}
