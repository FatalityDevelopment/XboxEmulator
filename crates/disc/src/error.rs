//! Why a disc image could not be read.

use std::{fmt, io};

/// Why a disc image could not be read.
#[derive(Debug)]
pub enum DiscError {
    /// Reading the image failed (or it ended early).
    Io(io::Error),
    /// No XDVDFS volume descriptor at any known partition offset.
    NoVolume,
    /// A directory is malformed: an entry runs past its table, a child
    /// offset points outside it or at padding, or the tree loops.
    BadDirectory {
        /// The directory's path (`/` for the root).
        path: String,
    },
    /// Directories are nested deeper than any real disc.
    TooDeep,
}

impl fmt::Display for DiscError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "reading the image: {e}"),
            Self::NoVolume => f.write_str("no XDVDFS volume (not an Xbox disc image)"),
            Self::BadDirectory { path } => write!(f, "directory {path} is malformed"),
            Self::TooDeep => f.write_str("directories are nested too deep"),
        }
    }
}

impl std::error::Error for DiscError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for DiscError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
