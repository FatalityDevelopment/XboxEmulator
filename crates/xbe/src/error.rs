//! Why an XBE could not be read.

use std::fmt;

/// Why an XBE could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XbeError {
    /// The file ends inside the named structure.
    Truncated(&'static str),
    /// The file does not start with `XBEH`.
    BadMagic,
    /// A header pointer does not point inside the loaded headers.
    OutsideHeaders {
        /// What the pointer is for.
        what: &'static str,
        /// The virtual address it holds.
        address: u32,
    },
    /// A section's raw data lies outside the file.
    SectionOutsideFile {
        /// The section's index in the section table.
        index: usize,
    },
    /// No known key decodes the entry point and kernel thunk into the image.
    UnknownKind {
        /// The encoded entry point.
        entry: u32,
        /// The encoded kernel thunk address.
        thunk: u32,
    },
    /// The kernel thunk table is not inside a section's raw data, or has
    /// no terminating zero there.
    BadThunkTable,
}

impl fmt::Display for XbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated(what) => write!(f, "file ends inside the {what}"),
            Self::BadMagic => f.write_str("not an XBE (no XBEH magic)"),
            Self::OutsideHeaders { what, address } => {
                write!(f, "{what} address {address:#010x} is outside the headers")
            }
            Self::SectionOutsideFile { index } => {
                write!(f, "section {index}'s data lies outside the file")
            }
            Self::UnknownKind { entry, thunk } => write!(
                f,
                "no known key decodes entry {entry:#010x} and thunk {thunk:#010x} into the image"
            ),
            Self::BadThunkTable => f.write_str("kernel thunk table is unreadable or unterminated"),
        }
    }
}

impl std::error::Error for XbeError {}
