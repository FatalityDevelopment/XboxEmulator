//! Host-side errors, and the internal fault type instructions return.

use std::fmt;

/// Why the CPU stopped: something the emulator cannot do (yet), or a
/// triple fault (which resets a real machine; the system decides).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuError {
    /// An instruction or mechanism the interpreter does not implement yet.
    Unimplemented {
        /// The address (CS-relative EIP) of the instruction.
        eip: u32,
        /// What is missing.
        what: &'static str,
    },
    /// An exception while delivering a double fault.
    TripleFault {
        /// The EIP of the instruction that started it.
        eip: u32,
    },
}

impl fmt::Display for CpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unimplemented { eip, what } => write!(f, "unimplemented at {eip:#010x}: {what}"),
            Self::TripleFault { eip } => write!(f, "triple fault at {eip:#010x}"),
        }
    }
}

impl std::error::Error for CpuError {}

/// Why an instruction stopped: a guest exception, or a host error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Fault {
    /// A guest exception with its vector and error code.
    Exception(u8, Option<u32>),
    /// Something the interpreter cannot do.
    Unimplemented(&'static str),
}

/// The result of anything that can fault.
pub(crate) type Result<T> = std::result::Result<T, Fault>;

/// `#GP` with an error code.
#[cold]
pub(crate) fn gp<T>(code: u32) -> Result<T> {
    Err(Fault::Exception(crate::vector::GP, Some(code)))
}

/// `#UD`.
#[cold]
pub(crate) fn ud<T>() -> Result<T> {
    Err(Fault::Exception(crate::vector::UD, None))
}

/// An exception with an error code.
#[cold]
pub(crate) fn fault<T>(vector: u8, code: u32) -> Result<T> {
    Err(Fault::Exception(vector, Some(code)))
}

/// An unimplemented feature.
#[cold]
pub(crate) fn unimplemented<T>(what: &'static str) -> Result<T> {
    Err(Fault::Unimplemented(what))
}
