//! Xbox executables (`.xbe` files).
//!
//! An XBE is the Xbox's program format, loaded by the kernel at a fixed
//! base (`0x0001_0000`). It starts with an image header (magic `XBEH`, an
//! RSA signature, pointers to everything else), followed by the
//! certificate (title, region, version), the section headers, the XDK
//! library versions and string tables; the sections' raw data follows. All
//! pointers in the headers are virtual addresses: the headers themselves
//! are loaded at the base, so an address below `base + size_of_headers`
//! is a file offset plus the base.
//!
//! The entry point and the kernel thunk address are XORed with a key that
//! depends on the kind of build (retail, debug, Chihiro arcade); the kind
//! is found by checking which key puts both inside the image. The thunk
//! table lists the kernel exports the program imports, by ordinal.
//!
//! Reference: xboxdevwiki "Xbe".

mod certificate;
mod error;
mod header;
mod kernel;
mod library;
mod read;
mod section;
mod xbe;

pub use certificate::{Certificate, region};
pub use error::XbeError;
pub use header::{Kind, MAGIC, XBE_BASE};
pub use kernel::{export_name, is_data_export};
pub use library::LibraryVersion;
pub use section::{Section, flags};
pub use xbe::Xbe;
