//! Xbox game disc images and their file system, XDVDFS.
//!
//! An Xbox game disc (XGD) has a small DVD-video partition at the start
//! and the game partition after it. Images come either as the whole disc
//! (redump images) or as the game partition alone ("XISO"). The game
//! partition is XDVDFS: 2048-byte sectors, a volume descriptor at sector
//! 32 (magic `MICROSOFT*XBOX*MEDIA` at both ends), and directories stored
//! as binary search trees of variable-length entries.
//!
//! Images are several gigabytes, so the disc is read through any
//! [`Read`](std::io::Read) + [`Seek`](std::io::Seek) source on demand,
//! never loaded whole. [`write_folder`] makes an XISO from a folder (a
//! game installed to a console's hard disk, say), streaming its files.
//!
//! Reference: xboxdevwiki "XDVDFS", "Xbox Game Disc".

mod disc;
mod entry;
mod error;
mod write;

pub use disc::{Disc, PARTITION_OFFSETS, SECTOR_SIZE, VOLUME_MAGIC, VOLUME_SECTOR};
pub use entry::{Entry, attributes};
pub use error::DiscError;
pub use write::{WriteError, Written, write_folder};
