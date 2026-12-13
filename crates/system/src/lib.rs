//! The Xbox console: the Pentium III on a bus with the RAM, flash and MCPX
//! ROM, PCI configuration, the MCPX's 8259 PICs, 8254 PIT and CMOS, and
//! the run loop that keeps the devices on time.
//!
//! Booting is low-level, as on the hardware: the CPU starts at the reset
//! vector, in the MCPX ROM when one is given, otherwise at the top of the
//! flash image. The user's MCPX ROM and flash images are never part of
//! this repository; tests use images built in code.
//!
//! Reference: xboxdevwiki "Memory", "PCI", "Boot Process"; xemu
//! `hw/xbox/` for behaviour (read, never copied).

pub mod atapi;
pub mod disk;
mod gpu_thread;
#[cfg(windows)]
mod hv;
pub mod ide;
mod machine;
pub mod pci;
mod pic;
mod pit;
mod ram;
pub mod smbus;
mod state;
mod watch;
mod xbox;

pub use gpu_thread::GpuSlot;
pub use machine::{
    ACI_BASE, ACPI_TIMER_HZ, APERTURE_BASE, APU_BASE, FLASH_BASE, MCPX_BASE, MCPX_SIZE, Machine,
    NV2A_BASE, Unhandled,
};
pub use pic::Pic;
pub use pit::{PIT_HZ, Pit};
pub use state::{MAGIC as STATE_MAGIC, StateError, VERSION as STATE_VERSION};
pub use watch::{Hit as WatchHit, Watch};
pub use xbox::{CPU_HZ, FRAME_CYCLES, Xbox, irq};
pub use xbox_cpu as cpu;
pub use xbox_gpu as gpu;
pub use xbox_usb as usb;
