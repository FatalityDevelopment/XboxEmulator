//! The console's RAM: page-aligned host memory on Windows, which the
//! hypervisor backend maps into its partition as is (the console's devices
//! and the guest then share it); a plain vector elsewhere.

use std::ops::{Deref, DerefMut};

/// RAM, zeroed at first.
pub(crate) struct Ram {
    #[cfg(windows)]
    memory: xbox_hv::GuestMemory,
    #[cfg(not(windows))]
    memory: Vec<u8>,
    len: usize,
}

impl Ram {
    /// `len` bytes.
    #[must_use]
    pub(crate) fn new(len: usize) -> Self {
        #[cfg(windows)]
        let memory = xbox_hv::GuestMemory::new(len);
        #[cfg(not(windows))]
        let memory = vec![0; len];
        Self { memory, len }
    }

    /// The host memory, for mapping into a partition.
    #[cfg(windows)]
    pub(crate) fn guest_memory(&self) -> &xbox_hv::GuestMemory {
        &self.memory
    }
}

impl Deref for Ram {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        #[cfg(windows)]
        let bytes = self.memory.as_slice();
        #[cfg(not(windows))]
        let bytes = self.memory.as_slice();
        &bytes[..self.len]
    }
}

impl DerefMut for Ram {
    fn deref_mut(&mut self) -> &mut [u8] {
        let len = self.len;
        #[cfg(windows)]
        let bytes = self.memory.as_mut_slice();
        #[cfg(not(windows))]
        let bytes = self.memory.as_mut_slice();
        &mut bytes[..len]
    }
}
