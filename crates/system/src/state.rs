//! Save states: the whole console at an instruction boundary.
//!
//! [`Xbox::save_state`] encodes every component (see [`xbox_state`] for
//! what a state holds and what stays with the host); [`Xbox::load_state`]
//! puts it back into a console, which then runs on exactly as the saved
//! one would have. The host's parts stay as they are in the console loaded
//! into: the flash and MCPX images, the hard disk and DVD files, caches and
//! debugger state. The hard disk's writes kept apart from its file (a qcow2
//! image's) are in the state; a raw image opened writable takes its writes
//! straight to the file, and a loaded state cannot take them back.
//!
//! The format is a header (magic, version) followed by one named section
//! per component, so a state from another build fails with the name of the
//! part that no longer matches. A state saved with one flash or MCPX image
//! does not load with another: the code in RAM came from them.
//!
//! The design follows Ps2Emulator's `ps2-state`.

use xbox_state::{Error, Reader, State, Writer};

use crate::Xbox;

/// Identifies a save state file.
pub const MAGIC: &[u8; 8] = b"XBOXSTAT";
/// Format version, raised whenever a component's state changes shape.
pub const VERSION: u32 = 2;

/// A save state that cannot be loaded; the console is left as it was.
pub type StateError = Error;

/// 64-bit FNV-1a, identifying the firmware a state was saved with.
fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

impl Xbox {
    /// Encodes the whole console (with every draw the NV2A's renderer
    /// still held brought back to RAM first).
    #[must_use]
    pub fn save_state(&mut self) -> Vec<u8> {
        self.machine.settle_all();
        let mut w = Writer::new();
        w.bytes(MAGIC);
        VERSION.save(&mut w);
        w.section("console", |w| {
            self.firmware_fingerprints().save(w);
            (self.timer_seen, self.powered_off, self.next_vblank).save(w);
            (self.next_apu_frame, self.frames).save(w);
        });
        w.section("cpu", |w| self.cpu.save(w));
        self.machine.save_state(&mut w);
        w.into_bytes()
    }

    /// Replaces the console with a state from [`Xbox::save_state`]. On
    /// error nothing changes.
    ///
    /// # Errors
    ///
    /// Not a save state, another version, other firmware, or a state that
    /// does not fit this console (RAM size, drives) or is corrupt.
    pub fn load_state(&mut self, bytes: &[u8]) -> Result<(), StateError> {
        let body = state_body(bytes)?;
        // Held draws land before RAM is replaced, not after.
        self.machine.settle_all();
        // The firmware first: nothing loads with other images.
        Reader::new(body).section("console", |r| {
            let mut saved = (0u64, None::<u64>);
            saved.load(r)?;
            if saved != self.firmware_fingerprints() {
                return Err(Error::invalid("the state was saved with another flash or MCPX image"));
            }
            r.bytes(r.remaining())?;
            Ok(())
        })?;
        // Anything else wrong shows part way: what was there is put back.
        let backup = self.save_state();
        if let Err(error) = self.load_body(body) {
            state_body(&backup)
                .and_then(|backup| self.load_body(backup))
                .expect("a state just saved loads");
            return Err(error);
        }
        Ok(())
    }

    fn firmware_fingerprints(&self) -> (u64, Option<u64>) {
        let (flash, mcpx) = self.machine.firmware();
        (fingerprint(flash), mcpx.map(fingerprint))
    }

    fn load_body(&mut self, body: &[u8]) -> Result<(), StateError> {
        let mut r = Reader::new(body);
        r.section("console", |r| {
            let mut firmware = (0u64, None::<u64>);
            firmware.load(r)?;
            let mut timing = (self.timer_seen, self.powered_off, self.next_vblank);
            timing.load(r)?;
            (self.timer_seen, self.powered_off, self.next_vblank) = timing;
            let mut frames = (self.next_apu_frame, self.frames);
            frames.load(r)?;
            (self.next_apu_frame, self.frames) = frames;
            Ok(())
        })?;
        r.section("cpu", |r| self.cpu.load(r))?;
        self.machine.load_state(&mut r)?;
        if r.remaining() != 0 {
            return Err(Error::invalid("data past the last part"));
        }
        Ok(())
    }
}

/// What follows the header of a state, if it is one this build reads.
fn state_body(bytes: &[u8]) -> Result<&[u8], StateError> {
    let mut r = Reader::new(bytes);
    if r.bytes(MAGIC.len()).ok() != Some(MAGIC.as_slice()) {
        return Err(Error::invalid("not an Xbox save state"));
    }
    let mut version = 0u32;
    version.load(&mut r)?;
    if version != VERSION {
        return Err(Error::invalid(format!(
            "a version {version} save state; this build reads version {VERSION}"
        )));
    }
    Ok(&bytes[MAGIC.len() + 4..])
}
