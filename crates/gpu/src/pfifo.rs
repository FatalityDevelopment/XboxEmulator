//! PFIFO: the DMA pusher that reads command words from a push buffer in
//! RAM, and the puller that hands each method to the object bound to its
//! subchannel.
//!
//! A push buffer is reached through a DMA object (CACHE1_DMA_INSTANCE):
//! GET and PUT are offsets into it. Command words:
//!
//! | Word | Meaning |
//! |---|---|
//! | `000c cccc cccc ccss s mmm mmmm mmmm mm00` | `c` parameters to method `m` on subchannel `s`, method incrementing |
//! | `010c ...` | the same, method not incrementing |
//! | `001a aaaa ... aa00` | jump to `a` (old style) |
//! | `aaaa ... aa01` | jump to `a` |
//! | `aaaa ... aa10` | call `a` (one level) |
//! | `0x0002_0000` | return from the call |
//!
//! The pusher runs synchronously when PUT is written, until GET reaches it
//! (bounded, so a looping buffer cannot hang the emulator). Method 0 binds
//! an object found by its handle in RAMHT; methods 0x180–0x1FC carry
//! object handles, which the puller turns into instance addresses.
//!
//! RAMHT's hash, the object and DMA layouts follow xemu's `nv2a/pfifo.c`
//! as I understand the NV2A; check them there when a driver disagrees.
//!
//! Reference: envytools "PFIFO", "DMA objects", "RAMHT"; xboxdevwiki
//! "NV2A/PFIFO".

/// Register offsets.
pub(crate) mod reg {
    pub(crate) const RAMHT: u32 = 0x00_2210;
    /// The runout FIFO's status: bit 4 while it is empty.
    pub(crate) const RUNOUT_STATUS: u32 = 0x00_2400;
    pub(crate) const CACHE1_PUSH0: u32 = 0x00_3200;
    pub(crate) const CACHE1_PUSH1: u32 = 0x00_3204;
    /// CACHE1's status: bit 4 while it is empty.
    pub(crate) const CACHE1_STATUS: u32 = 0x00_3214;
    pub(crate) const CACHE1_DMA_PUSH: u32 = 0x00_3220;
    pub(crate) const CACHE1_DMA_INSTANCE: u32 = 0x00_322C;
    pub(crate) const CACHE1_DMA_PUT: u32 = 0x00_3240;
    pub(crate) const CACHE1_DMA_GET: u32 = 0x00_3244;
    pub(crate) const CACHE1_REF: u32 = 0x00_3248;
    pub(crate) const CACHE1_DMA_SUBROUTINE: u32 = 0x00_324C;
    /// The USER window: channel 0's PUT, GET and REF.
    pub(crate) const USER_PUT: u32 = 0x80_0040;
    pub(crate) const USER_GET: u32 = 0x80_0044;
    pub(crate) const USER_REF: u32 = 0x80_0048;
}

/// The most command words one PUT write runs.
const BUDGET: u32 = 1 << 20;

/// What the pusher hands PGRAPH.
pub(crate) enum Delivery<'a> {
    /// One method.
    One(Method),
    /// Parameters of Kelvin's ARRAY_ELEMENT16, in order.
    Elements16(&'a [u32]),
}

/// Kelvin's ARRAY_ELEMENT16 method: two vertex indices.
const ARRAY_ELEMENT16: u32 = 0x1800;

/// The most ARRAY_ELEMENT16 parameters handed over at once (the most a
/// method header can carry is 2047).
const ELEMENTS: usize = 256;

/// A DMA object: a window of memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DmaObject {
    /// Its class (0x02, 0x03, 0x3D: in memory).
    pub class: u32,
    /// The physical address of byte 0.
    pub base: u32,
    /// The last valid offset.
    pub limit: u32,
}

/// Reads a dword of PRAMIN, the NV2A's own instance memory.
pub(crate) fn ramin(pramin: &[u8], addr: u32) -> u32 {
    let at = addr as usize;
    pramin.get(at..at + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// The DMA object at PRAMIN address `instance` (in the NV2A's instance
/// memory, see [`crate::Nv2a`]).
#[must_use]
pub fn dma_object(pramin: &[u8], instance: u32) -> DmaObject {
    let w0 = ramin(pramin, instance);
    let limit = ramin(pramin, instance + 4);
    let frame = ramin(pramin, instance + 8);
    DmaObject { class: w0 & 0xFFF, base: (frame & 0xFFFF_F000) | (w0 >> 20), limit }
}

/// A method the puller delivered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Method {
    /// The subchannel.
    pub subchannel: u8,
    /// The class of the object bound there (0 if none).
    pub class: u32,
    /// The method (byte offset).
    pub method: u32,
    /// The parameter.
    pub param: u32,
}

/// PFIFO's state for channel 0, the only one the Xbox uses.
#[derive(Debug, Clone, Default)]
pub(crate) struct Pfifo {
    pub(crate) ramht: u32,
    pub(crate) push0: u32,
    pub(crate) push1: u32,
    pub(crate) dma_push: u32,
    pub(crate) dma_instance: u32,
    pub(crate) put: u32,
    pub(crate) get: u32,
    pub(crate) reference: u32,
    pub(crate) subroutine: Option<u32>,
    /// Subchannel → (handle, class, instance).
    pub(crate) bound: [(u32, u32, u32); 8],
    /// The method run in progress: (subchannel, method, words left,
    /// incrementing). Kept here so a stall between its words loses nothing.
    pub(crate) run: Option<(u8, u32, u32, bool)>,
}

impl Pfifo {
    /// RAMHT's PRAMIN address and size in bytes.
    fn ramht_area(&self) -> (u32, u32) {
        let base = ((self.ramht >> 4) & 0x1F) << 12;
        let size = 0x1000 << ((self.ramht >> 16) & 3);
        (base, size)
    }

    /// The RAMHT hash of a handle on channel 0.
    fn hash(&self, handle: u32) -> u32 {
        let (_, size) = self.ramht_area();
        // Entries are 8 bytes; the hash has log2(entries) bits.
        let bits = (size / 8).trailing_zeros();
        let mut h = 0;
        let mut v = handle;
        while v != 0 {
            h ^= v & ((1 << bits) - 1);
            v >>= bits;
        }
        h
    }

    /// Looks a handle up in RAMHT: the object's PRAMIN instance address.
    pub(crate) fn lookup(&self, pramin: &[u8], handle: u32) -> Option<u32> {
        let (base, size) = self.ramht_area();
        let entries = size / 8;
        let start = self.hash(handle);
        // Collisions probe the following entries.
        (0..entries).map(|i| (start + i) % entries).find_map(|slot| {
            let at = base + slot * 8;
            let (h, context) = (ramin(pramin, at), ramin(pramin, at + 4));
            (h == handle && context & 0x8000_0000 != 0).then_some((context & 0xFFFF) << 4)
        })
    }

    /// Whether the pusher may run.
    fn enabled(&self) -> bool {
        self.push0 & 1 != 0 && self.dma_push & 1 != 0
    }

    /// Runs the push buffer from GET to PUT, delivering methods, until
    /// `deliver` asks to stop (PGRAPH stalled: a trap, a flip): GET then
    /// points after the method that stalled it. Runs of Kelvin's
    /// ARRAY_ELEMENT16 (most of a game's methods) are delivered whole, up
    /// to [`ELEMENTS`] parameters at a time; they never stall.
    pub(crate) fn run(
        &mut self,
        ram: &mut [u8],
        pramin: &[u8],
        mut deliver: impl FnMut(&mut Self, &mut [u8], Delivery<'_>) -> bool,
    ) {
        if !self.enabled() {
            return;
        }
        let dma = dma_object(pramin, self.dma_instance);
        let mut budget = BUDGET;
        while self.get != self.put && budget > 0 {
            budget -= 1;
            if self.get > dma.limit {
                break;
            }
            let at = dma.base.wrapping_add(self.get) as usize;
            if let Some((sub, ARRAY_ELEMENT16, left, false)) = self.run
                && self.bound[usize::from(sub)].1 == crate::KELVIN
                && self.put > self.get
            {
                // As many as the run, the buffer, the DMA limit and the
                // budget allow.
                let n = (left as usize)
                    .min(((self.put - self.get) / 4) as usize)
                    .min(((dma.limit - self.get) / 4 + 1) as usize)
                    .min(budget as usize + 1)
                    .min(ELEMENTS);
                if let Some(bytes) = ram.get(at..at + 4 * n) {
                    let mut words = [0u32; ELEMENTS];
                    for (w, b) in words.iter_mut().zip(bytes.chunks_exact(4)) {
                        *w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                    self.get = self.get.wrapping_add(4 * n as u32);
                    budget -= n as u32 - 1;
                    self.run =
                        (left as usize > n).then(|| (sub, ARRAY_ELEMENT16, left - n as u32, false));
                    deliver(self, ram, Delivery::Elements16(&words[..n]));
                    continue;
                }
            }
            let Some(b) = ram.get(at..at + 4) else { break };
            let word = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            self.get = self.get.wrapping_add(4);
            if let Some((sub, method, left, inc)) = self.run {
                self.run =
                    (left > 1).then(|| (sub, if inc { method + 4 } else { method }, left - 1, inc));
                let class = self.bound[usize::from(sub)].1;
                let m = Method { subchannel: sub, class, method, param: word };
                if deliver(self, ram, Delivery::One(m)) {
                    return;
                }
                continue;
            }
            if word & 0xE000_0003 == 0x2000_0000 {
                self.get = word & 0x1FFF_FFFC;
            } else if word & 3 == 1 {
                self.get = word & !3;
            } else if word & 3 == 2 {
                self.subroutine = Some(self.get);
                self.get = word & !3;
            } else if word == 0x0002_0000 {
                if let Some(ret) = self.subroutine.take() {
                    self.get = ret;
                }
            } else if word & 0xA000_0003 == 0 {
                let count = (word >> 18) & 0x7FF;
                let sub = ((word >> 13) & 7) as u8;
                let method = word & 0x1FFC;
                let inc = word & 0x4000_0000 == 0;
                if count > 0 {
                    self.run = Some((sub, method, count, inc));
                }
            }
            // Anything else is not a valid command: skipped.
        }
    }
}

xbox_state::fields!(DmaObject { class, base, limit });
xbox_state::fields!(Pfifo {
    ramht,
    push0,
    push1,
    dma_push,
    dma_instance,
    put,
    get,
    reference,
    subroutine,
    bound,
    run,
});

#[cfg(test)]
mod tests {
    use super::{Delivery, ELEMENTS, Pfifo};

    /// What a run delivered: single methods, and ARRAY_ELEMENT16 batches.
    #[derive(Debug, PartialEq)]
    enum Got {
        One(u32, u32),
        Batch(Vec<u32>),
    }

    /// A pusher with a DMA object at PRAMIN 0 covering RAM from 0, Kelvin
    /// bound on subchannel 0, and `words` in the push buffer at 0.
    fn setup(words: &[u32]) -> (Pfifo, Vec<u8>, Vec<u8>) {
        let mut pramin = vec![0u8; 0x100];
        pramin[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // limit
        let mut ram = vec![0u8; 0x1_0000];
        for (i, w) in words.iter().enumerate() {
            ram[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut fifo = Pfifo { push0: 1, dma_push: 1, ..Pfifo::default() };
        fifo.bound[0] = (0x1234, crate::KELVIN, 0);
        fifo.put = 4 * words.len() as u32;
        (fifo, ram, pramin)
    }

    fn run(fifo: &mut Pfifo, ram: &mut [u8], pramin: &[u8]) -> Vec<Got> {
        let mut got = Vec::new();
        fifo.run(ram, pramin, |_, _, d| {
            got.push(match d {
                Delivery::One(m) => Got::One(m.method, m.param),
                Delivery::Elements16(w) => Got::Batch(w.to_vec()),
            });
            false
        });
        got
    }

    /// A non-incrementing ARRAY_ELEMENT16 header for `count` parameters.
    fn elements16(count: u32) -> u32 {
        0x4000_0000 | count << 18 | 0x1800
    }

    #[test]
    fn array_element16_runs_are_delivered_whole_and_in_order() {
        let n = ELEMENTS as u32 + 3;
        let mut words = vec![elements16(n)];
        words.extend(1..=n);
        words.extend([1 << 18 | 0x17FC, 0]); // BEGIN_END(0)
        let (mut fifo, mut ram, pramin) = setup(&words);
        let got = run(&mut fifo, &mut ram, &pramin);
        let expected = vec![
            Got::Batch((1..=ELEMENTS as u32).collect()),
            Got::Batch((ELEMENTS as u32 + 1..=n).collect()),
            Got::One(0x17FC, 0),
        ];
        assert_eq!(got, expected);
        assert_eq!(fifo.get, fifo.put);
    }

    #[test]
    fn a_run_cut_by_put_goes_on_when_put_moves() {
        let mut words = vec![elements16(4)];
        words.extend([1, 2, 3, 4]);
        let (mut fifo, mut ram, pramin) = setup(&words);
        fifo.put = 4 * 3; // the header and two parameters so far
        assert_eq!(run(&mut fifo, &mut ram, &pramin), [Got::Batch(vec![1, 2])]);
        fifo.put = 4 * 5;
        assert_eq!(run(&mut fifo, &mut ram, &pramin), [Got::Batch(vec![3, 4])]);
        assert_eq!(fifo.run, None, "the run is over");
    }

    #[test]
    fn other_classes_get_array_element16_one_at_a_time() {
        let (mut fifo, mut ram, pramin) = setup(&[elements16(2), 7, 8]);
        fifo.bound[0].1 = 0x62;
        let got = run(&mut fifo, &mut ram, &pramin);
        assert_eq!(got, [Got::One(0x1800, 7), Got::One(0x1800, 8)]);
    }
}
