//! The cheat engine: raw codes run once a frame on the CPU's linear
//! addresses, as a cheat device's handler runs them at each vertical
//! blank.
//!
//! The format (`xbox-raw`) is CodeBreaker's raw layout, one code per line
//! `TAAAAAAA VVVVVVVV` (T the type, A a 28-bit linear address: games keep
//! their data below 0x1000_0000), so Code Designer's patches read the
//! same on every console:
//!
//! - `0`/`1`/`2`: write the low 8/16/32 bits of V at A.
//! - `3`: increment or decrement at the address on the next half:
//!   `300000vv 0aaaaaaa` adds vv to a byte, `301000vv` subtracts; `3020vvvv`
//!   / `3030vvvv` do 16 bits; `30400000` / `30500000` 32 bits, by the
//!   word on the line after.
//! - `4`: slide: `4aaaaaaa nnnnssss` then `vvvvvvvv iiiiiiii` writes n
//!   words, the address stepping by s words and the value by i.
//! - `5`: copy: `5aaaaaaa nnnnnnnn` then `0bbbbbbb 00000000` copies n
//!   bytes from A to B.
//! - `6`: pointer write: `6aaaaaaa vvvvvvvv` then `000tnnnn iiiiiiii`: read
//!   the pointer at A, add i, and write V there (t: 0 8-bit, 1 16-bit,
//!   2 32-bit); n > 1 levels read further pointers, their offsets on the
//!   lines after (two to a line). Or as steps, when the second line's top byte
//!   is not 0: `6aaaaaaa nnnnnnnn` then n + 1 words, each a command:
//!   `0600oooo` reads the next pointer o words on; `0100oooo`, `0200oooo` and
//!   `0300oooo` write the word after them, 8, 16 or 32 bits, o bytes, halves
//!   or words on. The last one's value ends the code, padded to a full line.
//! - `7`: bitwise: `7aaaaaaa 00t0vvvv`: OR (t 0: 8-bit, 1: 16-bit), AND
//!   (2, 3) or XOR (4, 5) the value in.
//! - `D`: `Daaaaaaa 00c0vvvv`: run the rest of the cheat only if the 16
//!   bits at A compare to v by c (0 equal, 1 not equal, 2 less,
//!   3 greater, 4 none of v's bits set, 5 all set, 6 not all set, 7 any).
//! - `E`: `Ennnvvvv caaaaaaa`: the same over the next n lines, 16 bits (c's
//!   top bit 0) or 8 bits (`Ennn00vv` with c's top bit 1) at A, c's
//!   comparison as `D`'s.
//! - `C`: `Cnnn0000 0000mmmm`: run the next n lines only on frames whose
//!   count has none of m's bits set (m = N - 1 runs them every Nth frame).
//!
//! Lines that are not two 8-digit hex words (titles, notes, blank lines) are
//! skipped, and end a cheat; `//` comments do not.

use std::collections::BTreeMap;

use xbox_system::Xbox;

/// What cheats read and write: the CPU's linear addresses.
pub trait CheatBus {
    /// Reads `bytes` (1, 2 or 4) at `address`; `None` if unmapped.
    fn read(&mut self, bytes: u32, address: u32) -> Option<u32>;
    /// Writes the low `bytes` (1, 2 or 4) of `value` at `address`.
    fn write(&mut self, bytes: u32, address: u32, value: u32);
}

impl CheatBus for Xbox {
    fn read(&mut self, bytes: u32, address: u32) -> Option<u32> {
        let (data, holes) = crate::read(self, "x86", address.into(), bytes as usize)?;
        holes.is_empty().then(|| {
            let mut w = [0; 4];
            w[..data.len()].copy_from_slice(&data);
            u32::from_le_bytes(w)
        })
    }

    fn write(&mut self, bytes: u32, address: u32, value: u32) {
        crate::write(self, "x86", address.into(), &value.to_le_bytes()[..bytes as usize]);
    }
}

/// The formats the engine runs (`Describe.cheat_formats`).
pub const FORMATS: [&str; 1] = ["xbox-raw"];

/// Lines that could not be read, by line number (from 1).
pub type Errors = BTreeMap<u32, String>;

/// A code ready to run: its cheats, each its lines as (first word, second
/// word).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Code {
    cheats: Vec<Vec<(u32, u32)>>,
}

/// A line's two words, if it is a code line.
fn code_line(line: &str) -> Option<(u32, u32)> {
    let mut words = line.split_whitespace();
    let (a, b) = (words.next()?, words.next()?);
    let hex = |w: &str| (w.len() == 8).then(|| u32::from_str_radix(w, 16).ok()).flatten();
    Some((hex(a)?, hex(b)?))
}

/// Reads a code in `format` (one of [`FORMATS`]).
///
/// # Errors
///
/// The lines that are not codes of the format, by line number.
pub fn parse(format: &str, text: &str) -> Result<Code, Errors> {
    let mut errors = Errors::new();
    if !FORMATS.contains(&format) && !format.is_empty() {
        errors.insert(0, format!("unknown format {format:?} (xbox-raw)"));
        return Err(errors);
    }
    let mut cheats = vec![Vec::new()];
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.starts_with("//") {
            continue;
        }
        // Anything else is a title, a note or a blank line.
        if let Some((a, b)) = code_line(line) {
            let kind = a >> 28;
            if matches!(kind, 0x8..=0xB | 0xF) {
                errors.insert(i as u32 + 1, format!("no code type {kind:X}"));
            }
            cheats.last_mut().expect("never empty").push((a, b));
        } else if cheats.last().is_some_and(|c| !c.is_empty()) {
            cheats.push(Vec::new());
        }
    }
    if errors.is_empty() { Ok(Code { cheats }) } else { Err(errors) }
}

/// Whether `now` compares to `v` by `c` (`D` and `E` codes).
fn holds(c: u32, now: u32, v: u32) -> bool {
    match c & 7 {
        0 => now == v,
        1 => now != v,
        2 => now < v,
        3 => now > v,
        4 => now & v == 0,
        5 => now & v == v,
        6 => now & v != v,
        _ => now & v != 0,
    }
}

impl Code {
    /// Runs the code once, in frame `frame` (for `C` codes).
    pub fn run(&self, bus: &mut impl CheatBus, frame: u64) {
        for lines in &self.cheats {
            Self::run_cheat(lines, bus, frame);
        }
    }

    fn run_cheat(lines: &[(u32, u32)], bus: &mut impl CheatBus, frame: u64) {
        let mut i = 0;
        while i < lines.len() {
            let (a, v) = lines[i];
            let addr = a & 0x0FFF_FFFF;
            let here = i;
            let next = |k: usize| lines.get(here + k).copied().unwrap_or_default();
            i += 1;
            match a >> 28 {
                0x0 => bus.write(1, addr, v),
                0x1 => bus.write(2, addr, v),
                0x2 => bus.write(4, addr, v),
                0x3 => {
                    let op = (a >> 20) & 0xF;
                    let target = v & 0x0FFF_FFFF;
                    let (bytes, by) = match op {
                        0 | 1 => (1, a & 0xFF),
                        2 | 3 => (2, a & 0xFFFF),
                        _ => {
                            i += 1;
                            (4, next(1).0)
                        }
                    };
                    if let Some(old) = bus.read(bytes, target) {
                        let new =
                            if op % 2 == 0 { old.wrapping_add(by) } else { old.wrapping_sub(by) };
                        bus.write(bytes, target, new);
                    }
                }
                0x4 => {
                    let (value, inc) = next(1);
                    i += 1;
                    let (count, step) = (v >> 16, v & 0xFFFF);
                    let (mut at, mut value) = (addr, value);
                    for _ in 0..count.min(0x10000) {
                        bus.write(4, at, value);
                        at = at.wrapping_add(step * 4);
                        value = value.wrapping_add(inc);
                    }
                }
                0x5 => {
                    let to = next(1).0 & 0x0FFF_FFFF;
                    i += 1;
                    for k in 0..v.min(1 << 20) {
                        if let Some(b) = bus.read(1, addr + k) {
                            bus.write(1, to + k, b);
                        }
                    }
                }
                0x6 if next(1).0 >> 24 != 0 => {
                    // Steps, a word each; the last one's value follows it.
                    let word = |k: usize| if k % 2 == 0 { next(k / 2).0 } else { next(k / 2).1 };
                    let mut pointer = bus.read(4, addr).unwrap_or(0);
                    let mut at = 2;
                    for _ in 0..=v {
                        let (command, value) = (word(at), word(at + 1));
                        let offset = i32::from(command as u16 as i16) as u32;
                        let (bytes, offset) = match command >> 24 {
                            0x06 => (0, offset.wrapping_mul(4)),
                            0x01 => (1, offset),
                            0x02 => (2, offset.wrapping_mul(2)),
                            0x03 => (4, offset.wrapping_mul(4)),
                            // Not a step: the rest of the cheat cannot be read.
                            _ => return,
                        };
                        // A null or unmapped pointer is followed no further.
                        if pointer != 0 {
                            pointer = pointer.wrapping_add(offset);
                            if bytes == 0 {
                                pointer = bus.read(4, pointer).unwrap_or(0);
                            } else {
                                bus.write(bytes, pointer, value);
                            }
                        }
                        at += 1;
                    }
                    i = here + at / 2 + 1;
                }
                0x6 => {
                    let (spec, first_offset) = next(1);
                    i += 1;
                    let bytes = match (spec >> 16) & 0xF {
                        0 => 1,
                        1 => 2,
                        _ => 4,
                    };
                    let levels = (spec & 0xFFFF).max(1) as usize;
                    // Offsets after the first, two to a line.
                    let mut offsets = vec![first_offset];
                    let more = levels - 1;
                    for k in 0..more.div_ceil(2) {
                        let (x, y) = next(2 + k);
                        offsets.push(x);
                        if offsets.len() < levels {
                            offsets.push(y);
                        }
                    }
                    i += more.div_ceil(2);
                    let mut at = addr;
                    let mut ok = true;
                    for offset in offsets {
                        match bus.read(4, at) {
                            Some(p) if p != 0 => at = p.wrapping_add(offset),
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        bus.write(bytes, at, v);
                    }
                }
                0x7 => {
                    let op = (v >> 20) & 0xF;
                    let bytes = if op % 2 == 0 { 1 } else { 2 };
                    let value = v & if bytes == 1 { 0xFF } else { 0xFFFF };
                    if let Some(old) = bus.read(bytes, addr) {
                        let new = match op / 2 {
                            0 => old | value,
                            1 => old & value,
                            _ => old ^ value,
                        };
                        bus.write(bytes, addr, new);
                    }
                }
                0xC => {
                    let count = ((a >> 16) & 0xFFF) as usize;
                    if frame & u64::from(v & 0xFFFF) != 0 {
                        i += count;
                    }
                }
                0xD => {
                    let now = bus.read(2, addr).unwrap_or(0);
                    if !holds(v >> 20, now, v & 0xFFFF) {
                        return;
                    }
                }
                0xE => {
                    let count = ((a >> 16) & 0xFFF) as usize;
                    let at = v & 0x0FFF_FFFF;
                    let eight = v >> 31 != 0;
                    let c = (v >> 28) & 7;
                    let (now, value) = if eight {
                        (bus.read(1, at).unwrap_or(0), a & 0xFF)
                    } else {
                        (bus.read(2, at).unwrap_or(0), a & 0xFFFF)
                    };
                    if !holds(c, now, value) {
                        i += count;
                    }
                }
                _ => {}
            }
        }
    }
}

/// A cheat as clients see it.
#[derive(Clone, Debug)]
pub struct Cheat {
    /// Its id (its name unless the client gave one).
    pub id: String,
    /// Its name.
    pub name: String,
    /// Its format (one of [`FORMATS`]).
    pub format: String,
    /// The code as the client sent it.
    pub text: String,
    /// Whether it runs.
    pub enabled: bool,
    code: Code,
}

/// The cheats on a console, run each frame.
#[derive(Clone, Debug, Default)]
pub struct Cheats {
    list: Vec<Cheat>,
}

impl Cheats {
    /// The cheats, in the order added.
    #[must_use]
    pub fn list(&self) -> &[Cheat] {
        &self.list
    }

    /// Adds a cheat, or replaces the one with its id (its name when `id`
    /// is empty).
    ///
    /// # Errors
    ///
    /// The lines that are not codes, by line number.
    pub fn add(
        &mut self,
        id: &str,
        name: &str,
        format: &str,
        text: &str,
        enabled: bool,
    ) -> Result<&Cheat, Errors> {
        let code = parse(format, text)?;
        let id = if id.is_empty() { name } else { id };
        let format = if format.is_empty() { FORMATS[0] } else { format };
        let cheat = Cheat {
            id: id.to_string(),
            name: name.to_string(),
            format: format.to_string(),
            text: text.to_string(),
            enabled,
            code,
        };
        let at = match self.list.iter().position(|c| c.id == cheat.id) {
            Some(at) => {
                self.list[at] = cheat;
                at
            }
            None => {
                self.list.push(cheat);
                self.list.len() - 1
            }
        };
        Ok(&self.list[at])
    }

    /// Removes a cheat; false when there is none with `id`.
    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.list.len();
        self.list.retain(|c| c.id != id);
        self.list.len() != before
    }

    /// Turns a cheat on or off; false when there is none with `id`.
    pub fn set_enabled(&mut self, id: &str, enabled: bool) -> bool {
        match self.list.iter_mut().find(|c| c.id == id) {
            Some(cheat) => {
                cheat.enabled = enabled;
                true
            }
            None => false,
        }
    }

    /// Whether any cheat is on.
    #[must_use]
    pub fn any_enabled(&self) -> bool {
        self.list.iter().any(|c| c.enabled)
    }

    /// Runs the enabled cheats (once a frame).
    pub fn run(&self, bus: &mut impl CheatBus, frame: u64) {
        for cheat in self.list.iter().filter(|c| c.enabled) {
            cheat.code.run(bus, frame);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 64 KiB of memory at 0.
    struct Ram(Vec<u8>);

    impl CheatBus for Ram {
        fn read(&mut self, bytes: u32, address: u32) -> Option<u32> {
            let at = address as usize;
            let b = self.0.get(at..at + bytes as usize)?;
            let mut w = [0; 4];
            w[..b.len()].copy_from_slice(b);
            Some(u32::from_le_bytes(w))
        }

        fn write(&mut self, bytes: u32, address: u32, value: u32) {
            let at = address as usize;
            if let Some(b) = self.0.get_mut(at..at + bytes as usize) {
                b.copy_from_slice(&value.to_le_bytes()[..bytes as usize]);
            }
        }
    }

    fn run(text: &str, ram: &mut Ram) {
        parse("xbox-raw", text).unwrap().run(ram, 0);
    }

    fn word(ram: &mut Ram, at: u32) -> u32 {
        ram.read(4, at).unwrap()
    }

    #[test]
    fn writes_and_titles() {
        let mut ram = Ram(vec![0; 0x10000]);
        run("Infinite ammo\n00000100 000000AB\n10000200 0000BEEF\n20000300 12345678", &mut ram);
        assert_eq!(ram.0[0x100], 0xAB);
        assert_eq!(word(&mut ram, 0x200), 0xBEEF);
        assert_eq!(word(&mut ram, 0x300), 0x1234_5678);
    }

    #[test]
    fn increments_slides_copies_and_bitwise() {
        let mut ram = Ram(vec![0; 0x10000]);
        ram.write(4, 0x100, 10);
        run("30200005 00000100\n30500000 00000100\n00000003 00000000", &mut ram);
        assert_eq!(word(&mut ram, 0x100), 12, "+5 then -3");
        run("40000400 00030002\n00000001 00000001", &mut ram);
        assert_eq!(
            [word(&mut ram, 0x400), word(&mut ram, 0x408), word(&mut ram, 0x410)],
            [1, 2, 3]
        );
        run("50000400 00000004\n00000800 00000000", &mut ram);
        assert_eq!(word(&mut ram, 0x800), 1);
        run("70000800 001000F0", &mut ram);
        assert_eq!(word(&mut ram, 0x800), 0xF1, "16-bit OR");
    }

    #[test]
    fn pointer_writes_follow_the_chain() {
        let mut ram = Ram(vec![0; 0x10000]);
        ram.write(4, 0x10, 0x100);
        ram.write(4, 0x108, 0x200);
        run("60000010 00000063\n00020002 00000008\n00000004 00000000", &mut ram);
        assert_eq!(word(&mut ram, 0x204), 0x63);
        // A null pointer writes nothing.
        run("60000020 00000063\n00020001 00000008", &mut ram);
        assert_eq!(word(&mut ram, 0x8), 0);
        // As steps: the write alone, then a pointer and a write.
        run("60000010 00000000\n03000004 00000065\n00000301 00000001", &mut ram);
        assert_eq!((word(&mut ram, 0x110), ram.0[0x301]), (0x65, 1));
        run("60000010 00000001\n06000002 02000004\n00000066 00000000\n00000302 00000001", &mut ram);
        assert_eq!((word(&mut ram, 0x208), ram.0[0x302]), (0x66, 1));
        run("60000020 00000000\n03000002 00000063", &mut ram);
        assert_eq!(word(&mut ram, 0x8), 0);
    }

    #[test]
    fn conditions_skip_lines() {
        let mut ram = Ram(vec![0; 0x10000]);
        ram.write(2, 0x50, 7);
        run("D0000050 00000007\n00000100 00000001\n00000101 00000001", &mut ram);
        assert_eq!((ram.0[0x100], ram.0[0x101]), (1, 1));
        run("D0000050 00000008\n00000102 00000001\n00000103 00000001", &mut ram);
        assert_eq!((ram.0[0x102], ram.0[0x103]), (0, 0), "the rest of the cheat skipped");
        run("D0000050 00000008\n00000108 00000001\n\n00000109 00000001", &mut ram);
        assert_eq!((ram.0[0x108], ram.0[0x109]), (0, 1), "the next cheat runs");
        run("E0020008 00000050\n00000104 00000001\n00000105 00000001\n00000106 00000001", &mut ram);
        assert_eq!((ram.0[0x104], ram.0[0x105], ram.0[0x106]), (0, 0, 1));
        run("E0010007 80000050\n00000107 00000001", &mut ram);
        assert_eq!(ram.0[0x107], 1, "8-bit equal");
    }

    #[test]
    fn cheats_replace_by_id_and_report_bad_lines() {
        let mut cheats = Cheats::default();
        cheats.add("", "a", "xbox-raw", "00000010 00000001", true).unwrap();
        cheats.add("", "a", "", "00000010 00000002", true).unwrap();
        assert_eq!(cheats.list().len(), 1);
        let mut ram = Ram(vec![0; 0x100]);
        cheats.run(&mut ram, 0);
        assert_eq!(ram.0[0x10], 2);
        let errors = cheats.add("", "b", "xbox-raw", "note\nF0000000 00000000", true).unwrap_err();
        assert_eq!(errors.keys().copied().collect::<Vec<_>>(), [2]);
        assert!(cheats.set_enabled("a", false));
        assert!(!cheats.any_enabled());
        assert!(cheats.remove("a"));
    }

    #[test]
    fn timers_run_every_nth_frame() {
        let code = parse("xbox-raw", "C0010000 00000003\n30000001 00000010").unwrap();
        let mut ram = Ram(vec![0; 0x100]);
        for frame in 0..8 {
            code.run(&mut ram, frame);
        }
        assert_eq!(ram.0[0x10], 2, "frames 0 and 4");
    }
}
