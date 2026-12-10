//! Save state encoding: the [`State`] trait every emulated component
//! implements, and the little-endian [`Writer`]/[`Reader`] it works with.
//!
//! A save state is the whole machine at an instruction boundary: CPU
//! registers, every memory, every device register and every transfer in
//! flight, so that loading it and running on gives exactly what running on
//! from the save would have. What is *not* in it belongs to the host: the
//! flash and MCPX ROM images, the disc and hard disk files, caches (the
//! TLB, decoded instructions) and debugger state. Loading leaves those as
//! they are in the machine it loads into.
//!
//! [`State::load`] works in place for that reason: a component loads the
//! fields it saved and keeps the rest. Components group their parts into
//! named [`Writer::section`]s, so a state from another build fails with the
//! name of the part that no longer matches instead of loading garbage.
//!
//! Most implementations are one line of the [`fields!`] macro, which lists
//! the fields saved in order; enums without data use [`unit_enum!`].

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::hash::Hash;

/// A state that cannot be loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    /// A value that cannot be what was saved (a corrupt or foreign state).
    pub fn invalid(what: impl fmt::Display) -> Self {
        Self(what.to_string())
    }

    /// The same error, naming the part it was found in.
    fn within(self, section: &str) -> Self {
        Self(format!("{section}: {}", self.0))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// A part of the machine that can be saved and loaded.
pub trait State {
    /// Appends this part's state.
    fn save(&self, w: &mut Writer);

    /// Replaces this part's state with what [`State::save`] wrote, keeping
    /// what the state does not hold (host resources, caches).
    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error>;
}

/// Builds a save state.
#[derive(Debug, Default)]
pub struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    /// An empty state.
    pub fn new() -> Self {
        Self::default()
    }

    /// The bytes written so far.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Appends raw bytes (a memory's contents).
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    /// Appends a `u32` length.
    pub fn length(&mut self, len: usize) {
        self.bytes(&(len as u32).to_le_bytes());
    }

    /// Appends a named part: what `save` writes, with its name and length
    /// so that [`Reader::section`] can check both.
    pub fn section(&mut self, name: &str, save: impl FnOnce(&mut Self)) {
        self.length(name.len());
        self.bytes(name.as_bytes());
        let at = self.bytes.len();
        self.bytes(&0u64.to_le_bytes());
        save(self);
        let len = (self.bytes.len() - at - 8) as u64;
        self.bytes[at..at + 8].copy_from_slice(&len.to_le_bytes());
    }
}

/// Reads a save state.
#[derive(Debug)]
pub struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    /// Reads `bytes`.
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    /// Bytes left to read.
    pub fn remaining(&self) -> usize {
        self.bytes.len()
    }

    /// The next `len` bytes.
    pub fn bytes(&mut self, len: usize) -> Result<&'a [u8], Error> {
        if len > self.bytes.len() {
            return Err(Error::invalid("the state ends early"));
        }
        let (taken, rest) = self.bytes.split_at(len);
        self.bytes = rest;
        Ok(taken)
    }

    /// The next `N` bytes.
    pub fn array<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        Ok(self.bytes(N)?.try_into().expect("N bytes taken"))
    }

    /// A length written by [`Writer::length`], checked against the bytes
    /// left: each element takes at least one, so a larger length is a
    /// corrupt state (and is not allocated).
    pub fn length(&mut self) -> Result<usize, Error> {
        let len = u32::from_le_bytes(self.array()?) as usize;
        if len > self.bytes.len() {
            return Err(Error::invalid(format!("a length of {len} is past the end")));
        }
        Ok(len)
    }

    /// Reads a part written by [`Writer::section`] named `name` with
    /// `load`, which must read all of it.
    pub fn section(
        &mut self,
        name: &str,
        load: impl FnOnce(&mut Reader<'a>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let len = self.length()?;
        let found = self.bytes(len)?;
        if found != name.as_bytes() {
            return Err(Error::invalid(format!(
                "expected part {name:?}, found {:?}",
                String::from_utf8_lossy(found)
            )));
        }
        let len = u64::from_le_bytes(self.array()?);
        let len = usize::try_from(len)
            .ok()
            .filter(|&len| len <= self.bytes.len())
            .ok_or_else(|| Error::invalid(format!("{name}: the state ends early")))?;
        let mut part = Reader::new(self.bytes(len)?);
        load(&mut part).map_err(|e| e.within(name))?;
        if part.remaining() != 0 {
            return Err(Error::invalid(format!(
                "{name}: {} bytes left unread (a state from another version?)",
                part.remaining()
            )));
        }
        Ok(())
    }
}

/// Implements [`State`] for a struct by saving the listed fields in order
/// (named fields or tuple indices); fields not listed are left alone by a
/// load.
///
/// ```
/// struct Timer { count: u32, mode: u16, host_cache: Vec<u8> }
/// xbox_state::fields!(Timer { count, mode });
/// ```
#[macro_export]
macro_rules! fields {
    ($ty:ty { $($field:tt),* $(,)? }) => {
        impl $crate::State for $ty {
            fn save(&self, _w: &mut $crate::Writer) {
                $( $crate::State::save(&self.$field, _w); )*
            }

            fn load(&mut self, _r: &mut $crate::Reader<'_>) -> ::core::result::Result<(), $crate::Error> {
                $( $crate::State::load(&mut self.$field, _r)?; )*
                Ok(())
            }
        }
    };
}

/// Implements [`State`] for an enum whose variants hold no data, saved as
/// the variant's position in the list (which must name every variant).
///
/// ```
/// #[derive(Clone, Copy, PartialEq)]
/// enum Phase { Idle, Busy }
/// xbox_state::unit_enum!(Phase { Phase::Idle, Phase::Busy });
/// ```
#[macro_export]
macro_rules! unit_enum {
    ($ty:ty { $($variant:path),+ $(,)? }) => {
        impl $crate::State for $ty {
            fn save(&self, w: &mut $crate::Writer) {
                const ALL: &[$ty] = &[$($variant),+];
                let index = ALL.iter().position(|v| v == self).expect("every variant listed");
                $crate::State::save(&(index as u8), w);
            }

            fn load(&mut self, r: &mut $crate::Reader<'_>) -> ::core::result::Result<(), $crate::Error> {
                const ALL: &[$ty] = &[$($variant),+];
                let mut index = 0u8;
                $crate::State::load(&mut index, r)?;
                *self = *ALL.get(usize::from(index)).ok_or_else(|| {
                    $crate::Error::invalid(format!(
                        "{} has no variant {index}", stringify!($ty)
                    ))
                })?;
                Ok(())
            }
        }
    };
}

macro_rules! numbers {
    ($($ty:ty),*) => {$(
        impl State for $ty {
            fn save(&self, w: &mut Writer) {
                w.bytes(&self.to_le_bytes());
            }

            fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
                *self = <$ty>::from_le_bytes(r.array()?);
                Ok(())
            }
        }
    )*};
}

numbers!(u8, u16, u32, u64, u128, i8, i16, i32, i64, i128, f32, f64);

impl State for usize {
    fn save(&self, w: &mut Writer) {
        (*self as u64).save(w);
    }

    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        let mut value = 0u64;
        value.load(r)?;
        *self = usize::try_from(value).map_err(Error::invalid)?;
        Ok(())
    }
}

impl State for bool {
    fn save(&self, w: &mut Writer) {
        w.bytes(&[u8::from(*self)]);
    }

    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        *self = match r.array::<1>()?[0] {
            0 => false,
            1 => true,
            other => return Err(Error::invalid(format!("{other} is not a bool"))),
        };
        Ok(())
    }
}

impl<T: State, const N: usize> State for [T; N] {
    fn save(&self, w: &mut Writer) {
        self.iter().for_each(|item| item.save(w));
    }

    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        self.iter_mut().try_for_each(|item| item.load(r))
    }
}

impl<T: State + ?Sized> State for Box<T> {
    fn save(&self, w: &mut Writer) {
        (**self).save(w);
    }

    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        (**self).load(r)
    }
}

/// A slice of fixed length (behind a `Box`): the length is checked.
impl<T: State> State for [T] {
    fn save(&self, w: &mut Writer) {
        w.length(self.len());
        self.iter().for_each(|item| item.save(w));
    }

    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        let len = r.length()?;
        if len != self.len() {
            return Err(Error::invalid(format!("{len} elements saved, {} here", self.len())));
        }
        self.iter_mut().try_for_each(|item| item.load(r))
    }
}

impl<T: State + Default> State for Vec<T> {
    fn save(&self, w: &mut Writer) {
        self.as_slice().save(w);
    }

    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        let len = r.length()?;
        self.clear();
        self.reserve(len);
        for _ in 0..len {
            let mut item = T::default();
            item.load(r)?;
            self.push(item);
        }
        Ok(())
    }
}

impl<T: State + Default> State for VecDeque<T> {
    fn save(&self, w: &mut Writer) {
        w.length(self.len());
        self.iter().for_each(|item| item.save(w));
    }

    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        let len = r.length()?;
        self.clear();
        for _ in 0..len {
            let mut item = T::default();
            item.load(r)?;
            self.push_back(item);
        }
        Ok(())
    }
}

impl<T: State + Copy> State for std::cell::Cell<T> {
    fn save(&self, w: &mut Writer) {
        self.get().save(w);
    }

    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        self.get_mut().load(r)
    }
}

impl<T: State + Default> State for Option<T> {
    fn save(&self, w: &mut Writer) {
        self.is_some().save(w);
        if let Some(value) = self {
            value.save(w);
        }
    }

    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        let mut some = false;
        some.load(r)?;
        *self = if some {
            let mut value = T::default();
            value.load(r)?;
            Some(value)
        } else {
            None
        };
        Ok(())
    }
}

impl<K: State + Default + Ord, V: State + Default> State for BTreeMap<K, V> {
    fn save(&self, w: &mut Writer) {
        w.length(self.len());
        for (k, v) in self {
            k.save(w);
            v.save(w);
        }
    }

    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        let len = r.length()?;
        self.clear();
        for _ in 0..len {
            let (mut k, mut v) = (K::default(), V::default());
            k.load(r)?;
            v.load(r)?;
            self.insert(k, v);
        }
        Ok(())
    }
}

/// Saved in key order, so the same map always gives the same bytes.
impl<K: State + Default + Ord + Hash + Copy, V: State + Default> State for HashMap<K, V> {
    fn save(&self, w: &mut Writer) {
        let mut keys: Vec<K> = self.keys().copied().collect();
        keys.sort_unstable();
        w.length(keys.len());
        for k in keys {
            k.save(w);
            self[&k].save(w);
        }
    }

    fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
        let len = r.length()?;
        self.clear();
        for _ in 0..len {
            let (mut k, mut v) = (K::default(), V::default());
            k.load(r)?;
            v.load(r)?;
            self.insert(k, v);
        }
        Ok(())
    }
}

macro_rules! tuples {
    ($(($($name:ident $index:tt),+)),*) => {$(
        impl<$($name: State),+> State for ($($name,)+) {
            fn save(&self, w: &mut Writer) {
                $( self.$index.save(w); )+
            }

            fn load(&mut self, r: &mut Reader<'_>) -> Result<(), Error> {
                $( self.$index.load(r)?; )+
                Ok(())
            }
        }
    )*};
}

tuples!((A 0, B 1), (A 0, B 1, C 2), (A 0, B 1, C 2, D 3));

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Default, PartialEq)]
    struct Part {
        count: u32,
        flags: [bool; 2],
        queue: VecDeque<u16>,
        pending: Option<(u8, i64)>,
        host: String,
    }
    fields!(Part { count, flags, queue, pending });

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Phase {
        Idle,
        Busy,
    }
    unit_enum!(Phase { Phase::Idle, Phase::Busy });

    fn round_trip<T: State>(value: &T, into: &mut T) {
        let mut w = Writer::new();
        value.save(&mut w);
        let bytes = w.into_bytes();
        let mut r = Reader::new(&bytes);
        into.load(&mut r).unwrap();
        assert_eq!(r.remaining(), 0);
    }

    #[test]
    fn fields_round_trip_and_unlisted_fields_stay() {
        let saved = Part {
            count: 7,
            flags: [true, false],
            queue: [1, 2, 3].into(),
            pending: Some((4, -5)),
            host: "saved".into(),
        };
        let mut loaded = Part { host: "kept".into(), ..Part::default() };
        round_trip(&saved, &mut loaded);
        assert_eq!(loaded, Part { host: "kept".into(), ..saved });
    }

    #[test]
    fn unit_enums_round_trip_and_reject_unknown_variants() {
        let mut phase = Phase::Idle;
        round_trip(&Phase::Busy, &mut phase);
        assert_eq!(phase, Phase::Busy);
        assert!(phase.load(&mut Reader::new(&[2])).is_err());
    }

    #[test]
    fn sections_name_the_part_that_does_not_match() {
        let mut w = Writer::new();
        w.section("timers", |w| 1u32.save(w));
        let bytes = w.into_bytes();

        let mut value = 0u32;
        Reader::new(&bytes).section("timers", |r| value.load(r)).unwrap();
        assert_eq!(value, 1);

        let wrong = Reader::new(&bytes).section("dmac", |r| value.load(r));
        assert!(wrong.unwrap_err().to_string().contains("\"timers\""));
        let short = Reader::new(&bytes).section("timers", |r| 0u16.load(r));
        assert!(short.unwrap_err().to_string().contains("left unread"));
        let long = Reader::new(&bytes).section("timers", |r| 0u64.load(r));
        assert!(long.unwrap_err().to_string().starts_with("timers:"));
    }

    #[test]
    fn corrupt_lengths_and_bools_are_errors() {
        let mut items: Vec<u8> = Vec::new();
        assert!(items.load(&mut Reader::new(&u32::MAX.to_le_bytes())).is_err());
        assert!(false.load(&mut Reader::new(&[2])).is_err());
        let mut fixed: Box<[u8]> = vec![0; 3].into();
        let mut w = Writer::new();
        [1u8, 2].as_slice().save(&mut w);
        assert!(fixed.load(&mut Reader::new(&w.into_bytes())).is_err());
    }
}
