//! The certificate: who made the title, where it may run, its version.
//!
//! Reference: xboxdevwiki "Xbe", "Certificate".

use crate::read::{u16_at, u32_at};

/// Field offsets in the certificate.
mod reg {
    pub(super) const TIMESTAMP: usize = 0x04;
    pub(super) const TITLE_ID: usize = 0x08;
    pub(super) const TITLE_NAME: usize = 0x0C;
    /// The title name is 40 UTF-16 code units.
    pub(super) const TITLE_NAME_UNITS: usize = 40;
    pub(super) const ALLOWED_MEDIA: usize = 0x9C;
    pub(super) const REGION: usize = 0xA0;
    pub(super) const RATINGS: usize = 0xA4;
    pub(super) const DISC_NUMBER: usize = 0xA8;
    pub(super) const VERSION: usize = 0xAC;
    /// The end of the last field this crate reads.
    pub(super) const END: usize = 0xB0;
}

/// Bits of [`Certificate::region`].
pub mod region {
    /// North America.
    pub const NORTH_AMERICA: u32 = 1 << 0;
    /// Japan.
    pub const JAPAN: u32 = 1 << 1;
    /// Rest of the world (Europe, Australia...).
    pub const REST_OF_WORLD: u32 = 1 << 2;
    /// Manufacturing (factory test software).
    pub const MANUFACTURING: u32 = 1 << 31;
}

/// The XBE certificate fields that describe the title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Certificate {
    /// When the certificate was made (seconds since 1970).
    pub timestamp: u32,
    /// The title ID: a two-letter publisher code and a number.
    pub title_id: u32,
    /// The title's name.
    pub title_name: String,
    /// Media the title may run from (disc, hard disk...), a bit mask.
    pub allowed_media: u32,
    /// Regions the title may run in, [`region`] bits.
    pub region: u32,
    /// The game rating.
    pub ratings: u32,
    /// The disc number, for multi-disc titles.
    pub disc_number: u32,
    /// The title's version.
    pub version: u32,
}

impl Certificate {
    /// The number of bytes [`Certificate::parse`] needs.
    pub(crate) const SIZE: usize = reg::END;

    /// Reads a certificate from its bytes (at least [`Self::SIZE`]).
    pub(crate) fn parse(data: &[u8]) -> Option<Self> {
        let field = |offset| u32_at(data, offset);
        let units: Vec<u16> = (0..reg::TITLE_NAME_UNITS)
            .map(|i| u16_at(data, reg::TITLE_NAME + 2 * i))
            .collect::<Option<_>>()?;
        let len = units.iter().position(|&u| u == 0).unwrap_or(units.len());
        Some(Self {
            timestamp: field(reg::TIMESTAMP)?,
            title_id: field(reg::TITLE_ID)?,
            title_name: String::from_utf16_lossy(&units[..len]),
            allowed_media: field(reg::ALLOWED_MEDIA)?,
            region: field(reg::REGION)?,
            ratings: field(reg::RATINGS)?,
            disc_number: field(reg::DISC_NUMBER)?,
            version: field(reg::VERSION)?,
        })
    }

    /// The title ID as it is usually written: publisher code and number,
    /// e.g. `MS-004`.
    #[must_use]
    pub fn title_id_string(&self) -> String {
        let letter = |b: u32| {
            let c = (b & 0xFF) as u8;
            if c.is_ascii_graphic() { c as char } else { '?' }
        };
        format!(
            "{}{}-{:03}",
            letter(self.title_id >> 24),
            letter(self.title_id >> 16),
            self.title_id & 0xFFFF
        )
    }

    /// The manufacturing ID (XMID) the disc's title has in game lists and
    /// cover collections, e.g. `MS10010W` for Halo 2: the publisher code,
    /// the title number (three digits), the version's low byte in decimal
    /// (two digits) and a letter for the regions. `None` when the title ID
    /// has no letter publisher code or the regions have no letter.
    ///
    /// Reference: MobCat's original Xbox title ID list (how the XMID is
    /// put together).
    #[must_use]
    pub fn xmid(&self) -> Option<String> {
        let publisher = [(self.title_id >> 24) as u8, (self.title_id >> 16) as u8];
        if !publisher.iter().all(u8::is_ascii_alphanumeric) {
            return None;
        }
        let regions = match self.region & 7 {
            region::NORTH_AMERICA => 'A',
            region::JAPAN => 'J',
            0b011 => 'K',
            region::REST_OF_WORLD => 'E',
            0b101 => 'L',
            0b111 => 'W',
            _ => return None,
        };
        Some(format!(
            "{}{}{:03}{:02}{regions}",
            publisher[0] as char,
            publisher[1] as char,
            self.title_id & 0xFFFF,
            self.version & 0xFF
        ))
    }

    /// The names of the regions in [`Certificate::region`].
    #[must_use]
    pub fn region_names(&self) -> Vec<&'static str> {
        [
            (region::NORTH_AMERICA, "North America"),
            (region::JAPAN, "Japan"),
            (region::REST_OF_WORLD, "rest of world"),
            (region::MANUFACTURING, "manufacturing"),
        ]
        .into_iter()
        .filter(|&(bit, _)| self.region & bit != 0)
        .map(|(_, name)| name)
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{Certificate, region};

    #[test]
    fn makes_manufacturing_ids() {
        let all = region::NORTH_AMERICA | region::JAPAN | region::REST_OF_WORLD;
        let halo2 = Certificate { version: 0x0A, ..certificate(0x4D53_0064, all) };
        assert_eq!(halo2.xmid().as_deref(), Some("MS10010W"));
        let usa =
            Certificate { version: 0x0101, ..certificate(0x4D53_0001, region::NORTH_AMERICA) };
        assert_eq!(usa.xmid().as_deref(), Some("MS00101A"));
        let pal = certificate(0x4D53_0004, region::REST_OF_WORLD | region::MANUFACTURING);
        assert_eq!(pal.xmid().as_deref(), Some("MS00400E"));
        // Japan and the rest of the world, but not North America: no letter.
        assert_eq!(certificate(0x4D53_0004, region::JAPAN | region::REST_OF_WORLD).xmid(), None);
        assert_eq!(certificate(0x0000_1234, region::NORTH_AMERICA).xmid(), None);
    }

    fn certificate(title_id: u32, region: u32) -> Certificate {
        Certificate {
            timestamp: 0,
            title_id,
            title_name: String::new(),
            allowed_media: 0,
            region,
            ratings: 0,
            disc_number: 0,
            version: 0,
        }
    }

    #[test]
    fn formats_title_ids() {
        assert_eq!(certificate(0x4D53_0004, 0).title_id_string(), "MS-004");
        assert_eq!(certificate(0x0000_1234, 0).title_id_string(), "??-4660");
    }

    #[test]
    fn names_regions() {
        let cert = certificate(0, region::NORTH_AMERICA | region::REST_OF_WORLD);
        assert_eq!(cert.region_names(), ["North America", "rest of world"]);
    }
}
