//! A whole XBE: the parsed headers and the file's bytes, with lookups by
//! virtual address.

use crate::XbeError;
use crate::certificate::Certificate;
use crate::header::{ImageHeader, Kind};
use crate::library::LibraryVersion;
use crate::read::{ascii, u32_at};
use crate::section::Section;

/// Section names longer than this are cut (real names are a few bytes).
const MAX_SECTION_NAME: usize = 64;

/// Kernel thunk tables longer than this are malformed (the kernel has
/// fewer than 400 exports).
const MAX_THUNKS: usize = 1024;

/// An XBE loaded in memory.
#[derive(Debug, Clone)]
pub struct Xbe {
    data: Vec<u8>,
    header: ImageHeader,
    kind: Kind,
    entry_point: u32,
    kernel_thunk: u32,
    certificate: Certificate,
    sections: Vec<Section>,
    libraries: Vec<LibraryVersion>,
}

impl Xbe {
    /// Opens an XBE, checking that every header pointer is inside the
    /// headers and every section inside the file.
    ///
    /// # Errors
    ///
    /// An [`XbeError`] when the file is not an XBE, is truncated, or its
    /// pointers or keys do not make sense.
    pub fn new(data: Vec<u8>) -> Result<Self, XbeError> {
        Self::parse(data, true)
    }

    /// Opens the headers of an XBE as the kernel loaded them (the first
    /// `size_of_headers` bytes at its base): the same checks, but the
    /// sections' data is not there, so [`Xbe::section_data`] is empty and
    /// [`Xbe::read_virtual`] sees only the headers; and the entry point and
    /// thunk address may be plain (the kernel decodes them when loading;
    /// [`Xbe::kind`] is then `Retail`, not known).
    ///
    /// # Errors
    ///
    /// As [`Xbe::new`], less the sections' file data.
    pub fn from_headers(data: Vec<u8>) -> Result<Self, XbeError> {
        Self::parse(data, false)
    }

    fn parse(data: Vec<u8>, whole_file: bool) -> Result<Self, XbeError> {
        let header = ImageHeader::parse(&data)?;
        let (kind, entry_point, kernel_thunk) = match header.decode() {
            Ok(decoded) => decoded,
            // The kernel decodes both in place when it loads the program:
            // headers read from memory hold them plain.
            Err(_)
                if !whole_file
                    && header.in_image(header.entry_encoded)
                    && header.in_image(header.thunk_encoded) =>
            {
                (Kind::Retail, header.entry_encoded, header.thunk_encoded)
            }
            Err(e) => return Err(e),
        };
        let headers = |what, address, len| {
            header_slice(&data, &header, address, len)
                .ok_or(XbeError::OutsideHeaders { what, address })
        };

        let certificate =
            Certificate::parse(headers("certificate", header.certificate, Certificate::SIZE)?)
                .expect("the slice has Certificate::SIZE bytes");

        let mut sections = Vec::new();
        for index in 0..header.section_count as usize {
            let address =
                header.section_headers.wrapping_add((index * Section::HEADER_SIZE) as u32);
            let bytes = headers("section header", address, Section::HEADER_SIZE)?;
            let (mut section, name_address) =
                Section::parse(bytes).expect("the slice has HEADER_SIZE bytes");
            let name = header_bytes(&data, &header, name_address)
                .ok_or(XbeError::OutsideHeaders { what: "section name", address: name_address })?;
            section.name = ascii(&name[..name.len().min(MAX_SECTION_NAME)]);
            let start = section.raw_address as usize;
            if start.checked_add(section.raw_size as usize).is_none_or(|end| end > data.len()) {
                if whole_file {
                    return Err(XbeError::SectionOutsideFile { index });
                }
                section.raw_size = 0;
                section.raw_address = 0;
            }
            sections.push(section);
        }

        let mut libraries = Vec::new();
        for index in 0..header.library_count as usize {
            let address =
                header.library_versions.wrapping_add((index * LibraryVersion::SIZE) as u32);
            let bytes = headers("library version", address, LibraryVersion::SIZE)?;
            libraries.push(LibraryVersion::parse(bytes).expect("the slice has SIZE bytes"));
        }

        Ok(Self { data, header, kind, entry_point, kernel_thunk, certificate, sections, libraries })
    }

    /// The whole file.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// The kind of build, found from the entry point's key.
    #[must_use]
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// Where the image loads (always [`crate::XBE_BASE`] for real XBEs).
    #[must_use]
    pub fn base(&self) -> u32 {
        self.header.base
    }

    /// The size of the headers, which load at the base.
    #[must_use]
    pub fn size_of_headers(&self) -> u32 {
        self.header.size_of_headers
    }

    /// The size of the whole image in memory.
    #[must_use]
    pub fn size_of_image(&self) -> u32 {
        self.header.size_of_image
    }

    /// When the image was linked (seconds since 1970).
    #[must_use]
    pub fn timestamp(&self) -> u32 {
        self.header.timestamp
    }

    /// The kernel's initialisation flags (mount the utility drive, format
    /// it, limit RAM to 64 MiB...).
    #[must_use]
    pub fn init_flags(&self) -> u32 {
        self.header.init_flags
    }

    /// The decoded entry point.
    #[must_use]
    pub fn entry_point(&self) -> u32 {
        self.entry_point
    }

    /// The decoded address of the kernel thunk table.
    #[must_use]
    pub fn kernel_thunk(&self) -> u32 {
        self.kernel_thunk
    }

    /// The address of the TLS directory, or 0.
    #[must_use]
    pub fn tls(&self) -> u32 {
        self.header.tls
    }

    /// The main thread's stack size.
    #[must_use]
    pub fn stack_commit(&self) -> u32 {
        self.header.stack_commit
    }

    /// The certificate.
    #[must_use]
    pub fn certificate(&self) -> &Certificate {
        &self.certificate
    }

    /// The sections, in table order.
    #[must_use]
    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    /// The XDK libraries the program was linked with.
    #[must_use]
    pub fn libraries(&self) -> &[LibraryVersion] {
        &self.libraries
    }

    /// The section's data as stored in the file (shorter than the section
    /// in memory when it ends in zero-filled space).
    #[must_use]
    pub fn section_data(&self, section: &Section) -> &[u8] {
        let start = section.raw_address as usize;
        &self.data[start..start + section.raw_size as usize]
    }

    /// The `len` bytes the image holds at virtual `address`: in the headers
    /// or in a section's file data. `None` when they are not all in one of
    /// those (outside the image, or in a section's zero-filled tail).
    #[must_use]
    pub fn read_virtual(&self, address: u32, len: usize) -> Option<&[u8]> {
        if let Some(bytes) = header_slice(&self.data, &self.header, address, len) {
            return Some(bytes);
        }
        let section = self.sections.iter().find(|s| s.contains(address))?;
        let offset = (address - section.virtual_address) as usize;
        self.section_data(section).get(offset..offset.checked_add(len)?)
    }

    /// The kernel exports the program imports, by ordinal, in thunk table
    /// order.
    ///
    /// # Errors
    ///
    /// [`XbeError::BadThunkTable`] when the table is not in a section's
    /// file data or has no terminating zero.
    pub fn kernel_imports(&self) -> Result<Vec<u32>, XbeError> {
        let mut ordinals = Vec::new();
        for index in 0..MAX_THUNKS {
            let address = self.kernel_thunk.wrapping_add(4 * index as u32);
            let bytes = self.read_virtual(address, 4).ok_or(XbeError::BadThunkTable)?;
            match u32_at(bytes, 0).expect("4 bytes") {
                0 => return Ok(ordinals),
                entry => ordinals.push(entry & 0x7FFF_FFFF),
            }
        }
        Err(XbeError::BadThunkTable)
    }
}

/// The header bytes from virtual `address` to the end of the headers.
fn header_bytes<'a>(data: &'a [u8], header: &ImageHeader, address: u32) -> Option<&'a [u8]> {
    let offset = address.checked_sub(header.base)?;
    let end = (header.size_of_headers as usize).min(data.len());
    data.get(offset as usize..end)
}

/// `len` header bytes at virtual `address`, all inside the headers.
fn header_slice<'a>(
    data: &'a [u8],
    header: &ImageHeader,
    address: u32,
    len: usize,
) -> Option<&'a [u8]> {
    header_bytes(data, header, address)?.get(..len)
}
