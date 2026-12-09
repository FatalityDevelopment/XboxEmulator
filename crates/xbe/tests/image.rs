//! XBE parsing, on synthetic images built here (never real executables).

use xbox_xbe::{Kind, XBE_BASE, Xbe, XbeError, flags, region};

const CERT: usize = 0x178;
const CERT_SIZE: usize = 0x1D0;
const SECTIONS: usize = CERT + CERT_SIZE;
const SECTION_SIZE: usize = 0x38;

/// One section to put in a built image.
struct SectionSpec {
    name: &'static str,
    flags: u32,
    virtual_address: u32,
    virtual_size: u32,
    data: Vec<u8>,
}

/// Builds a small XBE: headers, then each section's data at the next
/// 4 KiB boundary.
struct XbeBuilder {
    kind: Kind,
    title: &'static str,
    entry: u32,
    sections: Vec<SectionSpec>,
    libraries: Vec<(&'static str, u16)>,
}

impl XbeBuilder {
    fn new(kind: Kind) -> Self {
        let mut text = vec![0x90; 0x20]; // nop sled
        text.extend([0xC3]); // ret
        let mut data = Vec::new();
        for entry in [0x8000_0031_u32, 0x8000_009C, 0] {
            data.extend(entry.to_le_bytes()); // thunk table: ordinals 49, 156
        }
        Self {
            kind,
            title: "Test Title",
            entry: XBE_BASE + 0x1000,
            sections: vec![
                SectionSpec {
                    name: ".text",
                    flags: flags::EXECUTABLE | flags::PRELOAD,
                    virtual_address: XBE_BASE + 0x1000,
                    virtual_size: 0x100,
                    data: text,
                },
                SectionSpec {
                    name: ".data",
                    flags: flags::WRITABLE | flags::PRELOAD,
                    virtual_address: XBE_BASE + 0x2000,
                    virtual_size: 0x200,
                    data,
                },
            ],
            libraries: vec![("XAPILIB", 5849), ("D3D8", 5849)],
        }
    }

    fn build(&self) -> Vec<u8> {
        let libraries = SECTIONS + SECTION_SIZE * self.sections.len();
        let names = libraries + 16 * self.libraries.len();
        let mut headers = vec![0; names];
        let mut name_offsets = Vec::new();
        for s in &self.sections {
            name_offsets.push(headers.len());
            headers.extend(s.name.bytes());
            headers.push(0);
        }
        let size_of_headers = headers.len();

        let va = |offset: usize| XBE_BASE + offset as u32;
        let mut raw = size_of_headers.next_multiple_of(0x1000);
        let mut file = headers;
        let mut image_end = 0x1000;
        for (i, s) in self.sections.iter().enumerate() {
            let h = SECTIONS + i * SECTION_SIZE;
            put(&mut file, h, s.flags);
            put(&mut file, h + 4, s.virtual_address);
            put(&mut file, h + 8, s.virtual_size);
            put(&mut file, h + 0xC, raw as u32);
            put(&mut file, h + 0x10, s.data.len() as u32);
            put(&mut file, h + 0x14, va(name_offsets[i]));
            file.resize(raw, 0);
            file.extend(&s.data);
            raw += s.data.len().next_multiple_of(0x1000);
            image_end = image_end.max(s.virtual_address - XBE_BASE + s.virtual_size);
        }

        file[..4].copy_from_slice(b"XBEH");
        put(&mut file, 0x104, XBE_BASE);
        put(&mut file, 0x108, size_of_headers as u32);
        put(&mut file, 0x10C, image_end);
        put(&mut file, 0x118, va(CERT));
        put(&mut file, 0x11C, self.sections.len() as u32);
        put(&mut file, 0x120, va(SECTIONS));
        put(&mut file, 0x128, self.entry ^ self.kind.entry_key());
        put(&mut file, 0x130, 0x1_0000);
        put(&mut file, 0x158, (XBE_BASE + 0x2000) ^ self.kind.thunk_key());
        put(&mut file, 0x160, self.libraries.len() as u32);
        put(&mut file, 0x164, va(libraries));

        put(&mut file, CERT, CERT_SIZE as u32);
        put(&mut file, CERT + 8, 0x5445_0001); // "TE-001"
        for (i, unit) in self.title.encode_utf16().enumerate() {
            file[CERT + 0xC + 2 * i..][..2].copy_from_slice(&unit.to_le_bytes());
        }
        put(&mut file, CERT + 0xA0, region::NORTH_AMERICA | region::JAPAN);
        put(&mut file, CERT + 0xAC, 3);

        for (i, (name, build)) in self.libraries.iter().enumerate() {
            let at = libraries + 16 * i;
            file[at..at + name.len()].copy_from_slice(name.as_bytes());
            file[at + 8..at + 10].copy_from_slice(&1u16.to_le_bytes());
            file[at + 12..at + 14].copy_from_slice(&build.to_le_bytes());
        }
        file
    }
}

fn put(file: &mut [u8], offset: usize, value: u32) {
    file[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

#[test]
fn reads_a_retail_image() {
    let xbe = Xbe::new(XbeBuilder::new(Kind::Retail).build()).unwrap();
    assert_eq!(xbe.kind(), Kind::Retail);
    assert_eq!(xbe.base(), XBE_BASE);
    assert_eq!(xbe.entry_point(), XBE_BASE + 0x1000);
    assert_eq!(xbe.kernel_thunk(), XBE_BASE + 0x2000);
    assert_eq!(xbe.stack_commit(), 0x1_0000);

    let cert = xbe.certificate();
    assert_eq!(cert.title_name, "Test Title");
    assert_eq!(cert.title_id_string(), "TE-001");
    assert_eq!(cert.region_names(), ["North America", "Japan"]);
    assert_eq!(cert.version, 3);

    let names: Vec<_> = xbe.sections().iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, [".text", ".data"]);
    assert_eq!(xbe.sections()[0].flag_string(), "-XP-");
    let libs: Vec<_> = xbe.libraries().iter().map(|l| (l.name.as_str(), l.build)).collect();
    assert_eq!(libs, [("XAPILIB", 5849), ("D3D8", 5849)]);
}

#[test]
fn detects_every_kind() {
    for kind in Kind::ALL {
        let xbe = Xbe::new(XbeBuilder::new(kind).build()).unwrap();
        assert_eq!(xbe.kind(), kind);
        assert_eq!(xbe.entry_point(), XBE_BASE + 0x1000);
    }
}

#[test]
fn lists_kernel_imports() {
    let xbe = Xbe::new(XbeBuilder::new(Kind::Debug).build()).unwrap();
    assert_eq!(xbe.kernel_imports(), Ok(vec![49, 156]));
}

#[test]
fn reads_by_virtual_address() {
    let xbe = Xbe::new(XbeBuilder::new(Kind::Retail).build()).unwrap();
    assert_eq!(xbe.read_virtual(XBE_BASE, 4), Some(&b"XBEH"[..]));
    assert_eq!(xbe.read_virtual(XBE_BASE + 0x1020, 1), Some(&[0xC3][..]));
    // In the section but past its file data: zero-filled, not stored.
    assert_eq!(xbe.read_virtual(XBE_BASE + 0x1080, 1), None);
    assert_eq!(xbe.read_virtual(0x8000_0000, 1), None);
}

#[test]
fn an_unterminated_thunk_table_is_an_error() {
    let mut builder = XbeBuilder::new(Kind::Retail);
    builder.sections[1].data = vec![0x31, 0, 0, 0x80];
    let xbe = Xbe::new(builder.build()).unwrap();
    assert_eq!(xbe.kernel_imports(), Err(XbeError::BadThunkTable));
}

#[test]
fn rejects_other_files() {
    assert_eq!(Xbe::new(b"MZ\x90\0".to_vec()).unwrap_err(), XbeError::BadMagic);
    assert_eq!(Xbe::new(vec![0; 0x400]).unwrap_err(), XbeError::BadMagic);
}

#[test]
fn rejects_an_entry_point_no_key_decodes() {
    let mut file = XbeBuilder::new(Kind::Retail).build();
    put(&mut file, 0x128, 0x1234_5678);
    assert!(matches!(Xbe::new(file), Err(XbeError::UnknownKind { .. })));
}

#[test]
fn rejects_pointers_outside_the_headers() {
    let mut file = XbeBuilder::new(Kind::Retail).build();
    put(&mut file, 0x118, XBE_BASE + 0x10_0000);
    assert!(matches!(Xbe::new(file), Err(XbeError::OutsideHeaders { what: "certificate", .. })));
}

#[test]
fn rejects_a_section_outside_the_file() {
    let mut file = XbeBuilder::new(Kind::Retail).build();
    put(&mut file, SECTIONS + SECTION_SIZE + 0x10, 0x10_0000);
    assert_eq!(Xbe::new(file).unwrap_err(), XbeError::SectionOutsideFile { index: 1 });
}

#[test]
fn truncation_never_panics() {
    let file = XbeBuilder::new(Kind::Retail).build();
    for len in 0..file.len() {
        let _ = Xbe::new(file[..len].to_vec()).map(|x| x.kernel_imports());
    }
}
