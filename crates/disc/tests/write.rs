//! Writing XISOs from folders, read back through the crate's own reader.

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use xbox_disc::{Disc, SECTOR_SIZE, VOLUME_MAGIC, WriteError, write_folder};

/// A fresh folder under the system's temporary directory, removed when
/// dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("xbox-disc-{test}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn file(&self, path: &str, data: &[u8]) {
        let p = self.0.join(path);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, data).unwrap();
    }

    fn dir(&self, path: &str) {
        fs::create_dir_all(self.0.join(path)).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pack(folder: &Path) -> Vec<u8> {
    let mut image = Vec::new();
    let written = write_folder(folder, &mut image).unwrap();
    assert_eq!(written.bytes, image.len() as u64, "the size it reports");
    image
}

#[test]
fn a_folder_reads_back_file_for_file() {
    let s = Scratch::new("roundtrip");
    let big: Vec<u8> = (0..10_000u32).map(|i| (i * 7) as u8).collect();
    s.file("default.xbe", b"XBEH and the rest");
    s.file("maps/a10.map", &big);
    s.file("maps/UI.map", &[5; 2048]);
    s.file("maps/empty.bin", &[]);
    s.dir("saves");
    s.file("Media/Sounds/click.wav", &[1, 2, 3]);
    let image = pack(&s.0);
    assert_eq!(image.len() % SECTOR_SIZE as usize, 0);
    let vd = 32 * SECTOR_SIZE as usize;
    assert_eq!(&image[vd..vd + 20], VOLUME_MAGIC);

    let mut disc = Disc::open(Cursor::new(image)).unwrap();
    let paths: Vec<String> = disc.entries().unwrap().into_iter().map(|e| e.path).collect();
    assert_eq!(
        paths,
        [
            "default.xbe",
            "maps",
            "maps/a10.map",
            "maps/empty.bin",
            "maps/UI.map",
            "Media",
            "Media/Sounds",
            "Media/Sounds/click.wav",
            "saves",
        ],
        "sorted without regard to case, as the tree is searched"
    );
    for (path, data) in [
        ("default.xbe", &b"XBEH and the rest"[..]),
        ("MAPS/A10.MAP", &big),
        ("maps/ui.map", &[5; 2048]),
        ("maps/empty.bin", &[]),
        ("media/sounds/CLICK.WAV", &[1, 2, 3]),
    ] {
        let entry = disc.find(path).unwrap().unwrap_or_else(|| panic!("{path} found"));
        assert_eq!(disc.read_file(&entry).unwrap(), data, "{path}");
    }
    let saves = disc.find("saves").unwrap().unwrap();
    assert!(saves.is_dir());
    assert_eq!(disc.find("maps/missing.map").unwrap(), None);
}

#[test]
fn a_large_folder_spans_sectors_and_every_name_is_found() {
    let s = Scratch::new("large");
    let names: Vec<String> =
        (0..300).map(|i| format!("a_rather_long_file_name_number_{i:03}.dat")).collect();
    for (i, name) in names.iter().enumerate() {
        s.file(&format!("files/{name}"), &[i as u8; 3]);
    }
    let mut disc = Disc::open(Cursor::new(pack(&s.0))).unwrap();
    let dir = disc.find("files").unwrap().unwrap();
    assert!(dir.size > 4 * SECTOR_SIZE as u32, "the table spans sectors");
    assert_eq!(disc.entries().unwrap().len(), 301);
    for (i, name) in names.iter().enumerate() {
        let entry = disc.find(&format!("files/{name}")).unwrap().expect("found through the tree");
        assert_eq!(disc.read_file(&entry).unwrap(), [i as u8; 3]);
    }
}

#[test]
fn an_empty_folder_is_an_empty_disc() {
    let s = Scratch::new("empty");
    let mut disc = Disc::open(Cursor::new(pack(&s.0))).unwrap();
    assert!(disc.entries().unwrap().is_empty());
}

#[test]
fn names_xdvdfs_cannot_hold_are_refused() {
    let s = Scratch::new("badname");
    s.file("caf\u{e9}.txt", b"x");
    let err = write_folder(&s.0, &mut Vec::new()).unwrap_err();
    assert!(matches!(err, WriteError::BadName(_)), "{err}");
}
