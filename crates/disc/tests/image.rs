//! XDVDFS reading, on synthetic images built here (never real discs).

use std::io::Cursor;

use xbox_disc::{Disc, DiscError, PARTITION_OFFSETS, SECTOR_SIZE, VOLUME_MAGIC, attributes};

const SECTOR: usize = SECTOR_SIZE as usize;

/// A file or directory to put on a built disc.
enum Node {
    File(&'static str, Vec<u8>),
    Dir(&'static str, Vec<Node>),
}

impl Node {
    fn name(&self) -> &str {
        match self {
            Node::File(name, _) | Node::Dir(name, _) => name,
        }
    }
}

/// Builds an XISO in memory: the volume descriptor at sector 32, then
/// directory tables and file data, each starting on a sector.
struct DiscBuilder {
    sectors: Vec<u8>,
}

impl DiscBuilder {
    fn build(root: &[Node]) -> Vec<u8> {
        let mut b = Self { sectors: vec![0; 33 * SECTOR] };
        let (root_sector, root_size) = b.add_dir(root);
        let vd = 32 * SECTOR;
        b.sectors[vd..vd + 20].copy_from_slice(VOLUME_MAGIC);
        b.sectors[vd + 20..vd + 24].copy_from_slice(&root_sector.to_le_bytes());
        b.sectors[vd + 24..vd + 28].copy_from_slice(&root_size.to_le_bytes());
        b.sectors[vd + 0x7EC..vd + 0x800].copy_from_slice(VOLUME_MAGIC);
        b.sectors
    }

    /// Appends `data` on a new sector; returns its sector.
    fn append(&mut self, data: &[u8]) -> u32 {
        let sector = self.sectors.len() / SECTOR;
        self.sectors.extend(data);
        self.sectors.resize(self.sectors.len().next_multiple_of(SECTOR), 0);
        sector as u32
    }

    /// Writes a directory's children, then its table; returns the table's
    /// sector and size.
    fn add_dir(&mut self, nodes: &[Node]) -> (u32, u32) {
        if nodes.is_empty() {
            return (0, 0);
        }
        let mut sorted: Vec<&Node> = nodes.iter().collect();
        sorted.sort_by_key(|n| n.name().to_ascii_uppercase());
        let placed: Vec<(&str, u32, u32, u8)> = sorted
            .iter()
            .map(|n| match n {
                Node::File(name, data) => {
                    (*name, self.append(data), data.len() as u32, attributes::NORMAL)
                }
                Node::Dir(name, children) => {
                    let (sector, size) = self.add_dir(children);
                    (*name, sector, size, attributes::DIRECTORY)
                }
            })
            .collect();
        let mut table = Vec::new();
        place(&mut table, &placed);
        let size = table.len() as u32;
        (self.append(&table), size)
    }
}

/// Writes the balanced tree of `entries` (sorted) in preorder; returns the
/// root's offset.
fn place(table: &mut Vec<u8>, entries: &[(&str, u32, u32, u8)]) -> u16 {
    if entries.is_empty() {
        return 0;
    }
    let mid = entries.len() / 2;
    let (name, sector, size, attrs) = entries[mid];
    let len = (14 + name.len()).next_multiple_of(4);
    if table.len() / SECTOR != (table.len() + len - 1) / SECTOR {
        table.resize(table.len().next_multiple_of(SECTOR), 0xFF);
    }
    let at = table.len();
    table.resize(at + len, 0);
    table[at + 4..at + 8].copy_from_slice(&sector.to_le_bytes());
    table[at + 8..at + 12].copy_from_slice(&size.to_le_bytes());
    table[at + 12] = attrs;
    table[at + 13] = name.len() as u8;
    table[at + 14..at + 14 + name.len()].copy_from_slice(name.as_bytes());
    let left = place(table, &entries[..mid]);
    let right = place(table, &entries[mid + 1..]);
    table[at..at + 2].copy_from_slice(&left.to_le_bytes());
    table[at + 2..at + 4].copy_from_slice(&right.to_le_bytes());
    (at / 4) as u16
}

fn sample() -> Vec<Node> {
    vec![
        Node::File("default.xbe", b"XBEH-not-really".to_vec()),
        Node::Dir(
            "media",
            vec![
                Node::File("logo.xpr", vec![7; 3000]),
                Node::Dir("empty", vec![]),
                Node::Dir("sounds", vec![Node::File("a.wav", vec![1, 2, 3])]),
            ],
        ),
        Node::File("Readme.txt", b"hello".to_vec()),
    ]
}

fn paths(disc: &mut Disc<Cursor<Vec<u8>>>) -> Vec<String> {
    disc.entries().unwrap().into_iter().map(|e| e.path).collect()
}

#[test]
fn lists_every_entry_in_tree_order() {
    let mut disc = Disc::open(Cursor::new(DiscBuilder::build(&sample()))).unwrap();
    assert_eq!(disc.partition_offset(), 0);
    assert_eq!(
        paths(&mut disc),
        [
            "default.xbe",
            "media",
            "media/empty",
            "media/logo.xpr",
            "media/sounds",
            "media/sounds/a.wav",
            "Readme.txt"
        ]
    );
}

#[test]
fn walks_large_directories_across_sectors() {
    const NAMES: [&str; 8] = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff", "ggggggg", "hhhhhhhh"];
    let mut nodes = Vec::new();
    for i in 0..300 {
        let name: &'static str = format!("file_{i:03}_{}", NAMES[i % 8]).leak();
        nodes.push(Node::File(name, vec![i as u8]));
    }
    let image = DiscBuilder::build(&nodes);
    let mut disc = Disc::open(Cursor::new(image)).unwrap();
    assert!(disc.root().1 > SECTOR as u32, "the table should span sectors");
    let entries = disc.entries().unwrap();
    assert_eq!(entries.len(), 300);
    assert!(entries.windows(2).all(|w| w[0].path < w[1].path));
    let last = disc.find("FILE_299_dddd").unwrap().unwrap();
    assert_eq!(disc.read_file(&last).unwrap(), [43]);
}

#[test]
fn finds_and_reads_files_case_insensitively() {
    let mut disc = Disc::open(Cursor::new(DiscBuilder::build(&sample()))).unwrap();
    let entry = disc.find("MEDIA\\Sounds/A.WAV").unwrap().unwrap();
    assert_eq!(entry.path, "media/sounds/a.wav");
    assert_eq!(entry.name(), "a.wav");
    assert_eq!(disc.read_file(&entry).unwrap(), [1, 2, 3]);
    let logo = disc.find("media/logo.xpr").unwrap().unwrap();
    assert_eq!(disc.read_file(&logo).unwrap(), [7; 3000]);
    assert!(disc.find("media").unwrap().unwrap().is_dir());
    assert_eq!(disc.find("missing.xbe").unwrap(), None);
    assert_eq!(disc.find("default.xbe/inside").unwrap(), None);
}

#[test]
fn finds_the_game_partition_of_full_disc_images() {
    let xiso = DiscBuilder::build(&sample());
    let offset = PARTITION_OFFSETS[3];
    let mut image = vec![0; offset as usize];
    image.extend(&xiso);
    let mut disc = Disc::open(Cursor::new(image)).unwrap();
    assert_eq!(disc.partition_offset(), offset);
    let readme = disc.find("Readme.txt").unwrap().unwrap();
    assert_eq!(disc.read_file(&readme).unwrap(), b"hello");
}

#[test]
fn an_empty_disc_has_no_entries() {
    let mut disc = Disc::open(Cursor::new(DiscBuilder::build(&[]))).unwrap();
    assert!(disc.entries().unwrap().is_empty());
}

#[test]
fn rejects_images_without_a_volume() {
    assert!(matches!(Disc::open(Cursor::new(vec![0; 40 * SECTOR])), Err(DiscError::NoVolume)));
    assert!(matches!(Disc::open(Cursor::new(Vec::new())), Err(DiscError::NoVolume)));
}

/// The root table's offset in a built image.
fn root_table(image: &[u8]) -> usize {
    let vd = 32 * SECTOR;
    u32::from_le_bytes(image[vd + 20..vd + 24].try_into().unwrap()) as usize * SECTOR
}

#[test]
fn rejects_a_child_offset_into_padding() {
    let mut image = DiscBuilder::build(&sample());
    let root = root_table(&image);
    let vd = 32 * SECTOR;
    image[vd + 24..vd + 28].copy_from_slice(&(SECTOR as u32).to_le_bytes());
    image[root..root + 2].copy_from_slice(&0x100u16.to_le_bytes()); // offset 0x400: padding
    image[root + 0x400..root + SECTOR].fill(0xFF);
    let mut disc = Disc::open(Cursor::new(image)).unwrap();
    assert!(matches!(disc.entries(), Err(DiscError::BadDirectory { path }) if path == "/"));
}

#[test]
fn rejects_a_looping_tree() {
    let mut image = DiscBuilder::build(&sample());
    let root = root_table(&image);
    let left = u16::from_le_bytes([image[root], image[root + 1]]) as usize * 4;
    image[root + left..root + left + 2].copy_from_slice(&0u16.to_le_bytes());
    image[root + left + 2..root + left + 4].copy_from_slice(&0u16.to_le_bytes());
    // Point the left child's left back at itself.
    image[root + left..root + left + 2].copy_from_slice(&((left / 4) as u16).to_le_bytes());
    let mut disc = Disc::open(Cursor::new(image)).unwrap();
    assert!(matches!(disc.entries(), Err(DiscError::BadDirectory { .. })));
}

#[test]
fn truncated_images_are_errors_not_panics() {
    let image = DiscBuilder::build(&sample());
    for len in (33 * SECTOR..image.len()).step_by(512) {
        if let Ok(mut disc) = Disc::open(Cursor::new(image[..len].to_vec())) {
            let _ = disc.entries();
        }
    }
}
