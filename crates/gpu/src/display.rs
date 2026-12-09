//! Scan-out: the display mode from the VGA CRTC registers, the picture in
//! the framebuffer, and a PNG of it.
//!
//! | CRTC | Field |
//! |---|---|
//! | 0x01 (+ 0x2D bit 1) | horizontal display end, in characters of 8 pixels |
//! | 0x12 (+ 0x07 bits 1, 6, 0x25 bit 1) | vertical display end |
//! | 0x13 (+ 0x19 bits 7–5) | the pitch, in 8-byte units |
//! | 0x28 bits 1–0 | pixel depth: 1 = 8, 2 = 16, 3 = 32 bits |
//!
//! Reference: the VGA CRTC register set; envytools "NV CRTC extended
//! registers".

use crate::Nv2a;

/// A display mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mode {
    /// Pixels per line.
    pub width: u32,
    /// Lines.
    pub height: u32,
    /// Bytes from one line to the next.
    pub pitch: u32,
    /// Bits per pixel: 8, 16 or 32.
    pub depth: u32,
}

/// A picture as RGB bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Three bytes per pixel, row by row.
    pub rgb: Vec<u8>,
}

impl Nv2a {
    /// The display mode the CRTC is programmed for; `None` until it is.
    #[must_use]
    pub fn mode(&self) -> Option<Mode> {
        let c = |i| u32::from(self.crtc(i));
        let width = ((c(0x01) | (c(0x2D) & 2) << 7) + 1) * 8;
        let height =
            (c(0x12) | (c(0x07) & 2) << 7 | (c(0x07) & 0x40) << 3 | (c(0x25) & 2) << 9) + 1;
        let pitch = (c(0x13) | (c(0x19) & 0xE0) << 3) * 8;
        let depth = match c(0x28) & 3 {
            1 => 8,
            2 => 16,
            3 => 32,
            _ => return None,
        };
        (width > 8 && height > 1 && pitch >= width * depth / 8).then_some(Mode {
            width,
            height,
            pitch,
            depth,
        })
    }

    /// The scanned-out picture (16-bit pixels are R5G6B5, 8-bit ones
    /// greyscale until the palette is modelled).
    #[must_use]
    pub fn picture(&self, ram: &[u8]) -> Option<Picture> {
        let m = self.mode()?;
        let mut rgb = Vec::with_capacity((m.width * m.height * 3) as usize);
        for y in 0..m.height {
            let row = self.framebuffer() as usize + (y * m.pitch) as usize;
            for x in 0..m.width as usize {
                let at = row + x * (m.depth / 8) as usize;
                let px = |n: usize| ram.get(at + n).copied().unwrap_or(0);
                match m.depth {
                    32 => rgb.extend([px(2), px(1), px(0)]),
                    16 => {
                        let v = u16::from_le_bytes([px(0), px(1)]);
                        let r = ((v >> 11) & 0x1F) as u8;
                        let g = ((v >> 5) & 0x3F) as u8;
                        let b = (v & 0x1F) as u8;
                        rgb.extend([r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2]);
                    }
                    _ => rgb.extend([px(0); 3]),
                }
            }
        }
        Some(Picture { width: m.width, height: m.height, rgb })
    }
}

impl Picture {
    /// The picture as a PNG file (8-bit RGB, stored without compression:
    /// simple, and screenshots are for looking at, not keeping).
    #[must_use]
    pub fn to_png(&self) -> Vec<u8> {
        let mut raw = Vec::with_capacity(self.rgb.len() + self.height as usize);
        for row in self.rgb.chunks(self.width as usize * 3) {
            raw.push(0); // filter: none
            raw.extend_from_slice(row);
        }
        let mut z = vec![0x78, 0x01];
        let blocks: Vec<&[u8]> = raw.chunks(0xFFFF).collect();
        for (i, block) in blocks.iter().enumerate() {
            z.push(u8::from(i + 1 == blocks.len()));
            let n = block.len() as u16;
            z.extend(n.to_le_bytes());
            z.extend((!n).to_le_bytes());
            z.extend_from_slice(block);
        }
        z.extend(adler32(&raw).to_be_bytes());

        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend(self.width.to_be_bytes());
        ihdr.extend(self.height.to_be_bytes());
        ihdr.extend([8, 2, 0, 0, 0]);
        chunk(&mut png, b"IHDR", &ihdr);
        chunk(&mut png, b"IDAT", &z);
        chunk(&mut png, b"IEND", &[]);
        png
    }
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend_from_slice(kind);
    png.extend_from_slice(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    b << 16 | a
}

#[cfg(test)]
mod tests {
    use super::{Picture, adler32, crc32};

    #[test]
    fn checksums() {
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn png_structure() {
        let p = Picture { width: 2, height: 1, rgb: vec![255, 0, 0, 0, 255, 0] };
        let png = p.to_png();
        assert!(png.starts_with(b"\x89PNG"));
        assert!(png.ends_with(&[0xAE, 0x42, 0x60, 0x82]));
    }
}
