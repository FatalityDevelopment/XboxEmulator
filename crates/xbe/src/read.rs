//! Little-endian field readers that return `None` past the end of the data.

/// The `u16` at `offset`.
pub(crate) fn u16_at(data: &[u8], offset: usize) -> Option<u16> {
    let bytes = data.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// The `u32` at `offset`.
pub(crate) fn u32_at(data: &[u8], offset: usize) -> Option<u32> {
    let bytes = data.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// An ASCII string of at most `bytes.len()` bytes, ending at the first NUL.
pub(crate) fn ascii(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    bytes[..end]
        .iter()
        .map(|&b| if b.is_ascii_graphic() || b == b' ' { b as char } else { '?' })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{ascii, u16_at, u32_at};

    #[test]
    fn reads_little_endian_and_stops_at_the_end() {
        let data = [0x78, 0x56, 0x34, 0x12];
        assert_eq!(u32_at(&data, 0), Some(0x1234_5678));
        assert_eq!(u16_at(&data, 2), Some(0x1234));
        assert_eq!(u32_at(&data, 1), None);
        assert_eq!(u16_at(&data, usize::MAX), None);
    }

    #[test]
    fn ascii_stops_at_nul_and_masks_control_bytes() {
        assert_eq!(ascii(b"XAPILIB\0"), "XAPILIB");
        assert_eq!(ascii(b"D3D8\x01\0\0\0"), "D3D8?");
    }
}
