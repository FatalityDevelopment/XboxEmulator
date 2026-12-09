//! `xbox disasm`: disassembles an XBE from its entry point, or a raw binary
//! loaded at a base address.

use xbox_cpu::disassemble;
use xbox_xbe::{MAGIC, Xbe};

/// What to disassemble.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Options {
    /// The file.
    pub(crate) path: String,
    /// Where a raw binary is loaded (ignored for XBEs).
    pub(crate) base: u32,
    /// The address to start at (default: the entry point, or the base).
    pub(crate) start: Option<u32>,
    /// How many instructions (default: to the end, 32 for XBEs).
    pub(crate) count: Option<usize>,
    /// 16-bit code.
    pub(crate) code16: bool,
    /// Print only the instruction text (for scripts).
    pub(crate) plain: bool,
}

/// Runs `xbox disasm`.
pub(crate) fn disasm(o: &Options) -> Result<(), String> {
    let data = std::fs::read(&o.path).map_err(|e| format!("reading {}: {e}", o.path))?;
    let (bytes, start, count): (Vec<u8>, u32, usize) = if data.starts_with(&MAGIC) {
        let xbe = Xbe::new(data).map_err(|e| format!("{}: {e}", o.path))?;
        let start = o.start.unwrap_or(xbe.entry_point());
        let section = xbe
            .sections()
            .iter()
            .find(|s| s.contains(start))
            .ok_or(format!("{start:#010x} is not in a section"))?;
        let skip = (start - section.virtual_address) as usize;
        let bytes = xbe.section_data(section).get(skip..).unwrap_or_default().to_vec();
        (bytes, start, o.count.unwrap_or(32))
    } else {
        let start = o.start.unwrap_or(o.base);
        let skip = start.checked_sub(o.base).ok_or("start is below the base")? as usize;
        let bytes = data.get(skip..).ok_or("start is past the end of the file")?.to_vec();
        (bytes, start, o.count.unwrap_or(usize::MAX))
    };
    let mut at = 0;
    for _ in 0..count {
        if at >= bytes.len() {
            break;
        }
        let address = start.wrapping_add(at as u32);
        let d = disassemble(&bytes[at..], address, !o.code16);
        if o.plain {
            println!("{}", d.text);
        } else {
            let raw: String = bytes[at..at + d.len].iter().map(|b| format!("{b:02x} ")).collect();
            println!("{address:08x}: {raw:<24} {}", d.text);
        }
        at += d.len;
    }
    Ok(())
}
