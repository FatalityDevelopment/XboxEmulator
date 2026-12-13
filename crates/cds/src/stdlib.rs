//! The standard library, built in: x86 routines a patch can include
//! (`include "StdLib/stdlib.cds"`). They follow the cdecl convention
//! (arguments on the stack, the caller pops them, the result in EAX, EBX,
//! ESI, EDI and EBP kept), so game code can call them too, and are emitted
//! where they are included: give them an `address` of their own.
//!
//! | File | Functions |
//! |---|---|
//! | `mem.cds` | `memcpy(dst, src, count)`, `memset(dst, value, count)` |
//! | `string.cds` | `strlen(s)` |
//! | `stdlib.cds` | all of the above |

const FILES: [(&str, &str); 3] = [
    ("stdlib.cds", include_str!("stdlib/stdlib.cds")),
    ("mem.cds", include_str!("stdlib/mem.cds")),
    ("string.cds", include_str!("stdlib/string.cds")),
];

/// A standard library file by name (ignoring case): its name and text.
pub(crate) fn file(name: &str) -> Option<(&'static str, &'static str)> {
    let name = name.replace('\\', "/");
    FILES.iter().find(|(n, _)| n.eq_ignore_ascii_case(&name)).copied()
}

/// Every file's name.
pub fn names() -> impl Iterator<Item = &'static str> {
    FILES.iter().map(|(n, _)| *n)
}
