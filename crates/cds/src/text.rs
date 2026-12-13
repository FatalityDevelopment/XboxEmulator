//! Text helpers shared by the passes.

/// A number: `$hex`, `0xhex`, `0b...` or decimal, optionally negative.
pub(crate) fn try_number(text: &str) -> Option<i64> {
    let t = text.trim();
    let (negative, t) = match t.strip_prefix('-') {
        Some(rest) => (true, rest.trim()),
        None => (false, t),
    };
    let lower = t.to_ascii_lowercase();
    let parse = |digits: &str, radix: u32| {
        if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
            return None;
        }
        i64::from_str_radix(digits, radix).ok()
    };
    let v = if let Some(d) = lower.strip_prefix('$') {
        parse(d, 16)
    } else if let Some(d) = lower.strip_prefix("0x") {
        parse(d, 16)
    } else if let Some(d) = lower.strip_prefix("0b") {
        parse(d, 2)
    } else {
        parse(lower.strip_prefix('+').unwrap_or(&lower), 10)
    }?;
    Some(if negative { -v } else { v })
}

/// Splits at top-level commas (not inside brackets or strings).
pub(crate) fn split_arguments(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    if args.trim().is_empty() {
        return out;
    }
    let (mut depth, mut start, mut quote) = (0i32, 0, false);
    for (i, c) in args.char_indices() {
        match c {
            '"' => quote = !quote,
            _ if quote => {}
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                out.push(args[start..i].trim().to_owned());
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(args[start..].trim().to_owned());
    out
}

/// The first word: up to whitespace or `(`.
pub(crate) fn first_word(text: &str) -> &str {
    let end = text.find(|c: char| c.is_whitespace() || c == '(').unwrap_or(text.len());
    &text[..end]
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Replaces whole identifiers (`[A-Za-z_]\w*` not right after a word
/// character, `.`, `:` or `$`) with what `replace` gives for them; outside
/// `"strings"` when `skip_strings`.
pub(crate) fn replace_identifiers(
    text: &str,
    skip_strings: bool,
    replace: impl Fn(&str) -> Option<String>,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.char_indices().peekable();
    let mut prev: Option<char> = None;
    while let Some((i, c)) = chars.next() {
        if skip_strings && c == '"' {
            // Copy the string through its closing quote.
            out.push(c);
            let mut escaped = false;
            for (_, s) in chars.by_ref() {
                out.push(s);
                if escaped {
                    escaped = false;
                } else if s == '\\' {
                    escaped = true;
                } else if s == '"' {
                    break;
                }
            }
            prev = Some('"');
            continue;
        }
        if is_word(c) {
            let mut end = i + c.len_utf8();
            while let Some(&(j, d)) = chars.peek() {
                if !is_word(d) {
                    break;
                }
                end = j + d.len_utf8();
                chars.next();
            }
            let word = &text[i..end];
            let identifier =
                (c.is_ascii_alphabetic() || c == '_') && !matches!(prev, Some('.' | ':' | '$'));
            match identifier.then(|| replace(word)).flatten() {
                Some(r) => out.push_str(&r),
                None => out.push_str(word),
            }
            prev = word.chars().last();
            continue;
        }
        out.push(c);
        prev = Some(c);
    }
    out
}

/// The folder of a path (`""` for a bare name).
pub(crate) fn dir_of(path: &str) -> &str {
    path.rfind(['/', '\\']).map_or("", |at| &path[..at])
}

/// `name` relative to `dir`, with `.` and `..` resolved, in `dir`'s
/// separators.
pub(crate) fn join_path(dir: &str, name: &str) -> String {
    if dir.is_empty() {
        return name.to_owned();
    }
    let sep = if dir.contains('\\') { '\\' } else { '/' };
    let mut parts: Vec<&str> = Vec::new();
    let joined = format!("{dir}{sep}{name}");
    for p in joined.split(['/', '\\']) {
        match p {
            "." => {}
            "" if !parts.is_empty() => {}
            ".." if parts.len() > 1 => {
                parts.pop();
            }
            _ => parts.push(p),
        }
    }
    parts.join(&sep.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert_eq!(try_number("$10"), Some(16));
        assert_eq!(try_number("-0x10"), Some(-16));
        assert_eq!(try_number("0b101"), Some(5));
        assert_eq!(try_number("42"), Some(42));
        assert_eq!(try_number("r0"), None);
        assert_eq!(try_number("0x"), None);
    }

    #[test]
    fn identifiers_are_whole_words_outside_labels_and_hex() {
        let r = replace_identifiers("add hp, hp, #0x1F ; :hp $hp a.hp \"hp\"", true, |w| {
            (w == "hp").then(|| "r4".to_owned())
        });
        assert_eq!(r, "add r4, r4, #0x1F ; :hp $hp a.hp \"hp\"");
    }

    #[test]
    fn paths() {
        assert_eq!(join_path("C:\\mods\\a", "..\\lib\\x.cds"), "C:\\mods\\lib\\x.cds");
        assert_eq!(join_path("/virtual", "lib/util.cds"), "/virtual/lib/util.cds");
        assert_eq!(dir_of("/virtual/test.cds"), "/virtual");
        assert_eq!(split_arguments("r0, mem[4, 5], \"a,b\""), ["r0", "mem[4, 5]", "\"a,b\""]);
    }
}
