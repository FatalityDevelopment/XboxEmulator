//! Expressions for breakpoint conditions and log messages, as the Console
//! Debug Protocol writes them: C-like operators over registers (by id:
//! `eax`, `esp`, `eflags`), numbers (`42`, `0x10000`, `0b101`) and memory
//! (`u32[0x0012_3456]` at a linear address, `u8[ram:0x100]` in a space;
//! `u8`, `u16`, `u32`, signed `s8`, `s16`, `s32`). Ported from
//! NdsEmulator's.
//!
//! Operators, loosest first: `||`, `&&`, `|`, `^`, `&`, `==` `!=`, `<`
//! `<=` `>` `>=`, `<<` `>>`, `+` `-`, `*` `/` `%`, then unary `-` `!` `~`
//! and parentheses. Values are 64-bit signed, so `s32[...] < 0` works and
//! 32-bit registers compare as their unsigned values; comparisons and
//! logical operators give 0 or 1.

/// A parsed expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Expr(Node);

#[derive(Clone, Debug, PartialEq, Eq)]
enum Node {
    Number(i64),
    Name(String),
    Load { size: u8, signed: bool, space: Option<String>, address: Box<Node> },
    Unary(Unary, Box<Node>),
    Binary(Binary, Box<Node>, Box<Node>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unary {
    Negate,
    Not,
    Invert,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Binary {
    Or,
    And,
    BitOr,
    BitXor,
    BitAnd,
    Equal,
    NotEqual,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    ShiftLeft,
    ShiftRight,
    Add,
    Subtract,
    Multiply,
    Divide,
    Remainder,
}

/// Binary operators by precedence level, loosest first.
const LEVELS: [&[(&str, Binary)]; 10] = [
    &[("||", Binary::Or)],
    &[("&&", Binary::And)],
    &[("|", Binary::BitOr)],
    &[("^", Binary::BitXor)],
    &[("&", Binary::BitAnd)],
    &[("==", Binary::Equal), ("!=", Binary::NotEqual)],
    &[
        ("<=", Binary::LessOrEqual),
        (">=", Binary::GreaterOrEqual),
        ("<", Binary::Less),
        (">", Binary::Greater),
    ],
    &[("<<", Binary::ShiftLeft), (">>", Binary::ShiftRight)],
    &[("+", Binary::Add), ("-", Binary::Subtract)],
    &[("*", Binary::Multiply), ("/", Binary::Divide), ("%", Binary::Remainder)],
];

/// What an expression reads its names and memory from.
pub(crate) trait Env {
    /// The value of `name` (a register, or a name the context adds).
    fn name(&mut self, name: &str) -> Option<i64>;
    /// `size` bytes, little-endian, at `address` in `space` (`None`: the
    /// CPU's bus).
    fn load(&mut self, space: Option<&str>, address: u64, size: u8) -> Result<u64, String>;
}

impl Expr {
    /// Parses `text`.
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let mut parser = Parser { text: text.as_bytes(), at: 0 };
        let node = parser.binary(0)?;
        parser.skip_space();
        if parser.at < parser.text.len() {
            return Err(format!("unexpected `{}` at {}", &text[parser.at..], parser.at));
        }
        Ok(Self(node))
    }

    /// The names and memory spaces it uses, for checking them up front.
    pub(crate) fn names(&self) -> (Vec<&str>, Vec<&str>) {
        let (mut names, mut spaces) = (Vec::new(), Vec::new());
        self.0.visit(&mut |node| match node {
            Node::Name(name) => names.push(name.as_str()),
            Node::Load { space: Some(space), .. } => spaces.push(space.as_str()),
            _ => {}
        });
        (names, spaces)
    }

    /// Evaluates it in `env`.
    pub(crate) fn eval(&self, env: &mut impl Env) -> Result<i64, String> {
        self.0.eval(env)
    }
}

impl Node {
    fn visit<'a>(&'a self, f: &mut impl FnMut(&'a Node)) {
        f(self);
        match self {
            Node::Number(_) | Node::Name(_) => {}
            Node::Load { address, .. } | Node::Unary(_, address) => address.visit(f),
            Node::Binary(_, a, b) => {
                a.visit(f);
                b.visit(f);
            }
        }
    }

    fn eval(&self, env: &mut impl Env) -> Result<i64, String> {
        Ok(match self {
            Node::Number(n) => *n,
            Node::Name(name) => env.name(name).ok_or_else(|| format!("no register `{name}`"))?,
            Node::Load { size, signed, space, address } => {
                let address = address.eval(env)? as u64;
                let raw = env.load(space.as_deref(), address, *size)?;
                let bits = u32::from(*size) * 8;
                if *signed { ((raw << (64 - bits)) as i64) >> (64 - bits) } else { raw as i64 }
            }
            Node::Unary(op, a) => {
                let a = a.eval(env)?;
                match op {
                    Unary::Negate => a.wrapping_neg(),
                    Unary::Not => i64::from(a == 0),
                    Unary::Invert => !a,
                }
            }
            // Short-circuit, so `r0 != 0 && u32[r0] == 1` reads nothing
            // through a null pointer.
            Node::Binary(Binary::And, a, b) => i64::from(a.eval(env)? != 0 && b.eval(env)? != 0),
            Node::Binary(Binary::Or, a, b) => i64::from(a.eval(env)? != 0 || b.eval(env)? != 0),
            Node::Binary(op, a, b) => {
                let (a, b) = (a.eval(env)?, b.eval(env)?);
                match op {
                    Binary::BitOr => a | b,
                    Binary::BitXor => a ^ b,
                    Binary::BitAnd => a & b,
                    Binary::Equal => i64::from(a == b),
                    Binary::NotEqual => i64::from(a != b),
                    Binary::Less => i64::from(a < b),
                    Binary::LessOrEqual => i64::from(a <= b),
                    Binary::Greater => i64::from(a > b),
                    Binary::GreaterOrEqual => i64::from(a >= b),
                    Binary::ShiftLeft => (a as u64).checked_shl(b as u32).unwrap_or(0) as i64,
                    Binary::ShiftRight => (a as u64).checked_shr(b as u32).unwrap_or(0) as i64,
                    Binary::Add => a.wrapping_add(b),
                    Binary::Subtract => a.wrapping_sub(b),
                    Binary::Multiply => a.wrapping_mul(b),
                    Binary::Divide | Binary::Remainder if b == 0 => {
                        return Err("division by zero".into());
                    }
                    Binary::Divide => a.wrapping_div(b),
                    Binary::Remainder => a.wrapping_rem(b),
                    Binary::And | Binary::Or => unreachable!("short-circuited above"),
                }
            }
        })
    }
}

struct Parser<'t> {
    text: &'t [u8],
    at: usize,
}

impl Parser<'_> {
    fn skip_space(&mut self) {
        while self.text.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1;
        }
    }

    /// Takes `token` if it comes next.
    fn eat(&mut self, token: &str) -> bool {
        self.skip_space();
        if self.text[self.at..].starts_with(token.as_bytes()) {
            self.at += token.len();
            true
        } else {
            false
        }
    }

    fn error(&self, what: &str) -> String {
        match self.text.get(self.at) {
            Some(_) => format!("{what} at {}", self.at),
            None => format!("{what} at the end"),
        }
    }

    /// Operators of `level` and tighter.
    fn binary(&mut self, level: usize) -> Result<Node, String> {
        let Some(ops) = LEVELS.get(level) else { return self.unary() };
        let mut left = self.binary(level + 1)?;
        'more: loop {
            for &(token, op) in *ops {
                // `|` and `&` are not the first half of `||` and `&&`, nor
                // `<` of `<<`.
                let longer = |p: &Self| {
                    let rest = &p.text[p.at..];
                    LEVELS.iter().flat_map(|l| l.iter()).any(|&(t, _)| {
                        t.len() > token.len()
                            && t.starts_with(token)
                            && rest.starts_with(t.as_bytes())
                    })
                };
                self.skip_space();
                if !longer(self) && self.eat(token) {
                    let right = self.binary(level + 1)?;
                    left = Node::Binary(op, Box::new(left), Box::new(right));
                    continue 'more;
                }
            }
            return Ok(left);
        }
    }

    fn unary(&mut self) -> Result<Node, String> {
        for (token, op) in [("-", Unary::Negate), ("!", Unary::Not), ("~", Unary::Invert)] {
            if self.eat(token) {
                return Ok(Node::Unary(op, Box::new(self.unary()?)));
            }
        }
        self.atom()
    }

    fn atom(&mut self) -> Result<Node, String> {
        self.skip_space();
        if self.eat("(") {
            let node = self.binary(0)?;
            if !self.eat(")") {
                return Err(self.error("expected `)`"));
            }
            return Ok(node);
        }
        let start = self.at;
        let Some(&first) = self.text.get(start) else {
            return Err(self.error("expected a value"));
        };
        if first.is_ascii_digit() {
            return self.number();
        }
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return Err(self.error("expected a value"));
        }
        while self.text.get(self.at).is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'_') {
            self.at += 1;
        }
        let name = String::from_utf8_lossy(&self.text[start..self.at]).to_ascii_lowercase();
        let load = match name.as_str() {
            "u8" => Some((1, false)),
            "u16" => Some((2, false)),
            "u32" => Some((4, false)),
            "s8" => Some((1, true)),
            "s16" => Some((2, true)),
            "s32" => Some((4, true)),
            _ => None,
        };
        match load {
            Some((size, signed)) if self.eat("[") => {
                let space = self.space();
                let address = self.binary(0)?;
                if !self.eat("]") {
                    return Err(self.error("expected `]`"));
                }
                Ok(Node::Load { size, signed, space, address: Box::new(address) })
            }
            _ => Ok(Node::Name(name)),
        }
    }

    /// A `space:` prefix inside a load's brackets, if there is one.
    fn space(&mut self) -> Option<String> {
        self.skip_space();
        let rest = &self.text[self.at..];
        let length = rest
            .iter()
            .take_while(|&&c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
            .count();
        let spaces = rest[length..].iter().take_while(|c| c.is_ascii_whitespace()).count();
        if length == 0 || !rest[length + spaces..].starts_with(b":") || rest[0].is_ascii_digit() {
            return None;
        }
        let space = String::from_utf8_lossy(&rest[..length]).to_ascii_lowercase();
        self.at += length + spaces + 1;
        Some(space)
    }

    fn number(&mut self) -> Result<Node, String> {
        let start = self.at;
        while self.text.get(self.at).is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'_') {
            self.at += 1;
        }
        let text: String = String::from_utf8_lossy(&self.text[start..self.at])
            .chars()
            .filter(|&c| c != '_')
            .collect();
        let lower = text.to_ascii_lowercase();
        let parsed = if let Some(hex) = lower.strip_prefix("0x") {
            u64::from_str_radix(hex, 16)
        } else if let Some(binary) = lower.strip_prefix("0b") {
            u64::from_str_radix(binary, 2)
        } else {
            lower.parse()
        };
        parsed.map(|n| Node::Number(n as i64)).map_err(|_| format!("bad number `{text}`"))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    struct Fake(HashMap<&'static str, i64>);

    impl Env for Fake {
        fn name(&mut self, name: &str) -> Option<i64> {
            self.0.get(name).copied()
        }

        fn load(&mut self, space: Option<&str>, address: u64, size: u8) -> Result<u64, String> {
            match (space, address) {
                (None, 0x100) => Ok(0xFFFF_FFFE & (u64::MAX >> (64 - 8 * u32::from(size)))),
                (Some("main-ram"), 4) => Ok(7),
                _ => Err(format!("nothing at {address:#x}")),
            }
        }
    }

    fn eval(text: &str) -> Result<i64, String> {
        let mut env = Fake(HashMap::from([("r0", 5), ("sp", 0x0300_0000), ("cpsr", 0x1F)]));
        Expr::parse(text)?.eval(&mut env)
    }

    #[test]
    fn precedence_and_operators() {
        assert_eq!(eval("1 + 2 * 3"), Ok(7));
        assert_eq!(eval("(1 + 2) * 3"), Ok(9));
        assert_eq!(eval("1 << 4 | 1"), Ok(17));
        assert_eq!(eval("6 & 3 ^ 1"), Ok(3));
        assert_eq!(eval("r0 == 5 && sp >= 0x0300_0000"), Ok(1));
        assert_eq!(eval("r0 < 5 || !r0"), Ok(0));
        assert_eq!(eval("-r0 + ~0 + 10 % 4"), Ok(-4));
        assert_eq!(eval("0b101 != 5"), Ok(0));
        assert_eq!(eval("(cpsr & 0x1F) == 0x1f"), Ok(1));
        assert_eq!(eval("r0 / 0"), Err("division by zero".into()));
    }

    #[test]
    fn memory_loads() {
        assert_eq!(eval("u32[0x100]"), Ok(0xFFFF_FFFE));
        assert_eq!(eval("s32[0x100]"), Ok(-2));
        assert_eq!(eval("u8[0x80 + 0x80]"), Ok(0xFE));
        assert_eq!(eval("s16[0x100] < 0"), Ok(1));
        assert_eq!(eval("u32[main-ram:4] == 7"), Ok(1));
        assert_eq!(eval("u32[main-ram : 2 + 2]"), Ok(7));
        assert!(eval("u32[0x200]").is_err());
        // Short-circuit: the load is never made.
        assert_eq!(eval("r0 == 0 && u32[0x200] == 1"), Ok(0));
    }

    #[test]
    fn errors_and_names() {
        assert!(Expr::parse("").is_err());
        assert!(Expr::parse("1 +").is_err());
        assert!(Expr::parse("(1").is_err());
        assert!(Expr::parse("u32[1").is_err());
        assert!(Expr::parse("1 2").is_err());
        assert!(Expr::parse("0xzz").is_err());
        assert_eq!(eval("r16"), Err("no register `r16`".into()));
        let expr = Expr::parse("R0 + u8[vram:lr] + u16[pc]").unwrap();
        assert_eq!(expr.names(), (vec!["r0", "lr", "pc"], vec!["vram"]));
    }
}
