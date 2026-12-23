//! The vertex program unit: 136 slots of 128-bit microcode, 192 constant
//! vectors, 12 temporaries, the address register a0.x, and an interpreter.
//!
//! Each instruction pairs a MAC operation (on inputs A, B, C) with an ILU
//! operation (on input C). Fields, as (dword, first bit, width):
//!
//! | Field | Where | Meaning |
//! |---|---|---|
//! | ILU | 1, 25, 3 | NOP MOV RCP RCC RSQ EXP LOG LIT |
//! | MAC | 1, 21, 4 | NOP MOV MUL ADD MAD DP3 DPH DP4 DST MIN MAX SLT SGE ARL |
//! | CONST | 1, 13, 8 | the constant the C-muxed inputs read |
//! | V | 1, 9, 4 | the input register the V-muxed inputs read |
//! | A: neg, swizzle x y z w, R, mux | 1:8; 1:6,4,2,0; 2:28 (4); 2:26 (2) | |
//! | B: neg, swizzle, R, mux | 2:25; 2:23,21,19,17; 2:13 (4); 2:11 (2) | |
//! | C: neg, swizzle, R, mux | 2:10; 2:8,6,4,2; 2:0 (2 high) + 3:30 (2 low); 3:28 (2) | |
//! | MAC mask, R | 3, 24, 4; 3, 20, 4 | the MAC's temporary write (x in bit 3) |
//! | ILU mask | 3, 16, 4 | the ILU's temporary write |
//! | O mask, ORB, address, mux | 3:12 (4); 3:11; 3:3 (8); 3:2 | an output (ORB 1) or constant (ORB 0) write, from the MAC (mux 0) or ILU (1) |
//! | A0X | 3, 1, 1 | constant reads are relative to a0.x |
//! | FINAL | 3, 0, 1 | the last instruction |
//!
//! Muxes: 1 a temporary, 2 an input, 3 a constant. When the ILU is paired
//! with a MAC operation (any but NOP, even one that writes only an output),
//! the ILU's temporary write goes to R1. R12 reads as oPos. Output
//! addresses match the attribute slots: 0 oPos, 3 oD0, 4 oD1, 5 oFog,
//! 6 oPts, 7 oB0, 8 oB1, 9–12 oT0–oT3.
//!
//! This is the Xbox vertex shader microcode layout as Cxbx-Reloaded and
//! xemu decode it; check it against xemu's `vsh.c` when a program
//! misbehaves.
//!
//! | Method | Name |
//! |---|---|
//! | 0x0B00–0x0B7C | SET_TRANSFORM_PROGRAM: words into the loading slot |
//! | 0x0B80–0x0BFC | SET_TRANSFORM_CONSTANT: floats into the loading constant |
//! | 0x1E9C | SET_TRANSFORM_PROGRAM_LOAD |
//! | 0x1EA0 | SET_TRANSFORM_PROGRAM_START |
//! | 0x1EA4 | SET_TRANSFORM_CONSTANT_LOAD |
//!
//! Fixed-function state lives in the same constant file, at fixed rows
//! (the "XF context"), so programs can read it: Xbox programs end by
//! scaling the position with the viewport rows (D3D's c[-38] and c[-37]).
//! These methods write their rows and still reach the fixed-function path:
//!
//! | Method | Name | Rows |
//! |---|---|---|
//! | 0x0440 | SET_PROJECTION_MATRIX | 4–7 |
//! | 0x0480 | SET_MODEL_VIEW_MATRIX (4 matrices) | 8 + 8n … |
//! | 0x0580 | SET_INVERSE_MODEL_VIEW_MATRIX (4) | 12 + 8n … |
//! | 0x0680 | SET_COMPOSITE_MATRIX | 0–3 |
//! | 0x06C0 | SET_TEXTURE_MATRIX (4) | 68 + 8n … |
//! | 0x0840 | SET_TEXGEN_PLANE_S/T/R/Q (4 units) | 64 + 8n … |
//! | 0x09D0 | SET_FOG_PLANE | 57 |
//! | 0x0A50 | SET_EYE_POSITION | 56 |
//! | 0x0AF0 | SET_VIEWPORT_SCALE | 58 |
//! | 0x0A20 | SET_VIEWPORT_OFFSET | 59 |

/// Program slots.
pub(crate) const SLOTS: usize = 136;
/// Constant vectors.
pub(crate) const CONSTANTS: usize = 192;
/// Input and output registers.
pub(crate) const REGISTERS: usize = 16;

/// A 4-vector.
type V4 = [f32; 4];

/// One field of an instruction.
fn field(ins: &[u32; 4], dword: usize, start: u32, bits: u32) -> u32 {
    (ins[dword] >> start) & ((1 << bits) - 1)
}

/// The vertex program unit.
#[derive(Debug, Clone)]
pub(crate) struct VertexProgram {
    code: Box<[[u32; 4]; SLOTS]>,
    load: usize,
    word: usize,
    start: usize,
    constants: Box<[V4; CONSTANTS]>,
    const_load: usize,
    const_word: usize,
    /// The program and the constants for host renderers, shared until they
    /// change (not saved).
    code_shared: Option<std::sync::Arc<Vec<[u32; 4]>>>,
    constants_shared: Option<std::sync::Arc<Vec<V4>>>,
}

impl Default for VertexProgram {
    fn default() -> Self {
        let mut constants = Box::new([[0.0; 4]; CONSTANTS]);
        // The composite matrix: the identity until a driver sets one.
        for (i, row) in constants.iter_mut().enumerate().take(4) {
            row[i] = 1.0;
        }
        Self {
            code: Box::new([[0; 4]; SLOTS]),
            load: 0,
            word: 0,
            start: 0,
            constants,
            const_load: 0,
            const_word: 0,
            code_shared: None,
            constants_shared: None,
        }
    }
}

impl VertexProgram {
    /// The program (from its start slot to its final instruction) and the
    /// constants, for diagnostics.
    pub(crate) fn snapshot(&self) -> (usize, Vec<[u32; 4]>, Vec<V4>) {
        let mut code = Vec::new();
        for ins in self.code.iter().skip(self.start) {
            code.push(*ins);
            if ins[3] & 1 != 0 {
                break;
            }
        }
        (self.start, code, self.constants.to_vec())
    }

    /// The program from its start to its final instruction, shared.
    pub(crate) fn code_shared(&mut self) -> std::sync::Arc<Vec<[u32; 4]>> {
        let start = self.start;
        let code = &self.code;
        self.code_shared
            .get_or_insert_with(|| {
                let mut out = Vec::new();
                for ins in code.iter().skip(start) {
                    out.push(*ins);
                    if ins[3] & 1 != 0 {
                        break;
                    }
                }
                std::sync::Arc::new(out)
            })
            .clone()
    }

    /// The constant memory, which holds the fixed-function matrices too.
    pub(crate) fn constants(&self) -> &[V4; CONSTANTS] {
        &self.constants
    }

    /// The constants, shared.
    pub(crate) fn constants_shared(&mut self) -> std::sync::Arc<Vec<V4>> {
        let constants = &self.constants;
        self.constants_shared.get_or_insert_with(|| std::sync::Arc::new(constants.to_vec())).clone()
    }

    /// Whether the program writes a constant (an output write to a
    /// constant rather than an output register).
    pub(crate) fn writes_constants(&mut self) -> bool {
        self.code_shared().iter().any(|ins| field(ins, 3, 12, 4) != 0 && field(ins, 3, 11, 1) == 0)
    }

    /// The constant row and component a fixed-function method writes.
    fn xf_context(method: u32) -> Option<(usize, usize)> {
        // A block of `count` words from `base` into `row0`: one row per four
        // words, matrices `stride` rows apart every sixteen.
        let block = |base: u32, count: u32, row0: usize, stride: usize| {
            let slot = (method.checked_sub(base)? / 4) as usize;
            (slot < count as usize).then(|| (row0 + slot / 16 * stride + slot % 16 / 4, slot % 4))
        };
        block(0x0440, 16, 4, 0)
            .or_else(|| block(0x0480, 64, 8, 8))
            .or_else(|| block(0x0580, 64, 12, 8))
            .or_else(|| block(0x0680, 16, 0, 0))
            .or_else(|| block(0x06C0, 64, 68, 8))
            .or_else(|| block(0x0840, 64, 64, 8))
            .or_else(|| block(0x09D0, 4, 57, 0))
            .or_else(|| block(0x0A50, 4, 56, 0))
            .or_else(|| block(0x0AF0, 4, 58, 0))
            .or_else(|| block(0x0A20, 4, 59, 0))
    }

    /// A program or constant method; false if it is neither (fixed-function
    /// methods that also land in the constants return false, so the rest
    /// of PGRAPH sees them too).
    pub(crate) fn method(&mut self, method: u32, v: u32) -> bool {
        if let Some((row, i)) = Self::xf_context(method) {
            self.constants[row][i] = f32::from_bits(v);
            self.constants_shared = None;
            return false;
        }
        match method {
            0x0B00..=0x0B7C => {
                if let Some(slot) = self.code.get_mut(self.load) {
                    slot[self.word] = v;
                    self.code_shared = None;
                }
                self.word += 1;
                if self.word == 4 {
                    self.word = 0;
                    self.load += 1;
                }
            }
            0x0B80..=0x0BFC => {
                if let Some(c) = self.constants.get_mut(self.const_load) {
                    c[self.const_word] = f32::from_bits(v);
                    self.constants_shared = None;
                }
                self.const_word += 1;
                if self.const_word == 4 {
                    self.const_word = 0;
                    self.const_load += 1;
                }
            }
            0x1E9C => {
                self.load = v as usize;
                self.word = 0;
            }
            0x1EA0 => {
                self.start = v as usize;
                self.code_shared = None;
            }
            0x1EA4 => {
                self.const_load = v as usize;
                self.const_word = 0;
            }
            _ => return false,
        }
        true
    }

    /// Runs the program on one vertex's inputs; returns the outputs.
    pub(crate) fn run(&mut self, inputs: &[V4; REGISTERS]) -> [V4; REGISTERS] {
        let mut out = [[0.0, 0.0, 0.0, 1.0]; REGISTERS];
        let mut r = [[0.0; 4]; 12];
        let mut a0 = 0i32;
        for slot in self.start..SLOTS {
            let ins = self.code[slot];
            let f = |d, s, b| field(&ins, d, s, b);
            let constant = {
                let base = f(1, 13, 8) as i32;
                let index = if f(3, 1, 1) != 0 { base + a0 } else { base };
                index.clamp(0, CONSTANTS as i32 - 1) as usize
            };
            let vreg = f(1, 9, 4) as usize;
            let read = |neg: u32, swz: [u32; 4], reg: usize, mux: u32| -> V4 {
                let src = match mux {
                    1 if reg == 12 => out[0],
                    1 => r.get(reg).copied().unwrap_or([0.0; 4]),
                    2 => inputs[vreg],
                    3 => self.constants[constant],
                    _ => [0.0; 4],
                };
                let v: V4 = std::array::from_fn(|i| src[swz[i] as usize]);
                if neg != 0 { v.map(|x| -x) } else { v }
            };
            let a = read(
                f(1, 8, 1),
                [f(1, 6, 2), f(1, 4, 2), f(1, 2, 2), f(1, 0, 2)],
                f(2, 28, 4) as usize,
                f(2, 26, 2),
            );
            let b = read(
                f(2, 25, 1),
                [f(2, 23, 2), f(2, 21, 2), f(2, 19, 2), f(2, 17, 2)],
                f(2, 13, 4) as usize,
                f(2, 11, 2),
            );
            let c_reg = (f(2, 0, 2) << 2 | f(3, 30, 2)) as usize;
            let c = read(
                f(2, 10, 1),
                [f(2, 8, 2), f(2, 6, 2), f(2, 4, 2), f(2, 2, 2)],
                c_reg,
                f(3, 28, 2),
            );

            let (mac, ilu) = (f(1, 21, 4), f(1, 25, 3));
            let mac_result = Self::mac(mac, a, b, c);
            if mac == 13 {
                a0 = a[0].floor() as i32;
            }
            let ilu_result = Self::ilu(ilu, c);

            let write = |dst: &mut V4, mask: u32, v: V4| {
                for (i, d) in dst.iter_mut().enumerate() {
                    if mask & (8 >> i) != 0 {
                        *d = v[i];
                    }
                }
            };
            let out_r = f(3, 20, 4) as usize;
            let (mac_mask, ilu_mask) = (f(3, 24, 4), f(3, 16, 4));
            if mac != 0 && mac != 13 && mac_mask != 0 {
                if out_r == 12 {
                    write(&mut out[0], mac_mask, mac_result);
                } else if let Some(t) = r.get_mut(out_r) {
                    write(t, mac_mask, mac_result);
                }
            }
            if ilu != 0 && ilu_mask != 0 {
                let target = if mac != 0 { 1 } else { out_r };
                if target == 12 {
                    write(&mut out[0], ilu_mask, ilu_result);
                } else if let Some(t) = r.get_mut(target) {
                    write(t, ilu_mask, ilu_result);
                }
            }
            let o_mask = f(3, 12, 4);
            if o_mask != 0 {
                let value = if f(3, 2, 1) == 0 { mac_result } else { ilu_result };
                let address = f(3, 3, 8) as usize;
                if f(3, 11, 1) != 0 {
                    if let Some(o) = out.get_mut(address) {
                        write(o, o_mask, value);
                    }
                } else if let Some(k) = self.constants.get_mut(address) {
                    // A constant write (context write enable is not modelled).
                    write(k, o_mask, value);
                    self.constants_shared = None;
                }
            }
            if f(3, 0, 1) != 0 {
                break;
            }
        }
        out
    }

    fn mac(op: u32, a: V4, b: V4, c: V4) -> V4 {
        let dot = |n: usize| (0..n).map(|i| a[i] * b[i]).sum::<f32>();
        let each = |g: &dyn Fn(f32, f32) -> f32| std::array::from_fn(|i| g(a[i], b[i]));
        match op {
            1 => a,
            2 => each(&|x, y| x * y),
            3 => std::array::from_fn(|i| a[i] + c[i]),
            4 => std::array::from_fn(|i| a[i] * b[i] + c[i]),
            5 => [dot(3); 4],
            6 => [dot(3) + b[3]; 4],
            7 => [dot(4); 4],
            8 => [1.0, a[1] * b[1], a[2], b[3]],
            9 => each(&f32::min),
            10 => each(&f32::max),
            11 => each(&|x, y| f32::from(u8::from(x < y))),
            12 => each(&|x, y| f32::from(u8::from(x >= y))),
            13 => a,
            _ => [0.0; 4],
        }
    }

    fn ilu(op: u32, c: V4) -> V4 {
        let x = c[0];
        match op {
            1 => c,
            2 => [1.0 / x; 4],
            3 => {
                let r = 1.0 / x;
                let m = r.abs().clamp(5.421_011e-20, 1.844_674_4e19);
                [m.copysign(r); 4]
            }
            4 => [1.0 / x.abs().sqrt(); 4],
            5 => [x.floor().exp2(), x - x.floor(), x.exp2(), 1.0],
            6 => {
                let e = x.abs().log2().floor();
                [e, x.abs() / e.exp2(), x.abs().log2(), 1.0]
            }
            7 => {
                // LIT: c.x = N·L, c.y = N·H, c.w = the power.
                let (d, h, p) = (c[0].max(0.0), c[1].max(0.0), c[3].clamp(-128.0, 128.0));
                [1.0, d, if d > 0.0 { h.powf(p) } else { 0.0 }, 1.0]
            }
            _ => [0.0; 4],
        }
    }
}

/// Disassembles vertex program microcode, one line per instruction: the
/// MAC operation, then the paired ILU one after "+", each with its
/// destinations (temporaries, an output `o[n]` or a constant write `c[n]`)
/// and sources (`R`, `v`, `c`, `c[a0.x+n]`, negation and swizzles).
#[must_use]
pub fn disassemble(code: &[[u32; 4]]) -> Vec<String> {
    const MAC: [&str; 14] = [
        "NOP", "MOV", "MUL", "ADD", "MAD", "DP3", "DPH", "DP4", "DST", "MIN", "MAX", "SLT", "SGE",
        "ARL",
    ];
    const ILU: [&str; 8] = ["NOP", "MOV", "RCP", "RCC", "RSQ", "EXP", "LOG", "LIT"];
    const OUT: [&str; 13] = [
        "oPos", "o1", "o2", "oD0", "oD1", "oFog", "oPts", "oB0", "oB1", "oT0", "oT1", "oT2", "oT3",
    ];
    let mask = |m: u32| -> String {
        if m == 0xF {
            return String::new();
        }
        let s: String =
            "xyzw".chars().enumerate().filter(|(i, _)| m & (8 >> i) != 0).map(|(_, c)| c).collect();
        format!(".{s}")
    };
    code.iter()
        .map(|ins| {
            let f = |d, s, b| field(ins, d, s, b);
            let src = |neg: u32, swz: [u32; 4], reg: u32, mux: u32| -> String {
                let name = match mux {
                    1 if reg == 12 => "oPos".to_owned(),
                    1 => format!("R{reg}"),
                    2 => format!("v{}", f(1, 9, 4)),
                    3 if f(3, 1, 1) != 0 => format!("c[a0.x+{}]", f(1, 13, 8)),
                    3 => format!("c[{}]", f(1, 13, 8)),
                    _ => "?".to_owned(),
                };
                let comps: Vec<char> = swz.iter().map(|&i| b"xyzw"[i as usize] as char).collect();
                let swizzle: String = if comps.iter().all(|&c| c == comps[0]) {
                    format!(".{}", comps[0])
                } else if comps == ['x', 'y', 'z', 'w'] {
                    String::new()
                } else {
                    format!(".{}", comps.iter().collect::<String>())
                };
                format!("{}{name}{swizzle}", if neg != 0 { "-" } else { "" })
            };
            let a = src(
                f(1, 8, 1),
                [f(1, 6, 2), f(1, 4, 2), f(1, 2, 2), f(1, 0, 2)],
                f(2, 28, 4),
                f(2, 26, 2),
            );
            let b = src(
                f(2, 25, 1),
                [f(2, 23, 2), f(2, 21, 2), f(2, 19, 2), f(2, 17, 2)],
                f(2, 13, 4),
                f(2, 11, 2),
            );
            let c = src(
                f(2, 10, 1),
                [f(2, 8, 2), f(2, 6, 2), f(2, 4, 2), f(2, 2, 2)],
                f(2, 0, 2) << 2 | f(3, 30, 2),
                f(3, 28, 2),
            );
            let (mac, ilu) = (f(1, 21, 4), f(1, 25, 3));
            let out_r = f(3, 20, 4);
            let (mac_mask, ilu_mask, o_mask) = (f(3, 24, 4), f(3, 16, 4), f(3, 12, 4));
            let output = |from_ilu: bool| -> Option<String> {
                (o_mask != 0 && (f(3, 2, 1) != 0) == from_ilu).then(|| {
                    let at = f(3, 3, 8);
                    if f(3, 11, 1) != 0 {
                        format!("{}{}", OUT.get(at as usize).copied().unwrap_or("o?"), mask(o_mask))
                    } else {
                        format!("c[{at}]{}", mask(o_mask))
                    }
                })
            };
            let reg = |r: u32| if r == 12 { "oPos".to_owned() } else { format!("R{r}") };
            let mut parts = Vec::new();
            if mac != 0 {
                let mut dst = Vec::new();
                if mac == 13 {
                    dst.push("a0.x".to_owned());
                } else if mac_mask != 0 {
                    dst.push(format!("{}{}", reg(out_r), mask(mac_mask)));
                }
                dst.extend(output(false));
                let args = match mac {
                    1 | 13 => vec![a.clone()],
                    3 => vec![a.clone(), c.clone()],
                    4 => vec![a.clone(), b.clone(), c.clone()],
                    _ => vec![a.clone(), b.clone()],
                };
                parts.push(format!(
                    "{} {}, {}",
                    MAC.get(mac as usize).copied().unwrap_or("MAC?"),
                    dst.join("/"),
                    args.join(", ")
                ));
            }
            if ilu != 0 {
                let mut dst = Vec::new();
                if ilu_mask != 0 {
                    let target = if mac != 0 { 1 } else { out_r };
                    dst.push(format!("{}{}", reg(target), mask(ilu_mask)));
                }
                dst.extend(output(true));
                parts.push(format!("{} {}, {c}", ILU[ilu as usize], dst.join("/")));
            }
            let mut line = if parts.is_empty() { "NOP".to_owned() } else { parts.join(" + ") };
            if f(3, 0, 1) != 0 {
                line.push_str(" (final)");
            }
            line
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod encode {
    //! Builds instructions from the field table above (tests only).

    /// A source operand.
    #[derive(Clone, Copy)]
    pub(crate) struct Src {
        pub(crate) mux: u32,
        pub(crate) reg: u32,
        pub(crate) swz: [u32; 4],
        pub(crate) neg: bool,
    }

    /// A temporary, input or constant read with the identity swizzle.
    pub(crate) const fn r(reg: u32) -> Src {
        Src { mux: 1, reg, swz: [0, 1, 2, 3], neg: false }
    }
    pub(crate) const V: Src = Src { mux: 2, reg: 0, swz: [0, 1, 2, 3], neg: false };
    pub(crate) const C: Src = Src { mux: 3, reg: 0, swz: [0, 1, 2, 3], neg: false };
    pub(crate) const NONE: Src = Src { mux: 0, reg: 0, swz: [0, 1, 2, 3], neg: false };

    /// An instruction.
    #[derive(Clone, Copy)]
    pub(crate) struct Ins {
        pub(crate) mac: u32,
        pub(crate) ilu: u32,
        pub(crate) constant: u32,
        pub(crate) v: u32,
        pub(crate) a: Src,
        pub(crate) b: Src,
        pub(crate) c: Src,
        pub(crate) mac_mask: u32,
        pub(crate) out_r: u32,
        pub(crate) ilu_mask: u32,
        pub(crate) o_mask: u32,
        pub(crate) orb: bool,
        pub(crate) o_addr: u32,
        pub(crate) o_ilu: bool,
        pub(crate) a0x: bool,
        pub(crate) last: bool,
    }

    pub(crate) const NOP: Ins = Ins {
        mac: 0,
        ilu: 0,
        constant: 0,
        v: 0,
        a: NONE,
        b: NONE,
        c: NONE,
        mac_mask: 0,
        out_r: 0,
        ilu_mask: 0,
        o_mask: 0,
        orb: true,
        o_addr: 0,
        o_ilu: false,
        a0x: false,
        last: false,
    };

    /// The four words.
    pub(crate) fn encode(i: &Ins) -> [u32; 4] {
        let mut w = [0u32; 4];
        let mut put =
            |d: usize, start: u32, bits: u32, v: u32| w[d] |= (v & ((1 << bits) - 1)) << start;
        put(1, 25, 3, i.ilu);
        put(1, 21, 4, i.mac);
        put(1, 13, 8, i.constant);
        put(1, 9, 4, i.v);
        put(1, 8, 1, u32::from(i.a.neg));
        for (k, s) in [6, 4, 2, 0].iter().enumerate() {
            put(1, *s, 2, i.a.swz[k]);
        }
        put(2, 28, 4, i.a.reg);
        put(2, 26, 2, i.a.mux);
        put(2, 25, 1, u32::from(i.b.neg));
        for (k, s) in [23, 21, 19, 17].iter().enumerate() {
            put(2, *s, 2, i.b.swz[k]);
        }
        put(2, 13, 4, i.b.reg);
        put(2, 11, 2, i.b.mux);
        put(2, 10, 1, u32::from(i.c.neg));
        for (k, s) in [8, 6, 4, 2].iter().enumerate() {
            put(2, *s, 2, i.c.swz[k]);
        }
        put(2, 0, 2, i.c.reg >> 2);
        put(3, 30, 2, i.c.reg & 3);
        put(3, 28, 2, i.c.mux);
        put(3, 24, 4, i.mac_mask);
        put(3, 20, 4, i.out_r);
        put(3, 16, 4, i.ilu_mask);
        put(3, 12, 4, i.o_mask);
        put(3, 11, 1, u32::from(i.orb));
        put(3, 3, 8, i.o_addr);
        put(3, 2, 1, u32::from(i.o_ilu));
        put(3, 1, 1, u32::from(i.a0x));
        put(3, 0, 1, u32::from(i.last));
        w
    }
}

impl xbox_state::State for VertexProgram {
    fn save(&self, w: &mut xbox_state::Writer) {
        let Self { code, load, word, start, constants, const_load, const_word, .. } = self;
        code.save(w);
        load.save(w);
        word.save(w);
        start.save(w);
        constants.save(w);
        const_load.save(w);
        const_word.save(w);
    }

    fn load(&mut self, r: &mut xbox_state::Reader<'_>) -> Result<(), xbox_state::Error> {
        self.code.load(r)?;
        self.load.load(r)?;
        self.word.load(r)?;
        self.start.load(r)?;
        self.constants.load(r)?;
        self.const_load.load(r)?;
        self.const_word.load(r)?;
        self.code_shared = None;
        self.constants_shared = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::encode::{C, Ins, NOP, V, encode, r};
    use super::{REGISTERS, VertexProgram};

    /// Loads `program` and `constants` and runs it on `inputs`.
    fn run(
        program: &[Ins],
        constants: &[(u32, [f32; 4])],
        inputs: &[(usize, [f32; 4])],
    ) -> [[f32; 4]; REGISTERS] {
        let mut vp = VertexProgram::default();
        vp.method(0x1E9C, 0);
        for ins in program {
            for w in encode(ins) {
                vp.method(0x0B00, w);
            }
        }
        for (k, c) in constants {
            vp.method(0x1EA4, *k);
            for x in c {
                vp.method(0x0B80, x.to_bits());
            }
        }
        let mut regs = [[0.0, 0.0, 0.0, 1.0]; REGISTERS];
        for (i, v) in inputs {
            regs[*i] = *v;
        }
        vp.run(&regs)
    }

    /// `MOV o[addr], src` (all components).
    fn mov_out(addr: u32, v: u32, src: super::encode::Src, last: bool) -> Ins {
        Ins { mac: 1, v, a: src, o_mask: 0xF, o_addr: addr, last, ..NOP }
    }

    #[test]
    fn fixed_function_state_lands_in_the_xf_context_rows() {
        let mut vp = VertexProgram::default();
        for (i, x) in [320.0f32, -240.0, 16_777_215.0, 0.0].iter().enumerate() {
            assert!(!vp.method(0x0AF0 + 4 * i as u32, x.to_bits()), "PGRAPH still sees it");
        }
        for (i, x) in [320.5f32, 240.5, 0.0, 0.0].iter().enumerate() {
            vp.method(0x0A20 + 4 * i as u32, x.to_bits());
        }
        // The second model-view matrix's third row, last column: slot 16 + 11.
        vp.method(0x0480 + 4 * 27, 7.0f32.to_bits());
        vp.method(0x0A50 + 4, 2.0f32.to_bits()); // eye position y
        let (_, _, k) = vp.snapshot();
        assert_eq!(k[58], [320.0, -240.0, 16_777_215.0, 0.0], "viewport scale");
        assert_eq!(k[59], [320.5, 240.5, 0.0, 0.0], "viewport offset");
        assert_eq!(k[8 + 8 + 2][3], 7.0);
        assert_eq!(k[56][1], 2.0);
    }

    #[test]
    fn moves_inputs_to_outputs() {
        let out = run(
            &[mov_out(0, 0, V, false), mov_out(3, 3, V, true)],
            &[],
            &[(0, [1.0, 2.0, 3.0, 4.0]), (3, [0.5; 4])],
        );
        assert_eq!(out[0], [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(out[3], [0.5; 4]);
    }

    #[test]
    fn dp4_transforms_by_constant_rows() {
        // oPos.x = v0 · c0, oPos.y = v0 · c1 (masks x, y).
        let dp4 = |k: u32, mask: u32, last: bool| Ins {
            mac: 7,
            constant: k,
            a: V,
            b: C,
            o_mask: mask,
            o_addr: 0,
            last,
            ..NOP
        };
        let out = run(
            &[dp4(0, 8, false), dp4(1, 4, true)],
            &[(0, [2.0, 0.0, 0.0, 10.0]), (1, [0.0, 3.0, 0.0, 20.0])],
            &[(0, [1.0, 1.0, 0.0, 1.0])],
        );
        assert_eq!(&out[0][..2], &[12.0, 23.0]);
        assert_eq!(&out[0][2..], &[0.0, 1.0], "unmasked components keep their defaults");
    }

    #[test]
    fn mad_with_swizzle_and_negation() {
        // r0 = v0.yxzw * c0 + -c0; oPos = r0.
        let mut a = V;
        a.swz = [1, 0, 2, 3];
        let mut c = C;
        c.neg = true;
        let mad = Ins { mac: 4, a, b: C, c, mac_mask: 0xF, out_r: 0, ..NOP };
        let out =
            run(&[mad, mov_out(0, 0, r(0), true)], &[(0, [2.0; 4])], &[(0, [1.0, 3.0, 5.0, 7.0])]);
        assert_eq!(out[0], [4.0, 0.0, 8.0, 12.0]);
    }

    #[test]
    fn the_ilu_writes_r1_when_the_mac_writes_too() {
        // MAC: r0 = v0; ILU: RCP of c0.x to "r0", redirected to r1.
        let both =
            Ins { mac: 1, ilu: 2, a: V, c: C, mac_mask: 0xF, ilu_mask: 0xF, out_r: 0, ..NOP };
        let out = run(
            &[both, mov_out(3, 0, r(1), false), mov_out(0, 0, r(0), true)],
            &[(0, [4.0, 0.0, 0.0, 0.0])],
            &[(0, [9.0; 4])],
        );
        assert_eq!(out[3], [0.25; 4]);
        assert_eq!(out[0], [9.0; 4]);
    }

    #[test]
    fn a_paired_ilu_writes_r1_even_when_the_mac_writes_only_an_output() {
        // MUL oPos, v0, c0 + RCC "r7".x, c0.x — then oD0 = r1: the
        // reciprocal went to R1, as programs' perspective divides expect.
        let pair = Ins {
            mac: 2,
            ilu: 3,
            a: V,
            b: C,
            c: C,
            ilu_mask: 0x8,
            out_r: 7,
            o_mask: 0xF,
            o_addr: 0,
            ..NOP
        };
        let out = run(
            &[pair, mov_out(3, 0, r(1), false), mov_out(4, 0, r(7), true)],
            &[(0, [2.0, 0.0, 0.0, 0.0])],
            &[(0, [3.0; 4])],
        );
        assert_eq!(out[0], [6.0, 0.0, 0.0, 0.0]);
        assert_eq!(out[3][0], 0.5, "R1.x = 1 / c0.x");
        assert_eq!(out[4], [0.0; 4], "R7 untouched");
    }

    #[test]
    fn disassembles_paired_operations() {
        // MUL oPos.xyz, v0, c[58] + RCC R1.x, oPos.w (final).
        let mut c = C;
        c.reg = 12;
        c.mux = 1;
        c.swz = [3, 3, 3, 3];
        let pair = Ins {
            mac: 2,
            ilu: 3,
            constant: 58,
            a: V,
            b: C,
            c,
            ilu_mask: 0x8,
            out_r: 7,
            o_mask: 0xE,
            o_addr: 0,
            last: true,
            ..NOP
        };
        assert_eq!(
            super::disassemble(&[encode(&pair)]),
            ["MUL oPos.xyz, v0, c[58] + RCC R1.x, oPos.w (final)"]
        );
    }

    #[test]
    fn arl_makes_constant_reads_relative() {
        let arl = Ins { mac: 13, a: V, ..NOP };
        let rel =
            Ins { mac: 1, a: C, constant: 1, a0x: true, o_mask: 0xF, o_addr: 0, last: true, ..NOP };
        let out = run(&[arl, rel], &[(3, [7.0; 4])], &[(0, [2.5, 0.0, 0.0, 0.0])]);
        assert_eq!(out[0], [7.0; 4], "c[a0.x + 1] = c[3]");
    }

    #[test]
    fn final_stops_and_r12_is_opos() {
        let to_r12 = Ins { mac: 1, a: V, mac_mask: 0xF, out_r: 12, last: true, ..NOP };
        let never = mov_out(0, 3, V, true);
        let out = run(&[to_r12, never], &[], &[(0, [6.0; 4]), (3, [1.0; 4])]);
        assert_eq!(out[0], [6.0; 4]);
    }
}
