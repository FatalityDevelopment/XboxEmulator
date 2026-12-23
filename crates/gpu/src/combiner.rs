//! The register combiners: up to eight general stages and a final stage
//! that turn the fragment's colours, texture samples and constants into
//! its colour (NV_register_combiners on NV20 hardware).
//!
//! | Method | Register |
//! |---|---|
//! | 0x0260 + 4i / 0x0AC0 + 4i | stage i's alpha / colour inputs: A (31–24), B, C, D (7–0) |
//! | 0x0AA0 + 4i / 0x1E40 + 4i | stage i's alpha / colour outputs |
//! | 0x0A60 + 4i / 0x0A80 + 4i | stage i's constant colours 0 and 1 (A8R8G8B8) |
//! | 0x1E60 | control: stage count (7–0), mux on spare0.a's MSB (8), factor 0 / 1 per stage (12 / 16; clear: stage 0's for all) |
//! | 0x0288 / 0x028C | final combiner: A B C D / E F G, then flags (7–0): clamp V1+R0 (7), complement V1 (6) and R0 (5) in it |
//! | 0x02A8 | fog colour |
//! | 0x1E20 / 0x1E24 | the final combiner's constant colours 0 and 1 (SET_SPECULAR_FOG_FACTOR) |
//!
//! An input byte: register (3–0), take the alpha (4), mapping (7–5). An
//! output word: CD destination (3–0), AB (7–4), SUM (11–8), CD dot (12),
//! AB dot (13), SUM is a mux (14), operation (17–15: none, bias, ×2,
//! ×2 bias, ×4, –, ÷2), blue to alpha for CD (18) and AB (19).
//!
//! Registers: 0 zero, 1 constant 0, 2 constant 1, 3 fog, 4 primary
//! colour, 5 secondary colour, 8–11 textures 0–3, 12 spare0, 13 spare1;
//! for the final stage only, 14 spare0 + secondary and 15 E × F, and the
//! constants are its own (not the last stage's: Halo's walls came out
//! black from a final combiner reading a stage's constant 0, whose alpha
//! was 0).
//! spare0.alpha starts as texture 0's alpha.
//!
//! Reference: the NV_register_combiners specification; NV097 method
//! names from nxdk's and xemu's `nv2a_regs.h`. Check the bit positions
//! against xemu's `psh.c` when a game's colours look wrong.

/// RGBA, signed where the combiners allow.
type C4 = [f32; 4];

/// The values a fragment brings to the combiners.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Inputs {
    pub(crate) primary: C4,
    pub(crate) secondary: C4,
    pub(crate) textures: [C4; 4],
    /// The fog factor (the fog register's alpha).
    pub(crate) fog: f32,
}

/// An A8R8G8B8 word to RGBA.
fn argb(v: u32) -> C4 {
    let c = |s: u32| ((v >> s) & 0xFF) as f32 / 255.0;
    [c(16), c(8), c(0), c(24)]
}

/// The combiner state.
#[derive(Debug, Clone, Default)]
pub(crate) struct Combiners {
    alpha_in: [u32; 8],
    color_in: [u32; 8],
    alpha_out: [u32; 8],
    color_out: [u32; 8],
    factor0: [u32; 8],
    factor1: [u32; 8],
    control: u32,
    final0: u32,
    final1: u32,
    /// The final combiner's constants (not in save states: they are in
    /// Kelvin's method record, which a load replays into them).
    final_c0: u32,
    final_c1: u32,
    fog: u32,
    /// A driver has set them up (until then the fragment path uses its
    /// stand-in).
    pub(crate) programmed: bool,
}

impl Combiners {
    /// A combiner method; false if it is not one.
    pub(crate) fn method(&mut self, method: u32, v: u32) -> bool {
        let i = |base: u32| ((method - base) / 4) as usize;
        match method {
            0x0260..=0x027C => self.alpha_in[i(0x0260)] = v,
            0x0AC0..=0x0ADC => self.color_in[i(0x0AC0)] = v,
            0x0AA0..=0x0ABC => self.alpha_out[i(0x0AA0)] = v,
            0x1E40..=0x1E5C => self.color_out[i(0x1E40)] = v,
            0x0A60..=0x0A7C => self.factor0[i(0x0A60)] = v,
            0x0A80..=0x0A9C => self.factor1[i(0x0A80)] = v,
            0x1E60 => self.control = v,
            0x0288 => self.final0 = v,
            0x028C => self.final1 = v,
            // Constants, like the fog colour, are not a program: they leave
            // `programmed` alone (a save state's replay must not change it).
            0x1E20 => {
                self.final_c0 = v;
                return true;
            }
            0x1E24 => {
                self.final_c1 = v;
                return true;
            }
            0x02A8 => {
                self.fog = v;
                return true;
            }
            _ => return false,
        }
        self.programmed = true;
        true
    }

    /// The state as the host renderer's job holds it (`crate::host`): 55
    /// words.
    pub(crate) fn encode(&self, out: &mut [u32]) {
        for (i, part) in [
            &self.alpha_in,
            &self.color_in,
            &self.alpha_out,
            &self.color_out,
            &self.factor0,
            &self.factor1,
        ]
        .into_iter()
        .enumerate()
        {
            out[8 * i..8 * i + 8].copy_from_slice(part);
        }
        out[48..55].copy_from_slice(&[
            self.control,
            self.final0,
            self.final1,
            self.fog,
            u32::from(self.programmed),
            self.final_c0,
            self.final_c1,
        ]);
    }

    /// The fog colour (RGB; alpha unused).
    pub(crate) fn fog_color(&self) -> C4 {
        argb(self.fog)
    }

    /// The setup in words, for diagnostics: each stage's inputs, outputs
    /// and factors, then the final combiner.
    pub(crate) fn describe(&self) -> String {
        use std::fmt::Write;
        let mut out = format!("control {:x}", self.control);
        for i in 0..(self.control & 0xFF).min(8) as usize {
            let _ = write!(
                out,
                "; stage {i}: rgb {:08x}->{:05x} a {:08x}->{:05x} c0 {:08x} c1 {:08x}",
                self.color_in[i],
                self.color_out[i],
                self.alpha_in[i],
                self.alpha_out[i],
                self.factor0[i],
                self.factor1[i]
            );
        }
        let _ = write!(
            out,
            "; final {:08x} {:08x} c0 {:08x} c1 {:08x}",
            self.final0, self.final1, self.final_c0, self.final_c1
        );
        out
    }

    /// The setup decoded, to run on a draw's fragments.
    pub(crate) fn program(&self) -> Program {
        let count = (self.control & 0xFF).clamp(1, 8) as usize;
        let mut stages = [Stage::default(); 8];
        for (s, stage) in stages[..count].iter_mut().enumerate() {
            let f0 = if self.control & 0x1000 != 0 { s } else { 0 };
            let f1 = if self.control & 0x1_0000 != 0 { s } else { 0 };
            let ((ci, co), (ai, ao)) =
                ((self.color_in[s], self.color_out[s]), (self.alpha_in[s], self.alpha_out[s]));
            *stage = Stage {
                factors: [argb(self.factor0[f0]), argb(self.factor1[f1])],
                color_in: [24, 16, 8, 0].map(|sh| Input::new(ci >> sh)),
                alpha_in: [24, 16, 8, 0].map(|sh| Input::new(ai >> sh)),
                color_out: Output::new(co),
                alpha_out: Output::new(ao),
                color_dots: [co & 0x2000 != 0, co & 0x1000 != 0],
                blue_to_alpha: [co & 0x8_0000 != 0, co & 0x4_0000 != 0],
            };
        }
        Program {
            stages,
            count,
            mux_msb: self.control & 0x100 != 0,
            final0: self.final0,
            final1: self.final1,
            constants: [argb(self.final_c0), argb(self.final_c1)],
            fog: argb(self.fog),
        }
    }
}

/// An input: a register's colour or alpha, through a mapping. The mapping
/// is `clamp(x, lo, hi) × scale + bias`, exactly what each of the eight
/// does (the scales are powers of two).
#[derive(Debug, Clone, Copy, Default)]
struct Input {
    register: usize,
    alpha: bool,
    lo: f32,
    hi: f32,
    scale: f32,
    bias: f32,
}

impl Input {
    /// Input byte `b` (its low 8 bits).
    fn new(b: u32) -> Self {
        let inf = f32::INFINITY;
        let (lo, hi, scale, bias) = match (b >> 5) & 7 {
            0 => (0.0, 1.0, 1.0, 0.0),
            1 => (0.0, 1.0, -1.0, 1.0),
            2 => (0.0, inf, 2.0, -1.0),
            3 => (0.0, inf, -2.0, 1.0),
            4 => (0.0, inf, 1.0, -0.5),
            5 => (0.0, inf, -1.0, 0.5),
            6 => (-inf, inf, 1.0, 0.0),
            _ => (-inf, inf, -1.0, 0.0),
        };
        Self { register: (b & 0xF) as usize, alpha: b & 0x10 != 0, lo, hi, scale, bias }
    }

    fn map(&self, x: f32) -> f32 {
        x.max(self.lo).min(self.hi) * self.scale + self.bias
    }

    /// For the RGB portion (the fourth lane is not used).
    fn rgb(&self, regs: &[C4; 16]) -> C4 {
        let r = regs[self.register];
        (if self.alpha { [r[3]; 4] } else { r }).map(|x| self.map(x))
    }

    /// For the alpha portion: alpha, or blue.
    fn alpha(&self, regs: &[C4; 16]) -> f32 {
        let r = regs[self.register];
        self.map(if self.alpha { r[3] } else { r[2] })
    }
}

/// Where a portion's results go (0: nowhere), and the operation on them:
/// `(x + bias) × scale`, clamped to −1–1.
#[derive(Debug, Clone, Copy, Default)]
struct Output {
    ab: usize,
    cd: usize,
    sum: usize,
    mux: bool,
    bias: f32,
    scale: f32,
}

impl Output {
    fn new(word: u32) -> Self {
        let (bias, scale) = match (word >> 15) & 7 {
            1 => (-0.5, 1.0),
            2 => (0.0, 2.0),
            3 => (-0.5, 2.0),
            4 => (0.0, 4.0),
            6 => (0.0, 0.5),
            _ => (0.0, 1.0),
        };
        let register = |shift: u32| ((word >> shift) & 0xF) as usize;
        Self {
            ab: register(4),
            cd: register(0),
            sum: register(8),
            mux: word & 0x4000 != 0,
            bias,
            scale,
        }
    }

    fn op(&self, x: f32) -> f32 {
        ((x + self.bias) * self.scale).clamp(-1.0, 1.0)
    }
}

/// A general stage, decoded.
#[derive(Debug, Clone, Copy, Default)]
struct Stage {
    /// Constants 0 and 1.
    factors: [C4; 2],
    color_in: [Input; 4],
    alpha_in: [Input; 4],
    color_out: Output,
    alpha_out: Output,
    /// Whether AB and CD are dot products.
    color_dots: [bool; 2],
    /// Whether AB's and CD's blue also go to their registers' alpha.
    blue_to_alpha: [bool; 2],
}

/// The combiners' setup decoded once a draw, for its fragments.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Program {
    stages: [Stage; 8],
    count: usize,
    mux_msb: bool,
    final0: u32,
    final1: u32,
    /// The final combiner's constants.
    constants: [C4; 2],
    fog: C4,
}

impl Program {
    /// Whether SUM's mux takes CD (else AB), by spare0.alpha.
    fn mux_cd(&self, regs: &[C4; 16]) -> bool {
        let a = regs[12][3];
        if self.mux_msb { a >= 0.5 } else { ((a.clamp(0.0, 1.0) * 255.0).round() as u32) & 1 != 0 }
    }

    /// Runs the stages and the final combiner: the fragment's RGBA.
    pub(crate) fn run(&self, input: &Inputs) -> C4 {
        let mut regs = [[0.0f32; 4]; 16];
        regs[3] = self.fog;
        regs[3][3] = input.fog;
        regs[4] = input.primary;
        regs[5] = input.secondary;
        regs[8..12].copy_from_slice(&input.textures);
        regs[12][3] = input.textures[0][3];
        for stage in &self.stages[..self.count] {
            regs[1..3].copy_from_slice(&stage.factors);
            // Every input is read before any output is written, so the
            // stage sees the registers as they were before it.
            let (co, ao) = (&stage.color_out, &stage.alpha_out);
            let mux_cd = (co.mux || ao.mux) && self.mux_cd(&regs);

            // RGB.
            let [a, b, c, d] = stage.color_in.map(|i| i.rgb(&regs));
            let product = |x: C4, y: C4, dot: bool| -> C4 {
                let p: C4 = std::array::from_fn(|i| x[i] * y[i]);
                if dot { [p[0] + p[1] + p[2]; 4] } else { p }
            };
            let pab = product(a, b, stage.color_dots[0]);
            let pcd = product(c, d, stage.color_dots[1]);
            let (ab, cd) = (pab.map(|x| co.op(x)), pcd.map(|x| co.op(x)));
            let sum: C4 = match (co.mux, mux_cd) {
                (true, true) => cd,
                (true, false) => ab,
                // The op applies once, to the sum of the unshifted products.
                _ => std::array::from_fn(|i| co.op(pab[i] + pcd[i])),
            };

            // Alpha.
            let [a, b, c, d] = stage.alpha_in.map(|i| i.alpha(&regs));
            let (a_ab, a_cd) = (ao.op(a * b), ao.op(c * d));
            let a_sum = match (ao.mux, mux_cd) {
                (true, true) => a_cd,
                (true, false) => a_ab,
                _ => ao.op(a * b + c * d),
            };

            for (to, v, blue) in [
                (co.ab, ab, stage.blue_to_alpha[0]),
                (co.cd, cd, stage.blue_to_alpha[1]),
                (co.sum, sum, false),
            ] {
                if to != 0 {
                    let alpha = if blue { v[2] } else { regs[to][3] };
                    regs[to] = [v[0], v[1], v[2], alpha];
                }
            }
            for (to, v) in [(ao.ab, a_ab), (ao.cd, a_cd), (ao.sum, a_sum)] {
                if to != 0 {
                    regs[to][3] = v;
                }
            }
        }
        self.final_stage(&mut regs)
    }

    /// The final combiner: A·B + (1−A)·C + D, alpha from G.
    fn final_stage(&self, regs: &mut [C4; 16]) -> C4 {
        regs[1] = self.constants[0];
        regs[2] = self.constants[1];
        let read = |regs: &[C4; 16], b: u32| -> [f32; 4] {
            let r = regs[(b & 0xF) as usize].map(|x| x.clamp(0.0, 1.0));
            let v = if b & 0x10 != 0 { [r[3]; 4] } else { r };
            if (b >> 5) & 1 != 0 { v.map(|x| 1.0 - x) } else { v }
        };
        let e = read(regs, (self.final1 >> 24) & 0xFF);
        let f = read(regs, (self.final1 >> 16) & 0xFF);
        regs[15] = std::array::from_fn(|i| e[i] * f[i]);
        // V1 + R0, each complemented if asked, clamped if asked (the final
        // stage reads its inputs clamped to 0–1 in any case).
        let flags = self.final1 & 0xFF;
        let complement = |x: f32, bit: u32| if flags & bit != 0 { 1.0 - x } else { x };
        regs[14] = std::array::from_fn(|i| {
            let sum = complement(regs[5][i], 0x40) + complement(regs[12][i], 0x20);
            if flags & 0x80 != 0 { sum.clamp(0.0, 1.0) } else { sum }
        });
        let [a, b, c, d] = [24, 16, 8, 0].map(|sh| read(regs, (self.final0 >> sh) & 0xFF));
        let g = read(regs, (self.final1 >> 8) & 0xFF | 0x10);
        let rgb: [f32; 3] =
            std::array::from_fn(|i| (a[i] * b[i] + (1.0 - a[i]) * c[i] + d[i]).clamp(0.0, 1.0));
        [rgb[0], rgb[1], rgb[2], g[3]]
    }
}

xbox_state::fields!(Combiners {
    alpha_in,
    color_in,
    alpha_out,
    color_out,
    factor0,
    factor1,
    control,
    final0,
    final1,
    fog,
    programmed,
});

/// The combiners as the hardware's documentation describes them, decoding
/// every word as it goes: what [`Program`] is checked against.
#[cfg(test)]
mod plain {
    use super::{C4, Combiners, Inputs, argb};

    /// An input mapping.
    fn map(mapping: u32, x: f32) -> f32 {
        let u = x.max(0.0);
        match mapping {
            0 => u.min(1.0),
            1 => 1.0 - x.clamp(0.0, 1.0),
            2 => 2.0 * u - 1.0,
            3 => -2.0 * u + 1.0,
            4 => u - 0.5,
            5 => -u + 0.5,
            6 => x,
            _ => -x,
        }
    }

    impl Combiners {
        /// Reads input byte `b` of the RGB portion: three channels.
        fn rgb_input(regs: &[C4; 16], b: u32) -> [f32; 3] {
            let r = regs[(b & 0xF) as usize];
            let v = if b & 0x10 != 0 { [r[3]; 3] } else { [r[0], r[1], r[2]] };
            v.map(|x| map(b >> 5, x))
        }

        /// Reads input byte `b` of the alpha portion: alpha, or blue.
        fn alpha_input(regs: &[C4; 16], b: u32) -> f32 {
            let r = regs[(b & 0xF) as usize];
            map(b >> 5, if b & 0x10 != 0 { r[3] } else { r[2] })
        }

        /// The output operation (shift and bias), clamped to [-1, 1].
        fn op(word: u32, x: f32) -> f32 {
            let v = match (word >> 15) & 7 {
                1 => x - 0.5,
                2 => x * 2.0,
                3 => (x - 0.5) * 2.0,
                4 => x * 4.0,
                6 => x / 2.0,
                _ => x,
            };
            v.clamp(-1.0, 1.0)
        }

        /// Whether SUM's mux takes CD (else AB), by spare0.alpha.
        fn mux_cd(&self, regs: &[C4; 16]) -> bool {
            let a = regs[12][3];
            if self.control & 0x100 != 0 {
                a >= 0.5
            } else {
                ((a.clamp(0.0, 1.0) * 255.0).round() as u32) & 1 != 0
            }
        }

        /// Runs the stages and the final combiner: the fragment's RGBA.
        pub(super) fn run_plain(&self, input: &Inputs) -> C4 {
            let mut regs = [[0.0f32; 4]; 16];
            regs[3] = argb(self.fog);
            regs[3][3] = input.fog;
            regs[4] = input.primary;
            regs[5] = input.secondary;
            regs[8..12].copy_from_slice(&input.textures);
            regs[12][3] = input.textures[0][3];
            let stages = (self.control & 0xFF).clamp(1, 8) as usize;
            for s in 0..stages {
                let f0 = if self.control & 0x1000 != 0 { s } else { 0 };
                let f1 = if self.control & 0x1_0000 != 0 { s } else { 0 };
                regs[1] = argb(self.factor0[f0]);
                regs[2] = argb(self.factor1[f1]);
                // Every input is read before any output is written, so the
                // stage sees the registers as they were before it.
                let mux_cd = self.mux_cd(&regs);

                // RGB.
                let (ci, co) = (self.color_in[s], self.color_out[s]);
                let [a, b, c, d] =
                    [24, 16, 8, 0].map(|sh| Self::rgb_input(&regs, (ci >> sh) & 0xFF));
                let product = |x: [f32; 3], y: [f32; 3], dot: bool| -> [f32; 3] {
                    if dot {
                        [x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>(); 3]
                    } else {
                        std::array::from_fn(|i| x[i] * y[i])
                    }
                };
                let (pab, pcd) = (product(a, b, co & 0x2000 != 0), product(c, d, co & 0x1000 != 0));
                let ab = pab.map(|x| Self::op(co, x));
                let cd = pcd.map(|x| Self::op(co, x));
                let sum: [f32; 3] = if co & 0x4000 != 0 {
                    if mux_cd { cd } else { ab }
                } else {
                    // The op applies once, to the sum of the unshifted products.
                    std::array::from_fn(|i| Self::op(co, pab[i] + pcd[i]))
                };

                // Alpha.
                let (ai, ao) = (self.alpha_in[s], self.alpha_out[s]);
                let [aa, ab_, ac, ad] =
                    [24, 16, 8, 0].map(|sh| Self::alpha_input(&regs, (ai >> sh) & 0xFF));
                let a_ab = Self::op(ao, aa * ab_);
                let a_cd = Self::op(ao, ac * ad);
                let a_sum = if ao & 0x4000 != 0 {
                    if mux_cd { a_cd } else { a_ab }
                } else {
                    Self::op(ao, aa * ab_ + ac * ad)
                };

                let (cd_dst, ab_dst) = (co & 0xF, (co >> 4) & 0xF);
                if ab_dst != 0 {
                    regs[ab_dst as usize][..3].copy_from_slice(&ab);
                    if co & 0x8_0000 != 0 {
                        regs[ab_dst as usize][3] = ab[2];
                    }
                }
                if cd_dst != 0 {
                    regs[cd_dst as usize][..3].copy_from_slice(&cd);
                    if co & 0x4_0000 != 0 {
                        regs[cd_dst as usize][3] = cd[2];
                    }
                }
                let sum_dst = (co >> 8) & 0xF;
                if sum_dst != 0 {
                    regs[sum_dst as usize][..3].copy_from_slice(&sum);
                }
                for (dst, v) in
                    [((ao >> 4) & 0xF, a_ab), (ao & 0xF, a_cd), ((ao >> 8) & 0xF, a_sum)]
                {
                    if dst != 0 {
                        regs[dst as usize][3] = v;
                    }
                }
            }
            self.program().final_stage(&mut regs)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Combiners, Inputs};

    #[test]
    fn programs_compute_what_the_plain_combiners_do() {
        let mut seed = 0x2545_F491u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for round in 0..3000 {
            let mut c = Combiners::default();
            let bases = [0x0260, 0x0AC0, 0x0AA0, 0x1E40, 0x0A60, 0x0A80];
            for method in bases.iter().flat_map(|b| (0..8).map(move |i| b + 4 * i)) {
                c.method(method, random());
            }
            c.method(0x1E60, random() & 0x1_1100 | (round % 9));
            for method in [0x0288, 0x028C, 0x1E20, 0x1E24, 0x02A8] {
                c.method(method, random());
            }
            let mut value = || (random() >> 8) as f32 / (1 << 23) as f32 - 0.5;
            let mut color = || std::array::from_fn(|_| value());
            let input = Inputs {
                primary: color(),
                secondary: color(),
                textures: [color(), color(), color(), color()],
                fog: value(),
            };
            assert_eq!(c.program().run(&input), c.run_plain(&input), "round {round}: {c:?}");
        }
    }

    // Registers.
    const ZERO: u32 = 0;
    const FACTOR0: u32 = 1;
    const PRIMARY: u32 = 4;
    const TEX0: u32 = 8;
    const SPARE0: u32 = 12;
    // Input flags.
    const ALPHA: u32 = 0x10;
    const INVERT: u32 = 1 << 5;
    const EXPAND: u32 = 2 << 5;

    fn inputs(a: u32, b: u32, c: u32, d: u32) -> u32 {
        a << 24 | b << 16 | c << 8 | d
    }

    fn input(primary: [f32; 4], tex0: [f32; 4]) -> Inputs {
        Inputs {
            primary,
            secondary: [0.0; 4],
            textures: [tex0, [0.0; 4], [0.0; 4], [0.0; 4]],
            fog: 1.0,
        }
    }

    /// One stage, its outputs, and a final stage that shows spare0.
    fn one_stage(color_in: u32, color_out: u32, alpha_in: u32, alpha_out: u32) -> Combiners {
        let mut c = Combiners::default();
        c.method(0x1E60, 1);
        c.method(0x0AC0, color_in);
        c.method(0x1E40, color_out);
        c.method(0x0260, alpha_in);
        c.method(0x0AA0, alpha_out);
        // Final: A = 0, C = 0, D = spare0; G = spare0.
        c.method(0x0288, inputs(ZERO, ZERO, ZERO, SPARE0));
        c.method(0x028C, SPARE0 << 8);
        c
    }

    fn close(a: [f32; 4], b: [f32; 4]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    #[test]
    fn modulate_through_spare0() {
        // spare0 = tex0 × primary (AB into spare0), alpha likewise.
        let c = one_stage(
            inputs(TEX0, PRIMARY, ZERO, ZERO),
            SPARE0 << 4,
            inputs(TEX0 | ALPHA, PRIMARY | ALPHA, ZERO, ZERO),
            SPARE0 << 4,
        );
        let out = c.program().run(&input([0.5, 1.0, 0.25, 0.5], [0.5, 0.5, 1.0, 1.0]));
        assert!(close(out, [0.25, 0.5, 0.25, 0.5]), "{out:?}");
    }

    #[test]
    fn the_final_combiner_lerps() {
        let mut c = Combiners::default();
        c.method(0x1E60, 1);
        c.method(0x1E20, 0x4000_0000); // final constant 0 alpha = 0x40 (≈ 0.25)
        // A = constant0.alpha, B = tex0, C = primary.
        c.method(0x0288, inputs(FACTOR0 | ALPHA, TEX0, PRIMARY, ZERO));
        let out = c.program().run(&input([0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]));
        let t = 64.0 / 255.0;
        assert!(close(out, [t, 0.0, 1.0 - t, 0.0]), "{out:?}");
    }

    #[test]
    fn the_final_combiner_has_its_own_constants() {
        // Stage 0's constant 0 is opaque white; the final combiner's is zero,
        // so A = constant0.alpha picks C (primary) alone.
        let mut c = Combiners::default();
        c.method(0x1E60, 1);
        c.method(0x0A60, 0xFFFF_FFFF);
        c.method(0x0288, inputs(FACTOR0 | ALPHA, TEX0, PRIMARY, ZERO));
        let out = c.program().run(&input([0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]));
        assert!(close(out, [0.0, 0.0, 1.0, 0.0]), "{out:?}");
    }

    #[test]
    fn expanded_inputs_dot_product() {
        // spare0 = expand(tex0) · expand(factor0) = (1,0,0)·(1,0,0) = 1.
        let mut c = one_stage(
            inputs(TEX0 | EXPAND, FACTOR0 | EXPAND, ZERO, ZERO),
            SPARE0 << 4 | 0x2000,
            0,
            0,
        );
        c.method(0x0A60, 0xFFFF_8080);
        let out = c.program().run(&input([0.0; 4], [1.0, 0.5, 0.5, 1.0]));
        assert!((out[0] - 1.0).abs() < 0.01 && (out[2] - 1.0).abs() < 0.01, "{out:?}");
    }

    #[test]
    fn sum_can_mux_on_spare0_alpha() {
        // AB = primary × 1, CD = tex0 × 1; SUM muxes (MSB); spare0.a starts as
        // tex0's alpha.
        let rgb = inputs(PRIMARY, ZERO | INVERT, TEX0, ZERO | INVERT);
        let mut c = one_stage(rgb, SPARE0 << 8 | 0x4000, 0, 0);
        c.method(0x1E60, 0x101);
        let opaque = c.program().run(&input([1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]));
        assert!(close(opaque, [0.0, 1.0, 0.0, 1.0]), "alpha 1 takes CD: {opaque:?}");
        let clear = c.program().run(&input([1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]));
        assert!(close(clear, [1.0, 0.0, 0.0, 0.0]), "alpha 0 takes AB: {clear:?}");
    }

    #[test]
    fn outputs_shift_and_clamp() {
        // spare0 = (primary × 1) × 4, clamped to 1.
        let c = one_stage(inputs(PRIMARY, ZERO | INVERT, ZERO, ZERO), SPARE0 << 4 | 4 << 15, 0, 0);
        let out = c.program().run(&input([0.1, 0.4, 0.0, 1.0], [0.0; 4]));
        assert!(close([out[0], out[1], out[2], 0.0], [0.4, 1.0, 0.0, 0.0]), "{out:?}");
    }

    #[test]
    fn the_final_combiner_complements_v1_and_r0() {
        const V1R0: u32 = 14;
        let run = |flags: u32| {
            let mut c = Combiners::default();
            c.method(0x1E60, 1); // one stage that writes nothing
            c.method(0x0288, inputs(ZERO, ZERO, ZERO, V1R0)); // rgb = D
            c.method(0x028C, SPARE0 << 8 | flags);
            let mut i = input([0.0; 4], [0.0; 4]);
            i.secondary = [0.25, 0.5, 0.0, 1.0];
            c.program().run(&i)
        };
        assert_eq!(&run(0)[..3], &[0.25, 0.5, 0.0], "V1 + R0 (spare0 starts black)");
        assert_eq!(&run(0x40)[..3], &[0.75, 0.5, 1.0], "1 - V1");
        assert_eq!(&run(0x20 | 0x80)[..3], &[1.0, 1.0, 1.0], "V1 + (1 - R0), clamped");
    }

    #[test]
    fn factors_are_shared_unless_each_stage_has_its_own() {
        // Two stages: spare0 = factor0, then spare0 = spare0 + factor0.
        let run = |control: u32| {
            let mut c = Combiners::default();
            c.method(0x1E60, control);
            c.method(0x0A60, 0x00FF_0000); // stage 0: red
            c.method(0x0A64, 0x0000_00FF); // stage 1: blue
            c.method(0x0AC0, 0x0120_0000); // A = factor0, B = 1
            c.method(0x1E40, 0x0C0); //       spare0 = A·B
            c.method(0x0AC4, 0x0C20_0120); // A = spare0, B = 1, C = factor0, D = 1
            c.method(0x1E44, 0xC00); //       spare0 = A·B + C·D
            c.method(0x0288, 0x0C); //        out = spare0
            c.program().run(&input([0.0; 4], [0.0; 4]))
        };
        let shared = run(2);
        assert_eq!(shared[..3], [1.0, 0.0, 0.0], "stage 0's factor everywhere");
        let each = run(2 | 0x1000);
        assert_eq!(each[..3], [1.0, 0.0, 1.0], "stage 1 adds its own blue");
    }
}
