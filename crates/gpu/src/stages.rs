//! The four texture shader stages between the interpolated texture
//! coordinates and the register combiners. Each stage has a mode
//! (SET_SHADER_STAGE_PROGRAM, 0x1E70, 5 bits per stage):
//!
//! | Mode | Stage's result |
//! |---|---|
//! | 0 NONE | (0, 0, 0, 1) |
//! | 1 PROJECT2D, 2 PROJECT3D | the texture at (s, t, r) / q; a depth texture in PROJECT3D is a shadow map |
//! | 3 CUBEMAP | the cube map in direction (s, t, r) |
//! | 4 PASSTHRU | the coordinates as a colour, clamped to 0–1 |
//! | 5 CLIPPLANE | (0, 0, 0, 0); the fragment is dropped when a coordinate is negative, or not negative if its bit in SET_SHADER_CLIP_PLANE_MODE (0x17F8, 4 bits per stage) is set |
//! | 6 BUMPENVMAP | the texture at (s, t) moved by an earlier stage's (blue, green) through the 2×2 bump matrix |
//! | 7 BUMPENVMAP_LUM | the same, its colour times red × scale + offset |
//! | 9 DOT_ST | the texture at (previous stage's dot, this stage's) |
//! | 10 DOT_ZW | a dot product (the depth it should replace is left alone); black |
//! | 11 DOT_RFLCT_DIFF | stage 2: the cube map along the normal of stages 1, 2 and 3's dots |
//! | 12 DOT_RFLCT_SPEC | stage 3: the cube map along the eye vector (the stages' q) reflected about the normal |
//! | 13 DOT_STR_3D, 14 DOT_STR_CUBE | stage 3: the volume or cube map at the three dots |
//! | 15 DPNDNT_AR, 16 DPNDNT_GB | the texture at an earlier stage's (alpha, red) or (green, blue) |
//! | 17 DOTPRODUCT | a dot product for a later stage; black |
//! | 18 DOT_RFLCT_SPEC_CONST | as 12, with the constant eye vector (0x181C) |
//!
//! A dot product is (s, t, r) · an earlier stage's colour, unpacked as
//! SET_DOT_RGBMAPPING (0x1E74, 4 bits each for stages 1 to 3) says. Stage
//! 1's input is stage 0; SET_SHADER_OTHER_STAGE_INPUT (0x1E78) picks stage
//! 2's (19–16) and stage 3's (23–20). BRDF (8) is not done: it reads black.
//!
//! After a lookup, the unit's CONTROL0 may compare the texel with
//! SET_COLOR_KEY_COLOR (0x0AE0 + 4 × unit; bits 1–0: 1 clears its alpha, 2
//! all of it, 3 drops the fragment) and drop fragments whose alpha is 0
//! (bit 2).
//!
//! `shaders/lib/shading.wgsl` holds the same code for the host renderers.
//!
//! Reference: NV097 method names from nxdk's and xemu's `nv2a_regs.h`; the
//! NV_texture_shader and NV_texture_shader3 specifications; D3D8's `texbem`,
//! `texm3x2` and `texm3x3` instructions.

use crate::texture::UNITS;

/// Stage modes.
pub(crate) mod mode {
    pub(crate) const PROJECT2D: u32 = 1;
    pub(crate) const PROJECT3D: u32 = 2;
    pub(crate) const CUBEMAP: u32 = 3;
    pub(crate) const PASSTHRU: u32 = 4;
    pub(crate) const CLIPPLANE: u32 = 5;
    pub(crate) const BUMPENVMAP: u32 = 6;
    pub(crate) const BUMPENVMAP_LUM: u32 = 7;
    pub(crate) const DOT_ST: u32 = 9;
    pub(crate) const DOT_ZW: u32 = 10;
    pub(crate) const DOT_RFLCT_DIFF: u32 = 11;
    pub(crate) const DOT_RFLCT_SPEC: u32 = 12;
    pub(crate) const DOT_STR_3D: u32 = 13;
    pub(crate) const DOT_STR_CUBE: u32 = 14;
    pub(crate) const DPNDNT_AR: u32 = 15;
    pub(crate) const DPNDNT_GB: u32 = 16;
    pub(crate) const DOTPRODUCT: u32 = 17;
    pub(crate) const DOT_RFLCT_SPEC_CONST: u32 = 18;
}

/// Whether a mode looks its unit's texture up.
pub(crate) fn samples(mode: u32) -> bool {
    matches!(
        mode,
        mode::PROJECT2D..=mode::CUBEMAP
            | mode::BUMPENVMAP
            | mode::BUMPENVMAP_LUM
            | mode::DOT_ST
            | mode::DOT_RFLCT_DIFF..=mode::DPNDNT_GB
            | mode::DOT_RFLCT_SPEC_CONST
    )
}

/// Whether a mode's lookup is near the stage's own coordinates, so that
/// their change from pixel to pixel gives the level of detail. The others
/// use level 0.
pub(crate) fn follows_coordinates(mode: u32) -> bool {
    matches!(mode, mode::PROJECT2D..=mode::CUBEMAP | mode::BUMPENVMAP | mode::BUMPENVMAP_LUM)
}

/// Whether a mode computes a dot product.
pub(crate) fn dots(mode: u32) -> bool {
    matches!(
        mode,
        mode::DOT_ST | mode::DOT_ZW
            ..=mode::DOT_STR_CUBE | mode::DOTPRODUCT | mode::DOT_RFLCT_SPEC_CONST
    )
}

/// The stages' setup beside their modes. Save states do not hold it: it
/// is in Kelvin's method record, which a load replays.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Setup {
    /// SET_DOT_RGBMAPPING.
    mapping: u32,
    /// SET_SHADER_OTHER_STAGE_INPUT.
    inputs: u32,
    /// SET_SHADER_CLIP_PLANE_MODE.
    clip: u32,
    /// SET_EYE_VECTOR, floats' bits.
    eye: [u32; 3],
    /// SET_COLOR_KEY_COLOR per unit.
    pub(crate) keys: [u32; UNITS],
}

impl Setup {
    /// Every method [`Self::method`] takes, for a save state's replay.
    pub(crate) const METHODS: [u32; 10] =
        [0x0AE0, 0x0AE4, 0x0AE8, 0x0AEC, 0x17F8, 0x181C, 0x1820, 0x1824, 0x1E74, 0x1E78];

    /// A setup method; false if it is not one.
    pub(crate) fn method(&mut self, method: u32, v: u32) -> bool {
        match method {
            0x0AE0..=0x0AEC => self.keys[((method - 0x0AE0) / 4) as usize] = v,
            0x17F8 => self.clip = v,
            0x181C..=0x1824 => self.eye[((method - 0x181C) / 4) as usize] = v,
            0x1E74 => self.mapping = v,
            0x1E78 => self.inputs = v,
            _ => return false,
        }
        true
    }

    /// The setup as the host renderer's job holds it: 9 words.
    pub(crate) fn encode(&self, out: &mut [u32]) {
        out[0] = self.mapping & 0xFFF | self.inputs & 0xFF_0000;
        out[1] = self.clip;
        out[2..5].copy_from_slice(&self.eye);
        out[5..9].copy_from_slice(&self.keys);
    }

    /// The earlier stage that stage `u` (1 to 3) takes its input from.
    pub(crate) fn input(&self, u: usize) -> usize {
        let from = match u {
            2 => (self.inputs >> 16) & 0xF,
            3 => (self.inputs >> 20) & 0xF,
            _ => 0,
        };
        (from as usize).min(u.saturating_sub(1))
    }

    /// The constant eye vector.
    pub(crate) fn eye(&self) -> [f32; 3] {
        self.eye.map(f32::from_bits)
    }

    /// Whether stage `u`'s clip plane drops a fragment at `coords`.
    pub(crate) fn clips(&self, u: usize, coords: [f32; 4]) -> bool {
        (0..4).any(|i| (coords[i] >= 0.0) == (self.clip >> (4 * u + i) & 1 != 0))
    }

    /// Stage `u`'s dot product operand: its input's `color` unpacked by its
    /// mapping. `signed` says which channels (R, G, B) the texture unit
    /// already gave as −1–1.
    pub(crate) fn operand(&self, u: usize, color: [f32; 4], signed: [bool; 3]) -> [f32; 3] {
        let mapping = if u == 0 { 0 } else { (self.mapping >> (4 * (u - 1))) & 7 };
        let [r, g, b, a] = color;
        // The colour as two 16-bit numbers: (alpha, red) and (green, blue).
        let byte = |x: f32| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
        let (hi, lo) = (byte(a) << 8 | byte(r), byte(g) << 8 | byte(b));
        let twos = |v: u32| f32::from(v as u16 as i16);
        // Two of a unit normal's components; the third follows.
        let hemisphere =
            |h: f32, l: f32| -> [f32; 3] { [h, l, (1.0 - h * h - l * l).max(0.0).sqrt()] };
        match mapping {
            0 => [r, g, b],
            // Unsigned with zero at 128.
            1 => [r, g, b].map(|x| (x * 255.0 - 128.0) / 127.0),
            // Two's complement, with no zero (2x + 1 over 255).
            2 => [r, g, b].map(|x| {
                let x = x * 255.0;
                (if x >= 128.0 { x - 255.5 } else { x + 0.5 }) / 127.5
            }),
            3 => {
                let c = [r, g, b];
                std::array::from_fn(|i| if signed[i] { c[i] } else { signed8(c[i]) })
            }
            4 => [hi as f32 / 65535.0, lo as f32 / 65535.0, 1.0],
            5 => hemisphere((hi as f32 - 32768.0) / 32767.0, (lo as f32 - 32768.0) / 32767.0),
            6 => hemisphere((2.0 * twos(hi) + 1.0) / 65535.0, (2.0 * twos(lo) + 1.0) / 65535.0),
            _ => hemisphere(twos(hi) / 32767.0, twos(lo) / 32767.0),
        }
    }
}

/// An 8-bit channel read as 0–1 taken as two's complement: −1–1 (and a
/// little less at 128).
pub(crate) fn signed8(x: f32) -> f32 {
    let x = x * 255.0;
    (if x >= 128.0 { x - 256.0 } else { x }) / 127.0
}

/// `e` reflected about the normal `n` (of any length): 2 n (n·e) / (n·n) − e.
pub(crate) fn reflect(n: [f32; 3], e: [f32; 3]) -> [f32; 3] {
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let nn = dot(n, n);
    let k = if nn == 0.0 { 0.0 } else { 2.0 * dot(n, e) / nn };
    std::array::from_fn(|i| k * n[i] - e[i])
}

#[cfg(test)]
mod tests {
    use super::{Setup, reflect, signed8};

    fn setup(methods: &[(u32, u32)]) -> Setup {
        let mut s = Setup::default();
        for &(m, v) in methods {
            assert!(s.method(m, v));
        }
        s
    }

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3)
    }

    #[test]
    fn inputs_come_from_earlier_stages() {
        let s = setup(&[(0x1E78, 1 << 16 | 2 << 20)]);
        assert_eq!([1, 2, 3].map(|u| s.input(u)), [0, 1, 2]);
        // Never itself or a later one.
        let s = setup(&[(0x1E78, 3 << 16 | 0xF << 20)]);
        assert_eq!([1, 2, 3].map(|u| s.input(u)), [0, 1, 2]);
    }

    #[test]
    fn dot_operands_unpack_by_the_stages_mapping() {
        let byte = |v: u8| f32::from(v) / 255.0;
        let color = [byte(0xFF), byte(0x80), byte(0x00), byte(0x7F)];
        let operand = |m: u32| setup(&[(0x1E74, m << 4)]).operand(2, color, [false; 3]);
        assert!(close(operand(0), [1.0, 0.502, 0.0]));
        assert!(close(operand(1), [1.0, 0.0, -1.008]));
        assert!(close(operand(2), [-0.004, -1.0, 0.004]));
        assert!(close(operand(3), [-0.008, -1.008, 0.0]));
        // (alpha, red) = 0x7FFF, (green, blue) = 0x8000.
        assert!(close(operand(4), [0.5, 0.5, 1.0]));
        assert!(close(operand(5), [0.0, 0.0, 1.0]));
        assert!(close(operand(7), [1.0, -1.0, 0.0]));
        // Channels the unit already made signed stay as they are.
        let s = setup(&[(0x1E74, 3)]);
        assert!(close(s.operand(1, [-0.5, 0.25, 0.0, 1.0], [true; 3]), [-0.5, 0.25, 0.0]));
    }

    #[test]
    fn clip_planes_keep_the_side_their_mode_says() {
        let s = setup(&[(0x17F8, 0b0010 << 4)]); // stage 1: t the other way
        assert!(!s.clips(0, [0.0, 1.0, 2.0, 3.0]));
        assert!(s.clips(0, [0.0, -1.0, 2.0, 3.0]));
        assert!(!s.clips(1, [0.0, -1.0, 2.0, 3.0]));
        assert!(s.clips(1, [0.0, 0.0, 2.0, 3.0]));
    }

    #[test]
    fn reflections_and_signed_channels() {
        assert_eq!(reflect([0.0, 0.0, 2.0], [1.0, 0.0, 1.0]), [-1.0, 0.0, 1.0]);
        assert_eq!(reflect([0.0; 3], [1.0, 2.0, 3.0]), [-1.0, -2.0, -3.0]);
        assert_eq!(signed8(127.0 / 255.0), 1.0);
        assert_eq!(signed8(1.0), -1.0 / 127.0);
    }
}
