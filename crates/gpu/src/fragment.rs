//! The per-fragment pipeline after rasterization, in hardware order: the
//! alpha test, the stencil test, the depth test (with their stencil
//! operations), blending and the colour write mask.
//!
//! Functions, operations, factors and equations take Kelvin's values, which
//! are the OpenGL enums (`0x200` NEVER … `0x207` ALWAYS; `0x1E00` KEEP;
//! `0x302` SRC_ALPHA; `0x8006` FUNC_ADD …).
//!
//! | Method | State |
//! |---|---|
//! | 0x0300 / 0x033C / 0x0340 | alpha test enable, function, reference (0–255) |
//! | 0x0304 / 0x0344 / 0x0348 / 0x034C / 0x0350 | blend enable, source and destination factors, constant colour, equation |
//! | 0x030C / 0x0354 / 0x035C | depth test enable, function, write mask |
//! | 0x032C / 0x0360 | stencil test enable, write mask |
//! | 0x0364 / 0x0368 / 0x036C | stencil function, reference, compare mask |
//! | 0x0370 / 0x0374 / 0x0378 | stencil operation on stencil fail, depth fail, depth pass |
//! | 0x0358 | colour write mask: B bit 0, G bit 8, R bit 16, A bit 24 |
//!
//! Reference: NV097 method names from nxdk's and xemu's `nv2a_regs.h`;
//! the OpenGL 1.x per-fragment operations.

/// Compare functions.
fn compare(func: u32, a: u32, b: u32) -> bool {
    match func & 7 {
        0 => false,
        1 => a < b,
        2 => a == b,
        3 => a <= b,
        4 => a > b,
        5 => a != b,
        6 => a >= b,
        _ => true,
    }
}

/// The fragment pipeline's state.
#[derive(Debug, Clone)]
pub(crate) struct Fragment {
    alpha_test: bool,
    alpha_func: u32,
    alpha_ref: u32,
    blend: bool,
    sfactor: u32,
    dfactor: u32,
    blend_color: u32,
    equation: u32,
    depth_test: bool,
    depth_func: u32,
    depth_write: bool,
    stencil_test: bool,
    stencil_write: u32,
    stencil_func: u32,
    stencil_ref: u32,
    stencil_mask: u32,
    stencil_ops: [u32; 3],
    color_mask: u32,
}

impl Default for Fragment {
    fn default() -> Self {
        Self {
            alpha_test: false,
            alpha_func: 0x207,
            alpha_ref: 0,
            blend: false,
            sfactor: 1,
            dfactor: 0,
            blend_color: 0,
            equation: 0x8006,
            depth_test: false,
            depth_func: 0x201,
            depth_write: true,
            stencil_test: false,
            stencil_write: 0xFF,
            stencil_func: 0x207,
            stencil_ref: 0,
            stencil_mask: 0xFF,
            stencil_ops: [0x1E00; 3],
            color_mask: 0x0101_0101,
        }
    }
}

/// What a fragment does to the depth/stencil buffer and the colour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Outcome {
    /// The new stencil value, if it changes.
    pub(crate) stencil: Option<u32>,
    /// The new depth value, if written.
    pub(crate) depth: Option<u32>,
    /// The colour to write (ARGB 0–1), if the fragment survives.
    pub(crate) color: Option<[f32; 4]>,
}

impl Fragment {
    /// A state method; false if it is not one of these.
    pub(crate) fn method(&mut self, method: u32, v: u32) -> bool {
        match method {
            0x0300 => self.alpha_test = v != 0,
            0x033C => self.alpha_func = v,
            0x0340 => self.alpha_ref = v & 0xFF,
            0x0304 => self.blend = v != 0,
            0x0344 => self.sfactor = v,
            0x0348 => self.dfactor = v,
            0x034C => self.blend_color = v,
            0x0350 => self.equation = v,
            0x030C => self.depth_test = v != 0,
            0x0354 => self.depth_func = v,
            0x035C => self.depth_write = v != 0,
            0x032C => self.stencil_test = v != 0,
            0x0360 => self.stencil_write = v & 0xFF,
            0x0364 => self.stencil_func = v,
            0x0368 => self.stencil_ref = v & 0xFF,
            0x036C => self.stencil_mask = v & 0xFF,
            0x0370..=0x0378 => self.stencil_ops[((method - 0x0370) / 4) as usize] = v,
            0x0358 => self.color_mask = v,
            _ => return false,
        }
        true
    }

    /// The state as the host renderer's job holds it (`crate::host`): 20
    /// words.
    pub(crate) fn encode(&self, out: &mut [u32]) {
        let b = u32::from;
        out[..20].copy_from_slice(&[
            b(self.alpha_test),
            self.alpha_func,
            self.alpha_ref,
            b(self.blend),
            self.sfactor,
            self.dfactor,
            self.blend_color,
            self.equation,
            b(self.depth_test),
            self.depth_func,
            b(self.depth_write),
            b(self.stencil_test),
            self.stencil_write,
            self.stencil_func,
            self.stencil_ref,
            self.stencil_mask,
            self.stencil_ops[0],
            self.stencil_ops[1],
            self.stencil_ops[2],
            self.color_mask,
        ]);
    }

    /// The colour write mask per channel: R, G, B, A.
    pub(crate) fn writes(&self) -> [bool; 4] {
        let m = self.color_mask;
        [m & 0x1_0000 != 0, m & 0x100 != 0, m & 1 != 0, m & 0x100_0000 != 0]
    }

    /// Whether a draw reads the zeta surface: for the depth or stencil test.
    pub(crate) fn reads_zeta(&self) -> bool {
        self.depth_test || self.stencil_test
    }

    /// Whether a draw may change the zeta surface: a depth write (only
    /// with the depth test on), or a stencil operation that writes.
    pub(crate) fn writes_zeta(&self) -> bool {
        let changes = |op: u32| matches!(op, 0 | 0x1E01..=0x1E03 | 0x150A | 0x8507 | 0x8508);
        (self.depth_test && self.depth_write)
            || (self.stencil_test
                && self.stencil_write != 0
                && self.stencil_ops.iter().any(|&op| changes(op)))
    }

    fn stencil_op(&self, op: u32, s: u32) -> u32 {
        let v = match op {
            0 => 0,
            0x1E01 => self.stencil_ref,
            0x1E02 => (s + 1).min(0xFF),
            0x1E03 => s.saturating_sub(1),
            0x150A => !s & 0xFF,
            0x8507 => (s + 1) & 0xFF,
            0x8508 => s.wrapping_sub(1) & 0xFF,
            _ => s,
        };
        (s & !self.stencil_write) | (v & self.stencil_write)
    }

    /// Runs the tests for a fragment of colour `src` (RGBA) at depth `z`
    /// against the buffer's `depth` and `stencil` (when there is a zeta
    /// surface).
    /// Whether the fragment fails the stencil or depth test, decided
    /// before its colour exists — `None` when that cannot be decided early:
    /// the alpha test comes first and, with the stencil test on, a fragment
    /// it rejects must leave the stencil alone (nor when a texture stage
    /// may drop it, `kills`, for the same reason). A failed fragment can skip
    /// texturing and the combiners; [`Self::test`] with any colour then
    /// gives its stencil update.
    pub(crate) fn fails_early(
        &self,
        z: u32,
        zeta: Option<(u32, u32)>,
        kills: bool,
    ) -> Option<bool> {
        if (self.alpha_test || kills) && self.stencil_test {
            return None;
        }
        let Some((depth, stencil)) = zeta else { return Some(false) };
        let stencil_fails = self.stencil_test
            && !compare(
                self.stencil_func,
                self.stencil_ref & self.stencil_mask,
                stencil & self.stencil_mask,
            );
        Some(stencil_fails || (self.depth_test && !compare(self.depth_func, z, depth)))
    }

    pub(crate) fn test(&self, src: [f32; 4], z: u32, zeta: Option<(u32, u32)>) -> Outcome {
        let mut out = Outcome { stencil: None, depth: None, color: None };
        if self.alpha_test {
            let a = (src[3].clamp(0.0, 1.0) * 255.0).round() as u32;
            if !compare(self.alpha_func, a, self.alpha_ref) {
                return out;
            }
        }
        if let Some((depth, stencil)) = zeta {
            let set = |out: &mut Outcome, op: u32| {
                let s = self.stencil_op(op, stencil);
                if s != stencil {
                    out.stencil = Some(s);
                }
            };
            if self.stencil_test
                && !compare(
                    self.stencil_func,
                    self.stencil_ref & self.stencil_mask,
                    stencil & self.stencil_mask,
                )
            {
                set(&mut out, self.stencil_ops[0]);
                return out;
            }
            if self.depth_test && !compare(self.depth_func, z, depth) {
                if self.stencil_test {
                    set(&mut out, self.stencil_ops[1]);
                }
                return out;
            }
            if self.stencil_test {
                set(&mut out, self.stencil_ops[2]);
            }
            if self.depth_test && self.depth_write {
                out.depth = Some(z);
            }
        }
        out.color = Some(src);
        out
    }

    /// Blends `src` over `dst` (both RGBA 0–1).
    pub(crate) fn blend(&self, src: [f32; 4], dst: [f32; 4]) -> [f32; 4] {
        if !self.blend {
            return src;
        }
        let c = self.blend_color;
        let constant = [
            ((c >> 16) & 0xFF) as f32 / 255.0,
            ((c >> 8) & 0xFF) as f32 / 255.0,
            (c & 0xFF) as f32 / 255.0,
            (c >> 24) as f32 / 255.0,
        ];
        let factor = |f: u32, i: usize| -> f32 {
            match f {
                0 => 0.0,
                1 => 1.0,
                0x300 => src[i],
                0x301 => 1.0 - src[i],
                0x302 => src[3],
                0x303 => 1.0 - src[3],
                0x304 => dst[3],
                0x305 => 1.0 - dst[3],
                0x306 => dst[i],
                0x307 => 1.0 - dst[i],
                0x308 => {
                    if i == 3 {
                        1.0
                    } else {
                        src[3].min(1.0 - dst[3])
                    }
                }
                0x8001 => constant[i],
                0x8002 => 1.0 - constant[i],
                0x8003 => constant[3],
                0x8004 => 1.0 - constant[3],
                _ => 1.0,
            }
        };
        std::array::from_fn(|i| {
            let (s, d) = (src[i] * factor(self.sfactor, i), dst[i] * factor(self.dfactor, i));
            let v = match self.equation {
                0x8007 => src[i].min(dst[i]),
                0x8008 => src[i].max(dst[i]),
                0x800A => s - d,
                0x800B => d - s,
                _ => s + d,
            };
            v.clamp(0.0, 1.0)
        })
    }
}

xbox_state::fields!(Fragment {
    alpha_test,
    alpha_func,
    alpha_ref,
    blend,
    sfactor,
    dfactor,
    blend_color,
    equation,
    depth_test,
    depth_func,
    depth_write,
    stencil_test,
    stencil_write,
    stencil_func,
    stencil_ref,
    stencil_mask,
    stencil_ops,
    color_mask,
});

#[cfg(test)]
mod tests {
    use super::Fragment;

    #[test]
    fn alpha_blending() {
        let mut f = Fragment::default();
        f.method(0x0304, 1);
        f.method(0x0344, 0x302);
        f.method(0x0348, 0x303);
        let out = f.blend([1.0, 0.0, 0.0, 0.25], [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(out, [0.25, 0.0, 0.75, 0.8125]);
    }

    #[test]
    fn stencil_operations_respect_the_write_mask() {
        let mut f = Fragment::default();
        f.method(0x0360, 0x0F);
        f.method(0x0368, 0xAB);
        assert_eq!(f.stencil_op(0x1E01, 0x50), 0x5B, "replace through mask 0x0F");
        assert_eq!(f.stencil_op(0x1E02, 0x5F), 0x50, "only the masked bits of 0x60 are written");
    }

    #[test]
    fn hidden_fragments_are_found_before_shading_when_that_is_exact() {
        let mut f = Fragment::default();
        f.method(0x030C, 1);
        f.method(0x0354, 0x201); // LESS
        let zeta = Some((100, 0));
        assert_eq!(f.fails_early(150, zeta, false), Some(true), "behind");
        assert_eq!(f.fails_early(50, zeta, false), Some(false), "in front");
        // The alpha test alone does not stop it: no stencil to protect.
        f.method(0x0300, 1);
        assert_eq!(f.fails_early(150, zeta, false), Some(true));
        // With the stencil test too, an alpha-rejected fragment must leave
        // the stencil alone: only the full test decides.
        f.method(0x032C, 1);
        assert_eq!(f.fails_early(150, zeta, false), None);
        // Without the alpha test, the stencil test decides early as well.
        f.method(0x0300, 0);
        f.method(0x0364, 0x200); // NEVER
        assert_eq!(f.fails_early(50, zeta, false), Some(true), "stencil fails");
        // Not if a texture stage may drop the fragment.
        assert_eq!(f.fails_early(50, zeta, true), None);
    }
}
