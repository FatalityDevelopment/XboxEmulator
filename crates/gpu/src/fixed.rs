//! The fixed-function vertex pipeline: what happens to a vertex when no
//! vertex program runs. Its position goes through the model-view matrices
//! (blended by weights when skinning) and the composite matrix; its colours
//! come from up to eight lights, its texture coordinates from the vertex,
//! a generator or both and a texture matrix, its fog from the distance.
//!
//! | method | state |
//! |--------|-------|
//! | 0x0294 | light control: bit 0 separate specular, 16 local eye, 17 the secondary colour's own alpha |
//! | 0x0298 | colour material: where emission, ambient, diffuse and specular come from, two bits each (front, then back): 0 the material, 1 the vertex's diffuse, 2 its specular |
//! | 0x02A0 | fog generation: 0 specular alpha, 1 radial, 2 planar, 3 absolute planar, 6 the fog coordinate |
//! | 0x0314 | lighting on |
//! | 0x0318 | point parameters on (0x0A30: the eight parameters) |
//! | 0x0328 | skinning: 0 off, 1/3/5 two/three/four matrices with the last weight the rest to 1, 2/4/6 with a weight each |
//! | 0x03A4 | normalize the normals |
//! | 0x03A8, 0x03B4 | the material's emission and alpha (back: 0x17B0, 0x17AC) |
//! | 0x03B8 | the secondary colour on (vertex programs too) |
//! | 0x03BC | the lights, two bits each: 0 off, 1 infinite, 2 local, 3 spot |
//! | 0x03C0 | texture coordinate generation: S, T, R, Q of each unit |
//! | 0x0420 | the texture matrices on |
//! | 0x09CC | reflections see the viewer at infinity |
//! | 0x09E0 | the specular curve (back: 0x1E28) |
//! | 0x0A10 | the scene's ambient colour (back: 0x17A0) |
//! | 0x0C00 | the lights' back colours, 0x40 bytes each |
//! | 0x1000 | the lights, 0x80 bytes each (see [`light`]) |
//! | 0x17C4 | two-sided lighting |
//!
//! The driver multiplies the lights' colours by the material's, so there is
//! no material colour here beyond emission. Matrices are rows of the
//! constant memory (see [`crate::vsh`]); a matrix times a vector is a dot
//! product a row.
//!
//! The curves of highlights and of a spot light's edge are the rational
//! approximation (x + L) / (M x + N) of US patent 6417851. Behaviour:
//! xboxdevwiki's "NV2A" pages, the OpenGL 1.x lighting equations and xemu's
//! fixed-function shader.
//!
//! None of these registers are in save states, which came before them: they
//! are replayed from Kelvin's method record ([`Fixed::METHODS`]).

use crate::pgraph::attr;

type V3 = [f32; 3];
type V4 = [f32; 4];

/// Rows of the constant memory the fixed-function pipeline reads.
mod row {
    pub(super) const COMPOSITE: usize = 0;
    /// Four model-view matrices, each followed by its inverse.
    pub(super) const MODEL_VIEW: usize = 8;
    pub(super) const INVERSE_MODEL_VIEW: usize = 12;
    pub(super) const EYE: usize = 56;
    pub(super) const FOG_PLANE: usize = 57;
    pub(super) const VIEWPORT_OFFSET: usize = 59;
    /// Four units' generation planes, each followed by its matrix.
    pub(super) const TEXGEN: usize = 64;
    pub(super) const TEXTURE_MATRIX: usize = 68;
    /// From one matrix (or unit) to the next.
    pub(super) const STRIDE: usize = 8;
}

/// Words of a light (methods 0x1000 + 0x80 × light).
mod light {
    pub(super) const AMBIENT: usize = 0;
    pub(super) const DIFFUSE: usize = 3;
    pub(super) const SPECULAR: usize = 6;
    /// How far a local light reaches.
    pub(super) const RANGE: usize = 9;
    /// An infinite light's half vector and direction.
    pub(super) const HALF: usize = 10;
    pub(super) const DIRECTION: usize = 13;
    /// A spot light's edge curve (L, M, N) and its direction with the
    /// cosine's offset.
    pub(super) const FALLOFF: usize = 16;
    pub(super) const SPOT: usize = 19;
    pub(super) const POSITION: usize = 23;
    /// Constant, linear and quadratic attenuation.
    pub(super) const ATTENUATION: usize = 26;
}

/// Texture coordinate generators.
mod texgen {
    pub(super) const EYE_LINEAR: u32 = 0x2400;
    pub(super) const OBJECT_LINEAR: u32 = 0x2401;
    pub(super) const SPHERE_MAP: u32 = 0x2402;
    pub(super) const NORMAL_MAP: u32 = 0x8511;
    pub(super) const REFLECTION_MAP: u32 = 0x8512;
}

/// Fog generators.
mod foggen {
    pub(super) const SPECULAR_ALPHA: u32 = 0;
    pub(super) const RADIAL: u32 = 1;
    pub(super) const PLANAR: u32 = 2;
    pub(super) const ABS_PLANAR: u32 = 3;
}

/// The largest highlight factor.
const SPECULAR_MAX: f32 = 10_000.0;

/// The largest point the hardware draws, in pixels.
const POINT_MAX: f32 = 63.875;

/// The material as one side of a surface sees it.
#[derive(Debug, Clone, Copy, Default)]
struct Side {
    emission: V3,
    alpha: f32,
    ambient: V3,
    /// The highlight curve's L, M and N.
    specular: V3,
}

/// The fixed-function pipeline's registers.
#[derive(Debug, Clone)]
pub(crate) struct Fixed {
    lighting: bool,
    control: u32,
    material: u32,
    fog: u32,
    skin: u32,
    normalize: bool,
    specular: bool,
    lights_on: u32,
    texgen: [[u32; 4]; 4],
    matrices: [bool; 4],
    infinite_viewer: bool,
    /// The front and the back.
    sides: [Side; 2],
    lights: [[f32; 32]; 8],
    back_lights: [[f32; 16]; 8],
    two_sided: bool,
    point_params: bool,
    points: [f32; 8],
}

impl Default for Fixed {
    fn default() -> Self {
        Self {
            lighting: false,
            control: 0,
            material: 0,
            fog: 0,
            skin: 0,
            normalize: false,
            specular: false,
            lights_on: 0,
            texgen: [[0; 4]; 4],
            matrices: [false; 4],
            infinite_viewer: false,
            sides: [Side::default(); 2],
            lights: [[0.0; 32]; 8],
            back_lights: [[0.0; 16]; 8],
            two_sided: false,
            point_params: false,
            points: [0.0; 8],
        }
    }
}

/// A vertex out of the fixed-function pipeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Output {
    /// Screen x and y, depth, and w.
    pub(crate) position: V4,
    /// The primary and secondary colours of the front, then of the back.
    pub(crate) colors: [[V4; 2]; 2],
    pub(crate) fog: f32,
    pub(crate) tex: [V4; 4],
}

fn dot3(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dot4(a: V4, b: V4) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn xyz([x, y, z, _]: V4) -> V3 {
    [x, y, z]
}

/// `v` at length 1 (0 stays 0).
fn unit(v: V3) -> V3 {
    let n = dot3(v, v).sqrt();
    if n > 0.0 { v.map(|c| c / n) } else { v }
}

/// Three words of a light.
fn three(words: &[f32], at: usize) -> V3 {
    [words[at], words[at + 1], words[at + 2]]
}

/// `v` through the matrix whose rows start at `at`.
fn through(c: &[V4], at: usize, v: V4) -> V4 {
    std::array::from_fn(|i| dot4(c[at + i], v))
}

/// The rational curve (x + L) / (M x + N), 0 from x = −L down; `max` where
/// it has no end.
fn curve([l, m, n]: V3, x: f32, max: f32) -> f32 {
    if x <= -l {
        return 0.0;
    }
    let below = m * x + n;
    if below == 0.0 {
        max
    } else if below > 0.0 {
        ((x + l) / below).clamp(0.0, max)
    } else {
        0.0
    }
}

/// The direction `u` reflected about the normal `n`.
fn reflected(u: V3, n: V3) -> V3 {
    let d = 2.0 * dot3(n, u);
    std::array::from_fn(|i| u[i] - d * n[i])
}

/// A light where a vertex is.
struct Ray {
    /// Towards the light.
    direction: V3,
    half: V3,
    attenuation: f32,
}

impl Fixed {
    /// The methods held here, for replaying them.
    pub(crate) const METHODS: [std::ops::RangeInclusive<u32>; 14] = [
        0x0294..=0x0298,
        0x02A0..=0x02A0,
        0x0314..=0x0318,
        0x0328..=0x0328,
        0x03A4..=0x03FC,
        0x0420..=0x042C,
        0x09CC..=0x09CC,
        0x09E0..=0x09F4,
        0x0A10..=0x0A18,
        0x0A30..=0x0A4C,
        0x0C00..=0x0DFC,
        0x1000..=0x13FC,
        0x17A0..=0x17C4,
        0x1E28..=0x1E3C,
    ];

    /// A method; false if it is not one of these.
    pub(crate) fn method(&mut self, method: u32, v: u32) -> bool {
        let f = f32::from_bits(v);
        // The word of a register block starting at `base`.
        let word = |base: u32| ((method - base) / 4) as usize;
        let [front, back] = &mut self.sides;
        match method {
            0x0294 => self.control = v,
            0x0298 => self.material = v,
            0x02A0 => self.fog = v,
            0x0314 => self.lighting = v != 0,
            0x0318 => self.point_params = v != 0,
            0x0328 => self.skin = v,
            0x03A4 => self.normalize = v != 0,
            0x03A8..=0x03B0 => front.emission[word(0x03A8)] = f,
            0x03B4 => front.alpha = f,
            0x03B8 => self.specular = v != 0,
            0x03BC => self.lights_on = v,
            0x03C0..=0x03FC => self.texgen[word(0x03C0) / 4][word(0x03C0) % 4] = v,
            0x0420..=0x042C => self.matrices[word(0x0420)] = v != 0,
            0x09CC => self.infinite_viewer = v & 1 != 0,
            0x09E0..=0x09E8 => front.specular[word(0x09E0)] = f,
            0x0A10..=0x0A18 => front.ambient[word(0x0A10)] = f,
            0x0A30..=0x0A4C => self.points[word(0x0A30)] = f,
            0x0C00..=0x0DFC => self.back_lights[word(0x0C00) / 16][word(0x0C00) % 16] = f,
            0x1000..=0x13FC => self.lights[word(0x1000) / 32][word(0x1000) % 32] = f,
            0x17A0..=0x17A8 => back.ambient[word(0x17A0)] = f,
            0x17AC => back.alpha = f,
            0x17B0..=0x17B8 => back.emission[word(0x17B0)] = f,
            0x17C4 => self.two_sided = v != 0,
            0x1E28..=0x1E30 => back.specular[word(0x1E28)] = f,
            _ => return false,
        }
        true
    }

    /// Whether a point's size depends on its vertex.
    pub(crate) fn sizes_points(&self) -> bool {
        self.point_params
    }

    /// Whether back faces have colours of their own.
    pub(crate) fn two_sided(&self) -> bool {
        self.two_sided
    }

    /// Whether all a vertex goes through is the composite matrix, its
    /// colours and coordinates unchanged (`fog`: and fog is on).
    pub(crate) fn plain(&self, fog: bool) -> bool {
        !self.lighting
            && self.skin == 0
            && self.matrices == [false; 4]
            && self.texgen == [[0; 4]; 4]
            && (!fog || self.fog > foggen::ABS_PLANAR)
    }

    /// What becomes of the secondary colour, for a host renderer: bit 0
    /// whether it is on, bit 1 whether it keeps its alpha.
    pub(crate) fn secondary(&self) -> u32 {
        u32::from(self.specular) | (self.control >> 17 & 1) << 1
    }

    /// The colours as they leave the vertex pipeline (a vertex program's
    /// too): the secondary is black unless on, its alpha 1 unless kept, and
    /// both are clamped to 0–1.
    pub(crate) fn finish(&self, [primary, secondary]: [V4; 2]) -> [V4; 2] {
        // What is not a number counts as 1.
        let clamp = |c: V4| c.map(|x| if x.is_nan() { 1.0 } else { x.clamp(0.0, 1.0) });
        let mut secondary = if self.specular { clamp(secondary) } else { [0.0, 0.0, 0.0, 1.0] };
        if self.control & 1 << 17 == 0 {
            secondary[3] = 1.0;
        }
        [clamp(primary), secondary]
    }

    /// A point's size: `fixed`, or with point parameters from the distance
    /// to the eye (of a vertex program, `program` instead).
    pub(crate) fn point_size(
        &self,
        fixed: f32,
        program: Option<f32>,
        attrs: &[V4; attr::COUNT],
        c: &[V4],
    ) -> f32 {
        if !self.point_params {
            return fixed;
        }
        if let Some(size) = program {
            return size;
        }
        let [a, b, q, range, _, _, bias, min] = self.points;
        let eye = xyz(through(c, row::MODEL_VIEW, attrs[attr::POSITION]));
        let d = dot3(eye, eye).sqrt();
        let size = 1.0 / (a + b * d + q * d * d).sqrt() + bias;
        let low = min.min(POINT_MAX);
        let high = (range + low).min(POINT_MAX).max(low);
        (size * range + min).max(low).min(high)
    }

    /// Runs the pipeline over a vertex's attributes with the constants `c`.
    /// `fog`: whether the fog coordinate is wanted.
    pub(crate) fn run(&self, attrs: &[V4; attr::COUNT], c: &[V4], fog: bool) -> Output {
        let position = attrs[attr::POSITION];
        // Eye space costs two matrices: only for what reads it.
        let (eye, normal) =
            if self.plain(fog) { (position, [0.0; 3]) } else { self.eye_space(attrs, c) };
        let mut tex: [V4; 4] = std::array::from_fn(|u| attrs[attr::TEXTURE0 + u]);
        for (u, t) in tex.iter_mut().enumerate() {
            let at = u * row::STRIDE;
            if self.texgen[u] != [0; 4] {
                *t = self.generate(self.texgen[u], *t, position, eye, normal, |i| {
                    c[row::TEXGEN + at + i]
                });
            }
            if self.matrices[u] {
                *t = through(c, row::TEXTURE_MATRIX + at, *t);
            }
        }
        let colors = self.colors(attrs, eye, normal, c);
        let fog = match self.fog {
            _ if !fog => 0.0,
            foggen::SPECULAR_ALPHA => attrs[attr::SPECULAR][3].clamp(0.0, 1.0),
            foggen::RADIAL => dot3(xyz(eye), xyz(eye)).sqrt(),
            foggen::PLANAR | foggen::ABS_PLANAR => {
                let plane = c[row::FOG_PLANE];
                let d = dot3(xyz(plane), xyz(eye)) + plane[3];
                if self.fog == foggen::ABS_PLANAR { d.abs() } else { d }
            }
            _ => attrs[attr::FOG][0],
        };
        // Without skinning the composite matrix includes the model-view.
        let p = through(c, row::COMPOSITE, if self.skin == 0 { position } else { eye });
        let w = if p[3] == 0.0 { 1.0 } else { p[3] };
        let offset = c[row::VIEWPORT_OFFSET];
        Output {
            position: [p[0] / w + offset[0], p[1] / w + offset[1], p[2] / w, w],
            colors,
            fog,
            tex,
        }
    }

    /// The position and normal in eye space: through the model-view matrix
    /// (the normal through its inverse), or several blended by the vertex's
    /// weights.
    fn eye_space(&self, attrs: &[V4; attr::COUNT], c: &[V4]) -> (V4, V3) {
        let position = attrs[attr::POSITION];
        let [x, y, z, _] = attrs[attr::NORMAL];
        let normal = [x, y, z, 0.0];
        let model = |m: usize| through(c, row::MODEL_VIEW + m * row::STRIDE, position);
        let inverse = |m: usize| xyz(through(c, row::INVERSE_MODEL_VIEW + m * row::STRIDE, normal));
        let (eye, normal) = if self.skin == 0 {
            (model(0), inverse(0))
        } else {
            let count = (self.skin as usize).div_ceil(2).min(3) + 1;
            let mut weights = attrs[attr::WEIGHT];
            if self.skin % 2 == 1 {
                // The last weight makes them add up to 1.
                weights[count - 1] = 1.0 - weights[..count - 1].iter().sum::<f32>();
            }
            let (mut eye, mut blended) = ([0.0; 4], [0.0; 3]);
            for (m, &w) in weights.iter().enumerate().take(count) {
                for (sum, v) in eye.iter_mut().zip(model(m)) {
                    *sum += w * v;
                }
                for (sum, v) in blended.iter_mut().zip(inverse(m)) {
                    *sum += w * v;
                }
            }
            (eye, blended)
        };
        (eye, if self.normalize { unit(normal) } else { normal })
    }

    /// A unit's coordinates `from` the vertex, each component replaced by
    /// its generator's, if it has one.
    fn generate(
        &self,
        modes: [u32; 4],
        from: V4,
        position: V4,
        eye: V4,
        normal: V3,
        plane: impl Fn(usize) -> V4,
    ) -> V4 {
        let reflection = || {
            let u = if self.infinite_viewer { [0.0, 0.0, 1.0] } else { unit(xyz(eye)) };
            reflected(u, normal)
        };
        std::array::from_fn(|i| match modes[i] {
            texgen::EYE_LINEAR => dot4(plane(i), eye),
            texgen::OBJECT_LINEAR => dot4(plane(i), position),
            texgen::SPHERE_MAP if i < 2 => {
                let r = reflection();
                let m = 2.0 * (r[0] * r[0] + r[1] * r[1] + (r[2] + 1.0) * (r[2] + 1.0)).sqrt();
                r[i] / m + 0.5
            }
            texgen::REFLECTION_MAP if i < 3 => reflection()[i],
            texgen::NORMAL_MAP if i < 3 => normal[i],
            _ => from[i],
        })
    }

    /// The colours: the vertex's own, or lit.
    fn colors(&self, attrs: &[V4; attr::COUNT], eye: V4, normal: V3, c: &[V4]) -> [[V4; 2]; 2] {
        let own = [attrs[attr::DIFFUSE], attrs[attr::SPECULAR]];
        if !self.lighting {
            let back = if self.two_sided {
                [[0.0, 0.0, 0.0, 1.0]; 2]
            } else {
                [attrs[attr::BACK_DIFFUSE], attrs[attr::BACK_SPECULAR]]
            };
            return [self.finish(own), self.finish(back)];
        }
        let viewer = (self.control >> 16 & 1 != 0).then(|| {
            let (e, p) = (c[row::EYE], eye);
            unit(std::array::from_fn(|i| e[i] / e[3] - p[i] / p[3]))
        });
        let rays: [Option<Ray>; 8] = std::array::from_fn(|i| self.ray(i, eye, viewer));
        let side = |back: usize| {
            let [mut primary, mut secondary] = self.lit(back, own, normal, &rays);
            if self.specular && self.control & 1 == 0 {
                // One colour: the highlights join it, and the vertex's own
                // secondary colour goes through.
                for (p, s) in primary.iter_mut().zip(secondary).take(3) {
                    *p += s;
                }
                secondary = own[1];
            }
            self.finish([primary, secondary])
        };
        let front = side(0);
        [front, if self.two_sided { side(1) } else { front }]
    }

    /// Light `i` as it reaches a vertex at `eye`; `None` when it is off or
    /// too far.
    fn ray(&self, i: usize, eye: V4, viewer: Option<V3>) -> Option<Ray> {
        let l = &self.lights[i];
        let kind = self.lights_on >> (2 * i) & 3;
        if kind == 0 {
            return None;
        }
        let add = |a: V3, b: V3| std::array::from_fn(|k| a[k] + b[k]);
        if kind == 1 {
            let direction = unit(three(l, light::DIRECTION));
            let half = viewer.map_or(three(l, light::HALF), |v| unit(add(direction, v)));
            return Some(Ray { direction, half, attenuation: 1.0 });
        }
        let at = three(l, light::POSITION);
        let to: V3 = std::array::from_fn(|k| at[k] - eye[k] / eye[3]);
        let d = dot3(to, to).sqrt();
        if d > l[light::RANGE] {
            return None;
        }
        let direction = unit(to);
        let [constant, linear, quadratic] = three(l, light::ATTENUATION);
        let mut attenuation = 1.0 / (constant + linear * d + quadratic * d * d);
        if kind == 3 {
            // From 1 inside the cone to 0 at its edge.
            let s = dot3(three(l, light::SPOT), direction) + l[light::SPOT + 3];
            if s <= 0.0 {
                attenuation = 0.0;
            } else if s < 1.0 {
                attenuation *= curve(three(l, light::FALLOFF), s, 1.0);
            }
        }
        let half = unit(viewer.map_or(direction, |v| add(direction, v)));
        Some(Ray { direction, half, attenuation })
    }

    /// The lit colours (primary, highlights) of the front (0) or back (1).
    fn lit(&self, back: usize, own: [V4; 2], normal: V3, rays: &[Option<Ray>; 8]) -> [V4; 2] {
        let material = &self.sides[back];
        let normal = if back == 0 { normal } else { normal.map(|n| -n) };
        // Where a colour comes from: `None` the material (whose colour the
        // driver put in the lights'), else the vertex.
        let source = |k: usize| match self.material >> (8 * back + 2 * k) & 3 {
            1 => Some(own[0]),
            2 => Some(own[1]),
            _ => None,
        };
        let factor = |s: Option<V4>| s.map_or([1.0; 3], xyz);
        let [emission, ambient, diffuse, specular] = [0, 1, 2, 3].map(source);
        // The unlit part. The scene's ambient holds the terms that come from
        // the material; the emission register scales the one that does not.
        let mut color: V3 = match (emission, ambient) {
            (Some(e), Some(a)) => std::array::from_fn(|i| e[i] + a[i] * material.emission[i]),
            (None, None) => material.ambient,
            (Some(s), None) | (None, Some(s)) => {
                std::array::from_fn(|i| material.ambient[i] + s[i] * material.emission[i])
            }
        };
        let mut highlight = [0.0; 3];
        let (ambient, specular) = (factor(ambient), factor(specular));
        let diffuse_factor = factor(diffuse);
        for (i, ray) in rays.iter().enumerate() {
            let Some(ray) = ray else { continue };
            let words: &[f32] = if back == 0 { &self.lights[i] } else { &self.back_lights[i] };
            let facing = dot3(normal, ray.direction).max(0.0);
            let shine = if facing > 0.0 {
                curve(material.specular, dot3(normal, ray.half).max(0.0), SPECULAR_MAX)
            } else {
                0.0
            };
            for k in 0..3 {
                color[k] += ray.attenuation
                    * (ambient[k] * words[light::AMBIENT + k]
                        + diffuse_factor[k] * words[light::DIFFUSE + k] * facing);
                highlight[k] += ray.attenuation * specular[k] * words[light::SPECULAR + k] * shine;
            }
        }
        let alpha = diffuse.map_or(material.alpha, |d| d[3]);
        let ([r, g, b], [hr, hg, hb]) = (color, highlight);
        [[r, g, b, alpha], [hr, hg, hb, own[1][3]]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const F: fn(f32) -> u32 = f32::to_bits;

    /// The pipeline with its registers and matrices (all the identity), and
    /// a vertex at (1, 2, 2) with normal (0, 0, 1), diffuse (0.5, 0.25, 1,
    /// 0.5) and specular (0.1, 0.2, 0.3, 0.75).
    struct Scene {
        fixed: Fixed,
        c: Vec<V4>,
        attrs: [V4; attr::COUNT],
    }

    impl Scene {
        fn new() -> Self {
            let mut c = vec![[0.0; 4]; 192];
            for base in (0..40).step_by(4).chain((64..96).step_by(4)) {
                for i in 0..4 {
                    c[base + i][i] = 1.0;
                }
            }
            let mut attrs = [[0.0, 0.0, 0.0, 1.0]; attr::COUNT];
            attrs[attr::POSITION] = [1.0, 2.0, 2.0, 1.0];
            attrs[attr::NORMAL] = [0.0, 0.0, 1.0, 0.0];
            attrs[attr::DIFFUSE] = [0.5, 0.25, 1.0, 0.5];
            attrs[attr::SPECULAR] = [0.1, 0.2, 0.3, 0.75];
            Self { fixed: Fixed::default(), c, attrs }
        }

        fn m(&mut self, method: u32, words: &[u32]) -> &mut Self {
            for (i, &w) in words.iter().enumerate() {
                assert!(self.fixed.method(method + 4 * i as u32, w));
            }
            self
        }

        /// Floats.
        fn f(&mut self, method: u32, words: &[f32]) -> &mut Self {
            self.m(method, &words.iter().map(|&w| F(w)).collect::<Vec<_>>())
        }

        fn run(&self) -> Output {
            self.fixed.run(&self.attrs, &self.c, true)
        }

        fn close(&self, got: V4, want: V4) {
            let off = got.iter().zip(want).any(|(g, w)| (g - w).abs() > 1e-5);
            assert!(!off, "{got:?} should be {want:?}");
        }
    }

    #[test]
    fn replayed_methods_are_all_there_is() {
        let held = |m: u32| Fixed::METHODS.iter().any(|r| r.contains(&m));
        for m in (0..0x2000).step_by(4) {
            assert!(!Fixed::default().method(m, 0) || held(m), "{m:#x} would not be replayed");
        }
    }

    #[test]
    fn the_position_is_divided_and_offset() {
        let mut s = Scene::new();
        s.c[row::COMPOSITE + 3] = [0.0, 0.0, 1.0, 0.0]; // w = z
        s.c[row::VIEWPORT_OFFSET] = [0.5, 0.25, 9.0, 0.0];
        assert_eq!(s.run().position, [1.0, 1.25, 1.0, 2.0]);
    }

    #[test]
    fn an_infinite_light() {
        let mut s = Scene::new();
        // The light at 60° from the normal, its half vector on it.
        s.m(0x0314, &[1]).m(0x03BC, &[1]).f(0x0A10, &[0.1, 0.1, 0.1]).f(0x03B4, &[0.8]);
        s.f(0x1000, &[0.05, 0.0, 0.0, 0.6, 0.4, 0.2, 0.5, 0.5, 0.25]);
        s.f(0x1028, &[0.0, 0.0, 1.0]);
        s.f(0x1034, &[0.0, 3.0f32.sqrt(), 1.0]);
        // Highlights: (x + 0) / (0 x + 2) at x = 1.
        s.f(0x09E0, &[0.0, 0.0, 2.0]);
        s.close(s.run().colors[0][0], [0.45, 0.3, 0.2, 0.8]);
        // The secondary colour is off, then the highlights join the
        // primary, then they stay apart, then keep the vertex's alpha.
        assert_eq!(s.run().colors[0][1], [0.0, 0.0, 0.0, 1.0]);
        s.m(0x03B8, &[1]);
        s.close(s.run().colors[0][0], [0.7, 0.55, 0.325, 0.8]);
        s.close(s.run().colors[0][1], [0.1, 0.2, 0.3, 1.0]);
        s.m(0x0294, &[1]);
        s.close(s.run().colors[0][0], [0.45, 0.3, 0.2, 0.8]);
        s.close(s.run().colors[0][1], [0.25, 0.25, 0.125, 1.0]);
        s.m(0x0294, &[1 | 1 << 17]);
        s.close(s.run().colors[0][1], [0.25, 0.25, 0.125, 0.75]);
        // Away from the light: only what is ambient.
        s.attrs[attr::NORMAL] = [0.0, 0.0, -1.0, 0.0];
        s.close(s.run().colors[0][0], [0.15, 0.1, 0.1, 0.8]);
        s.close(s.run().colors[0][1], [0.0, 0.0, 0.0, 0.75]);
        // ... unless it is the back that shows.
        s.m(0x17C4, &[1]).f(0x0C0C, &[0.0, 1.0, 0.0]).f(0x17AC, &[0.3]);
        s.close(s.run().colors[1][0], [0.0, 0.5, 0.0, 0.3]);
    }

    #[test]
    fn colours_from_the_vertex() {
        let mut s = Scene::new();
        s.m(0x0314, &[1]).m(0x03BC, &[1]).f(0x0A10, &[0.1, 0.1, 0.1]);
        s.f(0x03A8, &[0.2, 0.2, 0.2]).f(0x1034, &[0.0, 0.0, 1.0]);
        s.f(0x1000, &[0.1, 0.1, 0.1, 0.5, 0.5, 0.5]);
        // Diffuse from the diffuse colour, and its alpha.
        s.m(0x0298, &[1 << 4]);
        s.close(s.run().colors[0][0], [0.45, 0.325, 0.7, 0.5]);
        // Ambient too: scaled by the emission register, lit by the light's.
        s.m(0x0298, &[1 << 4 | 1 << 2]);
        s.close(s.run().colors[0][0], [0.5, 0.3, 0.9, 0.5]);
        // Emission from specular, ambient from diffuse: no scene ambient.
        s.m(0x0298, &[2 | 1 << 2]).f(0x1000, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        s.close(s.run().colors[0][0], [0.2, 0.25, 0.5, 0.0]);
    }

    #[test]
    fn local_lights_fade_and_spots_have_edges() {
        let mut s = Scene::new();
        s.m(0x0314, &[1]).m(0x03BC, &[2 << 4]); // light 2
        s.f(0x110C, &[1.0, 1.0, 1.0]);
        // Straight above, 2 away: 1 / (1 + 0.25 × 2 + 0.125 × 4) = 0.5.
        s.f(0x115C, &[1.0, 2.0, 4.0, 1.0, 0.25, 0.125]).f(0x1124, &[2.5]);
        s.close(s.run().colors[0][0], [0.5, 0.5, 0.5, 0.0]);
        s.f(0x1124, &[1.5]);
        s.close(s.run().colors[0][0], [0.0; 4]);
        // A spot: s = cosine − 0.5 = 0.5, on the line s / 1.
        s.f(0x1124, &[2.5]).m(0x03BC, &[3 << 4]);
        s.f(0x1140, &[0.0, 0.0, 1.0]).f(0x114C, &[0.0, 0.0, 1.0, -0.5]);
        s.close(s.run().colors[0][0], [0.25, 0.25, 0.25, 0.0]);
        s.f(0x1158, &[-1.0]);
        s.close(s.run().colors[0][0], [0.0; 4]);
        s.f(0x1158, &[0.0]);
        s.close(s.run().colors[0][0], [0.5, 0.5, 0.5, 0.0]);
    }

    #[test]
    fn a_local_eye_moves_the_highlight() {
        let mut s = Scene::new();
        s.m(0x0314, &[1]).m(0x03BC, &[1]).m(0x03B8, &[1]).m(0x0294, &[1 | 1 << 16]);
        s.f(0x1018, &[1.0, 1.0, 1.0]).f(0x1034, &[0.0, 0.0, 1.0]).f(0x09E0, &[0.0, 0.0, 1.0]);
        // The eye to the side at a right angle: the half vector at 45°.
        s.c[row::EYE] = [4.0, 2.0, 2.0, 1.0];
        let x = 0.5f32.sqrt();
        s.close(s.run().colors[0][1], [x, x, x, 1.0]);
    }

    #[test]
    fn skinning_blends_matrices() {
        let mut s = Scene::new();
        // Matrix 1 moves x by 8, matrix 2 y by 8.
        s.c[row::MODEL_VIEW + 8][3] = 8.0;
        s.c[row::MODEL_VIEW + 17][3] = 8.0;
        s.attrs[attr::WEIGHT] = [0.5, 0.25, 0.25, 0.0];
        let position = |s: &Scene| s.run().position[..2].to_vec();
        s.m(0x0328, &[1]); // two: 0.5 and what is left
        assert_eq!(position(&s), [5.0, 2.0]);
        s.m(0x0328, &[3]); // three: 0.5, 0.25 and what is left
        assert_eq!(position(&s), [3.0, 4.0]);
        s.m(0x0328, &[4]); // three weights
        assert_eq!(position(&s), [3.0, 4.0]);
        s.attrs[attr::WEIGHT] = [1.0, 0.0, 0.0, 0.0];
        s.m(0x0328, &[6]);
        assert_eq!(position(&s), [1.0, 2.0]);
    }

    #[test]
    fn coordinates_are_generated_and_transformed() {
        let mut s = Scene::new();
        s.c[row::MODEL_VIEW][3] = 1.0; // the eye sees x + 1
        s.c[row::TEXGEN + 8] = [2.0, 0.0, 0.0, 0.5];
        s.attrs[attr::TEXTURE0 + 1] = [7.0, 8.0, 9.0, 1.0];
        s.m(0x03D0, &[texgen::OBJECT_LINEAR]);
        assert_eq!(s.run().tex[1], [2.5, 8.0, 9.0, 1.0]);
        s.m(0x03D0, &[texgen::EYE_LINEAR]);
        assert_eq!(s.run().tex[1], [4.5, 8.0, 9.0, 1.0]);
        // Then the matrix: s and t swapped.
        s.c.swap(row::TEXTURE_MATRIX + 8, row::TEXTURE_MATRIX + 9);
        s.m(0x0424, &[1]);
        assert_eq!(s.run().tex[1], [8.0, 4.5, 9.0, 1.0]);
        // The normal; reflections with the viewer at infinity: straight
        // back, the middle of a sphere map... its edge, by the convention.
        s.m(0x03E0, &[texgen::NORMAL_MAP; 3]).m(0x09CC, &[1]);
        assert_eq!(s.run().tex[2], [0.0, 0.0, 1.0, 1.0]);
        s.m(0x03E0, &[texgen::REFLECTION_MAP; 3]);
        assert_eq!(s.run().tex[2], [0.0, 0.0, -1.0, 1.0]);
        // Facing sideways: straight on, r = (0, 0, 1), the sphere's middle.
        s.attrs[attr::NORMAL] = [0.0, 1.0, 0.0, 0.0];
        s.m(0x03E0, &[texgen::SPHERE_MAP; 2]);
        assert_eq!(s.run().tex[2][..2], [0.5, 0.5]);
    }

    #[test]
    fn fog_distances() {
        let mut s = Scene::new();
        s.c[row::FOG_PLANE] = [0.0, 0.0, -1.0, 0.5];
        s.attrs[attr::FOG][0] = 7.0;
        for (mode, want) in [(0, 0.75), (1, 3.0), (2, -1.5), (3, 1.5), (6, 7.0)] {
            s.m(0x02A0, &[mode]);
            assert_eq!(s.run().fog, want, "mode {mode}");
        }
    }
}
