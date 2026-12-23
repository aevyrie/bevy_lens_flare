//! Lens ghosts from a lens prescription, with paraxial optics.
//!
//! A ghost is light that reflects off one glass surface, back off an earlier one, and then
//! continues to the sensor. For every such pair of surfaces, a paraxial trace (heights and
//! slopes, linear in the ray) gives two numbers per wavelength:
//!
//! - where the ghost of a light lands, as a multiple `m` of where the light's own image is. The
//!   ghost of the whole image is the image scaled about its centre by `m`.
//! - how large it is: the ghost is an out-of-focus image of the aperture stop, scaled by how
//!   much the path magnifies the stop onto the sensor.
//!
//! Its brightness is the product of the two surfaces' reflectances. Air-glass surfaces have a
//! single-layer quarter-wave MgF₂ coating, whose reflectance depends on wavelength, which tints
//! the ghosts. Following the matrix formulation of Lee and Eisemann, *Practical Real-Time
//! Lens-Flare Rendering* (EGSR 2013), and the coating model of Hullin et al., *Physically-Based
//! Real-Time Lens Flare Rendering* (SIGGRAPH 2011).

use bevy::{
    math::{UVec2, Vec4},
    reflect::{Reflect, std_traits::ReflectDefault},
};

use crate::GpuGhost;

/// One refracting surface of a lens, listed front to back in a [`LensDesign`].
#[derive(Clone, Copy, Debug, PartialEq, Reflect)]
pub struct LensSurface {
    /// Radius of curvature in mm, positive when the centre of curvature is behind the surface.
    /// `0.0` is flat.
    pub radius: f32,
    /// Distance to the next surface along the axis, in mm.
    pub thickness: f32,
    /// Refractive index (d line, 587.6 nm) of the medium after the surface. `1.0` is air.
    pub n_d: f32,
    /// Abbe number of that medium, which sets how its index changes with wavelength. `0.0`
    /// for none.
    pub v_d: f32,
    /// Clear diameter, in mm.
    pub diameter: f32,
}

impl LensSurface {
    /// A surface followed by glass (or another medium) of index `n_d` and Abbe number `v_d`.
    pub const fn new(radius: f32, thickness: f32, n_d: f32, v_d: f32, diameter: f32) -> Self {
        Self {
            radius,
            thickness,
            n_d,
            v_d,
            diameter,
        }
    }

    /// A surface followed by air.
    pub const fn air(radius: f32, thickness: f32, diameter: f32) -> Self {
        Self::new(radius, thickness, 1.0, 0.0, diameter)
    }

    /// The aperture stop: a flat opening in air, `diameter` across at its widest.
    pub const fn stop(thickness: f32, diameter: f32) -> Self {
        Self::air(0.0, thickness, diameter)
    }
}

/// The anti-reflection coating on a lens's air-glass surfaces, which sets how bright its ghosts
/// are and tints them.
#[derive(Clone, Copy, Debug, PartialEq, Reflect)]
pub enum Coating {
    /// Bare glass, as on lenses before the 1940s: about 4 to 6% reflected at each air-glass
    /// surface, so the ghosts are bright and untinted.
    None,
    /// A single layer a quarter of a wavelength thick, which reflects least at `wavelength`
    /// (nm) and tints the ghosts with the colours it reflects most.
    QuarterWave {
        /// The coating's refractive index.
        index: f32,
        /// The wavelength it is designed for, in nm.
        wavelength: f32,
    },
}

impl Coating {
    /// Magnesium fluoride designed for 550 nm, the classic single coating: purple and amber
    /// ghosts.
    pub const MGF2: Self = Self::QuarterWave {
        index: 1.38,
        wavelength: 550.0,
    };
}

/// A lens whose internal reflections make the ghosts: its surfaces from front to back, which of
/// them is the aperture stop, and the coating on its air-glass surfaces.
///
/// Use one of the built-in designs, or describe your own from a prescription, for example from
/// a lens patent:
///
/// ```
/// # use bevy_lens_flare::{Coating, LensDesign, LensSurface};
/// let singlet = LensDesign {
///     surfaces: vec![
///         LensSurface::new(51.7, 5.0, 1.517, 64.2, 25.0),
///         LensSurface::air(0.0, 5.0, 25.0),
///         LensSurface::stop(0.0, 12.0),
///     ],
///     stop: 2,
///     coating: Coating::None,
/// };
/// ```
#[derive(Clone, Debug, PartialEq, Reflect)]
#[reflect(Default, Clone)]
pub struct LensDesign {
    /// The refracting surfaces in order from the front, including the stop.
    pub surfaces: Vec<LensSurface>,
    /// The index in [`surfaces`](Self::surfaces) of the aperture stop. The stop reflects
    /// nothing.
    pub stop: usize,
    /// The coating on every surface between air and glass.
    pub coating: Coating,
}

impl Default for LensDesign {
    fn default() -> Self {
        Self::double_gauss()
    }
}

impl LensDesign {
    /// A 50 mm f/2 double-Gauss, the classic normal lens: six elements in four groups, from
    /// US patent 2,673,491 (Tronnier) as tabulated in Smith, *Modern Lens Design*, scaled to
    /// 50 mm. MgF₂ coated.
    pub fn double_gauss() -> Self {
        Self::coated(
            vec![
                LensSurface::new(29.475, 3.76, 1.670, 47.1, 25.2),
                LensSurface::air(84.83, 0.12, 25.2),
                LensSurface::new(19.275, 4.025, 1.670, 47.1, 23.0),
                LensSurface::new(40.77, 3.275, 1.699, 30.1, 23.0),
                LensSurface::air(12.75, 5.705, 18.0),
                LensSurface::stop(4.5, 17.1),
                LensSurface::new(-14.495, 1.18, 1.603, 38.0, 17.0),
                LensSurface::new(40.77, 6.065, 1.658, 57.3, 20.0),
                LensSurface::air(-20.385, 0.19, 20.0),
                LensSurface::new(437.065, 3.22, 1.717, 48.0, 20.0),
                LensSurface::air(-39.73, 0.0, 20.0),
            ],
            5,
        )
    }

    /// A 50 mm f/5 Cooke triplet (Taylor, 1893): three elements, the simplest lens that
    /// corrects most aberrations, and so few ghosts. The SK16 / F2 example from the Optiland
    /// lens gallery; its diameters are estimated from its 10 mm entrance pupil. MgF₂ coated.
    pub fn cooke_triplet() -> Self {
        Self::coated(
            vec![
                LensSurface::new(22.01359, 3.25896, 1.62041, 60.32, 14.0),
                LensSurface::air(-435.76044, 6.00755, 14.0),
                LensSurface::new(-22.21328, 0.99997, 1.62004, 36.37, 11.0),
                LensSurface::air(20.29192, 0.0, 11.0),
                LensSurface::stop(4.75041, 10.0),
                LensSurface::new(79.68360, 2.95208, 1.62041, 60.32, 12.0),
                LensSurface::air(-18.39533, 0.0, 12.0),
            ],
            4,
        )
    }

    /// A 50 mm f/3.5 Zeiss Tessar: four elements in three groups. Swiss patent 314,381,
    /// example 1, as transcribed by photonstophotos.net with its diameters. MgF₂ coated.
    pub fn tessar() -> Self {
        Self::coated(
            vec![
                LensSurface::new(15.1503, 3.059, 1.62041, 60.3, 15.64),
                LensSurface::air(380.5595, 3.174, 14.76),
                LensSurface::new(-34.9072, 0.889, 1.59551, 39.2, 13.48),
                LensSurface::air(12.7472, 2.050, 12.76),
                LensSurface::stop(0.417, 11.586),
                LensSurface::new(329.5515, 0.861, 1.58144, 40.8, 12.66),
                LensSurface::new(10.8812, 6.214, 1.67003, 47.2, 13.50),
                LensSurface::air(-24.3596, 0.0, 13.50),
            ],
            4,
        )
    }

    /// A 24 mm f/2.8 retrofocus wide-angle, the Nikkor-N Auto 24mm: nine elements, so many
    /// ghosts. US patent 3,622,227, example 1, scaled to 24 mm, with the diameters and stop
    /// position of the photonstophotos.net transcription. MgF₂ coated.
    pub fn wide_angle_24mm() -> Self {
        Self::coated(
            vec![
                LensSurface::new(60.00, 2.7, 1.62041, 60.3, 41.70),
                LensSurface::air(21.50, 6.3, 31.86),
                LensSurface::new(90.00, 5.5, 1.62041, 60.3, 31.19),
                LensSurface::air(-90.00, 0.1, 29.51),
                LensSurface::new(30.00, 2.7, 1.62041, 60.3, 23.74),
                LensSurface::air(11.00, 9.8, 17.00),
                LensSurface::new(25.25, 4.0, 1.62004, 36.3, 14.34),
                LensSurface::new(-18.58, 3.0, 1.51823, 59.0, 14.34),
                LensSurface::air(-34.90, 1.0, 14.34),
                LensSurface::stop(1.5, 13.236),
                LensSurface::new(-85.00, 5.3, 1.78470, 26.1, 14.30),
                LensSurface::air(32.40, 2.35, 14.30),
                LensSurface::new(-120.00, 1.0, 1.78470, 26.1, 19.76),
                LensSurface::new(28.496, 5.4, 1.62041, 60.3, 19.76),
                LensSurface::air(-20.00, 0.1, 19.76),
                LensSurface::new(192.00, 3.5, 1.74400, 44.9, 22.68),
                LensSurface::air(-46.6152, 0.0, 22.68),
            ],
            9,
        )
    }

    /// A 180 mm f/2.8 telephoto, the AI Nikkor 180mm ED: five elements, a large front group
    /// far ahead of the stop. US patent 4,338,001, example 2, scaled to 180 mm, with the
    /// diameters and stop position of the photonstophotos.net transcription. MgF₂ coated.
    pub fn telephoto_180mm() -> Self {
        Self::coated(
            vec![
                LensSurface::new(99.022, 11.5, 1.50032, 81.9, 64.94),
                LensSurface::air(-140.839, 2.1, 64.94),
                LensSurface::new(-138.056, 3.7, 1.7495, 35.0, 64.94),
                LensSurface::air(373.000, 6.3, 64.94),
                LensSurface::new(77.774, 9.2, 1.65844, 50.8, 61.00),
                LensSurface::air(239.999, 58.1, 61.00),
                LensSurface::stop(32.8, 31.503),
                LensSurface::new(-35.500, 1.8, 1.51454, 54.6, 31.36),
                LensSurface::air(-550.001, 0.5, 31.36),
                LensSurface::new(220.000, 5.0, 1.79668, 45.4, 31.36),
                LensSurface::air(-162.193, 0.0, 31.36),
            ],
            6,
        )
    }

    /// The human eye, as the Navarro, Santamaría and Bescós (1985) schematic eye: cornea,
    /// aqueous humour, the iris, the crystalline lens and the vitreous humour, which holds the
    /// retina. Nothing is coated, and the indices inside the eye are close together, so its
    /// ghosts (the Purkinje images) are far too faint to see. Pair it with
    /// [`Aperture::human_pupil`](crate::Aperture::human_pupil).
    pub fn human_eye() -> Self {
        Self {
            surfaces: vec![
                LensSurface::new(7.72, 0.55, 1.376, 56.5, 12.0),
                LensSurface::new(6.50, 2.45, 1.3374, 49.61, 12.0),
                // The iris, in the aqueous humour: up to 8 mm open.
                LensSurface::new(0.0, 0.6, 1.3374, 49.61, 8.0),
                LensSurface::new(10.20, 4.0, 1.42, 48.0, 9.8),
                LensSurface::new(-6.00, 16.40, 1.336, 50.9, 9.8),
            ],
            stop: 2,
            coating: Coating::None,
        }
    }

    fn coated(surfaces: Vec<LensSurface>, stop: usize) -> Self {
        Self {
            surfaces,
            stop,
            coating: Coating::MGF2,
        }
    }

    /// Whether the design can be traced: a stop within the list and at least one surface on
    /// each side of it.
    fn is_valid(&self) -> bool {
        self.stop < self.surfaces.len() && self.surfaces.len() >= 2
    }
}

/// Refractive index at `wavelength` (nm), from the d-line index and Abbe number with a Cauchy
/// fit `n = a + b / λ²`.
fn index(n_d: f32, v_d: f32, wavelength: f32) -> f32 {
    if n_d <= 1.0 || v_d <= 0.0 {
        return n_d;
    }
    let (f, d, c) = (486.13f32, 587.56f32, 656.27f32);
    let b = (n_d - 1.0) / v_d / (1.0 / (f * f) - 1.0 / (c * c));
    n_d + b * (1.0 / (wavelength * wavelength) - 1.0 / (d * d))
}

/// Reflectance at normal incidence of the boundary between media `n1` and `n2`. Boundaries
/// between air and another medium carry `coating`.
fn reflectance(n1: f32, n2: f32, wavelength: f32, coating: Coating) -> f32 {
    let air = (n1 - 1.0).abs() < 1e-4 || (n2 - 1.0).abs() < 1e-4;
    let Coating::QuarterWave {
        index: coating,
        wavelength: design,
    } = coating
    else {
        return ((n1 - n2) / (n1 + n2)).powi(2);
    };
    if !air {
        return ((n1 - n2) / (n1 + n2)).powi(2);
    }
    let r01 = (n1 - coating) / (n1 + coating);
    let r12 = (coating - n2) / (coating + n2);
    // The film is a quarter wave thick at its design wavelength, so its round trip phase is π
    // there.
    let delta = std::f32::consts::PI * design / wavelength;
    let (cos, sin) = (delta.cos(), delta.sin());
    // |r01 + r12 e^{-iδ}|² / |1 + r01 r12 e^{-iδ}|²
    let num = (r01 + r12 * cos).powi(2) + (r12 * sin).powi(2);
    let den = (1.0 + r01 * r12 * cos).powi(2) + (r01 * r12 * sin).powi(2);
    num / den
}

/// A paraxial ray: height and slope (dy/dz), in mm.
#[derive(Clone, Copy, Debug)]
struct Ray {
    y: f32,
    u: f32,
}

/// The two rays that span every paraxial ray: one entering at height 1 and slope 0, one at
/// height 0 and slope 1. Any ray is a combination of them, so tracing both gives the path's
/// matrix.
#[derive(Clone, Copy, Debug)]
struct Basis([Ray; 2]);

impl Basis {
    fn identity() -> Self {
        Self([Ray { y: 1.0, u: 0.0 }, Ray { y: 0.0, u: 1.0 }])
    }
    fn translate(&mut self, dz: f32) {
        for ray in &mut self.0 {
            ray.y += ray.u * dz;
        }
    }
    /// Refraction from index `n1` into `n2` at a surface of curvature `c`. In terms of slopes
    /// along z, this is the same in either direction of travel.
    fn refract(&mut self, c: f32, n1: f32, n2: f32) {
        for ray in &mut self.0 {
            ray.u = (n1 * ray.u - ray.y * c * (n2 - n1)) / n2;
        }
    }
    /// Reflection at a surface of curvature `c`.
    fn reflect(&mut self, c: f32) {
        for ray in &mut self.0 {
            ray.u = -ray.u - 2.0 * c * ray.y;
        }
    }
    fn heights(&self) -> [f32; 2] {
        [self.0[0].y, self.0[1].y]
    }
}

/// Positions of the lens's surfaces along the axis, and the media around them.
struct Layout {
    z: Vec<f32>,
    curvature: Vec<f32>,
    /// Index before and after each surface, at one wavelength.
    n_before: Vec<f32>,
    n_after: Vec<f32>,
    /// Each surface's clear radius.
    semi_diameter: Vec<f32>,
    stop: usize,
}

impl Layout {
    fn new(design: &LensDesign, wavelength: f32) -> Self {
        let (surfaces, stop) = (&design.surfaces, design.stop);
        let mut z = Vec::new();
        let mut position = 0.0;
        let mut n_before = Vec::new();
        let mut n_after = Vec::new();
        let mut previous = 1.0;
        for surface in surfaces {
            z.push(position);
            position += surface.thickness;
            n_before.push(previous);
            let n = index(surface.n_d, surface.v_d, wavelength);
            n_after.push(n);
            previous = n;
        }
        let curvature = surfaces
            .iter()
            .map(|s| if s.radius == 0.0 { 0.0 } else { 1.0 / s.radius })
            .collect();
        Self {
            z,
            curvature,
            n_before,
            n_after,
            semi_diameter: surfaces.iter().map(|s| s.diameter * 0.5).collect(),
            stop,
        }
    }

    /// Traces the path that reflects off surface `first`, then off the earlier surface `second`
    /// (or no reflections, for `None`), to the plane `z_sensor`. Returns the heights at the stop
    /// on the first pass through it, and at the sensor, and the largest height at the front
    /// surface of light from straight ahead that clears every surface on the path.
    fn trace(
        &self,
        reflections: Option<(usize, usize)>,
        z_sensor: f32,
    ) -> ([f32; 2], [f32; 2], f32) {
        let count = self.z.len();
        let mut basis = Basis::identity();
        let mut at_stop = None;
        let mut z = self.z[0];
        let entry = std::cell::Cell::new(f32::MAX);
        let visit = |basis: &mut Basis, at_stop: &mut Option<[f32; 2]>, z: &mut f32, i: usize| {
            basis.translate(self.z[i] - *z);
            *z = self.z[i];
            if i == self.stop && at_stop.is_none() {
                *at_stop = Some(basis.heights());
            }
            // The stop is limited by the f-number, by the caller.
            if i != self.stop {
                let height = basis.0[0].y.abs().max(1e-6);
                entry.set(entry.get().min(self.semi_diameter[i] / height));
            }
        };
        match reflections {
            None => {
                for i in 0..count {
                    visit(&mut basis, &mut at_stop, &mut z, i);
                    basis.refract(self.curvature[i], self.n_before[i], self.n_after[i]);
                }
            }
            Some((first, second)) => {
                for i in 0..first {
                    visit(&mut basis, &mut at_stop, &mut z, i);
                    basis.refract(self.curvature[i], self.n_before[i], self.n_after[i]);
                }
                visit(&mut basis, &mut at_stop, &mut z, first);
                basis.reflect(self.curvature[first]);
                for i in (second + 1..first).rev() {
                    visit(&mut basis, &mut at_stop, &mut z, i);
                    basis.refract(self.curvature[i], self.n_after[i], self.n_before[i]);
                }
                visit(&mut basis, &mut at_stop, &mut z, second);
                basis.reflect(self.curvature[second]);
                for i in second + 1..count {
                    visit(&mut basis, &mut at_stop, &mut z, i);
                    basis.refract(self.curvature[i], self.n_before[i], self.n_after[i]);
                }
            }
        }
        basis.translate(z_sensor - z);
        (at_stop.unwrap_or([1.0, 0.0]), basis.heights(), entry.get())
    }

    /// The paraxial focus of light from infinity: where a ray entering parallel to the axis
    /// crosses it.
    fn focus(&self) -> f32 {
        let last = *self.z.last().unwrap();
        // The parallel ray's height at the last surface, and one millimetre further.
        let (_, [height, _], _) = self.trace(None, last);
        let (_, [further, _], _) = self.trace(None, last + 1.0);
        last - height / (further - height)
    }
}

/// For a path, how a ray's height at the stop (`t`) and its angle (`θ`) map to its height on
/// the sensor: `y = a t + b θ`.
fn stop_to_sensor(at_stop: [f32; 2], at_sensor: [f32; 2]) -> (f32, f32) {
    // The basis rays are (height 1, slope 0) and (height 0, slope 1) at the front surface:
    // y_stop = p y0 + q θ, y_sensor = r y0 + s θ. Eliminate y0.
    let [p, q] = at_stop;
    let [r, s] = at_sensor;
    (r / p, s - r * q / p)
}

/// Everything ghosts depend on.
pub(crate) struct GhostSetup {
    pub lens: LensDesign,
    pub f_number: f32,
    pub vertical_fov: f32,
    pub region: UVec2,
    /// Whether the aperture looks different after half a turn ([`crate::Aperture::turn_shows`]).
    pub turn_shows: bool,
}

/// [`GhostSetup`], comparable.
#[derive(Clone, PartialEq)]
pub(crate) struct GhostKey(LensDesign, [u32; 4], bool);

pub(crate) struct Ghosts {
    pub ghosts: Vec<GpuGhost>,
    /// The aperture-disk blur radii, in grid texels, and whether each is for ghosts that show the
    /// aperture half a turn round. Each kind has 2 to [`BIN_COUNT`] radii, one after another.
    pub radii: Vec<(f32, bool)>,
}

/// Representative wavelengths of the red, green and blue channels, for positions and sizes.
const CHANNEL_WAVELENGTHS: [f32; 3] = [610.0, 550.0, 465.0];
/// The most aperture-disk blur radii that ghosts of one kind interpolate between.
pub(crate) const BIN_COUNT: usize = 6;
/// The largest step from one radius to the next, unless that takes more than [`BIN_COUNT`].
const BIN_STEP: f32 = 2.2;

impl GhostSetup {
    pub fn key(&self) -> GhostKey {
        GhostKey(
            self.lens.clone(),
            [
                self.f_number.to_bits(),
                self.vertical_fov.to_bits(),
                self.region.x,
                self.region.y,
            ],
            self.turn_shows,
        )
    }

    pub fn ghosts(&self) -> Ghosts {
        if !self.lens.is_valid() {
            return Ghosts {
                ghosts: Vec::new(),
                radii: Vec::new(),
            };
        }
        let surfaces = &self.lens.surfaces;
        let green = Layout::new(&self.lens, CHANNEL_WAVELENGTHS[1]);
        let z_sensor = green.focus();
        // The main image: where a ray at angle θ lands, per unit θ (the focal length).
        let (stop, sensor, _) = green.trace(None, z_sensor);
        let (_, focal_length) = stop_to_sensor(stop, sensor);
        // The stop radius for this f-number: the entrance pupil is focal length / f-number
        // across, and the stop is that, magnified by the front group. Never larger than the
        // stop itself.
        let p = stop[0];
        let stop_radius = (p.abs() * focal_length.abs() / (2.0 * self.f_number.max(0.5)))
            .min(surfaces[green.stop].diameter * 0.5);
        // Sensor millimetres to grid texels: half the image height is f tan(fov / 2).
        let texels_per_mm =
            self.region.y as f32 * 0.5 / (focal_length.abs() * (self.vertical_fov * 0.5).tan());

        let layouts = CHANNEL_WAVELENGTHS.map(|w| Layout::new(&self.lens, w));
        // Coating reflectance is averaged over each channel's band.
        let band = |channel: usize| -> [f32; 3] {
            let center = CHANNEL_WAVELENGTHS[channel];
            [center - 30.0, center, center + 30.0]
        };

        struct Candidate {
            scale: [f32; 3],
            radius: [f32; 3],
            gain: [f32; 3],
            /// Whether it shows the aperture half a turn round.
            flipped: bool,
        }
        let mut candidates = Vec::new();
        let count = surfaces.len();
        for first in 1..count {
            for second in 0..first {
                // The stop is not a surface: nothing reflects off it. Paths that reflect on both
                // sides of the stop cross it three times and are left out, as in Lee and
                // Eisemann.
                if first == green.stop
                    || second == green.stop
                    || (second < green.stop) != (first < green.stop)
                {
                    continue;
                }
                let mut candidate = Candidate {
                    scale: [0.0; 3],
                    radius: [0.0; 3],
                    gain: [0.0; 3],
                    flipped: false,
                };
                for c in 0..3 {
                    let layout = &layouts[c];
                    let (stop, sensor, entry) = layout.trace(Some((first, second)), z_sensor);
                    let (a, b) = stop_to_sensor(stop, sensor);
                    candidate.scale[c] = b / focal_length;
                    // The picture on the sensor is upside down, so a disk that keeps the stop's
                    // way up there is upside down in the image.
                    if c == 1 {
                        candidate.flipped = self.turn_shows && a * candidate.scale[c] > 0.0;
                    }
                    // The stop limits the beam, unless the path squeezes it through the stop:
                    // then the lens elements on the path limit it. `reach` is the largest height
                    // at the stop that the beam reaches.
                    let reach = stop_radius.min(entry * stop[0].abs());
                    candidate.radius[c] = (a * reach * texels_per_mm).abs();
                    let mut reflected = 0.0;
                    for wavelength in band(c) {
                        let coating = self.lens.coating;
                        let rf = reflectance(
                            layout.n_before[first],
                            layout.n_after[first],
                            wavelength,
                            coating,
                        );
                        let rs = reflectance(
                            layout.n_before[second],
                            layout.n_after[second],
                            wavelength,
                            coating,
                        );
                        reflected += rf * rs;
                    }
                    reflected /= 3.0;
                    // The ghost's share of the light entering the lens: the two reflectances,
                    // times the area of the entrance bundle that passes the stop on this path,
                    // relative to the main image's. And the ghost of the image is the image
                    // scaled by `m`, which spreads its energy over m² times the area.
                    let bundle = (reach * p / (stop[0] * stop_radius)).powi(2);
                    candidate.gain[c] =
                        reflected * bundle / (candidate.scale[c] * candidate.scale[c]).max(1e-6);
                }
                candidates.push(candidate);
            }
        }

        // Keep the brightest ghosts per unit area: those are the visible ones.
        let peak = |c: &Candidate| {
            let radius = c.radius[1].max(1.0);
            c.gain[1] * c.scale[1] * c.scale[1] / (radius * radius)
        };
        candidates.sort_by(|a, b| peak(b).total_cmp(&peak(a)));
        candidates.truncate(crate::MAX_GHOSTS);

        // In the image's own scale, a ghost's blur radius is its radius on the sensor divided by
        // `|m|`. The blur can't spread further than the grid's zero border.
        let max_radius = ((self.region.x.max(self.region.y) / 2) as f32).max(1.0);
        let wanted =
            |c: &Candidate, channel: usize| c.radius[channel] / c.scale[channel].abs().max(1e-3);
        let blur = |c: &Candidate, channel: usize| wanted(c, channel).clamp(1.0, max_radius);
        // A ghost whose blur is cut to that limit covers less of the image than it should. Its light
        // is cut by the same share, so that it isn't brighter for it.
        let kept = |c: &Candidate, channel: usize| {
            (max_radius / wanted(c, channel).max(max_radius)).powi(2)
        };
        let mut ghosts = Vec::new();
        let mut radii = Vec::new();
        for flipped in [false, true] {
            let kind = || candidates.iter().filter(|c| c.flipped == flipped);
            if kind().next().is_none() {
                continue;
            }
            let (mut lo, mut hi) = (f32::MAX, 1.0f32);
            for candidate in kind() {
                for c in 0..3 {
                    lo = lo.min(blur(candidate, c));
                    hi = hi.max(blur(candidate, c));
                }
            }
            // In steps of half an octave, so that the disks, which are slow to build, stay the same
            // through most frames of a zoom.
            let lo = 2f32.powf((lo.log2() * 2.0).floor() * 0.5).max(1.0);
            let hi = 2f32.powf((hi.log2() * 2.0).ceil() * 0.5).min(max_radius);
            let hi = hi.max(lo * 1.01);
            let first = radii.len() as f32;
            let steps = ((hi / lo).ln() / BIN_STEP.ln()).ceil() as usize;
            let count = (steps + 1).clamp(2, BIN_COUNT);
            let last = (count - 1) as f32;
            radii.extend((0..count).map(|i| (lo * (hi / lo).powf(i as f32 / last), flipped)));
            let bin_of =
                |radius: f32| first + ((radius / lo).ln() / (hi / lo).ln() * last).clamp(0.0, last);
            ghosts.extend(kind().map(|c| {
                let value = |f: &dyn Fn(usize) -> f32| Vec4::new(f(0), f(1), f(2), 0.0);
                GpuGhost {
                    scale: value(&|i| c.scale[i]),
                    bin: value(&|i| bin_of(blur(c, i))),
                    gain: value(&|i| c.gain[i] * kept(c, i)),
                    blurs: (radii.len() - count, count),
                }
            }));
        }
        Ghosts { ghosts, radii }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_gauss_focal_length() {
        let layout = Layout::new(&LensDesign::double_gauss(), 587.56);
        let z_sensor = layout.focus();
        let (stop, sensor, _) = layout.trace(None, z_sensor);
        let (a, f) = stop_to_sensor(stop, sensor);
        // In focus: every ray from one direction lands at one point, whatever its stop height.
        assert!(a.abs() < 1e-3, "{a}");
        assert!((f - 50.0).abs() < 5.0, "focal length {f}");
    }

    #[test]
    fn designs_focus_near_their_focal_lengths() {
        for (design, focal_length) in [
            (LensDesign::double_gauss(), 50.0),
            (LensDesign::cooke_triplet(), 50.0),
            (LensDesign::tessar(), 50.0),
            (LensDesign::wide_angle_24mm(), 24.0),
            (LensDesign::telephoto_180mm(), 180.0),
        ] {
            let layout = Layout::new(&design, 587.56);
            let (stop, sensor, _) = layout.trace(None, layout.focus());
            let (_, f) = stop_to_sensor(stop, sensor);
            assert!(
                (f / focal_length - 1.0).abs() < 0.08,
                "{f} for {focal_length}"
            );
        }
        // The eye's focal length in air terms is about 17 mm; its image lands in the vitreous.
        let eye = Layout::new(&LensDesign::human_eye(), 587.56);
        let (stop, sensor, _) = eye.trace(None, eye.focus());
        let (_, f) = stop_to_sensor(stop, sensor);
        assert!((15.0..18.5).contains(&f), "eye {f}");
        // In focus about on the retina, 24 mm behind the cornea.
        assert!(
            (eye.focus() - 24.0).abs() < 1.0,
            "retina at {}",
            eye.focus()
        );
    }

    #[test]
    fn every_design_has_ghosts() {
        for design in [
            LensDesign::double_gauss(),
            LensDesign::cooke_triplet(),
            LensDesign::tessar(),
            LensDesign::wide_angle_24mm(),
            LensDesign::telephoto_180mm(),
            LensDesign::human_eye(),
        ] {
            let ghosts = GhostSetup {
                lens: design,
                f_number: 4.0,
                vertical_fov: 40f32.to_radians(),
                region: UVec2::new(512, 288),
                turn_shows: true,
            }
            .ghosts();
            assert!(!ghosts.ghosts.is_empty());
        }
    }

    fn default_ghosts(fov: f32, region: UVec2) -> Ghosts {
        GhostSetup {
            lens: LensDesign::default(),
            f_number: 8.0,
            vertical_fov: fov.to_radians(),
            region,
            turn_shows: true,
        }
        .ghosts()
    }

    /// Half of the default lens's ghosts show the aperture half a turn round, and read their own
    /// blurs.
    #[test]
    fn ghosts_show_the_aperture_both_ways_round() {
        let ghosts = default_ghosts(40.0, UVec2::new(480, 270));
        assert!(ghosts.radii.len() < 2 * BIN_COUNT);
        let flipped = |g: &&GpuGhost| ghosts.radii[g.blurs.0].1;
        assert_eq!(ghosts.ghosts.iter().filter(flipped).count(), 10);
        assert_eq!(ghosts.ghosts.len(), 20);
    }

    /// A zoom from 40 to 20 degrees over 60 frames keeps the same blurs on nearly all of them.
    #[test]
    fn a_zoom_rarely_changes_the_blurs() {
        let region = UVec2::new(480, 270);
        let radii: Vec<_> = (0..=60)
            .map(|i| default_ghosts(40.0 - i as f32 / 3.0, region).radii)
            .collect();
        let changes = radii.windows(2).filter(|w| w[0] != w[1]).count();
        assert!((1..=8).contains(&changes), "{changes}");
    }

    #[test]
    fn a_tiny_view_has_ghosts() {
        assert!(!default_ghosts(40.0, UVec2::ONE).ghosts.is_empty());
    }

    #[test]
    fn coating_reflects_least_at_design_wavelength() {
        let at = |w| reflectance(1.0, 1.67, w, Coating::MGF2);
        assert!(at(550.0) < 0.01);
        assert!(at(550.0) < at(450.0) && at(550.0) < at(650.0));
        // Uncoated glass reflects about 6%.
        assert!(((1.0f32 - 1.67) / 2.67).powi(2) > 0.05);
    }
}

#[cfg(test)]
mod print {
    use super::*;

    /// `cargo test --release print_ghosts -- --nocapture --ignored`
    #[test]
    #[ignore]
    fn print_ghosts() {
        for (name, lens) in [
            ("dg", LensDesign::double_gauss()),
            ("triplet", LensDesign::cooke_triplet()),
            ("tessar", LensDesign::tessar()),
            ("wide", LensDesign::wide_angle_24mm()),
            ("tele", LensDesign::telephoto_180mm()),
        ] {
            let setup = GhostSetup {
                lens,
                f_number: 8.0,
                vertical_fov: 40f32.to_radians(),
                region: UVec2::new(1024, 576),
                turn_shows: false,
            };
            let ghosts = setup.ghosts();
            let lo = ghosts.radii.first().map_or(0.0, |r| r.0);
            let hi = ghosts.radii.last().map_or(0.0, |r| r.0);
            let mut total = 0.0;
            println!("== {name}: blur radii {lo:.1}..{hi:.1}");
            for g in &ghosts.ghosts {
                let blur = lo * (hi / lo).powf(g.bin.y / 5.0);
                let energy = g.gain.y * g.scale.y * g.scale.y;
                total += energy;
                println!(
                    "  scale {:7.3} blur {:6.1} gain {:9.2e} energy {:9.2e}",
                    g.scale.y, blur, g.gain.y, energy
                );
            }
            println!("  total energy {total:.2e}");
        }
    }
}
