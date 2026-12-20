//! The lens's point spread function (PSF), and the convolution kernels built from it.
//!
//! Everything here runs on the CPU when settings change, never per frame. The results are the
//! frequency-domain kernels the GPU multiplies the image's spectrum by.
//!
//! The PSF is Fraunhofer diffraction at the aperture: the far field of the pupil is its Fourier
//! transform, and the intensity is its squared magnitude (Goodman, *Introduction to Fourier
//! Optics*, ch. 4). One monochrome pattern is computed at a reference wavelength; the pattern at
//! another wavelength is the same pattern scaled by `λ / λ₀`, so the spectral PSF is a weighted
//! sum of rescaled copies (Ritschel et al. 2009, *Temporal Glare*). The weights are the CIE 1931
//! colour matching functions converted to linear sRGB, so white light keeps its colour.

use bevy::{
    asset::Handle,
    image::Image,
    math::Vec2,
    reflect::{Reflect, std_traits::ReflectDefault},
};
use rustfft::{FftPlanner, num_complex::Complex32};
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

/// The wavelength the monochrome pattern is computed at, in nanometres.
const REFERENCE_WAVELENGTH: f32 = 550.0;

/// The shape of the lens's aperture: the iris, and anything in or in front of it that blocks
/// light. Diffraction at its edges makes the starburst, and out-of-focus ghosts take its outline.
///
/// The outline is a polygon of [`blades`](Self::blades) or a circle, and
/// [`obstructions`](Self::obstructions) are drawn over it: dust, struts, the lashes and lens
/// fibres of an eye, or anything else built from [`Obstruction`]s.
#[derive(Clone, Debug, PartialEq, Reflect)]
#[reflect(Default, Clone)]
pub struct Aperture {
    /// The number of iris blades. Fewer than 3 gives a round aperture.
    pub blades: u32,
    /// Rotation of the iris, in radians.
    pub rotation: f32,
    /// How curved the blades are, from `0.0` (straight edges: a regular polygon) to `1.0` (a
    /// circle).
    pub roundness: f32,
    /// What blocks light within the outline, drawn in aperture units: the outline's corners are
    /// at radius 1, and `+y` is up.
    pub obstructions: Vec<Obstruction>,
    /// An image over the whole aperture, read as how much light it lets through: white is
    /// open, black is opaque, and grey lets part through. It covers the square around the
    /// outline, top up. Use it for shapes the outline and obstructions can't draw, such as a
    /// painted iris or scanned dust. The image needs its pixels kept on the CPU (the default
    /// for loaded images). It shapes the glare; ghosts keep the outline.
    ///
    /// The aperture fills at most a quarter of the FFT grid's width, about 128 pixels across
    /// at the default resolution, so finer detail in the image is averaged away.
    pub mask: Option<Handle<Image>>,
}

/// An aperture mask's transmission, read from its image on the CPU.
#[derive(Debug, PartialEq)]
pub struct MaskPixels {
    width: usize,
    height: usize,
    transmission: Vec<f32>,
}

impl MaskPixels {
    /// Reads an image's luminance times alpha. `None` if its pixels aren't on the CPU.
    pub fn from_image(image: &Image) -> Option<Self> {
        let (width, height) = (image.width(), image.height());
        if width == 0 || height == 0 {
            return None;
        }
        let mut transmission = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let color = image.get_color_at(x, y).ok()?.to_linear();
                let luminance = 0.2126 * color.red + 0.7152 * color.green + 0.0722 * color.blue;
                transmission.push((luminance * color.alpha).clamp(0.0, 1.0));
            }
        }
        Some(Self {
            width: width as usize,
            height: height as usize,
            transmission,
        })
    }

    /// Bilinear transmission at aperture coordinates `(x, y)`, `+y` up, the image spanning
    /// `-1..1` on both axes. Outside it, opaque.
    fn sample(&self, x: f32, y: f32) -> f32 {
        let (w, h) = (self.width as f32, self.height as f32);
        let fx = (x + 1.0) * 0.5 * w - 0.5;
        let fy = (1.0 - y) * 0.5 * h - 0.5;
        if fx < -0.5 || fy < -0.5 || fx > w - 0.5 || fy > h - 0.5 {
            return 0.0;
        }
        let at = |x: f32, y: f32| {
            let x = (x.max(0.0) as usize).min(self.width - 1);
            let y = (y.max(0.0) as usize).min(self.height - 1);
            self.transmission[y * self.width + x]
        };
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let top = at(x0, y0) * (1.0 - tx) + at(x0 + 1.0, y0) * tx;
        let bottom = at(x0, y0 + 1.0) * (1.0 - tx) + at(x0 + 1.0, y0 + 1.0) * tx;
        top * (1.0 - ty) + bottom * ty
    }
}

/// Something that blocks light inside an [`Aperture`], in aperture units (radius 1, `+y` up).
#[derive(Clone, Copy, Debug, PartialEq, Reflect)]
pub enum Obstruction {
    /// Specks of dust and fine scratches on the front element, from `0.0` (clean) to `1.0`.
    /// They scatter a little light into fine streaks and a faint haze around sources.
    Dust { amount: f32, seed: u32 },
    /// An opaque straight strip from `start` to `end`, `width` wide: a strut, a wire, an
    /// eyelash. Diffraction at its long edges spreads light into a streak across it.
    Line { start: Vec2, end: Vec2, width: f32 },
    /// An opaque disk, such as a telescope's secondary mirror.
    Disk { center: Vec2, radius: f32 },
    /// `count` thin opaque lines pointing outwards from radius `inner` to the edge, each
    /// covering `coverage` of its share of the circle: a radial grating, which spreads light
    /// into a coloured ring around a source, as the fibres of the eye's lens do.
    RadialLines {
        count: u32,
        inner: f32,
        coverage: f32,
    },
}

impl Default for Aperture {
    fn default() -> Self {
        Self::iris(3)
    }
}

impl Aperture {
    /// A camera iris of `blades` slightly curved blades, with a little dust on the front
    /// element.
    pub fn iris(blades: u32) -> Self {
        Self {
            blades,
            rotation: 0.0,
            roundness: 0.1,
            obstructions: vec![Obstruction::Dust {
                amount: 0.2,
                seed: 0,
            }],
            mask: None,
        }
    }

    /// The pupil of a human eye: round, with eyelashes hanging across its top and rising
    /// across its bottom, the radial fibres of the crystalline lens near its edge, and
    /// particles in the eye that scatter light into fine needles (Ritschel et al. 2009).
    pub fn human_pupil() -> Self {
        let mut obstructions = vec![
            Obstruction::RadialLines {
                count: 64,
                inner: 0.55,
                coverage: 0.25,
            },
            Obstruction::Dust {
                amount: 0.5,
                seed: 1,
            },
        ];
        // A few lashes from each lid, tilted a little this way and that.
        let lashes = [
            (-0.7, 1.0, 0.15, 0.55),
            (-0.35, 1.0, -0.1, 0.8),
            (0.05, 1.0, 0.2, 0.65),
            (0.4, 1.0, -0.2, 0.9),
            (0.75, 1.0, 0.05, 0.5),
            (-0.45, -1.0, -0.15, 0.4),
            (0.3, -1.0, 0.1, 0.45),
        ];
        for (x, side, tilt, length) in lashes {
            let start = Vec2::new(x, side * 1.05);
            let end = start + Vec2::new(tilt, -side) * length;
            obstructions.push(Obstruction::Line {
                start,
                end,
                width: 0.025,
            });
        }
        Self {
            blades: 0,
            rotation: 0.0,
            roundness: 1.0,
            obstructions,
            mask: None,
        }
    }

    /// A reflecting telescope's aperture: a circle, the shadow of the secondary mirror in its
    /// centre, and the four vanes that hold it, which make the familiar four-spiked stars.
    pub fn reflector() -> Self {
        let mut obstructions = vec![Obstruction::Disk {
            center: Vec2::ZERO,
            radius: 0.3,
        }];
        for (dx, dy) in [(1.0, 0.0), (0.0, 1.0)] {
            obstructions.push(Obstruction::Line {
                start: Vec2::new(-dx, -dy) * 1.1,
                end: Vec2::new(dx, dy) * 1.1,
                width: 0.015,
            });
        }
        Self {
            blades: 0,
            rotation: 0.0,
            roundness: 1.0,
            obstructions,
            mask: None,
        }
    }

    /// Sets the amount of dust, replacing any there is.
    pub fn with_dust(mut self, amount: f32) -> Self {
        self.obstructions
            .retain(|o| !matches!(o, Obstruction::Dust { .. }));
        if amount > 0.0 {
            self.obstructions
                .push(Obstruction::Dust { amount, seed: 0 });
        }
        self
    }

    /// The aperture's outline alone: the shape that blurs out-of-focus ghosts.
    pub(crate) fn outline(&self) -> Self {
        Self {
            obstructions: Vec::new(),
            mask: None,
            ..self.clone()
        }
    }

    /// The radius of the aperture's edge at polar angle `theta`, for an aperture of radius 1 at
    /// its corners.
    fn edge_radius(&self, theta: f32) -> f32 {
        if self.blades < 3 {
            return 1.0;
        }
        let n = self.blades as f32;
        let sector = TAU / n;
        // Distance from the centre to a straight edge, at this angle within the edge's sector.
        let local = (theta - self.rotation).rem_euclid(sector) - sector * 0.5;
        let polygon = (PI / n).cos() / local.cos();
        polygon + (1.0 - polygon) * self.roundness.clamp(0.0, 1.0)
    }

    /// Whether the outline lets light through at `(x, y)`, ignoring obstructions.
    fn transmits(&self, x: f32, y: f32) -> bool {
        let r = (x * x + y * y).sqrt();
        r <= self.edge_radius(y.atan2(x))
    }
}

/// A small deterministic random number generator, so the dust pattern is the same every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Opaque specks and thin scratches on the front element, in aperture units (radius 1).
struct Dust {
    specks: Vec<(f32, f32, f32)>,
    scratches: Vec<(f32, f32, f32, f32, f32)>,
}

impl Dust {
    fn new(amount: f32, seed: u32) -> Self {
        let amount = amount.clamp(0.0, 1.0);
        let mut rng = Rng(0x5EED ^ ((seed as u64) << 32));
        let speck_count = (amount * 160.0) as usize;
        let scratch_count = (amount * 10.0) as usize;
        let specks = (0..speck_count)
            .map(|_| {
                let r = rng.next().sqrt();
                let a = rng.next() * TAU;
                (
                    r * a.cos(),
                    r * a.sin(),
                    0.004 + 0.02 * rng.next() * rng.next(),
                )
            })
            .collect();
        let scratches = (0..scratch_count)
            .map(|_| {
                let (x, y) = (rng.next() * 2.0 - 1.0, rng.next() * 2.0 - 1.0);
                let a = rng.next() * PI;
                let half_length = 0.1 + 0.4 * rng.next();
                (x, y, a.cos(), a.sin(), half_length)
            })
            .collect();
        Self { specks, scratches }
    }

    /// Whether `(x, y)` is blocked by dust. `width` is the scratch width.
    fn blocks(&self, x: f32, y: f32, width: f32) -> bool {
        self.specks
            .iter()
            .any(|&(sx, sy, r)| (x - sx).powi(2) + (y - sy).powi(2) < r * r)
            || self.scratches.iter().any(|&(sx, sy, dx, dy, half_length)| {
                let (px, py) = (x - sx, y - sy);
                let along = px * dx + py * dy;
                let across = -px * dy + py * dx;
                along.abs() < half_length && across.abs() < width
            })
    }
}

/// An aperture's obstructions, ready to test points against.
struct Mask {
    dust: Vec<Dust>,
    shapes: Vec<Obstruction>,
}

impl Mask {
    fn new(aperture: &Aperture) -> Self {
        let mut dust = Vec::new();
        let mut shapes = Vec::new();
        for obstruction in &aperture.obstructions {
            match *obstruction {
                Obstruction::Dust { amount, seed } => dust.push(Dust::new(amount, seed)),
                other => shapes.push(other),
            }
        }
        Self { dust, shapes }
    }

    /// Whether `(x, y)` is blocked. `scratch_width` is the width of dust scratches.
    fn blocks(&self, x: f32, y: f32, scratch_width: f32) -> bool {
        if self.dust.iter().any(|d| d.blocks(x, y, scratch_width)) {
            return true;
        }
        // Grid rows run down the image; obstructions are drawn with `+y` up.
        let (y, p) = (-y, Vec2::new(x, -y));
        self.shapes.iter().any(|shape| match *shape {
            Obstruction::Line { start, end, width } => {
                let along = end - start;
                let t =
                    ((p - start).dot(along) / along.length_squared().max(1e-12)).clamp(0.0, 1.0);
                p.distance(start + along * t) < width * 0.5
            }
            Obstruction::Disk { center, radius } => p.distance(center) < radius,
            Obstruction::RadialLines {
                count,
                inner,
                coverage,
            } => {
                p.length() > inner
                    && (y.atan2(x) / TAU * count as f32).rem_euclid(1.0) < coverage.clamp(0.0, 1.0)
            }
            Obstruction::Dust { .. } => false,
        })
    }
}

/// A square complex image, stored row by row.
struct Grid {
    size: usize,
    data: Vec<Complex32>,
}

impl Grid {
    fn new(size: usize) -> Self {
        Self {
            size,
            data: vec![Complex32::default(); size * size],
        }
    }

    /// In-place 2D FFT: every row, then every column.
    fn fft(&mut self, planner: &mut FftPlanner<f32>, inverse: bool) {
        let n = self.size;
        let fft = if inverse {
            planner.plan_fft_inverse(n)
        } else {
            planner.plan_fft_forward(n)
        };
        fft.process(&mut self.data);
        let mut column = vec![Complex32::default(); n];
        for x in 0..n {
            for y in 0..n {
                column[y] = self.data[y * n + x];
            }
            fft.process(&mut column);
            for y in 0..n {
                self.data[y * n + x] = column[y];
            }
        }
    }
}

/// Signed distance from `i` to the origin of a wrapped (periodic) axis of length `n`.
fn wrapped(i: usize, n: usize) -> f32 {
    if i < n / 2 {
        i as f32
    } else {
        i as f32 - n as f32
    }
}

/// Bilinear lookup in a wrapped real image, at signed coordinates.
fn sample_wrapped(image: &[f32], n: usize, x: f32, y: f32) -> f32 {
    let half = (n / 2) as f32;
    if x.abs() >= half - 1.0 || y.abs() >= half - 1.0 {
        return 0.0;
    }
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let at = |dx: f32, dy: f32| {
        let xi = (x0 + dx).rem_euclid(n as f32) as usize;
        let yi = (y0 + dy).rem_euclid(n as f32) as usize;
        image[yi * n + xi]
    };
    let top = at(0.0, 0.0) * (1.0 - fx) + at(1.0, 0.0) * fx;
    let bottom = at(0.0, 1.0) * (1.0 - fx) + at(1.0, 1.0) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// CIE 1931 2° colour matching functions, from the multi-lobe Gaussian fit of Wyman, Sloan and
/// Shirley, *Simple Analytic Approximations to the CIE XYZ Color Matching Functions* (JCGT 2013).
fn cie_xyz(wavelength: f32) -> [f32; 3] {
    let g = |x: f32, mu: f32, s1: f32, s2: f32| {
        let t = (x - mu) / if x < mu { s1 } else { s2 };
        (-0.5 * t * t).exp()
    };
    let l = wavelength;
    [
        1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7)
            - 0.065 * g(l, 501.1, 20.4, 26.2),
        0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1),
        1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8),
    ]
}

/// The linear sRGB weight of each wavelength, from an equal-energy spectrum.
fn wavelength_rgb(wavelength: f32) -> [f32; 3] {
    let [x, y, z] = cie_xyz(wavelength);
    [
        (3.2406 * x - 1.5372 * y - 0.4986 * z).max(0.0),
        (-0.9689 * x + 1.8758 * y + 0.0415 * z).max(0.0),
        (0.0557 * x - 0.2040 * y + 1.0570 * z).max(0.0),
    ]
}

/// Settings that determine the glare kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct GlareSettings {
    pub aperture: Aperture,
    /// The radius of the diffraction pattern's central disk at 550 nm, in pixels of the FFT
    /// grid. Larger values make the starburst larger.
    pub airy_radius: f32,
    /// The fraction of the glare that is a smooth halo rather than diffraction.
    pub halo: f32,
    /// The halo's falloff exponent: its intensity drops as `1 / r^halo_falloff` far from the
    /// source.
    pub halo_falloff: f32,
    /// The pixels of [`Aperture::mask`], once loaded.
    pub mask: Option<Arc<MaskPixels>>,
}

/// Kernels for one FFT grid size, as the GPU reads them.
pub struct Kernels {
    /// The glare kernel's spectrum, one `[r, g, b, 0]` per frequency. The PSF is symmetric
    /// about its centre, so its spectrum is real.
    pub glare: Vec<[f32; 4]>,
    /// The PSF itself, in the same layout (wrapped so the centre is at index 0), for tests and
    /// debug views.
    #[cfg_attr(not(test), allow(dead_code))]
    pub psf: Vec<[f32; 3]>,
}

/// The radius of the diffraction pattern's central disk, in texels of an `n` by `n` grid, for a
/// requested radius. The pupil fills at most half the grid, so its far field is sampled without
/// aliasing, which sets a minimum of 2.44 texels. The first dark ring of a circular aperture is
/// at 1.22 n / diameter texels.
pub fn effective_airy_radius(airy_radius: f32, n: usize) -> f32 {
    let diameter = (1.22 * n as f32 / airy_radius.max(1.0)).min(n as f32 * 0.5);
    1.22 * n as f32 / diameter
}

/// The blur of Bevy's `Bloom::NATURAL`, as a sum of Gaussians `(sigma, weight)`, with `sigma` a
/// fraction of the image's height. Bloom blurs through a chain of mips whose first is 512 texels
/// tall at any screen size, so its blur scales with the screen's height. This is a fit, within 2.4%,
/// to that chain simulated from Bevy's shaders without its firefly weighting. The weights sum to 1.
pub const BLOOM_GAUSSIANS: [(f32, f32); 14] = {
    // Fitted weights, normalized below to sum to 1.
    const FIT: [(f32, f32); 14] = [
        (0.002222, 0.295178),
        (0.003143, 0.087321),
        (0.006285, 0.164641),
        (0.008889, 0.033751),
        (0.012571, 0.055219),
        (0.017778, 0.073206),
        (0.025142, 0.020581),
        (0.035556, 0.054771),
        (0.050283, 0.025788),
        (0.071111, 0.017536),
        (0.100566, 0.048759),
        (0.142222, 0.000286),
        (0.284444, 0.117606),
        (0.402265, 0.038663),
    ];
    let mut total = 0.0;
    let mut i = 0;
    while i < FIT.len() {
        total += FIT[i].1;
        i += 1;
    }
    let mut out = FIT;
    let mut i = 0;
    while i < FIT.len() {
        out[i].1 = FIT[i].1 / total;
        i += 1;
    }
    out
};

/// The share of the image Bevy's `Bloom::NATURAL` replaces with its blur.
pub const BLOOM_INTENSITY: f32 = 0.15;

/// The variance, in grid texels squared, that the FFT path adds to any kernel: the box average
/// into each cell (1/12), the kernel's own average over each texel (1/12), and the cubic B-spline
/// that reads the result back (1/3).
const GRID_VARIANCE: f32 = 0.5;

/// The narrowest kernel left on the grid, as a variance in texels squared.
const MIN_GRID_VARIANCE: f32 = 0.1;

/// [`BLOOM_GAUSSIANS`] divided between the grid and a blur at screen resolution, for an image
/// region `texels_per_height` grid texels tall.
pub struct BloomSplit {
    /// The Gaussians wide enough for the grid, each narrowed by the grid's own blur so that it
    /// comes out at its fitted width. Their weights sum to `1 - core.1`.
    pub grid: Vec<(f32, f32)>,
    /// The Gaussians too narrow for the grid, merged into one `(sigma, weight)` with their total
    /// weight and their weighted variance. `sigma` is a fraction of the image's height.
    pub core: Option<(f32, f32)>,
}

pub fn split_bloom(texels_per_height: f32) -> BloomSplit {
    let texel_variance = 1.0 / (texels_per_height * texels_per_height);
    let mut grid = Vec::new();
    let (mut core_weight, mut core_moment) = (0.0, 0.0);
    for &(sigma, weight) in &BLOOM_GAUSSIANS {
        let variance = sigma * sigma;
        if variance >= (GRID_VARIANCE + MIN_GRID_VARIANCE) * texel_variance {
            grid.push(((variance - GRID_VARIANCE * texel_variance).sqrt(), weight));
        } else {
            core_weight += weight;
            core_moment += weight * variance;
        }
    }
    let core = (core_weight > 0.0).then(|| ((core_moment / core_weight).sqrt(), core_weight));
    BloomSplit { grid, core }
}

/// A kernel for an `n` by `n` grid from a sum of Gaussians `(sigma, weight)` whose
/// sigmas are fractions of the image's height: `texels_per_height` is the image region's height
/// in grid texels. Each Gaussian is averaged over each texel and normalized on the grid, so ones
/// narrower than a texel become a single texel.
pub fn gaussian_kernel(gaussians: &[(f32, f32)], texels_per_height: f32, n: usize) -> Kernels {
    const SUB: usize = 8;
    let profile = |sigma: f32| -> Vec<f32> {
        let sigma = sigma * texels_per_height;
        let mut row: Vec<f32> = (0..n)
            .map(|x| {
                let d = wrapped(x, n);
                (0..SUB)
                    .map(|s| {
                        let t = d + (s as f32 + 0.5) / SUB as f32 - 0.5;
                        (-t * t / (2.0 * sigma * sigma)).exp()
                    })
                    .sum::<f32>()
            })
            .collect();
        let total: f32 = row.iter().sum();
        row.iter_mut().for_each(|v| *v /= total);
        row
    };
    let mut grid = Grid::new(n);
    for &(sigma, weight) in gaussians {
        let row = profile(sigma);
        for y in 0..n {
            for x in 0..n {
                grid.data[y * n + x].re += weight * row[x] * row[y];
            }
        }
    }
    let psf = grid.data.iter().map(|c| [c.re; 3]).collect();
    grid.fft(&mut FftPlanner::new(), false);
    let glare = grid.data.iter().map(|c| [c.re, c.re, c.re, 0.0]).collect();
    Kernels { glare, psf }
}

/// Computes the glare kernel for an `n` by `n` FFT grid.
pub fn glare_kernel(settings: &GlareSettings, n: usize) -> Kernels {
    let mut planner = FftPlanner::new();

    let diameter = 1.22 * n as f32 / effective_airy_radius(settings.airy_radius, n);
    let radius = diameter * 0.5;
    let mask = Mask::new(&settings.aperture);
    let scratch_width = 0.0015 + 1.0 / radius;
    let mut pupil = Grid::new(n);
    const SUBSAMPLES: usize = 4;
    for y in 0..n {
        let py = wrapped(y, n);
        if py.abs() > radius + 1.0 {
            continue;
        }
        for x in 0..n {
            let px = wrapped(x, n);
            if px.abs() > radius + 1.0 {
                continue;
            }
            let mut covered = 0.0;
            for sy in 0..SUBSAMPLES {
                for sx in 0..SUBSAMPLES {
                    let u = (px + (sx as f32 + 0.5) / SUBSAMPLES as f32 - 0.5) / radius;
                    let v = (py + (sy as f32 + 0.5) / SUBSAMPLES as f32 - 0.5) / radius;
                    if settings.aperture.transmits(u, v) && !mask.blocks(u, v, scratch_width) {
                        // Grid rows run down the image; the mask image is top up.
                        covered += settings.mask.as_ref().map_or(1.0, |m| m.sample(u, -v));
                    }
                }
            }
            pupil.data[y * n + x].re = covered / (SUBSAMPLES * SUBSAMPLES) as f32;
        }
    }
    pupil.fft(&mut planner, false);
    let mono: Vec<f32> = pupil.data.iter().map(|c| c.norm_sqr()).collect();

    // Sum copies of the pattern scaled to each wavelength.
    let mut psf = vec![[0.0f32; 3]; n * n];
    let wavelengths: Vec<f32> = (0..16).map(|i| 400.0 + 20.0 * i as f32 + 10.0).collect();
    for &wavelength in &wavelengths {
        let weight = wavelength_rgb(wavelength);
        // At a longer wavelength the pattern is larger: the value at `x` is the reference
        // pattern's value at `x * λ₀ / λ`. The factor `s²` keeps each copy's energy equal.
        let s = REFERENCE_WAVELENGTH / wavelength;
        for y in 0..n {
            let py = wrapped(y, n) * s;
            for x in 0..n {
                let value = sample_wrapped(&mono, n, wrapped(x, n) * s, py) * s * s;
                let texel = &mut psf[y * n + x];
                for c in 0..3 {
                    texel[c] += value * weight[c];
                }
            }
        }
    }

    // Normalise each channel to unit energy, then mix in the halo, which is also unit energy, and
    // fade both out before they would wrap around the grid.
    let window = |r: f32| {
        let t = ((r / (n as f32 * 0.5) - 0.8) / 0.2).clamp(0.0, 1.0);
        1.0 - t * t * (3.0 - 2.0 * t)
    };
    let halo_core = settings.airy_radius.max(1.0);
    let halo_at = |r: f32| (1.0 + (r / halo_core).powi(2)).powf(-0.5 * settings.halo_falloff);
    let mut sums = [0.0f64; 3];
    let mut halo_sum = 0.0f64;
    for y in 0..n {
        for x in 0..n {
            let r = (wrapped(x, n).powi(2) + wrapped(y, n).powi(2)).sqrt();
            let w = window(r);
            let texel = &mut psf[y * n + x];
            for c in 0..3 {
                texel[c] *= w;
                sums[c] += texel[c] as f64;
            }
            halo_sum += (halo_at(r) * w) as f64;
        }
    }
    let halo = settings.halo.clamp(0.0, 1.0);
    for y in 0..n {
        for x in 0..n {
            let r = (wrapped(x, n).powi(2) + wrapped(y, n).powi(2)).sqrt();
            let h = halo_at(r) * window(r) / halo_sum as f32;
            let texel = &mut psf[y * n + x];
            for c in 0..3 {
                texel[c] = (1.0 - halo) * texel[c] / sums[c] as f32 + halo * h;
            }
        }
    }

    // The spectra of R and G are taken in one complex FFT, and B in another.
    let mut rg = Grid::new(n);
    let mut b = Grid::new(n);
    for (i, texel) in psf.iter().enumerate() {
        rg.data[i] = Complex32::new(texel[0], texel[1]);
        b.data[i] = Complex32::new(texel[2], 0.0);
    }
    rg.fft(&mut planner, false);
    b.fft(&mut planner, false);
    let glare = (0..n * n)
        .map(|i| {
            // Separate the two real signals: X(k) = R(k) + i G(k), and R, G are real-valued
            // spectra because the PSF is symmetric.
            let (ky, kx) = (i / n, i % n);
            let mirror = ((n - ky) % n) * n + (n - kx) % n;
            let (x, xm) = (rg.data[i], rg.data[mirror].conj());
            let r = (x + xm) * 0.5;
            let g = (x - xm) * Complex32::new(0.0, -0.5);
            [r.re, g.re, b.data[i].re, 0.0]
        })
        .collect();
    Kernels { glare, psf }
}

/// Spectra of aperture-shaped disks of the given radii (in grid pixels), each with unit energy.
///
/// A ghost is an out-of-focus image of the aperture, so blurring the image with these gives each
/// ghost the aperture's shape. Returned as one `[re_a, im_a, re_b, im_b]` per frequency for each
/// pair of radii.
pub fn disk_kernels(aperture: &Aperture, radii: &[f32], n: usize) -> Vec<Vec<[f32; 4]>> {
    let mut planner = FftPlanner::new();
    let clean = aperture.outline();
    let spectra: Vec<Grid> = radii
        .iter()
        .map(|&radius| {
            let radius = radius.max(0.5);
            let mut grid = Grid::new(n);
            let mut sum = 0.0f64;
            const SUBSAMPLES: usize = 4;
            let reach = radius + 1.0;
            for y in 0..n {
                let py = wrapped(y, n);
                if py.abs() > reach {
                    continue;
                }
                for x in 0..n {
                    let px = wrapped(x, n);
                    if px.abs() > reach {
                        continue;
                    }
                    let mut covered = 0;
                    for sy in 0..SUBSAMPLES {
                        for sx in 0..SUBSAMPLES {
                            let u = (px + (sx as f32 + 0.5) / SUBSAMPLES as f32 - 0.5) / radius;
                            let v = (py + (sy as f32 + 0.5) / SUBSAMPLES as f32 - 0.5) / radius;
                            if clean.transmits(u, v) {
                                covered += 1;
                            }
                        }
                    }
                    let value = covered as f32 / (SUBSAMPLES * SUBSAMPLES) as f32;
                    grid.data[y * n + x].re = value;
                    sum += value as f64;
                }
            }
            for c in &mut grid.data {
                *c /= sum as f32;
            }
            grid.fft(&mut planner, false);
            // The GPU keeps only frequencies below n / 4 on each axis. Cutting the disk's
            // spectrum off there leaves ripples around its edge, which show as dotted ghosts.
            // A Gaussian fade removes them, at the cost of softening the edge by about one
            // texel of the half grid.
            let sigma = n as f32 / 10.0;
            let taper = |k: f32| (-0.5 * (k / sigma).powi(2)).exp();
            for y in 0..n {
                let wy = taper(wrapped(y, n));
                for x in 0..n {
                    grid.data[y * n + x] *= wy * taper(wrapped(x, n));
                }
            }
            grid
        })
        .collect();
    spectra
        .chunks(2)
        .map(|pair| {
            (0..n * n)
                .map(|i| {
                    let a = pair[0].data[i];
                    let b = pair.get(1).map_or(Complex32::default(), |g| g.data[i]);
                    [a.re, a.im, b.re, b.im]
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU blurs ghosts with the low-frequency half of each disk's spectrum, transformed
    /// back on the half grid. A small disk must come back without ripples around it.
    #[test]
    fn small_ghost_disks_have_no_ripples() {
        let n = 256;
        let h = n / 2;
        let kernels = disk_kernels(&Aperture::iris(6), &[1.5, 3.0], n);
        for (layer, slot) in [(0, 0), (0, 1)] {
            let mut half = Grid::new(h);
            for y in 0..h {
                for x in 0..h {
                    // Half-grid frequency (x, y) is full-grid frequency (x, y), wrapped.
                    let fy = if y < h / 2 { y } else { y + n - h };
                    let fx = if x < h / 2 { x } else { x + n - h };
                    let v = kernels[layer][fy * n + fx];
                    half.data[y * h + x] = Complex32::new(v[2 * slot], v[2 * slot + 1]);
                }
            }
            half.fft(&mut FftPlanner::new(), true);
            let values: Vec<f32> = half.data.iter().map(|c| c.re).collect();
            let max = values.iter().copied().fold(f32::MIN, f32::max);
            let min = values.iter().copied().fold(f32::MAX, f32::min);
            assert!(
                min > -0.01 * max,
                "disk {slot}: ripple {min} against peak {max}"
            );
        }
    }

    #[test]
    fn glare_kernel_conserves_energy() {
        let settings = GlareSettings {
            aperture: Aperture {
                roundness: 0.2,
                ..Aperture::iris(6).with_dust(0.3)
            },
            airy_radius: 2.0,
            halo: 0.3,
            halo_falloff: 2.5,
            mask: None,
        };
        let kernels = glare_kernel(&settings, 128);
        // The spectrum at frequency zero is the PSF's total energy.
        for c in 0..3 {
            assert!(
                (kernels.glare[0][c] - 1.0).abs() < 1e-3,
                "{:?}",
                kernels.glare[0]
            );
        }
        // The PSF is symmetric about its centre, so its spectrum is real: check by comparing
        // the PSF with its mirror image.
        let n = 128;
        for y in 0..n {
            for x in 0..n {
                let a = kernels.psf[y * n + x];
                let b = kernels.psf[((n - y) % n) * n + (n - x) % n];
                for c in 0..3 {
                    assert!((a[c] - b[c]).abs() <= 1e-6 + a[c].abs() * 1e-3);
                }
            }
        }
    }
}
