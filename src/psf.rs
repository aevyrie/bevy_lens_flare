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

use bevy::reflect::Reflect;
use rustfft::{FftPlanner, num_complex::Complex32};
use std::f32::consts::{PI, TAU};

/// The wavelength the monochrome pattern is computed at, in nanometres.
const REFERENCE_WAVELENGTH: f32 = 550.0;

/// The shape of the lens's aperture: the iris and anything in front of it that blocks light.
#[derive(Clone, Copy, Debug, PartialEq, Reflect)]
pub struct Aperture {
    /// The number of iris blades. Fewer than 3 gives a round aperture.
    pub blades: u32,
    /// Rotation of the iris, in radians.
    pub rotation: f32,
    /// How curved the blades are, from `0.0` (straight edges: a regular polygon) to `1.0` (a
    /// circle).
    pub roundness: f32,
    /// How much dust and how many scratches are on the front element, from `0.0` (clean) to
    /// `1.0`. They scatter a little light into fine streaks and a faint haze around sources.
    pub dust: f32,
}

impl Default for Aperture {
    fn default() -> Self {
        Self {
            blades: 3,
            rotation: 0.0,
            roundness: 0.1,
            dust: 0.2,
        }
    }
}

impl Aperture {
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

    /// Transmission of the aperture at `(x, y)`, for an aperture of radius 1, without dust.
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
    fn new(amount: f32) -> Self {
        let amount = amount.clamp(0.0, 1.0);
        let mut rng = Rng(0x5EED);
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
#[derive(Clone, Copy, Debug, PartialEq)]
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

/// Computes the glare kernel for an `n` by `n` FFT grid.
pub fn glare_kernel(settings: &GlareSettings, n: usize) -> Kernels {
    let mut planner = FftPlanner::new();

    let diameter = 1.22 * n as f32 / effective_airy_radius(settings.airy_radius, n);
    let radius = diameter * 0.5;
    let dust = Dust::new(settings.aperture.dust);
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
            let mut covered = 0;
            for sy in 0..SUBSAMPLES {
                for sx in 0..SUBSAMPLES {
                    let u = (px + (sx as f32 + 0.5) / SUBSAMPLES as f32 - 0.5) / radius;
                    let v = (py + (sy as f32 + 0.5) / SUBSAMPLES as f32 - 0.5) / radius;
                    if settings.aperture.transmits(u, v) && !dust.blocks(u, v, scratch_width) {
                        covered += 1;
                    }
                }
            }
            pupil.data[y * n + x].re = covered as f32 / (SUBSAMPLES * SUBSAMPLES) as f32;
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
    let clean = Aperture {
        dust: 0.0,
        ..*aperture
    };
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

    #[test]
    fn glare_kernel_conserves_energy() {
        let settings = GlareSettings {
            aperture: Aperture {
                blades: 6,
                rotation: 0.0,
                roundness: 0.2,
                dust: 0.3,
            },
            airy_radius: 2.0,
            halo: 0.3,
            halo_falloff: 2.5,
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
