//! The showroom's environment maps, prefiltered here rather than by Bevy's
//! `GeneratedEnvironmentMapLight`, whose few randomly rotated samples per texel leave visible
//! noise in sharp reflections.
//!
//! The room's radiance is traced once into a cube map, with a box-filtered mip chain. Each
//! filtered texel then takes the same low-discrepancy set of samples, each read from the mip whose
//! texels are about the size of its share of the lobe (filtered importance sampling), so a few
//! dozen samples give a smooth result.

use bevy::{
    math::{FloatPow, ops},
    platform::time::Instant,
    prelude::*,
    render::render_resource::{
        Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
    },
};
use std::f32::consts::{PI, TAU};

use super::studio::{BAND, CEILING, FLOOR, PANELS, ROOM_HALF, ROOM_HEIGHT, WALL};

/// Where the environment map is seen from: the room's middle. (Bevy's reflection probes would
/// place its reflections on the room's box, but they mottle the walls.)
const ORIGIN: Vec3 = Vec3::new(0.0, ROOM_HEIGHT / 2.0, 0.0);

/// The side of the specular map's faces, in texels.
const SIZE: u32 = 512;
/// The specular map's mips.
const MIPS: u32 = SIZE.ilog2() + 1;
/// The side of the diffuse map's faces, in texels.
const DIFFUSE_SIZE: u32 = 32;

/// How many samples each texel of the specular and diffuse maps takes.
const SPECULAR_SAMPLES: u32 = 64;
const DIFFUSE_SAMPLES: u32 = 256;

/// Builds the diffuse and specular maps, as multiples of the room's radiance.
///
/// The specular map's mip `m` of `n` holds the radiance filtered by a GGX lobe of perceptual
/// roughness `m / (n - 1)`, as Bevy samples it (assuming the view along the normal, as usual). The
/// diffuse map holds the cosine-weighted mean radiance.
pub fn environment_maps() -> (Image, Image) {
    let started = Instant::now();
    let radiance = RadianceMap::trace();
    let cosine = cosine_lobe(DIFFUSE_SAMPLES);
    let lobes: Vec<_> = (1..MIPS)
        .map(|mip| {
            let roughness = mip as f32 / (MIPS - 1) as f32;
            ggx_lobe(roughness * roughness, SPECULAR_SAMPLES)
        })
        .collect();
    let (diffuse, specular): (Vec<_>, Vec<_>) = per_face(|face| {
        let mut specular = radiance.faces[face as usize][0].clone();
        for (mip, lobe) in (1..).zip(&lobes) {
            specular.extend(radiance.filter(face, SIZE >> mip, lobe));
        }
        (radiance.filter(face, DIFFUSE_SIZE, &cosine), specular)
    })
    .into_iter()
    .unzip();
    info!("studio environment prefiltered in {:?}", started.elapsed());
    (
        cube_map(DIFFUSE_SIZE, 1, diffuse.concat()),
        cube_map(SIZE, MIPS, specular.concat()),
    )
}

/// The cosine-weighted mean of [`radiance`] around `normal`: what the diffuse environment map
/// holds there.
pub fn irradiance(normal: Vec3) -> f32 {
    const SAMPLES: u32 = 4096;
    let (t, b) = normal.any_orthonormal_pair();
    (0..SAMPLES)
        .map(|i| {
            let d = cosine_sample(hammersley(i, SAMPLES));
            radiance(t * d.x + b * d.y + normal * d.z)
        })
        .sum::<f32>()
        / SAMPLES as f32
}

/// The showroom's radiance in the direction `d`, as seen from [`ORIGIN`]: the wall, floor or
/// ceiling it meets, and any light panel. The panels' edges are softened over a centimetre, so
/// filtering doesn't alias.
fn radiance(d: Vec3) -> f32 {
    let box_half = Vec3::new(ROOM_HALF.x, ROOM_HEIGHT / 2.0, ROOM_HALF.y);
    let t = (box_half / d.abs().max(Vec3::splat(1e-6))).min_element();
    let hit = ORIGIN + d * t;
    let mut value = if hit.y < 0.01 {
        FLOOR
    } else if hit.y > ROOM_HEIGHT - BAND {
        CEILING
    } else {
        WALL
    };
    for panel in PANELS.iter() {
        let local = hit - panel.center;
        if local.dot(panel.normal).abs() > 0.05 {
            continue;
        }
        let (u, v) = panel.axes();
        let edge = |x: f32, half: f32| ((half - x.abs()) / 0.01 + 0.5).clamp(0.0, 1.0);
        let cover = edge(local.dot(u), panel.half_size.x) * edge(local.dot(v), panel.half_size.y);
        value += (panel.value - value) * cover;
    }
    value
}

/// A low-discrepancy point in the unit square: the `i`th of `n`.
fn hammersley(i: u32, n: u32) -> Vec2 {
    Vec2::new(
        (i as f32 + 0.5) / n as f32,
        i.reverse_bits() as f32 / 4_294_967_296.0,
    )
}

/// Maps a point in the unit square to a direction around +Z, spread as the cosine to +Z.
fn cosine_sample(xi: Vec2) -> Vec3 {
    let r = xi.y.sqrt();
    let (sin, cos) = ops::sin_cos(TAU * xi.x);
    Vec3::new(r * cos, r * sin, (1.0 - xi.y).sqrt())
}

/// A sample of a filter's lobe.
struct LobeSample {
    /// Around +Z, the normal.
    direction: Vec3,
    weight: f32,
    /// The mip of the [`RadianceMap`] to read.
    lod: f32,
}

/// The mip whose texels cover about the solid angle of one of `count` samples with this `pdf`:
/// `1 / (count × pdf)`.
fn sample_lod(pdf: f32, count: u32) -> f32 {
    let texel = 4.0 * PI / (6.0 * (SIZE * SIZE) as f32);
    0.5 * ops::log2(1.0 / (count as f32 * pdf * texel)) + 1.0
}

/// A lobe weighted by the cosine to the normal.
fn cosine_lobe(count: u32) -> Vec<LobeSample> {
    (0..count)
        .map(|i| {
            let direction = cosine_sample(hammersley(i, count));
            LobeSample {
                direction,
                weight: 1.0,
                lod: sample_lod(direction.z / PI, count),
            }
        })
        .collect()
}

/// A GGX lobe of `alpha`, reflected about the normal, weighted by N·L. With the view along the
/// normal, the reflected direction's pdf is D / 4.
fn ggx_lobe(alpha: f32, count: u32) -> Vec<LobeSample> {
    let a2 = alpha * alpha;
    (0..count)
        .filter_map(|i| {
            let xi = hammersley(i, count);
            let cos_theta = ((1.0 - xi.y) / (1.0 + (a2 - 1.0) * xi.y)).sqrt();
            let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
            let (sin_phi, cos_phi) = ops::sin_cos(TAU * xi.x);
            let half = Vec3::new(sin_theta * cos_phi, sin_theta * sin_phi, cos_theta);
            let direction = 2.0 * half.z * half - Vec3::Z;
            let d = a2 / (PI * (cos_theta * cos_theta * (a2 - 1.0) + 1.0).squared());
            (direction.z > 0.0).then(|| LobeSample {
                direction,
                weight: direction.z,
                lod: sample_lod(d / 4.0, count),
            })
        })
        .collect()
}

/// The room's radiance as a cube map.
struct RadianceMap {
    /// Each face's mips, from the largest, each a list of rows of texels.
    faces: Vec<Vec<Vec<f32>>>,
}

impl RadianceMap {
    /// Traces the room, 2 × 2 samples a texel, then halves it into mips.
    fn trace() -> Self {
        let faces = per_face(|face| {
            let mut texels = Vec::with_capacity((SIZE * SIZE) as usize);
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let mut sum = 0.0;
                    for (dx, dy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                        let position = Vec2::new(x as f32 + dx, y as f32 + dy);
                        sum += radiance(cube_direction(face, position, SIZE));
                    }
                    texels.push(sum / 4.0);
                }
            }
            let mut mips = vec![texels];
            for mip in 1..MIPS {
                mips.push(halve(&mips[mip as usize - 1], SIZE >> mip));
            }
            mips
        });
        Self { faces }
    }

    /// The radiance in the direction `d` from the mip `lod`, linear between mips.
    fn sample(&self, d: Vec3, lod: f32) -> f32 {
        let (face, uv) = cube_face(d);
        // Not the smallest mips: their texels span a face, so they blur across faces.
        let lod = lod.clamp(0.0, (MIPS - 3) as f32);
        let mip = lod.floor() as u32;
        let part = lod - mip as f32;
        if part > 0.0 && mip + 1 < MIPS {
            self.sample_mip(face, uv, mip) * (1.0 - part)
                + self.sample_mip(face, uv, mip + 1) * part
        } else {
            self.sample_mip(face, uv, mip)
        }
    }

    /// The radiance at `uv` on a face, from one mip, bilinear within the face.
    fn sample_mip(&self, face: u32, uv: Vec2, mip: u32) -> f32 {
        let size = SIZE >> mip;
        let texels = &self.faces[face as usize][mip as usize];
        let x = ((uv.x + 1.0) / 2.0 * size as f32 - 0.5).clamp(0.0, size as f32 - 1.0);
        let y = ((uv.y + 1.0) / 2.0 * size as f32 - 0.5).clamp(0.0, size as f32 - 1.0);
        let (x0, y0) = (x as u32, y as u32);
        let (x1, y1) = ((x0 + 1).min(size - 1), (y0 + 1).min(size - 1));
        let (fx, fy) = (x.fract(), y.fract());
        let at = |x: u32, y: u32| texels[(y * size + x) as usize];
        let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
        let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
        top * (1.0 - fy) + bottom * fy
    }

    /// One face of the map filtered by a lobe around each texel's direction, at `size` texels a
    /// side.
    fn filter(&self, face: u32, size: u32, lobe: &[LobeSample]) -> Vec<f32> {
        let mut texels = Vec::with_capacity((size * size) as usize);
        for y in 0..size {
            for x in 0..size {
                let center = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let n = cube_direction(face, center, size);
                let (t, b) = n.any_orthonormal_pair();
                let (mut sum, mut weight) = (0.0, 0.0);
                for sample in lobe {
                    let l = sample.direction;
                    sum += sample.weight * self.sample(t * l.x + b * l.y + n * l.z, sample.lod);
                    weight += sample.weight;
                }
                texels.push(if weight > 0.0 { sum / weight } else { 0.0 });
            }
        }
        texels
    }
}

/// Averages each 2 × 2 texels of a mip into one of the next, of `size` texels a side.
fn halve(above: &[f32], size: u32) -> Vec<f32> {
    let at = |x: u32, y: u32| above[(y * size * 2 + x) as usize];
    (0..size * size)
        .map(|i| {
            let (x, y) = (2 * (i % size), 2 * (i / size));
            (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1)) / 4.0
        })
        .collect()
}

/// The direction of a position in texels on a cube texture's face of `size` texels a side, as
/// WebGPU samples it.
fn cube_direction(face: u32, position: Vec2, size: u32) -> Vec3 {
    let u = 2.0 * position.x / size as f32 - 1.0;
    let v = 2.0 * position.y / size as f32 - 1.0;
    match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    }
    .normalize()
}

/// The face that a direction falls on, and where on it, from -1 to 1.
fn cube_face(d: Vec3) -> (u32, Vec2) {
    let a = d.abs();
    if a.x >= a.y && a.x >= a.z {
        if d.x > 0.0 {
            (0, Vec2::new(-d.z / a.x, -d.y / a.x))
        } else {
            (1, Vec2::new(d.z / a.x, -d.y / a.x))
        }
    } else if a.y >= a.z {
        if d.y > 0.0 {
            (2, Vec2::new(d.x / a.y, d.z / a.y))
        } else {
            (3, Vec2::new(d.x / a.y, -d.z / a.y))
        }
    } else if d.z > 0.0 {
        (4, Vec2::new(d.x / a.z, -d.y / a.z))
    } else {
        (5, Vec2::new(-d.x / a.z, -d.y / a.z))
    }
}

/// Runs `f` for each of a cube's faces, in parallel where there are threads.
fn per_face<T: Send>(f: impl Fn(u32) -> T + Sync) -> Vec<T> {
    #[cfg(target_arch = "wasm32")]
    return (0..6).map(f).collect();
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::scope(|scope| {
        let f = &f;
        let faces: Vec<_> = (0..6).map(|face| scope.spawn(move || f(face))).collect();
        faces.into_iter().map(|face| face.join().unwrap()).collect()
    })
}

/// A grey cube map from its texels: each face's mips in turn.
fn cube_map(size: u32, mips: u32, values: Vec<f32>) -> Image {
    let data = values
        .into_iter()
        .flat_map(|v| [v, v, v, 1.0])
        .flat_map(|c| half::f16::from_f32(c).to_le_bytes())
        .collect();
    let mut image = Image::new(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba16Float,
        default(),
    );
    image.texture_descriptor.mip_level_count = mips;
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    image
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_faces_match_their_directions() {
        for face in 0..6 {
            for position in [Vec2::new(0.5, 7.5), Vec2::new(3.0, 5.0)] {
                let (found, uv) = cube_face(cube_direction(face, position, 8));
                assert_eq!(found, face);
                assert!((uv - (position / 4.0 - 1.0)).length() < 1e-5);
            }
        }
    }
}
