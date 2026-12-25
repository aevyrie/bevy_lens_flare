//! A street of lamps at night, with an oncoming car.

use bevy::{
    asset::RenderAssetUsages,
    camera::Exposure,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    math::Affine2,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

use super::{SetupScene, glowing};
use crate::{controls::Bounds, settings::Settings};

/// The lamps' light: warm, like sodium's.
const LAMP_COLOR: LinearRgba = LinearRgba::rgb(1.0, 0.62, 0.3);

/// The bulbs' brightness, in multiples of white. A half float image holds at most 65 504.
const BULB_BRIGHTNESS: f32 = 2.0e5;

/// The headlights' brightness, in multiples of white.
const HEADLIGHT_BRIGHTNESS: f32 = 3.0e6;

/// The box a flying camera stays in: between the rows of posts, under the lamps, and short of the
/// oncoming headlights.
pub const BOUNDS: Bounds = Bounds {
    min: Vec3::new(-3.2, 0.3, -19.0),
    max: Vec3::new(3.2, 3.8, 8.0),
};

pub fn plugin(app: &mut App) {
    app.add_systems(Startup, (setup, spawn_ground).in_set(SetupScene));
}

pub fn camera() -> Transform {
    Transform::from_xyz(-1.5, 1.6, 6.0).looking_to(Vec3::new(0.15, -0.02, -1.0), Vec3::Y)
}

fn setup(
    mut commands: Commands,
    settings: Res<Settings>,
    main_camera: Single<Entity, With<Camera3d>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands
        .entity(*main_camera)
        .insert((camera(), Exposure { ev100: 5.0 }));

    let drive = settings.drive.is_some();
    let post = meshes.add(Cylinder::new(0.06, 4.0));
    let bulb = meshes.add(Sphere::new(0.12).mesh().uv(24, 12));
    let metal = materials.add(StandardMaterial {
        base_color: Color::srgb(0.2, 0.2, 0.22),
        ..default()
    });
    let glow = materials.add(glowing(LAMP_COLOR * BULB_BRIGHTNESS));
    for x in [-3.5, 3.5] {
        for i in 0..if drive { 60 } else { 8 } {
            let z = -i as f32 * 7.0;
            commands.spawn((
                Mesh3d(post.clone()),
                MeshMaterial3d(metal.clone()),
                Transform::from_xyz(x, 2.0, z),
            ));
            commands.spawn((
                Mesh3d(bulb.clone()),
                MeshMaterial3d(glow.clone()),
                Transform::from_xyz(x, 4.1, z),
                children![PointLight {
                    color: Color::LinearRgba(LAMP_COLOR),
                    intensity: 40_000.0,
                    range: 25.0,
                    shadow_maps_enabled: false,
                    ..default()
                }],
            ));
        }
    }

    // An oncoming car's headlights; on a drive, one car every 35 m.
    let headlight = meshes.add(Sphere::new(0.09).mesh().uv(16, 8));
    let glow = materials.add(glowing(
        LinearRgba::rgb(0.9, 0.95, 1.0) * HEADLIGHT_BRIGHTNESS,
    ));
    for car in 0..if drive { 12 } else { 1 } {
        for x in [0.5, 1.9] {
            commands.spawn((
                Mesh3d(headlight.clone()),
                MeshMaterial3d(glow.clone()),
                Transform::from_xyz(x, 0.7, -20.0 - car as f32 * 35.0),
            ));
        }
    }
}

/// Spawns the asphalt. With `LF_SPARKLE`, glossy metal instead, with a random normal in every
/// texel and no mipmaps, so the lamps glint in single pixels that change from frame to frame:
/// specular aliasing, to test firefly suppression.
fn spawn_ground(
    mut commands: Commands,
    settings: Res<Settings>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let (mesh, material) = if settings.sparkle {
        (
            Plane3d::default()
                .mesh()
                .size(200.0, 200.0)
                .build()
                .with_generated_tangents()
                .expect("a plane has normals and UVs"),
            StandardMaterial {
                base_color: Color::srgb(0.9, 0.9, 0.9),
                metallic: 1.0,
                perceptual_roughness: 0.08,
                normal_map_texture: Some(images.add(sparkle_normals())),
                uv_transform: Affine2::from_scale(Vec2::splat(400.0)),
                ..default()
            },
        )
    } else {
        let length = if settings.drive.is_some() {
            1000.0
        } else {
            200.0
        };
        (
            Plane3d::default().mesh().size(200.0, length).build(),
            StandardMaterial {
                base_color: Color::srgb(0.12, 0.12, 0.13),
                perceptual_roughness: 0.35,
                ..default()
            },
        )
    };
    commands.spawn((
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(materials.add(material)),
    ));
}

/// A tiling normal map with a random tilt, up to about 25 degrees, in each of its 512 x 512
/// texels, sampled without filtering or mipmaps.
fn sparkle_normals() -> Image {
    const SIZE: u32 = 512;
    let hash = |mut x: u32| {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        x as f32 / u32::MAX as f32
    };
    let mut data = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for i in 0..SIZE * SIZE {
        let nx = (hash(2 * i) - 0.5) * 0.85;
        let ny = (hash(2 * i + 1) - 0.5) * 0.85;
        let nz = (1.0 - nx * nx - ny * ny).sqrt();
        data.extend([nx, ny, nz].map(|v| ((v * 0.5 + 0.5) * 255.0).round() as u8));
        data.push(255);
    }
    let mut image = Image::new(
        Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Nearest,
        min_filter: ImageFilterMode::Nearest,
        ..default()
    });
    image
}
