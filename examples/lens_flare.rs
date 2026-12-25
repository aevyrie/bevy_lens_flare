//! Adds a lens flare, with ghosts, to a camera that looks at three small bright lights.
//!
//! Space turns the lens flare on and off, and G its ghosts.

use bevy::{
    anti_alias::taa::TemporalAntiAliasing, camera::Exposure, color::palettes::css, prelude::*,
};
use bevy_lens_flare::{LensFlare, LensFlarePlugin};
use std::f32::consts::PI;

/// The lights' luminance in cd/m²: about 10 000 times the exposure's white. Only lights far brighter
/// than white flare visibly. An HDR image holds at most 65 504 times white.
const LUMINANCE: f32 = 1.0e7;
/// The lights' radius in metres.
const RADIUS: f32 = 0.02;

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, LensFlarePlugin))
        .insert_resource(ClearColor(Color::BLACK))
        .add_systems(Startup, setup)
        .add_systems(Update, toggle)
        .run();
}

/// The plugin's defaults, with the ghosts as bright as the lens makes them.
fn lens_flare() -> LensFlare {
    LensFlare {
        ghost_intensity: 1.0,
        ..default()
    }
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 1.8, 7.0).looking_at(Vec3::new(0.0, 1.3, 0.0), Vec3::Y),
        // White is about 1000 cd/m².
        Exposure { ev100: 9.7 },
        TemporalAntiAliasing::default(),
        Msaa::Off,
        lens_flare(),
    ));
    commands.spawn(Text::new("Space: lens flare  G: ghosts"));

    let grey = materials.add(Color::srgb(0.5, 0.5, 0.5));
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(30.0, 30.0))),
        MeshMaterial3d(grey.clone()),
    ));
    for (x, z, height) in [(-2.2, -1.0, 1.0), (0.3, -2.0, 1.6), (2.4, -0.5, 0.7)] {
        commands.spawn((
            Mesh3d(meshes.add(Cuboid::new(0.8, height, 0.8))),
            MeshMaterial3d(grey.clone()),
            Transform::from_xyz(x, height / 2.0, z),
        ));
    }

    let sphere = meshes.add(Sphere::new(RADIUS));
    for (color, position) in [
        (css::MOCCASIN, Vec3::new(-1.6, 2.4, 0.0)),
        (css::WHITE, Vec3::new(0.6, 2.8, -0.5)),
        (css::LIGHT_SKY_BLUE, Vec3::new(1.9, 1.7, 0.5)),
    ] {
        commands.spawn((
            Mesh3d(sphere.clone()),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: Color::BLACK,
                emissive: LinearRgba::from(color) * LUMINANCE,
                // The emissive colour is in cd/m², so the camera's exposure applies to it.
                emissive_exposure_weight: 1.0,
                ..default()
            })),
            Transform::from_translation(position),
            PointLight {
                color: color.into(),
                // What a sphere of this luminance gives off, in lumens.
                intensity: LUMINANCE * 4.0 * PI * PI * RADIUS * RADIUS,
                shadow_maps_enabled: true,
                ..default()
            },
        ));
    }
}

fn toggle(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    camera: Single<(Entity, Option<&mut LensFlare>), With<Camera3d>>,
) {
    let (camera, flare) = camera.into_inner();
    if keys.just_pressed(KeyCode::Space) {
        if flare.is_some() {
            commands.entity(camera).remove::<LensFlare>();
        } else {
            commands.entity(camera).insert(lens_flare());
        }
    } else if keys.just_pressed(KeyCode::KeyG)
        && let Some(mut flare) = flare
    {
        flare.ghost_intensity = 1.0 - flare.ghost_intensity;
    }
}
