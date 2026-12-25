//! A low sun through an earth atmosphere, behind a colonnade.

use bevy::{
    light::{
        Atmosphere, AtmosphereEnvironmentMapLight, SunDisk, atmosphere::ScatteringMedium,
        light_consts::lux,
    },
    pbr::AtmosphereSettings,
    prelude::*,
};

use super::{SetupScene, car};
use crate::{controls::Bounds, settings::Settings};

/// Where `LF_SUNCAR` parks the car: clear of the colonnade's shadows.
pub const CAR: Vec3 = Vec3::new(15.0, 0.0, 0.0);

pub fn plugin(app: &mut App) {
    app.add_systems(Startup, setup.in_set(SetupScene));
}

/// The way the sun's light travels: low, near sunset; or with the car, 15° up, where the
/// atmosphere dims it less, for the car's glints. It isn't normalized.
pub fn direction(car: bool) -> Vec3 {
    Vec3::new(-0.42, if car { -0.3 } else { -0.09 }, 1.0)
}

/// The box a flying camera stays in: in front of the pillars, as far to the sides as they reach;
/// with the car, around it.
pub fn bounds(settings: &Settings) -> Bounds {
    let right = if settings.sun_car { 30.0 } else { 14.0 };
    Bounds {
        min: Vec3::new(-9.0, 0.3, -10.8),
        max: Vec3::new(right, 5.5, 14.0),
    }
}

/// The camera at `t` seconds: it walks left past the colonnade, so the sun passes behind the
/// pillars. With `LF_PILLARS` it slides low and close past them, panning across the sun, so the
/// sun blinks out behind each pillar and its glare bleeds around the edges.
pub fn camera(settings: &Settings, t: f32) -> Transform {
    if settings.pillars {
        // It also pans right, so the sun crosses the frame and its ghosts, mirrored through the
        // centre, cross the other way. Aimed a little below the sun, so they pass beneath it.
        let yaw = (10.0 - 3.0 * t).to_radians();
        return Transform::from_xyz(9.0 - 0.8 * t, 1.0, -4.0).looking_to(
            Quat::from_rotation_y(yaw) * Vec3::new(0.42, 0.03, -1.0),
            Vec3::Y,
        );
    }
    Transform::from_xyz(-0.8 * t, 1.7, 9.0).looking_to(Vec3::new(0.15, 0.1, -1.0), Vec3::Y)
}

fn setup(
    mut commands: Commands,
    settings: Res<Settings>,
    asset_server: Res<AssetServer>,
    main_camera: Single<Entity, With<Camera3d>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut media: ResMut<Assets<ScatteringMedium>>,
) {
    commands.entity(*main_camera).insert((
        camera(&settings, 0.0),
        settings.exposed(14.0),
        AtmosphereSettings::default(),
        AtmosphereEnvironmentMapLight::default(),
    ));
    commands.spawn(Atmosphere::earth(
        media.add(ScatteringMedium::earth(256, 256)),
    ));
    // To the right of the view's centre.
    commands.spawn((
        DirectionalLight {
            illuminance: lux::RAW_SUNLIGHT,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::default().looking_to(direction(settings.sun_car), Vec3::Y),
        SunDisk::EARTH,
    ));
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(400.0, 400.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.32, 0.3, 0.27),
            perceptual_roughness: 0.9,
            ..default()
        })),
    ));
    if settings.sun_car {
        car::spawn(&mut commands, &asset_server, CAR);
    }
    let stone = materials.add(StandardMaterial {
        base_color: Color::srgb(0.75, 0.72, 0.66),
        perceptual_roughness: 0.6,
        ..default()
    });
    let pillar = meshes.add(Cuboid::new(0.6, 6.0, 0.6));
    for i in 0..9 {
        let x = -6.0 + i as f32 * 2.2;
        commands.spawn((
            Mesh3d(pillar.clone()),
            MeshMaterial3d(stone.clone()),
            Transform::from_xyz(x, 3.0, -12.0),
        ));
    }
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(22.0, 0.8, 1.2))),
        MeshMaterial3d(stone),
        Transform::from_xyz(2.8, 6.4, -12.0),
    ));
}
