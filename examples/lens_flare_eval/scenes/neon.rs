//! A building with neon signs, at night. A downloaded model: see the crate docs.

use bevy::{math::ops, prelude::*};
use std::f32::consts::TAU;

use super::{Loading, SetupScene};
use crate::{
    animation::{Frame, count_frames},
    controls::{Bounds, OrbitLimits},
    settings::Settings,
};

/// Multiplies the model's emissive colours, which are authored for display (at most 1), so the
/// signs are this many times brighter than white.
const EMISSIVE_SCALE: f32 = 3000.0;

/// The camera moves from the first position to the second and back, over [`PERIOD`] seconds.
const CAMERA: [Vec3; 2] = [Vec3::new(-6.0, 4.0, 12.0), Vec3::new(6.0, 4.0, 12.0)];
const CAMERA_TARGET: Vec3 = Vec3::new(0.0, 4.5, 0.0);
const PERIOD: f32 = 16.0;

/// The middle of a row of five buildings, from the front: the row's neighbours are close on both
/// sides, and there is no ground.
pub const ORBIT: OrbitLimits = OrbitLimits {
    target: Vec3::new(0.0, 4.5, 0.3),
    bounds: Bounds {
        min: Vec3::new(-16.0, 1.3, -1.0),
        max: Vec3::new(16.0, 9.5, 18.0),
    },
    distance: (7.5, 18.0),
    yaw: 0.8,
    pitch: (-0.35, 0.6),
};

pub fn plugin(app: &mut App) {
    app.insert_resource(GlobalAmbientLight {
        brightness: 5.0,
        ..default()
    })
    .add_systems(Startup, setup.in_set(SetupScene))
    .add_systems(Update, scale_emissive.after(count_frames));
}

/// The camera at `t` seconds.
pub fn camera(settings: &Settings, t: f32) -> Transform {
    let phase = 0.5 - 0.5 * ops::cos(TAU * t / PERIOD);
    let position = settings
        .camera_position
        .unwrap_or(CAMERA[0].lerp(CAMERA[1], phase));
    Transform::from_translation(position)
        .looking_at(settings.camera_target.unwrap_or(CAMERA_TARGET), Vec3::Y)
}

fn setup(
    mut commands: Commands,
    settings: Res<Settings>,
    asset_server: Res<AssetServer>,
    main_camera: Single<Entity, With<Camera3d>>,
) {
    commands
        .entity(*main_camera)
        .insert((camera(&settings, 0.0), settings.exposed(4.0)));
    commands.spawn((
        WorldAssetRoot(asset_server.load(
            GltfAssetLabel::Scene(0).from_asset("scenes/hw_4_cyberpunk_sci-fi_building.glb"),
        )),
        Loading,
    ));
}

/// Applies [`EMISSIVE_SCALE`] to every material once the model has loaded.
fn scale_emissive(
    frame: Res<Frame>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut done: Local<bool>,
) {
    if *done || !frame.assets_loaded() {
        return;
    }
    *done = true;
    for (_, material) in materials.iter_mut() {
        material.emissive *= EMISSIVE_SCALE;
    }
}
