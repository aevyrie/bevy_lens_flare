//! Small bright sources on black, for measuring the convolution.

use bevy::{camera::Exposure, math::ops, prelude::*};

use super::{SetupScene, glowing};
use crate::{
    animation::{Frame, count_frames},
    controls::{Bounds, OrbitLimits},
    settings::Settings,
};

pub const CAMERA: Transform = Transform::from_xyz(0.0, 0.0, 10.0);

/// From in front of the sources: the grey card has no back.
pub const ORBIT: OrbitLimits = OrbitLimits {
    target: Vec3::ZERO,
    bounds: Bounds {
        min: Vec3::splat(-20.0),
        max: Vec3::splat(20.0),
    },
    distance: (4.5, 18.0),
    yaw: 1.2,
    pitch: (-0.9, 0.9),
};

/// The sources' positions and brightness, in multiples of white: from about 70 000 to ten
/// million in luminance. A half float image holds at most 65 504.
const SOURCES: [(Vec3, LinearRgba, f32); 5] = [
    (Vec3::new(-3.0, 1.5, 0.0), LinearRgba::WHITE, 1.0e7),
    (
        Vec3::new(2.5, 1.8, 0.0),
        LinearRgba::rgb(1.0, 0.55, 0.2),
        2.0e6,
    ),
    (
        Vec3::new(1.0, -1.2, 0.0),
        LinearRgba::rgb(0.3, 0.6, 1.0),
        5.0e5,
    ),
    (
        Vec3::new(-1.5, -1.6, 0.0),
        LinearRgba::rgb(1.0, 0.2, 0.2),
        2.0e5,
    ),
    (
        Vec3::new(3.2, -0.6, 0.0),
        LinearRgba::rgb(0.3, 1.0, 0.4),
        1.0e5,
    ),
];

pub fn plugin(app: &mut App) {
    app.add_systems(Startup, setup.in_set(SetupScene))
        .add_systems(Update, swing.after(count_frames));
}

/// A source that `LF_ANIMATE` moves from side to side.
#[derive(Component)]
struct Swing {
    /// Where it starts, in x.
    start: f32,
    phase: f32,
}

fn setup(
    mut commands: Commands,
    settings: Res<Settings>,
    camera: Single<Entity, With<Camera3d>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands
        .entity(*camera)
        .insert((CAMERA, Exposure { ev100: 9.7 }));
    let sphere = meshes.add(Sphere::new(0.03).mesh().uv(16, 8));
    for (i, (position, color, brightness)) in SOURCES.into_iter().enumerate() {
        commands.spawn((
            Mesh3d(sphere.clone()),
            MeshMaterial3d(materials.add(glowing(color * brightness * settings.point_scale))),
            Transform::from_translation(position),
            Swing {
                start: position.x,
                phase: i as f32,
            },
        ));
    }
    // A grey card, far dimmer than the sources, so the glare has something to spread over.
    commands.spawn((
        Mesh3d(meshes.add(Rectangle::new(3.0, 0.6))),
        MeshMaterial3d(materials.add(glowing(LinearRgba::gray(400.0)))),
        Transform::from_xyz(0.0, 0.2, -0.5),
    ));
}

/// With `LF_ANIMATE`, moves the sources slowly from side to side. The camera's own moves,
/// `LF_PAN` and `LF_DRIVE`, leave them still.
fn swing(frame: Res<Frame>, settings: Res<Settings>, mut sources: Query<(&mut Transform, &Swing)>) {
    let Some(t) = frame.scene_time() else {
        return;
    };
    if !settings.animate || settings.pan.is_some() || settings.drive.is_some() {
        return;
    }
    for (mut transform, swing) in &mut sources {
        let offset = 0.86 * (ops::cos(swing.phase) - ops::cos(t * 0.7 + swing.phase));
        transform.translation.x = swing.start + offset;
    }
}
