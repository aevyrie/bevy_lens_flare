//! Interactive cameras: one that flies, and one that circles a subject. Both ease toward the
//! input rather than snapping, and stay inside the scene.

use bevy::{
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollPixelsPerLine},
    math::ops,
    prelude::*,
};

use crate::{camera::setup_camera, scenes, settings::Settings};

pub fn plugin(app: &mut App) {
    app.init_resource::<Gesture>()
        .add_systems(Startup, add_controls.after(setup_camera))
        .add_systems(Update, (fit_width, fly, orbit));
}

/// Gives the camera the scene's controls, unless a setting moves it.
fn add_controls(
    mut commands: Commands,
    settings: Res<Settings>,
    camera: Single<Entity, With<Camera3d>>,
) {
    if settings.moves_camera() {
        return;
    }
    let mut camera = commands.entity(*camera);
    match scenes::controls(&settings) {
        Controls::Fly(bounds) => camera.insert(Fly::new(bounds)),
        Controls::Orbit(limits) => camera.insert(Orbit { limits, view: None }),
    };
}

/// How a scene's camera moves.
pub enum Controls {
    /// It flies inside a box.
    Fly(Bounds),
    /// It circles the scene's subject.
    Orbit(OrbitLimits),
}

/// A box that a camera stays in.
#[derive(Clone, Copy)]
pub struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
}

/// What the web page's touch gestures ask of the camera since the last frame. Elsewhere there
/// are none.
#[derive(Resource, Clone, Copy, Default)]
pub struct Gesture {
    /// How far a finger has dragged, in CSS pixels.
    pub drag: Vec2,
    /// How far two fingers have spread, as the log of the ratio.
    pub pinch: f32,
    /// The on-screen stick, from -1 to 1: right, and forward. It stays until changed.
    pub stick: Vec2,
}

/// The share of the way to its target that a value moves in `dt` seconds, at `rate` per second.
fn ease(rate: f32, dt: f32) -> f32 {
    1.0 - ops::exp(-dt * rate)
}

/// A camera that flies.
#[derive(Component)]
struct Fly {
    /// The view's yaw and pitch, and the yaw and pitch it eases toward, in radians; `None` until
    /// read from the transform.
    look: Option<(Vec2, Vec2)>,
    velocity: Vec3,
    /// In metres per second.
    speed: f32,
    bounds: Bounds,
}

impl Fly {
    fn new(bounds: Bounds) -> Self {
        Self {
            look: None,
            velocity: Vec3::ZERO,
            speed: 3.0,
            bounds,
        }
    }
}

fn fly(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    pixels_per_line: Res<MouseScrollPixelsPerLine>,
    gesture: Res<Gesture>,
    mut cameras: Query<(&mut Transform, &mut Fly)>,
) {
    let dt = time.delta_secs();
    // Trackpads and browsers scroll in pixels.
    let scroll = scroll.to_lines(&pixels_per_line).delta.y;
    for (mut transform, mut fly) in &mut cameras {
        let (mut current, mut target) = fly.look.unwrap_or_else(|| {
            let (yaw, pitch, _) = transform.rotation.to_euler(EulerRot::YXZ);
            (Vec2::new(yaw, pitch), Vec2::new(yaw, pitch))
        });
        if buttons.pressed(MouseButton::Left) {
            target -= motion.delta * 0.003;
        }
        target -= gesture.drag * 0.005;
        target.y = target.y.clamp(-1.5, 1.5);
        // Most of the way in about a tenth of a second.
        current = current.lerp(target, ease(18.0, dt));
        fly.look = Some((current, target));
        transform.rotation = Quat::from_euler(EulerRot::YXZ, current.x, current.y, 0.0);

        fly.speed = (fly.speed * ops::exp(scroll * 0.1)).clamp(0.1, 100.0);
        let fast = if keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]) {
            4.0
        } else {
            1.0
        };
        let wanted = fly_direction(&keys, gesture.stick, transform.rotation) * fly.speed * fast;
        fly.velocity = fly.velocity.lerp(wanted, ease(6.0, dt));
        // At the edge of the box it stops, or slides along it.
        let wanted = transform.translation + fly.velocity * dt;
        let inside = wanted.clamp(fly.bounds.min, fly.bounds.max);
        for axis in 0..3 {
            if inside[axis] != wanted[axis] {
                fly.velocity[axis] = 0.0;
            }
        }
        transform.translation = inside;
    }
}

/// The direction that the keys and the stick ask a camera with this `rotation` to fly in.
fn fly_direction(keys: &ButtonInput<KeyCode>, stick: Vec2, rotation: Quat) -> Vec3 {
    let pressed = |directions: &[(KeyCode, Vec3)]| -> Vec3 {
        directions
            .iter()
            .filter(|(key, _)| keys.pressed(*key))
            .map(|(_, direction)| *direction)
            .sum()
    };
    let level = pressed(&[
        (KeyCode::KeyW, Vec3::NEG_Z),
        (KeyCode::KeyS, Vec3::Z),
        (KeyCode::KeyA, Vec3::NEG_X),
        (KeyCode::KeyD, Vec3::X),
    ]);
    let level = level.normalize_or_zero() + Vec3::new(stick.x, 0.0, -stick.y);
    let vertical = pressed(&[(KeyCode::KeyE, Vec3::Y), (KeyCode::KeyQ, Vec3::NEG_Y)]);
    rotation * level.clamp_length_max(1.0) + vertical
}

/// A camera that circles a point: drag to turn, scroll to move in and out.
#[derive(Component)]
struct Orbit {
    limits: OrbitLimits,
    /// Yaw, pitch and distance, and the values they ease toward; `None` until read from the
    /// transform.
    view: Option<(Vec3, Vec3)>,
}

/// Where an orbiting camera can go, to stay in the scene and out of its objects.
#[derive(Clone, Copy)]
pub struct OrbitLimits {
    /// The point the camera circles and looks at.
    pub target: Vec3,
    pub bounds: Bounds,
    /// The least and greatest distance from the target. The box may allow less.
    pub distance: (f32, f32),
    /// The furthest yaw to either side of straight ahead (+Z), in radians.
    pub yaw: f32,
    /// The least and greatest pitch, in radians. Positive is above the target.
    pub pitch: (f32, f32),
}

impl OrbitLimits {
    /// The direction from the target to the camera.
    fn direction(view: Vec3) -> Vec3 {
        Quat::from_euler(EulerRot::YXZ, view.x, -view.y, 0.0) * Vec3::Z
    }

    /// The view (yaw, pitch, distance) nearest to `view` within the limits. The bottom of the
    /// box doesn't shorten the distance: the camera slides along it instead (see
    /// [`Self::position`]), so it can sit low and far back, looking up.
    pub fn clamp(&self, view: Vec3) -> Vec3 {
        let yaw = view.x.clamp(-self.yaw, self.yaw);
        let pitch = view.y.clamp(self.pitch.0, self.pitch.1);
        let direction = Self::direction(Vec3::new(yaw, pitch, 0.0));
        let mut reach = self.distance.1;
        for axis in 0..3 {
            let d = direction[axis];
            if d > 1e-4 {
                reach = reach.min((self.bounds.max[axis] - self.target[axis]) / d);
            } else if d < -1e-4 && axis != 1 {
                reach = reach.min((self.bounds.min[axis] - self.target[axis]) / d);
            }
        }
        let distance = view.z.clamp(self.distance.0.min(reach), reach);
        Vec3::new(yaw, pitch, distance)
    }

    /// Where the camera is, for a view within the limits.
    pub fn position(&self, view: Vec3) -> Vec3 {
        let mut position = self.target + Self::direction(view) * view.z;
        position.y = position.y.max(self.bounds.min.y);
        position
    }

    /// The view of a camera at `position`, which may be outside the limits.
    pub fn view(&self, position: Vec3) -> Vec3 {
        let offset = position - self.target;
        let direction = offset.normalize_or(Vec3::Z);
        Vec3::new(
            ops::atan2(direction.x, direction.z),
            ops::asin(direction.y),
            offset.length(),
        )
    }
}

fn orbit(
    time: Res<Time>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    pixels_per_line: Res<MouseScrollPixelsPerLine>,
    gesture: Res<Gesture>,
    mut cameras: Query<(&mut Transform, &mut Orbit)>,
) {
    let dt = time.delta_secs();
    // Trackpads and browsers scroll in pixels.
    let scroll = scroll.to_lines(&pixels_per_line).delta.y;
    for (mut transform, mut orbit) in &mut cameras {
        let limits = orbit.limits;
        let (mut current, mut target) = orbit.view.unwrap_or_else(|| {
            let view = limits.clamp(limits.view(transform.translation));
            (view, view)
        });
        if buttons.pressed(MouseButton::Left) {
            target.x -= motion.delta.x * 0.005;
            target.y += motion.delta.y * 0.004;
        }
        target.x -= gesture.drag.x * 0.008;
        target.y += gesture.drag.y * 0.006;
        target.z *= ops::exp(-scroll * 0.1 - gesture.pinch);
        target = limits.clamp(target);
        // Most of the way in about a tenth of a second.
        current = limits.clamp(current.lerp(target, ease(18.0, dt)));
        orbit.view = Some((current, target));
        *transform = Transform::from_translation(limits.position(current))
            .looking_at(limits.target, Vec3::Y);
    }
}

/// The vertical field of view that keeps at least 50 degrees across a view of this shape, as for
/// a phone held upright, where `fov` alone would cut the subject off at the sides.
fn fov_to_fit(fov: f32, aspect: f32) -> f32 {
    let across = ops::tan(25f32.to_radians());
    fov.max(2.0 * ops::atan(across / aspect.max(0.1)))
}

/// Applies [`fov_to_fit`] as the window changes shape.
fn fit_width(settings: Res<Settings>, mut cameras: Query<&mut Projection>) {
    for mut projection in &mut cameras {
        let Projection::Perspective(lens) = &*projection else {
            continue;
        };
        let fov = fov_to_fit(settings.fov.to_radians(), lens.aspect_ratio);
        // Only on a change: the ghosts' kernels are rebuilt for each field of view.
        if (fov - lens.fov).abs() > 1e-3
            && let Projection::Perspective(lens) = &mut *projection
        {
            lens.fov = fov;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_views_widen() {
        let fov = 40f32.to_radians();
        assert_eq!(fov_to_fit(fov, 16.0 / 9.0), fov);
        let phone = fov_to_fit(fov, 390.0 / 700.0);
        let across = 2.0 * ops::atan(ops::tan(phone * 0.5) * 390.0 / 700.0);
        assert!((across.to_degrees() - 50.0).abs() < 0.01);
    }
}
