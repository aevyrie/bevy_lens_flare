//! `LF_GLINT=lamp,from,to,seconds[,cos[,slide]]`: a shot of a light's reflection in the car's
//! paint.
//!
//! The light is a showroom lamp, 0 to 7, or in the sun scene, the sun. A ray from the light finds
//! the point it lights, and the camera sits on the reflected ray there, looking back at that
//! point, so it sees the light in the paint at the centre of the frame. It moves along the
//! reflected ray from `from` to `to` metres away over `seconds`.
//!
//! With `cos`, it searches the light's rays for a glint: of the points on the paint whose
//! reflection stays 0.15 m to 1 m (2.5 m in the sun) above the floor and unblocked out to the
//! camera, and whose angle of incidence has a cosine from `cos` - 0.3 to `cos`, it takes the
//! flattest. A curved panel spreads the reflected rays, which shrinks the light's image in the
//! paint and the light in its glint, so the search measures how much nearby rays spread.
//!
//! With `slide`, the camera instead slides that many metres along the car, at a steady pace and a
//! fixed aim, through the glint's camera position halfway. The curved body moves the glint along
//! it. `LF_SINK` adds a sink and tilt.

use bevy::{
    ecs::system::SystemParam,
    math::ops,
    picking::mesh_picking::ray_cast::{MeshRayCast, MeshRayCastSettings, RayCastVisibility},
    prelude::*,
};

use crate::{
    animation::{Frame, move_camera},
    scenes::{car::CarPaint, studio, sun},
    settings::{Glint, Scene, Settings, Sink},
};

pub fn plugin(app: &mut App) {
    app.add_systems(Update, glint_camera.after(move_camera));
}

/// Where a ray from the light meets the paint.
#[derive(Clone, Copy)]
pub struct Reflection {
    point: Vec3,
    /// The reflected ray's direction.
    direction: Vec3,
    /// The cosine of the angle of incidence.
    incidence: f32,
}

/// Rays from the light toward the car.
struct Beam {
    /// A point on the central ray.
    origin: Vec3,
    /// The central ray's direction.
    direction: Vec3,
    /// Whether the rays are parallel. If not, they spread from the origin.
    sun: bool,
}

impl Beam {
    /// The rays of a showroom lamp, or in the sun scene, of the sun.
    fn new(scene: Scene, lamp: usize) -> Self {
        if scene == Scene::Sun {
            let direction = sun::direction(true).normalize();
            Self {
                origin: sun::CAR + Vec3::Y * 0.6 - direction * 20.0,
                direction,
                sun: true,
            }
        } else {
            let lamp = studio::lamps()[lamp];
            Self {
                origin: lamp.position,
                direction: (lamp.target - lamp.position).normalize(),
                sun: false,
            }
        }
    }

    /// What identifies the central ray: see [`Self::ray`].
    fn center(&self) -> Vec3 {
        if self.sun { Vec3::ZERO } else { self.direction }
    }

    /// A ray: a lamp's in the direction `id`, or the sun's, `id` metres to the side of the
    /// central one.
    fn ray(&self, id: Vec3) -> Option<Ray3d> {
        let (origin, direction) = if self.sun {
            (self.origin + id, self.direction)
        } else {
            // From outside the lamp's housing.
            (self.origin + id * 0.3, id)
        };
        Some(Ray3d::new(origin, Dir3::new(direction).ok()?))
    }

    /// Rays spread evenly over the beam: a lamp's bright core, or a disc 2.6 m in radius of the
    /// sun's, which covers the car.
    fn samples(&self) -> impl Iterator<Item = Vec3> {
        let rotation = Quat::from_rotation_arc(Vec3::Z, self.direction);
        let count = if self.sun { 12000 } else { 3000 };
        let sun = self.sun;
        (0..count).map(move |i| {
            let u = ((i as f32 + 0.5) / count as f32).sqrt();
            // The golden angle.
            let (sin, cos) = ops::sin_cos(i as f32 * 2.399_963);
            if sun {
                rotation * Vec3::new(2.6 * u * cos, 2.6 * u * sin, 0.0)
            } else {
                let r = ops::tan(0.28 * u);
                rotation * Vec3::new(r * cos, r * sin, 1.0).normalize()
            }
        })
    }

    /// The ray next to `id`, moved by `offset`.
    fn nudge(&self, id: Vec3, offset: Vec3) -> Vec3 {
        if self.sun {
            id + offset
        } else {
            (id + offset).normalize()
        }
    }
}

/// Casts rays at the car.
#[derive(SystemParam)]
pub struct CarRays<'w, 's> {
    ray_cast: MeshRayCast<'w, 's>,
    materials: Query<'w, 's, &'static MeshMaterial3d<StandardMaterial>>,
    paint: Res<'w, CarPaint>,
}

impl CarRays<'_, '_> {
    /// The first mesh a ray meets, of those that aren't hidden, whether or not the camera sees it
    /// yet: its entity, and the point, normal and distance.
    fn cast(&mut self, ray: Ray3d) -> Option<(Entity, Vec3, Vec3, f32)> {
        let settings = MeshRayCastSettings::default().with_visibility(RayCastVisibility::Visible);
        let (entity, hit) = self.ray_cast.cast_ray(ray, &settings).first()?;
        Some((*entity, hit.point, hit.normal, hit.distance))
    }

    /// Where one of the beam's rays meets the car's paint, if it does.
    fn reflect(&mut self, beam: &Beam, id: Vec3) -> Option<Reflection> {
        let ray = beam.ray(id)?;
        let (entity, point, normal, _) = self.cast(ray)?;
        if self.materials.get(entity).ok()?.0 != *self.paint.handle.as_ref()? {
            return None;
        }
        let local = point - sun::CAR;
        if point.y < 0.05
            || beam.sun && (local.x.abs() > 1.3 || local.z.abs() > 2.5 || local.y > 1.6)
        {
            return None;
        }
        let incoming = if beam.sun { beam.direction } else { id };
        let mut normal = normal.normalize();
        if normal.dot(incoming) > 0.0 {
            normal = -normal;
        }
        Some(Reflection {
            point,
            direction: incoming - 2.0 * incoming.dot(normal) * normal,
            incidence: -incoming.dot(normal),
        })
    }

    /// The solid angle that a small cone of the beam fills after reflecting, per the solid angle
    /// it filled before. `None` at the paint's edges.
    fn spread(&mut self, beam: &Beam, id: Vec3, reflection: Reflection) -> Option<f32> {
        const STEP: f32 = 0.002;
        let side = beam.direction.any_orthonormal_vector();
        let up = beam.direction.cross(side);
        let a = self.reflect(beam, beam.nudge(id, side * STEP))?;
        let b = self.reflect(beam, beam.nudge(id, up * STEP))?;
        if a.point.distance(reflection.point) > 0.05 || b.point.distance(reflection.point) > 0.05 {
            return None;
        }
        let area = (a.direction - reflection.direction)
            .cross(b.direction - reflection.direction)
            .length();
        Some(area / (STEP * STEP))
    }

    /// Whether a camera can move along the reflected ray: low enough, above the floor, and with
    /// nothing in between.
    fn has_room(&mut self, beam: &Beam, shot: &Glint, reflection: Reflection) -> bool {
        let Reflection {
            point, direction, ..
        } = reflection;
        let top = if beam.sun { 2.5 } else { 1.0 };
        let low = |distance: f32| (0.15..top).contains(&(point + direction * distance).y);
        if !(low(shot.from) && low(shot.to) && low(0.5 * (shot.from + shot.to))) {
            return false;
        }
        let Ok(out) = Dir3::new(direction) else {
            return false;
        };
        self.cast(Ray3d::new(point + direction * 0.02, out))
            .is_none_or(|(.., distance)| distance >= shot.from.max(shot.to))
    }

    /// The flattest glint with room for the shot, whose angle of incidence has a cosine of at
    /// most `incidence`.
    fn search(&mut self, beam: &Beam, shot: &Glint, incidence: f32) -> Option<Reflection> {
        let mut best: Option<(f32, Reflection)> = None;
        for id in beam.samples() {
            // Near grazing, metal reflects every colour alike, so the paint's glint turns white;
            // between, it stays red.
            let Some(reflection) = self.reflect(beam, id).filter(|reflection| {
                reflection.incidence <= incidence && reflection.incidence >= incidence - 0.3
            }) else {
                continue;
            };
            if !self.has_room(beam, shot, reflection) {
                continue;
            }
            let Some(spread) = self.spread(beam, id, reflection) else {
                continue;
            };
            if best.is_none_or(|(least, _)| spread < least) {
                best = Some((spread, reflection));
            }
        }
        let (spread, reflection) = best?;
        info!("glint at {}, spread {spread:.1}", reflection.point);
        Some(reflection)
    }
}

/// Moves the camera along `LF_GLINT`'s shot, once the light reaches the paint.
pub fn glint_camera(
    frame: Res<Frame>,
    settings: Res<Settings>,
    mut rays: CarRays,
    mut cameras: Query<&mut Transform, With<Camera3d>>,
    mut found: Local<Option<Reflection>>,
) {
    let (Some(shot), Some(count), Some(t)) =
        (settings.glint, frame.scene_frame(), frame.scene_time())
    else {
        return;
    };
    let beam = Beam::new(settings.scene, shot.lamp);
    let reflection = if let Some(incidence) = shot.incidence {
        if found.is_none() {
            *found = rays.search(&beam, &shot, incidence);
        }
        *found
    } else {
        rays.reflect(&beam, beam.center())
    };
    let Some(reflection) = reflection else {
        if count.is_multiple_of(30) {
            info!("frame {count}: no glint yet");
        }
        return;
    };
    // It sets off half a second in, while temporal antialiasing settles.
    let s = ((t - 0.5) / shot.seconds.max(0.01)).clamp(0.0, 1.0);
    let pose = shot.camera(settings.sink.unwrap_or_default(), reflection, s);
    for mut transform in &mut cameras {
        *transform = pose;
    }
}

impl Glint {
    /// The camera at a share `s` of the way through the shot.
    fn camera(&self, sink: Sink, reflection: Reflection, s: f32) -> Transform {
        let Reflection {
            point, direction, ..
        } = reflection;
        let eased = s * s * (3.0 - 2.0 * s);
        let distance = self.from + (self.to - self.from) * eased;
        let on_ray = point + direction * distance;
        if self.slide == 0.0 {
            return Transform::from_translation(on_ray).looking_at(point, Vec3::Y);
        }
        // Along the car, at a steady pace, centred on the glint's own camera position.
        let pace = s - 0.5;
        let camera = on_ray + Vec3::Z * self.slide * pace - Vec3::Y * (sink.metres * pace);
        // One direction throughout, toward the glint from the middle of the line, but for the
        // tilt.
        let look = point - on_ray;
        let tilt = Quat::from_axis_angle(
            look.cross(Vec3::Y).normalize(),
            (sink.degrees * pace).to_radians(),
        );
        Transform::from_translation(camera).looking_at(camera + tilt * look, Vec3::Y)
    }
}
