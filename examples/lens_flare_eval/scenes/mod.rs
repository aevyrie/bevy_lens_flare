//! The scenes. Each has a plugin that builds it and completes the camera for it.

pub mod car;
pub mod neon;
pub mod night;
pub mod points;
pub mod studio;
mod studio_environment;
pub mod sun;

use bevy::prelude::*;

use crate::{
    camera::setup_camera,
    controls::Controls,
    settings::{Scene, Settings},
};

/// The startup systems that build the scene and complete the camera. The camera exists before
/// them.
#[derive(SystemSet, Clone, PartialEq, Eq, Hash, Debug)]
pub struct SetupScene;

/// Marks a model whose scene doesn't start until it has loaded.
#[derive(Component)]
pub struct Loading;

pub fn plugin(app: &mut App) {
    app.configure_sets(Startup, SetupScene.after(setup_camera))
        .add_plugins(car::plugin);
    match app.world().resource::<Settings>().scene {
        Scene::Points => app.add_plugins(points::plugin),
        Scene::Sun => app.add_plugins(sun::plugin),
        Scene::Night => app.add_plugins(night::plugin),
        Scene::Studio => app.add_plugins(studio::plugin),
        Scene::Neon => app.add_plugins(neon::plugin),
    };
}

/// How the scene's camera moves when it is interactive.
pub fn controls(settings: &Settings) -> Controls {
    match settings.scene {
        Scene::Points => Controls::Orbit(points::ORBIT),
        Scene::Studio => Controls::Orbit(studio::ORBIT),
        Scene::Neon => Controls::Orbit(neon::ORBIT),
        Scene::Sun => Controls::Fly(sun::bounds(settings)),
        Scene::Night => Controls::Fly(night::BOUNDS),
    }
}

/// A black material that glows alike at every exposure. `color` is in multiples of white, which is
/// 1.0 in the image before tonemapping.
fn glowing(color: LinearRgba) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::BLACK,
        emissive: color,
        // Bevy's default: the exposure doesn't apply.
        emissive_exposure_weight: 0.0,
        ..default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::OrbitLimits;

    /// The scenes with something to orbit.
    const ORBITS: [(Scene, OrbitLimits); 3] = [
        (Scene::Studio, studio::ORBIT),
        (Scene::Neon, neon::ORBIT),
        (Scene::Points, points::ORBIT),
    ];

    /// Whatever is asked for, an orbiting camera stays in its box and out of the scene's objects.
    #[test]
    fn orbits_stay_in_the_scene() {
        // The car; the row of buildings, across its whole width; the sources and the card.
        let solid = |scene| match scene {
            Scene::Studio => (Vec3::new(-1.0, 0.0, -2.3), Vec3::new(1.0, 1.4, 2.3)),
            Scene::Neon => (Vec3::new(-26.0, 1.0, -3.3), Vec3::new(26.8, 8.2, 3.9)),
            _ => (Vec3::new(-3.1, -1.7, -0.6), Vec3::new(3.3, 1.9, 0.1)),
        };
        for (scene, limits) in ORBITS {
            let (low, high) = solid(scene);
            for yaw in -40..=40 {
                for pitch in -20..=20 {
                    for distance in [0.0, 3.0, 5.0, 8.0, 12.0, 1000.0] {
                        let asked = Vec3::new(yaw as f32 * 0.1, pitch as f32 * 0.1, distance);
                        let p = limits.position(limits.clamp(asked));
                        let bounds = limits.bounds;
                        assert!(
                            p.cmpge(bounds.min - 1e-3).all() && p.cmple(bounds.max + 1e-3).all(),
                            "{scene:?}: {asked} leaves the box, at {p}"
                        );
                        assert!(
                            !(p.cmpge(low).all() && p.cmple(high).all()),
                            "{scene:?}: {asked} is inside the subject, at {p}"
                        );
                    }
                }
            }
        }
    }

    /// Each scene opens on its own framing, not one moved by the limits.
    #[test]
    fn opening_views_are_within_the_limits() {
        let settings = Settings::default();
        for (scene, limits) in ORBITS {
            let start = match scene {
                Scene::Studio => studio::camera(&settings, 0.0),
                Scene::Neon => neon::camera(&settings, 0.0),
                _ => points::CAMERA,
            };
            let view = limits.view(start.translation);
            assert!(
                limits.clamp(view).distance(view) < 1e-3,
                "{scene:?}: {view}"
            );
        }
        for (bounds, camera) in [
            (sun::bounds(&settings), sun::camera(&settings, 0.0)),
            (night::BOUNDS, night::camera()),
        ] {
            let p = camera.translation;
            assert!(
                p.cmpge(bounds.min).all() && p.cmple(bounds.max).all(),
                "{p}"
            );
        }
    }
}
