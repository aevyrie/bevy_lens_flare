//! The scene's clock, and the camera moves that `LF_ANIMATE`, `LF_PAN` and `LF_DRIVE` play.

use bevy::{math::ops, prelude::*};

use crate::{
    scenes::{Loading, neon, studio, sun},
    settings::{Drive, Pan, Scene, Settings},
};

pub fn plugin(app: &mut App) {
    app.init_resource::<Frame>()
        .add_systems(Update, (count_frames, move_camera).chain());
}

/// Frames since every asset loaded and pipelines compiled.
#[derive(Resource, Default)]
pub struct Frame {
    count: u32,
    loaded: Option<u32>,
    started: Option<u32>,
    /// The time in the scene's moves, in seconds.
    seconds: f32,
}

impl Frame {
    /// How many frames the scene has run for, or `None` while it loads.
    pub fn scene_frame(&self) -> Option<u32> {
        self.started.map(|started| self.count - started)
    }

    /// The time that the scene's moves have reached, in seconds, or `None` while it loads.
    pub fn scene_time(&self) -> Option<f32> {
        self.started.map(|_| self.seconds)
    }

    /// Whether every asset has loaded.
    pub fn assets_loaded(&self) -> bool {
        self.loaded.is_some()
    }

    /// Whether the scene is on screen: the first frames with it compile its pipelines.
    #[cfg(target_arch = "wasm32")]
    pub fn on_screen(&self) -> bool {
        self.loaded.is_some_and(|loaded| self.count >= loaded + 10)
    }
}

pub fn count_frames(
    mut frame: ResMut<Frame>,
    time: Res<Time>,
    settings: Res<Settings>,
    asset_server: Res<AssetServer>,
    loading: Query<&WorldAssetRoot, With<Loading>>,
) {
    frame.count += 1;
    let loaded = loading
        .iter()
        .all(|root| asset_server.is_loaded_with_dependencies(&root.0));
    let count = frame.count;
    if loaded {
        let loaded_at = *frame.loaded.get_or_insert(count);
        // Pipelines compile in the render world, so give them a fixed number of frames after the
        // assets load.
        if frame.started.is_none() && count >= 120 && count >= loaded_at + 90 {
            frame.started = Some(count);
        }
    } else {
        frame.loaded = None;
    }

    if let Some(frames) = frame.scene_frame() {
        frame.seconds = if frames == 0 {
            settings.start_time
        } else if settings.capture.is_some() {
            // Captures are frames of a 60 fps clip, however long each takes to render.
            frames as f32 / 60.0 + settings.start_time
        } else {
            frame.seconds + time.delta_secs()
        };
    }
}

/// Moves the camera, if a setting asks for it, so clips show how glare and ghosts follow a light.
pub fn move_camera(
    frame: Res<Frame>,
    settings: Res<Settings>,
    mut cameras: Query<&mut Transform, With<Camera3d>>,
) {
    let Some(t) = frame.scene_time() else {
        return;
    };
    for mut transform in &mut cameras {
        if let Some(pan) = settings.pan {
            transform.look_to(pan.direction(t), Vec3::Y);
        } else if let Some(drive) = settings.drive {
            *transform = drive.camera(t);
        } else if settings.animate {
            match settings.scene {
                Scene::Studio => *transform = studio::camera(&settings, t),
                Scene::Neon => *transform = neon::camera(&settings, t),
                Scene::Sun => *transform = sun::camera(&settings, t),
                // The point sources move instead, and the street has no move of its own.
                Scene::Points | Scene::Night => {}
            }
        }
    }
}

/// The direction `yaw` degrees clockwise from -Z and `pitch` degrees above the horizon. It isn't
/// normalized.
fn direction(yaw: f32, pitch: f32) -> Vec3 {
    let (sin, cos) = ops::sin_cos(yaw.to_radians());
    Vec3::new(sin, ops::tan(pitch.to_radians()), -cos)
}

impl Pan {
    /// Where the camera looks at `t` seconds. It turns at a steady rate, starting half a second
    /// in, while temporal antialiasing settles.
    fn direction(&self, t: f32) -> Vec3 {
        let s = ((t - 0.5) / self.seconds).clamp(0.0, 1.0);
        direction(self.from + (self.to - self.from) * s, self.pitch)
    }
}

impl Drive {
    /// The camera at `t` seconds.
    fn camera(&self, t: f32) -> Transform {
        Transform::from_xyz(-1.5, self.height, 6.0 - self.speed * t)
            .looking_to(direction(self.yaw, self.pitch), Vec3::Y)
    }
}
