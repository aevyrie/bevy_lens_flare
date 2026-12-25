//! Renders to an offscreen image, saves the frames in `LF_SHOTS` and exits.

use bevy::{
    app::{PluginGroupBuilder, ScheduleRunnerPlugin},
    camera::{Exposure, Hdr, RenderTarget, Viewport},
    core_pipeline::tonemapping::Tonemapping,
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use std::{
    fs, io,
    path::{Path, PathBuf},
    time::Duration,
};

use crate::{
    animation::Frame,
    glint,
    scenes::{Loading, SetupScene},
    settings::{CaptureSettings, Settings, Side},
};

/// Where the captures go.
const DIRECTORY: &str = "out";

/// How many frames after the last shot to wait for the captures to be saved.
const PATIENCE: u32 = 600;

pub fn plugin(app: &mut App) {
    app.add_systems(Startup, setup.after(SetupScene))
        .add_systems(
            Update,
            // After the camera has moved for the frame.
            (capture, exit).chain().after(glint::glint_camera),
        );
}

/// Changes Bevy's plugins to run without a window, at 60 fps or `uncapped`.
pub fn without_window(plugins: PluginGroupBuilder, uncapped: bool) -> PluginGroupBuilder {
    plugins
        .set(WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        })
        .disable::<WinitPlugin>()
        .add(ScheduleRunnerPlugin::run_loop(if uncapped {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(1.0 / 60.0)
        }))
}

/// The image rendered to, and how many captures of it are done.
#[derive(Resource)]
struct Captures {
    target: Handle<Image>,
    shots: CaptureSettings,
    saved: usize,
    failed: bool,
}

impl CaptureSettings {
    /// The file that a frame is saved to.
    fn path(&self, frame: u32) -> PathBuf {
        let extension = if self.hdr { "hdr16" } else { "png" };
        Path::new(DIRECTORY).join(format!("{}-f{frame:03}.{extension}", self.tag))
    }
}

/// Points the camera at an offscreen image, and removes earlier captures of the same names, so a
/// stale file can't count as this run's.
fn setup(
    mut commands: Commands,
    settings: Res<Settings>,
    mut images: ResMut<Assets<Image>>,
    camera: Single<(Entity, &Projection, &Tonemapping, &Exposure, &Transform), With<Camera3d>>,
) -> Result {
    let Some(shots) = settings.capture.clone() else {
        return Ok(());
    };
    fs::create_dir_all(DIRECTORY)?;
    for &frame in &shots.shots {
        match fs::remove_file(shots.path(frame)) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error.into()),
            _ => {}
        }
    }
    let format = if shots.hdr {
        TextureFormat::Rgba16Float
    } else {
        TextureFormat::Rgba8UnormSrgb
    };
    let target = images.add(Image::new_target_texture(
        shots.size.x,
        shots.size.y,
        format,
        None,
    ));
    let render_target = RenderTarget::Image(target.clone().into());
    let (camera, projection, tonemapping, exposure, transform) = *camera;
    commands.entity(camera).insert(render_target.clone());
    if let Some(side) = shots.split {
        let (this, other) = match side {
            Side::Left => (0, shots.size.x / 2),
            Side::Right => (shots.size.x / 2, 0),
        };
        let half = |x| Viewport {
            physical_position: UVec2::new(x, 0),
            physical_size: UVec2::new(shots.size.x / 2, shots.size.y),
            ..default()
        };
        commands.entity(camera).insert(Camera {
            viewport: Some(half(this)),
            ..default()
        });
        // The same camera without the lens flare.
        commands.spawn((
            Camera3d::default(),
            Camera {
                order: 1,
                viewport: Some(half(other)),
                ..default()
            },
            Hdr,
            Msaa::Off,
            projection.clone(),
            *tonemapping,
            *exposure,
            *transform,
            render_target,
        ));
    }
    commands.insert_resource(Captures {
        target,
        shots,
        saved: 0,
        failed: false,
    });
    Ok(())
}

/// Captures the frame, if it is one of the shots.
fn capture(mut commands: Commands, captures: Res<Captures>, frame: Res<Frame>) {
    let Some(frame) = frame.scene_frame() else {
        return;
    };
    if captures.shots.shots.binary_search(&frame).is_err() {
        return;
    }
    let path = captures.shots.path(frame);
    let mut screenshot = commands.spawn(Screenshot::image(captures.target.clone()));
    if captures.shots.hdr {
        screenshot.observe(
            move |captured: On<ScreenshotCaptured>, mut captures: ResMut<Captures>| {
                let result = save_half_floats(&captured.image, &path);
                captures.record(&path, result);
            },
        );
    } else {
        let mut save = save_to_disk(path.clone());
        screenshot.observe(
            move |captured: On<ScreenshotCaptured>, mut captures: ResMut<Captures>| {
                save(captured);
                // It logs its errors and returns none, but leaves no file, or an empty one.
                let result = match fs::metadata(&path) {
                    Ok(file) if file.len() == 0 => Err(io::ErrorKind::WriteZero.into()),
                    result => result.map(|_| ()),
                };
                captures.record(&path, result);
            },
        );
    }
}

impl Captures {
    fn record(&mut self, path: &Path, result: io::Result<()>) {
        match result {
            Ok(()) => self.saved += 1,
            Err(error) => {
                error!("can't save {}: {error}", path.display());
                self.failed = true;
            }
        }
    }
}

/// Writes the image's size as little-endian u32, then its rows of RGBA half floats.
fn save_half_floats(image: &Image, path: &Path) -> io::Result<()> {
    let data = image
        .data
        .as_deref()
        .ok_or_else(|| io::Error::other("the capture has no pixels"))?;
    let size = image.size();
    let mut bytes = Vec::with_capacity(8 + data.len());
    bytes.extend_from_slice(&size.x.to_le_bytes());
    bytes.extend_from_slice(&size.y.to_le_bytes());
    bytes.extend_from_slice(data);
    fs::write(path, bytes)
}

/// Exits once every shot is saved, or with an error once one can't be.
fn exit(
    captures: Res<Captures>,
    frame: Res<Frame>,
    asset_server: Res<AssetServer>,
    loading: Query<&WorldAssetRoot, With<Loading>>,
    mut exit: MessageWriter<AppExit>,
) {
    if captures.failed {
        exit.write(AppExit::error());
        return;
    }
    // Bevy logs why. The scene would never start.
    if loading.iter().any(|root| {
        asset_server
            .recursive_dependency_load_state(&root.0)
            .is_failed()
    }) {
        error!("the scene's model failed to load");
        exit.write(AppExit::error());
        return;
    }
    let shots = &captures.shots.shots;
    if captures.saved == shots.len() {
        exit.write(AppExit::Success);
        return;
    }
    let last = shots.last().copied().unwrap_or_default();
    if frame
        .scene_frame()
        .is_some_and(|frame| frame > last + PATIENCE)
    {
        error!(
            "only {} of {} captures were saved",
            captures.saved,
            shots.len()
        );
        exit.write(AppExit::error());
    }
}
