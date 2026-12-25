//! Evaluation scenes for the lens flare plugin, to look around in or to capture as images.
//!
//! By default it opens a window: drag with the left button to look, WASD to fly, Q E down and up,
//! Shift faster, scroll to change speed. In `studio`, `neon` and `points`, drag circles the
//! subject and scroll moves in and out. Every camera stays inside its scene.
//!
//! With `LF_HEADLESS` or `LF_SHOTS` it renders offscreen instead, saves frames as
//! `out/<tag>-fNNN.png` and exits, with an error if a frame could not be saved.
//!
//! `studio`, `neon` and `LF_SUNCAR` load models that are not in the repository. They are from
//! Sketchfab, all CC-BY 4.0, and go under `assets/scenes/`:
//!
//! - `free_1975_porsche_911_930_turbo.glb`: "FREE 1975 Porsche 911 (930) Turbo" by Lionsharp Studios
//! - `hw_4_cyberpunk_sci-fi_building.glb`: "HW 4 Cyberpunk Sci-fi Building" by Eh
//!
//! # Settings
//!
//! Settings are environment variables. On the web they are the page address's query parameters of
//! the same names, but `scene` for `LF_SCENE`, and the web build never captures. A flag is `1` or
//! `0`. An empty value counts as unset, but for `LF_SHOTS`, where it is an error. A bad value is an
//! error, or on the web, a warning. The web page's own controls override the settings they cover.
//!
//! ## Scene
//!
//! | Name | Meaning | Default |
//! |---|---|---|
//! | `LF_SCENE` | `points` (point sources on black, for measuring), `sun` (a low sun behind a colonnade), `night` (a street of lamps), `studio` (a car showroom) or `neon` (a building with neon signs) | `sun` |
//! | `LF_POINT_SCALE` | `points`: scales the sources' brightness | 1 |
//! | `LF_PILLARS` | `sun`: starts the camera low and close to the pillars; with `LF_ANIMATE`, it slides past them | 0 |
//! | `LF_SUNCAR` | `sun`: parks the showroom's car in the sun, and raises the sun | 0 |
//! | `LF_METALLIC` | `studio`, `LF_SUNCAR`: metallic paint on the car | 0 |
//! | `LF_LAMP=metres` | `studio`: the radius of the lamps' lenses | 0.07 |
//! | `LF_SOFTBOX=value` | `studio`: a bright panel behind the car, at this many times the room's luminance | none |
//! | `LF_SPARKLE` | `night`: the ground glints in single pixels, to test `Fireflies` | 0 |
//!
//! ## Camera
//!
//! | Name | Meaning | Default |
//! |---|---|---|
//! | `LF_FOV=degrees` | vertical field of view; a narrow window widens it | 40 |
//! | `LF_STOPS=n` | `sun`, `neon`, `studio`: exposes n stops brighter | 0 |
//! | `LF_TAA` | temporal antialiasing; always off in `points` | 1 |
//! | `LF_DOF=metres[,f-number]` | depth of field, focused at that distance | off, f/1 |
//! | `LF_MOTION_BLUR=shutter` | motion blur, with the shutter open for this share of a frame | off |
//! | `LF_MOTION_BLUR_SAMPLES=n` | motion blur's samples; fast motion needs more | 8 |
//! | `LF_MOTION_BLUR_BEVY` | uses Bevy's motion blur, as the web always does | 0 |
//! | `LF_CAM=x,y,z`, `LF_LOOK=x,y,z` | `neon`, `studio`: the camera's position and the point it looks at; `studio` needs both. With the mouse, the camera starts from there but looks at the scene's subject | the scene's |
//!
//! ## Camera moves
//!
//! A move of the camera replaces the mouse and keyboard controls. When several are set, `LF_GLINT`
//! comes first, then `LF_PAN`, `LF_DRIVE` and `LF_ANIMATE`.
//!
//! | Name | Meaning | Default |
//! |---|---|---|
//! | `LF_ANIMATE` | plays the scene's own camera move; `points` moves its sources instead, and `night` has none | 0 |
//! | `LF_T0=seconds` | starts the move this far in, to render a clip in pieces | 0 |
//! | `LF_PAN=from,to,seconds,pitch` | turns the camera between two yaws, in degrees | off |
//! | `LF_DRIVE=speed,yaw,pitch,height` | drives down a longer night street | off |
//! | `LF_GLINT=lamp,from,to,seconds[,cos[,slide]]` | `studio`, `LF_SUNCAR`: follows a light's reflection in the car: see `glint.rs` | off |
//! | `LF_SINK=metres,degrees` | sinks and tilts the camera over `LF_GLINT`'s slide | 0,0 |
//!
//! ## Lens flare
//!
//! | Name | Meaning | Default |
//! |---|---|---|
//! | `LF_OFF` | no lens flare | 0 |
//! | `LF_BLOOM` | Bevy's `Bloom::NATURAL` instead of the lens flare | 0 |
//! | `LF_EYE` | starts from `LensFlare::human_eye()` | 0 |
//! | `LF_GLARE` | `lens`, or `bloom` to start from `LensFlare::bevy_bloom()` | `lens` |
//! | `LF_INTENSITY` | `intensity` | the plugin's |
//! | `LF_HALO` | `halo` | the plugin's |
//! | `LF_STARBURST` | `starburst_size` | the plugin's |
//! | `LF_GHOSTS` | `ghost_intensity` | the plugin's |
//! | `LF_FNUMBER` | `f_number` | the plugin's |
//! | `LF_RES` | `resolution` | the plugin's |
//! | `LF_FIREFLY` | `off`, `clamp` or `bloom` | the plugin's |
//! | `LF_LENS` | `gauss`, `triplet`, `tessar`, `wide`, `tele` or `eye` | the plugin's |
//! | `LF_UNCOATED` | removes the lens's coating | 0 |
//! | `LF_APERTURE` | `pupil` or `reflector` | an iris |
//! | `LF_BLADES` | the iris's blades; fewer than 3 is round | the plugin's; 6 in `studio` |
//! | `LF_ROUNDNESS` | the blades' roundness | the plugin's |
//! | `LF_DUST` | dust on the front element, from 0 to 1 | the plugin's |
//! | `LF_MASK=path` | an aperture mask image under `assets/` | none |
//!
//! ## Capturing and running
//!
//! | Name | Meaning | Default |
//! |---|---|---|
//! | `LF_PLAY` | opens a window, as with nothing set; can't be combined with capturing | 0 |
//! | `LF_HEADLESS` | captures the frames in `LF_SHOTS`, without a window | 0 |
//! | `LF_SHOTS=frames` | captures these frames, without a window: a comma-separated list with ranges, as in `30,60-90` | 30 |
//! | `LF_TAG` | the start of the captures' file names | the scene's name |
//! | `LF_HDR` | captures the linear image before tonemapping, as `.hdr16`: width and height as little-endian u32, then rows of RGBA half floats | 0 |
//! | `LF_SIZE=WxH` | the captures' size | 1920x1080 |
//! | `LF_SPLIT` | `points`, capturing: splits the screen, with the lens flare on the left (`1`) or right (`2`) half only | off |
//! | `LF_UNCAPPED` | capturing: no 60 fps cap, under which the GPU lowers its clock and timings swing | 0 |
//! | `LF_TIMING` | logs the effect's GPU time every 120 frames; needs the `timing` feature | 0 |
//! | `LF_GPUQ_DEBUG` | prints the exchange with a `gpuq` daemon: see `gpu_queue.rs` | 0 |

mod animation;
mod camera;
#[cfg(not(target_arch = "wasm32"))]
mod capture;
mod controls;
mod glint;
#[cfg(not(target_arch = "wasm32"))]
mod gpu_queue;
mod scenes;
mod settings;
#[cfg(target_arch = "wasm32")]
mod web;

use bevy::{
    app::PluginGroupBuilder,
    prelude::*,
    render::{
        RenderPlugin,
        settings::{WgpuFeatures, WgpuSettings},
    },
};
use bevy_lens_flare::LensFlarePlugin;

use settings::Settings;

fn main() -> AppExit {
    let (settings, warnings) = Settings::read();
    // Offscreen runs take turns on a shared GPU, from before they first touch it to the end.
    #[cfg(not(target_arch = "wasm32"))]
    let queue = gpu_queue::GpuQueue::join(&settings);

    let mut app = App::new();
    app.add_plugins((default_plugins(&settings), LensFlarePlugin));
    // The logger is up now.
    for warning in warnings {
        warn!("{warning}");
    }
    #[cfg(not(target_arch = "wasm32"))]
    app.add_plugins(bevy_mb_reconstruction::ReconstructionMotionBlurPlugin::default());
    #[cfg(not(target_arch = "wasm32"))]
    let queue = queue.and_then(|queue| queue.add_to(&mut app));
    add_example(&mut app, settings);
    let exit = app.run();
    // Hands the slot back once the app, and its use of the GPU, is gone.
    #[cfg(not(target_arch = "wasm32"))]
    drop(queue);
    exit
}

/// Adds the example's own systems and resources.
fn add_example(app: &mut App, settings: Settings) {
    let capturing = settings.capture.is_some();
    app.insert_resource(settings)
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(GlobalAmbientLight::NONE)
        .add_plugins((
            camera::plugin,
            animation::plugin,
            glint::plugin,
            scenes::plugin,
        ));
    #[cfg(target_arch = "wasm32")]
    app.add_plugins(web::plugin);
    #[cfg(not(target_arch = "wasm32"))]
    if capturing {
        app.add_plugins(capture::plugin);
    }
    if !capturing {
        app.add_plugins(controls::plugin);
    }
}

/// Bevy's plugins, for a window, a web page or offscreen.
fn default_plugins(settings: &Settings) -> PluginGroupBuilder {
    let mut plugins = DefaultPlugins.build();
    if settings.timing {
        plugins = plugins.set(RenderPlugin {
            render_creation: WgpuSettings {
                features: WgpuFeatures::TIMESTAMP_QUERY,
                ..default()
            }
            .into(),
            ..default()
        });
    }
    #[cfg(target_arch = "wasm32")]
    return web::page(plugins);
    #[cfg(not(target_arch = "wasm32"))]
    match &settings.capture {
        Some(capture) => capture::without_window(plugins, capture.uncapped),
        None => plugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: format!("lens flare: {}", settings.scene.name()),
                resolution: bevy::window::WindowResolution::new(1600, 900),
                ..default()
            }),
            ..default()
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use settings::{CaptureSettings, Scene};

    /// The systems of every scene fit together: their order has no cycles, and no system asks for
    /// conflicting access. Nothing runs, so this needs no GPU.
    #[test]
    fn schedules_build() {
        let capture = CaptureSettings {
            uncapped: false,
            shots: vec![30],
            tag: "test".into(),
            hdr: false,
            size: UVec2::new(16, 9),
            split: None,
            gpuq_debug: false,
        };
        for scene in Scene::ALL {
            for capture in [None, Some(capture.clone())] {
                let mut app = App::new();
                let settings = Settings {
                    scene,
                    capture,
                    ..default()
                };
                add_example(&mut app, settings);
                let world = app.world_mut();
                world.schedule_scope(Startup, |world, schedule| {
                    schedule.initialize(world).unwrap();
                });
                world.schedule_scope(Update, |world, schedule| {
                    schedule.initialize(world).unwrap();
                });
            }
        }
    }
}
