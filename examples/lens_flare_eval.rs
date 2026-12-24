//! Evaluation scenes for the lens flare plugin.
//!
//! Scenes (`LF_SCENE`): `points` (HDR point sources on black, for measuring the convolution),
//! `sun` (a low sun through an earth atmosphere, behind pillars), `night` (a street of lamps),
//! `studio` (a Porsche 911 in a showroom, under a rig of visible spotlights; `LF_CAR=bmw` for a
//! BMW M3; `LF_ANIMATE=1` plays a
//! sequence of camera shots, some looking up into the lamps), `neon` (a neon-signed building at night).
//! `LF_ANIMATE=1` moves the point sources, or moves the camera.
//!
//! The downloaded scenes are under `assets/scenes/` (not in the repository), from Sketchfab, all
//! CC-BY 4.0: "FREE 1975 Porsche 911 (930) Turbo" by Lionsharp Studios, "[FREE] BMW M3 E30" by
//! Martin Trafas, "HW 4 Cyberpunk Sci-fi
//! Building" by Eh.
//!
//! - `LF_PLAY=1`: interactive, in a window: drag with the left button to look, WASD to fly, Q E
//!   down and up, Shift faster, scroll to change speed. In `studio`, `neon` and `points`, drag
//!   circles the subject and scroll moves in and out. Every camera stays inside its scene. The
//!   web build is always interactive,
//!   takes its scene from the page's `?scene=`, and takes its settings from the page's controls
//!   through [`set_controls`].
//! - Otherwise renders offscreen and saves `out/<tag>-fNNN.png` at the frames in `LF_SHOTS`
//!   (comma separated, ranges like `60-90`), then exits. `LF_TAG` names the files.
//! - `LF_HDR=1`: saves the linear image before tonemapping as raw half floats
//!   (`.hdr16`: width and height as little-endian u32, then RGBA f16 rows).
//! - `LF_POINT_SCALE`: scales the point sources' brightness.
//! - `LF_OFF=1`: no lens flare. `LF_BLOOM=1`: Bevy's `Bloom::NATURAL` instead.
//! - `LF_HEADLESS=1`: no window. `LF_UNCAPPED=1`: no 60 fps cap, for timing: at the cap the GPU
//!   idles between frames and lowers its clock, and the effect's times swing.
//! - `LF_INTENSITY`, `LF_BLADES`, `LF_GHOSTS` (ghost brightness), `LF_FNUMBER`, `LF_RES`,
//!   `LF_STARBURST`, `LF_HALO`, `LF_ROUNDNESS`, `LF_DUST`: settings.
//! - `LF_SIZE=WxH`: offscreen size, 1920x1080 by default. `LF_FOV`: vertical field of view in
//!   degrees, 40 by default.
//! - `LF_SPLIT=1|2`: split screen, with the lens flare on the left or the right camera only.
//! - `LF_DOF=metres,f-number`: depth of field, focused at that distance. `LF_MOTION_BLUR=shutter`:
//!   motion blur, with the shutter open for that share of a frame; `LF_MOTION_BLUR_BEVY=1` for
//!   Bevy's built-in filter. `LF_DRIVE=speed,yaw,pitch,height`: drives down the night street.
//! - `LF_LENS=triplet|tessar|wide|tele|eye`, `LF_UNCOATED=1`, `LF_APERTURE=pupil|reflector`,
//!   `LF_GLARE=bloom` (Bevy's bloom by FFT),
//!   `LF_FIREFLY=off|clamp|bloom` (firefly treatment),
//!   `LF_TAA=0` (no temporal antialiasing), `LF_METALLIC=1` (metallic red paint on the car),
//!   `LF_SUNCAR=1` (the showroom's
//!   car parked in the sun scene, where `LF_GLINT` follows the sun), `LF_STOPS=n` (the showroom or
//!   the sun scene exposed n stops brighter), `LF_GLINT=...` (the camera on a light's
//!   reflection in the car, see `glint_camera`), `LF_DOLLY=x,y,z` and `LF_SINK=metres,degrees`
//!   (its slide's direction, and sink and tilt),
//!   `LF_SPARKLE=1` (the night street's ground glints
//!   in single pixels, to test firefly suppression),
//!   `LF_EYE=1` (the human eye preset), `LF_MASK=path` (an aperture mask image under `assets/`).
//! - `LF_PAN=from,to,seconds,pitch`: turns the camera from one yaw to another (degrees), for
//!   clips of lights passing through the frame. `LF_T0=seconds` starts the animation that far in,
//!   so a long clip can be rendered in short pieces.
//! - `LF_TIMING=1`: log the GPU time of the lens flare's compute pass every 120 frames.

use bevy::{
    camera::{Exposure, RenderTarget},
    core_pipeline::tonemapping::Tonemapping,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    light::{
        Atmosphere, AtmosphereEnvironmentMapLight, SunDisk, atmosphere::ScatteringMedium,
        light_consts::lux,
    },
    pbr::AtmosphereSettings,
    post_process::bloom::Bloom,
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
    },
};
use bevy_lens_flare::{Aperture, Coating, Fireflies, LensDesign, LensFlare, LensFlarePlugin};

#[derive(Resource, Clone, Copy, PartialEq, Eq, Debug)]
enum Scene {
    Points,
    Sun,
    Night,
    Studio,
    Neon,
}

impl Scene {
    fn from_name(name: &str) -> Self {
        match name {
            "points" => Scene::Points,
            "night" => Scene::Night,
            "studio" => Scene::Studio,
            "neon" => Scene::Neon,

            _ => Scene::Sun,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Scene::Points => "points",
            Scene::Sun => "sun",
            Scene::Night => "night",
            Scene::Studio => "studio",
            Scene::Neon => "neon",
        }
    }
}

/// A setting: an environment variable, or on the web, the page address's query parameter of
/// the same name, as in `?scene=sun&LF_SUNCAR=1`.
fn setting(key: &str) -> Option<String> {
    #[cfg(target_arch = "wasm32")]
    return Some(query(key)).filter(|v| !v.is_empty());
    #[cfg(not(target_arch = "wasm32"))]
    std::env::var(key).ok()
}

fn env<T: std::str::FromStr>(key: &str) -> Option<T> {
    setting(key).and_then(|v| v.parse().ok())
}

fn flag(key: &str) -> bool {
    setting(key).is_some_and(|v| !v.is_empty() && v != "0")
}

/// The web page picks the scene with `?scene=<name>`; switching scenes reloads the page.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(inline_js = "
export function scene_query() { return new URLSearchParams(location.search).get('scene') || ''; }
export function query(key) { return new URLSearchParams(location.search).get(key) || ''; }
")]
extern "C" {
    fn scene_query() -> String;
    fn query(key: &str) -> String;
}

/// What the web page's controls ask for: see [`set_controls`].
#[derive(Clone, Copy)]
struct Controls {
    /// 0: lens flare, 1: Bevy's bloom, 2: neither, 3: Bevy's bloom's blur by FFT
    /// ([`LensFlare::bevy_bloom`]).
    mode: u32,
    intensity: f32,
    halo: f32,
    ghosts: f32,
    /// Fewer than 3 is a round aperture. 100 is the human pupil, 101 a reflecting telescope.
    blades: u32,
    f_number: f32,
    resolution: u32,
    /// 0 double-Gauss, 1 Cooke triplet, 2 Tessar, 3 24 mm wide angle, 4 180 mm telephoto,
    /// 5 human eye.
    lens: u32,
    /// Dust on the front element, from 0 (clean) to 1.
    dust: f32,
    /// Screen-space reflections, in the showroom: 0 off, 1 on.
    ssr: u32,
    /// 0 off, 1 clamp, 2 Bevy bloom's dimming: see [`Fireflies`].
    fireflies: u32,
    /// 1 for temporal antialiasing.
    taa: u32,
    /// 1 for metallic red paint on the showroom car.
    metallic: u32,
}

/// The page's latest controls, not yet applied.
static CONTROLS: std::sync::Mutex<Option<Controls>> = std::sync::Mutex::new(None);
/// The smoothed frame time, in milliseconds, for the page to show.
static FRAME_MS: std::sync::Mutex<f64> = std::sync::Mutex::new(0.0);

/// Whether the scene has loaded and is on screen, for the page's loading bar.
static SCENE_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Polled by the page until it's true.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn scene_ready() -> bool {
    SCENE_READY.load(std::sync::atomic::Ordering::Relaxed)
}

/// Called by the page whenever a control changes.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn set_controls(
    mode: u32,
    intensity: f32,
    halo: f32,
    ghosts: f32,
    blades: u32,
    f_number: f32,
    resolution: u32,
    lens: u32,
    dust: f32,
    ssr: u32,
    fireflies: u32,
    taa: u32,
    metallic: u32,
) {
    *CONTROLS.lock().unwrap() = Some(Controls {
        fireflies,
        taa,
        metallic,
        mode,
        intensity,
        halo,
        ghosts,
        blades,
        f_number,
        resolution,
        lens,
        dust,
        ssr,
    });
}

/// What the page's touch gestures ask of the camera. The page reads the touches, in CSS pixels:
/// [`Touches`] goes on reporting a still finger's last movement, and gives positions in device
/// pixels.
#[derive(Clone, Copy, Default)]
struct Gesture {
    /// How far a finger has dragged since the last frame, in CSS pixels.
    drag: Vec2,
    /// How far two fingers have spread since the last frame, as the log of the ratio.
    pinch: f32,
    /// The on-screen stick, from -1 to 1: right, and forward. It stays until changed.
    stick: Vec2,
}

static GESTURE: std::sync::Mutex<Gesture> = std::sync::Mutex::new(Gesture {
    drag: Vec2::ZERO,
    pinch: 0.0,
    stick: Vec2::ZERO,
});

impl Gesture {
    /// The gesture since the last frame.
    fn take() -> Self {
        let mut gesture = GESTURE.lock().unwrap();
        let taken = *gesture;
        gesture.drag = Vec2::ZERO;
        gesture.pinch = 0.0;
        taken
    }
}

/// Called by the page as fingers move on the view: see [`Gesture`].
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn touch_view(drag_x: f32, drag_y: f32, pinch: f32) {
    let mut gesture = GESTURE.lock().unwrap();
    gesture.drag += Vec2::new(drag_x, drag_y);
    gesture.pinch += pinch;
}

/// Called by the page as its stick moves: see [`Gesture::stick`].
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn touch_stick(right: f32, forward: f32) {
    GESTURE.lock().unwrap().stick = Vec2::new(right, forward).clamp_length_max(1.0);
}

/// Polled by the page.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn frame_ms() -> f64 {
    *FRAME_MS.lock().unwrap()
}

fn main() {
    #[cfg(target_arch = "wasm32")]
    let scene_name = scene_query();
    #[cfg(not(target_arch = "wasm32"))]
    let scene_name = std::env::var("LF_SCENE").unwrap_or_default();
    let scene = Scene::from_name(&scene_name);
    // The web build is always interactive.
    let web = cfg!(target_arch = "wasm32");
    let play = web || flag("LF_PLAY");
    let headless = !web && flag("LF_HEADLESS");
    let mut plugins = DefaultPlugins.build();
    if headless {
        plugins = plugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: bevy::window::ExitCondition::DontExit,
                ..default()
            })
            .disable::<bevy::winit::WinitPlugin>()
            .add(bevy::app::ScheduleRunnerPlugin::run_loop(
                if flag("LF_UNCAPPED") {
                    std::time::Duration::ZERO
                } else {
                    std::time::Duration::from_secs_f64(1.0 / 60.0)
                },
            ));
    } else if web {
        plugins = plugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    canvas: Some("#bevy".into()),
                    fit_canvas_to_parent: true,
                    // Logical pixels are the canvas's own, one per device pixel. The page
                    // lays the canvas out smaller, for one per CSS pixel, unless asked for all.
                    resolution: bevy::window::WindowResolution::default()
                        .with_scale_factor_override(1.0),
                    prevent_default_event_handling: true,
                    ..default()
                }),
                ..default()
            })
            .set(AssetPlugin {
                meta_check: bevy::asset::AssetMetaCheck::Never,
                ..default()
            });
    } else {
        plugins = plugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: format!("lens flare: {}", scene.name()),
                resolution: bevy::window::WindowResolution::new(1600, 900),
                ..default()
            }),
            ..default()
        });
    }
    if flag("LF_TIMING") {
        plugins = plugins.set(bevy::render::RenderPlugin {
            render_creation: bevy::render::settings::WgpuSettings {
                features: bevy::render::settings::WgpuFeatures::TIMESTAMP_QUERY,
                ..default()
            }
            .into(),
            ..default()
        });
    }
    // Offscreen runs take turns on a shared GPU, if this machine queues it (see `gpu_queue`).
    #[cfg(not(target_arch = "wasm32"))]
    if headless {
        gpu_queue::acquire();
    }
    let mut app = App::new();
    app.add_plugins((
        plugins,
        // Natively, read the shader from the source tree, so shader edits need only a restart.
        LensFlarePlugin {
            shader_path: (!web).then(|| "lens_flare.wesl".into()),
        },
    ));
    #[cfg(not(target_arch = "wasm32"))]
    app.add_plugins(bevy_mb_reconstruction::ReconstructionMotionBlurPlugin::default());
    app.insert_resource(scene)
        // The showroom shades deferred, for its screen-space reflections.
        .insert_resource(if scene == Scene::Studio {
            bevy::pbr::DefaultOpaqueRendererMethod::deferred()
        } else {
            bevy::pbr::DefaultOpaqueRendererMethod::forward()
        })
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(GlobalAmbientLight::NONE)
        .insert_resource(CarPaint {
            metallic: flag("LF_METALLIC"),
            handle: None,
        })
        .insert_resource(Frame::default())
        .add_systems(Startup, (setup_camera, setup_scene).chain())
        .add_systems(
            Update,
            (
                count_frames,
                // The glint camera, when set, overrides the scene's own camera move.
                (animate, glint_camera).chain(),
                scale_emissive,
                polish_car,
            ),
        );
    if play {
        app.add_plugins(bevy::diagnostic::FrameTimeDiagnosticsPlugin::default())
            .add_systems(
                Update,
                (apply_controls, report_frame_time, fit_width, fly, orbit),
            );
    } else {
        app.add_systems(Update, capture);
        #[cfg(not(target_arch = "wasm32"))]
        app.add_systems(First, gpu_queue::take_turns);
    }
    app.run();
    #[cfg(not(target_arch = "wasm32"))]
    gpu_queue::release();
}

/// Turns on a shared GPU, through the machine's `gpuq` daemon if one answers on
/// `GPUQ_ADDR` (127.0.0.1:47474 by default): the GPU is lent in slots of at most 15 s, and a
/// program still using it at the end of its slot is killed. A run takes a slot before it
/// touches the GPU, and between frames, when the slot is nearly over, waits for the GPU to
/// finish, gives the slot back and queues for the next one. Timed runs (`LF_TIMING`) take
/// exclusive slots, others shared ones. Without a daemon, nothing changes.
#[cfg(not(target_arch = "wasm32"))]
mod gpu_queue {
    use bevy::prelude::*;
    use bevy::render::renderer::RenderDevice;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    /// Time left in a slot at which a run hands it back: a few slow frames, and the GPU
    /// finishing.
    const MARGIN: Duration = Duration::from_millis(3000);

    struct Slot {
        token: String,
        /// The request's stream: the slot is held while it is open.
        _stream: BufReader<TcpStream>,
        start: Instant,
        length: Duration,
    }

    static SLOT: Mutex<Option<Slot>> = Mutex::new(None);
    /// Whether a daemon answered: if not, the run goes on unqueued.
    static QUEUED: Mutex<bool> = Mutex::new(false);

    fn addr() -> String {
        std::env::var("GPUQ_ADDR").unwrap_or_else(|_| "127.0.0.1:47474".into())
    }

    fn post(path: &str) -> std::io::Result<(u32, String)> {
        let mut stream = TcpStream::connect(addr())?;
        write!(
            stream,
            "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            addr()
        )?;
        let mut response = String::new();
        stream.read_to_string(&mut response)?;
        let code = response
            .split(' ')
            .nth(1)
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        Ok((code, response))
    }

    fn field<'a>(json: &'a str, key: &str) -> Option<&'a str> {
        let rest = &json[json.find(&format!("\"{key}\":"))? + key.len() + 3..];
        let rest = rest.trim_start().trim_start_matches('"');
        let end = rest.find(['"', ',', '}']).unwrap_or(rest.len());
        Some(&rest[..end])
    }

    fn request() -> std::io::Result<Option<Slot>> {
        let exclusive = std::env::var("LF_TIMING").is_ok();
        let label = std::env::var("LF_TAG").unwrap_or_else(|_| "lens flare".into());
        let label =
            format!("lens flare {label}").replace(|c: char| !c.is_ascii_alphanumeric(), "+");
        let mut stream = TcpStream::connect(addr())?;
        write!(
            stream,
            "POST /request?pid={}&label={label}&exclusive={} HTTP/1.1\r\nHost: {}\r\nContent-Length: 0\r\n\r\n",
            std::process::id(),
            exclusive as u8,
            addr()
        )?;
        let mut reader = BufReader::new(stream);
        let mut event = String::new();
        let mut line = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                return Ok(None);
            }
            // The daemon answered but refused: never run unqueued then.
            if line.starts_with("HTTP/") && !line.contains(" 200 ") {
                panic!("gpuq refused the request: {}", line.trim());
            }
            let line = line.trim();
            if std::env::var("LF_GPUQ_DEBUG").is_ok() {
                eprintln!("gpuq< {line}");
            }
            if let Some(name) = line.strip_prefix("event:") {
                event = name.trim().to_string();
            } else if let Some(data) = line.strip_prefix("data:") {
                match event.as_str() {
                    "grant" => {
                        let token = field(data, "token").unwrap_or_default().to_string();
                        let (code, body) = post(&format!("/ack?token={token}"))?;
                        if code != 200 {
                            if std::env::var("LF_GPUQ_DEBUG").is_ok() {
                                eprintln!("gpuq ack {code}: {body}");
                            }
                            return Ok(None);
                        }
                        let ms = body
                            .rsplit_once("\r\n\r\n")
                            .and_then(|(_, b)| field(b, "slot_ms")?.parse().ok())
                            .unwrap_or(15_000);
                        return Ok(Some(Slot {
                            token,
                            _stream: reader,
                            start: Instant::now(),
                            length: Duration::from_millis(ms),
                        }));
                    }
                    "missed" => return Ok(None),
                    _ => {}
                }
            }
        }
    }

    /// Waits for a slot. Inside `gpuq run`, the enclosing slot is this run's: nothing to do.
    pub fn acquire() {
        if std::env::var("GPUQ_SLOT_DEADLINE").is_ok() {
            return;
        }
        for _ in 0..20 {
            match request() {
                Ok(Some(slot)) => {
                    *SLOT.lock().unwrap() = Some(slot);
                    *QUEUED.lock().unwrap() = true;
                    return;
                }
                // A grant acknowledged too late: queue again.
                Ok(None) => continue,
                // No daemon: run unqueued.
                Err(_) => return,
            }
        }
        panic!("gpuq: no slot after 20 attempts");
    }

    pub fn release() {
        if let Some(slot) = SLOT.lock().unwrap().take() {
            let _ = post(&format!("/done?token={}", slot.token));
        }
    }

    /// Between frames: near the end of the slot, lets the GPU finish, hands the slot back
    /// and waits for the next one.
    pub fn take_turns(device: Option<Res<RenderDevice>>, frame: Res<super::Frame>) {
        if !*QUEUED.lock().unwrap() {
            return;
        }
        // Loading (shader compiles, kernels) has frames that take seconds. Once it's done,
        // start the scene's frames on a fresh slot, so none of those lands at a slot's end.
        static LOADED: Mutex<bool> = Mutex::new(false);
        let fresh =
            frame.started.is_some() && !std::mem::replace(&mut *LOADED.lock().unwrap(), true);
        let left = SLOT.lock().unwrap().as_ref().map_or(Duration::ZERO, |s| {
            s.length.saturating_sub(s.start.elapsed())
        });
        let debug = std::env::var("LF_GPUQ_DEBUG").is_ok();
        if debug {
            eprintln!("gpuq frame, {:.2} s left", left.as_secs_f32());
        }
        if left > MARGIN && !fresh {
            return;
        }
        if debug {
            eprintln!("gpuq handing back");
        }
        // The render thread may still be drawing the last frame: let it submit, then wait
        // for the GPU.
        std::thread::sleep(Duration::from_millis(100));
        if let Some(device) = device {
            let _ = device.poll(bevy::render::render_resource::PollType::wait_indefinitely());
        }
        release();
        acquire();
    }
}

/// Frames since every asset loaded and pipelines compiled.
#[derive(Resource, Default)]
struct Frame {
    count: u32,
    loaded: Option<u32>,
    started: Option<u32>,
}

impl Frame {
    fn scene_frame(&self) -> Option<u32> {
        self.started.map(|s| self.count - s)
    }
}

fn count_frames(
    mut frame: ResMut<Frame>,
    asset_server: Res<AssetServer>,
    loading: Query<&WorldAssetRoot, With<Loading>>,
) {
    frame.count += 1;
    let loaded = loading
        .iter()
        .all(|root| asset_server.is_loaded_with_dependencies(&root.0));
    if !loaded {
        frame.loaded = None;
        return;
    }
    let count = frame.count;
    let loaded_at = *frame.loaded.get_or_insert(count);
    // The first frames with the scene compile its pipelines.
    if count >= loaded_at + 10 {
        SCENE_READY.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // Pipelines compile in the render world, so give them a fixed number of frames after the
    // assets load.
    if frame.started.is_none() && frame.count >= 120 && frame.count >= loaded_at + 90 {
        frame.started = Some(frame.count);
    }
}

/// Marks a scene whose frames don't count until it has loaded.
#[derive(Component)]
struct Loading;

/// The plugin's defaults, but for the showroom's six aperture blades, whose six-point stars suit
/// the lamps. Then any settings from the environment.
fn lens_flare_from_env(scene: Scene) -> LensFlare {
    let mut flare = LensFlare::default();
    if scene == Scene::Studio {
        flare.aperture.blades = 6;
    }
    // `LF_GLARE=bloom`: Bevy's bloom by FFT, before the settings below.
    if std::env::var("LF_GLARE").as_deref() == Ok("bloom") {
        flare = LensFlare::bevy_bloom();
    }
    // `LF_FIREFLY=off|clamp|bloom`: how to treat fireflies.
    if let Ok(v) = std::env::var("LF_FIREFLY") {
        flare.fireflies = match v.as_str() {
            "clamp" => Fireflies::Clamp,
            "bloom" => Fireflies::Bloom,
            _ => Fireflies::Off,
        };
    }
    // `LF_EYE=1`: the human eye's preset, before the settings below.
    if flag("LF_EYE") {
        flare = LensFlare {
            resolution: flare.resolution,
            ..LensFlare::human_eye()
        };
    }
    if let Ok(name) = std::env::var("LF_APERTURE") {
        flare.aperture = match name.as_str() {
            "pupil" => Aperture::human_pupil(),
            "reflector" => Aperture::reflector(),
            _ => flare.aperture,
        };
    }
    if let Ok(name) = std::env::var("LF_LENS") {
        flare.lens = match name.as_str() {
            "triplet" => LensDesign::cooke_triplet(),
            "tessar" => LensDesign::tessar(),
            "wide" => LensDesign::wide_angle_24mm(),
            "tele" => LensDesign::telephoto_180mm(),
            "eye" => LensDesign::human_eye(),
            _ => LensDesign::double_gauss(),
        };
    }
    if flag("LF_UNCOATED") {
        flare.lens.coating = Coating::None;
    }
    if let Some(v) = env("LF_INTENSITY") {
        flare.intensity = v;
    }
    if let Some(v) = env("LF_BLADES") {
        flare.aperture.blades = v;
    }
    if let Some(v) = env("LF_ROUNDNESS") {
        flare.aperture.roundness = v;
    }
    if let Some(v) = env("LF_DUST") {
        flare.aperture = flare.aperture.clone().with_dust(v);
    }
    if let Some(v) = env("LF_GHOSTS") {
        flare.ghost_intensity = v;
    }
    if let Some(v) = env("LF_FNUMBER") {
        flare.f_number = v;
    }
    if let Some(v) = env("LF_RES") {
        flare.resolution = v;
    }
    if let Some(v) = env("LF_STARBURST") {
        flare.starburst_size = v;
    }
    if let Some(v) = env("LF_HALO") {
        flare.halo = v;
    }
    flare
}

/// The offscreen image and the frames to save.
#[derive(Resource)]
struct Offscreen(Handle<Image>, Vec<u32>);

fn shot_list() -> Vec<u32> {
    let mut shots = Vec::new();
    for part in std::env::var("LF_SHOTS")
        .unwrap_or_else(|_| "30".into())
        .split(',')
    {
        if let Some((a, b)) = part.trim().split_once('-') {
            if let (Ok(a), Ok(b)) = (a.parse::<u32>(), b.parse::<u32>()) {
                shots.extend(a..=b);
            }
        } else if let Ok(f) = part.trim().parse() {
            shots.push(f);
        }
    }
    shots
}

fn setup_camera(
    mut commands: Commands,
    scene: Res<Scene>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
) {
    let hdr = flag("LF_HDR");
    let mut camera = commands.spawn((
        Camera3d::default(),
        if hdr {
            Tonemapping::None
        } else {
            Tonemapping::AcesFitted
        },
        Projection::Perspective(PerspectiveProjection {
            fov: std::env::var("LF_FOV")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(40.0)
                .to_radians(),
            ..default()
        }),
        Msaa::Off,
    ));
    // Temporal antialiasing, which smooths the sparkle of thin chrome and highlights. The point sources
    // are measured, so they are left exact.
    // `LF_TAA=0` leaves it off.
    if *scene != Scene::Points && std::env::var("LF_TAA").as_deref() != Ok("0") {
        camera.insert(bevy::anti_alias::taa::TemporalAntiAliasing::default());
    }
    // `LF_DOF=metres,f-number`: depth of field, focused at that distance.
    if let Ok(v) = std::env::var("LF_DOF") {
        use bevy::post_process::dof::{DepthOfField, DepthOfFieldMode};
        let mut v = v.split(',').filter_map(|v| v.trim().parse::<f32>().ok());
        camera.insert(DepthOfField {
            mode: DepthOfFieldMode::Bokeh,
            focal_distance: v.next().unwrap_or(10.0),
            aperture_f_stops: v.next().unwrap_or(1.0),
            // Bevy leaves an infinitely far sky sharp.
            max_depth: 1000.0,
            ..default()
        });
    }
    // `LF_MOTION_BLUR=shutter`: motion blur, with the shutter open for that share of a frame.
    // `LF_MOTION_BLUR_SAMPLES`: 8 by default; fast motion needs more, or it shows separate copies.
    if let Some(shutter_angle) = env::<f32>("LF_MOTION_BLUR") {
        let samples = env("LF_MOTION_BLUR_SAMPLES").unwrap_or(8);
        #[cfg(not(target_arch = "wasm32"))]
        if !flag("LF_MOTION_BLUR_BEVY") {
            camera.insert(bevy_mb_reconstruction::ReconstructionMotionBlur {
                shutter_angle,
                samples,
                // Long enough for lamps passing close by.
                max_blur: 0.15,
                half_resolution: false,
                ..default()
            });
        }
        if cfg!(target_arch = "wasm32") || flag("LF_MOTION_BLUR_BEVY") {
            camera.insert(bevy::post_process::motion_blur::MotionBlur {
                shutter_angle,
                samples,
            });
        }
    }
    if flag("LF_BLOOM") {
        camera.insert(Bloom::NATURAL);
    } else if !flag("LF_OFF") {
        let mut flare = lens_flare_from_env(*scene);
        // `LF_MASK=path`: an image under `assets/` as the aperture's mask.
        if let Ok(path) = std::env::var("LF_MASK") {
            flare.aperture.mask = Some(asset_server.load(path));
        }
        camera.insert(flare);
    }
    match *scene {
        Scene::Points => {
            camera.insert((Transform::from_xyz(0.0, 0.0, 10.0), Exposure { ev100: 9.7 }));
        }
        Scene::Sun => {
            camera.insert((
                sun_camera(0.0),
                Exposure {
                    ev100: 14.0 - env::<f32>("LF_STOPS").unwrap_or(0.0),
                },
                AtmosphereSettings::default(),
                AtmosphereEnvironmentMapLight::default(),
            ));
        }
        Scene::Neon => {
            let model = model_scene(*scene);
            camera.insert((
                model_camera(&model, 0.0),
                Exposure {
                    ev100: model.ev100 - env::<f32>("LF_STOPS").unwrap_or(0.0),
                },
            ));
        }
        Scene::Studio => {
            let (diffuse, specular) = studio_environment();
            let environment = EnvironmentMapLight {
                diffuse_map: images.add(diffuse),
                specular_map: images.add(specular),
                intensity: STUDIO_RADIANCE,
                ..default()
            };
            camera.insert((
                studio_camera(0.0),
                // Dark enough that the red paint, under the room and the spotlights, isn't lit
                // so bright that the tonemapper bleaches it toward pink.
                // `LF_STOPS=n` opens it up n stops, as for a shot exposed for a glint.
                Exposure {
                    ev100: 14.9 - env::<f32>("LF_STOPS").unwrap_or(0.0),
                },
                environment,
                // Sharpens the spotlights' shadows where the tyres meet the floor.
                bevy::pbr::ContactShadows::default(),
                // Shaded deferred whether or not the screen-space reflections are on.
                bevy::core_pipeline::prepass::DepthPrepass,
                bevy::core_pipeline::prepass::DeferredPrepass,
                // Shadows' detail is chosen around this camera, which renders offscreen when
                // headless.
                bevy::camera::ShadowLodOrigin,
                // Darkens the room's light where the car meets the floor and in its creases. Its
                // radius in metres: about the gap under the car.
                bevy::pbr::ScreenSpaceAmbientOcclusion {
                    radius: 0.5,
                    ..default()
                },
            ));
            // On the web they start off: the page turns them on.
            if !cfg!(target_arch = "wasm32") {
                camera.insert(studio_reflections());
            }
        }
        Scene::Night => {
            camera.insert((
                Transform::from_xyz(-1.5, 1.6, 6.0)
                    .looking_to(Vec3::new(0.15, -0.02, -1.0), Vec3::Y),
                Exposure { ev100: 5.0 },
            ));
        }
    }
    // Interactive (and always on the web): render to the window, with a camera that can't leave
    // the scene.
    if cfg!(target_arch = "wasm32") || flag("LF_PLAY") {
        if let Some(limits) = orbit_limits(*scene) {
            camera.insert(Orbit { limits, view: None });
        } else {
            camera.insert(Fly::new(fly_bounds(*scene)));
        }
        return;
    }
    let (w, h) = std::env::var("LF_SIZE")
        .ok()
        .and_then(|s| {
            let (w, h) = s.split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?))
        })
        .unwrap_or((1920u32, 1080u32));
    let format = if hdr {
        TextureFormat::Rgba16Float
    } else {
        TextureFormat::Rgba8UnormSrgb
    };
    let target = images.add(Image::new_target_texture(w, h, format, None));
    // Remove earlier captures, so a stale file can't count as this run's.
    let tag = std::env::var("LF_TAG").unwrap_or_else(|_| scene.name().into());
    let ext = if hdr { "hdr16" } else { "png" };
    for f in shot_list() {
        let _ = std::fs::remove_file(format!("out/{tag}-f{f:03}.{ext}"));
    }
    camera.insert(RenderTarget::Image(target.clone().into()));
    // `LF_SPLIT=1`: split screen. This camera takes the left half, and a second one without the
    // lens flare the right. `LF_SPLIT=2` swaps them.
    if let Some(side) = env::<u32>("LF_SPLIT") {
        let (this, other) = if side == 2 { (w / 2, 0) } else { (0, w / 2) };
        let half = |x| bevy::camera::Viewport {
            physical_position: UVec2::new(x, 0),
            physical_size: UVec2::new(w / 2, h),
            ..default()
        };
        camera.insert(Camera {
            viewport: Some(half(this)),
            ..default()
        });
        commands.spawn((
            Camera3d::default(),
            Camera {
                order: 1,
                viewport: Some(half(other)),
                ..default()
            },
            bevy::camera::Hdr,
            Tonemapping::AcesFitted,
            Msaa::Off,
            Exposure { ev100: 9.7 },
            Transform::from_xyz(0.0, 0.0, 10.0),
            RenderTarget::Image(target.clone().into()),
        ));
    }
    commands.insert_resource(Offscreen(target, shot_list()));
}

/// A smooth fly camera: looking and moving ease toward the input rather than snapping. It stays
/// inside a box.
#[derive(Component)]
struct Fly {
    /// The view's yaw and pitch, and the yaw and pitch it eases toward, in radians; `None` until
    /// read from the transform.
    look: Option<(Vec2, Vec2)>,
    velocity: Vec3,
    /// Metres per second at walking pace.
    speed: f32,
    /// The least and greatest position.
    bounds: (Vec3, Vec3),
}

impl Fly {
    fn new(bounds: (Vec3, Vec3)) -> Self {
        Self {
            look: None,
            velocity: Vec3::ZERO,
            speed: 3.0,
            bounds,
        }
    }
}

/// The box a flying camera stays in.
fn fly_bounds(scene: Scene) -> (Vec3, Vec3) {
    match scene {
        // Between the rows of posts, under the lamps, and short of the oncoming headlights.
        Scene::Night => (Vec3::new(-3.2, 0.3, -19.0), Vec3::new(3.2, 3.8, 8.0)),
        // In front of the pillars, as far to the sides as they reach; with the car, around it.
        _ => {
            let right = if flag("LF_SUNCAR") { 30.0 } else { 14.0 };
            (Vec3::new(-9.0, 0.3, -10.8), Vec3::new(right, 5.5, 14.0))
        }
    }
}

fn fly(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    mut cameras: Query<(&mut Transform, &mut Fly)>,
) {
    let dt = time.delta_secs();
    for (mut transform, mut fly) in &mut cameras {
        let (mut current, mut target) = fly.look.unwrap_or_else(|| {
            let (yaw, pitch, _) = transform.rotation.to_euler(EulerRot::YXZ);
            (Vec2::new(yaw, pitch), Vec2::new(yaw, pitch))
        });
        if buttons.pressed(MouseButton::Left) {
            target -= motion.delta * 0.003;
        }
        let gesture = Gesture::take();
        target -= gesture.drag * 0.005;
        target.y = target.y.clamp(-1.5, 1.5);
        // Ease toward the target: most of the way in about a tenth of a second.
        current = current.lerp(target, 1.0 - (-dt * 18.0).exp());
        fly.look = Some((current, target));
        transform.rotation = Quat::from_euler(EulerRot::YXZ, current.x, current.y, 0.0);

        fly.speed = (fly.speed * (scroll.delta.y * 0.1).exp()).clamp(0.1, 100.0);
        let mut input = Vec3::ZERO;
        for (key, dir) in [
            (KeyCode::KeyW, Vec3::NEG_Z),
            (KeyCode::KeyS, Vec3::Z),
            (KeyCode::KeyA, Vec3::NEG_X),
            (KeyCode::KeyD, Vec3::X),
        ] {
            if keys.pressed(key) {
                input += dir;
            }
        }
        let input = input.normalize_or_zero() + Vec3::new(gesture.stick.x, 0.0, -gesture.stick.y);
        let mut wanted = transform.rotation * input.clamp_length_max(1.0);
        for (key, dir) in [(KeyCode::KeyE, Vec3::Y), (KeyCode::KeyQ, Vec3::NEG_Y)] {
            if keys.pressed(key) {
                wanted += dir;
            }
        }
        let fast = if keys.pressed(KeyCode::ShiftLeft) {
            4.0
        } else {
            1.0
        };
        let wanted = wanted * fly.speed * fast;
        let accelerate = 1.0 - (-dt * 6.0).exp();
        fly.velocity = fly.velocity.lerp(wanted, accelerate);
        // At the edge of the box it stops, or slides along it.
        let wanted = transform.translation + fly.velocity * dt;
        let inside = wanted.clamp(fly.bounds.0, fly.bounds.1);
        for axis in 0..3 {
            if inside[axis] != wanted[axis] {
                fly.velocity[axis] = 0.0;
            }
        }
        transform.translation = inside;
    }
}

/// A camera that circles a point: drag to turn, scroll to move in and out, within limits that
/// keep it in the scene and out of its objects.
#[derive(Component)]
struct Orbit {
    limits: OrbitLimits,
    /// Yaw, pitch and distance, and the values they ease toward; `None` until read from the
    /// transform.
    view: Option<(Vec3, Vec3)>,
}

#[derive(Clone, Copy)]
struct OrbitLimits {
    /// The point the camera circles and looks at.
    target: Vec3,
    /// The box the camera stays in.
    bounds: (Vec3, Vec3),
    /// The least and greatest distance from the target. The box may allow less.
    distance: (f32, f32),
    /// The furthest yaw to either side of straight ahead (+Z), in radians.
    yaw: f32,
    /// The least and greatest pitch, in radians. Positive is above the target.
    pitch: (f32, f32),
}

/// How the camera circles the scene, for the scenes that have one thing to look at.
fn orbit_limits(scene: Scene) -> Option<OrbitLimits> {
    match scene {
        // The car, from inside the room: clear of the walls, the floor and the lamps overhead,
        // from a little below the car's middle, looking up past it, to well above it.
        Scene::Studio => Some(OrbitLimits {
            target: Vec3::new(0.0, 0.7, 0.0),
            bounds: (
                Vec3::new(-ROOM_HALF.x + 0.3, 0.25, -ROOM_HALF.y + 0.3),
                Vec3::new(ROOM_HALF.x - 0.3, 2.8, ROOM_HALF.y - 0.3),
            ),
            distance: (3.2, f32::MAX),
            yaw: f32::INFINITY,
            pitch: (-0.3, 1.2),
        }),
        // The middle of a row of five buildings, from the front: the row's neighbours are close
        // on both sides, and there is no ground.
        Scene::Neon => Some(OrbitLimits {
            target: Vec3::new(0.0, 4.5, 0.3),
            bounds: (Vec3::new(-16.0, 1.3, -1.0), Vec3::new(16.0, 9.5, 18.0)),
            distance: (7.5, 18.0),
            yaw: 0.8,
            pitch: (-0.35, 0.6),
        }),
        // The sources, from in front: the grey card has no back.
        Scene::Points => Some(OrbitLimits {
            target: Vec3::ZERO,
            bounds: (Vec3::splat(-20.0), Vec3::splat(20.0)),
            distance: (4.5, 18.0),
            yaw: 1.2,
            pitch: (-0.9, 0.9),
        }),
        Scene::Sun | Scene::Night => None,
    }
}

impl OrbitLimits {
    /// The direction from the target to the camera.
    fn direction(view: Vec3) -> Vec3 {
        Quat::from_euler(EulerRot::YXZ, view.x, -view.y, 0.0) * Vec3::Z
    }

    /// The view (yaw, pitch, distance) nearest to `view` within the limits. The bottom of the
    /// box doesn't shorten the distance: the camera slides along it instead (see
    /// [`Self::position`]), so it can sit low and far back, looking up.
    fn clamp(&self, view: Vec3) -> Vec3 {
        let yaw = view.x.clamp(-self.yaw, self.yaw);
        let pitch = view.y.clamp(self.pitch.0, self.pitch.1);
        let direction = Self::direction(Vec3::new(yaw, pitch, 0.0));
        let mut reach = self.distance.1;
        for axis in 0..3 {
            let d = direction[axis];
            if d > 1e-4 {
                reach = reach.min((self.bounds.1[axis] - self.target[axis]) / d);
            } else if d < -1e-4 && axis != 1 {
                reach = reach.min((self.bounds.0[axis] - self.target[axis]) / d);
            }
        }
        let distance = view.z.clamp(self.distance.0.min(reach), reach);
        Vec3::new(yaw, pitch, distance)
    }

    /// Where the camera is, for a view within the limits.
    fn position(&self, view: Vec3) -> Vec3 {
        let mut position = self.target + Self::direction(view) * view.z;
        position.y = position.y.max(self.bounds.0.y);
        position
    }
}

fn orbit(
    time: Res<Time>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    mut cameras: Query<(&mut Transform, &mut Orbit)>,
) {
    let dt = time.delta_secs();
    for (mut transform, mut orbit) in &mut cameras {
        let limits = orbit.limits;
        let (mut current, mut target) = orbit.view.unwrap_or_else(|| {
            let offset = transform.translation - limits.target;
            let direction = offset.normalize_or(Vec3::Z);
            let view = limits.clamp(Vec3::new(
                direction.x.atan2(direction.z),
                direction.y.asin(),
                offset.length(),
            ));
            (view, view)
        });
        if buttons.pressed(MouseButton::Left) {
            target.x -= motion.delta.x * 0.005;
            target.y += motion.delta.y * 0.004;
        }
        let gesture = Gesture::take();
        target.x -= gesture.drag.x * 0.008;
        target.y += gesture.drag.y * 0.006;
        target.z *= (-scroll.delta.y * 0.1 - gesture.pinch).exp();
        target = limits.clamp(target);
        // Ease toward the target: most of the way in about a tenth of a second.
        current = limits.clamp(current.lerp(target, 1.0 - (-dt * 18.0).exp()));
        orbit.view = Some((current, target));
        *transform = Transform::from_translation(limits.position(current))
            .looking_at(limits.target, Vec3::Y);
    }
}

/// Marks lights that move, with their phase.
#[derive(Component)]
struct Swing(f32);

/// A tiling normal map with a random tilt, up to about 25 degrees, in each of its 512 x 512
/// texels, sampled without filtering or mipmaps.
fn sparkle_normals() -> Image {
    use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
    const SIZE: u32 = 512;
    let hash = |mut x: u32| {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        x as f32 / u32::MAX as f32
    };
    let mut data = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for i in 0..SIZE * SIZE {
        let nx = (hash(2 * i) - 0.5) * 0.85;
        let ny = (hash(2 * i + 1) - 0.5) * 0.85;
        let nz = (1.0 - nx * nx - ny * ny).sqrt();
        data.extend([nx, ny, nz].map(|v| ((v * 0.5 + 0.5) * 255.0).round() as u8));
        data.push(255);
    }
    let mut image = Image::new(
        bevy::render::render_resource::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        bevy::render::render_resource::TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        bevy::asset::RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Nearest,
        min_filter: ImageFilterMode::Nearest,
        ..default()
    });
    image
}

fn setup_scene(
    mut commands: Commands,
    scene: Res<Scene>,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut media: ResMut<Assets<ScatteringMedium>>,
    mut images: ResMut<Assets<Image>>,
) {
    let emissive = |materials: &mut Assets<StandardMaterial>, color: LinearRgba| {
        materials.add(StandardMaterial {
            base_color: Color::BLACK,
            emissive: color,
            ..default()
        })
    };
    match *scene {
        Scene::Points => {
            // Small sources from about 100 to 10 000 times the exposure's white, in luminance.
            let sphere = meshes.add(Sphere::new(0.03).mesh().uv(16, 8));
            let sources = [
                (
                    Vec3::new(-3.0, 1.5, 0.0),
                    LinearRgba::rgb(1.0, 1.0, 1.0) * 1.0e7,
                ),
                (
                    Vec3::new(2.5, 1.8, 0.0),
                    LinearRgba::rgb(1.0, 0.55, 0.2) * 2.0e6,
                ),
                (
                    Vec3::new(1.0, -1.2, 0.0),
                    LinearRgba::rgb(0.3, 0.6, 1.0) * 5.0e5,
                ),
                (
                    Vec3::new(-1.5, -1.6, 0.0),
                    LinearRgba::rgb(1.0, 0.2, 0.2) * 2.0e5,
                ),
                (
                    Vec3::new(3.2, -0.6, 0.0),
                    LinearRgba::rgb(0.3, 1.0, 0.4) * 1.0e5,
                ),
            ];
            // `LF_POINT_SCALE` scales the sources, to keep HDR captures below half float's
            // largest value.
            let scale: f32 = std::env::var("LF_POINT_SCALE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1.0);
            for (i, (position, color)) in sources.into_iter().enumerate() {
                commands.spawn((
                    Mesh3d(sphere.clone()),
                    MeshMaterial3d(emissive(&mut materials, color * scale)),
                    Transform::from_translation(position),
                    Swing(i as f32),
                ));
            }
            // A dim grey card, so the glare has something to spread over.
            commands.spawn((
                Mesh3d(meshes.add(Rectangle::new(3.0, 0.6))),
                MeshMaterial3d(emissive(&mut materials, LinearRgba::gray(400.0))),
                Transform::from_xyz(0.0, 0.2, -0.5),
            ));
        }
        Scene::Sun => {
            commands.spawn(Atmosphere::earth(
                media.add(ScatteringMedium::earth(256, 256)),
            ));
            commands.spawn((
                DirectionalLight {
                    illuminance: lux::RAW_SUNLIGHT,
                    shadow_maps_enabled: true,
                    ..default()
                },
                // Low, to the right of the view's centre.
                Transform::default().looking_to(sun_direction(), Vec3::Y),
                SunDisk::EARTH,
            ));
            let ground = materials.add(StandardMaterial {
                base_color: Color::srgb(0.32, 0.3, 0.27),
                perceptual_roughness: 0.9,
                ..default()
            });
            commands.spawn((
                Mesh3d(meshes.add(Plane3d::default().mesh().size(400.0, 400.0))),
                MeshMaterial3d(ground),
            ));
            if flag("LF_SUNCAR") {
                commands.spawn((
                    WorldAssetRoot(
                        asset_server.load(
                            GltfAssetLabel::Scene(0)
                                .from_asset("scenes/free_1975_porsche_911_930_turbo.glb"),
                        ),
                    ),
                    Transform::from_translation(SUN_CAR - Vec3::Y * 0.1)
                        .with_scale(Vec3::splat(0.83)),
                    Loading,
                ));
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
                MeshMaterial3d(stone.clone()),
                Transform::from_xyz(2.8, 6.4, -12.0),
            ));
        }
        Scene::Studio => {
            let porsche = std::env::var("LF_CAR").map_or(true, |car| car != "bmw");
            commands.spawn((
                WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(
                    if porsche {
                        "scenes/free_1975_porsche_911_930_turbo.glb"
                    } else {
                        "scenes/free_bmw_m3_e30.glb"
                    },
                ))),
                // To a real 911's length, 4.29 m, with its tyres on the floor.
                if porsche {
                    Transform::from_xyz(0.0, -0.1, 0.0).with_scale(Vec3::splat(0.83))
                } else {
                    Transform::default()
                },
                Loading,
            ));
            spawn_showroom_rig(&mut commands, &mut meshes, &mut materials);
            spawn_showroom_room(&mut commands, &mut meshes, &mut materials);
            spawn_showroom_panels(&mut commands, &mut meshes, &mut materials);
        }
        Scene::Neon => {
            let model = model_scene(*scene);
            commands.insert_resource(GlobalAmbientLight {
                brightness: model.ambient,
                ..default()
            });
            commands.insert_resource(EmissiveScale(model.emissive));
            commands.spawn((
                WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(model.path))),
                Transform::from_scale(Vec3::splat(model.scale)),
                Loading,
            ));
        }
        Scene::Night => {
            // `LF_SPARKLE=1`: glossy metal with a random normal in every texel and no mipmaps, so
            // the lamps glint in single pixels that change from frame to frame: specular
            // aliasing, to test firefly suppression.
            let drive = drive_env().is_some();
            let (lamps, street) = if drive { (60, 1000.0) } else { (8, 200.0) };
            let (ground, mesh) = if flag("LF_SPARKLE") {
                let material = StandardMaterial {
                    base_color: Color::srgb(0.9, 0.9, 0.9),
                    metallic: 1.0,
                    perceptual_roughness: 0.08,
                    normal_map_texture: Some(images.add(sparkle_normals())),
                    uv_transform: bevy::math::Affine2::from_scale(Vec2::splat(400.0)),
                    ..default()
                };
                let mesh = Plane3d::default()
                    .mesh()
                    .size(200.0, 200.0)
                    .build()
                    .with_generated_tangents()
                    .expect("a plane has normals and UVs");
                (materials.add(material), meshes.add(mesh))
            } else {
                let material = StandardMaterial {
                    base_color: Color::srgb(0.12, 0.12, 0.13),
                    perceptual_roughness: 0.35,
                    ..default()
                };
                (
                    materials.add(material),
                    meshes.add(Plane3d::default().mesh().size(200.0, street)),
                )
            };
            commands.spawn((Mesh3d(mesh), MeshMaterial3d(ground)));
            let post = meshes.add(Cylinder::new(0.06, 4.0));
            let bulb = meshes.add(Sphere::new(0.12).mesh().uv(24, 12));
            let metal = materials.add(StandardMaterial {
                base_color: Color::srgb(0.2, 0.2, 0.22),
                ..default()
            });
            for side in [-1.0f32, 1.0] {
                for i in 0..lamps {
                    let z = -i as f32 * 7.0;
                    let x = side * 3.5;
                    commands.spawn((
                        Mesh3d(post.clone()),
                        MeshMaterial3d(metal.clone()),
                        Transform::from_xyz(x, 2.0, z),
                    ));
                    // A warm sodium-like lamp: about 200 000 nits at the bulb.
                    let color = LinearRgba::rgb(1.0, 0.62, 0.3);
                    commands.spawn((
                        Mesh3d(bulb.clone()),
                        MeshMaterial3d(emissive(&mut materials, color * 2.0e5)),
                        Transform::from_xyz(x, 4.1, z),
                        children![PointLight {
                            color: Color::LinearRgba(color),
                            intensity: 40_000.0,
                            range: 25.0,
                            shadow_maps_enabled: false,
                            ..default()
                        }],
                    ));
                }
            }
            // An oncoming car's headlights.
            let headlight = emissive(&mut materials, LinearRgba::rgb(0.9, 0.95, 1.0) * 3.0e6);
            // On a drive, one car every 35 m.
            for car in 0..if drive { 12 } else { 1 } {
                for x in [0.5f32, 1.9] {
                    commands.spawn((
                        Mesh3d(meshes.add(Sphere::new(0.09).mesh().uv(16, 8))),
                        MeshMaterial3d(headlight.clone()),
                        Transform::from_xyz(x, 0.7, -20.0 - car as f32 * 35.0),
                    ));
                }
            }
        }
    }
}

/// With `LF_ANIMATE=1`, moves the point sources slowly, or moves the camera through the scene, so
/// clips show how glare and ghosts follow a light.
fn animate(
    frame: Res<Frame>,
    scene: Res<Scene>,
    mut swings: Query<(&mut Transform, &Swing), Without<Camera3d>>,
    mut cameras: Query<&mut Transform, With<Camera3d>>,
) {
    let Some(f) = frame.scene_frame() else { return };
    let t = f as f32 / 60.0
        + std::env::var("LF_T0")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
    if let Some(pan) = pan_env() {
        for mut transform in &mut cameras {
            let yaw = pan.yaw_at(t).to_radians();
            let direction = Vec3::new(yaw.sin(), pan.pitch.to_radians().tan(), -yaw.cos());
            transform.look_to(direction, Vec3::Y);
        }
        return;
    }
    if let Some([speed, yaw, pitch, height]) = drive_env() {
        for mut transform in &mut cameras {
            let yaw = yaw.to_radians();
            *transform = Transform::from_xyz(-1.5, height, 6.0 - speed * t).looking_to(
                Vec3::new(yaw.sin(), pitch.to_radians().tan(), -yaw.cos()),
                Vec3::Y,
            );
        }
        return;
    }
    if !flag("LF_ANIMATE") {
        return;
    }
    match *scene {
        Scene::Points => {
            for (mut transform, swing) in &mut swings {
                transform.translation.x += 0.01 * (t * 0.7 + swing.0).sin();
            }
        }
        Scene::Studio => {
            for mut transform in &mut cameras {
                *transform = studio_camera(t);
            }
        }
        Scene::Neon => {
            let model = model_scene(*scene);
            for mut transform in &mut cameras {
                *transform = model_camera(&model, t);
            }
        }
        Scene::Sun => {
            for mut transform in &mut cameras {
                *transform = sun_camera(t);
            }
        }
        Scene::Night => {}
    }
}

/// `LF_DRIVE=speed,yaw,pitch,height`: drives down a longer night street at that many metres per
/// second, looking `yaw` degrees to the right of the road, so lamps and headlights fly past.
fn drive_env() -> Option<[f32; 4]> {
    let v = std::env::var("LF_DRIVE").ok()?;
    let v: Option<Vec<f32>> = v.split(',').map(|x| x.trim().parse().ok()).collect();
    v?.try_into().ok()
}

/// `LF_GLINT=light,from,to,seconds[,cos[,slide]]`: a shot of a light's reflection in the car's
/// paint, in the showroom (spotlight `light`, 0 to 7) or with `LF_SUNCAR=1`, the sun. A ray from
/// the light finds the point it lights, and the camera sits on the reflected ray there, looking
/// back at that point, so it sees the light in the paint at the centre of the frame. It moves
/// along the reflected ray from `from` to `to` metres away over `seconds`.
///
/// With `cos`, it searches the light's rays for a glint instead: of the points on the paint
/// whose reflection stays 0.15 m to 1 m (2.5 m in the sun) above the floor and unblocked out to
/// the camera, and whose angle of incidence has a cosine from `cos` - 0.3 to `cos`, it takes the
/// flattest. A curved panel spreads the reflected rays, which shrinks the light's image in the
/// paint and the light in its glint, so the search measures how much nearby rays spread.
///
/// With `slide`, the camera instead slides that many metres along a straight line past the car
/// (`LF_DOLLY`), at a steady pace and a fixed aim, through the glint's camera position halfway.
/// The curved body moves the glint along it. `LF_SINK` adds a sink and tilt.
fn glint_camera(
    frame: Res<Frame>,
    scene: Res<Scene>,
    mut ray_cast: bevy::picking::mesh_picking::ray_cast::MeshRayCast,
    mut cameras: Query<&mut Transform, With<Camera3d>>,
    mut found: Local<Option<(Vec3, Vec3)>>,
    // Every point the light reaches on the paint, and its reflected ray.
    mut hits: Local<Vec<(Vec3, Vec3, Vec3)>>,
    materials: Query<&MeshMaterial3d<StandardMaterial>>,
    car_paint: Res<CarPaint>,
) {
    let sun = match *scene {
        Scene::Studio => false,
        Scene::Sun if flag("LF_SUNCAR") => true,
        _ => return,
    };
    let Some(v) = std::env::var("LF_GLINT").ok() else {
        return;
    };
    let v: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let (lamp, from, to, seconds, graze, slide) = match v[..] {
        [lamp, from, to, seconds] => (lamp, from, to, seconds, None, 0.0),
        [lamp, from, to, seconds, cos] => (lamp, from, to, seconds, Some(cos), 0.0),
        [lamp, from, to, seconds, cos, slide] => (lamp, from, to, seconds, Some(cos), slide),
        _ => return,
    };
    let Some(f) = frame.scene_frame() else { return };
    let lamp = lamp as usize % 8;
    let x = [-1.7, 1.7][lamp / 4];
    let z = [-2.4, -0.8, 0.8, 2.4][lamp % 4];
    // As `spawn_showroom_rig` places and aims them; in the sun, the sun's rays, aimed at the car.
    let (position, direction) = if sun {
        let direction = sun_direction().normalize();
        (SUN_CAR + Vec3::Y * 0.6 - direction * 20.0, direction)
    } else {
        let position = Vec3::new(x, ROOM_HEIGHT - 0.6, z);
        (
            position,
            (Vec3::new(-0.25 * x, 0.6, 0.7 * z) - position).normalize(),
        )
    };
    // Every mesh that isn't hidden, whether or not the camera sees it yet.
    let settings = bevy::picking::mesh_picking::ray_cast::MeshRayCastSettings::default()
        .with_visibility(bevy::picking::mesh_picking::ray_cast::RayCastVisibility::Visible);
    // A ray from the light: from the lamp, along `d`; or the sun's ray `d` metres to the side of
    // the one through the car's middle.
    let reflect = |ray_cast: &mut bevy::picking::mesh_picking::ray_cast::MeshRayCast, d: Vec3| {
        let (origin, direction) = if sun {
            (position + d, direction)
        } else {
            (position + d * 0.3, d)
        };
        let ray = Ray3d::new(origin, Dir3::new(direction).ok()?);
        let (entity, hit) = ray_cast.cast_ray(ray, &settings).first()?.clone();
        // Only the paint's glints.
        let paint = car_paint.handle.as_ref()?;
        if materials.get(entity).ok()?.0 != *paint {
            return None;
        }
        // Not the ground; in the sun, only the car.
        let local = hit.point - SUN_CAR;
        if hit.point.y < 0.05
            || sun && (local.x.abs() > 1.3 || local.z.abs() > 2.5 || local.y > 1.6)
        {
            return None;
        }
        let mut normal = hit.normal.normalize();
        if normal.dot(direction) > 0.0 {
            normal = -normal;
        }
        let reflected = direction - 2.0 * direction.dot(normal) * normal;
        Some((hit.point, reflected, -direction.dot(normal)))
    };
    let (point, reflected) = if let Some(cos) = graze {
        if found.is_none() {
            // Directions spread evenly over the beam's bright core.
            let rotation = Quat::from_rotation_arc(Vec3::Z, direction);
            let mut best: Option<(f32, Vec3, Vec3)> = None;
            let count = if sun { 12000 } else { 3000 };
            for i in 0..count {
                let u = ((i as f32 + 0.5) / count as f32).sqrt();
                let a = i as f32 * 2.399_963;
                let d = if sun {
                    // Over a disc 2.6 m across, which covers the car.
                    rotation * Vec3::new(2.6 * u * a.cos(), 2.6 * u * a.sin(), 0.0)
                } else {
                    let r = 0.28 * u;
                    rotation * Vec3::new(r.tan() * a.cos(), r.tan() * a.sin(), 1.0).normalize()
                };
                let Some((point, reflected, incidence)) = reflect(&mut ray_cast, d) else {
                    continue;
                };
                hits.push((d, point, reflected));
                let top = if sun { 2.5 } else { 1.0 };
                let low = |t: f32| (0.15..top).contains(&(point + reflected * t).y);
                if !(low(from) && low(to) && low(0.5 * (from + to))) {
                    continue;
                }
                let out = Ray3d::new(point + reflected * 0.02, Dir3::new(reflected).unwrap());
                if ray_cast
                    .cast_ray(out, &settings)
                    .first()
                    .is_some_and(|(_, hit)| hit.distance < from.max(to))
                {
                    continue;
                }
                // Near grazing, metal reflects every colour alike, so the paint's glint turns
                // white; between, it stays red.
                if incidence > cos || incidence < cos - 0.3 {
                    continue;
                }
                // The solid angle a small cone of the beam fills after reflecting, per the
                // solid angle it filled before.
                let e = 0.002;
                let side = direction.any_orthonormal_vector();
                let up = direction.cross(side);
                let nudge = |v: Vec3| {
                    if sun {
                        d + v * e
                    } else {
                        (d + v * e).normalize()
                    }
                };
                let (Some((p1, r1, _)), Some((p2, r2, _))) = (
                    reflect(&mut ray_cast, nudge(side)),
                    reflect(&mut ray_cast, nudge(up)),
                ) else {
                    continue;
                };
                if p1.distance(point) > 0.05 || p2.distance(point) > 0.05 {
                    continue;
                }
                let score = (r1 - reflected).cross(r2 - reflected).length() / (e * e);
                if best.is_none_or(|(b, ..)| score < b) {
                    best = Some((score, point, reflected));
                }
            }
            let Some((score, point, reflected)) = best else {
                if f % 30 == 0 {
                    info!(
                        "frame {f}: no glint yet, {} lit points, paint {}",
                        hits.len(),
                        car_paint.handle.is_some()
                    );
                }
                hits.clear();
                return;
            };
            info!("glint at {point}, spread {score:.1}");
            *found = Some((point, reflected));
        }
        found.unwrap()
    } else {
        let Some((point, reflected, _)) =
            reflect(&mut ray_cast, if sun { Vec3::ZERO } else { direction })
        else {
            return;
        };
        (point, reflected)
    };
    let s = ((f as f32 / 60.0 - 0.5) / seconds.max(0.01)).clamp(0.0, 1.0);
    let e = s * s * (3.0 - 2.0 * s);
    let distance = from + (to - from) * e;
    // A truck along the car: the camera slides `slide` metres along its length, and the glint,
    // where the sun's reflection reaches the camera, runs along the body's curves.
    // A dolly: a straight line, `LF_DOLLY=x,y,z` (along the car by default), centred on the
    // glint's camera position, aimed at the glint's first spot throughout. The curved body moves
    // the glint by itself.
    let way = std::env::var("LF_DOLLY")
        .ok()
        .and_then(|v| {
            let v: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (v.len() == 3).then(|| Vec3::new(v[0], v[1], v[2]).normalize())
        })
        .unwrap_or(Vec3::Z);
    // A steady pace.
    let pace = s;
    // `LF_SINK=metres,degrees`: over the slide, the camera sinks that far and tilts up that much,
    // passing the glint's own camera position halfway.
    let sink: Vec<f32> = setting("LF_SINK")
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_default();
    let (drop, tilt) = match sink[..] {
        // Centred on the glint, so the camera passes through its reflected ray mid-slide.
        [drop, tilt] if slide != 0.0 => (drop * (pace - 0.5), (tilt * (pace - 0.5)).to_radians()),
        _ => (0.0, 0.0),
    };
    let camera = if slide != 0.0 {
        point + reflected * distance + way * slide * (pace - 0.5) - Vec3::Y * drop
    } else {
        point + reflected * distance
    };
    // One direction throughout: toward the glint's spot from the middle of the line.
    let target = if slide != 0.0 {
        let look = point - (point + reflected * distance);
        let tilt = Quat::from_axis_angle(look.cross(Vec3::Y).normalize(), tilt);
        camera + tilt * look
    } else {
        point
    };
    if slide != 0.0 {
        let mut nearest: Vec<(f32, Vec3, Vec3)> = hits
            .iter()
            .map(|&(d, p, r)| (r.angle_between(camera - p), d, p))
            .collect();
        nearest.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Refine the nearest few: nudge the light's ray, in shrinking steps, while that points
        // its reflection closer to the camera.
        let side = direction.any_orthonormal_vector();
        let up = direction.cross(side);
        let step0 = if sun { 0.02 } else { 0.004 };
        let nudge = |d: Vec3, v: Vec3| if sun { d + v } else { (d + v).normalize() };
        let mut refined: Vec<(f32, Vec3)> = Vec::new();
        for &(mut angle, mut d, mut p) in nearest.iter().take(6) {
            let mut step = step0;
            while step > step0 / 64.0 {
                let mut moved = false;
                for v in [side, -side, up, -up] {
                    if let Some((q, r, _)) = reflect(&mut ray_cast, nudge(d, v * step)) {
                        let a = r.angle_between(camera - q);
                        if a < angle {
                            (angle, d, p, moved) = (a, nudge(d, v * step), q, true);
                        }
                    }
                }
                if !moved {
                    step *= 0.5;
                }
            }
            refined.push((angle, p));
        }
        refined.sort_by(|a, b| a.0.total_cmp(&b.0));
        let seen = refined.iter().find(|(_, p)| {
            let to = *p - camera;
            ray_cast
                .cast_ray(Ray3d::new(camera, Dir3::new(to).unwrap()), &settings)
                .first()
                .is_some_and(|(_, hit)| hit.distance > to.length() - 0.02)
        });
        // Measured only: how near the camera is to a glint, and how far from the view's
        // centre the glint is.
        if let Some(&(angle, p)) = seen
            && f % 10 == 0
        {
            let centre = (p - camera).angle_between(target - camera);
            info!(
                "frame {f}: glint {:.2}° off, {:.1}° from centre",
                angle.to_degrees(),
                centre.to_degrees()
            );
        }
    }
    for mut transform in &mut cameras {
        *transform = Transform::from_translation(camera).looking_at(target, Vec3::Y);
    }
}

/// A camera pan from `LF_PAN=from,to,seconds,pitch`: the camera stays where the scene puts it
/// and turns from yaw `from` to `to` (degrees, clockwise from looking down -z) at a steady rate,
/// starting half a second in, while temporal antialiasing settles.
struct Pan {
    from: f32,
    to: f32,
    seconds: f32,
    pitch: f32,
}

impl Pan {
    fn yaw_at(&self, t: f32) -> f32 {
        let s = ((t - 0.5) / self.seconds).clamp(0.0, 1.0);
        self.from + (self.to - self.from) * s
    }
}

fn pan_env() -> Option<Pan> {
    let v: Vec<f32> = std::env::var("LF_PAN")
        .ok()?
        .split(',')
        .map(|x| x.trim().parse().ok())
        .collect::<Option<_>>()?;
    let [from, to, seconds, pitch] = v[..] else {
        return None;
    };
    Some(Pan {
        from,
        to,
        seconds,
        pitch,
    })
}

/// The way the sun's light travels, in the sun scene: low, near sunset; or with `LF_SUNCAR=1`,
/// 15° up, where the atmosphere dims it less, for the car's glints.
fn sun_direction() -> Vec3 {
    if flag("LF_SUNCAR") {
        Vec3::new(-0.42, -0.3, 1.0)
    } else {
        Vec3::new(-0.42, -0.09, 1.0)
    }
}
/// Where `LF_SUNCAR=1` parks the showroom's car in the sun scene.
/// Clear of the colonnade's shadows.
const SUN_CAR: Vec3 = Vec3::new(15.0, 0.0, 0.0);

/// The sun scene's camera at `t` seconds: it walks left past the colonnade, so the sun passes
/// behind the pillars. With `LF_PILLARS=1` it slides low and close past them, panning across the
/// sun, so the sun blinks out behind each pillar and its glare bleeds around the edges.
fn sun_camera(t: f32) -> Transform {
    if flag("LF_PILLARS") {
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

/// A scene built around a downloaded model (see the crate docs for sources and credits).
struct ModelScene {
    /// Under `assets/`.
    path: &'static str,
    scale: f32,
    ambient: f32,
    ev100: f32,
    /// Multiplies the model's emissive colours, which are authored for display (at most 1), to
    /// lamp brightness in cd/m².
    emissive: f32,
    /// The camera dollies from the first pose to the second and back, over `period` seconds.
    from: (Vec3, Vec3),
    to: (Vec3, Vec3),
    period: f32,
}

/// The scene's model: only `neon` has one.
fn model_scene(_scene: Scene) -> ModelScene {
    // A neon-signed building at night.
    ModelScene {
        path: "scenes/hw_4_cyberpunk_sci-fi_building.glb",
        scale: 1.0,
        ambient: 5.0,
        ev100: 4.0,
        emissive: 3000.0,
        from: (Vec3::new(-6.0, 4.0, 12.0), Vec3::new(0.0, 4.5, 0.0)),
        to: (Vec3::new(6.0, 4.0, 12.0), Vec3::new(0.0, 4.5, 0.0)),
        period: 16.0,
    }
}

/// The luminance of a showroom spotlight's lens as seen, in cd/m²: the LED's, seen through the
/// lens, about 2500 times the exposure's white (about 4 × 10⁵ cd/m² at the showroom's EV 14.9).
/// Seen directly, the lamps throw the scene's strongest stars and ghosts.
const LAMP_LUMINANCE: f32 = 1.0e9;

/// The luminance of a spotlight's beam averaged over its lens, in cd/m², which sets the light's
/// strength: bright enough that the beams' pools and the car's shadows show against the light
/// ceiling's light. Below [`LAMP_LUMINANCE`]: the LED fills little of the lens.
const BEAM_LUMINANCE: f32 = 1.0e8;

/// Two rows of four spotlights on bars above the car, each aimed at the car's body. Each is a
/// light and a visible fixture: a dark housing with a lens of [`LAMP_LUMINANCE`]. The light's
/// strength follows from [`BEAM_LUMINANCE`]: its on-axis intensity is that times the lens's
/// area.
fn spawn_showroom_rig(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    // `LF_LAMP=metres`: the lamps' lens radius, 0.07 by default.
    let lens_radius = env::<f32>("LF_LAMP").unwrap_or(0.07);
    const HEIGHT: f32 = ROOM_HEIGHT - 0.6;
    let housing = meshes.add(Cylinder::new(lens_radius + 0.025, 0.24));
    let lens = meshes.add(Circle::new(lens_radius));
    let dark_metal = materials.add(StandardMaterial {
        base_color: Color::srgb(0.02, 0.02, 0.022),
        metallic: 1.0,
        perceptual_roughness: 0.45,
        ..default()
    });
    let glow = materials.add(StandardMaterial {
        base_color: Color::BLACK,
        emissive: LinearRgba::rgb(1.0, 0.93, 0.82) * LAMP_LUMINANCE,
        // In cd/m², so the camera's exposure applies, as to the lights. (Bevy's default, 0,
        // reads emissive as a multiple of the exposure's white.)
        emissive_exposure_weight: 1.0,
        // Forward: the deferred path ignores the exposure weight.
        opaque_render_method: bevy::material::OpaqueRendererMethod::Forward,
        ..default()
    });
    // Candela on axis, times 4π: Bevy gives a spotlight's intensity as the luminous power of a
    // point light of the same intensity.
    let lumens = BEAM_LUMINANCE
        * std::f32::consts::PI
        * lens_radius
        * lens_radius
        * 4.0
        * std::f32::consts::PI;
    // Powder-coated black, as a showroom's rig is.
    // Matte, so the light ceiling doesn't sheen it grey.
    let truss = materials.add(StandardMaterial {
        base_color: Color::srgb(0.01, 0.01, 0.01),
        perceptual_roughness: 0.8,
        reflectance: 0.1,
        ..default()
    });
    for x in [-1.7, 1.7] {
        spawn_truss(
            commands,
            meshes,
            &truss,
            Vec3::new(x, HEIGHT + 0.12, 0.0),
            // Wall to wall, its ends in the walls.
            2.0 * ROOM_HALF.y + 0.2,
        );
        for z in [-2.4, -0.8, 0.8, 2.4] {
            let at = Vec3::new(-0.25 * x, 0.6, 0.7 * z);
            // Looking along the beam: -Z is the beam's direction.
            let pose = Transform::from_xyz(x, HEIGHT, z).looking_at(at, Vec3::Y);
            // The clamp and stem the lamp hangs from, on the truss's bottom chords.
            commands.spawn((
                Mesh3d(meshes.add(Cylinder::new(0.012, 0.12))),
                MeshMaterial3d(dark_metal.clone()),
                Transform::from_xyz(x, HEIGHT + 0.06, z),
            ));
            commands.spawn((
                Mesh3d(meshes.add(Cuboid::new(0.34, 0.05, 0.08))),
                MeshMaterial3d(dark_metal.clone()),
                Transform::from_xyz(x, HEIGHT + 0.12, z),
            ));
            commands.spawn((
                SpotLight {
                    intensity: lumens,
                    radius: lens_radius,
                    range: 40.0,
                    outer_angle: 0.42,
                    inner_angle: 0.3,
                    shadow_maps_enabled: true,
                    contact_shadows_enabled: true,
                    ..default()
                },
                pose,
            ));
            // The housing's axis is its local Y; turn it onto the beam.
            let axis = Quat::from_rotation_arc(Vec3::Y, pose.forward().into());
            commands.spawn((
                Mesh3d(housing.clone()),
                MeshMaterial3d(dark_metal.clone()),
                Transform::from_translation(pose.translation - pose.forward() * 0.13)
                    .with_rotation(axis),
            ));
            // The lens faces along the beam, just inside the housing's mouth.
            commands.spawn((
                Mesh3d(lens.clone()),
                MeshMaterial3d(glow.clone()),
                Transform::from_translation(pose.translation - pose.forward() * 0.005)
                    .with_rotation(Quat::from_rotation_arc(Vec3::Z, pose.forward().into())),
            ));
        }
    }
}

/// A box truss, as stage lights hang from: four tube chords `SIDE` apart along Z, `length` long,
/// laced with diagonals on every face, its bottom face centred on `bottom`.
fn spawn_truss(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &Handle<StandardMaterial>,
    bottom: Vec3,
    length: f32,
) {
    const SIDE: f32 = 0.29;
    const BAY: f32 = 0.5;
    let mut tube = |a: Vec3, b: Vec3, radius: f32| {
        let d = b - a;
        commands.spawn((
            Mesh3d(meshes.add(Cylinder::new(radius, d.length()))),
            MeshMaterial3d(material.clone()),
            Transform::from_translation((a + b) / 2.0)
                .with_rotation(Quat::from_rotation_arc(Vec3::Y, d.normalize())),
        ));
    };
    let h = SIDE / 2.0;
    // The chords' corners, around the truss.
    let corners = [
        Vec2::new(-h, 0.0),
        Vec2::new(h, 0.0),
        Vec2::new(h, SIDE),
        Vec2::new(-h, SIDE),
    ];
    let at = |c: Vec2, z: f32| bottom + Vec3::new(c.x, c.y, z);
    let half = length / 2.0;
    for c in corners {
        tube(at(c, -half), at(c, half), 0.024);
    }
    let bays = (length / BAY).round() as i32;
    for i in 0..bays {
        let (z0, z1) = (-half + i as f32 * BAY, -half + (i + 1) as f32 * BAY);
        for f in 0..4 {
            let (a, b) = (corners[f], corners[(f + 1) % 4]);
            // Zigzag: alternate bays lean the other way.
            let (a, b) = if i % 2 == 0 { (a, b) } else { (b, a) };
            tube(at(a, z0), at(b, z1), 0.01);
        }
    }
    for z in [-half, half] {
        for f in 0..4 {
            tube(at(corners[f], z), at(corners[(f + 1) % 4], z), 0.01);
        }
    }
}

/// The showroom's walls, floor and ceiling: white and lit all over, as a car showroom is. They
/// take their light from the environment map, which holds the room as its light panels light
/// it, so each surface's colour is chosen to give it the luminance the map has for it (see
/// [`studio_radiance`]).
fn spawn_showroom_room(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    // Matte black, as a showroom's is, to hide the rig and the lamps' housings.
    let ceiling = materials.add(StandardMaterial {
        base_color: Color::srgb(0.02, 0.02, 0.02),
        perceptual_roughness: 0.95,
        reflectance: 0.0,
        ..default()
    });
    let mut surface = |value: f32, normal: Vec3, roughness: f32, reflectance: f32| {
        let albedo = (value / studio_irradiance(normal)).clamp(0.02, 0.9);
        materials.add(StandardMaterial {
            base_color: Color::linear_rgb(albedo, albedo, albedo * 1.02),
            perceptual_roughness: roughness,
            reflectance,
            ..default()
        })
    };
    let (half, height) = (ROOM_HALF, ROOM_HEIGHT);
    let x_wall = surface(WALL, Vec3::X, 0.9, 0.0);
    let z_wall = surface(WALL, Vec3::Z, 0.9, 0.0);
    // Somewhat rough: its screen-space reflections of the car and the room are softened.
    let floor = surface(FLOOR, Vec3::Y, 0.3, 0.3);
    let mut slab = |size: Vec3| meshes.add(Cuboid::from_size(size));
    // White up to the black band, which the ceiling's paint runs down into.
    let white = height - BAND;
    for side in [-1.0, 1.0] {
        for (h, y, material) in [
            (white, white / 2.0, x_wall.clone()),
            (BAND, height - BAND / 2.0, ceiling.clone()),
        ] {
            commands.spawn((
                Mesh3d(slab(Vec3::new(0.2, h, 2.0 * half.y))),
                MeshMaterial3d(material),
                Transform::from_xyz(side * (half.x + 0.1), y, 0.0),
            ));
        }
        for (h, y, material) in [
            (white, white / 2.0, z_wall.clone()),
            (BAND, height - BAND / 2.0, ceiling.clone()),
        ] {
            commands.spawn((
                Mesh3d(slab(Vec3::new(2.0 * half.x, h, 0.2))),
                MeshMaterial3d(material),
                Transform::from_xyz(0.0, y, side * (half.y + 0.1)),
            ));
        }
    }
    commands.spawn((
        Mesh3d(slab(Vec3::new(2.0 * half.x, 0.2, 2.0 * half.y))),
        MeshMaterial3d(ceiling),
        Transform::from_xyz(0.0, height + 0.1, 0.0),
    ));
    commands.spawn((
        Mesh3d(slab(Vec3::new(2.0 * half.x, 0.2, 2.0 * half.y))),
        MeshMaterial3d(floor),
        Transform::from_xyz(0.0, -0.1, 0.0),
    ));
}

/// The showroom's floor half-size, x by z, and its height, in metres.
const ROOM_HALF: Vec2 = Vec2::new(6.5, 8.5);
const ROOM_HEIGHT: f32 = 4.0;
/// The depth of the black band the ceiling's paint runs down the walls into, as a showroom's
/// does, to hide its rig: the trusses and lamps hang within it.
const BAND: f32 = 0.8;

/// The luminance of the showroom's walls, ceiling and floor, as fractions of
/// [`STUDIO_RADIANCE`]: light grey walls, about a twelfth of the exposure's white, a black
/// ceiling around the light tiles, and a dark floor, for contrast under the car.
const WALL: f32 = 0.6;
const CEILING: f32 = 0.005;
const FLOOR: f32 = 0.03;

/// Readies the studio's car for a beauty shot: red pigment under a glossy clear coat, which
/// gives the paint its reflections, and hides the Porsche model's own coat shell and baked
/// ground shadow.
fn polish_car(
    parts: Query<
        (
            Entity,
            &bevy::gltf::GltfMaterialName,
            &MeshMaterial3d<StandardMaterial>,
        ),
        Added<bevy::gltf::GltfMaterialName>,
    >,
    mut materials: ResMut<Assets<StandardMaterial>>,
    scene: Res<Scene>,
    mut car_paint: ResMut<CarPaint>,
    mut commands: Commands,
) {
    if *scene != Scene::Studio && !(*scene == Scene::Sun && flag("LF_SUNCAR")) {
        return;
    }
    // The page's metallic paint switch.
    if car_paint.is_changed()
        && let Some(handle) = &car_paint.handle
        && let Some(mut paint) = materials.get_mut(handle)
    {
        paint_car(&mut paint, car_paint.metallic);
    }
    for (entity, name, material) in &parts {
        // The Porsche's clear coat is a second, textured shell over the paint, which speckles;
        // the paint's own clear coat replaces it. `material_0` is its baked ground shadow, which
        // the spotlights' shadows and SSAO replace.
        if name.0 == "coat" || name.0 == "material_0" {
            commands.entity(entity).insert(Visibility::Hidden);
        }
        if (name.0 == "BMW_E30_M3_PAINT" || name.0 == "paint")
            && let Some(mut paint) = materials.get_mut(&material.0)
        {
            paint_car(&mut paint, car_paint.metallic);
            car_paint.handle = Some(material.0.clone());
        }
    }
}

/// The showroom car's paint: solid red, or with `LF_METALLIC=1` or the page's switch, metallic red.
#[derive(Resource)]
struct CarPaint {
    metallic: bool,
    handle: Option<Handle<StandardMaterial>>,
}

/// Solid red under a clear coat, as a 930 Turbo's Guards Red is, so its gloss reflects the
/// lamps white. Metallic red's flakes reflect them red, under the same clear coat.
fn paint_car(paint: &mut StandardMaterial, metallic: bool) {
    paint.metallic_roughness_texture = None;
    paint.clearcoat = 1.0;
    paint.clearcoat_perceptual_roughness = 0.02;
    if metallic {
        paint.base_color = Color::linear_rgb(0.55, 0.02, 0.015);
        paint.metallic = 1.0;
        paint.perceptual_roughness = 0.06;
    } else {
        paint.base_color = Color::linear_rgb(0.3, 0.008, 0.006);
        paint.perceptual_roughness = 0.12;
        paint.metallic = 0.0;
        // The gloss is the clear coat's; the pigment under it adds little of its own.
        paint.reflectance = 0.1;
    }
}

/// Multiplies loaded models' emissive colours: see [`ModelScene::emissive`].
#[derive(Resource)]
struct EmissiveScale(f32);

/// Applies [`EmissiveScale`] to every material once its model has loaded.
fn scale_emissive(
    scale: Option<Res<EmissiveScale>>,
    frame: Res<Frame>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut done: Local<bool>,
) {
    let Some(scale) = scale else { return };
    if *done || frame.loaded.is_none() {
        return;
    }
    *done = true;
    for (_, material) in materials.iter_mut() {
        material.emissive = material.emissive * scale.0;
    }
}

/// A vector from an environment variable, as `x,y,z`.
fn vec3_env(key: &str) -> Option<Vec3> {
    let v: Vec<f32> = std::env::var(key)
        .ok()?
        .split(',')
        .map(|x| x.trim().parse().ok())
        .collect::<Option<_>>()?;
    (v.len() == 3).then(|| Vec3::new(v[0], v[1], v[2]))
}

/// A model scene's camera at `t` seconds. `LF_CAM=x,y,z` and `LF_LOOK=x,y,z` override it.
fn model_camera(model: &ModelScene, t: f32) -> Transform {
    let phase = 0.5 - 0.5 * (std::f32::consts::TAU * t / model.period).cos();
    let from = vec3_env("LF_CAM").unwrap_or(model.from.0.lerp(model.to.0, phase));
    let at = vec3_env("LF_LOOK").unwrap_or(model.from.1.lerp(model.to.1, phase));
    Transform::from_translation(from).looking_at(at, Vec3::Y)
}

/// The showroom's luminance in cd/m² for a [`Panel::value`] of 1: about a tenth of the
/// exposure's white (about 4 × 10⁵ cd/m² at EV 14.9).
const STUDIO_RADIANCE: f32 = 40_000.0;

/// A rectangular light panel on the showroom's ceiling or walls.
struct Panel {
    center: Vec3,
    /// Faces this way.
    normal: Vec3,
    /// Half its size along its two sides, as for [`Plane3d`].
    half_size: Vec2,
    /// Luminance, as a fraction of [`STUDIO_RADIANCE`].
    value: f32,
}

impl Panel {
    /// Its two in-plane axes, as [`Plane3d`] lays out its mesh: `half_size.x` along the first.
    fn axes(&self) -> (Vec3, Vec3) {
        let rotation = Quat::from_rotation_arc(Vec3::Y, self.normal);
        (rotation * Vec3::X, rotation * Vec3::Z)
    }
}

/// The showroom's light panels: a light ceiling over the car, three tiles by five, about
/// a third of the exposure's white, whose reflections run over the car's roof, bonnet and
/// floor; and a thin, hot LED line along each long wall at the car's height, which draws a
/// line down its flanks and flares.
fn showroom_panels() -> Vec<Panel> {
    const TILE: f32 = 2.0;
    const LINE: f32 = 120.0;
    let mut panels = Vec::new();
    for i in 0..3 {
        for j in 0..5 {
            panels.push(Panel {
                center: Vec3::new(
                    (i as f32 - 1.0) * 2.0,
                    ROOM_HEIGHT - 0.01,
                    (j as f32 - 2.0) * 2.0,
                ),
                normal: Vec3::NEG_Y,
                half_size: Vec2::splat(0.95),
                value: TILE,
            });
        }
    }
    for side in [-1.0, 1.0] {
        panels.push(Panel {
            center: Vec3::new(side * (ROOM_HALF.x - 0.01), 1.6, 0.0),
            normal: Vec3::new(-side, 0.0, 0.0),
            half_size: Vec2::new(0.025, 7.0),
            value: LINE,
        });
    }
    panels
}

/// `LF_SOFTBOX=value`: a large, bright panel on the back wall behind the car's tail. It is
/// left out of the environment map, so it lights nothing and only glares.
fn softbox() -> Option<Panel> {
    env::<f32>("LF_SOFTBOX").map(|value| Panel {
        center: Vec3::new(0.0, 1.3, -ROOM_HALF.y + 0.01),
        normal: Vec3::Z,
        half_size: Vec2::new(1.6, 0.8),
        value,
    })
}

/// [`showroom_panels`], made once: the environment's tracing reads them for every ray.
static SHOWROOM_PANELS: std::sync::LazyLock<Vec<Panel>> = std::sync::LazyLock::new(showroom_panels);

/// Where the environment map is seen from: the room's middle. (Bevy's reflection probes would
/// place its reflections on the room's box, but they mottle the walls.)
const ENVIRONMENT_ORIGIN: Vec3 = Vec3::new(0.0, ROOM_HEIGHT / 2.0, 0.0);

/// The showroom's radiance in the direction `d`, as seen from [`ENVIRONMENT_ORIGIN`], as a
/// fraction of [`STUDIO_RADIANCE`]: the wall, floor or ceiling it meets, and any light panel.
/// The panels' edges are softened over a centimetre, so filtering doesn't alias.
fn studio_radiance(d: Vec3) -> f32 {
    let box_half = Vec3::new(ROOM_HALF.x, ROOM_HEIGHT / 2.0, ROOM_HALF.y);
    let t = (box_half / d.abs().max(Vec3::splat(1e-6))).min_element();
    let hit = ENVIRONMENT_ORIGIN + d * t;
    let mut value = if hit.y < 0.01 {
        FLOOR
    } else if hit.y > ROOM_HEIGHT - BAND {
        CEILING
    } else {
        WALL
    };
    for panel in SHOWROOM_PANELS.iter() {
        let local = hit - panel.center;
        if local.dot(panel.normal).abs() > 0.05 {
            continue;
        }
        let (u, v) = panel.axes();
        let edge = |x: f32, half: f32| ((half - x.abs()) / 0.01 + 0.5).clamp(0.0, 1.0);
        let cover = edge(local.dot(u), panel.half_size.x) * edge(local.dot(v), panel.half_size.y);
        value += (panel.value - value) * cover;
    }
    value
}

/// The cosine-weighted mean of [`studio_radiance`] around `normal`: what the diffuse
/// environment map holds there.
fn studio_irradiance(normal: Vec3) -> f32 {
    let (t, b) = normal.any_orthonormal_pair();
    let n = 4096;
    (0..n)
        .map(|i| {
            let xi = hammersley(i, n);
            let r = xi.y.sqrt();
            let (s, c) = (std::f32::consts::TAU * xi.x).sin_cos();
            studio_radiance(t * (r * c) + b * (r * s) + normal * (1.0 - xi.y).sqrt())
        })
        .sum::<f32>()
        / n as f32
}

/// A low-discrepancy point in the unit square: the `i`th of `n`.
fn hammersley(i: u32, n: u32) -> Vec2 {
    Vec2::new(
        (i as f32 + 0.5) / n as f32,
        i.reverse_bits() as f32 / 4_294_967_296.0,
    )
}

/// Spawns the showroom's light panels: emissive at the luminance [`studio_radiance`] gives them,
/// so they look as bright as their reflections.
fn spawn_showroom_panels(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    for panel in showroom_panels().into_iter().chain(softbox()) {
        commands.spawn((
            Mesh3d(meshes.add(Plane3d::new(panel.normal, panel.half_size))),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: Color::BLACK,
                emissive: LinearRgba::WHITE * (STUDIO_RADIANCE * panel.value),
                emissive_exposure_weight: 1.0,
                // Forward: the deferred path ignores the exposure weight.
                opaque_render_method: bevy::material::OpaqueRendererMethod::Forward,
                ..default()
            })),
            Transform::from_translation(panel.center),
        ));
    }
}

/// The studio's diffuse and specular environment maps, prefiltered here rather than by Bevy's
/// `GeneratedEnvironmentMapLight`, whose few randomly rotated samples per texel leave visible
/// noise in sharp reflections.
///
/// The room's radiance is traced once into a cube map, with a box-filtered mip chain. Each
/// filtered texel then takes the same low-discrepancy set of samples, each read from the mip
/// whose texels are about the size of its share of the lobe (filtered importance sampling), so
/// a few dozen samples give a smooth result.
///
/// The specular map's mip `m` of `n` holds the radiance filtered by a GGX lobe of perceptual
/// roughness `m / (n - 1)`, as Bevy samples it (assuming the view along the normal, as usual).
/// The diffuse map holds the cosine-weighted mean radiance.
fn studio_environment() -> (Image, Image) {
    use bevy::render::render_resource::{
        Extent3d, TextureDimension, TextureViewDescriptor, TextureViewDimension,
    };
    use std::f32::consts::{PI, TAU};
    const SIZE: u32 = 512;
    let mips = SIZE.ilog2() + 1;
    let started = bevy::platform::time::Instant::now();

    // Directions as WebGPU samples a cube texture's faces, at `(u, v)` in -1..1.
    let direction = |face: u32, u: f32, v: f32| {
        match face {
            0 => Vec3::new(1.0, -v, -u),
            1 => Vec3::new(-1.0, -v, u),
            2 => Vec3::new(u, 1.0, v),
            3 => Vec3::new(u, -1.0, -v),
            4 => Vec3::new(u, -v, 1.0),
            _ => Vec3::new(-u, -v, -1.0),
        }
        .normalize()
    };
    // The inverse: the face and `(u, v)` a direction falls on.
    let face_uv = |d: Vec3| {
        let a = d.abs();
        if a.x >= a.y && a.x >= a.z {
            if d.x > 0.0 {
                (0, -d.z / a.x, -d.y / a.x)
            } else {
                (1, d.z / a.x, -d.y / a.x)
            }
        } else if a.y >= a.z {
            if d.y > 0.0 {
                (2, d.x / a.y, d.z / a.y)
            } else {
                (3, d.x / a.y, -d.z / a.y)
            }
        } else if d.z > 0.0 {
            (4, d.x / a.z, -d.y / a.z)
        } else {
            (5, -d.x / a.z, -d.y / a.z)
        }
    };
    // Runs `f` for each face, in parallel where there are threads.
    fn per_face<T: Send>(f: impl Fn(u32) -> T + Sync) -> Vec<T> {
        #[cfg(target_arch = "wasm32")]
        return (0..6).map(f).collect();
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|scope| {
            let f = &f;
            let handles: Vec<_> = (0..6).map(|i| scope.spawn(move || f(i))).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    // The radiance, 2 × 2 samples a texel, then its mips, each face's mips in order.
    let base = per_face(|face| {
        let mut levels = vec![Vec::with_capacity((SIZE * SIZE) as usize)];
        for y in 0..SIZE {
            for x in 0..SIZE {
                let mut sum = 0.0;
                for (dx, dy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                    let u = 2.0 * (x as f32 + dx) / SIZE as f32 - 1.0;
                    let v = 2.0 * (y as f32 + dy) / SIZE as f32 - 1.0;
                    sum += studio_radiance(direction(face, u, v));
                }
                levels[0].push(sum / 4.0);
            }
        }
        for mip in 1..mips {
            let size = SIZE >> mip;
            let above = &levels[mip as usize - 1];
            let at = |x: u32, y: u32| above[(y * size * 2 + x) as usize];
            let level = (0..size * size)
                .map(|i| {
                    let (x, y) = (2 * (i % size), 2 * (i / size));
                    (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1)) / 4.0
                })
                .collect();
            levels.push(level);
        }
        levels
    });
    // The radiance in direction `d`, from mip `lod`, bilinear within a face and linear between
    // mips.
    let fetch = |d: Vec3, lod: f32| {
        let (face, u, v) = face_uv(d);
        // Not the smallest mips: their texels span a face, so they blur across faces.
        let lod = lod.clamp(0.0, (mips - 3) as f32);
        let read = |mip: u32| {
            let size = SIZE >> mip;
            let x = ((u + 1.0) / 2.0 * size as f32 - 0.5).clamp(0.0, size as f32 - 1.0);
            let y = ((v + 1.0) / 2.0 * size as f32 - 0.5).clamp(0.0, size as f32 - 1.0);
            let (x0, y0) = (x as u32, y as u32);
            let (x1, y1) = ((x0 + 1).min(size - 1), (y0 + 1).min(size - 1));
            let (fx, fy) = (x.fract(), y.fract());
            let level = &base[face as usize][mip as usize];
            let at = |x: u32, y: u32| level[(y * size + x) as usize];
            let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
            let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
            top * (1.0 - fy) + bottom * fy
        };
        let m = lod.floor() as u32;
        let f = lod - m as f32;
        if f > 0.0 && m + 1 < mips {
            read(m) * (1.0 - f) + read(m + 1) * f
        } else {
            read(m)
        }
    };
    // A sample's mip: where a texel covers about the solid angle `1 / (count × pdf)`.
    let texel = 4.0 * PI / (6.0 * (SIZE * SIZE) as f32);
    let lod = |pdf: f32, count: u32| 0.5 * (1.0 / (count as f32 * pdf * texel)).log2() + 1.0;
    // Filters one face at one size: samples are a direction around +Z, a weight and a mip.
    let filter = |face: u32, size: u32, samples: &[(Vec3, f32, f32)]| -> Vec<f32> {
        let mut out = Vec::with_capacity((size * size) as usize);
        for y in 0..size {
            for x in 0..size {
                let n = direction(
                    face,
                    2.0 * (x as f32 + 0.5) / size as f32 - 1.0,
                    2.0 * (y as f32 + 0.5) / size as f32 - 1.0,
                );
                let (t, b) = n.any_orthonormal_pair();
                let (mut sum, mut weight) = (0.0, 0.0);
                for &(l, w, mip) in samples {
                    sum += w * fetch(t * l.x + b * l.y + n * l.z, mip);
                    weight += w;
                }
                out.push(if weight > 0.0 { sum / weight } else { 0.0 });
            }
        }
        out
    };
    // GGX lobe of `alpha`, reflected about the normal, weighted by N·L. With the view along
    // the normal, the reflected direction's pdf is D / 4.
    let ggx = |alpha: f32, count: u32| -> Vec<(Vec3, f32, f32)> {
        let a2 = alpha * alpha;
        (0..count)
            .filter_map(|i| {
                let xi = hammersley(i, count);
                let cos = ((1.0 - xi.y) / (1.0 + (a2 - 1.0) * xi.y)).sqrt();
                let sin = (1.0 - cos * cos).max(0.0).sqrt();
                let (s, c) = (TAU * xi.x).sin_cos();
                let h = Vec3::new(sin * c, sin * s, cos);
                let l = 2.0 * h.z * h - Vec3::Z;
                let d = a2 / (PI * (cos * cos * (a2 - 1.0) + 1.0).powi(2));
                (l.z > 0.0).then_some((l, l.z, lod(d / 4.0, count)))
            })
            .collect()
    };
    let cosine: Vec<(Vec3, f32, f32)> = (0..256)
        .map(|i| {
            let xi = hammersley(i, 256);
            let r = xi.y.sqrt();
            let (s, c) = (TAU * xi.x).sin_cos();
            let z = (1.0 - xi.y).sqrt();
            (Vec3::new(r * c, r * s, z), 1.0, lod(z / PI, 256))
        })
        .collect();
    let lobes: Vec<_> = (1..mips)
        .map(|mip| {
            let roughness = mip as f32 / (mips - 1) as f32;
            ggx(roughness * roughness, 64)
        })
        .collect();

    let faces = per_face(|face| {
        let mut specular = base[face as usize][0].clone();
        for mip in 1..mips {
            specular.extend(filter(face, SIZE >> mip, &lobes[mip as usize - 1]));
        }
        (filter(face, 32, &cosine), specular)
    });
    info!("studio environment prefiltered in {:?}", started.elapsed());

    let image = |size: u32, mips: u32, values: Vec<f32>| {
        let data = values
            .into_iter()
            .flat_map(|v| [v, v, v, 1.0])
            .flat_map(|c| half::f16::from_f32(c).to_le_bytes())
            .collect();
        let mut image = Image::new(
            Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 6,
            },
            TextureDimension::D2,
            data,
            TextureFormat::Rgba16Float,
            default(),
        );
        image.texture_descriptor.mip_level_count = mips;
        image.texture_view_descriptor = Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::Cube),
            ..default()
        });
        image
    };
    let (diffuse, specular): (Vec<_>, Vec<_>) = faces.into_iter().unzip();
    (
        image(32, 1, diffuse.concat()),
        image(SIZE, mips, specular.concat()),
    )
}

/// The studio's camera at `t` seconds: a sequence of shots, each with its own slow move, cut
/// together.
fn studio_camera(t: f32) -> Transform {
    if let (Some(from), Some(at)) = (vec3_env("LF_CAM"), vec3_env("LF_LOOK")) {
        return Transform::from_translation(from).looking_at(at, Vec3::Y);
    }
    // With the softbox, low in front of the car, sliding across it, so the car's outline cuts
    // into the panel behind it.
    if env::<f32>("LF_SOFTBOX").is_some() {
        let x = -1.6 + 0.35 * t;
        return Transform::from_xyz(x, 0.45, 3.3)
            .looking_at(Vec3::new(0.4 * x, 1.25, -8.5), Vec3::Y);
    }
    const SHOT: f32 = 4.5;
    let shot = (t / SHOT) as u32 % 5;
    let s = (t % SHOT) / SHOT;
    // A steady pace, so each shot is already moving when it cuts in.
    let e = s;
    let look = |from: Vec3, at: Vec3| Transform::from_translation(from).looking_at(at, Vec3::Y);
    match shot {
        // Low at the front three-quarter, orbiting toward the nose and rising a little, so the
        // far lamps sweep across the top of the frame.
        0 => {
            let angle = (40.0 + 26.0 * e).to_radians();
            look(
                Vec3::new(0.2 + 5.4 * angle.cos(), 0.45 + 0.2 * e, 5.4 * angle.sin()),
                Vec3::new(0.2, 1.2, 0.0),
            )
        }
        // Low along the flank, tracking from the nose to the tail with the lit wall behind,
        // turning to keep the car in frame: it opens on the front three-quarter and settles on
        // the rear.
        1 => {
            let z = 2.8 - 5.6 * e;
            look(Vec3::new(3.4, 0.4, z), Vec3::new(0.0, 0.5, 0.8 - 1.6 * e))
        }
        // Low at the rear three-quarter, drifting sideways, so the lamps sweep across the top of
        // the frame.
        2 => look(
            Vec3::new(4.4, 0.45, -3.4).lerp(Vec3::new(3.2, 0.45, -4.4), e),
            Vec3::new(0.0, 1.3, 0.0),
        ),
        // Crane up over the roof from the left side.
        3 => look(
            Vec3::new(-4.2, 0.6 + 2.6 * e, 0.8),
            Vec3::new(0.0, 0.7, 0.1),
        ),
        // Head on and low, pulling back, the rig above the car.
        _ => look(
            Vec3::new(0.4, 0.4, 4.2).lerp(Vec3::new(0.6, 0.45, 5.4), e),
            Vec3::new(0.0, 1.4, 0.0),
        ),
    }
}

fn capture(
    mut commands: Commands,
    offscreen: Option<Res<Offscreen>>,
    frame: Res<Frame>,
    scene: Res<Scene>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(offscreen) = offscreen else { return };
    let Some(f) = frame.scene_frame() else { return };
    let hdr = flag("LF_HDR");
    let ext = if hdr { "hdr16" } else { "png" };
    let tag = std::env::var("LF_TAG").unwrap_or_else(|_| scene.name().into());
    std::fs::create_dir_all("out").ok();
    let path_of = |f: u32| format!("out/{tag}-f{f:03}.{ext}");
    if offscreen.1.contains(&f) {
        let path = path_of(f);
        let mut screenshot = commands.spawn(Screenshot::image(offscreen.0.clone()));
        if hdr {
            screenshot.observe(move |captured: On<ScreenshotCaptured>| {
                let image = &captured.image;
                let size = image.size();
                let mut bytes = Vec::new();
                bytes.extend_from_slice(&size.x.to_le_bytes());
                bytes.extend_from_slice(&size.y.to_le_bytes());
                bytes.extend_from_slice(image.data.as_deref().unwrap_or_default());
                let tmp = format!("{path}.tmp");
                std::fs::write(&tmp, bytes).unwrap();
                std::fs::rename(tmp, &path).unwrap();
            });
        } else {
            screenshot.observe(save_to_disk(path));
        }
    }
    let last = offscreen.1.iter().max().copied().unwrap_or(0);
    let written = offscreen
        .1
        .iter()
        .all(|&f| std::path::Path::new(&path_of(f)).exists());
    if f > last && (written || f > last + 600) {
        exit.write(AppExit::Success);
    }
}

/// Applies the page's controls to the camera.
/// The showroom floor's blurred reflections of the car and the room. Not on the paint,
/// smoother, where the lamps' reflections sparkle.
fn studio_reflections() -> bevy::pbr::ScreenSpaceReflections {
    bevy::pbr::ScreenSpaceReflections {
        min_perceptual_roughness: 0.15..0.2,
        max_perceptual_roughness: 0.4..0.5,
        // Deep enough that rays from the floor into the car's hidden underside hit the body,
        // rather than missing and reflecting the light ceiling.
        thickness: 5.0,
        ..default()
    }
}

fn apply_controls(
    mut commands: Commands,
    camera: Single<Entity, With<Camera3d>>,
    scene: Res<Scene>,
    mut car_paint: ResMut<CarPaint>,
) {
    let Some(c) = CONTROLS.lock().unwrap().take() else {
        return;
    };
    let metallic = c.metallic == 1;
    if car_paint.metallic != metallic {
        car_paint.metallic = metallic;
    }
    let mut entity = commands.entity(*camera);
    if *scene != Scene::Points {
        if c.taa == 1 {
            entity.insert(bevy::anti_alias::taa::TemporalAntiAliasing::default());
        } else {
            entity.remove::<bevy::anti_alias::taa::TemporalAntiAliasing>();
        }
    }
    entity.remove::<(LensFlare, Bloom)>();
    // Only the showroom shades deferred, which screen-space reflections need.
    if *scene == Scene::Studio {
        if c.ssr == 1 {
            entity.insert(studio_reflections());
        } else {
            entity.remove::<bevy::pbr::ScreenSpaceReflections>();
        }
    }
    match c.mode {
        0 => {
            let mut flare = lens_flare_from_env(*scene);
            flare.intensity = c.intensity;
            flare.halo = c.halo;
            flare.ghost_intensity = c.ghosts;
            match c.blades {
                100 => flare.aperture = Aperture::human_pupil(),
                101 => flare.aperture = Aperture::reflector(),
                n => flare.aperture.blades = n,
            }
            flare.aperture = flare.aperture.clone().with_dust(c.dust);
            flare.lens = match c.lens {
                1 => LensDesign::cooke_triplet(),
                2 => LensDesign::tessar(),
                3 => LensDesign::wide_angle_24mm(),
                4 => LensDesign::telephoto_180mm(),
                5 => LensDesign::human_eye(),
                _ => LensDesign::double_gauss(),
            };
            flare.f_number = c.f_number;
            flare.resolution = c.resolution;
            flare.fireflies = match c.fireflies {
                1 => Fireflies::Clamp,
                2 => Fireflies::Bloom,
                _ => Fireflies::Off,
            };
            entity.insert(flare);
        }
        1 => {
            entity.insert(Bloom::NATURAL);
        }
        3 => {
            entity.insert(LensFlare::bevy_bloom());
        }
        _ => {}
    }
}

/// The vertical field of view that keeps at least 50 degrees across a view of this shape, as for
/// a phone held upright, where `fov` alone would cut the subject off at the sides.
fn fov_to_fit(fov: f32, aspect: f32) -> f32 {
    let across = 25f32.to_radians().tan();
    fov.max(2.0 * (across / aspect.max(0.1)).atan())
}

/// Applies [`fov_to_fit`] as the page changes shape.
fn fit_width(mut cameras: Query<&mut Projection>, mut base: Local<Option<f32>>) {
    for mut projection in &mut cameras {
        let Projection::Perspective(lens) = &*projection else {
            continue;
        };
        let fov = fov_to_fit(*base.get_or_insert(lens.fov), lens.aspect_ratio);
        // Only on a change: the ghosts' kernels are rebuilt for each field of view.
        if (fov - lens.fov).abs() > 1e-3
            && let Projection::Perspective(lens) = &mut *projection
        {
            lens.fov = fov;
        }
    }
}

fn report_frame_time(diagnostics: Res<bevy::diagnostic::DiagnosticsStore>) {
    if let Some(ms) = diagnostics
        .get(&bevy::diagnostic::FrameTimeDiagnosticsPlugin::FRAME_TIME)
        .and_then(|d| d.smoothed())
    {
        *FRAME_MS.lock().unwrap() = ms;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever is asked for, an orbiting camera stays in its box and out of the scene's objects.
    #[test]
    fn orbits_stay_in_the_scene() {
        // The car; the row of buildings, across its whole width; the sources and the card.
        let solid = |scene| match scene {
            Scene::Studio => (Vec3::new(-1.0, 0.0, -2.3), Vec3::new(1.0, 1.4, 2.3)),
            Scene::Neon => (Vec3::new(-26.0, 1.0, -3.3), Vec3::new(26.8, 8.2, 3.9)),
            _ => (Vec3::new(-3.1, -1.7, -0.6), Vec3::new(3.3, 1.9, 0.1)),
        };
        for scene in [Scene::Studio, Scene::Neon, Scene::Points] {
            let limits = orbit_limits(scene).unwrap();
            let (low, high) = solid(scene);
            for yaw in -40..=40 {
                for pitch in -20..=20 {
                    for distance in [0.0, 3.0, 5.0, 8.0, 12.0, 1000.0] {
                        let asked = Vec3::new(yaw as f32 * 0.1, pitch as f32 * 0.1, distance);
                        let p = limits.position(limits.clamp(asked));
                        let (min, max) = limits.bounds;
                        assert!(
                            p.cmpge(min - 1e-3).all() && p.cmple(max + 1e-3).all(),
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

    #[test]
    fn narrow_views_widen() {
        let fov = 40f32.to_radians();
        assert_eq!(fov_to_fit(fov, 16.0 / 9.0), fov);
        let phone = fov_to_fit(fov, 390.0 / 700.0);
        let across = 2.0 * ((phone * 0.5).tan() * 390.0 / 700.0).atan();
        assert!((across.to_degrees() - 50.0).abs() < 0.01);
    }

    /// Each scene opens on its own framing, not one moved by the limits.
    #[test]
    fn opening_views_are_within_the_limits() {
        for (scene, start) in [
            (Scene::Studio, studio_camera(0.0)),
            (Scene::Neon, model_camera(&model_scene(Scene::Neon), 0.0)),
            (Scene::Points, Transform::from_xyz(0.0, 0.0, 10.0)),
        ] {
            let limits = orbit_limits(scene).unwrap();
            let offset = start.translation - limits.target;
            let d = offset.normalize();
            let view = Vec3::new(d.x.atan2(d.z), d.y.asin(), offset.length());
            assert!(
                limits.clamp(view).distance(view) < 1e-3,
                "{scene:?}: {view}"
            );
        }
        for (scene, p) in [
            (Scene::Sun, sun_camera(0.0).translation),
            (Scene::Night, Vec3::new(-1.5, 1.6, 6.0)),
        ] {
            let (min, max) = fly_bounds(scene);
            assert!(p.cmpge(min).all() && p.cmple(max).all(), "{scene:?}: {p}");
        }
    }
}
