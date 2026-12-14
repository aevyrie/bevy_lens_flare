//! Evaluation scenes for the lens flare plugin.
//!
//! Scenes (`LF_SCENE`): `points` (HDR point sources on black, for measuring the convolution),
//! `sun` (a low sun through an earth atmosphere, behind pillars), `night` (a street of lamps),
//! `car` (the sun scene with two red cars: one lacquered, one bare metal), `garage` (the cars in
//! a dark building, lit by a shaft of sun through the roof), `studio` (a BMW M3 under studio
//! lights; `LF_ANIMATE=1` plays a sequence of camera shots), `city` (a ruined street with a low
//! sun), `neon` (a neon-signed building at night), `arcade` (a tavern lit by fire and lamps).
//! `LF_ANIMATE=1` moves the point sources, or moves the camera.
//!
//! The downloaded scenes are under `assets/scenes/` (not in the repository), from Sketchfab, all
//! CC-BY 4.0: "[FREE] BMW M3 E30" by Martin Trafas, "Postwar City - Exterior
//! Scene" by Aurélien Martel, "HW 4 Cyberpunk Sci-fi Building" by Eh, "Medieval Arcade" by
//! dark_igorek. The city's materials are converted from specular-glossiness with
//! `tools/specgloss_to_metalrough.py`.
//!
//! - `LF_PLAY=1`: interactive, in a window: drag with the left button to look, WASD to fly, Q E
//!   down and up, Shift faster, scroll to change speed. The web build is always interactive,
//!   takes its scene from the page's `?scene=`, and takes its settings from the page's controls
//!   through [`set_controls`].
//! - Otherwise renders offscreen and saves `out/<tag>-fNNN.png` at the frames in `LF_SHOTS`
//!   (comma separated, ranges like `60-90`), then exits. `LF_TAG` names the files.
//! - `LF_HDR=1`: saves the linear image before tonemapping as raw half floats
//!   (`.hdr16`: width and height as little-endian u32, then RGBA f16 rows).
//! - `LF_OFF=1`: no lens flare. `LF_BLOOM=1`: Bevy's `Bloom::NATURAL` instead.
//! - `LF_HEADLESS=1`: no window.
//! - `LF_INTENSITY`, `LF_BLADES`, `LF_GHOSTS` (ghost brightness), `LF_FNUMBER`, `LF_RES`,
//!   `LF_STARBURST`, `LF_HALO`, `LF_ROUNDNESS`, `LF_DUST`: settings.
//! - `LF_SIZE=WxH`: offscreen size, 1920x1080 by default.
//! - `LF_TIMING=1`: log the GPU time of the lens flare's compute pass every 120 frames.

use bevy::{
    camera::{Exposure, RenderTarget},
    core_pipeline::tonemapping::Tonemapping,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    light::{
        Atmosphere, AtmosphereEnvironmentMapLight, GeneratedEnvironmentMapLight, SunDisk,
        atmosphere::ScatteringMedium, light_consts::lux,
    },
    pbr::AtmosphereSettings,
    post_process::bloom::Bloom,
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
    },
};
use bevy_lens_flare::{LensFlare, LensFlarePlugin};

#[derive(Resource, Clone, Copy, PartialEq, Eq, Debug)]
enum Scene {
    Points,
    Sun,
    Night,
    Car,
    Garage,
    Studio,
    City,
    Neon,
    Arcade,
}

impl Scene {
    fn from_name(name: &str) -> Self {
        match name {
            "points" => Scene::Points,
            "night" => Scene::Night,
            "car" => Scene::Car,
            "garage" => Scene::Garage,
            "studio" => Scene::Studio,
            "city" => Scene::City,
            "neon" => Scene::Neon,
            "arcade" => Scene::Arcade,

            _ => Scene::Sun,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Scene::Points => "points",
            Scene::Sun => "sun",
            Scene::Night => "night",
            Scene::Car => "car",
            Scene::Garage => "garage",
            Scene::Studio => "studio",
            Scene::City => "city",
            Scene::Neon => "neon",
            Scene::Arcade => "arcade",
        }
    }
}

fn env<T: std::str::FromStr>(key: &str) -> Option<T> {
    std::env::var(key).ok().and_then(|v| v.parse().ok())
}

fn flag(key: &str) -> bool {
    std::env::var(key).is_ok_and(|v| !v.is_empty() && v != "0")
}

/// The web page picks the scene with `?scene=<name>`; switching scenes reloads the page.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(inline_js = "
export function scene_query() { return new URLSearchParams(location.search).get('scene') || ''; }
")]
extern "C" {
    fn scene_query() -> String;
}

/// What the web page's controls ask for: see [`set_controls`].
#[derive(Clone, Copy)]
struct Controls {
    /// 0: lens flare, 1: Bevy's bloom, 2: neither.
    mode: u32,
    intensity: f32,
    halo: f32,
    ghosts: f32,
    /// Fewer than 3 is a round aperture.
    blades: u32,
    f_number: f32,
    resolution: u32,
}

/// The page's latest controls, not yet applied.
static CONTROLS: std::sync::Mutex<Option<Controls>> = std::sync::Mutex::new(None);
/// The smoothed frame time, in milliseconds, for the page to show.
static FRAME_MS: std::sync::Mutex<f64> = std::sync::Mutex::new(0.0);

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
) {
    *CONTROLS.lock().unwrap() = Some(Controls {
        mode,
        intensity,
        halo,
        ghosts,
        blades,
        f_number,
        resolution,
    });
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
                std::time::Duration::from_secs_f64(1.0 / 60.0),
            ));
    } else if web {
        plugins = plugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    canvas: Some("#bevy".into()),
                    fit_canvas_to_parent: true,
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
    let mut app = App::new();
    app.add_plugins((
        plugins,
        // Natively, read the shader from the source tree, so shader edits need only a restart.
        LensFlarePlugin {
            shader_path: (!web).then(|| "lens_flare.wesl".into()),
        },
    ))
    .insert_resource(scene)
    .insert_resource(ClearColor(Color::BLACK))
    .insert_resource(GlobalAmbientLight::NONE)
    .insert_resource(Frame::default())
    .add_systems(Startup, (setup_camera, setup_scene).chain())
    .add_systems(Update, (count_frames, animate, scale_emissive, polish_car));
    if play {
        app.add_plugins(bevy::diagnostic::FrameTimeDiagnosticsPlugin::default())
            .add_systems(Update, (apply_controls, report_frame_time, fly));
    } else {
        app.add_systems(Update, capture);
    }
    app.run();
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
    // Pipelines compile in the render world, so give them a fixed number of frames after the
    // assets load.
    if frame.started.is_none() && frame.count >= 120 && frame.count >= loaded_at + 90 {
        frame.started = Some(frame.count);
    }
}

/// Marks a scene whose frames don't count until it has loaded.
#[derive(Component)]
struct Loading;

fn lens_flare_from_env() -> LensFlare {
    let mut flare = LensFlare::default();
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
        flare.aperture.dust = v;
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

fn setup_camera(mut commands: Commands, scene: Res<Scene>, mut images: ResMut<Assets<Image>>) {
    let hdr = flag("LF_HDR");
    let mut camera = commands.spawn((
        Camera3d::default(),
        if hdr {
            Tonemapping::None
        } else {
            Tonemapping::AcesFitted
        },
        Projection::Perspective(PerspectiveProjection {
            fov: 40f32.to_radians(),
            ..default()
        }),
        Msaa::Off,
    ));
    // SMAA, after tonemapping. Not Bevy's TAA: it averages frames in a compressed space
    // (x / (1 + x)), which squashes a glint far above white to about 1, so the glints would lose
    // the light that flares. The point sources are measured, so they are left exact.
    if *scene != Scene::Points {
        camera.insert(bevy::anti_alias::smaa::Smaa::default());
    }
    if flag("LF_BLOOM") {
        camera.insert(Bloom::NATURAL);
    } else if !flag("LF_OFF") {
        camera.insert(lens_flare_from_env());
    }
    match *scene {
        Scene::Points => {
            camera.insert((Transform::from_xyz(0.0, 0.0, 10.0), Exposure { ev100: 9.7 }));
        }
        Scene::Sun => {
            camera.insert((
                sun_camera(0.0),
                Exposure { ev100: 14.0 },
                AtmosphereSettings::default(),
                AtmosphereEnvironmentMapLight::default(),
            ));
        }
        Scene::Car => {
            camera.insert((
                car_camera(0.0),
                Exposure { ev100: 14.0 },
                AtmosphereSettings::default(),
                AtmosphereEnvironmentMapLight::default(),
            ));
        }
        Scene::Garage => {
            camera.insert((car_camera(0.0), Exposure { ev100: 11.0 }));
        }
        Scene::City | Scene::Neon | Scene::Arcade => {
            let model = model_scene(*scene);
            camera.insert((model_camera(&model, 0.0), Exposure { ev100: model.ev100 }));
            if model.sky {
                camera.insert((
                    AtmosphereSettings::default(),
                    AtmosphereEnvironmentMapLight::default(),
                ));
            }
        }
        Scene::Studio => {
            let cubemap = images.add(studio_cubemap(512));
            camera.insert((
                studio_camera(0.0),
                Exposure { ev100: 14.0 },
                GeneratedEnvironmentMapLight {
                    environment_map: cubemap,
                    intensity: STUDIO_RADIANCE,
                    ..default()
                },
            ));
        }
        Scene::Night => {
            camera.insert((
                Transform::from_xyz(-1.5, 1.6, 6.0)
                    .looking_to(Vec3::new(0.15, -0.02, -1.0), Vec3::Y),
                Exposure { ev100: 5.0 },
            ));
        }
    }
    // Interactive (and always on the web): render to the window and fly.
    if cfg!(target_arch = "wasm32") || flag("LF_PLAY") {
        camera.insert(Fly::default());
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
    commands.insert_resource(Offscreen(target, shot_list()));
}

/// A smooth fly camera: looking and moving ease toward the input rather than snapping.
#[derive(Component)]
struct Fly {
    /// The view's yaw and pitch, and the yaw and pitch it eases toward, in radians; `None` until
    /// read from the transform.
    look: Option<(Vec2, Vec2)>,
    velocity: Vec3,
    /// Metres per second at walking pace.
    speed: f32,
}

impl Default for Fly {
    fn default() -> Self {
        Self {
            look: None,
            velocity: Vec3::ZERO,
            speed: 3.0,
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
            target.y = target.y.clamp(-1.5, 1.5);
        }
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
        let mut wanted = transform.rotation * input.normalize_or_zero();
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
        transform.translation += fly.velocity * dt;
    }
}

/// Marks lights that move, with their phase.
#[derive(Component)]
struct Swing(f32);

fn setup_scene(
    mut commands: Commands,
    scene: Res<Scene>,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut media: ResMut<Assets<ScatteringMedium>>,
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
            for (i, (position, color)) in sources.into_iter().enumerate() {
                commands.spawn((
                    Mesh3d(sphere.clone()),
                    MeshMaterial3d(emissive(&mut materials, color)),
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
        Scene::Sun | Scene::Car => {
            commands.spawn(Atmosphere::earth(
                media.add(ScatteringMedium::earth(256, 256)),
            ));
            commands.spawn((
                DirectionalLight {
                    illuminance: lux::RAW_SUNLIGHT,
                    shadow_maps_enabled: true,
                    ..default()
                },
                // Sun: low, to the right of the view's centre. Car: to the right and behind the
                // camera, out of view, so the only flare is from the glints off the cars.
                Transform::default().looking_to(
                    if *scene == Scene::Car {
                        CAR_SUN
                    } else {
                        Vec3::new(-0.42, -0.09, 1.0)
                    },
                    Vec3::Y,
                ),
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
            let metal = materials.add(StandardMaterial {
                base_color: Color::srgb(0.9, 0.9, 0.92),
                metallic: 1.0,
                perceptual_roughness: 0.15,
                ..default()
            });
            if *scene == Scene::Sun {
                commands.spawn((
                    Mesh3d(meshes.add(Sphere::new(0.8).mesh().uv(64, 32))),
                    MeshMaterial3d(metal),
                    Transform::from_xyz(-2.0, 0.8, 2.0),
                ));
            } else {
                spawn_cars(&mut commands, &mut meshes, &mut materials);
            }
        }
        Scene::Studio => {
            commands.spawn((
                WorldAssetRoot(
                    asset_server
                        .load(GltfAssetLabel::Scene(0).from_asset("scenes/free_bmw_m3_e30.glb")),
                ),
                Loading,
            ));
            // A near-black matte floor. Any gloss on it mirrors the strip lights, which washes it
            // grey.
            commands.spawn((
                Mesh3d(meshes.add(Plane3d::default().mesh().size(60.0, 60.0))),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::srgb(0.004, 0.004, 0.0045),
                    perceptual_roughness: 0.8,
                    reflectance: 0.0,
                    ..default()
                })),
            ));
            // Small, hard lights, whose sharp highlights on the clear coat and chrome are the
            // glints that flare. A spot high to the front left, aimed at the car, casts its
            // shadow; three bare bulbs around it don't.
            for (x, y, z) in [(-3.0, 3.5, -3.0), (3.5, 2.5, -4.5), (1.0, 4.5, 5.0)] {
                commands.spawn((
                    PointLight {
                        intensity: 1.0e8,
                        radius: 0.01,
                        range: 60.0,
                        ..default()
                    },
                    Transform::from_xyz(x, y, z),
                ));
            }
            commands.spawn((
                SpotLight {
                    intensity: 1.0e7,
                    radius: 0.01,
                    range: 60.0,
                    outer_angle: 0.35,
                    inner_angle: 0.25,
                    shadow_maps_enabled: true,
                    ..default()
                },
                Transform::from_xyz(-5.0, 6.0, 7.0).looking_at(Vec3::new(0.0, 0.6, 0.0), Vec3::Y),
            ));
        }
        Scene::City | Scene::Neon | Scene::Arcade => {
            let model = model_scene(*scene);
            if let Some(sun) = model.sun {
                commands.spawn((
                    DirectionalLight {
                        illuminance: lux::RAW_SUNLIGHT,
                        shadow_maps_enabled: true,
                        ..default()
                    },
                    Transform::default().looking_to(vec3_env("LF_SUN").unwrap_or(sun), Vec3::Y),
                    SunDisk::EARTH,
                ));
            }
            if model.sky {
                commands.spawn(Atmosphere::earth(
                    media.add(ScatteringMedium::earth(256, 256)),
                ));
            }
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
        Scene::Garage => {
            commands.spawn((
                DirectionalLight {
                    illuminance: lux::RAW_SUNLIGHT,
                    shadow_maps_enabled: true,
                    ..default()
                },
                Transform::default().looking_to(CAR_SUN, Vec3::Y),
            ));
            // Dim light from the building's dark interior, standing in for bounced light.
            commands.insert_resource(GlobalAmbientLight {
                brightness: 300.0,
                ..default()
            });
            spawn_garage(&mut commands, &mut meshes, &mut materials);
            spawn_cars(&mut commands, &mut meshes, &mut materials);
        }
        Scene::Night => {
            let ground = materials.add(StandardMaterial {
                base_color: Color::srgb(0.12, 0.12, 0.13),
                perceptual_roughness: 0.35,
                ..default()
            });
            commands.spawn((
                Mesh3d(meshes.add(Plane3d::default().mesh().size(200.0, 200.0))),
                MeshMaterial3d(ground),
            ));
            let post = meshes.add(Cylinder::new(0.06, 4.0));
            let bulb = meshes.add(Sphere::new(0.12).mesh().uv(24, 12));
            let metal = materials.add(StandardMaterial {
                base_color: Color::srgb(0.2, 0.2, 0.22),
                ..default()
            });
            for side in [-1.0f32, 1.0] {
                for i in 0..8 {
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
            for x in [0.5f32, 1.9] {
                commands.spawn((
                    Mesh3d(meshes.add(Sphere::new(0.09).mesh().uv(16, 8))),
                    MeshMaterial3d(headlight.clone()),
                    Transform::from_xyz(x, 0.7, -20.0),
                ));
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
    if !flag("LF_ANIMATE") {
        return;
    }
    let t = f as f32 / 60.0;
    match *scene {
        Scene::Points => {
            for (mut transform, swing) in &mut swings {
                transform.translation.x += 0.01 * (t * 0.7 + swing.0).sin();
            }
        }
        Scene::Car => {
            for mut transform in &mut cameras {
                *transform = car_camera(t);
            }
        }
        Scene::Studio => {
            for mut transform in &mut cameras {
                *transform = studio_camera(t);
            }
        }
        // Slower, and through the spot the flat panels reflect the sun to, at 2.5 s.
        Scene::Garage => {
            for mut transform in &mut cameras {
                *transform = car_camera(0.4 * (t - 2.5));
            }
        }
        Scene::City | Scene::Neon | Scene::Arcade => {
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

/// The direction of the car scene's sunlight: from behind the camera and to its right, so the sun
/// is out of view.
const CAR_SUN: Vec3 = Vec3::new(-0.8, -0.45, -0.35);

/// The sun scene's camera at `t` seconds: it walks left past the colonnade, so the sun passes
/// behind the pillars.
fn sun_camera(t: f32) -> Transform {
    Transform::from_xyz(-0.8 * t, 1.7, 9.0).looking_to(Vec3::new(0.15, 0.1, -1.0), Vec3::Y)
}

/// A closed concrete building around the cars, with a hole in its roof placed so the sun shines
/// through onto both cars and their flat panels.
fn spawn_garage(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let concrete = materials.add(StandardMaterial {
        base_color: Color::srgb(0.35, 0.34, 0.32),
        perceptual_roughness: 0.9,
        ..default()
    });
    let asphalt = materials.add(StandardMaterial {
        base_color: Color::srgb(0.08, 0.08, 0.08),
        perceptual_roughness: 0.9,
        ..default()
    });
    // (min, max) corners of each slab.
    let (x0, x1, z0, z1, top) = (-12.0, 12.0, -6.0, 15.0, 4.0);
    let (hx0, hx1, hz0, hz1) = (5.0, 10.5, 3.0, 7.0);
    let mut slab = |min: Vec3, max: Vec3| {
        (
            Mesh3d(meshes.add(Cuboid::from_size(max - min))),
            Transform::from_translation((min + max) * 0.5),
        )
    };
    commands.spawn((
        slab(Vec3::new(x0, -0.1, z0), Vec3::new(x1, 0.0, z1)),
        MeshMaterial3d(asphalt),
    ));
    for (min, max) in [
        // Walls.
        (Vec3::new(x0 - 0.3, 0.0, z0), Vec3::new(x0, top, z1)),
        (Vec3::new(x1, 0.0, z0), Vec3::new(x1 + 0.3, top, z1)),
        (Vec3::new(x0, 0.0, z0 - 0.3), Vec3::new(x1, top, z0)),
        (Vec3::new(x0, 0.0, z1), Vec3::new(x1, top, z1 + 0.3)),
        // The roof, in four pieces around the hole.
        (Vec3::new(x0, top, z0), Vec3::new(x1, top + 0.3, hz0)),
        (Vec3::new(x0, top, hz1), Vec3::new(x1, top + 0.3, z1)),
        (Vec3::new(x0, top, hz0), Vec3::new(hx0, top + 0.3, hz1)),
        (Vec3::new(hx1, top, hz0), Vec3::new(x1, top + 0.3, hz1)),
    ] {
        commands.spawn((slab(min, max), MeshMaterial3d(concrete.clone())));
    }
}

/// A scene built around a downloaded model (see the crate docs for sources and credits).
struct ModelScene {
    /// Under `assets/`.
    path: &'static str,
    scale: f32,
    /// Sunlight direction, if the scene has a sun.
    sun: Option<Vec3>,
    /// An earth atmosphere for the sky.
    sky: bool,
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

fn model_scene(scene: Scene) -> ModelScene {
    match scene {
        // A ruined street with the sun low between the buildings.
        Scene::City => ModelScene {
            path: "scenes/postwar_city_-_exterior_scene.mr.glb",
            scale: 1.0,
            sun: Some(Vec3::new(0.3, -0.12, 1.0)),
            sky: true,
            ambient: 0.0,
            ev100: 14.0,
            emissive: 1.0,
            from: (Vec3::new(0.0, -12.0, 20.0), Vec3::new(0.0, -10.0, -30.0)),
            to: (Vec3::new(6.0, -12.0, 20.0), Vec3::new(4.0, -10.0, -30.0)),
            period: 16.0,
        },
        // A neon-signed building at night.
        Scene::Neon => ModelScene {
            path: "scenes/hw_4_cyberpunk_sci-fi_building.glb",
            scale: 1.0,
            sun: None,
            sky: false,
            ambient: 5.0,
            ev100: 4.0,
            emissive: 3000.0,
            from: (Vec3::new(-6.0, 4.0, 12.0), Vec3::new(0.0, 4.5, 0.0)),
            to: (Vec3::new(6.0, 4.0, 12.0), Vec3::new(0.0, 4.5, 0.0)),
            period: 16.0,
        },
        // A tavern arcade lit by its fire, lamps and stained glass.
        _ => ModelScene {
            path: "scenes/medieval_arcade.glb",
            scale: 1.0,
            sun: None,
            sky: false,
            ambient: 5.0,
            ev100: 5.0,
            emissive: 2000.0,
            from: (Vec3::new(4.0, 2.5, 6.0), Vec3::new(-1.0, 1.5, 0.0)),
            to: (Vec3::new(-1.0, 2.5, 7.0), Vec3::new(-2.0, 1.5, 0.0)),
            period: 16.0,
        },
    }
}

/// Readies the studio's car for a beauty shot: glossy red metallic paint under a thin clear
/// coat. The metal's glints are red and reflect about half the light, against the clear coat's
/// 4%, so when they are sharp they outshine the coat's white ones and the stars are red.
fn polish_car(
    parts: Query<
        (
            &bevy::gltf::GltfMaterialName,
            &MeshMaterial3d<StandardMaterial>,
        ),
        Added<bevy::gltf::GltfMaterialName>,
    >,
    mut materials: ResMut<Assets<StandardMaterial>>,
    scene: Res<Scene>,
) {
    if *scene != Scene::Studio {
        return;
    }
    for (name, material) in &parts {
        if name.0 == "BMW_E30_M3_PAINT"
            && let Some(mut paint) = materials.get_mut(&material.0)
        {
            paint.base_color = Color::linear_rgb(0.55, 0.018, 0.012);
            paint.perceptual_roughness = 0.12;
            paint.metallic = 1.0;
            paint.metallic_roughness_texture = None;
            paint.clearcoat = 0.25;
            paint.clearcoat_perceptual_roughness = 0.05;
        }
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

/// The studio environment's radiance scale, in cd/m², for a cubemap value of 1: the strip
/// lights' brightness, about 90 times the exposure's white. The car's metallic paint has no
/// diffuse light, so it shows only these reflections: bright lines running over its curves,
/// against a black studio.
const STUDIO_RADIANCE: f32 = 600_000.0;

/// A black studio with softboxes, as a cubemap of `size` texels a side: two long strips overhead
/// along the car, a tall strip to its right, and a wide, dimmer box to its left. Their
/// reflections are the bands of light that run over the car's curves.
fn studio_cubemap(size: u32) -> Image {
    use bevy::render::render_resource::{
        Extent3d, TextureDimension, TextureViewDescriptor, TextureViewDimension,
    };
    // Soft edges, so that the filtered cubemap doesn't alias.
    let smooth = |a: f32, b: f32, x: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let radiance = |d: Vec3| -> f32 {
        let mut value = if d.y < 0.0 { 0.0002 } else { 0.0001 };
        if d.y > 0.05 {
            let p = Vec2::new(d.x, d.z) / d.y;
            let strip = |x: f32| 1.0 - smooth(0.05, 0.08, x.abs());
            value += (strip(p.x - 0.45) + strip(p.x + 0.45)) * (1.0 - smooth(1.4, 1.7, p.y.abs()));
        }
        if d.x > 0.05 {
            let q = Vec2::new(d.z, d.y) / d.x;
            value += (1.0 - smooth(0.035, 0.06, (q.x + 0.3).abs()))
                * smooth(-0.15, -0.05, q.y)
                * (1.0 - smooth(1.1, 1.25, q.y));
        }
        if d.x < -0.05 {
            let q = Vec2::new(d.z, d.y) / -d.x;
            value += 0.25
                * (1.0 - smooth(0.45, 0.55, q.x.abs()))
                * smooth(0.3, 0.4, q.y)
                * (1.0 - smooth(0.75, 0.85, q.y));
        }
        value
    };
    let mut data = Vec::with_capacity((size * size * 6 * 16) as usize);
    for face in 0..6 {
        for y in 0..size {
            for x in 0..size {
                let u = 2.0 * (x as f32 + 0.5) / size as f32 - 1.0;
                let v = 2.0 * (y as f32 + 0.5) / size as f32 - 1.0;
                // Face order and orientation as WebGPU samples a cube texture.
                let d = match face {
                    0 => Vec3::new(1.0, -v, -u),
                    1 => Vec3::new(-1.0, -v, u),
                    2 => Vec3::new(u, 1.0, v),
                    3 => Vec3::new(u, -1.0, -v),
                    4 => Vec3::new(u, -v, 1.0),
                    _ => Vec3::new(-u, -v, -1.0),
                }
                .normalize();
                let r = radiance(d);
                for c in [r, r, r, 1.0] {
                    data.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba32Float,
        default(),
    );
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    image
}

/// The studio's camera at `t` seconds: a sequence of shots, each with its own slow move, cut
/// together.
fn studio_camera(t: f32) -> Transform {
    const SHOT: f32 = 4.5;
    let shot = (t / SHOT) as u32 % 5;
    let s = (t % SHOT) / SHOT;
    // Ease in and out, so moves start and stop gently.
    let e = s * s * (3.0 - 2.0 * s);
    let look = |from: Vec3, at: Vec3| Transform::from_translation(from).looking_at(at, Vec3::Y);
    match shot {
        // Low along the flank, tracking from the nose to the tail.
        0 => {
            let z = 2.4 - 4.6 * e;
            look(Vec3::new(3.4, 0.4, z), Vec3::new(0.0, 0.5, z - 0.8))
        }
        // Push in on the front three-quarter.
        1 => look(
            Vec3::new(3.6, 1.0, 5.6).lerp(Vec3::new(2.4, 0.7, 4.0), e),
            Vec3::new(0.2, 0.5, 1.6),
        ),
        // Crane up over the roof from the left side.
        2 => look(
            Vec3::new(-4.2, 0.6 + 2.6 * e, 0.8),
            Vec3::new(0.0, 0.7, 0.1),
        ),
        // Orbit around the rear three-quarter.
        3 => {
            let a = (200.0 + 40.0 * e).to_radians();
            look(
                Vec3::new(5.0 * a.sin(), 0.6, 5.0 * a.cos()),
                Vec3::new(0.0, 0.55, -0.8),
            )
        }
        // Low and wide in front, pulling back.
        _ => look(
            Vec3::new(0.6, 0.3, 5.0).lerp(Vec3::new(0.9, 0.45, 8.5), e),
            Vec3::new(0.0, 0.55, 0.0),
        ),
    }
}

/// The car scene's camera at `t` seconds: it dollies to the right at 1 m/s, looking at the cars.
fn car_camera(t: f32) -> Transform {
    Transform::from_xyz(-2.5 + t, 1.25, 10.0).looking_at(Vec3::new(1.5, 0.9, 0.0), Vec3::Y)
}

/// Two red cars in the sun: one with clear lacquer over red metallic paint, as real car paint is,
/// whose glint is white; one bare red metal, whose glint is red.
fn spawn_cars(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let lacquered = materials.add(StandardMaterial {
        base_color: Color::srgb(0.75, 0.04, 0.03),
        metallic: 1.0,
        perceptual_roughness: 0.35,
        clearcoat: 1.0,
        clearcoat_perceptual_roughness: 0.03,
        ..default()
    });
    let bare = materials.add(StandardMaterial {
        base_color: Color::srgb(0.75, 0.04, 0.03),
        metallic: 1.0,
        perceptual_roughness: 0.08,
        ..default()
    });
    let bare_panel = bare.clone();
    let tyre = materials.add(StandardMaterial {
        base_color: Color::srgb(0.03, 0.03, 0.03),
        perceptual_roughness: 0.8,
        ..default()
    });
    let ball = meshes.add(Sphere::new(1.0).mesh().uv(96, 48));
    let wheel = meshes.add(Cylinder::new(0.33, 0.25));
    for (paint, position, yaw) in [
        (lacquered, Vec3::new(0.0, 0.0, 3.5), 0.15),
        (bare, Vec3::new(3.4, 0.0, 1.0), -0.25),
    ] {
        commands
            .spawn((
                Transform::from_translation(position).with_rotation(Quat::from_rotation_y(yaw)),
                Visibility::default(),
            ))
            .with_children(|car| {
                car.spawn((
                    Mesh3d(ball.clone()),
                    MeshMaterial3d(paint.clone()),
                    Transform::from_xyz(0.0, 0.65, 0.0).with_scale(Vec3::new(2.2, 0.5, 0.9)),
                ));
                car.spawn((
                    Mesh3d(ball.clone()),
                    MeshMaterial3d(paint.clone()),
                    Transform::from_xyz(-0.15, 1.05, 0.0).with_scale(Vec3::new(1.1, 0.42, 0.75)),
                ));
                for (x, z) in [(-1.3, -0.8), (-1.3, 0.8), (1.3, -0.8), (1.3, 0.8)] {
                    car.spawn((
                        Mesh3d(wheel.clone()),
                        MeshMaterial3d(tyre.clone()),
                        Transform::from_xyz(x, 0.33, z)
                            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                    ));
                }
            });
    }
    // Flat panels reflect the whole sun disk, unlike the curved bodies, which reflect a sliver of
    // it. Each is turned to send the sun to the camera's starting point: a windshield, whose
    // glass reflects about 4% of every colour, and a bare red metal door panel.
    let glass = materials.add(StandardMaterial {
        base_color: Color::srgb(0.02, 0.02, 0.025),
        perceptual_roughness: 0.0,
        ..default()
    });
    let to_camera = |at: Vec3| (car_camera(0.0).translation - at).normalize();
    let to_sun = -CAR_SUN.normalize();
    let slab = meshes.add(Cuboid::new(0.7, 0.45, 0.02));
    for (paint, at) in [
        (glass, Vec3::new(0.85, 1.15, 3.75)),
        (bare_panel, Vec3::new(3.6, 0.7, 1.85)),
    ] {
        let normal = (to_sun + to_camera(at)).normalize();
        commands.spawn((
            Mesh3d(slab.clone()),
            MeshMaterial3d(paint),
            Transform::from_translation(at).with_rotation(Quat::from_rotation_arc(Vec3::Z, normal)),
        ));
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
fn apply_controls(mut commands: Commands, camera: Single<Entity, With<Camera3d>>) {
    let Some(c) = CONTROLS.lock().unwrap().take() else {
        return;
    };
    let mut entity = commands.entity(*camera);
    entity.remove::<(LensFlare, Bloom)>();
    match c.mode {
        0 => {
            let mut flare = lens_flare_from_env();
            flare.intensity = c.intensity;
            flare.halo = c.halo;
            flare.ghost_intensity = c.ghosts;
            flare.aperture.blades = c.blades;
            flare.f_number = c.f_number;
            flare.resolution = c.resolution;
            entity.insert(flare);
        }
        1 => {
            entity.insert(Bloom::NATURAL);
        }
        _ => {}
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
