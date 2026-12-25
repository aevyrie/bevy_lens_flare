//! The web page's side of the example: what `web/index.html` calls, and the systems that apply it.
//!
//! The page calls in between frames, so what it sends waits in statics until the next frame.

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::PluginGroupBuilder,
    asset::AssetMetaCheck,
    diagnostic::{Diagnostic, DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    pbr::ScreenSpaceReflections,
    post_process::bloom::Bloom,
    prelude::*,
    render::camera::{MipBias, TemporalJitter},
    window::WindowResolution,
};
use bevy_lens_flare::{Fireflies, LensFlare};
use std::sync::{
    Mutex, PoisonError,
    atomic::{AtomicBool, Ordering},
};
use wasm_bindgen::prelude::wasm_bindgen;

use crate::{
    animation::Frame,
    controls::Gesture,
    scenes::{car::CarPaint, studio},
    settings::{AperturePreset, FlarePreset, FlareSettings, LensPreset, Scene, Settings},
};

pub fn plugin(app: &mut App) {
    app.add_plugins(FrameTimeDiagnosticsPlugin::default())
        .add_systems(PreUpdate, take_gesture)
        .add_systems(Update, (apply_controls, report));
}

/// Changes Bevy's plugins to draw to the page's canvas.
pub fn page(plugins: PluginGroupBuilder) -> PluginGroupBuilder {
    plugins
        .set(WindowPlugin {
            primary_window: Some(Window {
                canvas: Some("#bevy".into()),
                fit_canvas_to_parent: true,
                // Logical pixels are the canvas's own, one per device pixel. The page lays the
                // canvas out smaller, for one per CSS pixel, unless asked for all.
                resolution: WindowResolution::default().with_scale_factor_override(1.0),
                prevent_default_event_handling: true,
                ..default()
            }),
            ..default()
        })
        .set(AssetPlugin {
            meta_check: AssetMetaCheck::Never,
            ..default()
        })
}

#[wasm_bindgen(inline_js = "
export function query(key) { return new URLSearchParams(location.search).get(key) ?? undefined; }
")]
extern "C" {
    /// A query parameter of the page's address.
    pub fn query(key: &str) -> Option<String>;
}

/// The page's choice of effect.
#[wasm_bindgen]
#[derive(Clone, Copy)]
pub enum EffectChoice {
    LensFlare,
    BevyBloom,
    /// Bevy's bloom, done by FFT: [`LensFlare::bevy_bloom`].
    BloomByFft,
    Off,
}

/// The page's choice of [`Fireflies`].
#[wasm_bindgen]
#[derive(Clone, Copy)]
pub enum FirefliesChoice {
    Off,
    Clamp,
    Bloom,
}

/// The page's controls. The page sets every field by name.
#[wasm_bindgen]
#[derive(Clone, Copy)]
pub struct Controls {
    pub effect: EffectChoice,
    pub intensity: f32,
    pub halo: f32,
    pub ghost_intensity: f32,
    /// A preset aperture, or `None` for an iris of `blades` blades.
    pub aperture: Option<AperturePreset>,
    /// Fewer than 3 is a round aperture.
    pub blades: u32,
    pub f_number: f32,
    pub resolution: u32,
    pub lens: LensPreset,
    /// Dust on the front element, from 0 (clean) to 1.
    pub dust: f32,
    pub fireflies: FirefliesChoice,
    /// Temporal antialiasing.
    pub taa: bool,
    /// Screen-space reflections, in the showroom.
    pub reflections: bool,
    /// Metallic paint on the car.
    pub metallic: bool,
}

#[wasm_bindgen]
impl Controls {
    /// The page's controls as it opens.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        let flare = LensFlare::default();
        Self {
            effect: EffectChoice::LensFlare,
            intensity: flare.intensity,
            halo: flare.halo,
            ghost_intensity: flare.ghost_intensity,
            aperture: None,
            blades: flare.aperture.blades,
            f_number: flare.f_number,
            resolution: flare.resolution,
            lens: LensPreset::DoubleGauss,
            dust: 0.0,
            fireflies: FirefliesChoice::Off,
            taa: true,
            reflections: false,
            metallic: false,
        }
    }
}

/// The page's latest controls, not yet applied.
static CONTROLS: Mutex<Option<Controls>> = Mutex::new(None);

/// The page's touches since the last frame. The page reads them, in CSS pixels: [`Touches`] goes
/// on reporting a still finger's last movement, and gives positions in device pixels.
static GESTURE: Mutex<Gesture> = Mutex::new(Gesture {
    drag: Vec2::ZERO,
    pinch: 0.0,
    stick: Vec2::ZERO,
});

/// The smoothed frame time, in milliseconds.
static FRAME_MS: Mutex<f64> = Mutex::new(0.0);

/// Whether the scene has loaded and is on screen.
static SCENE_READY: AtomicBool = AtomicBool::new(false);

/// Changes the value in one of the statics above.
fn with<T, R>(value: &Mutex<T>, change: impl FnOnce(&mut T) -> R) -> R {
    change(&mut value.lock().unwrap_or_else(PoisonError::into_inner))
}

/// Called by the page whenever a control changes.
#[wasm_bindgen]
pub fn set_controls(controls: Controls) {
    with(&CONTROLS, |latest| *latest = Some(controls));
}

/// Called by the page as fingers move on the view: see [`Gesture`].
#[wasm_bindgen]
pub fn touch_view(drag_x: f32, drag_y: f32, pinch: f32) {
    with(&GESTURE, |gesture| {
        gesture.drag += Vec2::new(drag_x, drag_y);
        gesture.pinch += pinch;
    });
}

/// Called by the page as its stick moves: see [`Gesture::stick`].
#[wasm_bindgen]
pub fn touch_stick(right: f32, forward: f32) {
    with(&GESTURE, |gesture| {
        gesture.stick = Vec2::new(right, forward).clamp_length_max(1.0);
    });
}

/// Polled by the page for its loading bar, until it's true.
#[wasm_bindgen]
pub fn scene_ready() -> bool {
    SCENE_READY.load(Ordering::Relaxed)
}

/// Polled by the page.
#[wasm_bindgen]
pub fn frame_ms() -> f64 {
    with(&FRAME_MS, |ms| *ms)
}

fn take_gesture(mut gesture: ResMut<Gesture>) {
    *gesture = with(&GESTURE, |latest| {
        let taken = *latest;
        latest.drag = Vec2::ZERO;
        latest.pinch = 0.0;
        taken
    });
}

fn report(frame: Res<Frame>, diagnostics: Res<DiagnosticsStore>) {
    if frame.on_screen() {
        SCENE_READY.store(true, Ordering::Relaxed);
    }
    if let Some(smoothed) = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
        .and_then(Diagnostic::smoothed)
    {
        with(&FRAME_MS, |ms| *ms = smoothed);
    }
}

fn apply_controls(
    mut commands: Commands,
    camera: Single<Entity, With<Camera3d>>,
    settings: Res<Settings>,
    asset_server: Res<AssetServer>,
    mut paint: ResMut<CarPaint>,
) {
    let Some(controls) = with(&CONTROLS, Option::take) else {
        return;
    };
    if paint.metallic != controls.metallic {
        paint.metallic = controls.metallic;
    }
    let mut camera = commands.entity(*camera);
    if settings.scene != Scene::Points {
        if controls.taa {
            // Only if it is off: inserting it again would restart its history.
            camera.insert_if_new(TemporalAntiAliasing::default());
        } else {
            // With the jitter and mip bias it brought. Other effects may need its prepasses.
            camera.remove::<(TemporalAntiAliasing, TemporalJitter, MipBias)>();
        }
    }
    // Only the showroom shades deferred, which screen-space reflections need.
    if settings.scene == Scene::Studio {
        if controls.reflections {
            camera.insert(studio::reflections());
        } else {
            camera.remove::<ScreenSpaceReflections>();
        }
    }
    let flare = match controls.effect {
        EffectChoice::LensFlare => Some(
            controls
                .flare(&settings.flare)
                .build(settings.scene, &asset_server),
        ),
        EffectChoice::BloomByFft => Some(LensFlare::bevy_bloom()),
        EffectChoice::BevyBloom | EffectChoice::Off => None,
    };
    // Replaced in place while it is on: removing it drops its kernels, and the next frame would
    // stop to rebuild them.
    if let Some(flare) = flare {
        camera.insert(flare);
    } else {
        camera.remove::<LensFlare>();
    }
    if matches!(controls.effect, EffectChoice::BevyBloom) {
        camera.insert(Bloom::NATURAL);
    } else {
        camera.remove::<Bloom>();
    }
}

impl Controls {
    /// The page address's lens flare settings, with the page's controls in place of those it has
    /// controls for.
    fn flare(&self, settings: &FlareSettings) -> FlareSettings {
        FlareSettings {
            // The page chooses the camera, and has its own button for Bloom's look.
            preset: FlarePreset::Camera,
            intensity: Some(self.intensity),
            halo: Some(self.halo),
            ghost_intensity: Some(self.ghost_intensity),
            f_number: Some(self.f_number),
            resolution: Some(self.resolution),
            fireflies: Some(match self.fireflies {
                FirefliesChoice::Off => Fireflies::Off,
                FirefliesChoice::Clamp => Fireflies::Clamp,
                FirefliesChoice::Bloom => Fireflies::Bloom,
            }),
            lens: Some(self.lens),
            aperture: self.aperture,
            blades: self.aperture.is_none().then_some(self.blades),
            dust: Some(self.dust),
            ..settings.clone()
        }
    }
}
