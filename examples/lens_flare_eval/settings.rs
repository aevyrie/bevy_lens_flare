//! The example's settings, read once at startup: see the crate docs for what each one does.

use bevy::prelude::*;
use bevy_lens_flare::{Aperture, Coating, Fireflies, LensDesign, LensFlare};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::wasm_bindgen;

/// Every setting. A setting left as `None` keeps the default of what it sets.
#[derive(Resource, Clone, Debug)]
pub struct Settings {
    /// `LF_SCENE`.
    pub scene: Scene,
    /// `LF_POINT_SCALE`: scales the point sources' brightness.
    pub point_scale: f32,
    /// `LF_PILLARS`: whether the sun scene's camera slides close past the pillars.
    pub pillars: bool,
    /// `LF_SUNCAR`: whether the car is parked in the sun scene.
    pub sun_car: bool,
    /// `LF_METALLIC`: whether the car's paint is metallic.
    pub metallic: bool,
    /// `LF_LAMP`: the radius of the showroom lamps' lenses, in metres.
    pub lamp_radius: f32,
    /// `LF_SOFTBOX`: the luminance of a panel behind the car, as a multiple of the showroom's.
    pub softbox: Option<f32>,
    /// `LF_SPARKLE`: whether the night street's ground glints in single pixels.
    pub sparkle: bool,

    /// `LF_FOV`: the vertical field of view, in degrees.
    pub fov: f32,
    /// `LF_STOPS`: how many stops brighter than the scene's own exposure.
    pub stops: f32,
    /// `LF_TAA`: whether the camera has temporal antialiasing.
    pub taa: bool,
    /// `LF_DOF`: depth of field.
    pub depth_of_field: Option<Focus>,
    /// `LF_MOTION_BLUR` and the settings that go with it.
    pub motion_blur: Option<MotionBlurSettings>,
    /// `LF_CAM`: the camera's position.
    pub camera_position: Option<Vec3>,
    /// `LF_LOOK`: the point the camera looks at.
    pub camera_target: Option<Vec3>,

    /// `LF_ANIMATE`: whether the scene's own animation plays.
    pub animate: bool,
    /// `LF_T0`: the time that camera moves start from, in seconds.
    pub start_time: f32,
    /// `LF_PAN`.
    pub pan: Option<Pan>,
    /// `LF_DRIVE`.
    pub drive: Option<Drive>,
    /// `LF_GLINT`.
    pub glint: Option<Glint>,
    /// `LF_SINK`.
    pub sink: Option<Sink>,

    /// `LF_OFF`, `LF_BLOOM`: what spreads the light.
    pub effect: Effect,
    /// The lens flare's settings.
    pub flare: FlareSettings,

    /// What to capture, or `None` to run interactively.
    pub capture: Option<CaptureSettings>,
    /// `LF_TIMING`: whether to log the effect's GPU time.
    pub timing: bool,
}

/// The scene to show.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scene {
    Points,
    Sun,
    Night,
    Studio,
    Neon,
}

impl Scene {
    pub const ALL: [Self; 5] = [
        Self::Points,
        Self::Sun,
        Self::Night,
        Self::Studio,
        Self::Neon,
    ];

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|scene| scene.name() == name)
    }

    /// The scene's name in `LF_SCENE`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Points => "points",
            Self::Sun => "sun",
            Self::Night => "night",
            Self::Studio => "studio",
            Self::Neon => "neon",
        }
    }
}

/// What spreads the light.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Effect {
    /// [`LensFlare`].
    LensFlare,
    /// Bevy's `Bloom::NATURAL`.
    BevyBloom,
    /// Nothing.
    Off,
}

/// Depth of field.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Focus {
    /// The distance in focus, in metres.
    pub distance: f32,
    pub f_number: f32,
}

/// Motion blur.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MotionBlurSettings {
    /// The share of a frame that the shutter is open for.
    pub shutter: f32,
    pub samples: u32,
    /// Whether to use Bevy's motion blur rather than `bevy_mb_reconstruction`'s.
    pub bevy: bool,
}

/// A camera that stays in place and turns.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Pan {
    /// The first yaw, in degrees clockwise from looking down -Z.
    pub from: f32,
    /// The last yaw.
    pub to: f32,
    pub seconds: f32,
    /// In degrees above the horizon.
    pub pitch: f32,
}

/// A camera that drives down the night street.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Drive {
    /// In metres per second.
    pub speed: f32,
    /// In degrees to the right of the road.
    pub yaw: f32,
    /// In degrees above the horizon.
    pub pitch: f32,
    /// In metres above the road.
    pub height: f32,
}

/// A camera that looks at a light's reflection in the car: see `glint.rs`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Glint {
    /// The showroom lamp, from 0 to 7. In the sun scene the light is the sun.
    pub lamp: usize,
    /// The camera's first distance from the glint, in metres.
    pub from: f32,
    /// The camera's last distance from the glint.
    pub to: f32,
    pub seconds: f32,
    /// The greatest cosine of the angle of incidence to search for, or `None` to take the
    /// reflection of the light's central ray.
    pub incidence: Option<f32>,
    /// How far the camera slides past the car, in metres.
    pub slide: f32,
}

/// How far the camera sinks and tilts up over a [`Glint`]'s slide.
#[derive(Clone, Copy, PartialEq, Default, Debug)]
pub struct Sink {
    pub metres: f32,
    pub degrees: f32,
}

/// The images to save, and how to run while saving them.
#[derive(Clone, PartialEq, Debug)]
pub struct CaptureSettings {
    /// `LF_HEADLESS`: whether to run without a window.
    pub headless: bool,
    /// `LF_UNCAPPED`: whether to run without a frame cap.
    pub uncapped: bool,
    /// `LF_SHOTS`: the frames to save, in order. Never empty.
    pub shots: Vec<u32>,
    /// `LF_TAG`: the start of the files' names.
    pub tag: String,
    /// `LF_HDR`: whether to save the linear image before tonemapping.
    pub hdr: bool,
    /// `LF_SIZE`: the images' size.
    pub size: UVec2,
    /// `LF_SPLIT`: the half of the screen that has the lens flare, or `None` for all of it.
    pub split: Option<Side>,
    /// `LF_GPUQ_DEBUG`: whether to print the exchange with the `gpuq` daemon.
    pub gpuq_debug: bool,
}

/// A half of the screen.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
    Left,
    Right,
}

/// The [`LensFlare`] to start from.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum FlarePreset {
    /// The plugin's defaults, but for the showroom's six blades.
    #[default]
    Camera,
    /// [`LensFlare::human_eye`].
    HumanEye,
    /// [`LensFlare::bevy_bloom`].
    BevyBloom,
}

/// A preset [`LensDesign`].
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LensPreset {
    DoubleGauss,
    CookeTriplet,
    Tessar,
    WideAngle,
    Telephoto,
    HumanEye,
}

impl LensPreset {
    fn design(self) -> LensDesign {
        match self {
            Self::DoubleGauss => LensDesign::double_gauss(),
            Self::CookeTriplet => LensDesign::cooke_triplet(),
            Self::Tessar => LensDesign::tessar(),
            Self::WideAngle => LensDesign::wide_angle_24mm(),
            Self::Telephoto => LensDesign::telephoto_180mm(),
            Self::HumanEye => LensDesign::human_eye(),
        }
    }
}

/// A preset [`Aperture`] other than a camera's iris.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AperturePreset {
    HumanPupil,
    Reflector,
}

impl AperturePreset {
    fn aperture(self) -> Aperture {
        match self {
            Self::HumanPupil => Aperture::human_pupil(),
            Self::Reflector => Aperture::reflector(),
        }
    }
}

/// A [`LensFlare`]: a preset, and changes to it.
#[derive(Clone, Default, Debug)]
pub struct FlareSettings {
    /// `LF_EYE`, `LF_GLARE`.
    pub preset: FlarePreset,
    /// `LF_INTENSITY`.
    pub intensity: Option<f32>,
    /// `LF_HALO`.
    pub halo: Option<f32>,
    /// `LF_STARBURST`.
    pub starburst_size: Option<f32>,
    /// `LF_GHOSTS`.
    pub ghost_intensity: Option<f32>,
    /// `LF_FNUMBER`.
    pub f_number: Option<f32>,
    /// `LF_RES`.
    pub resolution: Option<u32>,
    /// `LF_FIREFLY`.
    pub fireflies: Option<Fireflies>,
    /// `LF_LENS`.
    pub lens: Option<LensPreset>,
    /// `LF_UNCOATED`.
    pub uncoated: bool,
    /// `LF_APERTURE`, or `None` for an iris.
    pub aperture: Option<AperturePreset>,
    /// `LF_BLADES`.
    pub blades: Option<u32>,
    /// `LF_ROUNDNESS`.
    pub roundness: Option<f32>,
    /// `LF_DUST`.
    pub dust: Option<f32>,
    /// `LF_MASK`: a path under `assets/`.
    pub mask: Option<String>,
}

impl FlareSettings {
    /// The lens flare for a scene.
    pub fn build(&self, scene: Scene, asset_server: &AssetServer) -> LensFlare {
        let mut flare = match self.preset {
            FlarePreset::Camera => {
                let mut flare = LensFlare::default();
                // Six-point stars suit the showroom's lamps.
                if scene == Scene::Studio {
                    flare.aperture.blades = 6;
                }
                flare
            }
            FlarePreset::HumanEye => LensFlare::human_eye(),
            FlarePreset::BevyBloom => LensFlare::bevy_bloom(),
        };

        fn set<T: Copy>(target: &mut T, value: Option<T>) {
            if let Some(value) = value {
                *target = value;
            }
        }
        set(&mut flare.intensity, self.intensity);
        set(&mut flare.halo, self.halo);
        set(&mut flare.starburst_size, self.starburst_size);
        set(&mut flare.ghost_intensity, self.ghost_intensity);
        set(&mut flare.f_number, self.f_number);
        set(&mut flare.resolution, self.resolution);
        set(&mut flare.fireflies, self.fireflies);

        if let Some(lens) = self.lens {
            flare.lens = lens.design();
        }
        if self.uncoated {
            flare.lens.coating = Coating::None;
        }

        if let Some(preset) = self.aperture {
            flare.aperture = preset.aperture();
        }
        set(&mut flare.aperture.blades, self.blades);
        set(&mut flare.aperture.roundness, self.roundness);
        if let Some(dust) = self.dust {
            flare.aperture = flare.aperture.with_dust(dust);
        }
        if let Some(path) = &self.mask {
            flare.aperture.mask = Some(asset_server.load(path.clone()));
        }
        flare
    }
}

/// The value of a setting: an environment variable, or on the web, a query parameter of the
/// page's address.
fn variable(name: &str) -> Option<String> {
    #[cfg(target_arch = "wasm32")]
    return crate::web::query(if name == "LF_SCENE" { "scene" } else { name });
    #[cfg(not(target_arch = "wasm32"))]
    std::env::var_os(name).map(|value| value.to_string_lossy().into_owned())
}

/// Reads settings and collects what is wrong with them.
struct Reader<F> {
    variable: F,
    problems: Vec<String>,
}

impl<F: Fn(&str) -> Option<String>> Reader<F> {
    /// The setting's text, or `None` if it is unset or empty.
    fn text(&self, name: &str) -> Option<String> {
        (self.variable)(name).filter(|value| !value.is_empty())
    }

    /// The setting through `parse`, which returns `None` for a bad value. `expected` describes a
    /// good one.
    fn parse<T>(
        &mut self,
        name: &str,
        expected: &str,
        parse: impl FnOnce(&str) -> Option<T>,
    ) -> Option<T> {
        let text = self.text(name)?;
        let value = parse(&text);
        if value.is_none() {
            self.problems
                .push(format!("{name}=\"{text}\": expected {expected}"));
        }
        value
    }

    fn flag(&mut self, name: &str) -> Option<bool> {
        self.parse(name, "0 or 1", |text| match text {
            "0" => Some(false),
            "1" => Some(true),
            _ => None,
        })
    }

    fn integer(&mut self, name: &str) -> Option<u32> {
        self.parse(name, "a whole number", |text| text.parse().ok())
    }

    fn number(&mut self, name: &str) -> Option<f32> {
        self.parse(name, "a number", number)
    }

    fn vector(&mut self, name: &str) -> Option<Vec3> {
        self.parse(name, "x,y,z", |text| {
            numbers(text)?.try_into().ok().map(Vec3::from_array)
        })
    }
}

fn number(text: &str) -> Option<f32> {
    text.trim().parse().ok().filter(|v: &f32| v.is_finite())
}

fn numbers(text: &str) -> Option<Vec<f32>> {
    text.split(',').map(number).collect()
}

/// The frames in a list such as `30,60-90`, sorted, each once.
fn shot_list(text: &str) -> Option<Vec<u32>> {
    let mut shots = Vec::new();
    for part in text.split(',') {
        let frame = |text: &str| text.trim().parse::<u32>().ok();
        let (first, last) = match part.split_once('-') {
            Some((first, last)) => (frame(first)?, frame(last)?),
            None => (frame(part)?, frame(part)?),
        };
        if first > last {
            return None;
        }
        shots.extend(first..=last);
    }
    shots.sort_unstable();
    shots.dedup();
    Some(shots)
}

impl Default for Settings {
    /// The settings with no variables set.
    fn default() -> Self {
        Self::from_variables(|_| None).0
    }
}

impl Settings {
    /// Reads every setting, once, at startup. On the web, bad ones keep their defaults and are
    /// returned as warnings.
    ///
    /// # Panics
    ///
    /// Panics on bad settings, except on the web.
    pub fn read() -> (Self, Vec<String>) {
        let (settings, problems) = Self::from_variables(variable);
        if cfg!(not(target_arch = "wasm32")) && !problems.is_empty() {
            panic!("bad settings:\n{}", problems.join("\n"));
        }
        (settings, problems)
    }

    /// Reads every setting through `variable`, and lists what is wrong with them.
    fn from_variables(variable: impl Fn(&str) -> Option<String>) -> (Self, Vec<String>) {
        let mut reader = Reader {
            variable,
            problems: Vec::new(),
        };
        let r = &mut reader;
        let scene = r
            .parse(
                "LF_SCENE",
                "points, sun, night, studio or neon",
                Scene::from_name,
            )
            .unwrap_or(Scene::Sun);
        let mut settings = Self {
            scene,
            point_scale: r.number("LF_POINT_SCALE").unwrap_or(1.0),
            pillars: r.flag("LF_PILLARS").unwrap_or(false),
            sun_car: r.flag("LF_SUNCAR").unwrap_or(false),
            metallic: r.flag("LF_METALLIC").unwrap_or(false),
            lamp_radius: r.number("LF_LAMP").unwrap_or(0.07),
            softbox: r.number("LF_SOFTBOX"),
            sparkle: r.flag("LF_SPARKLE").unwrap_or(false),

            fov: r.number("LF_FOV").unwrap_or(40.0),
            stops: r.number("LF_STOPS").unwrap_or(0.0),
            taa: r.flag("LF_TAA").unwrap_or(true),
            depth_of_field: r.parse("LF_DOF", "metres[,f-number]", |text| {
                let (distance, f_number) = match numbers(text)?[..] {
                    [distance] => (distance, 1.0),
                    [distance, f_number] => (distance, f_number),
                    _ => return None,
                };
                Some(Focus { distance, f_number })
            }),
            motion_blur: read_motion_blur(r),
            camera_position: r.vector("LF_CAM"),
            camera_target: r.vector("LF_LOOK"),

            animate: r.flag("LF_ANIMATE").unwrap_or(false),
            start_time: r.number("LF_T0").unwrap_or(0.0),
            pan: r.parse("LF_PAN", "from,to,seconds,pitch", |text| {
                let [from, to, seconds, pitch] = numbers(text)?.try_into().ok()?;
                (seconds > 0.0).then_some(Pan {
                    from,
                    to,
                    seconds,
                    pitch,
                })
            }),
            drive: r.parse("LF_DRIVE", "speed,yaw,pitch,height", |text| {
                let [speed, yaw, pitch, height] = numbers(text)?.try_into().ok()?;
                Some(Drive {
                    speed,
                    yaw,
                    pitch,
                    height,
                })
            }),
            glint: r.parse(
                "LF_GLINT",
                "lamp,from,to,seconds[,cos[,slide]], with a lamp from 0 to 7",
                parse_glint,
            ),
            sink: r.parse("LF_SINK", "metres,degrees", |text| {
                let [metres, degrees] = numbers(text)?.try_into().ok()?;
                Some(Sink { metres, degrees })
            }),

            effect: read_effect(r),
            flare: read_flare(r),

            capture: read_capture(r, scene),
            timing: r.flag("LF_TIMING").unwrap_or(false),
        };

        let mut problems = reader.problems;
        if settings.glint.is_some() && !settings.has_car() {
            problems.push("LF_GLINT needs a car: LF_SCENE=studio, or sun with LF_SUNCAR=1".into());
            settings.glint = None;
        }
        if settings.timing && cfg!(not(feature = "timing")) {
            problems.push("LF_TIMING=1 needs the example built with `--features timing`".into());
            settings.timing = false;
        }
        (settings, problems)
    }

    /// Whether the scene has the car in it.
    pub fn has_car(&self) -> bool {
        self.scene == Scene::Studio || (self.scene == Scene::Sun && self.sun_car)
    }

    /// Whether a setting moves the camera, so the mouse and keyboard must not.
    pub fn moves_camera(&self) -> bool {
        // `LF_ANIMATE` moves the sources in `points`, and nothing in `night`.
        let animated =
            self.animate && matches!(self.scene, Scene::Studio | Scene::Neon | Scene::Sun);
        animated || self.pan.is_some() || self.drive.is_some() || self.glint.is_some()
    }

    /// The scene's exposure, brightened by `LF_STOPS`.
    pub fn exposed(&self, ev100: f32) -> bevy::camera::Exposure {
        bevy::camera::Exposure {
            ev100: ev100 - self.stops,
        }
    }
}

fn parse_glint(text: &str) -> Option<Glint> {
    let (lamp, rest) = text.split_once(',')?;
    let (from, to, seconds, incidence, slide) = match numbers(rest)?[..] {
        [from, to, seconds] => (from, to, seconds, None, 0.0),
        [from, to, seconds, cos] => (from, to, seconds, Some(cos), 0.0),
        [from, to, seconds, cos, slide] => (from, to, seconds, Some(cos), slide),
        _ => return None,
    };
    Some(Glint {
        lamp: lamp.trim().parse().ok().filter(|&lamp| lamp < 8)?,
        from,
        to,
        seconds,
        incidence,
        slide,
    })
}

fn read_motion_blur(r: &mut Reader<impl Fn(&str) -> Option<String>>) -> Option<MotionBlurSettings> {
    let shutter = r.number("LF_MOTION_BLUR");
    let samples = r.integer("LF_MOTION_BLUR_SAMPLES").unwrap_or(8);
    let bevy = r.flag("LF_MOTION_BLUR_BEVY").unwrap_or(false);
    shutter.map(|shutter| MotionBlurSettings {
        shutter,
        samples,
        bevy,
    })
}

fn read_effect(r: &mut Reader<impl Fn(&str) -> Option<String>>) -> Effect {
    let bloom = r.flag("LF_BLOOM").unwrap_or(false);
    let off = r.flag("LF_OFF").unwrap_or(false);
    if bloom && off {
        r.problems
            .push("LF_BLOOM=1 and LF_OFF=1 can't be combined".into());
    }
    if bloom {
        Effect::BevyBloom
    } else if off {
        Effect::Off
    } else {
        Effect::LensFlare
    }
}

fn read_flare(r: &mut Reader<impl Fn(&str) -> Option<String>>) -> FlareSettings {
    let eye = r.flag("LF_EYE").unwrap_or(false);
    let bloom = r
        .parse("LF_GLARE", "lens or bloom", |text| match text {
            "lens" => Some(false),
            "bloom" => Some(true),
            _ => None,
        })
        .unwrap_or(false);
    if eye && bloom {
        r.problems
            .push("LF_EYE=1 and LF_GLARE=bloom can't be combined".into());
    }
    FlareSettings {
        preset: if eye {
            FlarePreset::HumanEye
        } else if bloom {
            FlarePreset::BevyBloom
        } else {
            FlarePreset::Camera
        },
        intensity: r.number("LF_INTENSITY"),
        halo: r.number("LF_HALO"),
        starburst_size: r.number("LF_STARBURST"),
        ghost_intensity: r.number("LF_GHOSTS"),
        f_number: r.number("LF_FNUMBER"),
        resolution: r.integer("LF_RES"),
        fireflies: r.parse("LF_FIREFLY", "off, clamp or bloom", |text| match text {
            "off" => Some(Fireflies::Off),
            "clamp" => Some(Fireflies::Clamp),
            "bloom" => Some(Fireflies::Bloom),
            _ => None,
        }),
        lens: r.parse(
            "LF_LENS",
            "gauss, triplet, tessar, wide, tele or eye",
            |text| match text {
                "gauss" => Some(LensPreset::DoubleGauss),
                "triplet" => Some(LensPreset::CookeTriplet),
                "tessar" => Some(LensPreset::Tessar),
                "wide" => Some(LensPreset::WideAngle),
                "tele" => Some(LensPreset::Telephoto),
                "eye" => Some(LensPreset::HumanEye),
                _ => None,
            },
        ),
        uncoated: r.flag("LF_UNCOATED").unwrap_or(false),
        aperture: r.parse("LF_APERTURE", "pupil or reflector", |text| match text {
            "pupil" => Some(AperturePreset::HumanPupil),
            "reflector" => Some(AperturePreset::Reflector),
            _ => None,
        }),
        blades: r.integer("LF_BLADES"),
        roundness: r.number("LF_ROUNDNESS"),
        dust: r.number("LF_DUST"),
        mask: r.text("LF_MASK"),
    }
}

fn read_capture(
    r: &mut Reader<impl Fn(&str) -> Option<String>>,
    scene: Scene,
) -> Option<CaptureSettings> {
    // The web page is always interactive.
    if cfg!(target_arch = "wasm32") {
        return None;
    }
    let play = r.flag("LF_PLAY").unwrap_or(false);
    let headless = r.flag("LF_HEADLESS").unwrap_or(false);
    // An empty list is a mistake rather than the default.
    if (r.variable)("LF_SHOTS").is_some_and(|text| text.trim().is_empty()) {
        r.problems
            .push("LF_SHOTS is empty: expected frames, as in 30,60-90".into());
    }
    let shots = r.parse("LF_SHOTS", "frames, as in 30,60-90", shot_list);
    let capturing = headless || shots.is_some();
    if play && capturing {
        r.problems
            .push("LF_PLAY=1 can't be combined with LF_HEADLESS or LF_SHOTS".into());
    }
    let split = r.parse("LF_SPLIT", "1 or 2", |text| match text {
        "1" => Some(Side::Left),
        "2" => Some(Side::Right),
        _ => None,
    });
    if split.is_some() && !(capturing && scene == Scene::Points) {
        r.problems.push(
            "LF_SPLIT only works in LF_SCENE=points, capturing with LF_HEADLESS or LF_SHOTS".into(),
        );
    }
    let settings = CaptureSettings {
        headless,
        uncapped: r.flag("LF_UNCAPPED").unwrap_or(false),
        shots: shots.unwrap_or_else(|| vec![30]),
        tag: r.text("LF_TAG").unwrap_or_else(|| scene.name().into()),
        hdr: r.flag("LF_HDR").unwrap_or(false),
        size: r
            .parse("LF_SIZE", "a size, as in 1920x1080", |text| {
                let (width, height) = text.split_once('x')?;
                Some(UVec2::new(width.parse().ok()?, height.parse().ok()?))
                    .filter(|size| size.min_element() > 0)
            })
            .unwrap_or(UVec2::new(1920, 1080)),
        split,
        gpuq_debug: r.flag("LF_GPUQ_DEBUG").unwrap_or(false),
    };
    capturing.then_some(settings)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(variables: &[(&str, &str)]) -> (Settings, Vec<String>) {
        Settings::from_variables(|name| {
            variables
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).into())
        })
    }

    #[test]
    fn runs_interactively_by_default() {
        let (settings, problems) = read(&[]);
        assert!(problems.is_empty(), "{problems:?}");
        assert_eq!(settings.scene, Scene::Sun);
        assert!(settings.capture.is_none());
    }

    #[test]
    fn captures_when_asked() {
        let (settings, problems) = read(&[("LF_HEADLESS", "1"), ("LF_SCENE", "neon")]);
        assert!(problems.is_empty(), "{problems:?}");
        let capture = settings.capture.unwrap();
        assert_eq!(capture.shots, [30]);
        assert_eq!(capture.tag, "neon");

        let (settings, _) = read(&[("LF_SHOTS", "9,3-5,4")]);
        assert_eq!(settings.capture.unwrap().shots, [3, 4, 5, 9]);
    }

    #[test]
    fn bad_values_name_the_setting() {
        for (name, value) in [
            ("LF_SCENE", "moon"),
            ("LF_FOV", "wide"),
            ("LF_FOV", "NaN"),
            ("LF_TAA", "yes"),
            ("LF_SIZE", "1920"),
            ("LF_SHOTS", "30,,"),
            ("LF_SHOTS", "90-60"),
            ("LF_LENS", "zoom"),
            ("LF_CAM", "1,2"),
            ("LF_PAN", "0,90,0,0"),
            ("LF_GLINT", "8,1,2,3"),
        ] {
            let (_, problems) = read(&[(name, value)]);
            let found = problems
                .iter()
                .any(|problem| problem.contains(name) && problem.contains(value));
            assert!(found, "{name}={value}: {problems:?}");
        }
    }

    #[test]
    fn settings_that_cannot_work_are_rejected() {
        for variables in [
            &[("LF_SHOTS", "")][..],
            &[("LF_PLAY", "1"), ("LF_HEADLESS", "1")],
            &[("LF_SPLIT", "1"), ("LF_HEADLESS", "1")],
            &[("LF_SPLIT", "1"), ("LF_SCENE", "points")],
            &[("LF_GLINT", "0,1,2,3")],
            &[("LF_EYE", "1"), ("LF_GLARE", "bloom")],
        ] {
            let (_, problems) = read(variables);
            assert_eq!(problems.len(), 1, "{variables:?}: {problems:?}");
        }
    }
}
