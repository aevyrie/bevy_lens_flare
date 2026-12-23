//! Physically based lens glare and lens flare for Bevy, as a standalone plugin.
//!
//! Add [`LensFlarePlugin`] to the app and [`LensFlare`] to an HDR camera. See [`LensFlare`] for
//! how it works.

mod lens;
mod light;
mod psf;
#[cfg(feature = "timing")]
pub mod timing;

pub use lens::{Coating, LensDesign, LensSurface};
pub use psf::{Aperture, Obstruction};
use std::sync::Arc;

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::{App, Plugin, PostUpdate, SubApp},
    asset::{
        AssetEvent, AssetId, AssetServer, Assets, Handle, embedded_asset,
        io::embedded::EmbeddedAssetRegistry, load_embedded_asset,
    },
    camera::{Camera, Hdr, MainPassResolutionOverride, Projection},
    core_pipeline::{
        FullscreenShader,
        schedule::{Core3d, Core3dSystems},
    },
    ecs::{
        component::Component,
        entity::{Entity, EntityHashMap},
        message::MessageReader,
        query::{Has, QueryItem, With},
        reflect::ReflectComponent,
        resource::Resource,
        schedule::{InternedSystemSet, IntoScheduleConfigs, NodeId, Schedule, Schedules},
        system::{Commands, Local, Query, Res, ResMut},
    },
    image::Image,
    log::info,
    log::warn,
    math::{UVec2, UVec4, Vec2, Vec4},
    platform::collections::{HashMap, HashSet},
    post_process::{
        dof::{DepthOfField, DepthOfFieldPlugin},
        motion_blur::MotionBlur,
    },
    reflect::{Reflect, std_traits::ReflectDefault},
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        diagnostic::RecordDiagnostics,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_resource::{
            BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
            BufferInitDescriptor, BufferUsages, CachedComputePipelineId, CachedRenderPipelineId,
            ColorTargetState, ColorWrites, ComputePassDescriptor, ComputePipelineDescriptor,
            Extent3d, FilterMode, FragmentState, LoadOp, Operations, PipelineCache,
            RenderPassColorAttachment, RenderPassDescriptor, RenderPipelineDescriptor, Sampler,
            SamplerBindingType, SamplerDescriptor, ShaderStages, ShaderType, StorageTextureAccess,
            StoreOp, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
            TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension, UniformBuffer,
            binding_types::{
                sampler, storage_buffer_read_only_sized, storage_buffer_sized, texture_2d,
                texture_2d_array, texture_storage_2d, uniform_buffer,
            },
        },
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        sync_component::SyncComponent,
        texture::{CachedTexture, TextureCache},
        view::{ExtractedView, ViewTarget},
    },
    shader::{Shader, ShaderDefVal},
    utils::default,
};
use std::num::NonZeroU64;

/// The most ghosts the shader takes. Must match `MAX_GHOSTS` in `lens_flare.wesl`.
const MAX_GHOSTS: usize = 32;
/// The most ghost blurs the shader has room for: `lens::BIN_COUNT` each way round. Must match
/// `MAX_BLURS` in `lens_flare.wesl`.
const MAX_BLURS: usize = 12;
const _: () = assert!(MAX_BLURS == 2 * lens::BIN_COUNT);
/// The format of the glare and ghost blur layers.
const LAYER_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Lens glare and lens flare: the light a camera lens spreads around bright sources.
///
/// Every bright pixel gets the same treatment, so the sun, a lamp, a specular glint or an
/// explosion all flare, with no sprites or per-light setup.
///
/// - **Glare** (bloom and starburst) is the image convolved with the lens's point spread function
///   (PSF): the pattern one point of light makes on the sensor. The PSF is computed from the
///   [`aperture`](Self::aperture): diffraction at the iris blades gives the starburst's spikes,
///   dust on the front element gives fine streaks, and a smooth [`halo`](Self::halo) stands in
///   for scattering in the glass. Each wavelength diffracts to a different size, which gives the
///   spikes their colour fringes. The convolution is done with an FFT, so its cost does not depend
///   on how large the glare is.
/// - **Ghosts** are light reflected back and forth between pairs of glass surfaces. Each one is an
///   out-of-focus image of the aperture, at a position along the line through the image centre
///   and a size set by the [`lens`](Self::lens) design. They are computed from the lens's optics
///   and coating reflectance, per channel, then applied to the whole image: a ghost is the image
///   scaled about its centre and blurred by the aperture's shape.
///
/// Both conserve energy: glare takes its light from the image rather than adding it. Like a real
/// camera, they are only visible from sources far brighter than the exposure: use physical light
/// units and exposure.
///
/// This replaces [`Bloom`](bevy::post_process::bloom::Bloom); don't use both on one camera.
///
/// By default it runs before temporal antialiasing, so the glare itself goes through TAA. TAA
/// dims small, very bright lights and leaves them pulsing with its sub-pixel jitter, and glare made
/// from its result would do the same. With depth of field, motion blur or
/// [`after_taa`](Self::after_taa), the glare is made after TAA, and corrected: the light before
/// and after TAA is measured, the glare is brightened by what TAA took, and it is averaged over
/// frames itself. In the showroom and night street examples that brings it from about 60% of its
/// true brightness to 97 to 101%, and its flicker from 1.5% a frame to under 0.1%, the same as glare
/// made before TAA. It costs about 0.13 ms at 1080p on an M5.
///
/// Limitations:
/// - Only what is on screen flares: a light just outside the view casts no ghosts.
/// - Ghosts are not clipped by the lens barrel, so they keep their full aperture shape at the
///   edges of the image.
/// - Glare is computed at a reduced resolution ([`resolution`](Self::resolution)), so it is
///   smooth, not pixel sharp, near the source.
/// - Needs compute shaders: not supported on WebGL2.
#[derive(Component, Reflect, Clone)]
#[reflect(Component, Default, Clone)]
#[require(Hdr)]
pub struct LensFlare {
    /// The glare's strength. At `1.0`, the starburst's spikes carry as much light as a real lens's
    /// diffraction at [`f_number`](Self::f_number), on a full-frame sensor (24 mm tall). The
    /// starburst is drawn larger than a real one ([`starburst_size`](Self::starburst_size)), so
    /// this sets the share of each pixel's light that goes into it to match: about 3% at f/8
    /// with the defaults. Values above `1.0` are stronger than a real lens.
    pub intensity: f32,
    /// The shape of the iris, which shapes the starburst and the ghosts.
    pub aperture: Aperture,
    /// The size of the diffraction starburst: the radius of its central disk as a fraction of
    /// the image's height. For a real lens this is far smaller than a pixel; larger values make
    /// the pattern read at screen resolution. It can't be smaller than about two texels of the
    /// glare grid.
    pub starburst_size: f32,
    /// The fraction of the glare that is a smooth halo, from scattering in the glass, rather
    /// than the diffraction starburst.
    pub halo: f32,
    /// The lens's f-number. A smaller f-number makes larger, dimmer ghosts and weaker
    /// diffraction spikes.
    pub f_number: f32,
    /// The lens whose internal reflections make the ghosts.
    pub lens: LensDesign,
    /// Scales the ghosts' brightness. At `1.0` they are as bright as the lens's coatings make
    /// them. Off by default (`0.0`): with the 1024 grid they cost about twice as much as the
    /// glare, on top of it.
    pub ghost_intensity: f32,
    /// The side of the square FFT grid: `512`, `1024` (the default) or `2048`. The image fills up
    /// to half of its width, and the rest keeps the glare from wrapping around the screen. Each
    /// grid cell covers a whole number of screen pixels: at 1080p, 2 x 2 with `2048`, 4 x 4 with
    /// `1024` and 8 x 8 with `512`, and twice as wide at 4K. Larger is sharper and slower. `2048`
    /// needs 32 KiB of workgroup memory, more than WebGPU guarantees; on devices with less, it
    /// runs at `1024`.
    pub resolution: u32,
    /// What spreads the light: a lens's diffraction and scattering (the default), or the same
    /// blur as Bevy's `Bloom`, for comparing.
    pub glare: Glare,
    /// Run after temporal antialiasing, as Bevy's bloom does, rather than before it (the
    /// default). See the type's docs for the difference. On a camera with depth of
    /// field, motion blur or an upscaler such as DLSS, it always runs after them: a flare forms in
    /// the lens, so what is behind it must not blur it.
    pub after_taa: bool,
    /// How to keep "fireflies", single pixels of specular aliasing that flicker from frame to
    /// frame, from making glare that flickers with them. Off by default: temporal antialiasing
    /// averages them out.
    pub fireflies: Fireflies,
}

/// How a [`LensFlare`] treats fireflies: pixels much brighter than those around them, which
/// specular aliasing makes appear and vanish from frame to frame.
#[derive(Reflect, Clone, Copy, Default, PartialEq, Debug)]
pub enum Fireflies {
    /// Spread every pixel's light alike, as a real lens does.
    #[default]
    Off,
    /// Before spreading, limit each pixel's brightness to the brightest of its eight neighbours.
    /// A lone bright pixel loses most of its glare. A light more than a pixel across keeps all of
    /// it. For rendering without temporal antialiasing.
    Clamp,
    /// Dim every pixel as Bevy's bloom does, by about `1 / (1 + luminance / 4)`: everything
    /// much brighter than 4 makes about the same, small glare, lamps and the sun included. For
    /// matching Bloom.
    Bloom,
}

/// What spreads the light in a [`LensFlare`].
#[derive(Reflect, Clone, Copy, Default, PartialEq, Debug)]
pub enum Glare {
    /// A lens's diffraction through the [`aperture`](LensFlare::aperture), and the
    /// [`halo`](LensFlare::halo) from scattering.
    #[default]
    Lens,
    /// The same blur as Bevy's `Bloom::NATURAL`, taken from its mip chain. With
    /// [`Fireflies::Bloom`] it matches Bloom. The aperture, halo, starburst size and f-number don't apply. At [`intensity`](LensFlare::intensity) `1.0`,
    /// it matches Bloom's.
    Bloom,
}

impl Default for LensFlare {
    fn default() -> Self {
        Self {
            intensity: 1.0,
            aperture: Aperture::default(),
            starburst_size: 0.004,
            halo: 0.15,
            f_number: 8.0,
            lens: LensDesign::default(),
            ghost_intensity: 0.0,
            resolution: 1024,
            glare: Glare::Lens,
            after_taa: false,
            fireflies: Fireflies::Off,
        }
    }
}

impl LensFlare {
    /// Bevy's `Bloom::NATURAL`, done by FFT: the same blur and the same dimming of bright pixels.
    /// No ghosts. On the 512 grid, where it costs about half as much as Bloom at 1080p and two
    /// thirds at 4K. Its glow around small lights is slightly softer than Bloom's, which the 1024
    /// grid matches more closely.
    pub fn bevy_bloom() -> Self {
        Self {
            glare: Glare::Bloom,
            fireflies: Fireflies::Bloom,
            resolution: 512,
            ..Self::default()
        }
    }

    /// Glare as a human eye sees it, rather than a camera: a round pupil about 4 mm across,
    /// with eyelashes, lens fibres and particles in the eye
    /// ([`Aperture::human_pupil`]), and the eye's optics ([`LensDesign::human_eye`]). The eye
    /// scatters more light than glass, so the halo is stronger. Open the pupil at night by
    /// lowering [`f_number`](Self::f_number): about f/2.4 for a 7 mm pupil.
    pub fn human_eye() -> Self {
        Self {
            aperture: Aperture::human_pupil(),
            lens: LensDesign::human_eye(),
            f_number: 4.0,
            halo: 0.4,
            ..Self::default()
        }
    }
}

/// [`LensFlare`] and the camera's vertical field of view, in the render world.
#[derive(Component, Clone)]
pub struct ExtractedLensFlare {
    settings: LensFlare,
    vertical_fov: f32,
    /// Whether the camera has depth of field or motion blur.
    blurred: bool,
    /// Whether the camera has temporal antialiasing.
    taa: bool,
}

impl ExtractedLensFlare {
    /// Whether the effect runs after temporal antialiasing, motion blur and depth of field, rather
    /// than before them.
    fn runs_late(&self, upscaled: bool) -> bool {
        // Until an upscaler has run, the image fills only a corner of the texture. Depth of field
        // and motion blur would blur the flare by the depth and motion of whatever is behind it.
        self.settings.after_taa || self.blurred || upscaled
    }

    /// Whether to make up for what TAA does to the light the flare is made from: see `light.rs`.
    /// Bloom's look is left as Bevy's Bloom would have it.
    fn corrects_light(&self) -> bool {
        self.taa && self.runs_late(false) && self.settings.glare == Glare::Lens
    }
}

impl SyncComponent<RenderApp> for LensFlare {
    type Target = (ExtractedLensFlare, LensFlareTextures);
}

impl ExtractComponent<RenderApp> for LensFlare {
    type QueryData = (
        &'static Self,
        Option<&'static Projection>,
        Has<DepthOfField>,
        Has<MotionBlur>,
        Has<TemporalAntiAliasing>,
    );
    type QueryFilter = With<Camera>;
    type Out = ExtractedLensFlare;

    fn extract_component(
        (settings, projection, depth_of_field, motion_blur, taa): QueryItem<Self::QueryData>,
    ) -> Option<Self::Out> {
        let vertical_fov = match projection {
            Some(Projection::Perspective(perspective)) => perspective.fov,
            _ => 50f32.to_radians(),
        };
        Some(ExtractedLensFlare {
            settings: settings.clone(),
            vertical_fov,
            blurred: depth_of_field || motion_blur,
            taa,
        })
    }
}

/// Each aperture mask's pixels, read on the CPU when its image loads or changes, for the
/// render world's kernel builds.
#[derive(Resource, Default, Clone)]
struct ApertureMasks(HashMap<AssetId<Image>, Arc<psf::MaskPixels>>);

impl ExtractResource<RenderApp> for ApertureMasks {
    type Source = Self;

    fn extract_resource(source: &Self) -> Self {
        source.clone()
    }
}

/// Reads the pixels of every [`Aperture::mask`] in use, again when its image changes, and
/// forgets those no longer in use.
fn update_aperture_masks(
    mut events: MessageReader<AssetEvent<Image>>,
    images: Option<Res<Assets<Image>>>,
    flares: Query<&LensFlare>,
    mut masks: ResMut<ApertureMasks>,
    mut unreadable: Local<HashSet<AssetId<Image>>>,
) {
    let changed: HashSet<AssetId<Image>> = events
        .read()
        .filter_map(|event| match *event {
            AssetEvent::Added { id }
            | AssetEvent::Modified { id }
            | AssetEvent::LoadedWithDependencies { id } => Some(id),
            _ => None,
        })
        .collect();
    let wanted: HashSet<AssetId<Image>> = flares
        .iter()
        .filter_map(|flare| flare.aperture.mask.as_ref().map(Handle::id))
        .collect();
    if masks.0.keys().any(|id| !wanted.contains(id)) {
        masks.0.retain(|id, _| wanted.contains(id));
    }
    // An image that couldn't be read is tried again only when it changes.
    unreadable.retain(|id| wanted.contains(id) && !changed.contains(id));
    let Some(images) = images else { return };
    for id in wanted {
        if unreadable.contains(&id) || (masks.0.contains_key(&id) && !changed.contains(&id)) {
            continue;
        }
        let Some(image) = images.get(id) else {
            continue;
        };
        match psf::MaskPixels::from_image(image) {
            Some(pixels) => {
                masks.0.insert(id, Arc::new(pixels));
            }
            None => {
                masks.0.remove(&id);
                unreadable.insert(id);
                warn!(
                    "lens flare: can't read the aperture mask's pixels; keep them on the CPU \
                     (RenderAssetUsages::MAIN_WORLD) and use an uncompressed format"
                );
            }
        }
    }
}

/// An aperture mask's pixels in a [`KernelKey`], compared by identity: a changed image is a new
/// allocation.
#[derive(Clone, Default)]
struct MaskKey(Option<Arc<psf::MaskPixels>>);

impl PartialEq for MaskKey {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
}

/// Adds [`LensFlare`] support to the app.
#[derive(Default)]
pub struct LensFlarePlugin {
    /// Load the shader from this asset path instead of the copy embedded in the binary, so that
    /// shader changes need no recompile. For development.
    pub shader_path: Option<String>,
}

#[derive(Resource)]
struct ShaderPathOverride(Option<String>);

impl Plugin for LensFlarePlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "lens_flare.wesl");
        embedded_asset!(app, "light.wesl");
        embedded_asset!(app, "settle.wesl");
        app.add_plugins(ExtractComponentPlugin::<LensFlare>::default());
        if app.get_sub_app(RenderApp).is_some() {
            app.init_resource::<ApertureMasks>()
                .add_systems(PostUpdate, update_aperture_masks)
                .add_plugins(ExtractResourcePlugin::<ApertureMasks>::default());
        }

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .insert_resource(ShaderPathOverride(self.shader_path.clone()))
            .init_resource::<KernelCache>()
            .init_resource::<light::Light>()
            .add_systems(RenderStartup, (init_pipeline, light::init_light_pipeline))
            .add_systems(
                Render,
                (
                    prepare_pipelines.in_set(RenderSystems::Prepare),
                    // The textures' sizes come from the kernels.
                    (prepare_kernels, prepare_textures, light::prepare_light)
                        .chain()
                        .in_set(RenderSystems::PrepareResources),
                ),
            )
            // Each camera runs in this one or the one added in `finish`: see `runs_late`.
            .add_systems(
                Core3d,
                (
                    lens_flare::<false>
                        .before(bevy::anti_alias::taa::temporal_anti_alias)
                        .in_set(Core3dSystems::EarlyPostProcess),
                    light::measure_light::<false>
                        .before(bevy::anti_alias::taa::temporal_anti_alias)
                        .in_set(Core3dSystems::EarlyPostProcess),
                    light::measure_light::<true>
                        .after(bevy::anti_alias::taa::temporal_anti_alias)
                        .in_set(Core3dSystems::EarlyPostProcess),
                ),
            );
        #[cfg(feature = "timing")]
        timing::install(app);
    }

    // Once Bevy's own passes are in the schedule.
    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        // Flares form in the lens, from the image it focuses, so nothing in the scene is in front of
        // them or behind them: they come after motion blur and depth of field.
        let mut late = lens_flare::<true>
            .after(bevy::post_process::motion_blur::motion_blur)
            .after(bevy::post_process::bloom::bloom)
            .before(bevy::core_pipeline::tonemapping::tonemapping)
            .in_set(Core3dSystems::PostProcess);
        let mut schedules = render_app.world_mut().resource_mut::<Schedules>();
        let core_3d = schedules.entry(Core3d);
        for depth_of_field in depth_of_field_sets() {
            // Vignettes and lens distortion follow depth of field, and apply to flares too.
            for next in systems_after(core_3d, depth_of_field) {
                late = late.before(next);
            }
            late = late.after(depth_of_field);
        }
        core_3d.add_systems(late);
    }
}

/// The set of Bevy's depth of field pass, for ordering against it: the pass itself is private.
/// Found by adding its plugin to an empty app, which never runs.
fn depth_of_field_sets() -> Vec<InternedSystemSet> {
    let mut render_app = SubApp::new();
    render_app.init_schedule(Core3d);
    let mut app = App::empty();
    app.init_resource::<EmbeddedAssetRegistry>()
        .insert_sub_app(RenderApp, render_app);
    DepthOfFieldPlugin.build(&mut app);
    let schedules = app.sub_app(RenderApp).world().resource::<Schedules>();
    schedules
        .get(Core3d)
        .into_iter()
        .flat_map(|schedule| schedule.graph().systems.iter())
        .flat_map(|(_, system, _)| system.default_system_sets())
        .collect()
}

/// The sets of the systems ordered directly after `set`.
fn systems_after(schedule: &Schedule, set: InternedSystemSet) -> Vec<InternedSystemSet> {
    let graph = schedule.graph();
    let Some(key) = graph.system_sets.get_key(set) else {
        return Vec::new();
    };
    graph
        .dependency()
        .graph()
        .neighbors(NodeId::Set(key))
        .filter_map(|node| graph.systems.get(node.as_system()?))
        .flat_map(|system| system.system().default_system_sets())
        .collect()
}

/// One ghost: a value per channel in each member.
#[derive(Clone, Copy, Default)]
struct GpuGhost {
    /// The ghost's position relative to the image centre, as a multiple of the source's.
    scale: Vec4,
    /// Which blur radius to read, as a fractional index into the radii.
    bin: Vec4,
    /// Intensity.
    gain: Vec4,
    /// The first of the blurs `bin` may read, and how many there are: the ghosts that show the
    /// aperture each way round have their own.
    blurs: (usize, usize),
}

/// A ghost as the shader reads it, with everything it can work out per ghost done here.
#[derive(ShaderType, Clone, Copy, Default)]
struct GhostDraw {
    inverse_scale: Vec4,
    /// The first of the two blurs to read; the other is the next.
    layer: UVec4,
    /// How far from the first blur to the second.
    blend: Vec4,
    gain: Vec4,
}

impl GhostDraw {
    fn new(ghost: &GpuGhost, intensity: f32) -> Self {
        let (first, count) = (ghost.blurs.0 as f32, ghost.blurs.1 as f32);
        let layer = ghost
            .bin
            .floor()
            .clamp(Vec4::splat(first), Vec4::splat(first + count - 2.0));
        Self {
            // The fourth channel is unused, and its scale is 0.
            inverse_scale: ghost.scale.with_w(1.0).recip(),
            layer: layer.as_uvec4(),
            blend: (ghost.bin - layer).clamp(Vec4::ZERO, Vec4::ONE),
            gain: ghost.gain * intensity,
        }
    }
}

#[derive(ShaderType, Clone, Default)]
struct Params {
    region: UVec2,
    bin_count: u32,
    ghost_count: u32,
    intensity: f32,
    grid: u32,
    /// The [`Fireflies`] treatment: 0 off, 1 clamp, 2 Bevy bloom's.
    compress: u32,
    /// 1 when `shrink_columns` runs first (see [`shrunk_columns_size`]).
    rows_shrunk: u32,
    /// The view's part of the screen texture, in pixels: its corner, then its size.
    view: UVec4,
    /// Where each blur is in its layer (see [`blur_place`]).
    blurs: [Vec4; MAX_BLURS],
    ghosts: [GhostDraw; MAX_GHOSTS],
}

/// How the ghosts read a blur made on a `size` grid: the scale, offset and limit that take a
/// position in the full grid's texels, from the image's centre, to texture coordinates.
///
/// The blur's texel `i` holds the full grid's texel `i * n / size`, so their centres line up. The
/// shader's `fft_rows_inverse_blur` puts the image's corner `border` texels in. A blur smaller than
/// `n / 2`, the layers' size, fills only a corner of its layer: the limit stops reads at its edge.
fn blur_place(n: u32, size: u32, region: UVec2) -> Vec4 {
    let layer = (n / 2) as f32;
    let scale = size as f32 / n as f32;
    let border = ((UVec2::splat(n) - region) / 2 * size / n).as_vec2();
    let centre = region.as_vec2() * 0.5;
    let offset = (border + 0.5 + (centre - 0.5) * scale) / layer;
    Vec4::new(
        scale / layer,
        offset.x,
        offset.y,
        (size as f32 - 0.5) / layer,
    )
}

/// What the glare kernel depends on. When it changes, the kernel is rebuilt.
#[derive(Clone, PartialEq)]
struct KernelKey {
    n: u32,
    region: UVec2,
    aperture: Aperture,
    starburst_size: f32,
    halo: f32,
    mask: MaskKey,
    glare: Glare,
}

/// A view's kernels and FFT grids.
struct ViewKernels {
    key: KernelKey,
    /// The glare kernel's spectrum.
    glare: Buffer,
    /// `None` while the ghosts are off.
    ghosts: Option<ViewGhosts>,
    /// The grid the forward FFT runs on, which then holds the image's spectrum.
    spectrum: Buffer,
    /// The grid for each inverse FFT.
    scratch: Buffer,
}

/// A view's ghosts and the kernels of their blurs.
struct ViewGhosts {
    key: lens::GhostKey,
    /// Ghosts, with their blur radius as an index into the radii.
    ghosts: Vec<GpuGhost>,
    /// What the disks depend on: the grid's size, the aperture's outline and the radii.
    disks_key: (u32, Aperture, Vec<(f32, bool)>),
    /// Each aperture disk's spectrum, with the size of the grid it is transformed back at.
    disks: Vec<(u32, Buffer)>,
}

#[derive(Resource, Default)]
pub struct KernelCache(EntityHashMap<ViewKernels>);

/// The glare, at the size of the grid's image region, and the image blurred by each ghost blur
/// radius. The blurs cover the whole grid at half resolution: light a blur spreads past the
/// image's edges is kept, so a ghost of the edge of the image fades out instead of ending in a
/// hard line.
#[derive(Component)]
pub struct LensFlareTextures {
    glare: CachedTexture,
    blurs: CachedTexture,
    /// Every ghost, drawn at the size of the image region.
    ghosts: CachedTexture,
    /// The image with its fireflies clamped, at half size, for [`Fireflies::Clamp`].
    clamped: Option<CachedTexture>,
    /// The image averaged down each cell's height, for large cells (see [`shrunk_columns_size`]).
    rows: Option<CachedTexture>,
    /// What to multiply the image's light by, for flares after TAA (see `light.rs`).
    gain: Option<CachedTexture>,
    /// One texel, bound in its place when there is none.
    no_gain: CachedTexture,
}

/// The size of the image the shrink reads: the view, or half of it with fireflies clamped.
fn shrink_source_size(viewport: UVec2, fireflies: Fireflies) -> UVec2 {
    match fireflies {
        Fireflies::Clamp => (viewport + 1) / 2,
        _ => viewport,
    }
}

/// When cells are more than 4 pixels across, the shrink runs in two steps (`shrink_columns`, then
/// `fft_rows_forward`), through a texture of this size: the source's width, the image region's
/// height. In one step each thread of the row pass reads a whole cell one tap after another,
/// which at 4K made the 512 grid slower than the 1024 grid.
fn shrunk_columns_size(region: UVec2, source: UVec2) -> Option<UVec2> {
    let cell = source.as_vec2() / region.as_vec2();
    (cell.max_element() > 4.05).then_some(UVec2::new(source.x, region.y))
}

/// The image region's size in an `n` grid: at most half the grid along the image's longer side,
/// and an exact fraction of the screen, so each grid cell covers a whole number of pixels (4 by
/// 4 at 1080p with the 1024 grid). The shrink can then weigh every pixel exactly once.
fn image_region(n: u32, size: UVec2) -> UVec2 {
    let long = (n / 2) as f32;
    let cell = (size.max_element() as f32 / long).ceil().max(1.0);
    (size.as_vec2() / cell).round().max(Vec2::ONE).as_uvec2()
}

fn glare_settings(
    settings: &LensFlare,
    n: u32,
    region: UVec2,
    mask: Option<Arc<psf::MaskPixels>>,
) -> psf::GlareSettings {
    psf::GlareSettings {
        aperture: settings.aperture.clone(),
        airy_radius: settings.starburst_size * region.y as f32,
        halo: glare_split(settings, n, region).1,
        halo_falloff: 2.5,
        mask,
    }
}

/// The airy radius of a real lens at `f_number`, as a fraction of the height of a full-frame
/// sensor: 1.22 λ N / 24 mm, at 550 nm.
fn real_airy_fraction(f_number: f32) -> f32 {
    1.22 * 550e-9 * f_number / 0.024
}

/// The share of each pixel's light that goes into the glare.
fn glare_fraction(settings: &LensFlare, n: u32, region: UVec2) -> f32 {
    glare_split(settings, n, region).0
}

/// The share of each pixel's light that goes into the glare, and the share of the glare that is
/// halo.
///
/// Far from its core, a diffraction pattern holds energy in proportion to its size, so a pattern
/// drawn `k` times larger than a real lens's is weighted by `1 / k` to put the same light into its
/// spikes. The pattern can't be drawn narrower than a few grid texels, so on a finer grid it is
/// drawn smaller and weighted more.
///
/// The halo is scattered light, which doesn't depend on the pattern's size, so its strength is
/// fixed: `halo` is its share of the glare with the default starburst on the 1024 grid at 1080p.
/// Tied to the pattern's weight instead, it grew with a finer grid and faded with a larger
/// starburst.
fn glare_split(settings: &LensFlare, n: u32, region: UVec2) -> (f32, f32) {
    if settings.glare == Glare::Bloom {
        return (
            (psf::BLOOM_INTENSITY * settings.intensity.max(0.0)).min(1.0),
            0.0,
        );
    }
    let real = real_airy_fraction(settings.f_number.max(0.5));
    let drawn = |starburst: f32, n: u32, height: u32| {
        psf::effective_airy_radius(starburst * height as f32, n as usize) / height as f32
    };
    let diffraction = real / drawn(settings.starburst_size, n, region.y);
    let default = LensFlare::default();
    let reference = drawn(
        default.starburst_size,
        1024,
        image_region(1024, UVec2::new(1920, 1080)).y,
    );
    let share = settings.halo.clamp(0.0, 0.9);
    let halo = real / reference * share / (1.0 - share);
    let total = diffraction + halo;
    (
        (settings.intensity.max(0.0) * total).min(1.0),
        if total > 0.0 { halo / total } else { 0.0 },
    )
}

/// The grid size for `settings` on a device whose largest grid is `max` (see [`max_grid`]).
fn fft_size(settings: &LensFlare, max: u32) -> u32 {
    match settings.resolution.min(max) {
        2048.. => 2048,
        1024.. => 1024,
        _ => 512,
    }
}

/// The largest grid the device can run. Each workgroup holds one row or column of the grid in
/// workgroup memory, 16 bytes a texel: the 2048 grid needs 32 KiB, twice what WebGPU guarantees,
/// so where the device has less it falls back to 1024.
fn max_grid(device: &RenderDevice) -> u32 {
    if device.limits().max_compute_workgroup_storage_size >= 2048 * 16 {
        2048
    } else {
        1024
    }
}

fn prepare_kernels(
    mut cache: ResMut<KernelCache>,
    render_device: Res<RenderDevice>,
    masks: Option<Res<ApertureMasks>>,
    views: Query<(Entity, &ExtractedView, &ExtractedLensFlare)>,
) {
    cache.0.retain(|entity, _| views.contains(*entity));
    for (entity, view, extracted) in &views {
        let settings = &extracted.settings;
        let mask = settings
            .aperture
            .mask
            .as_ref()
            .and_then(|handle| masks.as_ref()?.0.get(&handle.id()).cloned());
        let n = fft_size(settings, max_grid(&render_device));
        let size = UVec2::new(view.viewport.z, view.viewport.w).max(UVec2::ONE);
        let region = image_region(n, size);
        let key = KernelKey {
            n,
            region,
            aperture: settings.aperture.clone(),
            starburst_size: settings.starburst_size,
            halo: settings.halo,
            mask: MaskKey(mask.clone()),
            glare: settings.glare,
        };
        let storage = |label: &'static str, contents: &[u8]| {
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: BufferUsages::STORAGE,
            })
        };
        let old = cache.0.remove(&entity);

        // The ghosts' brightness is applied per frame, so it can change freely above 0.
        let (old, old_ghosts) = match old {
            Some(mut old) => {
                let ghosts = old.ghosts.take();
                (Some(old), ghosts)
            }
            None => (None, None),
        };
        let ghosts = (settings.ghost_intensity > 0.0).then(|| {
            prepare_ghosts(
                settings,
                extracted.vertical_fov,
                n,
                region,
                old_ghosts,
                storage,
            )
        });

        if let Some(old) = old {
            if old.key == key {
                cache.0.insert(entity, ViewKernels { ghosts, ..old });
                continue;
            }
            // Reuse the grids when only the kernel changes.
            if old.key.n == n {
                let glare = build_glare(settings, n, region, mask, storage);
                let kernels = ViewKernels {
                    key,
                    glare,
                    ghosts,
                    ..old
                };
                cache.0.insert(entity, kernels);
                continue;
            }
        }
        let grid = |label: &'static str| {
            render_device.create_buffer(&bevy::render::render_resource::BufferDescriptor {
                label: Some(label),
                size: (n as u64) * (n as u64) * 16,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let kernels = ViewKernels {
            key,
            glare: build_glare(settings, n, region, mask, storage),
            ghosts,
            spectrum: grid("lens_flare_spectrum"),
            scratch: grid("lens_flare_scratch"),
        };
        cache.0.insert(entity, kernels);
    }
}

fn build_glare(
    settings: &LensFlare,
    n: u32,
    region: UVec2,
    mask: Option<Arc<psf::MaskPixels>>,
    storage: impl Fn(&'static str, &[u8]) -> Buffer,
) -> Buffer {
    let start = bevy::platform::time::Instant::now();
    let kernels = match settings.glare {
        Glare::Lens => psf::glare_kernel(&glare_settings(settings, n, region, mask), n as usize),
        Glare::Bloom => psf::gaussian_kernel(&psf::BLOOM_GAUSSIANS, region.y as f32, n as usize),
    };
    let packed = pack_glare(&kernels.glare, n as usize);
    info!(
        "lens flare: built the glare kernel for a {n}x{n} grid in {:.0?}",
        start.elapsed()
    );
    storage("lens_flare_glare_kernel", bytemuck::cast_slice(&packed))
}

/// The view's ghosts, keeping what it can of last frame's. Tracing them is quick; the disks are
/// not, and are only rebuilt when their own inputs change.
fn prepare_ghosts(
    settings: &LensFlare,
    vertical_fov: f32,
    n: u32,
    region: UVec2,
    old: Option<ViewGhosts>,
    storage: impl Fn(&'static str, &[u8]) -> Buffer,
) -> ViewGhosts {
    let setup = lens::GhostSetup {
        lens: settings.lens.clone(),
        f_number: settings.f_number,
        vertical_fov,
        region,
        turn_shows: settings.aperture.turn_shows(),
    };
    let key = setup.key();
    let outline = settings.aperture.outline();
    let old = match old {
        Some(old) if old.key == key && old.disks_key.0 == n && old.disks_key.1 == outline => {
            return old;
        }
        old => old,
    };
    let lens::Ghosts { ghosts, radii } = setup.ghosts();
    let disks_key = (n, outline, radii);
    if let Some(old) = old
        && old.disks_key == disks_key
    {
        return ViewGhosts { key, ghosts, ..old };
    }
    let start = bevy::platform::time::Instant::now();
    let disks: Vec<_> = psf::disk_kernels(&disks_key.1, &disks_key.2, n as usize)
        .iter()
        .map(|(size, spectrum)| {
            let packed: Vec<[half::f16; 2]> = spectrum
                .iter()
                .map(|c| [c.re, c.im].map(half::f16::from_f32))
                .collect();
            let buffer = storage("lens_flare_disk_kernel", bytemuck::cast_slice(&packed));
            (*size as u32, buffer)
        })
        .collect();
    info!(
        "lens flare: built {} blurs for {} ghosts in {:.0?}",
        disks.len(),
        ghosts.len(),
        start.elapsed()
    );
    ViewGhosts {
        key,
        ghosts,
        disks_key,
        disks,
    }
}

/// The glare kernel's spectrum as the shader's `glare_at` reads it: columns 0 to `n / 2`, one after
/// another, with 21 bits per channel. The other columns mirror them. The kernel has unit energy
/// and is nowhere negative, so its spectrum is from -1 to 1.
fn pack_glare(spectrum: &[[f32; 4]], n: usize) -> Vec<[u32; 2]> {
    let pack = |v: f32| ((v.clamp(-1.0, 1.0) as f64 + 1.0) * 1048575.0).round() as u32;
    (0..=n / 2)
        .flat_map(|x| (0..n).map(move |y| spectrum[y * n + x]))
        .map(|[r, g, b, _]| {
            let (r, g, b) = (pack(r), pack(g), pack(b));
            [r | (b << 21), g | ((b >> 11) << 21)]
        })
        .collect()
}

fn prepare_textures(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    mut texture_cache: ResMut<TextureCache>,
    cache: Res<KernelCache>,
    views: Query<(Entity, &ExtractedView, &ExtractedLensFlare)>,
) {
    for (entity, view, extracted) in &views {
        let Some(kernels) = cache.0.get(&entity) else {
            continue;
        };
        let mut texture = |label, width, height, layers| {
            texture_cache.get(
                &render_device,
                TextureDescriptor {
                    label: Some(label),
                    size: Extent3d {
                        width,
                        height,
                        depth_or_array_layers: layers,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: LAYER_FORMAT,
                    usage: TextureUsages::STORAGE_BINDING
                        | TextureUsages::TEXTURE_BINDING
                        | TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                },
            )
        };
        let region = kernels.key.region;
        // With no ghosts, their textures are bound but never read. Two layers at least, so the
        // blurs' view is always an array.
        let blurs = kernels.ghosts.as_ref().map_or(0, |g| g.disks.len() as u32);
        let half = if blurs > 0 { kernels.key.n / 2 } else { 1 };
        let ghosts = if blurs > 0 { region } else { UVec2::ONE };
        let blur_layers = blurs.max(2);
        let clamped = (extracted.settings.fireflies == Fireflies::Clamp).then(|| {
            texture(
                "lens_flare_clamped",
                view.viewport.z.div_ceil(2),
                view.viewport.w.div_ceil(2),
                1,
            )
        });
        let source = shrink_source_size(
            UVec2::new(view.viewport.z, view.viewport.w),
            extracted.settings.fireflies,
        );
        let rows = shrunk_columns_size(region, source)
            .map(|size| texture("lens_flare_rows", size.x, size.y, 1));
        let gain = extracted.corrects_light().then(|| {
            let tiles = light::tiles(view.viewport);
            texture("lens_flare_gain", tiles.x, tiles.y, 1)
        });
        commands.entity(entity).insert(LensFlareTextures {
            clamped,
            rows,
            gain,
            no_gain: texture("lens_flare_no_gain", 1, 1, 1),
            glare: texture("lens_flare_glare", region.x, region.y, 1),
            blurs: texture("lens_flare_blurs", half, half, blur_layers),
            // At the image region's size: the ghosts come from blurs at half that, so drawing them
            // larger adds no detail. At twice the size, the ghost pass cost four times as much,
            // and with ghosts boosted 30 times, pixels differed by under 0.1 out of 255 on average.
            ghosts: texture("lens_flare_ghosts", ghosts.x, ghosts.y, 1),
        });
    }
}

#[derive(Resource)]
pub struct LensFlarePipeline {
    compute_layout: BindGroupLayoutDescriptor,
    output_layout: BindGroupLayoutDescriptor,
    composite_layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    shader: Handle<Shader>,
    fullscreen_shader: FullscreenShader,
    /// Pipelines for each FFT grid size, queued on first use.
    compute: Vec<(u32, ComputePipelines)>,
    /// The composite pipeline for each main texture format.
    composite: Vec<(TextureFormat, CachedRenderPipelineId)>,
    /// Draws the ghosts.
    ghosts: Option<CachedRenderPipelineId>,
}

/// The grids a ghost blur can be transformed back at (see [`psf::blur_grid_size`]): the full
/// grid's size over the blur's, and the shader def for it.
const BLUR_GRIDS: [(u32, Option<&'static str>); 3] = [
    (2, None),
    (4, Some("BLUR_QUARTER")),
    (8, Some("BLUR_EIGHTH")),
];

#[derive(Clone, Copy)]
struct ComputePipelines {
    rows_forward: CachedComputePipelineId,
    columns_forward: CachedComputePipelineId,
    columns_inverse_glare: CachedComputePipelineId,
    columns_glare: CachedComputePipelineId,
    rows_inverse_glare: CachedComputePipelineId,
    /// The ghost blurs' columns and rows, for each of [`BLUR_GRIDS`].
    blurs: [(CachedComputePipelineId, CachedComputePipelineId); BLUR_GRIDS.len()],
    clamp_fireflies: CachedComputePipelineId,
    shrink_columns: CachedComputePipelineId,
}

fn init_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
    fullscreen_shader: Res<FullscreenShader>,
    shader_path: Res<ShaderPathOverride>,
) {
    let compute_layout = BindGroupLayoutDescriptor::new(
        "lens_flare_compute_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<Params>(false),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                storage_buffer_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
        ),
    );
    let output_layout = BindGroupLayoutDescriptor::new(
        "lens_flare_output_layout",
        &BindGroupLayoutEntries::single(
            ShaderStages::COMPUTE,
            texture_storage_2d(LAYER_FORMAT, StorageTextureAccess::WriteOnly),
        ),
    );
    let composite_layout = BindGroupLayoutDescriptor::new(
        "lens_flare_composite_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                uniform_buffer::<Params>(false),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                texture_2d(TextureSampleType::Float { filterable: true }),
                texture_2d_array(TextureSampleType::Float { filterable: true }),
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
        ),
    );
    let sampler = render_device.create_sampler(&SamplerDescriptor {
        label: Some("lens_flare_sampler"),
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });
    let shader = match &shader_path.0 {
        Some(path) => asset_server.load(path.clone()),
        None => load_embedded_asset!(asset_server.as_ref(), "lens_flare.wesl"),
    };
    commands.insert_resource(LensFlarePipeline {
        compute_layout,
        output_layout,
        composite_layout,
        sampler,
        shader,
        fullscreen_shader: fullscreen_shader.clone(),
        compute: Vec::new(),
        composite: Vec::new(),
        ghosts: None,
    });
}

fn prepare_pipelines(
    mut pipeline: ResMut<LensFlarePipeline>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    views: Query<(&ExtractedView, &ExtractedLensFlare)>,
) {
    for (_, extracted) in &views {
        let n = fft_size(&extracted.settings, max_grid(&render_device));
        if pipeline.compute.iter().any(|(size, _)| *size == n) {
            continue;
        }
        let queue_with = |entry: &'static str, with_output: bool, def: Option<&'static str>| {
            let mut shader_defs: Vec<ShaderDefVal> = vec!["COMPUTE".into()];
            shader_defs.extend(def.map(ShaderDefVal::from));
            match n {
                1024 => shader_defs.push("FFT_1024".into()),
                2048 => shader_defs.push("FFT_2048".into()),
                _ => {}
            }
            let mut layout = vec![pipeline.compute_layout.clone()];
            if with_output {
                layout.push(pipeline.output_layout.clone());
            }
            pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(format!("lens_flare_{entry}").into()),
                layout,
                shader: pipeline.shader.clone(),
                shader_defs,
                entry_point: Some(entry.into()),
                zero_initialize_workgroup_memory: false,
                ..default()
            })
        };
        let queue = |entry, with_output| queue_with(entry, with_output, None);
        let pipelines = ComputePipelines {
            rows_forward: queue("fft_rows_forward", false),
            columns_forward: queue("fft_columns_forward", false),
            columns_inverse_glare: queue("fft_columns_inverse_glare", false),
            columns_glare: queue("fft_columns_glare", false),
            rows_inverse_glare: queue("fft_rows_inverse_glare", true),
            blurs: BLUR_GRIDS.map(|(_, def)| {
                (
                    queue_with("fft_columns_inverse_disk", false, def),
                    queue_with("fft_rows_inverse_blur", true, def),
                )
            }),
            clamp_fireflies: queue("clamp_fireflies", true),
            shrink_columns: queue("shrink_columns", true),
        };
        pipeline.compute.push((n, pipelines));
    }
    let queue = |entry: &'static str, format| {
        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some(format!("lens_flare_{entry}").into()),
            layout: vec![pipeline.composite_layout.clone()],
            vertex: pipeline.fullscreen_shader.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: pipeline.shader.clone(),
                shader_defs: vec!["COMPOSITE".into()],
                entry_point: Some(entry.into()),
                targets: vec![Some(ColorTargetState {
                    format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            ..default()
        })
    };
    let mut queued = Vec::new();
    for (view, _) in &views {
        let format = view.target_format;
        if !pipeline.composite.iter().any(|(f, _)| *f == format)
            && !queued.iter().any(|(f, _)| *f == format)
        {
            queued.push((format, queue("composite", format)));
        }
    }
    let ghosts = match pipeline.ghosts {
        None if !views.is_empty() => Some(queue("ghosts", LAYER_FORMAT)),
        ghosts => ghosts,
    };
    pipeline.composite.extend(queued);
    pipeline.ghosts = ghosts;
}

/// Runs the lens flare passes: see the top of `lens_flare.wesl`.
/// `LATE` is which cameras it does: see `ExtractedLensFlare::runs_late`.
pub fn lens_flare<const LATE: bool>(
    view: ViewQuery<(
        Entity,
        &ExtractedView,
        &ViewTarget,
        &ExtractedLensFlare,
        &LensFlareTextures,
        Option<&MainPassResolutionOverride>,
    )>,
    pipeline: Res<LensFlarePipeline>,
    pipeline_cache: Res<PipelineCache>,
    cache: Res<KernelCache>,
    render_queue: Res<RenderQueue>,
    light: Res<light::Light>,
    light_pipeline: Res<light::LightPipeline>,
    #[cfg(feature = "timing")] timing: Option<Res<timing::Timing>>,
    mut ctx: RenderContext,
) {
    let (entity, extracted_view, view_target, extracted, textures, upscaled) = view.into_inner();
    if extracted.runs_late(upscaled.is_some()) != LATE {
        return;
    }
    #[cfg(feature = "timing")]
    let timer = timing.as_deref();
    #[cfg(feature = "timing")]
    let timing = timer.and_then(|t| Some((t, t.claim()?)));
    #[cfg(not(feature = "timing"))]
    let timing: Option<(&(), u32)> = None;
    let settings = &extracted.settings;
    let Some(kernels) = cache.0.get(&entity) else {
        return;
    };
    let n = kernels.key.n;
    let Some(&(_, ids)) = pipeline.compute.iter().find(|(size, _)| *size == n) else {
        return;
    };
    let get = |id| pipeline_cache.get_compute_pipeline(id);
    let (
        Some(rows_forward),
        Some(columns_forward),
        Some(columns_inverse_glare),
        Some(columns_glare),
        Some(rows_inverse_glare),
        Some(clamp_fireflies),
        Some(shrink_columns),
        Some(composite),
        Some(ghosts),
    ) = (
        get(ids.rows_forward),
        get(ids.columns_forward),
        get(ids.columns_inverse_glare),
        get(ids.columns_glare),
        get(ids.rows_inverse_glare),
        get(ids.clamp_fireflies),
        get(ids.shrink_columns),
        pipeline
            .composite
            .iter()
            .find(|(format, _)| *format == view_target.main_texture_format())
            .and_then(|&(_, id)| pipeline_cache.get_render_pipeline(id)),
        pipeline
            .ghosts
            .and_then(|id| pipeline_cache.get_render_pipeline(id)),
    )
    else {
        return;
    };

    let blurs = ids
        .blurs
        .map(|(columns, rows)| Some((get(columns)?, get(rows)?)));
    if blurs.iter().any(Option::is_none) {
        return;
    }

    // Ghost brightness is applied here, so that changing it needs no new kernels. With no ghosts,
    // their blurs are skipped.
    let (disks, ghost_list): (&[(u32, Buffer)], &[GpuGhost]) = match &kernels.ghosts {
        Some(ghosts) if settings.ghost_intensity > 0.0 => (&ghosts.disks, &ghosts.ghosts),
        _ => (&[], &[]),
    };
    let bin_count = disks.len() as u32;
    let mut params = Params {
        region: kernels.key.region,
        bin_count,
        ghost_count: ghost_list.len().min(MAX_GHOSTS) as u32,
        intensity: glare_fraction(settings, n, kernels.key.region),
        grid: n,
        compress: match settings.fireflies {
            Fireflies::Off => 0,
            Fireflies::Clamp => 1,
            Fireflies::Bloom => 2,
        },
        rows_shrunk: textures.rows.is_some() as u32,
        view: extracted_view.viewport,
        ..default()
    };
    for (bin, (size, _)) in disks.iter().enumerate() {
        params.blurs[bin] = blur_place(n, *size, kernels.key.region);
    }
    // Blurs that no ghost reads are left out.
    let mut read = [false; MAX_BLURS];
    for (slot, ghost) in params.ghosts.iter_mut().zip(ghost_list) {
        *slot = GhostDraw::new(ghost, settings.ghost_intensity);
        for layer in slot.layer.to_array().into_iter().take(3) {
            read[layer as usize] = true;
            read[layer as usize + 1] = true;
        }
    }
    let render_device = ctx.render_device().clone();
    let mut uniform = UniformBuffer::from(params);
    uniform.write_buffer(&render_device, &render_queue);
    let Some(uniform) = uniform.binding() else {
        return;
    };

    let post_process = view_target.post_process_write();
    let compute_layout = pipeline_cache.get_bind_group_layout(&pipeline.compute_layout);
    let output_layout = pipeline_cache.get_bind_group_layout(&pipeline.output_layout);
    let grid_size = NonZeroU64::new((n as u64) * (n as u64) * 16);
    let compute_group_from =
        |source: &TextureView, data: &Buffer, spectrum: &Buffer, disks: &Buffer| {
            render_device.create_bind_group(
                Some("lens_flare_compute_bind_group"),
                &compute_layout,
                &BindGroupEntries::sequential((
                    uniform.clone(),
                    source,
                    &pipeline.sampler,
                    bevy::render::render_resource::BufferBinding {
                        buffer: data,
                        offset: 0,
                        size: grid_size,
                    },
                    spectrum.as_entire_buffer_binding(),
                    kernels.glare.as_entire_buffer_binding(),
                    disks.as_entire_buffer_binding(),
                    &textures
                        .gain
                        .as_ref()
                        .unwrap_or(&textures.no_gain)
                        .default_view,
                )),
            )
        };
    let output = |texture: &CachedTexture, layer: u32| {
        let view = texture.texture.create_view(&TextureViewDescriptor {
            label: Some("lens_flare_layer"),
            dimension: Some(TextureViewDimension::D2),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..default()
        });
        render_device.create_bind_group(
            Some("lens_flare_output_bind_group"),
            &output_layout,
            &BindGroupEntries::single(&view),
        )
    };
    let compute_group = |data: &Buffer, spectrum: &Buffer, disks: &Buffer| {
        compute_group_from(post_process.source, data, spectrum, disks)
    };
    // The forward passes transform `spectrum` in place. `scratch` is bound in the read-only
    // slots only because they can't be left empty. With fireflies clamped, they read the clamped
    // image, which the clamp pass writes from the source.
    let clamped = textures
        .clamped
        .as_ref()
        .filter(|_| settings.fireflies == Fireflies::Clamp);
    let clamp = clamped.map(|texture| {
        (
            compute_group(&kernels.spectrum, &kernels.scratch, &kernels.glare),
            output(texture, 0),
        )
    });
    let shrink_source = match clamped {
        Some(texture) => &texture.default_view,
        None => post_process.source,
    };
    // For large cells, `shrink_columns` averages each column down the cells first, and the row
    // pass reads that.
    let rows = textures.rows.as_ref().map(|texture| {
        (
            compute_group_from(
                shrink_source,
                &kernels.spectrum,
                &kernels.scratch,
                &kernels.glare,
            ),
            output(texture, 0),
            texture.texture.size(),
        )
    });
    let forward = compute_group_from(
        match &textures.rows {
            Some(texture) => &texture.default_view,
            None => shrink_source,
        },
        &kernels.spectrum,
        &kernels.scratch,
        &kernels.glare,
    );
    let inverse_glare = compute_group(&kernels.scratch, &kernels.spectrum, &kernels.glare);
    let inverse_disks: Vec<_> = disks
        .iter()
        .map(|(_, disk)| compute_group(&kernels.scratch, &kernels.spectrum, disk))
        .collect();
    let glare_output = output(&textures.glare, 0);
    let blur_outputs: Vec<_> = (0..bin_count)
        .map(|layer| output(&textures.blurs, layer))
        .collect();
    let blurs_view = textures.blurs.texture.create_view(&TextureViewDescriptor {
        label: Some("lens_flare_blurs"),
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    // The ghosts pass draws into the ghost texture, so it binds the glare in its place.
    let composite_group = |label, glare: &TextureView, ghosts: &TextureView| {
        render_device.create_bind_group(
            Some(label),
            &pipeline_cache.get_bind_group_layout(&pipeline.composite_layout),
            &BindGroupEntries::sequential((
                uniform.clone(),
                post_process.source,
                &pipeline.sampler,
                glare,
                &blurs_view,
                ghosts,
            )),
        )
    };
    let ghosts_group = composite_group(
        "lens_flare_ghosts_bind_group",
        &textures.glare.default_view,
        &textures.glare.default_view,
    );

    let region = kernels.key.region;
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "lens_flare");
    #[cfg(feature = "timing")]
    if let Some((t, slot)) = timing {
        t.marker(ctx.command_encoder(), post_process.source, slot);
    }
    {
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("lens_flare"),
                #[cfg(feature = "timing")]
                timestamp_writes: timing.map(|(t, slot)| t.writes(slot)),
                #[cfg(not(feature = "timing"))]
                timestamp_writes: None,
            });
        // For measuring, with the `timing` feature: `LF_REPEAT` runs the transforms that many
        // times, which keeps the GPU's clock steady; the compute pass's time is then divided by it.
        #[cfg(feature = "timing")]
        let repeat = timing::repeat();
        #[cfg(not(feature = "timing"))]
        let repeat = 1;
        for _ in 0..repeat {
            if let Some((group, output)) = &clamp {
                let size = extracted_view.viewport;
                pass.set_bind_group(0, group, &[]);
                pass.set_bind_group(1, output, &[]);
                pass.set_pipeline(clamp_fireflies);
                pass.dispatch_workgroups(size.z.div_ceil(32), size.w.div_ceil(32), 1);
            }
            if let Some((group, output, size)) = &rows {
                pass.set_bind_group(0, group, &[]);
                pass.set_bind_group(1, output, &[]);
                pass.set_pipeline(shrink_columns);
                pass.dispatch_workgroups(size.width.div_ceil(64), size.height, 1);
            }
            // Forward: rows below the image region are zero, so they are skipped.
            pass.set_bind_group(0, &forward, &[]);
            pass.set_pipeline(rows_forward);
            pass.dispatch_workgroups(region.y, 1, 1);
            if bin_count == 0 {
                // Without ghosts the spectrum isn't stored: one pass transforms each pair of
                // opposite columns forward and back, in place in `spectrum`.
                pass.set_pipeline(columns_glare);
                pass.dispatch_workgroups(n / 2 + 1, 1, 1);
                pass.set_bind_group(1, &glare_output, &[]);
                pass.set_pipeline(rows_inverse_glare);
                pass.dispatch_workgroups(region.y, 1, 1);
                continue;
            }
            pass.set_pipeline(columns_forward);
            pass.dispatch_workgroups(n, 1, 1);

            // Inverse: the glare is only needed in the image region, so only its rows are
            // transformed back. The blurs are kept for the whole grid, at half resolution.
            pass.set_bind_group(0, &inverse_glare, &[]);
            pass.set_bind_group(1, &glare_output, &[]);
            // One workgroup per pair of opposite columns.
            pass.set_pipeline(columns_inverse_glare);
            pass.dispatch_workgroups(n / 2 + 1, 1, 1);
            pass.set_pipeline(rows_inverse_glare);
            pass.dispatch_workgroups(region.y, 1, 1);
        }
        for (bin, (size, _)) in disks.iter().enumerate().filter(|(bin, _)| read[*bin]) {
            let grid = BLUR_GRIDS.iter().position(|(over, _)| n / over == *size);
            let Some((columns, rows)) = grid.and_then(|grid| blurs[grid]) else {
                continue;
            };
            pass.set_bind_group(0, &inverse_disks[bin], &[]);
            pass.set_bind_group(1, &blur_outputs[bin], &[]);
            pass.set_pipeline(columns);
            pass.dispatch_workgroups(*size, 1, 1);
            pass.set_pipeline(rows);
            pass.dispatch_workgroups(*size, 1, 1);
        }
    }
    if bin_count > 0 {
        let mut pass = ctx
            .command_encoder()
            .begin_render_pass(&RenderPassDescriptor {
                label: Some("lens_flare_ghosts"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &textures.ghosts.default_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Default::default()),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        pass.set_pipeline(ghosts);
        pass.set_bind_group(0, &*ghosts_group, &[]);
        pass.draw(0..3, 0..1);
    }
    let settled = light::settle(
        entity,
        &light,
        &light_pipeline,
        &pipeline_cache,
        &render_queue,
        &textures.glare.default_view,
        (bin_count > 0).then_some(&textures.ghosts.default_view),
        &mut ctx,
    );
    let (glare, ghosts) = settled.unzip();
    let composite_group = composite_group(
        "lens_flare_composite_bind_group",
        glare.as_ref().unwrap_or(&textures.glare.default_view),
        ghosts
            .flatten()
            .as_ref()
            .unwrap_or(&textures.ghosts.default_view),
    );
    {
        // In the same encoder as the compute pass, so the two are submitted together.
        let mut pass = ctx
            .command_encoder()
            .begin_render_pass(&RenderPassDescriptor {
                label: Some("lens_flare_composite"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: post_process.destination,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Default::default()),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                #[cfg(feature = "timing")]
                timestamp_writes: timing.map(|(t, slot)| t.composite_writes(slot)),
                #[cfg(not(feature = "timing"))]
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        pass.set_pipeline(composite);
        pass.set_bind_group(0, &*composite_group, &[]);
        pass.draw(0..3, 0..1);
    }
    #[cfg(feature = "timing")]
    if let Some(t) = timer {
        t.resolve_old(ctx.command_encoder());
    }
    #[cfg(not(feature = "timing"))]
    let _ = timing;
    time_span.end(ctx.command_encoder());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The late flare runs right after this one pass. If a Bevy update changes that, the ordering
    /// needs another look.
    #[test]
    fn finds_bevys_private_depth_of_field_pass() {
        assert_eq!(depth_of_field_sets().len(), 1);
    }

    /// At f/8 the default glare matches real diffraction with about 3% of the light, whatever the
    /// grid size, and halves with the f-number.
    #[test]
    fn glare_fraction_follows_the_lens() {
        let size = UVec2::new(1920, 1080);
        for n in [512, 1024, 2048] {
            let mut settings = LensFlare {
                resolution: n,
                ..default()
            };
            let region = image_region(n, size);
            let airy =
                psf::effective_airy_radius(settings.starburst_size * region.y as f32, n as usize);
            let at_f8 = glare_fraction(&settings, n, region);
            // Spike energy beyond a radius scales with the pattern's size times its weight.
            let halo = glare_split(&settings, n, region).1;
            let matched = at_f8 * (1.0 - halo) * airy / region.y as f32;
            assert!((matched / real_airy_fraction(8.0) - 1.0).abs() < 1e-4);
            settings.f_number = 4.0;
            assert!((glare_fraction(&settings, n, region) / at_f8 - 0.5).abs() < 1e-4);
        }
        let region = image_region(1024, size);
        let at_f8 = glare_fraction(&LensFlare::default(), 1024, region);
        assert!((0.02..0.04).contains(&at_f8), "{at_f8}");
    }

    /// Every value comes back from [`pack_glare`] to within half a step, whichever channel it's in.
    #[test]
    fn packed_glare_unpacks() {
        let n = 4;
        let value = |i: usize| ((i * 37 % 101) as f32 / 50.0 - 1.0).clamp(-1.0, 1.0);
        let spectrum: Vec<[f32; 4]> = (0..n * n)
            .map(|i| [value(i), value(i + 5), value(i + 11), 0.0])
            .collect();
        for (i, [x, y]) in pack_glare(&spectrum, n).into_iter().enumerate() {
            let source = spectrum[(i % n) * n + i / n];
            // As in `glare_at`.
            let rgb = [x & 0x1fffff, y & 0x1fffff, (x >> 21) | ((y >> 21) << 11)];
            for c in 0..3 {
                let unpacked = rgb[c] as f64 / 1048575.0 - 1.0;
                assert!((unpacked - source[c] as f64).abs() < 5e-7, "{i} {c}");
            }
        }
    }

    /// The halo puts the same light into the image on every grid and at every starburst size,
    /// and with the defaults it is `halo`'s share of the glare.
    #[test]
    fn halo_does_not_follow_the_grid() {
        let size = UVec2::new(1920, 1080);
        let halo_light = |settings: &LensFlare, n: u32| {
            let (fraction, share) = glare_split(settings, n, image_region(n, size));
            fraction * share
        };
        let default = LensFlare::default();
        let reference = halo_light(&default, 1024);
        let share = glare_split(&default, 1024, image_region(1024, size)).1;
        assert!((share - default.halo).abs() < 1e-6, "{share}");
        for n in [512, 1024, 2048] {
            for starburst_size in [0.002, 0.004, 0.01] {
                let settings = LensFlare {
                    starburst_size,
                    ..default.clone()
                };
                let light = halo_light(&settings, n);
                assert!(
                    (light / reference - 1.0).abs() < 1e-4,
                    "{n} {starburst_size}: {light}"
                );
            }
        }
    }

    /// A mask that can't be read is tried once, and again when its image changes.
    #[test]
    fn unreadable_masks_are_tried_again_when_they_change() {
        use bevy::asset::{AssetApp, AssetPlugin, RenderAssetUsages};
        let mut app = App::new();
        app.add_plugins((bevy::MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Image>()
            .init_resource::<ApertureMasks>()
            .add_systems(PostUpdate, update_aperture_masks);
        let image = |format, bytes: &[u8]| {
            let size = Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            };
            let usage = RenderAssetUsages::default();
            Image::new_fill(size, TextureDimension::D2, bytes, format, usage)
        };
        // A format whose pixels `Image` can't read.
        let unreadable = image(TextureFormat::Rgb9e5Ufloat, &[0; 4]);
        let mut images = app.world_mut().resource_mut::<Assets<Image>>();
        let handle = images.add(unreadable);
        let mut flare = LensFlare::default();
        flare.aperture.mask = Some(handle.clone());
        app.world_mut().spawn(flare);
        let masks = |app: &App| app.world().resource::<ApertureMasks>().0.len();
        for _ in 0..3 {
            app.update();
            assert_eq!(masks(&app), 0);
        }
        let mut images = app.world_mut().resource_mut::<Assets<Image>>();
        let readable = image(TextureFormat::R8Unorm, &[255]);
        images.insert(handle.id(), readable).unwrap();
        for _ in 0..3 {
            app.update();
        }
        assert_eq!(masks(&app), 1);
    }

    /// Writes the default glare PSF (or with `LF_ROUNDNESS`, `LF_HALO`, `LF_BLADES`, `LF_DUST` or
    /// `LF_FNUMBER` set) for a 1920 x 1080 view, for checking the convolution against a reference
    /// and for the report's figures: `out/psf-<LF_TAG or n>.f32` holds `n`, the
    /// image region's width and height as little-endian u32, the fraction of light moved into glare
    /// as an f32, then `n * n` RGB f32 texels with the
    /// PSF's centre at texel 0.
    #[test]
    #[ignore]
    fn dump_psf() {
        let mut settings = if std::env::var("LF_EYE").is_ok() {
            LensFlare::human_eye()
        } else {
            LensFlare::default()
        };
        if let Some(v) = std::env::var("LF_RES").ok().and_then(|v| v.parse().ok()) {
            settings.resolution = v;
        }
        if std::env::var("LF_APERTURE").as_deref() == Ok("reflector") {
            settings.aperture = Aperture::reflector();
        }
        // Overrides, for comparing settings.
        let env = |key: &str| std::env::var(key).ok().and_then(|v| v.parse::<f32>().ok());
        if let Some(v) = env("LF_ROUNDNESS") {
            settings.aperture.roundness = v;
        }
        if let Some(v) = env("LF_HALO") {
            settings.halo = v;
        }
        if let Some(v) = env("LF_BLADES") {
            settings.aperture.blades = v as u32;
        }
        if let Some(v) = env("LF_DUST") {
            settings.aperture = settings.aperture.clone().with_dust(v);
        }
        if let Some(v) = env("LF_FNUMBER") {
            settings.f_number = v;
        }
        let n = fft_size(&settings, 2048);
        let region = image_region(n, UVec2::new(1920, 1080));
        let kernels = psf::glare_kernel(&glare_settings(&settings, n, region, None), n as usize);
        let mut bytes = Vec::new();
        for v in [n, region.x, region.y] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        // The fraction of light the plugin moves into glare at these settings.
        bytes.extend_from_slice(&glare_fraction(&settings, n, region).to_le_bytes());
        bytes.extend_from_slice(bytemuck::cast_slice(&kernels.psf));
        std::fs::create_dir_all("out").unwrap();
        let tag = std::env::var("LF_TAG").unwrap_or_else(|_| n.to_string());
        std::fs::write(format!("out/psf-{tag}.f32"), bytes).unwrap();
    }
}
