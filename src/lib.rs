//! Physically based lens glare and lens flare for Bevy, as a standalone plugin.
//!
//! Add [`LensFlarePlugin`] to the app and [`LensFlare`] to an HDR camera. See [`LensFlare`] for
//! how it works.

mod lens;
mod psf;
mod settle;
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
    math::{UVec2, UVec3, UVec4, Vec2, Vec4},
    platform::collections::{HashMap, HashSet},
    post_process::dof::DepthOfFieldPlugin,
    reflect::{Reflect, std_traits::ReflectDefault},
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        diagnostic::RecordDiagnostics,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_resource::{
            BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, BindingResource,
            Buffer, BufferInitDescriptor, BufferUsages, CachedComputePipelineId,
            CachedRenderPipelineId, ColorTargetState, ColorWrites, ComputePassDescriptor,
            ComputePipelineDescriptor, Extent3d, FilterMode, FragmentState, LoadOp, Operations,
            PipelineCache, RenderPassColorAttachment, RenderPassDescriptor,
            RenderPipelineDescriptor, Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages,
            ShaderType, StorageTextureAccess, StoreOp, TextureDescriptor, TextureDimension,
            TextureFormat, TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor,
            TextureViewDimension, UniformBuffer,
            binding_types::{
                sampler, storage_buffer_read_only_sized, storage_buffer_sized, texture_2d,
                texture_2d_array, texture_storage_2d, texture_storage_2d_array, uniform_buffer,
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
/// The flare is made from the image before temporal antialiasing, which dims small lights and loses
/// those under a pixel. It is added after TAA, motion blur and depth of field, which would smear it by
/// the motion and depth of what is behind it. Its own light is sharp then, so the flare of a light
/// that is out of focus or moving stays sharp too.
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
    /// How to keep "fireflies", single pixels of specular aliasing that flicker from frame to
    /// frame, from making glare that flickers with them. Off by default: with temporal
    /// antialiasing, the flare is averaged over frames, which steadies it.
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
    /// Whether the camera has temporal antialiasing, and so needs its flare averaged over frames:
    /// see `settle.rs`.
    taa: bool,
}

impl SyncComponent<RenderApp> for LensFlare {
    type Target = (ExtractedLensFlare, LensFlareTextures);
}

impl ExtractComponent<RenderApp> for LensFlare {
    type QueryData = (
        &'static Self,
        Option<&'static Projection>,
        Has<TemporalAntiAliasing>,
    );
    type QueryFilter = With<Camera>;
    type Out = ExtractedLensFlare;

    fn extract_component(
        (settings, projection, taa): QueryItem<Self::QueryData>,
    ) -> Option<Self::Out> {
        let vertical_fov = match projection {
            Some(Projection::Perspective(perspective)) => perspective.fov,
            _ => 50f32.to_radians(),
        };
        Some(ExtractedLensFlare {
            settings: settings.clone(),
            vertical_fov,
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
            .init_resource::<settle::History>()
            .add_systems(RenderStartup, (init_pipeline, settle::init_settle_pipeline))
            .add_systems(
                Render,
                (
                    prepare_pipelines.in_set(RenderSystems::Prepare),
                    // The textures' sizes come from the kernels.
                    (prepare_kernels, prepare_textures, settle::prepare_history)
                        .chain()
                        .in_set(RenderSystems::PrepareResources),
                ),
            )
            .add_systems(
                Core3d,
                lens_flare::<MAKE>
                    .before(bevy::anti_alias::taa::temporal_anti_alias)
                    .in_set(Core3dSystems::EarlyPostProcess),
            );
        #[cfg(feature = "timing")]
        timing::install(app);
    }

    // Once Bevy's own passes are in the schedule.
    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        // Flares form in the lens, so nothing in the scene is in front of them or behind them: they
        // are added after motion blur and depth of field.
        let mut flare = lens_flare::<ADD>
            .after(bevy::post_process::motion_blur::motion_blur)
            .after(bevy::post_process::bloom::bloom)
            .before(bevy::core_pipeline::tonemapping::tonemapping)
            .in_set(Core3dSystems::PostProcess);
        let mut schedules = render_app.world_mut().resource_mut::<Schedules>();
        let core_3d = schedules.entry(Core3d);
        for depth_of_field in depth_of_field_sets() {
            // Vignettes and lens distortion follow depth of field, and apply to flares too.
            for next in systems_after(core_3d, depth_of_field) {
                flare = flare.before(next);
            }
            flare = flare.after(depth_of_field);
        }
        core_3d.add_systems(flare);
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
    ghost_count: u32,
    intensity: f32,
    /// The [`Fireflies`] treatment: 0 off, 1 clamp, 2 Bevy bloom's.
    compress: u32,
    /// 1 when `shrink_columns` runs first (see [`shrunk_columns_size`]).
    rows_shrunk: u32,
    /// The view's part of the screen texture, in pixels: its corner, then its size.
    view: UVec4,
    blurs: [BlurPlace; MAX_BLURS],
    ghosts: [GhostDraw; MAX_GHOSTS],
}

/// Where a blur is in its layer, for the ghosts to read it.
#[derive(ShaderType, Clone, Copy, Default)]
struct BlurPlace {
    /// Takes a position in the ghosts' grid's texels, from the image's centre, to texture
    /// coordinates.
    #[shader(align(16))]
    offset: Vec2,
    scale: f32,
    /// How far from the image's centre the blur has any light. Nothing past it is written.
    extent: Vec2,
}

impl BlurPlace {
    /// The blur's texel `i` holds the `n` grid's texel `i * n / size`, so their centres line up. The
    /// shader's `fft_rows_inverse_blur` puts the image's corner `border` texels in. A layer is the
    /// size of the largest blur grid, and a smaller blur fills only a corner of it.
    fn new(n: u32, size: u32, region: UVec2, radius: f32) -> Self {
        let layer = (n / BLUR_GRIDS[0].0) as f32;
        let texel = n as f32 / size as f32;
        let border = ((UVec2::splat(n) - region) / 2 * size / n).as_vec2();
        let centre = region.as_vec2() * 0.5;
        let reach = radius + BLUR_FADE as f32 * texel;
        Self {
            offset: (border + 0.5 + (centre - 0.5) / texel) / layer,
            scale: 1.0 / (texel * layer),
            extent: (centre + reach).min(Vec2::splat((n as f32 - texel) * 0.5)),
        }
    }
}

/// How far a blur's soft edge reaches past its radius, in texels of its own grid.
const BLUR_FADE: u32 = 4;

/// The rows of its own grid that a blur reaches past the image, above and below: its radius, its
/// soft edge, and two more for bilinear reads.
fn blur_margin(n: u32, size: u32, region: UVec2, radius: f32) -> u32 {
    let margin = (radius * size as f32 / n as f32).ceil() as u32 + BLUR_FADE + 2;
    margin.min((size - blur_rows(n, size, region)) / 2)
}

/// The image region's rows in a blur's grid.
fn blur_rows(n: u32, size: u32, region: UVec2) -> u32 {
    (region.y * size).div_ceil(n)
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
    /// The grid the glare's FFTs run on.
    grid: Buffer,
}

/// A view's ghosts and the kernels of their blurs.
struct ViewGhosts {
    /// The size of their grid, half the glare's, and the image's in it.
    n: u32,
    region: UVec2,
    /// The image's spectrum, and the grid the blurs are transformed back in.
    spectrum: Buffer,
    scratch: Buffer,
    key: lens::GhostKey,
    /// Ghosts, with their blur radius as an index into the radii.
    ghosts: Vec<GpuGhost>,
    /// What the disks depend on: the image region's and the grid's size, the aperture's outline and
    /// the radii.
    disks_key: (UVec3, Aperture, Vec<(f32, bool)>),
    /// The size of the grid each blur is transformed back at.
    sizes: Vec<u32>,
    /// The blurs, by the size of their grid.
    disks: Vec<Disks>,
}

/// The aperture disks whose blurs share a grid size.
struct Disks {
    size: u32,
    count: u32,
    /// The most rows that any of them reaches.
    rows: u32,
    /// Their spectra: see `disk_kernel` in the shader.
    kernels: Buffer,
}

#[derive(Resource, Default)]
pub struct KernelCache(EntityHashMap<ViewKernels>);

#[derive(Component)]
pub struct LensFlareTextures {
    /// The glare and ghosts together, at the size of the grid's image region.
    flare: CachedTexture,
    /// The image blurred by each ghost blur radius. The blurs cover their whole grid: light a blur
    /// spreads past the image's edges is kept, so a ghost of the edge of the image fades out instead
    /// of ending in a hard line.
    blurs: CachedTexture,
    /// Every ghost.
    ghosts: CachedTexture,
    /// The shrunk image that the glare is made from, which the ghosts are made from too.
    image: CachedTexture,
    /// The image with its fireflies clamped, at half size, for [`Fireflies::Clamp`].
    clamped: Option<CachedTexture>,
    /// The image averaged down each cell's height, for large cells (see [`shrunk_columns_size`]).
    rows: Option<CachedTexture>,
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
                n / 2,
                image_region(n / 2, size),
                old_ghosts,
                &render_device,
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
        let kernels = ViewKernels {
            key,
            glare: build_glare(settings, n, region, mask, storage),
            ghosts,
            grid: grid_buffer(&render_device, n * n),
        };
        cache.0.insert(entity, kernels);
    }
}

/// A buffer for FFT grids of `texels` in all.
fn grid_buffer(render_device: &RenderDevice, texels: u32) -> Buffer {
    render_device.create_buffer(&bevy::render::render_resource::BufferDescriptor {
        label: Some("lens_flare_grid"),
        size: texels as u64 * 16,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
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
    render_device: &RenderDevice,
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
        Some(old)
            if old.key == key
                && old.disks_key.0 == region.extend(n)
                && old.disks_key.1 == outline =>
        {
            return old;
        }
        old => old,
    };
    let lens::Ghosts { ghosts, radii } = setup.ghosts();
    let disks_key = (region.extend(n), outline, radii);
    if let Some(old) = old
        && old.disks_key == disks_key
    {
        return ViewGhosts {
            key,
            ghosts,
            region,
            ..old
        };
    }
    let start = bevy::platform::time::Instant::now();
    let spectra = psf::disk_kernels(&disks_key.1, &disks_key.2, n as usize);
    let sizes: Vec<u32> = spectra.iter().map(|&(size, _)| size as u32).collect();
    let mut disks = Vec::new();
    for size in BLUR_GRIDS.map(|(over, _)| n / over) {
        let (mut packed, mut count, mut rows) = (Vec::new(), 0, 0);
        for (layer, ((h, spectrum), &(radius, _))) in spectra.iter().zip(&disks_key.2).enumerate() {
            if *h as u32 != size {
                continue;
            }
            packed.extend(spectrum.iter().map(|c| {
                let [re, im] = [c.re, c.im].map(|v| half::f16::from_f32(v).to_bits() as u32);
                re | (im << 16)
            }));
            let margin = blur_margin(n, size, region, radius);
            packed.extend([margin, layer as u32]);
            count += 1;
            rows = rows.max(blur_rows(n, size, region) + 2 * margin);
        }
        if count > 0 {
            let kernels = render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("lens_flare_disk_kernels"),
                contents: bytemuck::cast_slice(&packed),
                usage: BufferUsages::STORAGE,
            });
            disks.push(Disks {
                size,
                count,
                rows,
                kernels,
            });
        }
    }
    let texels = disks.iter().map(|d| d.size * d.size * d.count).max();
    info!(
        "lens flare: built {} blurs for {} ghosts in {:.0?}",
        sizes.len(),
        ghosts.len(),
        start.elapsed()
    );
    ViewGhosts {
        n,
        region,
        spectrum: grid_buffer(render_device, n * n),
        scratch: grid_buffer(render_device, texels.unwrap_or(1)),
        sizes,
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
        let blurs = kernels.ghosts.as_ref().map_or(0, |g| g.sizes.len() as u32);
        let layer = kernels.ghosts.as_ref().map_or(1, |g| g.n / BLUR_GRIDS[0].0);
        let ghosts = kernels.ghosts.as_ref().map_or(UVec2::ONE, |g| g.region);
        let image = if blurs > 0 { region } else { UVec2::ONE };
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
        commands.entity(entity).insert(LensFlareTextures {
            clamped,
            rows,
            image: texture("lens_flare_image", image.x, image.y, 1),
            flare: texture("lens_flare_flare", region.x, region.y, 1),
            blurs: texture("lens_flare_blurs", layer, layer, blur_layers),
            ghosts: texture("lens_flare_ghosts", ghosts.x, ghosts.y, 1),
        });
    }
}

#[derive(Resource)]
pub struct LensFlarePipeline {
    compute_layout: BindGroupLayoutDescriptor,
    output_layout: BindGroupLayoutDescriptor,
    /// For writing the blurs' layers.
    blurs_layout: BindGroupLayoutDescriptor,
    composite_layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    shader: Handle<Shader>,
    fullscreen_shader: FullscreenShader,
    /// Pipelines for each FFT grid size, queued on first use.
    compute: Vec<(u32, ComputePipelines)>,
    /// The composite pipeline for each main texture format.
    composite: Vec<(TextureFormat, CachedRenderPipelineId)>,
    ghosts_layout: BindGroupLayoutDescriptor,
    /// Draws the ghosts.
    ghosts: CachedComputePipelineId,
}

/// The grids a ghost blur can be transformed back at (see [`psf::blur_grid_size`]): the ghosts'
/// grid's size over the blur's, and the shader def for it.
const BLUR_GRIDS: [(u32, Option<&'static str>); 3] = [
    (2, None),
    (4, Some("BLUR_QUARTER")),
    (8, Some("BLUR_EIGHTH")),
];

#[derive(Clone, Copy)]
struct ComputePipelines {
    rows_forward: CachedComputePipelineId,
    /// The same, keeping the shrunk image for the ghosts.
    rows_forward_keep: CachedComputePipelineId,
    columns_forward: CachedComputePipelineId,
    columns_glare: CachedComputePipelineId,
    rows_inverse_glare: CachedComputePipelineId,
    /// The same, adding the ghosts.
    rows_inverse_glare_ghosts: CachedComputePipelineId,
    /// The ghost blurs' columns and rows, for each of [`BLUR_GRIDS`].
    blurs: [(CachedComputePipelineId, CachedComputePipelineId); BLUR_GRIDS.len()],
    clamp_fireflies: CachedComputePipelineId,
    shrink_columns: CachedComputePipelineId,
}

fn init_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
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
    let blurs_layout = BindGroupLayoutDescriptor::new(
        "lens_flare_blurs_layout",
        &BindGroupLayoutEntries::single(
            ShaderStages::COMPUTE,
            texture_storage_2d_array(LAYER_FORMAT, StorageTextureAccess::WriteOnly),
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
            ),
        ),
    );
    let ghosts_layout = BindGroupLayoutDescriptor::new(
        "lens_flare_ghosts_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (0, uniform_buffer::<Params>(false)),
                (2, sampler(SamplerBindingType::Filtering)),
                (
                    7,
                    texture_2d_array(TextureSampleType::Float { filterable: true }),
                ),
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
    let ghosts = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("lens_flare_ghosts".into()),
        layout: vec![ghosts_layout.clone(), output_layout.clone()],
        shader: shader.clone(),
        shader_defs: vec!["COMPUTE".into()],
        entry_point: Some("ghosts".into()),
        ..default()
    });
    commands.insert_resource(LensFlarePipeline {
        compute_layout,
        output_layout,
        blurs_layout,
        composite_layout,
        sampler,
        shader,
        fullscreen_shader: fullscreen_shader.clone(),
        compute: Vec::new(),
        composite: Vec::new(),
        ghosts_layout,
        ghosts,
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
        // The glare's grid, then the ghosts'.
        for n in [n, n / 2] {
            if pipeline.compute.iter().any(|(size, _)| *size == n) {
                continue;
            }
            let queue_with = |entry: &'static str,
                              output: Option<&BindGroupLayoutDescriptor>,
                              def: Option<&'static str>| {
                let mut shader_defs: Vec<ShaderDefVal> = vec!["COMPUTE".into()];
                shader_defs.extend(def.map(ShaderDefVal::from));
                match n {
                    256 => shader_defs.push("FFT_256".into()),
                    1024 => shader_defs.push("FFT_1024".into()),
                    2048 => shader_defs.push("FFT_2048".into()),
                    _ => {}
                }
                let mut layout = vec![pipeline.compute_layout.clone()];
                layout.extend(output.cloned());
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
            let queue = |entry, output: bool| {
                queue_with(entry, output.then_some(&pipeline.output_layout), None)
            };
            let pipelines = ComputePipelines {
                rows_forward: queue("fft_rows_forward", false),
                columns_forward: queue("fft_columns_forward", false),
                rows_forward_keep: queue_with(
                    "fft_rows_forward",
                    Some(&pipeline.output_layout),
                    Some("KEEP_IMAGE"),
                ),
                columns_glare: queue("fft_columns_glare", false),
                rows_inverse_glare: queue("fft_rows_inverse_glare", true),
                rows_inverse_glare_ghosts: queue_with(
                    "fft_rows_inverse_glare",
                    Some(&pipeline.output_layout),
                    Some("GHOSTS"),
                ),
                blurs: BLUR_GRIDS.map(|(_, def)| {
                    (
                        queue_with("fft_columns_inverse_disk", None, def),
                        queue_with("fft_rows_inverse_blur", Some(&pipeline.blurs_layout), def),
                    )
                }),
                clamp_fireflies: queue("clamp_fireflies", true),
                shrink_columns: queue("shrink_columns", true),
            };
            pipeline.compute.push((n, pipelines));
        }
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
    pipeline.composite.extend(queued);
}

/// Makes the flare from the image before TAA, which would dim small lights or lose them.
const MAKE: bool = false;
/// Adds the flare to the image after TAA, motion blur and depth of field, which would smear it by the
/// motion and depth of what is behind it.
const ADD: bool = true;

/// Runs the lens flare passes: see the top of `lens_flare.wesl`. `STAGE` is `MAKE` or `ADD`.
pub fn lens_flare<const STAGE: bool>(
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
    history: Res<settle::History>,
    settle_pipeline: Res<settle::SettlePipeline>,
    #[cfg(feature = "timing")] timing: Option<Res<timing::Timing>>,
    mut ctx: RenderContext,
) {
    let (entity, extracted_view, view_target, extracted, textures, upscaled) = view.into_inner();
    // An upscaler runs between the two stages: before it, the image fills only a corner.
    let mut viewport = extracted_view.viewport;
    if STAGE == MAKE
        && let Some(size) = upscaled
    {
        viewport.z = size.x;
        viewport.w = size.y;
    }
    #[cfg(feature = "timing")]
    let timer = timing.as_deref();
    #[cfg(feature = "timing")]
    let timing = timer.and_then(|t| {
        let slot = if STAGE == MAKE { t.claim() } else { t.paused() };
        Some((t, slot?))
    });
    #[cfg(not(feature = "timing"))]
    let timing: Option<(&(), u32)> = None;
    let settings = &extracted.settings;
    let Some(kernels) = cache.0.get(&entity) else {
        return;
    };
    let n = kernels.key.n;
    let ids = |n| pipeline.compute.iter().find(|(size, _)| *size == n);
    let (Some((_, ids)), Some((_, ghost_ids))) = (ids(n), ids(n / 2)) else {
        return;
    };
    let has_ghosts = settings.ghost_intensity > 0.0
        && kernels.ghosts.as_ref().is_some_and(|g| !g.disks.is_empty());
    let get = |id| pipeline_cache.get_compute_pipeline(id);
    let (
        Some(rows_forward),
        Some(ghost_rows_forward),
        Some(ghost_columns_forward),
        Some(columns_glare),
        Some(rows_inverse_glare),
        Some(clamp_fireflies),
        Some(shrink_columns),
        Some(composite),
        Some(ghosts),
    ) = (
        get(if has_ghosts {
            ids.rows_forward_keep
        } else {
            ids.rows_forward
        }),
        get(ghost_ids.rows_forward),
        get(ghost_ids.columns_forward),
        get(ids.columns_glare),
        get(if has_ghosts {
            ids.rows_inverse_glare_ghosts
        } else {
            ids.rows_inverse_glare
        }),
        get(ids.clamp_fireflies),
        get(ids.shrink_columns),
        pipeline
            .composite
            .iter()
            .find(|(format, _)| *format == view_target.main_texture_format())
            .and_then(|&(_, id)| pipeline_cache.get_render_pipeline(id)),
        get(pipeline.ghosts),
    )
    else {
        return;
    };

    let blurs = ghost_ids
        .blurs
        .map(|(columns, rows)| Some((get(columns)?, get(rows)?)));
    if blurs.iter().any(Option::is_none) {
        return;
    }

    let made = kernels.ghosts.as_ref().filter(|_| has_ghosts);
    let params = Params {
        region: kernels.key.region,
        intensity: glare_fraction(settings, n, kernels.key.region),
        compress: match settings.fireflies {
            Fireflies::Off => 0,
            Fireflies::Clamp => 1,
            Fireflies::Bloom => 2,
        },
        rows_shrunk: textures.rows.is_some() as u32,
        view: viewport,
        ..default()
    };
    let render_device = ctx.render_device().clone();
    let mut uniform = UniformBuffer::from(params);
    uniform.write_buffer(&render_device, &render_queue);
    let mut ghost_params = Params::default();
    if let Some(made) = made {
        ghost_params.region = made.region;
        ghost_params.ghost_count = made.ghosts.len().min(MAX_GHOSTS) as u32;
        // They read the glare's shrunk image, all of it, with its fireflies already treated.
        ghost_params.rows_shrunk = 1;
        for ((place, size), (radius, _)) in ghost_params
            .blurs
            .iter_mut()
            .zip(&made.sizes)
            .zip(&made.disks_key.2)
        {
            *place = BlurPlace::new(made.n, *size, made.region, *radius);
        }
        for (slot, ghost) in ghost_params.ghosts.iter_mut().zip(&made.ghosts) {
            // Their brightness is applied here, so that changing it needs no new kernels.
            *slot = GhostDraw::new(ghost, settings.ghost_intensity);
        }
    }
    let mut ghost_uniform = UniformBuffer::from(ghost_params);
    ghost_uniform.write_buffer(&render_device, &render_queue);
    let (Some(uniform), Some(ghost_uniform)) = (uniform.binding(), ghost_uniform.binding()) else {
        return;
    };

    let (source, destination) = if STAGE == ADD {
        let post_process = view_target.post_process_write();
        (post_process.source, post_process.destination)
    } else {
        (
            view_target.main_texture_view(),
            view_target.main_texture_other_view(),
        )
    };
    let compute_layout = pipeline_cache.get_bind_group_layout(&pipeline.compute_layout);
    let output_layout = pipeline_cache.get_bind_group_layout(&pipeline.output_layout);
    // The read-only slots a pass doesn't use hold the glare kernel, since they can't be left empty.
    let compute_group = |uniform: &BindingResource,
                         source: &TextureView,
                         data: &Buffer,
                         spectrum: &Buffer,
                         disk: &Buffer| {
        render_device.create_bind_group(
            Some("lens_flare_compute_bind_group"),
            &compute_layout,
            &BindGroupEntries::sequential((
                uniform.clone(),
                source,
                &pipeline.sampler,
                data.as_entire_buffer_binding(),
                spectrum.as_entire_buffer_binding(),
                kernels.glare.as_entire_buffer_binding(),
                disk.as_entire_buffer_binding(),
            )),
        )
    };
    let glare_group = |source| {
        compute_group(
            &uniform,
            source,
            &kernels.grid,
            &kernels.glare,
            &kernels.glare,
        )
    };
    let output = |texture: &CachedTexture| {
        render_device.create_bind_group(
            Some("lens_flare_output_bind_group"),
            &output_layout,
            &BindGroupEntries::single(&texture.default_view),
        )
    };
    // With fireflies clamped, the shrink reads the clamped image.
    let clamped = textures
        .clamped
        .as_ref()
        .filter(|_| settings.fireflies == Fireflies::Clamp);
    let clamp = clamped.map(|texture| (glare_group(source), output(texture)));
    let shrink_source = match clamped {
        Some(texture) => &texture.default_view,
        None => source,
    };
    // For large cells, `shrink_columns` averages each column down the cells first, and the row
    // pass reads that.
    let rows = textures.rows.as_ref().map(|texture| {
        (
            glare_group(shrink_source),
            output(texture),
            texture.texture.size(),
        )
    });
    let forward = glare_group(match &textures.rows {
        Some(texture) => &texture.default_view,
        None => shrink_source,
    });
    let ghost_group = |data, spectrum, disk| {
        compute_group(
            &ghost_uniform,
            &textures.image.default_view,
            data,
            spectrum,
            disk,
        )
    };
    let ghost_groups = made.map(|g| {
        let disks: Vec<_> = g
            .disks
            .iter()
            .map(|d| ghost_group(&g.scratch, &g.spectrum, &d.kernels))
            .collect();
        (
            g,
            ghost_group(&g.spectrum, &kernels.glare, &kernels.glare),
            disks,
        )
    });
    let image_output = output(&textures.image);
    let flare_output = output(&textures.flare);
    let blurs_view = textures.blurs.texture.create_view(&TextureViewDescriptor {
        label: Some("lens_flare_blurs"),
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    let blurs_output = render_device.create_bind_group(
        Some("lens_flare_blurs_bind_group"),
        &pipeline_cache.get_bind_group_layout(&pipeline.blurs_layout),
        &BindGroupEntries::single(&blurs_view),
    );
    let ghosts_group = render_device.create_bind_group(
        Some("lens_flare_ghosts_bind_group"),
        &pipeline_cache.get_bind_group_layout(&pipeline.ghosts_layout),
        &BindGroupEntries::with_indices((
            (0, ghost_uniform.clone()),
            (2, &pipeline.sampler),
            (7, &blurs_view),
        )),
    );
    let ghosts_output = output(&textures.ghosts);
    let add_ghosts = glare_group(&textures.ghosts.default_view);

    let region = kernels.key.region;
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "lens_flare");
    #[cfg(feature = "timing")]
    if let Some((t, slot)) = timing {
        if STAGE == MAKE {
            t.marker(ctx.command_encoder(), source, slot);
        } else {
            t.resume(ctx.command_encoder(), source, slot);
        }
    }
    if STAGE == MAKE {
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
                pass.set_bind_group(0, group, &[]);
                pass.set_bind_group(1, output, &[]);
                pass.set_pipeline(clamp_fireflies);
                pass.dispatch_workgroups(viewport.z.div_ceil(32), viewport.w.div_ceil(32), 1);
            }
            if let Some((group, output, size)) = &rows {
                pass.set_bind_group(0, group, &[]);
                pass.set_bind_group(1, output, &[]);
                pass.set_pipeline(shrink_columns);
                pass.dispatch_workgroups(size.width.div_ceil(64), size.height, 1);
            }
            // Forward: rows below the image region are zero, so they are skipped.
            pass.set_bind_group(0, &forward, &[]);
            if has_ghosts {
                pass.set_bind_group(1, &image_output, &[]);
            }
            pass.set_pipeline(rows_forward);
            pass.dispatch_workgroups(region.y, 1, 1);
            // The ghosts come first, for the glare's last pass to add them.
            if let Some((made, spectrum, disks)) = &ghost_groups {
                pass.set_bind_group(0, spectrum, &[]);
                pass.set_pipeline(ghost_rows_forward);
                pass.dispatch_workgroups(made.region.y, 1, 1);
                pass.set_pipeline(ghost_columns_forward);
                pass.dispatch_workgroups(made.n, 1, 1);
                pass.set_bind_group(1, &blurs_output, &[]);
                for (blur, group) in made.disks.iter().zip(disks) {
                    let grid = BLUR_GRIDS
                        .iter()
                        .position(|(over, _)| made.n / over == blur.size);
                    let Some((columns, rows)) = grid.and_then(|grid| blurs[grid]) else {
                        continue;
                    };
                    pass.set_bind_group(0, group, &[]);
                    pass.set_pipeline(columns);
                    pass.dispatch_workgroups(blur.size, blur.count, 1);
                    pass.set_pipeline(rows);
                    pass.dispatch_workgroups(blur.rows, blur.count, 1);
                }
                pass.set_bind_group(0, &ghosts_group, &[]);
                pass.set_bind_group(1, &ghosts_output, &[]);
                pass.set_pipeline(ghosts);
                pass.dispatch_workgroups(made.region.x.div_ceil(8), made.region.y.div_ceil(8), 1);
                pass.set_bind_group(0, &forward, &[]);
            }
            // The glare: one workgroup per pair of opposite columns.
            pass.set_pipeline(columns_glare);
            pass.dispatch_workgroups(n / 2 + 1, 1, 1);
            pass.set_bind_group(1, &flare_output, &[]);
            if has_ghosts {
                pass.set_bind_group(0, &add_ghosts, &[]);
            }
            pass.set_pipeline(rows_inverse_glare);
            pass.dispatch_workgroups(region.y, 1, 1);
        }
    }
    if STAGE == MAKE {
        #[cfg(feature = "timing")]
        if let Some((t, slot)) = timing {
            t.pause(ctx.command_encoder(), &textures.flare.default_view, slot);
        }
        time_span.end(ctx.command_encoder());
        return;
    }
    let settled = settle::settle(
        entity,
        &history,
        &settle_pipeline,
        &pipeline_cache,
        &render_queue,
        &textures.flare.default_view,
        &mut ctx,
    );
    let composite_group = render_device.create_bind_group(
        Some("lens_flare_composite_bind_group"),
        &pipeline_cache.get_bind_group_layout(&pipeline.composite_layout),
        &BindGroupEntries::sequential((
            uniform.clone(),
            source,
            &pipeline.sampler,
            settled.as_ref().unwrap_or(&textures.flare.default_view),
        )),
    );
    {
        // In the same encoder as the compute pass, so the two are submitted together.
        let mut pass = ctx
            .command_encoder()
            .begin_render_pass(&RenderPassDescriptor {
                label: Some("lens_flare_composite"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: destination,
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

    /// The flare is added right after this one pass. If a Bevy update changes that, the ordering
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
