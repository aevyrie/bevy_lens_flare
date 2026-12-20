//! Physically based lens glare and lens flare for Bevy, as a standalone plugin.
//!
//! Add [`LensFlarePlugin`] to the app and [`LensFlare`] to an HDR camera. See [`LensFlare`] for
//! how it works.

mod lens;
mod psf;
#[cfg(feature = "timing")]
pub mod timing;

pub use lens::{Coating, LensDesign, LensSurface};
pub use psf::{Aperture, Obstruction};
use std::sync::Arc;

use bevy::{
    app::{App, Plugin, PostUpdate},
    asset::{
        AssetEvent, AssetId, AssetServer, Assets, Handle, embedded_asset, load_embedded_asset,
    },
    camera::{Camera, Hdr, Projection},
    core_pipeline::{
        FullscreenShader,
        schedule::{Core3d, Core3dSystems},
    },
    ecs::{
        component::Component,
        entity::{Entity, EntityHashMap},
        message::MessageReader,
        query::{QueryItem, With},
        reflect::ReflectComponent,
        resource::Resource,
        schedule::IntoScheduleConfigs,
        system::{Commands, Query, Res, ResMut},
    },
    image::Image,
    log::info,
    log::warn,
    math::{UVec2, Vec2},
    platform::collections::{HashMap, HashSet},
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
            TextureUsages, TextureViewDescriptor, TextureViewDimension, UniformBuffer,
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
/// doesn't fully settle small, very bright lights: its sub-pixel jitter catches a different share
/// of each one every frame. Glare computed after TAA pulses with them, and TAA, which averages
/// frames after compressing them (`x / (1 + x)`), also takes some of their light while the camera
/// moves. In the showroom example, glare run before TAA changed 1.0% from frame to frame against
/// 5.7% after it, and kept 10 to 25% more light in a pan past the lamps. Run before TAA, glare
/// can trail behind a fast-moving light through TAA's history. Set
/// [`after_taa`](Self::after_taa) to `true` to run after TAA, as Bevy's bloom does.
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
    /// them. Off by default (`0.0`): with the 1024 grid they cost about two and a half times as much
    /// as the glare.
    pub ghost_intensity: f32,
    /// The side of the square FFT grid: `512` or `1024` (the default). The image fills up to half
    /// of its width, and the rest keeps the glare from wrapping around the screen. Each grid cell
    /// covers a whole number of screen pixels: at 1080p, 4 x 4 with `1024` and 8 x 8 with `512`,
    /// and twice as wide at 4K. Larger is sharper and slower.
    pub resolution: u32,
    /// What spreads the light: a lens's diffraction and scattering (the default), or the same
    /// blur as Bevy's `Bloom`, for comparing.
    pub glare: Glare,
    /// Run after temporal antialiasing, as Bevy's bloom does, rather than before it (the
    /// default). See the type's docs for the difference.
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
    /// No ghosts. On the 512 grid, where it costs about two thirds as much as Bloom at 4K.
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
}

impl SyncComponent<RenderApp> for LensFlare {
    type Target = (ExtractedLensFlare, LensFlareTextures);
}

impl ExtractComponent<RenderApp> for LensFlare {
    type QueryData = (&'static Self, Option<&'static Projection>);
    type QueryFilter = With<Camera>;
    type Out = ExtractedLensFlare;

    fn extract_component((settings, projection): QueryItem<Self::QueryData>) -> Option<Self::Out> {
        let vertical_fov = match projection {
            Some(Projection::Perspective(perspective)) => perspective.fov,
            _ => 50f32.to_radians(),
        };
        Some(ExtractedLensFlare {
            settings: settings.clone(),
            vertical_fov,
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
    let Some(images) = images else { return };
    for id in wanted {
        if masks.0.contains_key(&id) && !changed.contains(&id) {
            continue;
        }
        let Some(image) = images.get(id) else {
            continue;
        };
        match psf::MaskPixels::from_image(image) {
            Some(pixels) => {
                masks.0.insert(id, Arc::new(pixels));
            }
            None => warn!(
                "lens flare: can't read the aperture mask's pixels; keep them on the CPU \
                 (RenderAssetUsages::MAIN_WORLD) and use an uncompressed format"
            ),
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
            .add_systems(RenderStartup, init_pipeline)
            .add_systems(
                Render,
                (
                    prepare_pipelines.in_set(RenderSystems::Prepare),
                    prepare_kernels.in_set(RenderSystems::PrepareResources),
                    prepare_textures.in_set(RenderSystems::PrepareResources),
                ),
            )
            // Each camera runs in one of the two, by its `after_taa`.
            .add_systems(
                Core3d,
                (
                    lens_flare::<false>
                        .before(bevy::anti_alias::taa::temporal_anti_alias)
                        .in_set(Core3dSystems::EarlyPostProcess),
                    lens_flare::<true>
                        .before(bevy::core_pipeline::tonemapping::tonemapping)
                        .in_set(Core3dSystems::PostProcess),
                ),
            );
        #[cfg(feature = "timing")]
        timing::install(app);
    }
}

/// One ghost, as the shader reads it.
#[derive(ShaderType, Clone, Copy, Default)]
struct GpuGhost {
    scale: bevy::math::Vec4,
    bin: bevy::math::Vec4,
    gain: bevy::math::Vec4,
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
    /// The share of the glare in the core blur, or 0 without one.
    core_weight: f32,
    /// The core blur's sigma, in texels of the core textures.
    core_sigma: f32,
    /// How many pixels of the shrink source each core texel covers along each axis.
    core_scale: u32,
    ghosts: [GpuGhost; MAX_GHOSTS],
}

/// What the kernels depend on. When it changes, they are rebuilt.
#[derive(Clone, PartialEq)]
struct KernelKey {
    n: u32,
    region: UVec2,
    aperture: Aperture,
    starburst_size: f32,
    halo: f32,
    mask: MaskKey,
    ghosts: lens::GhostKey,
    glare: Glare,
}

/// A view's kernels and FFT grids.
struct ViewKernels {
    key: KernelKey,
    /// The glare kernel's spectrum.
    glare: Buffer,
    /// Aperture-disk spectra, two per buffer.
    disks: Vec<Buffer>,
    /// The number of aperture-disk radii.
    bin_count: u32,
    /// Ghosts, with their blur radius as an index into the radii.
    ghosts: Vec<GpuGhost>,
    /// The part of the glare too narrow for the grid, blurred at half the screen's resolution
    /// instead: `(sigma as a fraction of the image's height, weight)`.
    core: Option<(f32, f32)>,
    /// The grid the forward FFT runs on, which then holds the image's spectrum.
    spectrum: Buffer,
    /// The grid for each inverse FFT.
    scratch: Buffer,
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
    core: Option<CoreTextures>,
}

/// The core blur's two textures, each the shrink source made `scale` times smaller. The shrink
/// writes `blurred`, the blur across reads it into `across`, and the blur down reads that back
/// into `blurred`.
struct CoreTextures {
    blurred: CachedTexture,
    across: CachedTexture,
    scale: u32,
}

/// How many times smaller than the shrink source the core blur runs: about 512 pixels tall, the
/// height of the first mip of Bevy's bloom, which sets how sharp its glow can be.
fn core_scale(source: UVec2) -> u32 {
    ((source.y as f32 / 512.0).round() as u32).max(1)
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
    region: UVec2,
    mask: Option<Arc<psf::MaskPixels>>,
) -> psf::GlareSettings {
    psf::GlareSettings {
        aperture: settings.aperture.clone(),
        airy_radius: settings.starburst_size * region.y as f32,
        halo: settings.halo,
        halo_falloff: 2.5,
        mask,
    }
}

/// The airy radius of a real lens at `f_number`, as a fraction of the height of a full-frame
/// sensor: 1.22 λ N / 24 mm, at 550 nm.
fn real_airy_fraction(f_number: f32) -> f32 {
    1.22 * 550e-9 * f_number / 0.024
}

/// The share of each pixel's light that goes into the glare. Far from its core, a diffraction
/// pattern holds energy in proportion to its size, so a pattern drawn `k` times larger than a real
/// lens's is weighted by `1 / k` to put the same light into its spikes. The halo is extra, on top
/// of the diffraction.
fn glare_fraction(settings: &LensFlare, n: u32, region: UVec2) -> f32 {
    if settings.glare == Glare::Bloom {
        return (psf::BLOOM_INTENSITY * settings.intensity.max(0.0)).min(1.0);
    }
    let airy = psf::effective_airy_radius(settings.starburst_size * region.y as f32, n as usize);
    let drawn = airy / region.y as f32;
    let diffraction = real_airy_fraction(settings.f_number.max(0.5)) / drawn;
    (settings.intensity.max(0.0) * diffraction / (1.0 - settings.halo.clamp(0.0, 0.9))).min(1.0)
}

fn fft_size(settings: &LensFlare) -> u32 {
    match settings.resolution {
        1024.. => 1024,
        _ => 512,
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
        let n = fft_size(settings);
        let size = UVec2::new(view.viewport.z, view.viewport.w).max(UVec2::ONE);
        let region = image_region(n, size);
        let ghost_setup = lens::GhostSetup {
            lens: settings.lens.clone(),
            f_number: settings.f_number,
            vertical_fov: extracted.vertical_fov,
            region,
        };
        let key = KernelKey {
            n,
            region,
            aperture: settings.aperture.clone(),
            starburst_size: settings.starburst_size,
            halo: settings.halo,
            mask: MaskKey(mask.clone()),
            ghosts: ghost_setup.key(),
            glare: settings.glare,
        };
        if cache.0.get(&entity).is_some_and(|k| k.key == key) {
            // The ghosts' brightness is applied per frame, so it can change freely.
            continue;
        }

        let start = bevy::platform::time::Instant::now();
        let (kernels, core) = match settings.glare {
            Glare::Lens => (
                psf::glare_kernel(&glare_settings(settings, region, mask), n as usize),
                None,
            ),
            Glare::Bloom => {
                let split = psf::split_bloom(region.y as f32);
                (
                    psf::gaussian_kernel(&split.grid, region.y as f32, n as usize),
                    split.core,
                )
            }
        };
        let ghosts = ghost_setup.ghosts();
        let disks = psf::disk_kernels(&settings.aperture, &ghosts.radii, n as usize);
        info!(
            "lens flare: built kernels for a {n}x{n} grid, {} ghosts, {} blur radii in {:.0?}",
            ghosts.ghosts.len(),
            ghosts.radii.len(),
            start.elapsed()
        );

        let storage = |label: &'static str, data: &[[f32; 4]]| {
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: BufferUsages::STORAGE,
            })
        };
        let grid = |label: &'static str| {
            render_device.create_buffer(&bevy::render::render_resource::BufferDescriptor {
                label: Some(label),
                size: (n as u64) * (n as u64) * 16,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        // Reuse the grids when only the kernels change.
        let (spectrum, scratch) = match cache.0.remove(&entity) {
            Some(old) if old.key.n == n => (old.spectrum, old.scratch),
            _ => (grid("lens_flare_spectrum"), grid("lens_flare_scratch")),
        };
        cache.0.insert(
            entity,
            ViewKernels {
                key,
                glare: storage(
                    "lens_flare_glare_kernel",
                    &column_major(&kernels.glare, n as usize),
                ),
                disks: disks
                    .iter()
                    .map(|pair| storage("lens_flare_disk_kernels", &column_major(pair, n as usize)))
                    .collect(),
                bin_count: ghosts.radii.len() as u32,
                ghosts: ghosts.ghosts,
                core,
                spectrum,
                scratch,
            },
        );
    }
}

/// A row-major `n` x `n` grid stored column by column, as the shader keeps its grids.
fn column_major(grid: &[[f32; 4]], n: usize) -> Vec<[f32; 4]> {
    (0..n * n).map(|i| grid[(i % n) * n + i / n]).collect()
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
        let half = kernels.key.n / 2;
        // Two layers at least, so the view is always an array.
        let blur_layers = kernels.bin_count.max(2);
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
        let core = kernels.core.map(|_| {
            let scale = core_scale(source);
            let (width, height) = (source.x.div_ceil(scale), source.y.div_ceil(scale));
            CoreTextures {
                blurred: texture("lens_flare_core", width, height, 1),
                across: texture("lens_flare_core_across", width, height, 1),
                scale,
            }
        });
        commands.entity(entity).insert(LensFlareTextures {
            clamped,
            rows,
            core,
            glare: texture("lens_flare_glare", region.x, region.y, 1),
            blurs: texture("lens_flare_blurs", half, half, blur_layers),
            // At the image region's size: the ghosts come from blurs at half that, so drawing them
            // larger adds no detail. At twice the size, the ghost pass cost four times as much,
            // and with ghosts boosted 30 times, pixels differed by under 0.1 out of 255 on average.
            ghosts: texture("lens_flare_ghosts", region.x, region.y, 1),
        });
    }
}

#[derive(Resource)]
pub struct LensFlarePipeline {
    compute_layout: BindGroupLayoutDescriptor,
    output_layout: BindGroupLayoutDescriptor,
    composite_layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    /// For the blurs, which wrap around the grid like the FFT does.
    repeat_sampler: Sampler,
    shader: Handle<Shader>,
    fullscreen_shader: FullscreenShader,
    /// Pipelines for each FFT grid size, queued on first use.
    compute: Vec<(u32, ComputePipelines)>,
    /// The composite pipeline for each main texture format.
    composite: Vec<(TextureFormat, CachedRenderPipelineId)>,
    /// Draws the ghosts.
    ghosts: Option<CachedRenderPipelineId>,
}

#[derive(Clone, Copy)]
struct ComputePipelines {
    rows_forward: CachedComputePipelineId,
    columns_forward: CachedComputePipelineId,
    columns_inverse_glare: CachedComputePipelineId,
    columns_glare: CachedComputePipelineId,
    rows_inverse_glare: CachedComputePipelineId,
    columns_inverse_disk_a: CachedComputePipelineId,
    columns_inverse_disk_b: CachedComputePipelineId,
    rows_inverse_blur: CachedComputePipelineId,
    clamp_fireflies: CachedComputePipelineId,
    shrink_columns: CachedComputePipelineId,
    core_shrink: CachedComputePipelineId,
    core_across: CachedComputePipelineId,
    core_down: CachedComputePipelineId,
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
                sampler(SamplerBindingType::Filtering),
                texture_2d(TextureSampleType::Float { filterable: true }),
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
    let repeat_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: Some("lens_flare_repeat_sampler"),
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        address_mode_u: bevy::render::render_resource::AddressMode::Repeat,
        address_mode_v: bevy::render::render_resource::AddressMode::Repeat,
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
        repeat_sampler,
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
    views: Query<(&ExtractedView, &ExtractedLensFlare)>,
) {
    for (_, extracted) in &views {
        let n = fft_size(&extracted.settings);
        if pipeline.compute.iter().any(|(size, _)| *size == n) {
            continue;
        }
        let queue = |entry: &'static str, with_output: bool| {
            let mut shader_defs: Vec<ShaderDefVal> = vec!["COMPUTE".into()];
            match n {
                1024 => shader_defs.push("FFT_1024".into()),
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
        let pipelines = ComputePipelines {
            rows_forward: queue("fft_rows_forward", false),
            columns_forward: queue("fft_columns_forward", false),
            columns_inverse_glare: queue("fft_columns_inverse_glare", false),
            columns_glare: queue("fft_columns_glare", false),
            rows_inverse_glare: queue("fft_rows_inverse_glare", true),
            columns_inverse_disk_a: queue("fft_columns_inverse_disk_a", false),
            columns_inverse_disk_b: queue("fft_columns_inverse_disk_b", false),
            rows_inverse_blur: queue("fft_rows_inverse_blur", true),
            clamp_fireflies: queue("clamp_fireflies", true),
            shrink_columns: queue("shrink_columns", true),
            core_shrink: queue("core_shrink", true),
            core_across: queue("core_across", true),
            core_down: queue("core_down", true),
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
/// Renders the effect for cameras whose `after_taa` is `AFTER_TAA`.
pub fn lens_flare<const AFTER_TAA: bool>(
    view: ViewQuery<(Entity, &ViewTarget, &ExtractedLensFlare, &LensFlareTextures)>,
    pipeline: Res<LensFlarePipeline>,
    pipeline_cache: Res<PipelineCache>,
    cache: Res<KernelCache>,
    render_queue: Res<RenderQueue>,
    #[cfg(feature = "timing")] timing: Option<Res<timing::Timing>>,
    mut ctx: RenderContext,
) {
    let (entity, view_target, extracted, textures) = view.into_inner();
    if extracted.settings.after_taa != AFTER_TAA {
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
        Some(columns_inverse_disk_a),
        Some(columns_inverse_disk_b),
        Some(rows_inverse_blur),
        Some(clamp_fireflies),
        Some(shrink_columns),
        Some(core_shrink),
        Some(core_across),
        Some(core_down),
        Some(composite),
        Some(ghosts),
    ) = (
        get(ids.rows_forward),
        get(ids.columns_forward),
        get(ids.columns_inverse_glare),
        get(ids.columns_glare),
        get(ids.rows_inverse_glare),
        get(ids.columns_inverse_disk_a),
        get(ids.columns_inverse_disk_b),
        get(ids.rows_inverse_blur),
        get(ids.clamp_fireflies),
        get(ids.shrink_columns),
        get(ids.core_shrink),
        get(ids.core_across),
        get(ids.core_down),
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

    // Ghost brightness is applied here, so that changing it needs no new kernels. With no ghosts,
    // their blurs are skipped.
    let bin_count = if settings.ghost_intensity > 0.0 {
        kernels.bin_count
    } else {
        0
    };
    let mut params = Params {
        region: kernels.key.region,
        bin_count,
        ghost_count: kernels.ghosts.len().min(MAX_GHOSTS) as u32,
        intensity: glare_fraction(settings, n, kernels.key.region),
        grid: n,
        compress: match settings.fireflies {
            Fireflies::Off => 0,
            Fireflies::Clamp => 1,
            Fireflies::Bloom => 2,
        },
        rows_shrunk: textures.rows.is_some() as u32,
        ..default()
    };
    if let (Some((sigma, weight)), Some(core)) = (kernels.core, &textures.core) {
        // In core texels: the shrink and the bilinear read back add 1/12 and 1/6 of a texel
        // squared to the blur's variance.
        let texels = sigma * core.blurred.texture.height() as f32;
        params.core_weight = weight;
        params.core_sigma = (texels * texels - 0.25).max(0.0).sqrt();
        params.core_scale = core.scale;
    }
    for (slot, ghost) in params.ghosts.iter_mut().zip(&kernels.ghosts) {
        *slot = GpuGhost {
            gain: ghost.gain * settings.ghost_intensity.max(0.0),
            ..*ghost
        };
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
    let compute_group_from = |source: &bevy::render::render_resource::TextureView,
                              data: &Buffer,
                              spectrum: &Buffer,
                              disks: &Buffer| {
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
    // The core blur's passes, each a source and an output: the shrink, across, then down.
    let core = textures.core.as_ref().map(|core| {
        let reading = |source| {
            compute_group_from(source, &kernels.spectrum, &kernels.scratch, &kernels.glare)
        };
        (
            [
                (reading(shrink_source), output(&core.blurred, 0)),
                (reading(&core.blurred.default_view), output(&core.across, 0)),
                (reading(&core.across.default_view), output(&core.blurred, 0)),
            ],
            core.blurred.texture.size(),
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
    let inverse_disks: Vec<_> = kernels
        .disks
        .iter()
        .map(|disks| compute_group(&kernels.scratch, &kernels.spectrum, disks))
        .collect();
    let glare_output = output(&textures.glare, 0);
    let blur_outputs: Vec<_> = (0..kernels.bin_count)
        .map(|layer| output(&textures.blurs, layer))
        .collect();
    let blurs_view = textures.blurs.texture.create_view(&TextureViewDescriptor {
        label: Some("lens_flare_blurs"),
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    // Without a core blur, the glare is bound in the core's place and never read.
    let core_view = match &textures.core {
        Some(core) => &core.blurred.default_view,
        None => &textures.glare.default_view,
    };
    // The ghosts pass draws into the ghost texture, so it binds the glare in its place.
    let composite_group = |label, ghosts| {
        render_device.create_bind_group(
            Some(label),
            &pipeline_cache.get_bind_group_layout(&pipeline.composite_layout),
            &BindGroupEntries::sequential((
                uniform.clone(),
                post_process.source,
                &pipeline.sampler,
                &textures.glare.default_view,
                &blurs_view,
                &pipeline.repeat_sampler,
                ghosts,
                core_view,
            )),
        )
    };
    let ghosts_group =
        composite_group("lens_flare_ghosts_bind_group", &textures.glare.default_view);
    let composite_group = composite_group(
        "lens_flare_composite_bind_group",
        &textures.ghosts.default_view,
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
                let size = post_process.source_texture.size();
                pass.set_bind_group(0, group, &[]);
                pass.set_bind_group(1, output, &[]);
                pass.set_pipeline(clamp_fireflies);
                pass.dispatch_workgroups(size.width.div_ceil(32), size.height.div_ceil(32), 1);
            }
            if let Some((passes, size)) = &core {
                for ((group, output), pipeline) in
                    passes.iter().zip([core_shrink, core_across, core_down])
                {
                    pass.set_bind_group(0, group, &[]);
                    pass.set_bind_group(1, output, &[]);
                    pass.set_pipeline(pipeline);
                    pass.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
                }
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
        let half = n / 2;
        for bin in 0..bin_count as usize {
            let columns = if bin % 2 == 0 {
                columns_inverse_disk_a
            } else {
                columns_inverse_disk_b
            };
            pass.set_bind_group(0, &inverse_disks[bin / 2], &[]);
            pass.set_bind_group(1, &blur_outputs[bin], &[]);
            pass.set_pipeline(columns);
            pass.dispatch_workgroups(half, 1, 1);
            pass.set_pipeline(rows_inverse_blur);
            pass.dispatch_workgroups(half, 1, 1);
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

    /// At f/8 the default glare matches real diffraction with about 3% of the light, whatever the
    /// grid size, and halves with the f-number.
    #[test]
    fn glare_fraction_follows_the_lens() {
        let size = UVec2::new(1920, 1080);
        for n in [512, 1024] {
            let mut settings = LensFlare {
                resolution: n,
                ..default()
            };
            let region = image_region(n, size);
            let airy =
                psf::effective_airy_radius(settings.starburst_size * region.y as f32, n as usize);
            let at_f8 = glare_fraction(&settings, n, region);
            // Spike energy beyond a radius scales with the pattern's size times its weight.
            let matched = at_f8 * (1.0 - settings.halo) * airy / region.y as f32;
            assert!((matched / real_airy_fraction(8.0) - 1.0).abs() < 1e-4);
            settings.f_number = 4.0;
            assert!((glare_fraction(&settings, n, region) / at_f8 - 0.5).abs() < 1e-4);
        }
        let region = image_region(1024, size);
        let at_f8 = glare_fraction(&LensFlare::default(), 1024, region);
        assert!((0.02..0.04).contains(&at_f8), "{at_f8}");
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
        let n = fft_size(&settings);
        let region = image_region(n, UVec2::new(1920, 1080));
        let kernels = psf::glare_kernel(&glare_settings(&settings, region, None), n as usize);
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
