//! Keeps flares made after temporal antialiasing as bright and as steady as ones made before it.
//! See the top of `light.wesl`.

use bevy::{
    asset::{AssetServer, Handle, load_embedded_asset},
    ecs::{
        entity::{Entity, EntityHashMap},
        resource::Resource,
        system::{Commands, Query, Res, ResMut},
    },
    math::{UVec2, UVec4, Vec4},
    render::{
        render_resource::{
            BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
            BufferDescriptor, BufferUsages, CachedComputePipelineId, ComputePassDescriptor,
            ComputePipelineDescriptor, Extent3d, PipelineCache, SamplerBindingType, ShaderStages,
            ShaderType, StorageTextureAccess, Texture, TextureDescriptor, TextureDimension,
            TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor, UniformBuffer,
            binding_types::{
                sampler, storage_buffer_sized, texture_2d, texture_storage_2d, uniform_buffer,
            },
        },
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::{ExtractedView, ViewTarget},
    },
    shader::Shader,
    utils::default,
};

use crate::{
    ExtractedLensFlare, Fireflies, KernelCache, LAYER_FORMAT, LensFlarePipeline, LensFlareTextures,
};

/// The side of a tile in pixels. Must match `TILE` in `light.wesl`.
const TILE: u32 = 64;
/// One over the number of frames that the running averages settle over: a few rounds of TAA's
/// jitter, which repeats every 8 frames.
const WEIGHT: f32 = 0.05;

/// This frame's weight in the average of the finished glare: TAA's own.
const SETTLE_WEIGHT: f32 = 0.1;

#[derive(ShaderType, Clone, Copy, Default)]
struct LightParams {
    view: UVec4,
    tiles: UVec2,
    after: u32,
    weight: f32,
    max_gain: f32,
    min_gain: f32,
}

/// The number of tiles across a view. At least two each way: the flare reads a one-texel gain
/// texture as none.
pub(crate) fn tiles(viewport: UVec4) -> UVec2 {
    UVec2::new(viewport.z, viewport.w)
        .map(|size| size.div_ceil(TILE))
        .max(UVec2::splat(2))
}

struct ViewLight {
    tiles: UVec2,
    buffer: Buffer,
    /// The averaged glare and ghosts, this frame's and last frame's, which swap each frame.
    glare: [Texture; 2],
    ghosts: [Texture; 2],
    /// Frames averaged so far.
    frames: u32,
}

/// Each view's tiles, kept from frame to frame.
#[derive(Resource, Default)]
pub struct Light(EntityHashMap<ViewLight>);

#[derive(Resource)]
pub struct LightPipeline {
    layout: BindGroupLayoutDescriptor,
    settle_layout: BindGroupLayoutDescriptor,
    measure: CachedComputePipelineId,
    update: CachedComputePipelineId,
    settle: CachedComputePipelineId,
}

pub(crate) fn init_light_pipeline(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    asset_server: Res<AssetServer>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "lens_flare_light_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<LightParams>(false),
                texture_2d(TextureSampleType::Float { filterable: true }),
                storage_buffer_sized(false, None),
                texture_storage_2d(LAYER_FORMAT, StorageTextureAccess::WriteOnly),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );
    let settle_layout = BindGroupLayoutDescriptor::new(
        "lens_flare_settle_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_storage_2d(LAYER_FORMAT, StorageTextureAccess::WriteOnly),
                uniform_buffer::<Vec4>(false),
            ),
        ),
    );
    let shader = load_embedded_asset!(asset_server.as_ref(), "light.wesl");
    let settle_shader = load_embedded_asset!(asset_server.as_ref(), "settle.wesl");
    let queue =
        |entry: &'static str, layout: &BindGroupLayoutDescriptor, shader: &Handle<Shader>| {
            pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(format!("lens_flare_light_{entry}").into()),
                layout: vec![layout.clone()],
                shader: shader.clone(),
                entry_point: Some(entry.into()),
                ..default()
            })
        };
    let measure = queue("measure", &layout, &shader);
    let update = queue("update", &layout, &shader);
    let settle = queue("settle", &settle_layout, &settle_shader);
    commands.insert_resource(LightPipeline {
        layout,
        settle_layout,
        measure,
        update,
        settle,
    });
}

pub(crate) fn prepare_light(
    mut light: ResMut<Light>,
    render_device: Res<RenderDevice>,
    views: Query<(Entity, &ExtractedView, &ExtractedLensFlare)>,
    kernels: Res<KernelCache>,
) {
    light
        .0
        .retain(|entity, _| views.get(*entity).is_ok_and(|(_, _, e)| e.corrects_light()));
    for (entity, view, extracted) in &views {
        if !extracted.corrects_light() {
            continue;
        }
        let tiles = tiles(view.viewport);
        let Some(kernels) = kernels.0.get(&entity) else {
            continue;
        };
        let glare = kernels.key.region;
        let ghosts = match &kernels.ghosts {
            Some(ghosts) if !ghosts.disks.is_empty() => glare,
            _ => UVec2::ONE,
        };
        if let Some(old) = light.0.get_mut(&entity)
            && old.tiles == tiles
            && size(&old.glare[0]) == glare
            && size(&old.ghosts[0]) == ghosts
        {
            old.frames = old.frames.saturating_add(1);
            continue;
        }
        let buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("lens_flare_light"),
            size: tiles.x as u64 * tiles.y as u64 * 4 * 4,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let history = |size: UVec2| {
            [(); 2].map(|_| {
                render_device.create_texture(&TextureDescriptor {
                    label: Some("lens_flare_history"),
                    size: Extent3d {
                        width: size.x,
                        height: size.y,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: LAYER_FORMAT,
                    usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            })
        };
        light.0.insert(
            entity,
            ViewLight {
                tiles,
                buffer,
                glare: history(glare),
                ghosts: history(ghosts),
                frames: 0,
            },
        );
    }
}

fn size(texture: &Texture) -> UVec2 {
    UVec2::new(texture.width(), texture.height())
}

/// Averages this frame's glare and ghosts into the view's history, and returns the results to draw.
/// `None` when the view's light isn't corrected.
pub(crate) fn settle(
    entity: Entity,
    light: &Light,
    pipeline: &LightPipeline,
    pipeline_cache: &PipelineCache,
    render_queue: &RenderQueue,
    glare: &TextureView,
    ghosts: Option<&TextureView>,
    ctx: &mut RenderContext,
) -> Option<(TextureView, Option<TextureView>)> {
    let light = light.0.get(&entity)?;
    let settle = pipeline_cache.get_compute_pipeline(pipeline.settle)?;
    let render_device = ctx.render_device().clone();
    let weight = SETTLE_WEIGHT.max(1.0 / (light.frames + 1) as f32);
    let mut uniform = UniformBuffer::from(Vec4::splat(weight));
    uniform.write_buffer(&render_device, render_queue);
    let layout = pipeline_cache.get_bind_group_layout(&pipeline.settle_layout);
    let now = light.frames as usize % 2;
    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("lens_flare_settle"),
            timestamp_writes: None,
        });
    pass.set_pipeline(settle);
    let mut run = |current: &TextureView, history: &[Texture; 2]| {
        let [output, old] =
            [now, 1 - now].map(|i| history[i].create_view(&TextureViewDescriptor::default()));
        let group = render_device.create_bind_group(
            Some("lens_flare_settle_bind_group"),
            &layout,
            &BindGroupEntries::sequential((current, &old, &output, uniform.binding()?)),
        );
        let size = size(&history[now]);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(size.x.div_ceil(8), size.y.div_ceil(8), 1);
        Some(output)
    };
    let glare = run(glare, &light.glare)?;
    let ghosts = match ghosts {
        Some(ghosts) => Some(run(ghosts, &light.ghosts)?),
        None => None,
    };
    Some((glare, ghosts))
}

/// Measures the image's light just before TAA, or with `AFTER` just after it, and then works out
/// the gain.
pub(crate) fn measure_light<const AFTER: bool>(
    view: ViewQuery<(
        Entity,
        &ExtractedView,
        &ViewTarget,
        &ExtractedLensFlare,
        &LensFlareTextures,
    )>,
    light: Res<Light>,
    pipeline: Res<LightPipeline>,
    flare: Res<LensFlarePipeline>,
    pipeline_cache: Res<PipelineCache>,
    render_queue: Res<RenderQueue>,
    mut ctx: RenderContext,
) {
    let (entity, extracted_view, view_target, extracted, textures) = view.into_inner();
    let (Some(light), Some(gain)) = (light.0.get(&entity), &textures.gain) else {
        return;
    };
    let (Some(measure), Some(update)) = (
        pipeline_cache.get_compute_pipeline(pipeline.measure),
        pipeline_cache.get_compute_pipeline(pipeline.update),
    ) else {
        return;
    };
    // The firefly treatments take light from single bright pixels on purpose, so what TAA took from
    // them stays gone.
    let max_gain = match extracted.settings.fireflies {
        Fireflies::Off => 16.0,
        _ => 1.0,
    };
    let render_device = ctx.render_device().clone();
    let mut uniform = UniformBuffer::from(LightParams {
        view: extracted_view.viewport,
        tiles: light.tiles,
        after: AFTER as u32,
        weight: WEIGHT.max(1.0 / (light.frames + 1) as f32),
        max_gain,
        min_gain: 1.0,
    });
    uniform.write_buffer(&render_device, &render_queue);
    let Some(uniform) = uniform.binding() else {
        return;
    };
    let group = render_device.create_bind_group(
        Some("lens_flare_light_bind_group"),
        &pipeline_cache.get_bind_group_layout(&pipeline.layout),
        &BindGroupEntries::sequential((
            uniform,
            view_target.main_texture_view(),
            light.buffer.as_entire_buffer_binding(),
            &gain.default_view,
            &flare.sampler,
        )),
    );
    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("lens_flare_light"),
            timestamp_writes: None,
        });
    pass.set_bind_group(0, &group, &[]);
    pass.set_pipeline(measure);
    pass.dispatch_workgroups(light.tiles.x, light.tiles.y, 1);
    if AFTER {
        pass.set_pipeline(update);
        pass.dispatch_workgroups(light.tiles.x.div_ceil(8), light.tiles.y.div_ceil(8), 1);
    }
}
