//! Averages the flare over frames, on cameras with temporal antialiasing.
//!
//! The flare is made before TAA, whose sub-pixel jitter catches a different share of each small light
//! every frame. A flare is proportional to its light, so whole rays and glows would flicker with it.
//!
//! It is cheap because it runs on the flare before it is stretched over the screen: 480 x 270
//! texels on the default grid, for both 1080p and 4K. Each texel takes two reads and a write, and
//! the history takes 4 MB, or 2 MB without ghosts. Cameras without TAA skip it.

use bevy::{
    asset::{AssetServer, load_embedded_asset},
    ecs::{
        entity::{Entity, EntityHashMap},
        resource::Resource,
        system::{Commands, Query, Res, ResMut},
    },
    math::{UVec2, Vec4},
    render::{
        render_resource::{
            BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
            CachedComputePipelineId, ComputePassDescriptor, ComputePipelineDescriptor, Extent3d,
            PipelineCache, ShaderStages, StorageTextureAccess, Texture, TextureDescriptor,
            TextureDimension, TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor,
            UniformBuffer,
            binding_types::{texture_2d, texture_storage_2d, uniform_buffer},
        },
        renderer::{RenderContext, RenderDevice, RenderQueue},
    },
    utils::default,
};

use crate::{ExtractedLensFlare, KernelCache, LAYER_FORMAT};

/// This frame's weight in the average: TAA's own.
const WEIGHT: f32 = 0.1;

struct ViewHistory {
    /// The averaged glare and ghosts, this frame's and last frame's, which swap each frame.
    glare: [Texture; 2],
    ghosts: [Texture; 2],
    /// Frames averaged so far.
    frames: u32,
}

/// Each view's averages, kept from frame to frame.
#[derive(Resource, Default)]
pub struct History(EntityHashMap<ViewHistory>);

#[derive(Resource)]
pub struct SettlePipeline {
    layout: BindGroupLayoutDescriptor,
    settle: CachedComputePipelineId,
}

pub(crate) fn init_settle_pipeline(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    asset_server: Res<AssetServer>,
) {
    let layout = BindGroupLayoutDescriptor::new(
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
    let settle = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("lens_flare_settle".into()),
        layout: vec![layout.clone()],
        shader: load_embedded_asset!(asset_server.as_ref(), "settle.wesl"),
        entry_point: Some("settle".into()),
        ..default()
    });
    commands.insert_resource(SettlePipeline { layout, settle });
}

pub(crate) fn prepare_history(
    mut history: ResMut<History>,
    render_device: Res<RenderDevice>,
    views: Query<(Entity, &ExtractedLensFlare)>,
    kernels: Res<KernelCache>,
) {
    history
        .0
        .retain(|entity, _| views.get(*entity).is_ok_and(|(_, e)| e.taa));
    for (entity, extracted) in &views {
        if !extracted.taa {
            continue;
        }
        let Some(kernels) = kernels.0.get(&entity) else {
            continue;
        };
        let glare = kernels.key.region;
        let ghosts = match &kernels.ghosts {
            Some(ghosts) if !ghosts.disks.is_empty() => glare,
            _ => UVec2::ONE,
        };
        if let Some(old) = history.0.get_mut(&entity)
            && size(&old.glare[0]) == glare
            && size(&old.ghosts[0]) == ghosts
        {
            old.frames = old.frames.saturating_add(1);
            continue;
        }
        let textures = |size: UVec2| {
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
        history.0.insert(
            entity,
            ViewHistory {
                glare: textures(glare),
                ghosts: textures(ghosts),
                frames: 0,
            },
        );
    }
}

fn size(texture: &Texture) -> UVec2 {
    UVec2::new(texture.width(), texture.height())
}

/// Averages this frame's glare and ghosts into the view's history, and returns the results to draw.
/// `None` when the view's flare isn't averaged.
pub(crate) fn settle(
    entity: Entity,
    history: &History,
    pipeline: &SettlePipeline,
    pipeline_cache: &PipelineCache,
    render_queue: &RenderQueue,
    glare: &TextureView,
    ghosts: Option<&TextureView>,
    ctx: &mut RenderContext,
) -> Option<(TextureView, Option<TextureView>)> {
    let view = history.0.get(&entity)?;
    let settle = pipeline_cache.get_compute_pipeline(pipeline.settle)?;
    let render_device = ctx.render_device().clone();
    let weight = WEIGHT.max(1.0 / (view.frames + 1) as f32);
    let mut uniform = UniformBuffer::from(Vec4::splat(weight));
    uniform.write_buffer(&render_device, render_queue);
    let layout = pipeline_cache.get_bind_group_layout(&pipeline.layout);
    let now = view.frames as usize % 2;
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
    let glare = run(glare, &view.glare)?;
    let ghosts = match ghosts {
        Some(ghosts) => Some(run(ghosts, &view.ghosts)?),
        None => None,
    };
    Some((glare, ghosts))
}
