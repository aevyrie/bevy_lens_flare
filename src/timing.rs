//! GPU timing of the lens flare, for measuring: with the `timing` feature, every 120 frames two
//! times are logged as percentiles.
//!
//! - The compute pass (the downsample, transforms and blurs), from timestamps at its start and
//!   end.
//! - The whole effect, including the composite draw: from the end of a 1×1 marker render pass,
//!   which reads the input image and so runs after the scene, to the end of the composite. This is
//!   how Bevy's bloom was timed for comparison (end-of-pass stamps on render passes only), since
//!   on Metal a compute pass's stamps and a render pass's do not share a timeline.
//!
//! The flare is made before TAA and added after motion blur and depth of field. Two more markers
//! measure the gap between, and it is left out.
//!
//! Pass-level timestamps are used because Metal has none inside encoders.
//!
//! Needs the device feature `TIMESTAMP_QUERY`; without it, nothing is measured.

use bevy::{
    app::App,
    core_pipeline::schedule::{Core3d, Core3dSystems},
    ecs::{query::With, resource::Resource, schedule::IntoScheduleConfigs, system::Res},
    log::info,
    post_process::bloom::Bloom,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        render_resource::{
            Buffer, BufferDescriptor, BufferUsages, CommandEncoder, MapMode, WgpuFeatures,
        },
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::ViewTarget,
    },
};
/// How many times the transforms run per frame: `LF_REPEAT`, or 1. The compute pass's logged
/// time is divided by it.
pub(crate) fn repeat() -> u32 {
    static REPEAT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *REPEAT.get_or_init(|| {
        std::env::var("LF_REPEAT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
            .max(1)
    })
}

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU8, Ordering},
};
use wgpu::{
    ComputePassTimestampWrites, QuerySet, QuerySetDescriptor, QueryType, RenderPassTimestampWrites,
};

/// The marker pass: one texel that reads the input image.
const MARKER: &str = r#"
@group(0) @binding(0) var input: texture_2d<f32>;
@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fragment() -> @location(0) vec4<f32> {
    return textureLoad(input, vec2<i32>(0, 0), 0);
}
"#;
const RING: usize = 8;
/// Query resolves must start at multiples of 256 bytes.
const STRIDE: u64 = 256;
/// Timestamps per frame: the marker's end, the compute pass's start and end, the composite's end,
/// and the start and end of the gap that other effects run in.
const STAMPS: u32 = 6;

#[derive(Clone, Copy, PartialEq)]
enum Slot {
    Free,
    /// Timestamps encoded in the given frame, not yet resolved.
    Stamped(usize),
    /// Resolved into its readback buffer.
    Written,
    Mapping,
}

/// Frames to wait before resolving a slot. The composite's pass can be submitted in a later
/// command buffer than the one the compute pass and resolve are encoded into, so resolving in
/// the same frame reads its stamp before it is written.
const RESOLVE_AGE: usize = 2;

struct State {
    slots: [Slot; RING],
    mapped: [Arc<AtomicU8>; RING],
    frame: usize,
    /// Per frame: the compute pass's time, and the time to the composite's end, in ms.
    samples: Vec<(f64, f64)>,
    /// Timing Bevy's bloom instead (see [`bloom_start`]): the slot claimed this frame. Bloom has
    /// no compute pass, so only the whole time is kept.
    bloom_slot: Option<u32>,
    bloom: bool,
    /// The slot of a flare made and not yet added to the image.
    split_slot: Option<u32>,
    /// Which slots have a gap to leave out.
    split: [bool; RING],
}

#[derive(Resource)]
pub struct Timing {
    queries: QuerySet,
    resolve: Buffer,
    readback: Vec<Buffer>,
    period_ns: f32,
    device: wgpu::Device,
    marker: wgpu::RenderPipeline,
    marker_target: wgpu::TextureView,
    state: Mutex<State>,
}

pub(crate) fn install(app: &mut App) {
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app
        .add_systems(RenderStartup, init)
        .add_systems(Render, read_back.in_set(RenderSystems::Cleanup))
        // Bevy's bloom, timed the same way as the lens flare, for comparing them: from a marker
        // pass that reads the image bloom reads, to a one-texel pass after bloom's last.
        .add_systems(
            Core3d,
            (
                bloom_start
                    .before(bevy::post_process::bloom::bloom)
                    .in_set(Core3dSystems::PostProcess),
                bloom_end
                    .after(bevy::post_process::bloom::bloom)
                    .before(bevy::core_pipeline::tonemapping::tonemapping)
                    .in_set(Core3dSystems::PostProcess),
            ),
        );
}

/// Stamps the start of Bevy's bloom, on cameras that have it.
fn bloom_start(
    view: ViewQuery<&ViewTarget, With<Bloom>>,
    timing: Option<Res<Timing>>,
    mut ctx: RenderContext,
) {
    let Some(timing) = timing else { return };
    let view_target = view.into_inner();
    let Some(slot) = timing.claim() else { return };
    timing.state.lock().unwrap().bloom_slot = Some(slot);
    timing.marker(ctx.command_encoder(), view_target.main_texture_view(), slot);
}

/// Stamps the end of Bevy's bloom: a one-texel pass that reads the image bloom wrote.
fn bloom_end(
    view: ViewQuery<&ViewTarget, With<Bloom>>,
    timing: Option<Res<Timing>>,
    mut ctx: RenderContext,
) {
    let Some(timing) = timing else { return };
    let view_target = view.into_inner();
    let Some(slot) = timing.state.lock().unwrap().bloom_slot.take() else {
        return;
    };
    timing.state.lock().unwrap().bloom = true;
    timing.stamp(
        ctx.command_encoder(),
        view_target.main_texture_view(),
        slot * STAMPS + 3,
    );
    timing.resolve_old(ctx.command_encoder());
}

fn init(
    mut commands: bevy::ecs::system::Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    if !device.features().contains(WgpuFeatures::TIMESTAMP_QUERY) {
        info!("lens flare timing: the device has no timestamp queries");
        return;
    }
    let queries = device.wgpu_device().create_query_set(&QuerySetDescriptor {
        label: Some("lens_flare_timing"),
        ty: QueryType::Timestamp,
        count: RING as u32 * STAMPS,
    });
    let buffer = |label, usage| {
        device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: STAMPS as u64 * 8,
            usage,
            mapped_at_creation: false,
        })
    };
    let resolve = device.create_buffer(&BufferDescriptor {
        label: Some("lens_flare_timing_resolve"),
        size: RING as u64 * STRIDE,
        usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let wgpu_device = device.wgpu_device();
    let module = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lens_flare_timing_marker"),
        source: wgpu::ShaderSource::Wgsl(MARKER.into()),
    });
    let marker = wgpu_device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("lens_flare_timing_marker"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vertex"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fragment"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let marker_target = wgpu_device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("lens_flare_timing_marker"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default());
    commands.insert_resource(Timing {
        device: wgpu_device.clone(),
        marker,
        marker_target,
        queries,
        resolve,
        readback: (0..RING)
            .map(|_| {
                buffer(
                    "lens_flare_timing_readback",
                    BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                )
            })
            .collect(),
        period_ns: queue.get_timestamp_period(),
        state: Mutex::new(State {
            slots: [Slot::Free; RING],
            mapped: std::array::from_fn(|_| Arc::new(AtomicU8::new(0))),
            frame: 0,
            samples: Vec::new(),
            bloom_slot: None,
            bloom: false,
            split_slot: None,
            split: [false; RING],
        }),
    });
}

impl Timing {
    /// Claims this frame's slot, if its previous reading has been read back.
    pub(crate) fn claim(&self) -> Option<u32> {
        let mut state = self.state.lock().unwrap();
        let slot = state.frame % RING;
        state.frame += 1;
        if state.slots[slot] != Slot::Free {
            return None;
        }
        state.slots[slot] = Slot::Stamped(state.frame - 1);
        state.split[slot] = false;
        Some(slot as u32)
    }

    /// Stamps the start of the gap. `input` is the flare's last output, so the stamp follows it.
    pub(crate) fn pause(&self, encoder: &mut CommandEncoder, input: &wgpu::TextureView, slot: u32) {
        self.stamp(encoder, input, slot * STAMPS + 4);
        let mut state = self.state.lock().unwrap();
        state.split_slot = Some(slot);
        state.split[slot as usize] = true;
    }

    /// The slot of the flare made earlier this frame.
    pub(crate) fn paused(&self) -> Option<u32> {
        self.state.lock().unwrap().split_slot.take()
    }

    /// Stamps the end of the gap.
    pub(crate) fn resume(
        &self,
        encoder: &mut CommandEncoder,
        input: &wgpu::TextureView,
        slot: u32,
    ) {
        self.stamp(encoder, input, slot * STAMPS + 5);
    }

    pub(crate) fn writes(&self, slot: u32) -> ComputePassTimestampWrites<'_> {
        ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(slot * STAMPS + 1),
            end_of_pass_write_index: Some(slot * STAMPS + 2),
        }
    }

    pub(crate) fn composite_writes(&self, slot: u32) -> RenderPassTimestampWrites<'_> {
        RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(slot * STAMPS + 3),
        }
    }

    /// Encodes the marker pass, which stamps the start of the whole effect.
    pub(crate) fn marker(
        &self,
        encoder: &mut CommandEncoder,
        input: &wgpu::TextureView,
        slot: u32,
    ) {
        self.stamp(encoder, input, slot * STAMPS);
    }

    /// Encodes a one-texel pass that reads `input` and writes timestamp `index` at its end.
    fn stamp(&self, encoder: &mut CommandEncoder, input: &wgpu::TextureView, index: u32) {
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lens_flare_timing_marker"),
            layout: &self.marker.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(input),
            }],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("lens_flare_timing_marker"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.marker_target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: Some(RenderPassTimestampWrites {
                query_set: &self.queries,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(index),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.marker);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Resolves the slots stamped at least [`RESOLVE_AGE`] frames ago.
    pub(crate) fn resolve_old(&self, encoder: &mut CommandEncoder) {
        let mut state = self.state.lock().unwrap();
        let frame = state.frame;
        for slot in 0..RING {
            if let Slot::Stamped(stamped) = state.slots[slot]
                && stamped + RESOLVE_AGE <= frame
            {
                self.resolve(encoder, slot as u32);
                state.slots[slot] = Slot::Written;
            }
        }
    }

    /// Copies the slot's timestamps to its readback buffer.
    fn resolve(&self, encoder: &mut CommandEncoder, slot: u32) {
        let offset = slot as u64 * STRIDE;
        let stamps = slot * STAMPS..(slot + 1) * STAMPS;
        encoder.resolve_query_set(&self.queries, stamps, &self.resolve, offset);
        let size = STAMPS as u64 * 8;
        encoder.copy_buffer_to_buffer(
            &self.resolve,
            offset,
            &self.readback[slot as usize],
            0,
            size,
        );
    }
}

/// Maps slots written in earlier frames, and reads the ones that have mapped.
fn read_back(timing: Option<Res<Timing>>) {
    let Some(timing) = timing else { return };
    let mut state = timing.state.lock().unwrap();
    for slot in 0..RING {
        match state.slots[slot] {
            Slot::Written => {
                state.slots[slot] = Slot::Mapping;
                let flag = state.mapped[slot].clone();
                flag.store(0, Ordering::Release);
                timing.readback[slot]
                    .slice(..)
                    .map_async(MapMode::Read, move |result| {
                        flag.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
                    });
            }
            Slot::Mapping => match state.mapped[slot].load(Ordering::Acquire) {
                0 => {}
                1 => {
                    let Ok(range) = timing.readback[slot].slice(..).get_mapped_range() else {
                        timing.readback[slot].unmap();
                        state.slots[slot] = Slot::Free;
                        continue;
                    };
                    let stamps: [u64; STAMPS as usize] =
                        bytemuck::pod_read_unaligned(&range[..STAMPS as usize * 8]);
                    drop(range);
                    timing.readback[slot].unmap();
                    state.slots[slot] = Slot::Free;
                    let ms = |start: usize, end: usize| {
                        stamps[end].wrapping_sub(stamps[start]) as f64
                            * timing.period_ns as f64
                            * 1e-6
                    };
                    let gap = if state.split[slot] { ms(4, 5) } else { 0.0 };
                    let total = ms(0, 3) - gap;
                    let compute = if state.bloom {
                        total
                    } else {
                        ms(1, 2) / repeat() as f64
                    };
                    let valid = |ms: f64| ms > 0.0 && ms < 1000.0;
                    if valid(compute) && valid(total) {
                        state.samples.push((compute, total));
                    }
                    if state.samples.len() == 120 {
                        for (name, pick) in [
                            (
                                "compute pass",
                                (|s: &(f64, f64)| s.0) as fn(&(f64, f64)) -> f64,
                            ),
                            ("whole effect", |s| s.1),
                        ] {
                            let mut sorted: Vec<f64> = state.samples.iter().map(pick).collect();
                            sorted.sort_by(f64::total_cmp);
                            let pct = |p: usize| sorted[(sorted.len() - 1) * p / 100];
                            info!(
                                "lens flare timing, {name}: GPU ms over {} frames: min {:.3}, p10 {:.3}, median {:.3}, p90 {:.3}, max {:.3}",
                                sorted.len(),
                                pct(0),
                                pct(10),
                                pct(50),
                                pct(90),
                                pct(100)
                            );
                        }
                        state.samples.clear();
                    }
                }
                _ => {
                    timing.readback[slot].unmap();
                    state.slots[slot] = Slot::Free;
                }
            },
            _ => {}
        }
    }
}
