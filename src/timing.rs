//! GPU timing of the lens flare, for measuring: with the `timing` feature, the time of the whole
//! effect is logged every 120 frames, as percentiles. Bevy's Bloom is timed the same way, on cameras
//! that have it, for comparing the two.
//!
//! Each of the effect's two parts runs between a pair of marker passes: one-texel render passes,
//! each of which reads the image that the work before it wrote, and so runs after it. The time is
//! from the end of the first marker to the end of the second. TAA, motion blur and depth of field run
//! between the two parts, and are left out.
//!
//! Bevy's `RenderDiagnosticsPlugin` measures a span with timestamps inside an encoder, which Apple
//! GPUs and WebGPU don't have, so there it gives only CPU times. The stamps here are all at the ends
//! of render passes because on Metal a compute pass's stamps and a render pass's don't share a
//! timeline.
//!
//! Needs the device feature `TIMESTAMP_QUERY`; without it, nothing is measured.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU8, Ordering},
};

use bevy::{
    app::SubApp,
    core_pipeline::{
        schedule::{Core3d, Core3dSystems},
        tonemapping::tonemapping,
    },
    ecs::{
        query::With,
        resource::Resource,
        schedule::IntoScheduleConfigs,
        system::{Commands, Res},
    },
    log::info,
    post_process::{
        bloom::{Bloom, bloom},
        motion_blur::motion_blur,
    },
    render::{
        Render, RenderStartup, RenderSystems,
        render_resource::{
            Buffer, BufferDescriptor, BufferUsages, CommandEncoder, MapMode, WgpuFeatures,
        },
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::ViewTarget,
    },
    utils::default,
};
use wgpu::{QuerySet, QuerySetDescriptor, QueryType, RenderPassTimestampWrites};

use crate::{
    ordering::{Systems, depth_of_field_sets},
    render::{ExtractedLensFlare, ViewTextures},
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
/// How many measurements can be under way at once.
const SLOTS: usize = 8;
/// Query resolves must start at multiples of 256 bytes.
const STRIDE: u64 = 256;
/// Timestamps per measurement: the start and end of the effect's first part, then of its second.
const STAMPS: u32 = 4;
/// Frames to wait before resolving a slot. A marker's pass can be submitted in a later command
/// buffer than the one the resolve is encoded into, and resolving in the same frame would read its
/// stamp before it is written.
const RESOLVE_AGE: usize = 2;
/// Measurements per logged line.
const SAMPLES: usize = 120;

/// What is timed.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Effect {
    LensFlare,
    Bloom,
}

#[derive(Clone, Copy, PartialEq)]
enum SlotState {
    Free,
    /// Timestamps encoded in the given frame, not yet resolved.
    Stamped(usize),
    /// Resolved into its readback buffer.
    Written,
    Mapping,
}

struct Slot {
    state: SlotState,
    effect: Effect,
    readback: Buffer,
    /// Set by the readback's callback: 1 when mapped, 2 if it failed.
    mapped: Arc<AtomicU8>,
}

struct State {
    slots: Vec<Slot>,
    frame: usize,
    /// The measurement under way in the view being rendered, for each [`Effect`]. Bloom's runs
    /// between the two parts of the flare's on a camera that has both.
    current: [Option<u32>; 2],
    /// Times in ms, for each [`Effect`].
    samples: [Vec<f64>; 2],
}

#[derive(Resource)]
struct Timing {
    queries: QuerySet,
    resolve: Buffer,
    period_ns: f32,
    device: wgpu::Device,
    marker: wgpu::RenderPipeline,
    marker_target: wgpu::TextureView,
    state: Mutex<State>,
}

/// Times the flare's two passes, and Bevy's Bloom. Returns the passes with their markers around
/// them.
pub(crate) fn install(render_app: &mut SubApp, make: Systems, add: Systems) -> (Systems, Systems) {
    // Motion blur and depth of field run just before and after Bloom, and aren't part of its time.
    let mut end_bloom = bloom_end.after(bloom).before(tonemapping);
    for pass in depth_of_field_sets() {
        end_bloom = end_bloom.before(pass);
    }
    render_app
        .add_systems(RenderStartup, init)
        .add_systems(Render, read_back.in_set(RenderSystems::Cleanup))
        .add_systems(
            Core3d,
            (bloom_start.after(motion_blur).before(bloom), end_bloom)
                .in_set(Core3dSystems::PostProcess),
        );
    (
        (make_start, make, make_end).chain(),
        (add_start, add, add_end).chain(),
    )
}

type FlareView<'w, 's> =
    ViewQuery<'w, 's, (&'static ViewTarget, &'static ViewTextures), With<ExtractedLensFlare>>;

fn make_start(view: FlareView, timing: Option<Res<Timing>>, mut ctx: RenderContext) {
    if let Some(timing) = timing {
        let (target, _) = view.into_inner();
        timing.start(Effect::LensFlare, target, &mut ctx);
    }
}

fn make_end(view: FlareView, timing: Option<Res<Timing>>, mut ctx: RenderContext) {
    if let Some(timing) = timing {
        let (_, textures) = view.into_inner();
        timing.mark(Effect::LensFlare, 1, &textures.flare.default_view, &mut ctx);
    }
}

fn add_start(view: FlareView, timing: Option<Res<Timing>>, mut ctx: RenderContext) {
    if let Some(timing) = timing {
        let (target, _) = view.into_inner();
        timing.mark(Effect::LensFlare, 2, target.main_texture_view(), &mut ctx);
    }
}

fn add_end(view: FlareView, timing: Option<Res<Timing>>, mut ctx: RenderContext) {
    if let Some(timing) = timing {
        let (target, _) = view.into_inner();
        timing.mark(Effect::LensFlare, 3, target.main_texture_view(), &mut ctx);
        timing.finish(Effect::LensFlare, ctx.command_encoder());
    }
}

type BloomView<'w, 's> = ViewQuery<'w, 's, &'static ViewTarget, With<Bloom>>;

fn bloom_start(view: BloomView, timing: Option<Res<Timing>>, mut ctx: RenderContext) {
    if let Some(timing) = timing {
        timing.start(Effect::Bloom, view.into_inner(), &mut ctx);
    }
}

fn bloom_end(view: BloomView, timing: Option<Res<Timing>>, mut ctx: RenderContext) {
    if let Some(timing) = timing {
        let target = view.into_inner();
        timing.mark(Effect::Bloom, 1, target.main_texture_view(), &mut ctx);
        timing.finish(Effect::Bloom, ctx.command_encoder());
    }
}

fn init(mut commands: Commands, device: Res<RenderDevice>, queue: Res<RenderQueue>) {
    if !device.features().contains(WgpuFeatures::TIMESTAMP_QUERY) {
        info!("lens flare timing: the device has no timestamp queries");
        return;
    }
    let queries = device.wgpu_device().create_query_set(&QuerySetDescriptor {
        label: Some("lens_flare_timing"),
        ty: QueryType::Timestamp,
        count: SLOTS as u32 * STAMPS,
    });
    let resolve = device.create_buffer(&BufferDescriptor {
        label: Some("lens_flare_timing_resolve"),
        size: SLOTS as u64 * STRIDE,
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
        period_ns: queue.get_timestamp_period(),
        state: Mutex::new(State {
            slots: (0..SLOTS)
                .map(|_| Slot {
                    state: SlotState::Free,
                    effect: Effect::LensFlare,
                    readback: device.create_buffer(&BufferDescriptor {
                        label: Some("lens_flare_timing_readback"),
                        size: STAMPS as u64 * 8,
                        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    mapped: Arc::new(AtomicU8::new(0)),
                })
                .collect(),
            frame: 0,
            current: [None; 2],
            samples: default(),
        }),
    });
}

impl Timing {
    /// Starts a measurement, if a slot is free, and marks its first stamp after the image in
    /// `target` is drawn.
    fn start(&self, effect: Effect, target: &ViewTarget, ctx: &mut RenderContext) {
        {
            let mut state = self.state.lock().unwrap();
            let frame = state.frame;
            state.current[effect as usize] = None;
            for (i, slot) in state.slots.iter_mut().enumerate() {
                if slot.state == SlotState::Free {
                    slot.state = SlotState::Stamped(frame);
                    slot.effect = effect;
                    state.current[effect as usize] = Some(i as u32);
                    break;
                }
            }
        }
        self.mark(effect, 0, target.main_texture_view(), ctx);
    }

    /// Marks stamp `index` of the effect's current measurement, once `input` is written.
    fn mark(&self, effect: Effect, index: u32, input: &wgpu::TextureView, ctx: &mut RenderContext) {
        let current = self.state.lock().unwrap().current[effect as usize];
        if let Some(slot) = current {
            self.stamp(ctx.command_encoder(), input, slot * STAMPS + index);
        }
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

    /// Ends the effect's current measurement, and resolves those stamped at least [`RESOLVE_AGE`]
    /// frames ago.
    fn finish(&self, effect: Effect, encoder: &mut CommandEncoder) {
        let mut state = self.state.lock().unwrap();
        state.current[effect as usize] = None;
        let frame = state.frame;
        for (i, slot) in state.slots.iter_mut().enumerate() {
            if let SlotState::Stamped(stamped) = slot.state
                && stamped + RESOLVE_AGE <= frame
            {
                let first = i as u32 * STAMPS;
                let offset = i as u64 * STRIDE;
                encoder.resolve_query_set(
                    &self.queries,
                    first..first + STAMPS,
                    &self.resolve,
                    offset,
                );
                let size = STAMPS as u64 * 8;
                encoder.copy_buffer_to_buffer(&self.resolve, offset, &slot.readback, 0, size);
                slot.state = SlotState::Written;
            }
        }
    }
}

/// Maps slots written in earlier frames, and reads the ones that have mapped.
fn read_back(timing: Option<Res<Timing>>) {
    let Some(timing) = timing else { return };
    let mut state = timing.state.lock().unwrap();
    state.frame += 1;
    let State { slots, samples, .. } = &mut *state;
    for slot in slots {
        match slot.state {
            SlotState::Written => {
                slot.state = SlotState::Mapping;
                let flag = slot.mapped.clone();
                flag.store(0, Ordering::Release);
                slot.readback
                    .slice(..)
                    .map_async(MapMode::Read, move |result| {
                        flag.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
                    });
            }
            SlotState::Mapping => {
                let mapped = slot.mapped.load(Ordering::Acquire);
                if mapped == 0 {
                    continue;
                }
                if mapped == 1
                    && let Ok(range) = slot.readback.slice(..).get_mapped_range()
                {
                    let stamps: [u64; STAMPS as usize] =
                        bytemuck::pod_read_unaligned(&range[..STAMPS as usize * 8]);
                    let ms = |start: usize| {
                        let ticks = stamps[start + 1].wrapping_sub(stamps[start]);
                        ticks as f64 * timing.period_ns as f64 * 1e-6
                    };
                    let time = match slot.effect {
                        Effect::LensFlare => ms(0) + ms(2),
                        // Bloom has one part.
                        Effect::Bloom => ms(0),
                    };
                    // A stamp that was never written makes the time nonsense.
                    if time > 0.0 && time < 1000.0 {
                        record(slot.effect, &mut samples[slot.effect as usize], time);
                    }
                }
                slot.readback.unmap();
                slot.state = SlotState::Free;
            }
            SlotState::Free | SlotState::Stamped(_) => {}
        }
    }
}

/// Adds a time to `samples`, and logs them once there are enough. `tools/bench.py` reads the line.
fn record(effect: Effect, samples: &mut Vec<f64>, ms: f64) {
    samples.push(ms);
    if samples.len() < SAMPLES {
        return;
    }
    samples.sort_by(f64::total_cmp);
    let percentile = |p: usize| samples[(samples.len() - 1) * p / 100];
    info!(
        "lens flare timing, whole effect: {effect:?}, GPU ms over {} frames: min {:.3}, p10 {:.3}, median {:.3}, p90 {:.3}, max {:.3}",
        samples.len(),
        percentile(0),
        percentile(10),
        percentile(50),
        percentile(90),
        percentile(100)
    );
    samples.clear();
}
