//! GPU timing of the lens flare, for measuring: with the `timing` feature, the compute pass (the
//! downsample, transforms and blurs: everything but the composite draw) writes timestamps at its
//! start and end, and its time is logged as percentiles every 120 frames. Pass-level timestamps
//! are used because Metal has none inside encoders, writes zero for a render pass's end, and
//! timestamps from separate systems' encoders do not bracket the work between them.
//!
//! Needs the device feature `TIMESTAMP_QUERY`; without it, nothing is measured.

use bevy::{
    app::App,
    ecs::{resource::Resource, schedule::IntoScheduleConfigs, system::Res},
    log::info,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        render_resource::{
            Buffer, BufferDescriptor, BufferUsages, CommandEncoder, MapMode, WgpuFeatures,
        },
        renderer::{RenderDevice, RenderQueue},
    },
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU8, Ordering},
};
use wgpu::{ComputePassTimestampWrites, QuerySet, QuerySetDescriptor, QueryType};
const RING: usize = 8;
/// Query resolves must start at multiples of 256 bytes.
const STRIDE: u64 = 256;

#[derive(Clone, Copy, PartialEq)]
enum Slot {
    Free,
    Written,
    Mapping,
}

struct State {
    slots: [Slot; RING],
    mapped: [Arc<AtomicU8>; RING],
    frame: usize,
    samples: Vec<f64>,
}

#[derive(Resource)]
pub struct Timing {
    queries: QuerySet,
    resolve: Buffer,
    readback: Vec<Buffer>,
    period_ns: f32,
    state: Mutex<State>,
}

pub(crate) fn install(app: &mut App) {
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app
        .add_systems(RenderStartup, init)
        .add_systems(Render, read_back.in_set(RenderSystems::Cleanup));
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
        count: (RING * 2) as u32,
    });
    let buffer = |label, usage| {
        device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: 16,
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
    commands.insert_resource(Timing {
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
        state.slots[slot] = Slot::Written;
        Some(slot as u32)
    }

    pub(crate) fn writes(&self, slot: u32) -> ComputePassTimestampWrites<'_> {
        ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(slot * 2),
            end_of_pass_write_index: Some(slot * 2 + 1),
        }
    }

    /// Copies the slot's timestamps to its readback buffer, after both passes.
    pub(crate) fn resolve(&self, encoder: &mut CommandEncoder, slot: u32) {
        let offset = slot as u64 * STRIDE;
        encoder.resolve_query_set(&self.queries, slot * 2..slot * 2 + 2, &self.resolve, offset);
        encoder.copy_buffer_to_buffer(&self.resolve, offset, &self.readback[slot as usize], 0, 16);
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
                    let stamps: [u64; 2] = bytemuck::pod_read_unaligned(&range[..16]);
                    drop(range);
                    timing.readback[slot].unmap();
                    state.slots[slot] = Slot::Free;
                    let ms =
                        stamps[1].wrapping_sub(stamps[0]) as f64 * timing.period_ns as f64 * 1e-6;
                    if ms > 0.0 && ms < 1000.0 {
                        state.samples.push(ms);
                    }
                    if state.samples.len() == 120 {
                        let mut sorted = state.samples.clone();
                        sorted.sort_by(f64::total_cmp);
                        let pct = |p: usize| sorted[(sorted.len() - 1) * p / 100];
                        info!(
                            "lens flare timing: GPU ms over {} frames: p10 {:.3}, median {:.3}, p90 {:.3}, max {:.3}",
                            sorted.len(),
                            pct(10),
                            pct(50),
                            pct(90),
                            pct(100)
                        );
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
