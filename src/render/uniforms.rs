//! What the shaders are told each frame.

use bevy::{
    camera::MainPassResolutionOverride,
    ecs::{
        component::Component,
        entity::Entity,
        system::{Commands, Query, Res},
    },
    math::{UVec2, UVec4, Vec2, Vec4},
    render::{
        render_resource::{ShaderType, UniformBuffer},
        renderer::{RenderDevice, RenderQueue},
        view::ExtractedView,
    },
    utils::default,
};

use super::{
    ExtractedLensFlare,
    kernels::{BLUR_SHRINKS, ViewGhosts, ViewKernels},
    textures::ViewTextures,
};
use crate::{
    Fireflies, LensFlare,
    lens::{BIN_COUNT, Ghost, MAX_GHOSTS},
    psf::blur_grid_size,
};

/// The most ghost blurs the shader has room for: every radius, each way round.
pub(super) const MAX_BLURS: usize = 2 * BIN_COUNT;

/// A view's uniforms.
#[derive(Component, Default)]
pub struct ViewUniforms {
    pub(super) glare: UniformBuffer<Params>,
    /// For the passes on the ghosts' grid.
    pub(super) ghosts: UniformBuffer<Params>,
    pub(super) composite: UniformBuffer<Composite>,
}

/// `Params` in `lens_flare.wesl`.
#[derive(ShaderType, Clone, Default)]
pub(super) struct Params {
    region: UVec2,
    ghost_count: u32,
    intensity: f32,
    /// How [`Fireflies`] are treated.
    fireflies: u32,
    source_is_prepared: u32,
    /// The view's part of the screen texture, in pixels: its corner, then its size.
    view: UVec4,
    blurs: [BlurPlace; MAX_BLURS],
    ghosts: [GhostDraw; MAX_GHOSTS],
}

/// `Composite` in `composite.wesl`.
#[derive(ShaderType, Clone, Default)]
pub(super) struct Composite {
    view: UVec4,
    intensity: f32,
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
    fn new(ghost: &Ghost, intensity: f32) -> Self {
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
        let layer = (n / BLUR_SHRINKS[0]) as f32;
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
pub(super) fn blur_margin(n: u32, size: u32, region: UVec2, radius: f32) -> u32 {
    let margin = (radius * size as f32 / n as f32).ceil() as u32 + BLUR_FADE + 2;
    margin.min((size - blur_rows(n, size, region)) / 2)
}

/// The image region's rows in a blur's grid.
pub(super) fn blur_rows(n: u32, size: u32, region: UVec2) -> u32 {
    (region.y * size).div_ceil(n)
}

pub(super) fn prepare_uniforms(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut views: Query<(
        Entity,
        &ExtractedView,
        &ExtractedLensFlare,
        &ViewKernels,
        &ViewTextures,
        Option<&MainPassResolutionOverride>,
        Option<&mut ViewUniforms>,
    )>,
) {
    for (entity, view, extracted, kernels, textures, resolution, uniforms) in &mut views {
        let settings = &extracted.settings;
        if !settings.is_on() {
            continue;
        }
        let glare = glare_params(
            settings,
            kernels,
            textures,
            view.main_pass_viewport(resolution),
        );
        let composite = Composite {
            view: view.viewport,
            intensity: glare.intensity,
        };
        let ghosts = match &kernels.ghosts {
            Some(ghosts) => ghost_params(settings, ghosts),
            None => default(),
        };
        let write = |uniforms: &mut ViewUniforms| {
            uniforms.glare.set(glare);
            uniforms.ghosts.set(ghosts);
            uniforms.composite.set(composite);
            uniforms.glare.write_buffer(&render_device, &render_queue);
            uniforms.ghosts.write_buffer(&render_device, &render_queue);
            uniforms
                .composite
                .write_buffer(&render_device, &render_queue);
        };
        if let Some(mut uniforms) = uniforms {
            write(&mut uniforms);
        } else {
            let mut uniforms = ViewUniforms::default();
            write(&mut uniforms);
            commands.entity(entity).insert(uniforms);
        }
    }
}

/// `view` is the image's part of the screen texture when the flare is made. An upscaler that runs
/// later leaves it smaller than the viewport.
fn glare_params(
    settings: &LensFlare,
    kernels: &ViewKernels,
    textures: &ViewTextures,
    view: UVec4,
) -> Params {
    let key = &kernels.glare.key;
    Params {
        region: key.region,
        intensity: key.share(settings.intensity),
        // As the constants in the shader.
        fireflies: match settings.fireflies {
            Fireflies::Off => 0,
            Fireflies::Clamp => 1,
            Fireflies::Bloom => 2,
        },
        source_is_prepared: textures.columns.is_some() as u32,
        view,
        ..default()
    }
}

fn ghost_params(settings: &LensFlare, ghosts: &ViewGhosts) -> Params {
    let key = &ghosts.disks_key;
    let mut params = Params {
        region: key.region,
        ghost_count: ghosts.ghosts.len().min(MAX_GHOSTS) as u32,
        // They read the image that the glare's first pass shrank.
        source_is_prepared: 1,
        ..default()
    };
    for (place, &(radius, _)) in params.blurs.iter_mut().zip(&key.radii) {
        let size = blur_grid_size(radius, key.n as usize) as u32;
        *place = BlurPlace::new(key.n, size, key.region, radius);
    }
    for (draw, ghost) in params.ghosts.iter_mut().zip(&ghosts.ghosts) {
        // Their brightness is applied here, so that changing it needs no new kernels.
        *draw = GhostDraw::new(ghost, settings.ghost_intensity);
    }
    params
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader reads a position in the image from the blur's texel that holds it, on every
    /// blur grid.
    #[test]
    fn blurs_line_up_with_the_image() {
        let (n, region) = (512, UVec2::new(240, 135));
        for size in BLUR_SHRINKS.map(|shrink| n / shrink) {
            let place = BlurPlace::new(n, size, region, 30.0);
            let layer = (n / BLUR_SHRINKS[0]) as f32;
            let border = ((UVec2::splat(n) - region) / 2 * size / n).as_vec2();
            for texel in [UVec2::ZERO, UVec2::new(16, 8)] {
                // The centre of this texel of the blur holds the full grid's texel `full`.
                let full = (texel * (n / size)).as_vec2() + 0.5;
                let position = full - region.as_vec2() * 0.5;
                let read = (position * place.scale + place.offset) * layer;
                let expected = border + texel.as_vec2() + 0.5;
                assert!((read - expected).abs().max_element() < 1e-3, "{size}");
            }
        }
    }

    /// A blur's rows, with its margins, always fit in its grid.
    #[test]
    fn blur_margins_fit_the_grid() {
        for region in [
            UVec2::new(240, 135),
            UVec2::new(256, 256),
            UVec2::new(90, 256),
        ] {
            for size in BLUR_SHRINKS.map(|shrink| 512 / shrink) {
                for radius in [0.5, 20.0, 500.0] {
                    let margin = blur_margin(512, size, region, radius);
                    assert!(blur_rows(512, size, region) + 2 * margin <= size);
                }
            }
        }
    }
}
