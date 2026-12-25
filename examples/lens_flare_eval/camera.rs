//! The camera and its effects. Each scene adds its position, exposure and lighting.

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    core_pipeline::tonemapping::Tonemapping,
    ecs::system::EntityCommands,
    post_process::{
        bloom::Bloom,
        dof::{DepthOfField, DepthOfFieldMode},
        motion_blur::MotionBlur,
    },
    prelude::*,
};

use crate::settings::{Effect, MotionBlurSettings, Scene, Settings};

pub fn plugin(app: &mut App) {
    app.add_systems(Startup, setup_camera);
}

pub fn setup_camera(
    mut commands: Commands,
    settings: Res<Settings>,
    asset_server: Res<AssetServer>,
) {
    let linear = settings.capture.as_ref().is_some_and(|capture| capture.hdr);
    let mut camera = commands.spawn((
        Camera3d::default(),
        if linear {
            Tonemapping::None
        } else {
            Tonemapping::AcesFitted
        },
        Projection::Perspective(PerspectiveProjection {
            fov: settings.fov.to_radians(),
            ..default()
        }),
        Msaa::Off,
    ));
    // The point sources are measured, so they are left exact.
    if settings.taa && settings.scene != Scene::Points {
        camera.insert(TemporalAntiAliasing::default());
    }
    if let Some(focus) = settings.depth_of_field {
        camera.insert(DepthOfField {
            mode: DepthOfFieldMode::Bokeh,
            focal_distance: focus.distance,
            aperture_f_stops: focus.f_number,
            // Bevy leaves an infinitely far sky sharp.
            max_depth: 1000.0,
            ..default()
        });
    }
    if let Some(blur) = settings.motion_blur {
        insert_motion_blur(&mut camera, blur);
    }
    match settings.effect {
        Effect::LensFlare => {
            camera.insert(settings.flare.build(settings.scene, &asset_server));
        }
        Effect::BevyBloom => {
            camera.insert(Bloom::NATURAL);
        }
        Effect::Off => {}
    }
}

/// Adds `bevy_mb_reconstruction`'s motion blur, which smears small bright lights over what is
/// behind them, or Bevy's, which can't.
fn insert_motion_blur(camera: &mut EntityCommands, blur: MotionBlurSettings) {
    #[cfg(not(target_arch = "wasm32"))]
    if !blur.bevy {
        camera.insert(bevy_mb_reconstruction::ReconstructionMotionBlur {
            shutter_angle: blur.shutter,
            samples: blur.samples,
            // Long enough for lamps passing close by.
            max_blur: 0.15,
            half_resolution: false,
            ..default()
        });
        return;
    }
    camera.insert(MotionBlur {
        shutter_angle: blur.shutter,
        samples: blur.samples,
    });
}
