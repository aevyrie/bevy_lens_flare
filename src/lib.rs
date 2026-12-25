//! Physically based lens glare and lens flare for Bevy, as a standalone plugin.
//!
//! Add [`LensFlarePlugin`] to the app and [`LensFlare`] to a 3D camera:
//!
//! ```no_run
//! use bevy::prelude::*;
//! use bevy_lens_flare::{LensFlare, LensFlarePlugin};
//!
//! App::new()
//!     .add_plugins((DefaultPlugins, LensFlarePlugin))
//!     .add_systems(Startup, |mut commands: Commands| {
//!         commands.spawn((Camera3d::default(), LensFlare::default()));
//!     })
//!     .run();
//! ```
//!
//! See [`LensFlare`] for how it works, its settings and its limitations.

mod lens;
mod mask;
mod ordering;
mod psf;
mod render;
mod settings;
#[cfg(feature = "timing")]
mod timing;

use bevy::app::{App, Plugin};

pub use lens::{Coating, LensDesign, LensSurface};
pub use psf::{Aperture, Obstruction};
pub use settings::{Fireflies, Glare, LensFlare};

/// Adds [`LensFlare`] support to the app. Add it after Bevy's `DefaultPlugins`.
#[derive(Default)]
pub struct LensFlarePlugin;

impl Plugin for LensFlarePlugin {
    fn build(&self, app: &mut App) {
        render::build(app);
    }

    fn finish(&self, app: &mut App) {
        render::finish(app);
    }
}
