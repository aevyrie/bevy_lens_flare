//! Physically based lens glare and lens flare for Bevy, as a standalone plugin.
//!
//! Add [`LensFlarePlugin`] to the app and [`LensFlare`] to an HDR camera. See [`LensFlare`] for
//! how it works.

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
