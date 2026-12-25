//! The pixels of aperture masks, read on the CPU for the kernels made from them.

use std::sync::Arc;

use bevy::{
    asset::{AssetEvent, AssetId, Assets, Handle},
    ecs::{
        message::MessageReader,
        resource::Resource,
        system::{Local, Query, Res, ResMut},
    },
    image::Image,
    log::warn,
    platform::collections::{HashMap, HashSet},
    render::{RenderApp, extract_resource::ExtractResource},
};

use crate::{LensFlare, psf::MaskPixels};

/// Each aperture mask's pixels, read on the CPU when its image loads or changes, for the
/// render world's kernel builds.
#[derive(Resource, Default, Clone)]
pub(crate) struct ApertureMasks(pub HashMap<AssetId<Image>, Arc<MaskPixels>>);

impl ExtractResource<RenderApp> for ApertureMasks {
    type Source = Self;

    fn extract_resource(source: &Self) -> Self {
        source.clone()
    }
}

/// Reads the pixels of every [`Aperture::mask`](crate::Aperture::mask) in use, again when its image
/// changes, and forgets those no longer in use.
pub(crate) fn update_aperture_masks(
    mut events: MessageReader<AssetEvent<Image>>,
    images: Option<Res<Assets<Image>>>,
    flares: Query<&LensFlare>,
    mut masks: ResMut<ApertureMasks>,
    mut unreadable: Local<HashSet<AssetId<Image>>>,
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
    // An image that couldn't be read is tried again only when it changes.
    unreadable.retain(|id| wanted.contains(id) && !changed.contains(id));
    let Some(images) = images else { return };
    for id in wanted {
        if unreadable.contains(&id) || (masks.0.contains_key(&id) && !changed.contains(&id)) {
            continue;
        }
        let Some(image) = images.get(id) else {
            continue;
        };
        match MaskPixels::from_image(image) {
            Some(pixels) => {
                masks.0.insert(id, Arc::new(pixels));
            }
            None => {
                masks.0.remove(&id);
                unreadable.insert(id);
                warn!(
                    "lens flare: can't read the aperture mask's pixels; keep them on the CPU \
                     (RenderAssetUsages::MAIN_WORLD) and use an uncompressed format"
                );
            }
        }
    }
}

/// An aperture mask's pixels in the glare kernel's key, compared by identity: a changed image is a new
/// allocation.
#[derive(Clone, Default)]
pub(crate) struct MaskKey(pub Option<Arc<MaskPixels>>);

impl PartialEq for MaskKey {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{
        app::{App, PostUpdate},
        asset::{AssetApp, AssetPlugin, RenderAssetUsages},
        render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    };

    /// A mask that can't be read is tried once, and again when its image changes.
    #[test]
    fn unreadable_masks_are_tried_again_when_they_change() {
        let mut app = App::new();
        app.add_plugins((bevy::MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Image>()
            .init_resource::<ApertureMasks>()
            .add_systems(PostUpdate, update_aperture_masks);
        let image = |format, bytes: &[u8]| {
            let size = Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            };
            let usage = RenderAssetUsages::default();
            Image::new_fill(size, TextureDimension::D2, bytes, format, usage)
        };
        // A format whose pixels `Image` can't read.
        let unreadable = image(TextureFormat::Rgb9e5Ufloat, &[0; 4]);
        let mut images = app.world_mut().resource_mut::<Assets<Image>>();
        let handle = images.add(unreadable);
        let mut flare = LensFlare::default();
        flare.aperture.mask = Some(handle.clone());
        app.world_mut().spawn(flare);
        let masks = |app: &App| app.world().resource::<ApertureMasks>().0.len();
        for _ in 0..3 {
            app.update();
            assert_eq!(masks(&app), 0);
        }
        let mut images = app.world_mut().resource_mut::<Assets<Image>>();
        let readable = image(TextureFormat::R8Unorm, &[255]);
        images.insert(handle.id(), readable).unwrap();
        for _ in 0..3 {
            app.update();
        }
        assert_eq!(masks(&app), 1);
    }
}
