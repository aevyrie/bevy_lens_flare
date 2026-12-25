//! The Porsche 911 of the showroom, which `LF_SUNCAR` parks in the sun scene. A downloaded model:
//! see the crate docs.

use bevy::{gltf::GltfMaterialName, prelude::*};

use super::Loading;
use crate::settings::Settings;

pub fn plugin(app: &mut App) {
    let settings = app.world().resource::<Settings>();
    let has_car = settings.has_car();
    let paint = CarPaint {
        metallic: settings.metallic,
        handle: None,
    };
    app.insert_resource(paint);
    if has_car {
        app.add_systems(Update, (repaint, polish).chain());
    }
}

/// The car's paint: solid red, or metallic red.
#[derive(Resource)]
pub struct CarPaint {
    pub metallic: bool,
    /// The paint's material, once the model has loaded.
    pub handle: Option<Handle<StandardMaterial>>,
}

/// Spawns the car, at a real 911's length of 4.29 m, with its tyres on the ground at `position`.
pub fn spawn(commands: &mut Commands, asset_server: &AssetServer, position: Vec3) {
    commands.spawn((
        WorldAssetRoot(asset_server.load(
            GltfAssetLabel::Scene(0).from_asset("scenes/free_1975_porsche_911_930_turbo.glb"),
        )),
        Transform::from_translation(position - Vec3::Y * 0.1).with_scale(Vec3::splat(0.83)),
        Loading,
    ));
}

/// Follows a change of [`CarPaint`], from the web page's switch.
fn repaint(car_paint: Res<CarPaint>, mut materials: ResMut<Assets<StandardMaterial>>) {
    if car_paint.is_changed()
        && let Some(handle) = &car_paint.handle
        && let Some(mut material) = materials.get_mut(handle)
    {
        paint(&mut material, car_paint.metallic);
    }
}

/// Readies the car as it loads: red pigment under a glossy clear coat, which gives the paint its
/// reflections, in place of the model's own coat shell and baked ground shadow.
fn polish(
    parts: Query<
        (Entity, &GltfMaterialName, &MeshMaterial3d<StandardMaterial>),
        Added<GltfMaterialName>,
    >,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut car_paint: ResMut<CarPaint>,
    mut commands: Commands,
) {
    for (entity, name, handle) in &parts {
        match name.0.as_str() {
            // The clear coat is a second, textured shell over the paint, which speckles.
            // `material_0` is the ground shadow, which the lights' shadows and SSAO replace.
            "coat" | "material_0" => {
                commands.entity(entity).insert(Visibility::Hidden);
            }
            "paint" => {
                if let Some(mut material) = materials.get_mut(&handle.0) {
                    paint(&mut material, car_paint.metallic);
                    car_paint.handle = Some(handle.0.clone());
                }
            }
            _ => {}
        }
    }
}

/// Solid red under a clear coat, as a 930 Turbo's Guards Red is, so its gloss reflects the lamps
/// white. Metallic red's flakes reflect them red, under the same clear coat.
fn paint(material: &mut StandardMaterial, metallic: bool) {
    material.metallic_roughness_texture = None;
    material.clearcoat = 1.0;
    material.clearcoat_perceptual_roughness = 0.02;
    if metallic {
        material.base_color = Color::linear_rgb(0.55, 0.02, 0.015);
        material.metallic = 1.0;
        material.perceptual_roughness = 0.06;
    } else {
        material.base_color = Color::linear_rgb(0.3, 0.008, 0.006);
        material.perceptual_roughness = 0.12;
        material.metallic = 0.0;
        // The gloss is the clear coat's; the pigment under it adds little of its own.
        material.reflectance = 0.1;
    }
}
