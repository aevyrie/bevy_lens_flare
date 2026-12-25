//! A Porsche 911 in a white showroom, under a light ceiling and a rig of visible spotlights.

use bevy::{
    camera::ShadowLodOrigin,
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass},
    material::OpaqueRendererMethod,
    math::ops,
    pbr::{
        ContactShadows, DefaultOpaqueRendererMethod, ScreenSpaceAmbientOcclusion,
        ScreenSpaceReflections,
    },
    prelude::*,
};
use std::{f32::consts::PI, sync::LazyLock};

use super::{
    SetupScene, car,
    studio_environment::{environment_maps, irradiance},
};
use crate::{
    controls::{Bounds, OrbitLimits},
    settings::Settings,
};

/// The camera's exposure: dark enough that the red paint, under the room and the spotlights,
/// isn't lit so bright that the tonemapper bleaches it toward pink. White is about
/// 37 000 cd/m².
const EV100: f32 = 14.9;

/// The showroom's floor half-size, x by z, and its height, in metres.
pub const ROOM_HALF: Vec2 = Vec2::new(6.5, 8.5);
pub const ROOM_HEIGHT: f32 = 4.0;
/// The depth of the black band that the ceiling's paint runs down the walls into, to hide the
/// rig: the trusses and lamps hang within it.
pub const BAND: f32 = 0.8;

/// The showroom's luminance in cd/m² for a value of 1: about the exposure's white.
const RADIANCE: f32 = 40_000.0;

/// The luminance of the showroom's walls, ceiling and floor, as multiples of [`RADIANCE`]: light
/// grey walls, a black ceiling around the light tiles, and a dark floor, for contrast under the
/// car.
pub const WALL: f32 = 0.6;
pub const CEILING: f32 = 0.005;
pub const FLOOR: f32 = 0.03;

/// The luminance of a spotlight's lens as seen, in cd/m²: the LED's, seen through the lens, about
/// 27 000 times the exposure's white. Seen directly, the lamps throw the scene's strongest stars
/// and ghosts.
const LAMP_LUMINANCE: f32 = 1.0e9;

/// The luminance of a spotlight's beam averaged over its lens, in cd/m², which sets the light's
/// strength: bright enough that the beams' pools and the car's shadows show against the light
/// ceiling's light. Below [`LAMP_LUMINANCE`]: the LED fills little of the lens.
const BEAM_LUMINANCE: f32 = 1.0e8;

/// The height of the spotlights' lenses, in metres.
const LAMP_HEIGHT: f32 = ROOM_HEIGHT - 0.6;
/// The two trusses' positions across the room.
const TRUSS_X: [f32; 2] = [-1.7, 1.7];
/// The spotlights' positions along each truss.
const LAMP_Z: [f32; 4] = [-2.4, -0.8, 0.8, 2.4];

/// The car, from inside the room: clear of the walls, the floor and the lamps overhead, from a
/// little below the car's middle, looking up past it, to well above it.
pub const ORBIT: OrbitLimits = OrbitLimits {
    target: Vec3::new(0.0, 0.7, 0.0),
    bounds: Bounds {
        min: Vec3::new(-ROOM_HALF.x + 0.3, 0.25, -ROOM_HALF.y + 0.3),
        max: Vec3::new(ROOM_HALF.x - 0.3, 2.8, ROOM_HALF.y - 0.3),
    },
    distance: (3.2, f32::MAX),
    yaw: f32::INFINITY,
    pitch: (-0.3, 1.2),
};

pub fn plugin(app: &mut App) {
    // Shaded deferred, for its screen-space reflections.
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_systems(
            Startup,
            (
                setup_camera,
                spawn_car,
                spawn_rig,
                spawn_trusses,
                spawn_room,
                spawn_panels,
            )
                .in_set(SetupScene),
        );
}

/// A spotlight over the car.
#[derive(Clone, Copy)]
pub struct Lamp {
    pub position: Vec3,
    /// The point on the car's body that it is aimed at.
    pub target: Vec3,
}

/// The spotlights: two rows of four.
pub fn lamps() -> [Lamp; 8] {
    std::array::from_fn(|i| {
        let x = TRUSS_X[i / LAMP_Z.len()];
        let z = LAMP_Z[i % LAMP_Z.len()];
        Lamp {
            position: Vec3::new(x, LAMP_HEIGHT, z),
            target: Vec3::new(-0.25 * x, 0.6, 0.7 * z),
        }
    })
}

/// The camera at `t` seconds: a sequence of shots, each with its own slow move, cut together.
pub fn camera(settings: &Settings, t: f32) -> Transform {
    const SHOT: f32 = 4.5;
    let look = |from: Vec3, at: Vec3| Transform::from_translation(from).looking_at(at, Vec3::Y);
    if let (Some(from), Some(at)) = (settings.camera_position, settings.camera_target) {
        return look(from, at);
    }
    // With the softbox, low in front of the car, sliding across it, so the car's outline cuts
    // into the panel behind it.
    if settings.softbox.is_some() {
        let x = -1.6 + 0.35 * t;
        return look(Vec3::new(x, 0.45, 3.3), Vec3::new(0.4 * x, 1.25, -8.5));
    }
    // A steady pace, so each shot is already moving when it cuts in.
    let s = (t % SHOT) / SHOT;
    match (t / SHOT) as u32 % 5 {
        // Low at the front three-quarter, orbiting toward the nose and rising a little, so the
        // far lamps sweep across the top of the frame.
        0 => {
            let (sin, cos) = ops::sin_cos((40.0 + 26.0 * s).to_radians());
            look(
                Vec3::new(0.2 + 5.4 * cos, 0.45 + 0.2 * s, 5.4 * sin),
                Vec3::new(0.2, 1.2, 0.0),
            )
        }
        // Low along the flank, tracking from the nose to the tail with the lit wall behind,
        // turning to keep the car in frame: it opens on the front three-quarter and settles on
        // the rear.
        1 => {
            let z = 2.8 - 5.6 * s;
            look(Vec3::new(3.4, 0.4, z), Vec3::new(0.0, 0.5, 0.8 - 1.6 * s))
        }
        // Low at the rear three-quarter, drifting sideways, so the lamps sweep across the top of
        // the frame.
        2 => look(
            Vec3::new(4.4, 0.45, -3.4).lerp(Vec3::new(3.2, 0.45, -4.4), s),
            Vec3::new(0.0, 1.3, 0.0),
        ),
        // Crane up over the roof from the left side.
        3 => look(
            Vec3::new(-4.2, 0.6 + 2.6 * s, 0.8),
            Vec3::new(0.0, 0.7, 0.1),
        ),
        // Head on and low, pulling back, the rig above the car.
        _ => look(
            Vec3::new(0.4, 0.4, 4.2).lerp(Vec3::new(0.6, 0.45, 5.4), s),
            Vec3::new(0.0, 1.4, 0.0),
        ),
    }
}

/// The floor's blurred reflections of the car and the room. Not on the paint, smoother, where the
/// lamps' reflections sparkle.
pub fn reflections() -> ScreenSpaceReflections {
    ScreenSpaceReflections {
        min_perceptual_roughness: 0.15..0.2,
        max_perceptual_roughness: 0.4..0.5,
        // Deep enough that rays from the floor into the car's hidden underside hit the body,
        // rather than missing and reflecting the light ceiling.
        thickness: 5.0,
        ..default()
    }
}

fn setup_camera(
    mut commands: Commands,
    settings: Res<Settings>,
    main_camera: Single<Entity, With<Camera3d>>,
    mut images: ResMut<Assets<Image>>,
) {
    let (diffuse, specular) = environment_maps();
    let mut main_camera = commands.entity(*main_camera);
    main_camera.insert((
        camera(&settings, 0.0),
        settings.exposed(EV100),
        EnvironmentMapLight {
            diffuse_map: images.add(diffuse),
            specular_map: images.add(specular),
            intensity: RADIANCE,
            ..default()
        },
        // Sharpens the spotlights' shadows where the tyres meet the floor.
        ContactShadows::default(),
        // Shaded deferred whether or not the screen-space reflections are on.
        DepthPrepass,
        DeferredPrepass,
        // Shadows' detail is chosen around this camera, which renders offscreen when headless.
        ShadowLodOrigin,
        // Darkens the room's light where the car meets the floor and in its creases. Its radius
        // in metres: about the gap under the car.
        ScreenSpaceAmbientOcclusion {
            radius: 0.5,
            ..default()
        },
    ));
    // On the web they start off: the page turns them on.
    if cfg!(not(target_arch = "wasm32")) {
        main_camera.insert(reflections());
    }
}

fn spawn_car(mut commands: Commands, asset_server: Res<AssetServer>) {
    car::spawn(&mut commands, &asset_server, Vec3::ZERO);
}

/// A material that glows with a luminance in cd/m², which the camera's exposure applies to, as it
/// does to lights.
fn luminous(luminance: LinearRgba) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::BLACK,
        emissive: luminance,
        emissive_exposure_weight: 1.0,
        // The deferred path ignores the exposure weight.
        opaque_render_method: OpaqueRendererMethod::Forward,
        ..default()
    }
}

/// Spawns the spotlights. Each is a light and a visible fixture: a dark housing with a lens of
/// [`LAMP_LUMINANCE`].
fn spawn_rig(
    mut commands: Commands,
    settings: Res<Settings>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let lens_radius = settings.lamp_radius;
    let housing = meshes.add(Cylinder::new(lens_radius + 0.025, 0.24));
    let lens = meshes.add(Circle::new(lens_radius));
    let clamp = meshes.add(Cuboid::new(0.34, 0.05, 0.08));
    let dark_metal = materials.add(StandardMaterial {
        base_color: Color::srgb(0.02, 0.02, 0.022),
        metallic: 1.0,
        perceptual_roughness: 0.45,
        ..default()
    });
    let glow = materials.add(luminous(LinearRgba::rgb(1.0, 0.93, 0.82) * LAMP_LUMINANCE));
    // Candela on axis, the luminance times the lens's area, times 4π: Bevy gives a spotlight's
    // intensity as the luminous power of a point light of the same intensity.
    let lumens = BEAM_LUMINANCE * PI * lens_radius * lens_radius * 4.0 * PI;
    for lamp in lamps() {
        // Looking along the beam: -Z is the beam's direction.
        let pose = Transform::from_translation(lamp.position).looking_at(lamp.target, Vec3::Y);
        // The clamp that holds the lamp's housing, on the truss's bottom chords.
        commands.spawn((
            Mesh3d(clamp.clone()),
            MeshMaterial3d(dark_metal.clone()),
            Transform::from_translation(lamp.position + Vec3::Y * 0.12),
        ));
        commands.spawn((
            SpotLight {
                intensity: lumens,
                radius: lens_radius,
                range: 40.0,
                outer_angle: 0.42,
                inner_angle: 0.3,
                shadow_maps_enabled: true,
                contact_shadows_enabled: true,
                ..default()
            },
            pose,
        ));
        let beam = pose.forward();
        // The housing's axis is its local Y; turn it onto the beam.
        commands.spawn((
            Mesh3d(housing.clone()),
            MeshMaterial3d(dark_metal.clone()),
            Transform::from_translation(pose.translation - beam * 0.13)
                .with_rotation(Quat::from_rotation_arc(Vec3::Y, beam.into())),
        ));
        // The lens faces along the beam, just inside the housing's mouth.
        commands.spawn((
            Mesh3d(lens.clone()),
            MeshMaterial3d(glow.clone()),
            Transform::from_translation(pose.translation - beam * 0.005)
                .with_rotation(Quat::from_rotation_arc(Vec3::Z, beam.into())),
        ));
    }
}

/// Spawns the two bars that the spotlights hang from, wall to wall.
fn spawn_trusses(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // Powder-coated black, and matte, so the light ceiling doesn't sheen it grey.
    let material = materials.add(StandardMaterial {
        base_color: Color::srgb(0.01, 0.01, 0.01),
        perceptual_roughness: 0.8,
        reflectance: 0.1,
        ..default()
    });
    for x in TRUSS_X {
        spawn_truss(
            &mut commands,
            &mut meshes,
            &material,
            Vec3::new(x, LAMP_HEIGHT + 0.12, 0.0),
            // Its ends are in the walls.
            2.0 * ROOM_HALF.y + 0.2,
        );
    }
}

/// Spawns a box truss, as stage lights hang from: four tube chords `SIDE` apart along Z, `length`
/// long, laced with diagonals on every face, its bottom face centred on `bottom`.
fn spawn_truss(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &Handle<StandardMaterial>,
    bottom: Vec3,
    length: f32,
) {
    const SIDE: f32 = 0.29;
    const BAY: f32 = 0.5;
    let mut tube = |a: Vec3, b: Vec3, radius: f32| {
        let d = b - a;
        commands.spawn((
            Mesh3d(meshes.add(Cylinder::new(radius, d.length()))),
            MeshMaterial3d(material.clone()),
            Transform::from_translation((a + b) / 2.0)
                .with_rotation(Quat::from_rotation_arc(Vec3::Y, d.normalize())),
        ));
    };
    let h = SIDE / 2.0;
    // The chords' corners, around the truss.
    let corners = [
        Vec2::new(-h, 0.0),
        Vec2::new(h, 0.0),
        Vec2::new(h, SIDE),
        Vec2::new(-h, SIDE),
    ];
    let at = |c: Vec2, z: f32| bottom + Vec3::new(c.x, c.y, z);
    let half = length / 2.0;
    for c in corners {
        tube(at(c, -half), at(c, half), 0.024);
    }
    let bays = (length / BAY).round() as i32;
    for i in 0..bays {
        let (z0, z1) = (-half + i as f32 * BAY, -half + (i + 1) as f32 * BAY);
        for f in 0..4 {
            let (a, b) = (corners[f], corners[(f + 1) % 4]);
            // Zigzag: alternate bays lean the other way.
            let (a, b) = if i % 2 == 0 { (a, b) } else { (b, a) };
            tube(at(a, z0), at(b, z1), 0.01);
        }
    }
    for z in [-half, half] {
        for f in 0..4 {
            tube(at(corners[f], z), at(corners[(f + 1) % 4], z), 0.01);
        }
    }
}

/// Spawns the walls, floor and ceiling: white and lit all over, as a car showroom is. They take
/// their light from the environment map, which holds the room as its light panels light it, so
/// each surface's colour is chosen to give it the luminance the map has for it.
fn spawn_room(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // Matte black, to hide the rig and the lamps' housings.
    let ceiling = materials.add(StandardMaterial {
        base_color: Color::srgb(0.02, 0.02, 0.02),
        perceptual_roughness: 0.95,
        reflectance: 0.0,
        ..default()
    });
    let mut surface = |value: f32, normal: Vec3, roughness: f32, reflectance: f32| {
        let albedo = (value / irradiance(normal)).clamp(0.02, 0.9);
        materials.add(StandardMaterial {
            base_color: Color::linear_rgb(albedo, albedo, albedo * 1.02),
            perceptual_roughness: roughness,
            reflectance,
            ..default()
        })
    };
    let x_wall = surface(WALL, Vec3::X, 0.9, 0.0);
    let z_wall = surface(WALL, Vec3::Z, 0.9, 0.0);
    // Somewhat rough: its screen-space reflections of the car and the room are softened.
    let floor = surface(FLOOR, Vec3::Y, 0.3, 0.3);

    let mut slab = |size: Vec3, material: &Handle<StandardMaterial>, center: Vec3| {
        commands.spawn((
            Mesh3d(meshes.add(Cuboid::from_size(size))),
            MeshMaterial3d(material.clone()),
            Transform::from_translation(center),
        ));
    };
    let (width, depth) = (2.0 * ROOM_HALF.x, 2.0 * ROOM_HALF.y);
    // White up to the black band.
    let white = ROOM_HEIGHT - BAND;
    for side in [-1.0, 1.0] {
        let x = side * (ROOM_HALF.x + 0.1);
        let z = side * (ROOM_HALF.y + 0.1);
        for (height, y, x_material, z_material) in [
            (white, white / 2.0, &x_wall, &z_wall),
            (BAND, ROOM_HEIGHT - BAND / 2.0, &ceiling, &ceiling),
        ] {
            slab(
                Vec3::new(0.2, height, depth),
                x_material,
                Vec3::new(x, y, 0.0),
            );
            slab(
                Vec3::new(width, height, 0.2),
                z_material,
                Vec3::new(0.0, y, z),
            );
        }
    }
    let level = Vec3::new(width, 0.2, depth);
    slab(level, &ceiling, Vec3::Y * (ROOM_HEIGHT + 0.1));
    slab(level, &floor, Vec3::Y * -0.1);
}

/// A rectangular light panel on the showroom's ceiling or walls.
pub struct Panel {
    pub center: Vec3,
    /// Faces this way.
    pub normal: Vec3,
    /// Half its size along its two sides, as for [`Plane3d`].
    pub half_size: Vec2,
    /// Luminance, as a multiple of [`RADIANCE`].
    pub value: f32,
}

impl Panel {
    /// Its two in-plane axes, as [`Plane3d`] lays out its mesh: `half_size.x` along the first.
    pub fn axes(&self) -> (Vec3, Vec3) {
        let rotation = Quat::from_rotation_arc(Vec3::Y, self.normal);
        (rotation * Vec3::X, rotation * Vec3::Z)
    }
}

/// The showroom's light panels: a light ceiling over the car, three tiles by five, about twice
/// the exposure's white, whose reflections run over the car's roof, bonnet and floor; and a thin,
/// hot LED line along each long wall at the car's height, which draws a line down its flanks and
/// flares.
pub static PANELS: LazyLock<Vec<Panel>> = LazyLock::new(|| {
    const TILE: f32 = 2.0;
    const LINE: f32 = 120.0;
    let tiles = (0..3).flat_map(|i| (0..5).map(move |j| (i, j)));
    let tiles = tiles.map(|(i, j)| Panel {
        center: Vec3::new(
            (i as f32 - 1.0) * 2.0,
            ROOM_HEIGHT - 0.01,
            (j as f32 - 2.0) * 2.0,
        ),
        normal: Vec3::NEG_Y,
        half_size: Vec2::splat(0.95),
        value: TILE,
    });
    let lines = [-1.0, 1.0].map(|side| Panel {
        center: Vec3::new(side * (ROOM_HALF.x - 0.01), 1.6, 0.0),
        normal: Vec3::new(-side, 0.0, 0.0),
        half_size: Vec2::new(0.025, 7.0),
        value: LINE,
    });
    tiles.chain(lines).collect()
});

/// Spawns the light panels, with the luminance the environment map gives them, so they look as
/// bright as their reflections.
fn spawn_panels(
    mut commands: Commands,
    settings: Res<Settings>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // A large, bright panel on the back wall behind the car's tail. The environment map leaves it
    // out, so it lights nothing and only glares.
    let softbox = settings.softbox.map(|value| Panel {
        center: Vec3::new(0.0, 1.3, -ROOM_HALF.y + 0.01),
        normal: Vec3::Z,
        half_size: Vec2::new(1.6, 0.8),
        value,
    });
    for panel in PANELS.iter().chain(&softbox) {
        commands.spawn((
            Mesh3d(meshes.add(Plane3d::new(panel.normal, panel.half_size))),
            MeshMaterial3d(materials.add(luminous(LinearRgba::WHITE * (RADIANCE * panel.value)))),
            Transform::from_translation(panel.center),
        ));
    }
}
