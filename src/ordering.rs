//! Where the flare's two passes go among Bevy's own, some of which are private.
//!
//! The first pass goes before every pass in [`Core3dSystems::EarlyPostProcess`]: temporal
//! antialiasing dims small lights, and an upscaler leaves an image of another size. It is
//! in that set itself, which puts it after volumetric fog and wireframes.
//!
//! The second goes after motion blur and depth of field, since flares form in the lens and nothing in
//! the scene is in front of them or behind them, and before the vignette and lens distortion, which
//! apply to flares too.

use bevy::{
    app::{App, Plugin, SubApp},
    asset::io::embedded::EmbeddedAssetRegistry,
    core_pipeline::{
        schedule::{Core3d, Core3dSystems},
        tonemapping::tonemapping,
    },
    ecs::{
        schedule::{
            InternedSystemSet, IntoScheduleConfigs, NodeId, Schedule, ScheduleConfigs,
            ScheduleGraph, Schedules, SystemSet, graph::Dag,
        },
        system::ScheduleSystem,
    },
    log::warn,
    post_process::{bloom::bloom, dof::DepthOfFieldPlugin, motion_blur::motion_blur},
    render::RenderApp,
};

pub(crate) type Systems = ScheduleConfigs<ScheduleSystem>;

/// Adds the two passes to `core_3d`, which must already have Bevy's passes.
pub(crate) fn add_passes(core_3d: &mut Schedule, mut make: Systems, mut add: Systems) {
    let graph = core_3d.graph();
    let early = Core3dSystems::EarlyPostProcess.intern();
    for pass in systems_from(graph, graph.hierarchy(), early) {
        make = make.before(pass);
    }
    core_3d.add_systems(make.in_set(Core3dSystems::EarlyPostProcess));

    let depth_of_field = depth_of_field_sets();
    if depth_of_field.is_empty() {
        warn!("lens flare: can't find Bevy's depth of field, which may blur flares");
    }
    let graph = core_3d.graph();
    for pass in depth_of_field {
        for next in systems_from(graph, graph.dependency(), pass) {
            add = add.before(next);
        }
        add = add.after(pass);
    }
    core_3d.add_systems(
        add.after(motion_blur)
            .after(bloom)
            .before(tonemapping)
            .in_set(Core3dSystems::PostProcess),
    );
}

/// The set of Bevy's depth of field pass, for ordering against it: the pass itself is private.
/// Found by adding its plugin to an empty app, which never runs.
pub(crate) fn depth_of_field_sets() -> Vec<InternedSystemSet> {
    let mut app = app_with_core_3d();
    DepthOfFieldPlugin.build(&mut app);
    let schedules = app.sub_app(RenderApp).world().resource::<Schedules>();
    schedules
        .get(Core3d)
        .into_iter()
        .flat_map(|schedule| schedule.graph().systems.iter())
        .flat_map(|(_, system, _)| system.default_system_sets())
        .collect()
}

/// An app with only what Bevy's effects need to add their passes to an empty `core_3d`.
fn app_with_core_3d() -> App {
    let mut render_app = SubApp::new();
    render_app.add_schedule(Core3d::base_schedule());
    let mut app = App::empty();
    app.init_resource::<EmbeddedAssetRegistry>()
        .insert_sub_app(RenderApp, render_app);
    app
}

/// The sets of the systems directly after `set` in `dag`: those ordered after it in the dependency
/// graph, or those in it in the hierarchy.
fn systems_from(
    graph: &ScheduleGraph,
    dag: &Dag<NodeId>,
    set: InternedSystemSet,
) -> Vec<InternedSystemSet> {
    let Some(key) = graph.system_sets.get_key(set) else {
        return Vec::new();
    };
    dag.graph()
        .neighbors(NodeId::Set(key))
        .filter_map(|node| graph.systems.get(node.as_system()?))
        .flat_map(|system| system.system().default_system_sets())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{
        anti_alias::taa::{TemporalAntiAliasPlugin, temporal_anti_alias},
        ecs::schedule::IntoSystemSet,
        post_process::{bloom::BloomPlugin, motion_blur::MotionBlurPlugin},
    };

    /// The flare is added right after this one pass. If a Bevy update changes that, the ordering
    /// needs another look.
    #[test]
    fn finds_bevys_private_depth_of_field_pass() {
        assert_eq!(depth_of_field_sets().len(), 1);
    }

    /// The flare is made before Bevy's temporal antialiasing, and added after its bloom, motion blur
    /// and depth of field, but before what follows them.
    #[test]
    fn runs_in_order_with_bevys_passes() {
        fn make() {}
        fn add() {}
        fn effect_stack() {}
        let mut app = app_with_core_3d();
        TemporalAntiAliasPlugin.build(&mut app);
        MotionBlurPlugin.build(&mut app);
        BloomPlugin.build(&mut app);
        DepthOfFieldPlugin.build(&mut app);
        let world = app.sub_app_mut(RenderApp).world_mut();
        let mut core_3d = world.resource_mut::<Schedules>().remove(Core3d).unwrap();
        let depth_of_field = depth_of_field_sets()[0];
        core_3d.add_systems(effect_stack.after(depth_of_field));

        add_passes(&mut core_3d, make.into_configs(), add.into_configs());
        core_3d.initialize(world).unwrap();
        let order: Vec<InternedSystemSet> = core_3d
            .systems()
            .unwrap()
            .flat_map(|(_, system)| system.default_system_sets())
            .collect();
        let expected = [
            make.into_system_set().intern(),
            temporal_anti_alias.into_system_set().intern(),
            motion_blur.into_system_set().intern(),
            bloom.into_system_set().intern(),
            depth_of_field,
            add.into_system_set().intern(),
            effect_stack.into_system_set().intern(),
        ];
        assert_eq!(order, expected);
    }
}
