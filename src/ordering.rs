//! Where the flare's two passes go among Bevy's own, some of which are private.
//!
//! The first pass goes before every pass in [`Core3dSystems::EarlyPostProcess`]: temporal
//! antialiasing dims small lights, and an upscaler leaves an image of another size. The second goes
//! after motion blur and depth of field, since flares form in the lens and nothing in the scene is in
//! front of them or behind them, and before the vignette and lens distortion, which apply to flares
//! too.

use bevy::{
    app::{App, Plugin, SubApp},
    asset::io::embedded::EmbeddedAssetRegistry,
    core_pipeline::{
        schedule::{Core3d, Core3dSystems},
        tonemapping::tonemapping,
    },
    ecs::{
        schedule::{
            InternedSystemSet, IntoScheduleConfigs, NodeId, Schedule, ScheduleConfigs, Schedules,
            SystemSet,
        },
        system::ScheduleSystem,
    },
    log::warn,
    post_process::{bloom::bloom, dof::DepthOfFieldPlugin, motion_blur::motion_blur},
    render::RenderApp,
};

type Systems = ScheduleConfigs<ScheduleSystem>;

/// Adds the two passes to `core_3d`, which must already have Bevy's passes.
pub(crate) fn add_passes(core_3d: &mut Schedule, mut make: Systems, mut add: Systems) {
    for pass in systems_in(core_3d, Core3dSystems::EarlyPostProcess.intern()) {
        make = make.before(pass);
    }
    core_3d.add_systems(make.in_set(Core3dSystems::EarlyPostProcess));

    let depth_of_field = depth_of_field_sets();
    if depth_of_field.is_empty() {
        warn!("lens flare: can't find Bevy's depth of field, which may blur flares");
    }
    for pass in depth_of_field {
        for next in systems_after(core_3d, pass) {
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
fn depth_of_field_sets() -> Vec<InternedSystemSet> {
    let mut render_app = SubApp::new();
    render_app.init_schedule(Core3d);
    let mut app = App::empty();
    app.init_resource::<EmbeddedAssetRegistry>()
        .insert_sub_app(RenderApp, render_app);
    DepthOfFieldPlugin.build(&mut app);
    let schedules = app.sub_app(RenderApp).world().resource::<Schedules>();
    schedules
        .get(Core3d)
        .into_iter()
        .flat_map(|schedule| schedule.graph().systems.iter())
        .flat_map(|(_, system, _)| system.default_system_sets())
        .collect()
}

/// The sets of the systems ordered directly after `set`.
fn systems_after(schedule: &Schedule, set: InternedSystemSet) -> Vec<InternedSystemSet> {
    let graph = schedule.graph();
    let Some(key) = graph.system_sets.get_key(set) else {
        return Vec::new();
    };
    graph
        .dependency()
        .graph()
        .neighbors(NodeId::Set(key))
        .filter_map(|node| graph.systems.get(node.as_system()?))
        .flat_map(|system| system.system().default_system_sets())
        .collect()
}

/// The sets of the systems directly in `set`.
fn systems_in(schedule: &Schedule, set: InternedSystemSet) -> Vec<InternedSystemSet> {
    let graph = schedule.graph();
    let Some(key) = graph.system_sets.get_key(set) else {
        return Vec::new();
    };
    graph
        .hierarchy()
        .graph()
        .neighbors(NodeId::Set(key))
        .filter_map(|node| graph.systems.get(node.as_system()?))
        .flat_map(|system| system.system().default_system_sets())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::anti_alias::taa::temporal_anti_alias;

    /// The flare is added right after this one pass. If a Bevy update changes that, the ordering
    /// needs another look.
    #[test]
    fn finds_bevys_private_depth_of_field_pass() {
        assert_eq!(depth_of_field_sets().len(), 1);
    }

    #[test]
    fn finds_the_passes_in_a_set() {
        let mut core_3d = Schedule::new(Core3d);
        core_3d.add_systems(temporal_anti_alias.in_set(Core3dSystems::EarlyPostProcess));
        let found = systems_in(&core_3d, Core3dSystems::EarlyPostProcess.intern());
        assert_eq!(found.len(), 1);
        assert!(systems_in(&core_3d, Core3dSystems::PostProcess.intern()).is_empty());
    }
}
