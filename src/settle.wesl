// Averages the glare, or the ghosts, over frames: `settle.rs` says why.
@group(0) @binding(0) var current: texture_2d<f32>;
@group(0) @binding(1) var history: texture_2d<f32>;
@group(0) @binding(2) var settled: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> settle_weight: vec4<f32>;

@compute @workgroup_size(8, 8, 1)
fn settle(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(current);
    if any(id.xy >= size) {
        return;
    }
    let now = textureLoad(current, id.xy, 0);
    // Jitter changes the flare by a few percent. A larger change means the flare moved, so it takes
    // more of this frame, or it would trail behind its light.
    let old = textureLoad(history, id.xy, 0);
    let luma = vec4(0.2126, 0.7152, 0.0722, 0.0);
    let change = abs(dot(now - old, luma)) / max(dot(max(now, old), luma), 1e-6);
    let weight = mix(settle_weight.x, 1.0, smoothstep(0.05, 0.25, change));
    textureStore(settled, id.xy, mix(old, now, weight));
}
