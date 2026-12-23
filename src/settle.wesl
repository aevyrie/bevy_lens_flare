// Averages the glare, or the ghosts, over frames, as TAA does for a flare made before it. History
// is kept within the range of the pixel's neighbours, or `TOLERANCE` of the pixel, so flares don't
// trail behind moving lights. Not compressed first, as TAA does: that is what dims bright lights.
@group(0) @binding(0) var current: texture_2d<f32>;
@group(0) @binding(1) var history: texture_2d<f32>;
@group(0) @binding(2) var settled: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> settle_weight: vec4<f32>;

const TOLERANCE: f32 = 0.1;

@compute @workgroup_size(8, 8, 1)
fn settle(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(current);
    if any(id.xy >= size) {
        return;
    }
    let now = textureLoad(current, id.xy, 0);
    var low = now * (1.0 - TOLERANCE);
    var high = now * (1.0 + TOLERANCE);
    var sum = vec4(0.0);
    var squares = vec4(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(vec2<i32>(id.xy) + vec2(x, y), vec2(0), vec2<i32>(size) - 1);
            let c = textureLoad(current, q, 0);
            sum += c;
            squares += c * c;
        }
    }
    let mean = sum / 9.0;
    let deviation = sqrt(max(squares / 9.0 - mean * mean, vec4(0.0)));
    low = min(low, mean - deviation);
    high = max(high, mean + deviation);
    let old = clamp(textureLoad(history, id.xy, 0), low, high);
    textureStore(settled, id.xy, mix(old, now, settle_weight.x));
}
