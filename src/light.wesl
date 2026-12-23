// Measures how temporal antialiasing changes the image's light, for flares made after it.
//
// TAA dims very small, very bright lights and leaves them pulsing with its jitter. Glare is
// proportional to its source, so it would dim and pulse with them. The raw image flickers more,
// but its light is right on average over a few frames. So:
// 1. `measure`, before TAA and again after it: each 64 x 64 pixel tile's average luminance.
// 2. `update`: running averages of both, and from them each tile's gain: how much light TAA took,
//    and how far this frame is from the average. The flare multiplies the image it reads by it.

struct LightParams {
    // The view's part of the screen texture, in pixels: its corner, then its size.
    view: vec4<u32>,
    tiles: vec2<u32>,
    // 1 after TAA, 0 before.
    after: u32,
    // This frame's weight in the running averages.
    weight: f32,
    // The most and least that the light TAA took is made up for.
    max_gain: f32,
    min_gain: f32,
}

@group(0) @binding(0) var<uniform> params: LightParams;
@group(0) @binding(1) var source: texture_2d<f32>;
// For each tile, in four runs one after another: the light before TAA, after it, and the running
// averages of each.
@group(0) @binding(2) var<storage, read_write> light: array<f32>;
@group(0) @binding(3) var gain: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var linear_sampler: sampler;

const TILE: u32 = 64u;
// How far one frame's light is corrected toward the average. More than TAA leaves lights pulsing by;
// a real change in brightness larger than this shows at once.
const STEADY: f32 = 1.25;

var<workgroup> sums: array<vec2<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn measure(@builtin(workgroup_id) tile: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    // Each tap, where four pixels meet, averages them. Neighbouring threads read neighbouring taps.
    let texel = 1.0 / vec2<f32>(textureDimensions(source));
    var sum = vec2(0.0);
    for (var i = 0u; i < 16u; i++) {
        let tap = vec2(thread % 8u, thread / 8u) + vec2(i % 4u, i / 4u) * 8u;
        let p = tile.xy * TILE + tap * 2u;
        if all(p + 1u < params.view.zw) {
            let uv = (vec2<f32>(params.view.xy + p) + 1.0) * texel;
            let color = clamp(textureSampleLevel(source, linear_sampler, uv, 0.0).rgb, vec3(0.0), vec3(65504.0));
            sum += vec2(dot(color, vec3(0.2126, 0.7152, 0.0722)), 1.0);
        }
    }
    sums[thread] = sum;
    workgroupBarrier();
    if thread == 0u {
        var total = vec2(0.0);
        for (var i = 0u; i < 64u; i++) {
            total += sums[i];
        }
        let count = params.tiles.x * params.tiles.y;
        light[params.after * count + tile.y * params.tiles.x + tile.x] = total.x / max(total.y, 1.0);
    }
}

@compute @workgroup_size(8, 8, 1)
fn update(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= params.tiles) {
        return;
    }
    let count = params.tiles.x * params.tiles.y;
    // Over the neighbours too, so a light keeps its gain as it crosses tiles, and as far as depth of
    // field spreads it.
    var now = vec2(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = vec2<u32>(clamp(vec2<i32>(id.xy) + vec2(x, y), vec2(0), vec2<i32>(params.tiles) - 1));
            let w = f32((2 - abs(x)) * (2 - abs(y))) / 16.0;
            let i = q.y * params.tiles.x + q.x;
            now += w * vec2(light[i], light[count + i]);
        }
    }
    let i = 2u * count + id.y * params.tiles.x + id.x;
    let average = mix(vec2(light[i], light[count + i]), now, params.weight);
    light[i] = average.x;
    light[count + i] = average.y;
    let lost = clamp((average.x + 1e-6) / (average.y + 1e-6), params.min_gain, params.max_gain);
    let steady = clamp((average.y + 1e-6) / (now.y + 1e-6), 1.0 / STEADY, STEADY);
    textureStore(gain, id.xy, vec4(lost * steady, 0.0, 0.0, 0.0));
}
