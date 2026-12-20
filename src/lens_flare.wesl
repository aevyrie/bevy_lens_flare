// Lens glare and ghosts by FFT convolution.
//
// Every frame:
// 1. `fft_rows_forward`: each row of the image region is averaged down from the HDR image and
//    transformed. The grid is N x N with the image in its top left corner; the rest is zero,
//    which keeps the circular convolution from wrapping light around the screen's edges, and
//    rows below the region are never written or read. Red and green are packed into one complex
//    number (R + iG), blue into another (B + 0i), so one complex FFT transforms all three
//    channels.
// 2. `fft_columns_forward`: the grid becomes its spectrum.
// 3. Glare: `fft_columns_inverse_glare` multiplies each column of the spectrum by the glare
//    kernel's spectrum as it loads it, and keeps only the image region's rows. Each workgroup
//    does a pair of opposite columns, whose spectra both of them need;
//    `fft_rows_inverse_glare` transforms those rows back and writes the image region into a
//    texture.
// 4. Ghost blurs, for each blur radius: `fft_columns_inverse_disk_a` / `_b` multiply the
//    spectrum's low-frequency half (N/2 x N/2 of it) by an aperture disk's spectrum as they load
//    it. The inverse of that half is the blurred grid at half resolution: the disk has next to
//    nothing above the half grid's Nyquist frequency. `fft_rows_inverse_blur` writes it into one
//    layer of a texture array.
// 5. `ghosts` (fragment): every ghost is drawn into a texture twice the size of the image
//    region, far smaller than the screen. Each ghost reads the blurs, which are no sharper than
//    that, so drawing them at full resolution costs several times more for no detail.
// 6. With Bevy bloom's glare, `core_shrink` shrinks the image to about 512 pixels tall, the size
//    of the first mip of Bevy's bloom, and `core_across` and `core_down` blur it with the part of
//    the glare too narrow for the grid's cells.
// 7. `composite` (fragment): the full resolution image keeps `1 - intensity` of its light and
//    gets the glare, the core blur and the ghosts added. `intensity` here is the glare's share of
//    the light, set from the lens's diffraction.
//
// The grids are stored column by column: element (x, y) is at `x * size + y`. The passes over
// every column then read and write memory in order, and only the passes over the image region's
// rows, a fraction of the grid, read across it.
//
// Each FFT is one workgroup per line, held in workgroup memory, transformed with radix-2
// Cooley-Tukey butterflies after a bit-reversed load. The multiplies, the downsample and the
// copies into textures are done in the FFT passes' loads and stores, so that the grid makes as
// few trips through memory as possible.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

@if(FFT_1024) const N: u32 = 1024u;
@if(FFT_1024) const LOG2_N: u32 = 10u;
@if(!FFT_1024) const N: u32 = 512u;
@if(!FFT_1024) const LOG2_N: u32 = 9u;
// The half grid the ghost blurs are transformed back at.
const H: u32 = N / 2u;
const THREADS: u32 = 256u;
const PI: f32 = 3.141592653589793;
const MAX_GHOSTS: u32 = 32u;

struct Ghost {
    // Ghost position relative to the image centre, as a multiple of the source's position, per
    // channel.
    scale: vec4<f32>,
    // Which blur radius to read, as a fractional index into the radii, per channel.
    bin: vec4<f32>,
    // Intensity per channel.
    gain: vec4<f32>,
}

struct Params {
    // Size of the image region of the grid.
    region: vec2<u32>,
    bin_count: u32,
    ghost_count: u32,
    // The fraction of light that goes into glare.
    intensity: f32,
    // The grid's size.
    grid: u32,
    // Fireflies: 0 off, 1 clamped to their neighbours (`clamp_fireflies`), 2 dimmed as Bevy
    // bloom does (`bloom_compress`).
    compress: u32,
    // 1 when `shrink_columns` has already averaged each column down the cells' height: `source`
    // is then the screen's width and the region's height, and `downsample` only averages rows.
    rows_shrunk: u32,
    // The share of the glare in the core blur (`core_across`, `core_down`), or 0 without one.
    core_weight: f32,
    // The core blur's sigma, in texels of the core textures.
    core_sigma: f32,
    // How many pixels of `source` each core texel covers along each axis.
    core_scale: u32,
    ghosts: array<Ghost, MAX_GHOSTS>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

// The grid the FFT passes transform in place.
@if(COMPUTE)
@group(0) @binding(3) var<storage, read_write> data: array<vec4<f32>>;
// The forward spectrum, read by the multiply passes.
@if(COMPUTE)
@group(0) @binding(4) var<storage, read> spectrum: array<vec4<f32>>;
// The glare kernel's spectrum: real, one value per channel.
@if(COMPUTE)
@group(0) @binding(5) var<storage, read> glare_kernel: array<vec4<f32>>;
// Two aperture-disk spectra, complex: `.xy` and `.zw`.
@if(COMPUTE)
@group(0) @binding(6) var<storage, read> disk_kernels: array<vec4<f32>>;
@if(COMPUTE)
@group(1) @binding(0) var output: texture_storage_2d<rgba16float, write>;

@if(COMPUTE)
var<workgroup> line: array<vec4<f32>, N>;

@if(COMPUTE)
fn complex_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// The bit-reversed position in `line` of element `i` of a line of `1 << log2` elements.
@if(COMPUTE)
fn slot(i: u32, log2: u32) -> u32 {
    return reverseBits(i) >> (32u - log2);
}

// Both complex numbers of `v` times `w`.
@if(COMPUTE)
fn times(w: vec2<f32>, v: vec4<f32>) -> vec4<f32> {
    return vec4(complex_mul(w, v.xy), complex_mul(w, v.zw));
}

// Transforms `line`, whose first `len` (`1 << log2`, at most `N`) elements were loaded in
// bit-reversed order. `sign` is -1 for the forward transform and 1 for the inverse; the inverse's
// 1 / len scale is left to the caller's store.
//
// Radix-2 stages are done two at a time, as one radix-4 stage: each thread loads four elements,
// does both stages' butterflies on them in registers, and stores them back. That halves the trips
// through workgroup memory and the barriers between them. An odd last stage is done alone.
@if(COMPUTE)
fn butterflies(sign: f32, thread: u32, len: u32) {
    workgroupBarrier();
    var half = 1u;
    for (; (half << 1u) < len; half <<= 2u) {
        // The stages of span `half` and `2 * half`, over blocks of `4 * half` elements.
        for (var g = thread; g < len / 4u; g += THREADS) {
            let k = g & (half - 1u);
            let i = ((g - k) << 2u) + k;
            let angle = sign * PI * f32(k) / f32(half << 1u);
            let w2 = vec2(cos(angle), sin(angle));
            let w1 = complex_mul(w2, w2);
            let a0 = line[i];
            let a1 = times(w1, line[i + half]);
            let a2 = line[i + 2u * half];
            let a3 = times(w1, line[i + 3u * half]);
            let b0 = a0 + a1;
            let b1 = a0 - a1;
            let b2 = times(w2, a2 + a3);
            // The second pair's twiddle is a quarter turn further on.
            let b3 = times(complex_mul(w2, vec2(0.0, sign)), a2 - a3);
            line[i] = b0 + b2;
            line[i + 2u * half] = b0 - b2;
            line[i + half] = b1 + b3;
            line[i + 3u * half] = b1 - b3;
        }
        workgroupBarrier();
    }
    if half < len {
        for (var b = thread; b < len / 2u; b += THREADS) {
            let k = b & (half - 1u);
            let i0 = ((b - k) << 1u) + k;
            let i1 = i0 + half;
            let angle = sign * PI * f32(k) / f32(half);
            let wc = times(vec2(cos(angle), sin(angle)), line[i1]);
            let a = line[i0];
            line[i0] = a + wc;
            line[i1] = a - wc;
        }
        workgroupBarrier();
    }
}

// Bevy bloom's first downsample weights each group of taps by 1 / (1 + luminance / 4), after
// scaling the centre group by 1/2 and the others by 1/8, so a group's light stops growing near
// luminance 8 or 32.
fn bloom_compress(color: vec3<f32>) -> vec3<f32> {
    let l = luminance(color);
    return color * (0.5 / (1.0 + l / 8.0) + 0.5 / (1.0 + l / 32.0));
}

fn luminance(color: vec3<f32>) -> f32 {
    return dot(color, vec3(0.2126, 0.7152, 0.0722));
}

// A 32 x 32 block of pixels and a border of one around it, each as half floats: red and green,
// then blue and luminance.
@if(COMPUTE)
var<workgroup> tile: array<vec2<u32>, 1156>;

// Writes the source at half size, each texel the average of two by two pixels after each pixel's
// luminance is limited to that of the brightest of its eight neighbours. A lone bright pixel, a
// firefly, drops to its surroundings' level. The pixels of a light more than a pixel across keep
// theirs. Each workgroup reads its block of pixels, and their border, once.
@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn clamp_fireflies(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    let size = vec2<i32>(textureDimensions(source));
    let origin = vec2<i32>(group.xy) * 32 - 1;
    for (var i = thread; i < 1156u; i += 256u) {
        let q = clamp(origin + vec2(i32(i % 34u), i32(i / 34u)), vec2(0), size - 1);
        let c = textureLoad(source, q, 0).rgb;
        tile[i] = vec2(pack2x16float(c.rg), pack2x16float(vec2(c.b, luminance(c))));
    }
    workgroupBarrier();
    // This thread's two by two pixels, in the tile.
    let corner = vec2(i32(thread % 16u), i32(thread / 16u)) * 2 + 1;
    var sum = vec3(0.0);
    for (var j = 0; j < 2; j++) {
        for (var i = 0; i < 2; i++) {
            let p = corner + vec2(i, j);
            var brightest = 0.0;
            for (var y = -1; y <= 1; y++) {
                for (var x = -1; x <= 1; x++) {
                    if x != 0 || y != 0 {
                        brightest = max(brightest, unpack2x16float(tile[(p.y + y) * 34 + p.x + x].y).y);
                    }
                }
            }
            let t = tile[p.y * 34 + p.x];
            let ba = unpack2x16float(t.y);
            let color = vec3(unpack2x16float(t.x), ba.x);
            sum += color * min(1.0, brightest / max(ba.y, 1e-6));
        }
    }
    let texel = (origin + corner) / 2;
    if all(texel < vec2<i32>(textureDimensions(output))) {
        textureStore(output, texel, vec4(sum * 0.25, 1.0));
    }
}

// The width of a grid cell in pixels of an image `pixels` wide, along one axis.
// The image region is an exact fraction of the screen, so a cell is a whole number of pixels
// across (see `image_region`). Rounded to whole pixels when within a few percent: at sizes the
// region doesn't divide exactly, such as 1366 x 768, the remainder would otherwise build up
// across the screen and move the taps off the pixel corners. The last pixel or so of a row is
// then left unread.
@if(COMPUTE)
fn cell_size(pixels: vec2<f32>) -> vec2<f32> {
    let exact = pixels / vec2<f32>(params.region);
    return select(exact, round(exact), abs(exact - round(exact)) < vec2(0.05));
}

// For large cells, the first half of the shrink: each thread averages one column of pixels down
// one cell's height, with bilinear taps between pairs of pixels. Neighbouring threads read
// neighbouring pixels. `fft_rows_forward` then averages the result across each cell's width.
// Taken in one step, each of its threads would read a whole cell one tap after another, 64 taps
// at 4K with the 512 grid; in two, each reads 8.
@if(COMPUTE)
@compute @workgroup_size(64, 1, 1)
fn shrink_columns(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixels = vec2<f32>(textureDimensions(source));
    if f32(id.x) >= pixels.x || id.y >= params.region.y {
        return;
    }
    let cell = cell_size(pixels).y;
    let origin = f32(id.y) * cell;
    let taps = u32(ceil(cell * 0.5 - 0.01));
    let u = (f32(id.x) + 0.5) / pixels.x;
    var color = vec3(0.0);
    var total = 0.0;
    for (var i = 0u; i < taps; i++) {
        let start = 2.0 * f32(i);
        let width = min(2.0, cell - start);
        // With fireflies clamped, `source` is already the clamped image.
        var tap = textureSampleLevel(source, linear_sampler, vec2(u, (origin + start + width * 0.5) / pixels.y), 0.0).rgb;
        if params.compress == 2u {
            tap = bloom_compress(tap);
        }
        color += tap * width;
        total += width;
    }
    textureStore(output, id.xy, vec4(color / total, 0.0));
}

// The weight of the core blur's tap `i` texels from the centre, not yet normalized.
@if(COMPUTE)
fn core_tap_weight(i: i32) -> f32 {
    let x = f32(i);
    return exp(-x * x / (2.0 * params.core_sigma * params.core_sigma));
}

// The image shrunk by `core_scale` along each axis for the core blur, each texel the average of
// its block of pixels from bilinear taps two pixels apart.
@if(COMPUTE)
@compute @workgroup_size(8, 8, 1)
fn core_shrink(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) {
        return;
    }
    let pixels = vec2<f32>(textureDimensions(source));
    let cell = f32(params.core_scale);
    let origin = vec2<f32>(id.xy) * cell;
    let taps = u32(ceil(cell * 0.5 - 0.01));
    var color = vec3(0.0);
    var total = 0.0;
    for (var j = 0u; j < taps; j++) {
        for (var i = 0u; i < taps; i++) {
            let start = 2.0 * vec2(f32(i), f32(j));
            let width = min(vec2(2.0), cell - start);
            var tap = textureSampleLevel(source, linear_sampler, (origin + start + width * 0.5) / pixels, 0.0).rgb;
            if params.compress == 2u {
                tap = bloom_compress(tap);
            }
            let weight = width.x * width.y;
            color += tap * weight;
            total += weight;
        }
    }
    textureStore(output, id.xy, vec4(color / total, 1.0));
}

// The core blur along one axis of `source`, which is the size of `output`.
@if(COMPUTE)
fn core_blur(texel: vec2<i32>, axis: vec2<i32>) -> vec4<f32> {
    let last = vec2<i32>(textureDimensions(source)) - 1;
    let radius = min(i32(ceil(3.0 * params.core_sigma)), 16);
    var color = vec3(0.0);
    var total = 0.0;
    for (var i = -radius; i <= radius; i++) {
        let weight = core_tap_weight(i);
        color += textureLoad(source, clamp(texel + axis * i, vec2(0), last), 0).rgb * weight;
        total += weight;
    }
    return vec4(color / total, 1.0);
}

@if(COMPUTE)
@compute @workgroup_size(8, 8, 1)
fn core_across(@builtin(global_invocation_id) id: vec3<u32>) {
    if all(id.xy < textureDimensions(output)) {
        textureStore(output, id.xy, core_blur(vec2<i32>(id.xy), vec2(1, 0)));
    }
}

@if(COMPUTE)
@compute @workgroup_size(8, 8, 1)
fn core_down(@builtin(global_invocation_id) id: vec3<u32>) {
    if all(id.xy < textureDimensions(output)) {
        textureStore(output, id.xy, core_blur(vec2<i32>(id.xy), vec2(0, 1)));
    }
}

// The image averaged over grid texel `texel` of the image region, from bilinear taps. After
// `shrink_columns`, `source` is a cell tall already, so this averages only across each row.
@if(COMPUTE)
fn downsample(texel: vec2<u32>) -> vec4<f32> {
    let pixels = vec2<f32>(textureDimensions(source));
    // A bilinear tap where four pixels meet averages those four equally, so taps two pixels
    // apart weigh every pixel exactly once. With an odd number of pixels, the last tap along that
    // axis sits on a pixel's centre and reads that one pixel, weighted half as much.
    let cell = cell_size(pixels);
    let origin = vec2<f32>(texel) * cell;
    let taps = vec2<u32>(ceil(cell * 0.5 - 0.01));
    var color = vec3(0.0);
    var total = 0.0;
    for (var j = 0u; j < taps.y; j++) {
        for (var i = 0u; i < taps.x; i++) {
            let start = 2.0 * vec2(f32(i), f32(j));
            let width = min(vec2(2.0), cell - start);
            let uv = (origin + start + width * 0.5) / pixels;
            // With fireflies clamped, `source` is already the clamped image.
            var tap = textureSampleLevel(source, linear_sampler, uv, 0.0).rgb;
            if params.compress == 2u && params.rows_shrunk == 0u {
                tap = bloom_compress(tap);
            }
            let weight = width.x * width.y;
            color += tap * weight;
            total += weight;
        }
    }
    return vec4(color / total, 0.0);
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_rows_forward(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    let y = group.x;
    for (var x = thread; x < N; x += THREADS) {
        var value = vec4(0.0);
        if x < params.region.x {
            value = downsample(vec2(x, y));
        }
        line[slot(x, LOG2_N)] = value;
    }
    butterflies(-1.0, thread, N);
    for (var x = thread; x < N; x += THREADS) {
        data[x * N + y] = line[x];
    }
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_columns_forward(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    let x = group.x;
    for (var y = thread; y < N; y += THREADS) {
        var value = vec4(0.0);
        if y < params.region.y {
            value = data[x * N + y];
        }
        line[slot(y, LOG2_N)] = value;
    }
    butterflies(-1.0, thread, N);
    for (var y = thread; y < N; y += THREADS) {
        data[x * N + y] = line[y];
    }
}

// The spectrum `s` at a frequency times the glare kernel's spectrum `k` there, given the spectrum
// `sm` at the opposite frequency. The red and green channels share one complex FFT, but have
// different kernels. Both kernels are real and symmetric, so with X the packed spectrum and
// X' = conj(X(-k)):
//   R(k) = (X + X') / 2,   G(k) = (X - X') / 2i
//   R K_r + i G K_g = X (K_r + K_g) / 2 + X' (K_r - K_g) / 2
@if(COMPUTE)
fn times_glare(s: vec4<f32>, sm: vec4<f32>, k: vec4<f32>) -> vec4<f32> {
    let conj_sm = vec2(sm.x, -sm.y);
    let rg = s.xy * (k.r + k.g) * 0.5 + conj_sm * (k.r - k.g) * 0.5;
    return vec4(rg, s.zw * k.b);
}

// Transforms back column `x` and its opposite, column `N - x`, which each need the other's
// spectrum. Doing both in one workgroup reads each column of the spectrum once; the kernel, the
// same at opposite frequencies, is read once for both.
@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_columns_inverse_glare(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    let x = group.x;
    let xm = (N - x) % N;
    // The opposite column's values, held until the first column is done.
    var opposite: array<vec4<f32>, N / THREADS>;
    for (var j = 0u; j < N / THREADS; j++) {
        let y = thread + j * THREADS;
        let s = spectrum[x * N + y];
        let sm = spectrum[xm * N + (N - y) % N];
        let k = glare_kernel[x * N + y];
        line[slot(y, LOG2_N)] = times_glare(s, sm, k);
        opposite[j] = times_glare(sm, s, k);
    }
    butterflies(1.0, thread, N);
    // Only the image region's rows are transformed back.
    for (var y = thread; y < params.region.y; y += THREADS) {
        data[x * N + y] = line[y] * (1.0 / f32(N));
    }
    // Columns 0 and N / 2 are their own opposites.
    if xm == x {
        return;
    }
    workgroupBarrier();
    for (var j = 0u; j < N / THREADS; j++) {
        let y = thread + j * THREADS;
        line[slot((N - y) % N, LOG2_N)] = opposite[j];
    }
    butterflies(1.0, thread, N);
    for (var y = thread; y < params.region.y; y += THREADS) {
        data[xm * N + y] = line[y] * (1.0 / f32(N));
    }
}

// Without ghosts, nothing else needs the spectrum, so this does the work of
// `fft_columns_forward` and `fft_columns_inverse_glare` in one pass and never stores it: it
// transforms column `x` and its opposite forward, multiplies each by the glare kernel and
// transforms them back. The arithmetic is the same as theirs. Storing the spectrum and reading it
// back was about two fifths of the memory traffic, which bounds the compute pass's speed.
@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_columns_glare(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    let x = group.x;
    let xm = (N - x) % N;
    // Column `x`'s spectrum, held while the opposite column is transformed.
    var held: array<vec4<f32>, N / THREADS>;
    for (var y = thread; y < N; y += THREADS) {
        var value = vec4(0.0);
        if y < params.region.y {
            value = data[x * N + y];
        }
        line[slot(y, LOG2_N)] = value;
    }
    butterflies(-1.0, thread, N);
    for (var j = 0u; j < N / THREADS; j++) {
        held[j] = line[thread + j * THREADS];
    }
    workgroupBarrier();
    // Columns 0 and N / 2 are their own opposites; they are simply transformed twice.
    for (var y = thread; y < N; y += THREADS) {
        var value = vec4(0.0);
        if y < params.region.y {
            value = data[xm * N + y];
        }
        line[slot(y, LOG2_N)] = value;
    }
    butterflies(-1.0, thread, N);
    // `line` now holds the opposite column's spectrum, in natural order.
    var opposite: array<vec4<f32>, N / THREADS>;
    for (var j = 0u; j < N / THREADS; j++) {
        let y = thread + j * THREADS;
        let s = held[j];
        let sm = line[(N - y) % N];
        let k = glare_kernel[x * N + y];
        held[j] = times_glare(s, sm, k);
        opposite[j] = times_glare(sm, s, k);
    }
    workgroupBarrier();
    for (var j = 0u; j < N / THREADS; j++) {
        line[slot(thread + j * THREADS, LOG2_N)] = held[j];
    }
    butterflies(1.0, thread, N);
    for (var y = thread; y < params.region.y; y += THREADS) {
        data[x * N + y] = line[y] * (1.0 / f32(N));
    }
    if xm == x {
        return;
    }
    workgroupBarrier();
    for (var j = 0u; j < N / THREADS; j++) {
        let y = thread + j * THREADS;
        line[slot((N - y) % N, LOG2_N)] = opposite[j];
    }
    butterflies(1.0, thread, N);
    for (var y = thread; y < params.region.y; y += THREADS) {
        data[xm * N + y] = line[y] * (1.0 / f32(N));
    }
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_rows_inverse_glare(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    let y = group.x;
    for (var x = thread; x < N; x += THREADS) {
        line[slot(x, LOG2_N)] = data[x * N + y];
    }
    butterflies(1.0, thread, N);
    for (var x = thread; x < params.region.x; x += THREADS) {
        // Real parts: red and blue. Imaginary part of the first: green.
        let value = line[x] * (1.0 / f32(N));
        textureStore(output, vec2(x, y), vec4(max(value.xyz, vec3(0.0)), 1.0));
    }
}

// The full grid's index of the half grid's frequency (x, y): the lowest H / 2 frequencies of
// each sign, along each axis.
@if(COMPUTE)
fn full_frequency(x: u32, y: u32) -> u32 {
    let fx = select(x, x + N - H, x >= H / 2u);
    let fy = select(y, y + N - H, y >= H / 2u);
    return fx * N + fy;
}

// Transforms back column `x` of the low frequencies of the spectrum times one aperture-disk
// spectrum, in the half grid. The disk is the same for every channel, so the packed channels need
// no separating. The factor of 1/4 makes the half grid's inverse, scaled by 1 / H per axis, match
// the full grid's.
@if(COMPUTE)
fn columns_inverse_disk(x: u32, thread: u32, swap: bool) {
    for (var y = thread; y < H; y += THREADS) {
        let i = full_frequency(x, y);
        let kernels = disk_kernels[i];
        let k = select(kernels.xy, kernels.zw, swap) * 0.25;
        let s = spectrum[i];
        line[slot(y, LOG2_N - 1u)] = vec4(complex_mul(s.xy, k), complex_mul(s.zw, k));
    }
    butterflies(1.0, thread, H);
    for (var y = thread; y < H; y += THREADS) {
        data[x * H + y] = line[y] * (1.0 / f32(H));
    }
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_columns_inverse_disk_a(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    columns_inverse_disk(group.x, thread, false);
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_columns_inverse_disk_b(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    columns_inverse_disk(group.x, thread, true);
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_rows_inverse_blur(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    let y = group.x;
    for (var x = thread; x < H; x += THREADS) {
        line[slot(x, LOG2_N - 1u)] = data[x * H + y];
    }
    butterflies(1.0, thread, H);
    for (var x = thread; x < H; x += THREADS) {
        let value = line[x] * (1.0 / f32(H));
        textureStore(output, vec2(x, y), vec4(max(value.xyz, vec3(0.0)), 1.0));
    }
}

@if(COMPOSITE)
@group(0) @binding(3) var glare_texture: texture_2d<f32>;
// The image blurred by each aperture disk, over the whole grid.
@if(COMPOSITE)
@group(0) @binding(4) var blurs: texture_2d_array<f32>;
@if(COMPOSITE)
@group(0) @binding(5) var repeat_sampler: sampler;
// The ghosts, at twice the size of the image region. Not read by `ghosts`, which draws into it.
@if(COMPOSITE)
@group(0) @binding(6) var ghost_texture: texture_2d<f32>;
// The glare too narrow for the grid, shrunk (see `core_shrink`).
@if(COMPOSITE)
@group(0) @binding(7) var core_texture: texture_2d<f32>;

// Reads the blurred image at `uv` (0 to 1 across the image), which may be outside the image:
// the grid's border holds the light the blur spread past the image's edges.
@if(COMPOSITE)
fn ghost_sample(uv: vec2<f32>, bin: f32, channel: u32) -> f32 {
    let grid = f32(params.grid);
    let region = vec2<f32>(params.region);
    // The border around the image, on each side. Further out, the grid wraps around.
    let border = (grid - region) * 0.5;
    let texel = uv * region;
    if any(texel < -border) || any(texel > region + border) {
        return 0.0;
    }
    let grid_uv = texel / grid;
    let lo = clamp(floor(bin), 0.0, f32(params.bin_count - 1u));
    let hi = min(lo + 1.0, f32(params.bin_count - 1u));
    let t = clamp(bin - lo, 0.0, 1.0);
    let a = textureSampleLevel(blurs, repeat_sampler, grid_uv, i32(lo), 0.0)[channel];
    let b = textureSampleLevel(blurs, repeat_sampler, grid_uv, i32(hi), 0.0)[channel];
    return mix(a, b, t);
}

@if(COMPOSITE)
@fragment
fn ghosts(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    var color = vec3(0.0);
    for (var g = 0u; g < params.ghost_count; g++) {
        let ghost = params.ghosts[g];
        for (var c = 0u; c < 3u; c++) {
            // A ghost's image is the image scaled about the centre by `scale`.
            let ghost_uv = 0.5 + (in.uv - 0.5) / ghost.scale[c];
            color[c] += ghost.gain[c] * ghost_sample(ghost_uv, ghost.bin[c], c);
        }
    }
    return vec4(color, 1.0);
}

// Reads `texture` at `uv` through a cubic B-spline instead of bilinearly. The glare comes from a
// grid coarser than the screen, and stretched bilinearly a small light's glow takes the grid's
// square shape; the B-spline is smooth across cells, and never overshoots. It takes four bilinear
// reads, each placed to blend a 2x2 block of texels with two of the spline's weights per axis.
@if(COMPOSITE)
fn sample_cubic(texture: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(texture));
    let p = uv * size - 0.5;
    let base = floor(p);
    let f = p - base;
    // The cubic B-spline's weights for the four texels along each axis.
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = w2 + w3;
    // Where to read between texels so the bilinear blend gives each pair's weights.
    let h0 = (base - 0.5 + w1 / g0) / size;
    let h1 = (base + 1.5 + w3 / g1) / size;
    return g0.y * (g0.x * textureSampleLevel(texture, linear_sampler, vec2(h0.x, h0.y), 0.0)
        + g1.x * textureSampleLevel(texture, linear_sampler, vec2(h1.x, h0.y), 0.0))
        + g1.y * (g0.x * textureSampleLevel(texture, linear_sampler, vec2(h0.x, h1.y), 0.0)
        + g1.x * textureSampleLevel(texture, linear_sampler, vec2(h1.x, h1.y), 0.0));
}

@if(COMPOSITE)
@fragment
fn composite(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let original = textureSampleLevel(source, linear_sampler, uv, 0.0);
    var glare = sample_cubic(glare_texture, uv).rgb;
    if params.core_weight > 0.0 {
        glare += params.core_weight * textureSampleLevel(core_texture, linear_sampler, uv, 0.0).rgb;
    }
    var color = original.rgb * (1.0 - params.intensity) + glare * params.intensity;
    if params.bin_count > 0u {
        color += textureSampleLevel(ghost_texture, linear_sampler, uv, 0.0).rgb;
    }
    return vec4(color, original.a);
}
