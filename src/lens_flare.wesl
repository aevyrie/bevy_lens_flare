// Lens glare and ghosts by FFT convolution.
//
// Every frame:
// 1. `downsample`: the HDR image is averaged down into the top left corner of an N x N grid,
//    the rest of which is zero. The zeros keep the circular convolution from wrapping light
//    around the screen's edges. Red and green are packed into one complex number (R + iG), blue
//    into another (B + 0i), so one complex FFT transforms all three channels.
// 2. `fft_rows_forward` then `fft_columns_forward`: the grid becomes its spectrum.
// 3. Glare: `multiply_glare` multiplies the spectrum by the glare kernel's spectrum into a
//    scratch grid, `fft_columns_inverse` then `fft_rows_inverse` bring it back, and `extract`
//    copies the image region into a texture.
// 4. Ghost blurs, for each blur radius: `multiply_disk_a` / `multiply_disk_b` multiply the
//    spectrum's low-frequency half (N/2 x N/2 of it) by an aperture disk's spectrum. The inverse
//    of that half, `fft_columns_inverse_half` then `fft_rows_inverse_half`, is the blurred grid
//    at half resolution: the disk has next to nothing above the half grid's Nyquist frequency.
//    `extract_blur` copies it into one layer of a texture array.
// 5. `composite` (fragment): the full resolution image keeps `1 - intensity` of its light and
//    gets the glare and every ghost added. `intensity` here is the glare's share of the light,
//    set from the lens's diffraction.
//
// Each FFT is one workgroup per line, held in workgroup memory, transformed with radix-2
// Cooley-Tukey butterflies after a bit-reversed load.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

@if(FFT_1024) const N: u32 = 1024u;
@if(FFT_1024) const LOG2_N: u32 = 10u;
@if(!FFT_1024 && !FFT_256) const N: u32 = 512u;
@if(!FFT_1024 && !FFT_256) const LOG2_N: u32 = 9u;
@if(FFT_256) const N: u32 = 256u;
@if(FFT_256) const LOG2_N: u32 = 8u;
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
@compute @workgroup_size(8, 8, 1)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= N || id.y >= N {
        return;
    }
    var color = vec3(0.0);
    if id.x < params.region.x && id.y < params.region.y {
        // Average the texel's footprint with a 4 x 4 grid of bilinear taps.
        let texel = 1.0 / vec2<f32>(params.region);
        for (var j = 0u; j < 4u; j++) {
            for (var i = 0u; i < 4u; i++) {
                let uv = (vec2<f32>(id.xy) + (vec2(f32(i), f32(j)) + 0.5) * 0.25) * texel;
                color += textureSampleLevel(source, linear_sampler, uv, 0.0).rgb;
            }
        }
        color *= 1.0 / 16.0;
    }
    data[id.y * N + id.x] = vec4(color.r, color.g, color.b, 0.0);
}

@if(COMPUTE)
var<workgroup> line: array<vec4<f32>, N>;

@if(COMPUTE)
fn complex_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Transforms the line of `len` (`1 << log2`, at most `N`) elements starting at `base`, `stride`
// apart. `sign` is -1 for the forward transform and 1 for the inverse, which is also scaled by
// 1 / len.
@if(COMPUTE)
fn fft_line(base: u32, stride: u32, sign: f32, thread: u32, len: u32, log2: u32) {
    for (var i = thread; i < len; i += THREADS) {
        line[reverseBits(i) >> (32u - log2)] = data[base + i * stride];
    }
    workgroupBarrier();
    for (var half = 1u; half < len; half <<= 1u) {
        for (var b = thread; b < len / 2u; b += THREADS) {
            let k = b & (half - 1u);
            let i0 = ((b - k) << 1u) + k;
            let i1 = i0 + half;
            let angle = sign * PI * f32(k) / f32(half);
            let w = vec2(cos(angle), sin(angle));
            let a = line[i0];
            let c = line[i1];
            let wc = vec4(complex_mul(w, c.xy), complex_mul(w, c.zw));
            line[i0] = a + wc;
            line[i1] = a - wc;
        }
        workgroupBarrier();
    }
    let scale = select(1.0, 1.0 / f32(len), sign > 0.0);
    for (var i = thread; i < len; i += THREADS) {
        data[base + i * stride] = line[i] * scale;
    }
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_rows_forward(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    fft_line(group.x * N, 1u, -1.0, thread, N, LOG2_N);
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_columns_forward(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    fft_line(group.x, N, -1.0, thread, N, LOG2_N);
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_rows_inverse(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    fft_line(group.x * N, 1u, 1.0, thread, N, LOG2_N);
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_columns_inverse(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    fft_line(group.x, N, 1.0, thread, N, LOG2_N);
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_rows_inverse_half(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    fft_line(group.x * H, 1u, 1.0, thread, H, LOG2_N - 1u);
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn fft_columns_inverse_half(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {
    fft_line(group.x, H, 1.0, thread, H, LOG2_N - 1u);
}

@if(COMPUTE)
fn mirror(index: u32) -> u32 {
    let x = index % N;
    let y = index / N;
    return ((N - y) % N) * N + (N - x) % N;
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn multiply_glare(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= N * N {
        return;
    }
    // The red and green channels share one complex FFT, but have different kernels. Both
    // kernels are real and symmetric, so with X the packed spectrum and X' = conj(X(-k)):
    //   R(k) = (X + X') / 2,   G(k) = (X - X') / 2i
    //   R K_r + i G K_g = X (K_r + K_g) / 2 + X' (K_r - K_g) / 2
    let x = spectrum[i];
    let xm = spectrum[mirror(i)];
    let conj_xm = vec2(xm.x, -xm.y);
    let k = glare_kernel[i];
    let rg = x.xy * (k.r + k.g) * 0.5 + conj_xm * (k.r - k.g) * 0.5;
    data[i] = vec4(rg, x.zw * k.b);
}

// The full grid's index of the half grid's frequency `index`: the lowest H / 2 frequencies of
// each sign, along each axis.
@if(COMPUTE)
fn full_frequency(index: u32) -> u32 {
    let x = index % H;
    let y = index / H;
    let fx = select(x, x + N - H, x >= H / 2u);
    let fy = select(y, y + N - H, y >= H / 2u);
    return fy * N + fx;
}

// Writes the low frequencies of the spectrum times one aperture-disk spectrum into the half grid.
// The disk is the same for every channel, so the packed channels need no separating. The factor
// of 1/4 makes the half grid's inverse, scaled by 1 / H per axis, match the full grid's.
@if(COMPUTE)
fn multiply_disk(index: u32, swap: bool) {
    let i = full_frequency(index);
    let kernels = disk_kernels[i];
    let k = select(kernels.xy, kernels.zw, swap) * 0.25;
    let x = spectrum[i];
    data[index] = vec4(complex_mul(x.xy, k), complex_mul(x.zw, k));
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn multiply_disk_a(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < H * H {
        multiply_disk(id.x, false);
    }
}

@if(COMPUTE)
@compute @workgroup_size(256, 1, 1)
fn multiply_disk_b(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < H * H {
        multiply_disk(id.x, true);
    }
}

@if(COMPUTE)
@compute @workgroup_size(8, 8, 1)
fn extract(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.region.x || id.y >= params.region.y {
        return;
    }
    let value = data[id.y * N + id.x];
    // Real parts: red and blue. Imaginary part of the first: green.
    textureStore(output, id.xy, vec4(max(vec3(value.x, value.y, value.z), vec3(0.0)), 1.0));
}

@if(COMPUTE)
@compute @workgroup_size(8, 8, 1)
fn extract_blur(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= H || id.y >= H {
        return;
    }
    let value = data[id.y * H + id.x];
    textureStore(output, id.xy, vec4(max(vec3(value.x, value.y, value.z), vec3(0.0)), 1.0));
}


@if(COMPOSITE)
@group(0) @binding(3) var glare_texture: texture_2d<f32>;
// The image blurred by each aperture disk, over the whole grid.
@if(COMPOSITE)
@group(0) @binding(4) var blurs: texture_2d_array<f32>;
@if(COMPOSITE)
@group(0) @binding(5) var repeat_sampler: sampler;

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
fn composite(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let original = textureSampleLevel(source, linear_sampler, uv, 0.0);
    let glare = textureSampleLevel(glare_texture, linear_sampler, uv, 0.0).rgb;
    var color = original.rgb * (1.0 - params.intensity) + glare * params.intensity;

    if params.bin_count > 0u {
        for (var g = 0u; g < params.ghost_count; g++) {
            let ghost = params.ghosts[g];
            for (var c = 0u; c < 3u; c++) {
                // A ghost's image is the image scaled about the centre by `scale`.
                let ghost_uv = 0.5 + (uv - 0.5) / ghost.scale[c];
                color[c] += ghost.gain[c] * ghost_sample(ghost_uv, ghost.bin[c], c);
            }
        }
    }
    return vec4(color, original.a);
}
