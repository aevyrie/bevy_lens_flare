# bevy_lens_flare

Lens glare and ghosts for Bevy (tracking its main branch), by convolution. The HDR image is convolved with the
lens's point spread function by FFT, so every bright pixel (the sun, a lamp, a specular glint)
gets a starburst, halo and (when turned on) ghosts, with no sprites or per-light setup. It
replaces Bevy's `Bloom`.

The [report](https://aevyrie.github.io/bevy_lens_flare/) covers the method, its accuracy and its
cost, with comparisons to Bloom. It is built from `report/` on every push to `main`.

- **Glare**: the PSF is computed from the aperture, summed over wavelength, plus a power-law halo
  for scatter in the glass. An `Aperture` is an n-blade iris plus any `Obstruction`s (dust, lines,
  disks, radial fibres) and an optional mask image.
- **Ghosts**: paraxial ray-transfer matrices through the camera's `LensDesign`, with coated-glass
  reflectance, give each ghost's position, size and colour. Each ghost is the image scaled
  about its centre and blurred by the aperture's shape.
- **Lenses**: `LensDesign` is a list of glass surfaces you can write yourself. It has presets for a
  double-Gauss 50 mm (the default), a Cooke triplet, a Tessar, a 24 mm wide angle, a 180 mm
  telephoto and the human eye. `LensFlare::human_eye()` pairs the eye with a pupil aperture.
- Energy is conserved: glare moves light and adds none. Use physical light units and exposure.
- **Bloom's look**: `LensFlare::bevy_bloom()` reproduces Bevy's `Bloom::NATURAL` by FFT: its
  blur, taken from Bloom's mip chain, and `Fireflies::Bloom`, Bloom's dimming of bright pixels.
- It runs before temporal antialiasing by default, so TAA smooths the glare itself: small, very
  bright lights flare steadily and keep their glare. `after_taa: true` runs it after, like Bloom.
  With depth of field or motion blur it always runs after them, so the flare isn't blurred by the depth or
  motion of what is behind it. Its rays still soften when the light itself is blurred. It is
  then corrected for the light TAA takes from bright lights, and stays as steady.
  `Fireflies::Clamp` keeps single glinting pixels from flaring.

```rust
use bevy::prelude::*;
use bevy_lens_flare::{LensFlare, LensFlarePlugin};

App::new()
    .add_plugins((DefaultPlugins, LensFlarePlugin::default()))
    .add_systems(Startup, |mut commands: Commands| {
        commands.spawn((Camera3d::default(), LensFlare::default()));
    })
    .run();
```

See `LensFlare` for the settings and limitations. It needs compute shaders, so WebGL2 is not
supported.

## Example

`examples/lens_flare_eval.rs` renders several scenes: point sources, a sunlit colonnade, a night
street and a car showroom, among others. It can run interactively or capture frames headless. Its environment variables are listed
at the top of the file.

```sh
LF_PLAY=1 LF_SCENE=sun cargo run --release --example lens_flare_eval --features timing
```

With `LF_TIMING=1`, the `timing` feature logs the GPU time of the whole effect. On a machine that
shares its GPU through a `gpuq` daemon, headless runs queue for slots on their own.

## Benchmarks

`tools/bench.py` times the effect and Bevy's Bloom at 1080p and 4K with no frame cap, and writes
`report/bench/<machine>.json`, which the report's performance chart reads. To add a machine, run
it there and commit its file:

```sh
python3 tools/bench.py --name "Your machine"
```

## Hero video

`tools/reel.sh` renders the report's video, `report/studio-shots.mp4`, on the 2048 grid. It needs
the downloaded showroom models and a native GPU:

```sh
tools/reel.sh
```

## Checking accuracy

`tools/validate.py` compares the plugin's linear output with `scipy.signal.fftconvolve`, at full
resolution and at the FFT grid's resolution, using the PSF that the `dump_psf` test writes. The
Python environment is `tools/.venv` (numpy, scipy, pillow). Scenes with TAA (all but `points`)
need `LF_TAA=0`, since TAA changes each frame's light slightly.

```sh
cargo test --release dump_psf -- --ignored
LF_SCENE=points LF_HEADLESS=1 LF_HDR=1 LF_OFF=1 LF_TAG=val-points-off cargo run --release --example lens_flare_eval --features timing
LF_SCENE=points LF_HEADLESS=1 LF_HDR=1 LF_GHOSTS=0 LF_TAG=val-points-on cargo run --release --example lens_flare_eval --features timing
tools/.venv/bin/python tools/validate.py out/val-points-off-f030.hdr16 out/val-points-on-f030.hdr16 out/psf-1024.f32 points
```
