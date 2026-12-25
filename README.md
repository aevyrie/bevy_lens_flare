# bevy_lens_flare

Lens glare and ghosts for Bevy, by convolution. The HDR image is convolved with the lens's point
spread function by FFT, so every bright pixel (the sun, a lamp, a specular glint) gets a starburst,
halo and (when turned on) ghosts, with no sprites or per-light setup. It replaces Bevy's `Bloom`.

The [report](https://aevyrie.github.io/bevy_lens_flare/) covers the method, its accuracy and its
cost, with comparisons to Bloom. It is published when `report/` changes on `main`.

- **Glare**: the PSF is computed from the aperture, summed over wavelength, plus a power-law halo
  for scatter in the glass. An `Aperture` is an n-blade iris plus any `Obstruction`s (dust, lines,
  disks, radial fibres) and an optional mask image.
- **Ghosts**: paraxial ray-transfer matrices through the camera's `LensDesign`, with coated-glass
  reflectance, give each ghost's position, size and colour. Each ghost is the image scaled
  about its centre and blurred by the aperture's shape.
- **Lenses**: `LensDesign` is a list of glass surfaces you can write yourself. It has presets for a
  double-Gauss 50 mm (the default), a Cooke triplet, a Tessar, a 24 mm wide angle, a 180 mm
  telephoto and the human eye. `LensFlare::human_eye()` pairs the eye with a pupil aperture.
- Glare conserves energy: it moves light and adds none. Ghosts are added to the image. Use physical
  light units and exposure.
- **Bloom's look**: `LensFlare::bevy_bloom()` reproduces Bevy's `Bloom::NATURAL` by FFT: its
  blur, taken from Bloom's mip chain, and `Fireflies::Bloom`, Bloom's dimming of bright pixels.
- It is made from the image before temporal antialiasing, which dims small lights and loses the
  smallest. With TAA, it is averaged over frames so it doesn't flicker. It is added after TAA, depth
  of field and motion blur, which would smear it by the depth or motion of what is behind it. The
  flare of a light that is out of focus or moving stays sharp. `Fireflies::Clamp` keeps single
  glinting pixels from flaring.

## Use

The plugin tracks Bevy's main branch, so it needs the Bevy revision in its
[`Cargo.toml`](Cargo.toml):

```toml
[dependencies]
bevy = { git = "https://github.com/bevyengine/bevy", rev = "277894e176939340d808f8e277536874b20c7229" }
bevy_lens_flare = { git = "https://github.com/aevyrie/bevy_lens_flare" }
```

```rust
use bevy::prelude::*;
use bevy_lens_flare::{LensFlare, LensFlarePlugin};

App::new()
    .add_plugins((DefaultPlugins, LensFlarePlugin))
    .add_systems(Startup, |mut commands: Commands| {
        commands.spawn((Camera3d::default(), LensFlare::default()));
    })
    .run();
```

See `LensFlare` for the settings and limitations. It needs compute shaders, so WebGL2 is not
supported.

## Examples

[`lens_flare`](examples/lens_flare.rs) is the place to start: a camera with the plugin, and three
bright lights.

```sh
cargo run --release --example lens_flare
```

[`lens_flare_eval`](examples/lens_flare_eval/main.rs) has the scenes the report is made with: point
sources, a sunlit colonnade, a night street, a car showroom and a neon-signed building. It opens a
window, or saves frames without one. Its settings are environment variables, listed with the
downloaded models it needs at the top of the file.

```sh
LF_SCENE=night cargo run --release --example lens_flare_eval
LF_SCENE=night LF_HEADLESS=1 cargo run --release --example lens_flare_eval
```

With `LF_TIMING=1` and `--features timing`, it logs the GPU time of the whole effect. On a machine
that shares its GPU through a `gpuq` daemon, headless runs queue for slots on their own.

## Web build

`tools/build-web.sh` builds `lens_flare_eval` for WebGPU into `target-web/site`, and
`tools/serve-web.py` serves it at <http://127.0.0.1:8790>. The build needs the
`wasm32-unknown-unknown` target, `wasm-bindgen-cli` at the version of `wasm-bindgen` in
`Cargo.lock`, and `wasm-opt`. The page opens on the showroom, which, like the neon scene, needs its
downloaded model (see the top of [`main.rs`](examples/lens_flare_eval/main.rs)). Without the models,
open <http://127.0.0.1:8790/?scene=sun>.

```sh
tools/build-web.sh
python3 tools/serve-web.py
```

`tools/publish-demo.sh` builds the published demo and uploads it. It also needs `gh` and the
downloaded models.

## Benchmarks

`tools/bench.py` times the effect and Bevy's Bloom at 1080p and 4K with no frame cap, and writes
`report/bench/<machine>.json`, which the report's performance chart reads. To add a machine, run
it there and commit its file. It needs only Python 3 and the Rust toolchain:

```sh
python3 tools/bench.py --name "Your machine"
```

## Hero video

`tools/reel.sh` renders the report's video, `report/studio-shots.mp4`, on the 2048 grid. It runs on
macOS, and needs the downloaded showroom model and a Python environment in `tools/.venv` with pillow
and imageio-ffmpeg:

```sh
tools/reel.sh
```

## Lens comparison

`tools/lenses.sh` renders the report's clip of the six lenses, `report/lenses.mp4`, and its still. It
needs the same as the hero video:

```sh
tools/lenses.sh
```

## Checking accuracy

`tools/validate.py` compares the plugin's linear output with `scipy.signal.fftconvolve`, at full
resolution and at the FFT grid's resolution, using the PSF that the `dump_psf` test writes. The
Python environment is `tools/.venv`, with numpy, scipy and pillow. Scenes with TAA (all but
`points`) need `LF_TAA=0`, since TAA changes each frame's light slightly.

```sh
cargo test --release dump_psf -- --ignored
LF_SCENE=points LF_HEADLESS=1 LF_HDR=1 LF_OFF=1 LF_TAG=val-points-off cargo run --release --example lens_flare_eval
LF_SCENE=points LF_HEADLESS=1 LF_HDR=1 LF_GHOSTS=0 LF_TAG=val-points-on cargo run --release --example lens_flare_eval
tools/.venv/bin/python tools/validate.py out/val-points-off-f030.hdr16 out/val-points-on-f030.hdr16 out/psf-1024.f32 points
```

## License

Dual licensed under either of:

* MIT License ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)
* Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <https://www.apache.org/licenses/LICENSE-2.0>)

The web demo's car and building models are not part of this repository, and are CC-BY 4.0. The
[report](https://aevyrie.github.io/bevy_lens_flare/) credits their authors.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the
work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any
additional terms or conditions.
