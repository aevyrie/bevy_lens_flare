#!/bin/sh
# Builds the example for WebGPU into target-web/site, ready to serve as static files.
set -e
cd "$(dirname "$0")/.."
RUSTFLAGS='--cfg getrandom_backend="wasm_js"' cargo build --release --target wasm32-unknown-unknown \
    --target-dir target-web --example lens_flare_eval --features timing
rm -rf target-web/site
wasm-bindgen --target web --no-typescript --out-dir target-web/site \
    target-web/wasm32-unknown-unknown/release/examples/lens_flare_eval.wasm
wasm-opt -O2 --strip-debug --enable-bulk-memory --enable-nontrapping-float-to-int \
    target-web/site/lens_flare_eval_bg.wasm -o target-web/site/lens_flare_eval_bg.wasm
cp web/index.html target-web/site/
# The studio scene's car, when it has been downloaded (see the example's docs).
if [ -f assets/scenes/free_1975_porsche_911_930_turbo.glb ]; then
    mkdir -p target-web/site/assets/scenes
    cp assets/scenes/free_1975_porsche_911_930_turbo.glb target-web/site/assets/scenes/
fi
