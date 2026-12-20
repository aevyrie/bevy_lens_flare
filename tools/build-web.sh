#!/bin/sh
# Builds the example for WebGPU into target-web/site, ready to serve as static files. The `web`
# profile and wasm-opt's -Oz make it small: about 11 MB to download, gzipped.
set -e
cd "$(dirname "$0")/.."
RUSTFLAGS='--cfg getrandom_backend="wasm_js"' cargo build --profile web --target wasm32-unknown-unknown \
    --target-dir target-web --example lens_flare_eval --features timing
rm -rf target-web/site
wasm-bindgen --target web --no-typescript --out-dir target-web/site \
    target-web/wasm32-unknown-unknown/web/examples/lens_flare_eval.wasm
wasm-opt -Oz --strip-debug --strip-producers --enable-bulk-memory --enable-nontrapping-float-to-int \
    target-web/site/lens_flare_eval_bg.wasm -o target-web/site/lens_flare_eval_bg.wasm
cp web/index.html target-web/site/
# The downloaded models (see the example's docs), linked rather than copied.
if [ -d assets/scenes ]; then
    mkdir -p target-web/site/assets
    ln -sfn ../../../assets/scenes target-web/site/assets/scenes
fi
