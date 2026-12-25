#!/bin/sh
# Builds the WebGPU demo with the models it loads and uploads it to the `demo` release, which
# the Pages workflow unpacks into the site's /demo/. The models are too large for the
# repository; they are CC-BY 4.0, credited in the report.
#
# Needs what tools/build-web.sh needs, with both models, and gh, signed in with write access to the
# repository. `SKIP_BUILD=1` publishes the site as built.
set -e
cd "$(dirname "$0")/.."
[ -n "$SKIP_BUILD" ] || tools/build-web.sh
stage=target-web/demo
rm -rf "$stage" && mkdir -p "$stage/assets/scenes"
cp -R web/index.html target-web/site/lens_flare_eval.js target-web/site/lens_flare_eval_bg.wasm target-web/site/snippets "$stage/"
# Name this build in the page (see `version` there), with the engine's uncompressed size.
build=$(cat "$stage/lens_flare_eval.js" "$stage/lens_flare_eval_bg.wasm" | shasum | cut -c1-12)
bytes=$(wc -c < "$stage/lens_flare_eval_bg.wasm" | tr -d ' ')
sed -i.bak -e "s/__BUILD__/$build/" -e "s/__ENGINE_BYTES__/$bytes/" "$stage/index.html"
rm "$stage/index.html.bak"
for m in free_1975_porsche_911_930_turbo hw_4_cyberpunk_sci-fi_building; do
    cp "assets/scenes/$m.glb" "$stage/assets/scenes/"
done
cp -R assets/masks "$stage/assets/"
tar -czf target-web/demo-site.tar.gz -C "$stage" .
gh release view demo >/dev/null 2>&1 || gh release create demo --title "Web demo" \
    --notes "The WebGPU demo's built files, unpacked into the report site's /demo/ by the Pages workflow."
gh release upload demo target-web/demo-site.tar.gz --clobber
gh workflow run pages.yml
