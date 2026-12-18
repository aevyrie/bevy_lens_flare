#!/bin/sh
# Builds the WebGPU demo with the models it loads and uploads it to the `demo` release, which
# the Pages workflow unpacks into the site's /demo/. The models are too large for the
# repository; they are CC-BY 4.0, credited in the report.
set -e
cd "$(dirname "$0")/.."
[ -n "$SKIP_BUILD" ] || tools/build-web.sh
stage=target-web/demo
rm -rf "$stage" && mkdir -p "$stage/assets/scenes"
cp -R target-web/site/index.html target-web/site/lens_flare_eval.js target-web/site/lens_flare_eval_bg.wasm target-web/site/snippets "$stage/"
for m in free_1975_porsche_911_930_turbo hw_4_cyberpunk_sci-fi_building medieval_arcade; do
    cp "assets/scenes/$m.glb" "$stage/assets/scenes/"
done
tar -czf target-web/demo-site.tar.gz -C "$stage" .
gh release view demo >/dev/null 2>&1 || gh release create demo --title "Web demo" \
    --notes "The WebGPU demo's built files, unpacked into the report site's /demo/ by the Pages workflow."
gh release upload demo target-web/demo-site.tar.gz --clobber
gh workflow run pages.yml
