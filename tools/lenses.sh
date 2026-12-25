#!/bin/zsh
# Renders the report's comparison of the lens designs, report/lenses.mp4, and its still,
# report/lenses.jpg: the same camera turn through the showroom with each lens, side by side.
#
# Needs what tools/reel.sh needs, and takes `LF_RUNNER` and `SKIP_BUILD=1` as it does.
set -e
cd "$(dirname "$0")/.."
export BEVY_ASSET_ROOT=$PWD
WORK=out/lenses
rm -rf $WORK && mkdir -p $WORK
[[ -n $SKIP_BUILD ]] || cargo build --release --example lens_flare_eval

for lens in gauss triplet tessar wide tele eye; do
  # The eye comes with its pupil.
  if [[ $lens == eye ]]; then design=LF_EYE=1; else design=LF_LENS=$lens; fi
  rm -f out/lens-$lens-f*.png(N)
  env LF_HEADLESS=1 LF_SCENE=studio LF_SIZE=960x540 LF_FOV=15 LF_LAMP=0.14 LF_PAN=15,-85,6,24 LF_GHOSTS=1 \
    LF_SHOTS=$(seq -s, 30 2 420 | sed 's/,$//') LF_TAG=lens-$lens $design \
    ${=LF_RUNNER} ./target/release/examples/lens_flare_eval >$WORK/$lens.log 2>&1 \
    || { tail -50 $WORK/$lens.log >&2; exit 1; }
done

tools/.venv/bin/python -I - "$WORK" <<'PY'
import glob, sys
from PIL import Image, ImageDraw, ImageFont
work = sys.argv[1]
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
LENSES = [
    ("gauss", "Double-Gauss 50 mm"),
    ("triplet", "Cooke triplet"),
    ("tessar", "Tessar"),
    ("wide", "Wide-angle 24 mm"),
    ("tele", "Telephoto 180 mm"),
    ("eye", "Human eye"),
]
NOTE = "Ghosts at physical strength"
frames = [sorted(glob.glob(f"out/lens-{lens}-f*.png")) for lens, _ in LENSES]
for i, paths in enumerate(zip(*frames, strict=True)):
    grid = Image.new("RGB", (1920, 720))
    draw = ImageDraw.Draw(grid)
    for j, (path, (_, label)) in enumerate(zip(paths, LENSES)):
        x, y = j % 3 * 640, j // 3 * 360
        grid.paste(Image.open(path).convert("RGB").resize((640, 360), Image.LANCZOS), (x, y))
        draw.rectangle((x, y, x + draw.textlength(label, font=font) + 20, y + 34), fill=(0, 0, 0))
        draw.text((x + 10, y + 6), label, font=font, fill=(240, 240, 240))
    width = draw.textlength(NOTE, font=small)
    draw.rectangle((1920 - width - 24, 686, 1920, 720), fill=(0, 0, 0))
    draw.text((1920 - width - 12, 692), NOTE, font=small, fill=(230, 230, 230))
    grid.save(f"{work}/{i:03d}.png")
    if i == 100:
        grid.save("report/lenses.jpg", quality=84)
PY
FF=$(tools/.venv/bin/python -I -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
$FF -y -v error -framerate 30 -i "$WORK/%03d.png" -c:v libx264 -pix_fmt yuv420p -crf 23 \
  -movflags +faststart report/lenses.mp4
echo "wrote report/lenses.mp4 and report/lenses.jpg"
