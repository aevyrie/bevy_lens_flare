#!/bin/zsh
# Renders the report's hero video, report/studio-shots.mp4: six shots, each captioned with its
# lens, rendered offscreen at 1920x1080 and 60 fps and scaled to 1280x720.
#
# Usage: tools/reel.sh [grid]   (default 2048; 2048 needs a native GPU with 32 KiB of
# workgroup memory)
#
# Needs the downloaded showroom model under assets/scenes (see the example's docs), and a Python
# environment in tools/.venv with pillow and imageio-ffmpeg. Runs on macOS, whose Helvetica it uses
# for the captions. `LF_RUNNER` is put in front of each render, for a wrapper that queues GPU work,
# such as `LF_RUNNER="gpu.sh env"`. `SKIP_BUILD=1` uses the example as built.
set -e
cd "$(dirname "$0")/.."
export BEVY_ASSET_ROOT=$PWD
GRID=${1:-2048}
WORK=out/reel
rm -rf $WORK && mkdir -p $WORK
[[ -n $SKIP_BUILD ]] || cargo build --release --example lens_flare_eval

COMMON=(LF_HEADLESS=1 LF_ANIMATE=1 LF_GHOSTS=1 LF_SIZE=1920x1080 LF_RES=$GRID)
STUDIO=(LF_SCENE=studio LF_LAMP=0.14)
# Each shot: name, caption, then its settings. LF_SHOTS picks the frames saved.
shot() {
  local name=$1 caption=$2; shift 2
  rm -f out/$name-f*.png(N)
  env $COMMON LF_TAG=$name "$@" ${=LF_RUNNER} ./target/release/examples/lens_flare_eval >$WORK/$name.log 2>&1 \
    || { tail -50 $WORK/$name.log >&2; exit 1; }
  echo "$name|$caption" >> $WORK/shots.txt
  echo "$name: $(ls out/$name-f*.png | wc -l) frames"
}
shot reel1 "50 mm double-Gauss, 6 blades" $STUDIO LF_SHOTS=30-270
shot reel2 "Cooke triplet, 10 blades" $STUDIO LF_LENS=triplet LF_BLADES=10 LF_SHOTS=540-810
shot reel3 "180 mm telephoto, 9 blades" $STUDIO LF_LENS=tele LF_BLADES=9 LF_SHOTS=1080-1350
shot reel4 "Tessar, 5 blades" $STUDIO LF_SOFTBOX=1000 LF_LENS=tessar LF_BLADES=5 LF_SHOTS=60-360
shot reel5 "24 mm wide angle, 7 blades" LF_SCENE=sun LF_PILLARS=1 LF_FIREFLY=clamp LF_LENS=wide \
  LF_BLADES=7 LF_SHOTS=60-420
shot reel6 "50 mm double-Gauss, 6 blades, f/16" LF_SCENE=sun LF_BLADES=6 LF_SUNCAR=1 LF_METALLIC=1 \
  LF_STOPS=3 LF_FNUMBER=16 LF_INTENSITY=3 LF_GLINT=0,3.2,3.2,45,0.9,12 LF_SINK=0.8,8 LF_FOV=30 \
  LF_FIREFLY=clamp LF_SHOTS=1530-1950

# Captions and scaling. The showroom shots' last frame is the first of the next camera move, so
# it is cut.
tools/.venv/bin/python -I - "$WORK" <<'EOF'
import glob, re, sys
from PIL import Image, ImageDraw, ImageFont
work = sys.argv[1]
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
k = 0
for line in open(f"{work}/shots.txt"):
    name, caption = line.rstrip("\n").split("|")
    frames = sorted(glob.glob(f"out/{name}-f*.png"), key=lambda p: int(re.findall(r"f(\d+)", p)[-1]))
    if name in ("reel1", "reel2", "reel3"):
        frames = frames[:-1]
    for path in frames:
        im = Image.open(path).convert("RGB").resize((1280, 720), Image.LANCZOS)
        draw = ImageDraw.Draw(im)
        w = draw.textlength(caption, font=font)
        draw.text((1280 - w - 18, 720 - 38), caption, fill=(235, 235, 235), font=font,
                  stroke_width=2, stroke_fill=(0, 0, 0))
        im.save(f"{work}/{k:05d}.png")
        k += 1
print(k, "frames")
EOF
FF=$(tools/.venv/bin/python -I -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
$FF -y -v error -framerate 60 -i "$WORK/%05d.png" -c:v libx264 -preset slow -crf 22 \
  -pix_fmt yuv420p -movflags +faststart report/studio-shots.mp4
echo "wrote report/studio-shots.mp4"
