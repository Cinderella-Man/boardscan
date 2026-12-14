#!/usr/bin/env bash
# Take one tethered photo and print its exposure and a sharpness score.
#
#   tools/snap.sh [name] [gphoto2 args...]
#   tools/snap.sh test-f8 --set-config aperture=8
#
# The camera goes into live view first (mirror up), waits 2 s for vibration to die down,
# then fires. RAW + JPEG are saved to ./photos/ and also kept on the memory card.
#
# If the camera is plugged into another computer, set BOARDSCAN_HOST to its ssh name:
# gphoto2 then runs there (in $BOARDSCAN_REMOTE_DIR, default /tmp/boardscan) and the
# files are copied back. Extra ssh/scp options go in BOARDSCAN_SSH_OPTS.
set -euo pipefail

name=${1:-$(date +%Y%m%d-%H%M%S)}
shift || true
extra=$(printf '%q ' "$@")
dest="$(cd "$(dirname "$0")/.." && pwd)/photos"
host=${BOARDSCAN_HOST:-}
read -r -a ssh_opts <<< "-o BatchMode=yes ${BOARDSCAN_SSH_OPTS:-}"
work=${BOARDSCAN_REMOTE_DIR:-/tmp/boardscan}
[ -z "$host" ] && work=$dest
mkdir -p "$dest"

# gphoto2 sometimes reports "Unspecified error" after both files were saved, so success
# means "the new JPEG and CR2 exist", not gphoto2's exit code.
capture="mkdir -p '$work' && rm -f '$work/$name.JPG' '$work/$name.CR2' \
  && { gphoto2 $extra --set-config viewfinder=1 --wait-event=2s \
       --capture-image-and-download --keep --force-overwrite \
       --filename '$work/$name.%C' > '$work/$name.log' 2>&1 || true; } \
  && [ -s '$work/$name.JPG' ] && [ -s '$work/$name.CR2' ] \
  || { grep -i -m5 -e error -e fail '$work/$name.log'; exit 1; }"

if [ -n "$host" ]; then
  ssh "${ssh_opts[@]}" "$host" "$capture"
  scp -q "${ssh_opts[@]}" "$host:$work/$name.JPG" "$host:$work/$name.CR2" "$dest/"
else
  bash -c "$capture"
fi

# Sharpness = variance of an edge filter over five 800x600 patches. Higher is sharper,
# but only compare the same patch between shots of the same scene: busy areas score
# higher than plain ones at equal sharpness, and so does high-ISO noise.
python3 - "$dest/$name.JPG" <<'EOF'
import sys
from PIL import Image, ImageFilter, ImageStat
im = Image.open(sys.argv[1])
exif = im.getexif().get_ifd(0x8769)
t = exif.get(0x829A)
shutter = f"1/{round(1 / t)} s" if t and t < 1 else f"{t} s"
print(f"{sys.argv[1]}  f/{exif.get(0x829D)}  {shutter}  ISO {exif.get(0x8827)}")
g, (w, h) = im.convert("L"), im.size
def score(cx, cy):
    box = (int(cx * w) - 400, int(cy * h) - 300, int(cx * w) + 400, int(cy * h) + 300)
    return round(ImageStat.Stat(g.crop(box).filter(ImageFilter.FIND_EDGES)).var[0])
corners = " ".join(f"{k} {score(x, y)}" for k, x, y in
                   (("TL", .15, .15), ("TR", .85, .15), ("BL", .15, .85), ("BR", .85, .85)))
print(f"sharpness  centre {score(.5, .5)}   {corners}")
EOF
