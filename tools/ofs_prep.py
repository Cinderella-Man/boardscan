#!/usr/bin/env python3
"""Prepare a grid_shoot.py run for openflexure-stitching.

  python ofs_prep.py SRC_DIR DST_DIR          # then run the command it prints

openflexure-stitching (https://gitlab.com/openflexure/openflexure-stitching) reads tile
positions from file names, so this writes DST_DIR/image_<x_um>_<y_um>.jpg for every tile,
plus csm.json, the camera-stage matrix in openflexure's convention. Run it with the Python
that has openflexure-stitching installed (it needs piexif).

It works around two problems in openflexure-stitching 0.3.1:
- Canon JPEGs carry a binary EXIF UserComment, and openflexure tries to parse every
  UserComment as JSON and crashes. The tiles are copied with EXIF removed
  (piexif.remove: no re-compression, identical pixels).
- `--csm_calibration_width 0`, documented as "don't rescale", divides by zero. Passing the
  real image width gives a scale of exactly 1.

Convention, from openflexure's loading/image.py and plotting.py: tile centre in output pixels,
as (row, col), = stage_position @ inv(CSM). Ours: tile placement (x, y) = -M @ d_mm, with
M = px_per_mm. So CSM = -1000 * swap @ inv(M).T for positions in micrometres.
"""
import json, os, sys

import numpy as np
import piexif
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
man = json.load(open(os.path.join(src, "tiles.json")))
M = np.array(man["px_per_mm"])
swap = np.array([[0, 1], [1, 0]])
csm = -1000 * swap @ np.linalg.inv(M).T
step = np.array([1000.0, 0]) @ np.linalg.inv(csm)
assert np.allclose(step, [-M[1, 0], -M[0, 0]]), "CSM convention check failed"

os.makedirs(dst, exist_ok=True)
for f in os.listdir(dst):
    if f.startswith("image_"):
        os.remove(os.path.join(dst, f))
n = 0
for t in man["tiles"]:
    tile = os.path.join(src, t["file"])
    if os.path.exists(tile):
        piexif.remove(tile, os.path.join(dst, f"image_{round(t['x'] * 1000)}_{round(t['y'] * 1000)}.jpg"))
        n += 1
json.dump(csm.round(6).tolist(), open(os.path.join(dst, "csm.json"), "w"))
width = Image.open(os.path.join(src, man["tiles"][0]["file"])).width
matrix = json.dumps(csm.round(6).tolist()).replace(" ", "")
print(f"{n} tiles -> {dst}. Now run:\n\n"
      f"  cd {dst} && openflexure-stitch . -o out --csm_matrix '{matrix}' \\\n"
      f"      --csm_calibration_width {width} --resize 0.25 --stitch_dzi")
