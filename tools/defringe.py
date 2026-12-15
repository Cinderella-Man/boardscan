#!/usr/bin/env python3
"""Remove colour fringes along edges between neutral surfaces (white print on black mask).

  defringe.py SCAN_DIR OUT_DIR

The fringes come mostly from JPEG storing colour at half resolution and from the camera's own
sharpening; on the sample card they were purple-blue on one side of an edge and yellow-olive on
the other. Only pixels that are
  - in a narrow band (4 px) around strong lightness edges,
  - surrounded by neutral surfaces (the average chroma around, leaving the band out, below 7),
  - of a fringe hue (CIELAB hue 200-340 or 20-100 degrees),
are desaturated. Copper, gold and coloured parts have coloured surroundings, so they keep their
colour. On the sample card the median chroma along neutral edges went from 5.8 to 1.0.
Shooting RAW removes most of the cause. Needs python3-opencv.
"""
import argparse, json, os, shutil
from multiprocessing import Pool

import cv2
import numpy as np

HUES = ((200, 340), (20, 100))     # purple-blue, yellow-olive
WIDTH = 4                          # px either side of an edge
NEUTRAL = 7                        # surrounding chroma below this counts as neutral


def defringe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a, b = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    g = cv2.GaussianBlur(L, (0, 0), 1.0)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    edges = (mag > np.percentile(mag, 97)).astype(np.uint8)
    band = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * WIDTH + 1,) * 2)) > 0
    C = np.hypot(a, b)
    ctx = cv2.GaussianBlur(np.where(band, 0, C), (0, 0), 10) / np.maximum(
        cv2.GaussianBlur((~band).astype(np.float32), (0, 0), 10), 1e-3)
    h = (np.degrees(np.arctan2(b, a)) + 360) % 360
    in_hue = np.zeros_like(band)
    for lo, hi in HUES:
        in_hue |= ((h - lo) % 360) <= ((hi - lo) % 360)
    w = cv2.GaussianBlur((band & (ctx < NEUTRAL) & in_hue).astype(np.float32), (0, 0), 1.0)
    lab[..., 1] = 128 + (lab[..., 1] - 128) * (1 - w)
    lab[..., 2] = 128 + (lab[..., 2] - 128) * (1 - w)
    return cv2.cvtColor(np.clip(lab + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def one(job):
    src, dst = job
    rgb = cv2.cvtColor(cv2.imread(src), cv2.COLOR_BGR2RGB)
    cv2.imwrite(dst, cv2.cvtColor(defringe(rgb), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir"); p.add_argument("out")
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    man = json.load(open(os.path.join(args.dir, "tiles.json")))
    names = [t["file"] for t in man["tiles"] if os.path.exists(os.path.join(args.dir, t["file"]))]
    os.makedirs(args.out, exist_ok=True)
    with Pool(args.jobs) as pool:
        pool.map(one, [(os.path.join(args.dir, n), os.path.join(args.out, n)) for n in names])
    for f in ("tiles.json", "mosaic.json"):
        if os.path.exists(os.path.join(args.dir, f)):
            shutil.copy(os.path.join(args.dir, f), args.out)
    print(f"{len(names)} photos -> {args.out}")


if __name__ == "__main__":
    main()
