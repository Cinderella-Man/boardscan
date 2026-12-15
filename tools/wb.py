#!/usr/bin/env python3
"""White balance a scan from its own neutral surfaces: white print, labels, the bare bed.

  wb.py SCAN_DIR OUT_DIR

Finds pixels that are light and nearly grey (CIELAB L* 65-97, chroma below 12) in every photo,
takes their median colour in linear light over the whole scan, and scales R, G and B so that
it becomes neutral (green is kept as it is). One set of gains for the whole scan, so photos
stay consistent with each other.
"""
import argparse, json, os, shutil
from multiprocessing import Pool

import numpy as np
from PIL import Image

GAMMA = 2.2


def neutral_median(path):
    from skimage.color import rgb2lab
    im = Image.open(path); im.draft("RGB", (1500, 1000))
    a = np.asarray(im.convert("RGB"), np.float32) / 255
    lab = rgb2lab(a)
    sel = (lab[..., 0] > 65) & (lab[..., 0] < 97) & (np.hypot(lab[..., 1], lab[..., 2]) < 12)
    if sel.sum() < 2000:
        return None
    return np.median(a[sel] ** GAMMA, axis=0)


def apply_one(job):
    src, dst, gains = job
    a = (np.asarray(Image.open(src).convert("RGB"), np.float32) / 255) ** GAMMA
    out = np.clip(a * gains, 0, 1) ** (1 / GAMMA) * 255
    Image.fromarray((out + 0.5).astype(np.uint8)).save(dst, quality=95)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir"); p.add_argument("out")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    man = json.load(open(os.path.join(args.dir, "tiles.json")))
    names = [t["file"] for t in man["tiles"] if os.path.exists(os.path.join(args.dir, t["file"]))]
    with Pool(args.jobs) as pool:
        meds = [m for m in pool.map(neutral_median, [os.path.join(args.dir, n) for n in names])
                if m is not None]
    m = np.median(np.array(meds), axis=0)
    gains = (m[1] / m).astype(np.float32)
    print(f"neutral surfaces in {len(meds)} photos, linear RGB {m.round(4)}; gains R {gains[0]:.3f} "
          f"G {gains[1]:.3f} B {gains[2]:.3f}")
    os.makedirs(args.out, exist_ok=True)
    with Pool(args.jobs) as pool:
        pool.map(apply_one, [(os.path.join(args.dir, n), os.path.join(args.out, n), gains) for n in names])
    for f in ("tiles.json", "mosaic.json"):
        if os.path.exists(os.path.join(args.dir, f)):
            shutil.copy(os.path.join(args.dir, f), args.out)
    json.dump({"gains_rgb": gains.tolist()}, open(os.path.join(args.out, "wb.json"), "w"))
    print(f"{len(names)} photos -> {args.out}")


if __name__ == "__main__":
    main()
