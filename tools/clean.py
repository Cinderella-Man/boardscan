#!/usr/bin/env python3
"""Remove dust specks from the solder mask, and leave everything else alone.

  clean.py SCAN_DIR OUT_DIR [--review DIR]

Conservative on purpose: it only touches small, compact, bright specks lying on the dark
solder mask. Fibres, grit bigger than about 0.12 mm, and anything on pads, print, parts or
the bed stay as they are.

For every photo:
1. Solder mask: large dark areas once bright specks are opened away (grey opening with a
   disk of radius R), shrunk by EDGE px so the edges of pads, print and mask openings stay
   out of reach.
2. Tented vias (dark round dimples) are protected with a margin, so the lamp's reflection in
   them stays.
3. Candidates: brighter than the opened background by TOPHAT (L*), inside the mask area.
4. Kept as dust only if not touching the edge of the mask area, at most MAX_SPECK px across,
   roughly round, and not strongly coloured (copper and gold are).
5. Filled from the surroundings plus the mask's own fine grain (see fill()), feathered.

--review writes, per photo, an image with the removed specks marked in red and everything
that was out of reach dimmed. Look at a few before trusting it on a new board.
Needs python3-opencv.
"""
import argparse, json, os, shutil
from multiprocessing import Pool

import cv2
import numpy as np

R = 12            # px: specks narrower than ~2R are found (0.1 mm at 250 px/mm)
DARK_L = 45       # L*: below this the opened background counts as solder mask
TOPHAT = 14       # L* above the local background
EDGE = 10         # px kept clear of anything that is not solder mask
MAX_CHROMA = 22   # copper, gold and coloured parts are more saturated than dust
MAX_SPECK = 30    # px (0.12 mm): larger things are left alone
GRAIN = 6         # grey levels: the most texture added back into a filled speck


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def find_dust(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = cv2.GaussianBlur(lab[..., 0].astype(np.float32) * 100 / 255, (0, 0), 1.0)
    background = cv2.morphologyEx(L, cv2.MORPH_OPEN, disk(R))
    dark = (background < DARK_L).astype(np.uint8)
    n, lab_, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    big = np.isin(lab_, np.where(stats[:, cv2.CC_STAT_AREA] > 40000)[0][1:]).astype(np.uint8)
    region = cv2.erode(big, disk(EDGE))
    # tented vias: dark round dimples; protect them and their rim
    closing = cv2.morphologyEx(L, cv2.MORPH_CLOSE, disk(40))
    dimple = ((closing - L) > 8).astype(np.uint8)
    nv, lv, sv, _ = cv2.connectedComponentsWithStats(dimple, 8)
    a, w, h = sv[:, cv2.CC_STAT_AREA], sv[:, cv2.CC_STAT_WIDTH], sv[:, cv2.CC_STAT_HEIGHT]
    via = (a > 150) & (a < 8000) & (a / np.maximum(w * h, 1) > 0.5) & \
          (np.maximum(w, h) < 1.6 * np.minimum(w, h))
    via[0] = False
    region &= 1 - cv2.dilate(via[lv].astype(np.uint8), disk(16))
    cand = (((L - background) > TOPHAT) & (region > 0)).astype(np.uint8)
    n, lab_, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    keep = np.ones(n, bool)
    keep[0] = False
    border = cv2.dilate(1 - region, disk(2)) > 0
    keep[np.unique(lab_[border & (lab_ > 0)])] = False
    area = stats[:, cv2.CC_STAT_AREA]
    maxdim = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep &= (area >= 3) & (maxdim <= MAX_SPECK) & (maxdim ** 2 / np.maximum(area, 1) < 6)
    chroma = np.hypot(lab[..., 1].astype(np.float32) - 128, lab[..., 2].astype(np.float32) - 128)
    csum = np.bincount(lab_.ravel(), weights=chroma.ravel(), minlength=n)
    keep &= csum / np.maximum(area, 1) < MAX_CHROMA
    return keep[lab_].astype(np.uint8), region, int(keep.sum())


def fill(rgb, mask):
    """Fill the specks from their surroundings (OpenCV's Telea inpainting) and add back the
    mask's own fine grain, borrowed from mask 40 px away and clipped to +-GRAIN grey levels so
    that nothing bright there can be carried over. The speck is widened by 3 px first, which
    also takes the dark ring that sharpening (in the camera, in the merge) leaves around
    bright points."""
    m = cv2.dilate(mask, disk(3))
    base = cv2.inpaint(rgb, m * 255, 5, cv2.INPAINT_TELEA).astype(np.float32)
    smooth = cv2.GaussianBlur(rgb, (0, 0), 2).astype(np.float32)
    grain = np.clip(rgb.astype(np.float32) - smooth, -GRAIN, GRAIN)
    grain = np.roll(grain, (40, 40), (0, 1))
    grain[cv2.dilate(np.roll(m, (40, 40), (0, 1)), disk(1)) > 0] = 0
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)[..., None]
    out = rgb * (1 - soft) + (base + grain) * soft
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), m


def one(job):
    src, dst, review = job
    rgb = cv2.cvtColor(cv2.imread(src), cv2.COLOR_BGR2RGB)
    mask, region, n = find_dust(rgb)
    out, m = fill(rgb, mask)
    cv2.imwrite(dst, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if review:
        over = rgb.copy()
        over[region == 0] = (over[region == 0] * 0.7).astype(np.uint8)
        over[m > 0] = (0.4 * over[m > 0] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
        cv2.imwrite(review, cv2.cvtColor(over, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return n, float(m.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir")
    p.add_argument("out")
    p.add_argument("--review", help="also write review images here")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    man = json.load(open(os.path.join(args.dir, "tiles.json")))
    names = [t["file"] for t in man["tiles"] if os.path.exists(os.path.join(args.dir, t["file"]))]
    os.makedirs(args.out, exist_ok=True)
    if args.review:
        os.makedirs(args.review, exist_ok=True)
    jobs = [(os.path.join(args.dir, n), os.path.join(args.out, n),
             os.path.join(args.review, n) if args.review else None) for n in names]
    with Pool(args.jobs) as pool:
        res = pool.map(one, jobs)
    for f in ("tiles.json", "mosaic.json"):
        if os.path.exists(os.path.join(args.dir, f)):
            shutil.copy(os.path.join(args.dir, f), args.out)
    n = sum(r[0] for r in res)
    print(f"{len(names)} photos -> {args.out}: {n} specks removed, "
          f"{np.mean([r[1] for r in res]) * 100:.2f} % of the pixels changed")


if __name__ == "__main__":
    main()
