#!/usr/bin/env python3
"""A presentation overview of a stitched scan, with the bed around the board replaced by a
plain background.

  background.py MOSAIC_JPG OUT_JPG [--width 3000] [--colour 238,238,238] [--check CHECK_JPG]

The bed is out of focus and lit unevenly, so around the board it shows the photo grid as
bright bands. It is found at 1/16 of the mosaic's size as what is light or mid-grey, nearly
colourless and smooth, connected to the image border. Labels and white print inside the board
are not connected to the border, so they stay. The board is the largest remaining region with
its holes filled. The edge is only accurate to a few tenths of a millimetre at that scale, so
this is meant for overviews, not for the full-resolution image. --check writes the mask over
the picture (bed in magenta) for a quick look.
"""
import argparse

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def card_mask(small):
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a, b = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    chroma = np.hypot(a, b)
    g = cv2.GaussianBlur(L, (0, 0), 2)
    tex = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.5)), (0, 0), 2)
    black = np.all(small < 8, axis=-1)                       # outside the stitched area
    bedlike = (((g > 35) & (chroma < 14) & (tex < 2.5)) | black).astype(np.uint8)
    bedlike = cv2.morphologyEx(bedlike, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    def touching_border(lab_):
        return set(np.unique(np.concatenate([lab_[0], lab_[-1], lab_[:, 0], lab_[:, -1]]))) - {0}

    n, lab_ = cv2.connectedComponents(bedlike, connectivity=8)
    bed = np.isin(lab_, list(touching_border(lab_))).astype(np.uint8)
    bed = cv2.morphologyEx(bed, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats((1 - bed).astype(np.uint8), 8)
    card = (lab_ == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    n, lab_ = cv2.connectedComponents((1 - card).astype(np.uint8), connectivity=8)
    return (~np.isin(lab_, list(touching_border(lab_)))).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mosaic"); p.add_argument("out")
    p.add_argument("--width", type=int, default=3000)
    p.add_argument("--colour", default="238,238,238")
    p.add_argument("--check")
    args = p.parse_args()
    im = np.asarray(Image.open(args.mosaic).convert("RGB"))
    small = cv2.resize(im, (im.shape[1] // 4, im.shape[0] // 4), interpolation=cv2.INTER_AREA)
    card = card_mask(small)
    w = args.width
    h = round(w * im.shape[0] / im.shape[1])
    view = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    m = cv2.resize(card.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (0, 0), max(0.6, w / small.shape[1] * 0.6))[..., None]
    colour = np.array([float(c) for c in args.colour.split(",")], np.float32)
    Image.fromarray((view * m + colour * (1 - m) + 0.5).astype(np.uint8)).save(args.out, quality=92)
    if args.check:
        over = view.copy()
        over[m[..., 0] < 0.5] = 0.5 * over[m[..., 0] < 0.5] + 0.5 * np.array([255, 0, 255])
        Image.fromarray(over.astype(np.uint8)).save(args.check, quality=88)
    print(f"{args.out}: {w} x {h}, board {card.mean():.0%} of the picture")


if __name__ == "__main__":
    main()
