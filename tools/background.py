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


def bed_like(small):
    """Pixels that look like bare bed: light or mid-grey, nearly colourless and smooth, or
    outside the stitched area. Also true for holes, which show the bed through the board."""
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a, b = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    chroma = np.hypot(a, b)
    g = cv2.GaussianBlur(L, (0, 0), 2)
    tex = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.5)), (0, 0), 2)
    # Outside the stitched area, widened by 4 px: its sharp edge against the bed reads as
    # texture, and along a turned mosaic's black corner wedge (square.py) that thin line cut the
    # bed off from the picture's border, so the bed was taken for board.
    black = cv2.dilate(np.all(small < 8, axis=-1).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # Smooth and reddish: something red lying on the bed showed along the card's top edge in
    # one scan. Red parts on the board (capacitor sleeves) aren't connected to the picture's
    # border through bed, so they stay; the gold fingers and copper are yellow, not red.
    reddish = (a > 12) & (a > b) & (tex < 2.5)
    bedlike = (((g > 35) & (chroma < 14) & (tex < 2.5)) | reddish | black).astype(np.uint8)
    return cv2.morphologyEx(bedlike, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def card_mask(small):
    bedlike = bed_like(small)

    def touching_border(lab_):
        return set(np.unique(np.concatenate([lab_[0], lab_[-1], lab_[:, 0], lab_[:, -1]]))) - {0}

    n, lab_ = cv2.connectedComponents(bedlike, connectivity=8)
    bed = np.isin(lab_, list(touching_border(lab_))).astype(np.uint8)
    bed = cv2.morphologyEx(bed, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats((1 - bed).astype(np.uint8), 8)
    card = (lab_ == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    n, lab_ = cv2.connectedComponents((1 - card).astype(np.uint8), connectivity=8)
    return (~np.isin(lab_, list(touching_border(lab_)))).astype(np.uint8)


def load_reduced(path, factor):
    """A mosaic decoded at about 1/factor of its size (JPEG DCT scaling, so a gigapixel
    mosaic never has to fit in memory). -> (RGB array, actual factor)."""
    im = Image.open(path)
    full_w = im.width
    im.draft("RGB", (im.width // factor, im.height // factor))
    im = im.convert("RGB")
    if im.width > full_w // factor + 1:                  # draft only reaches 1/2, 1/4, 1/8
        im = im.resize((full_w // factor, round(im.height * (full_w // factor) / im.width)),
                       Image.LANCZOS)
    return np.asarray(im), full_w / im.width


def board_angle(small):
    """Tilt of the board's top edge against the picture's x axis, in degrees: positive when
    the edge runs down to the right, so the picture must turn anticlockwise by that much.
    A straight line through the topmost board pixel of each column in the middle 80 % of the
    width, refitted with notches and tabs dropped as outliers. (The smallest rectangle around
    the outline was pulled about 0.5 degrees off by them.)"""
    import math
    card = card_mask(small)
    cols = np.flatnonzero(card.any(axis=0))
    x0, x1 = cols[0], cols[-1]
    xs = np.arange(int(x0 + 0.1 * (x1 - x0)), int(x1 - 0.1 * (x1 - x0)))
    top = card[:, xs].argmax(axis=0).astype(float)
    keep = np.ones(len(xs), bool)
    for _ in range(6):
        p = np.polyfit(xs[keep], top[keep], 1)
        r = np.abs(top - np.polyval(p, xs))
        keep = r < max(1.5, 3 * np.median(r[keep]))
    return math.degrees(math.atan(p[0]))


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
