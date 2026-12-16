#!/usr/bin/env python3
"""How far apart do neighbouring photos see things where openflexure's seams run?

  seam_audit.py OFS_DIR OUT_PREFIX [--step 24] [--patch 48] [--labels NPZ]

Along every nearest-centre seam (what openflexure cuts on), every --step px at 1/4 size,
phase-correlate a --patch px square of the two photos that meet there. A shift of a few px is
registration noise; tens of px means the two photos disagree about where something is (tall
things, stacked), and the seam breaks it. Writes OUT_PREFIX.json (every measurement) and
OUT_PREFIX_map.jpg (1/16 size, seam points green < 8 px, yellow < 25 px, red >= 25 px).
"""
import argparse, json, math, os, sys, time

import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heightseams import Tiles, Small, nearest, Q  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ofs_dir"); p.add_argument("out")
    p.add_argument("--step", type=int, default=24)
    p.add_argument("--patch", type=int, default=48)
    p.add_argument("--labels", help="audit this photo choice (heightseams.py --save NPZ) instead of nearest-centre")
    args = p.parse_args()
    t0 = time.time()
    tiles = Tiles(args.ofs_dir)
    label = np.load(args.labels)["label"] if args.labels else nearest(tiles)
    small = Small(tiles)
    hq, wq = label.shape
    half = args.patch // 2
    win = cv2.createHanningWindow((args.patch, args.patch), cv2.CV_32F)

    # seam pixels and who meets whom there
    pairs = {}
    for dy, dx in ((0, 1), (1, 0)):
        a = label[: hq - dy, : wq - dx]
        b = label[dy:, dx:]
        ys, xs = np.nonzero((a != b) & (a >= 0) & (b >= 0))
        for y, x in zip(ys, xs):
            cell = (y // args.step, x // args.step)
            if cell not in pairs:
                pairs[cell] = (int(y), int(x), int(a[y, x]), int(b[y, x]))
    print(f"{len(tiles)} photos, {len(pairs)} seam points to check", flush=True)

    def view(i, y, x):
        s = small[i]
        oy = int(round((y * Q - tiles.TL[i][1]) / Q)) - half
        ox = int(round((x * Q - tiles.TL[i][0]) / Q)) - half
        if oy < 0 or ox < 0 or oy + args.patch > s.shape[0] or ox + args.patch > s.shape[1]:
            return None
        return s[oy: oy + args.patch, ox: ox + args.patch]

    out = []
    for y, x, a, b in pairs.values():
        A, B = view(a, y, x), view(b, y, x)
        if A is None or B is None:
            continue
        # window applied here, not passed: OpenCV 4.10's phaseCorrelate(A, B, window) multiplies
        # A and B by the window in place, and A, B are views into the cached photos, so every
        # later seam point nearby was measured on photos already darkened towards their edges
        (dx, dy), r = cv2.phaseCorrelate(A * win, B * win)
        out.append(dict(x=x * Q, y=y * Q, a=tiles.names[a], b=tiles.names[b],
                        shift=round(float(math.hypot(dx, dy) * Q), 1), dx=round(float(dx * Q), 1),
                        dy=round(float(dy * Q), 1), peak=round(float(r), 2),
                        texture=round(float(min(A.std(), B.std())), 1)))
    print(f"measured {len(out)} in {time.time() - t0:.0f} s", flush=True)
    json.dump(out, open(args.out + ".json", "w"))

    good = [m for m in out if m["peak"] >= 0.2 and m["texture"] >= 6]
    s = np.array([m["shift"] for m in good])
    print(f"{len(good)} with a clear match: shift median {np.median(s):.1f} px, 90th {np.percentile(s, 90):.1f}, "
          f"99th {np.percentile(s, 99):.1f}; >= 10 px: {(s >= 10).sum()}, >= 25 px: {(s >= 25).sum()}, "
          f">= 50 px: {(s >= 50).sum()}")

    # a grey 1/16 picture of the nearest-centre stitch, with the seam points on it
    canvas = np.zeros((hq, wq), np.uint8)
    for i in range(len(tiles)):
        x0, y0, x1, y1 = tiles.frame_q(i)
        sm = small[i]
        x1, y1 = min(x1, x0 + sm.shape[1]), min(y1, y0 + sm.shape[0])
        mine = label[y0:y1, x0:x1] == i
        canvas[y0:y1, x0:x1][mine] = np.clip(sm[: y1 - y0, : x1 - x0][mine], 0, 255).astype(np.uint8)
    vis = cv2.cvtColor(cv2.resize(canvas, (wq // 4, hq // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    vis = (vis * 0.6).astype(np.uint8)
    for m in sorted(good, key=lambda m: m["shift"]):
        c = (0, 200, 0) if m["shift"] < 8 else (0, 220, 255) if m["shift"] < 25 else (0, 0, 255)
        cv2.circle(vis, (m["x"] // 16, m["y"] // 16), 2 if m["shift"] < 25 else 4, c, -1)
    cv2.imwrite(args.out + "_map.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
