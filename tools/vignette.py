#!/usr/bin/env python3
"""Measure and remove the brightness falloff across the frame (vignetting, lens shadow).

  vignette.py measure SCAN_DIR [--degree 2]     needs SCAN_DIR/mosaic.json from mosaic.py
  vignette.py apply   SCAN_DIR OUT_DIR          corrected tiles + tiles.json in OUT_DIR

Measuring from the tiles themselves doesn't work on a busy board: the board's own pattern
dominates any average. The overlaps do work. A board point seen by two neighbouring tiles at
frame positions p1 and p2 gives

    log I1 - log I2 = V(p1) - V(p2)

where V is the falloff, the same for every tile, and the board content cancels. V is fitted
as a smooth polynomial in frame coordinates, per colour channel, by least squares with
outlier rejection (tall parts and glints look different from the two viewpoints). It covers
lens vignetting and anything else that moves with the camera, such as the lens shading the
board under it when the light comes from the side.

`apply` divides each tile by the falloff in linear light, normalised so the average
brightness stays the same. Then run mosaic.py on OUT_DIR.
"""
import argparse, json, os
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageFilter

GAMMA = 2.2


def basis(px, py, w, h, degree):
    x, y = (px - w / 2) / (w / 2), (py - h / 2) / (h / 2)
    return np.stack([x**i * y**j for i in range(degree + 1) for j in range(degree + 1)
                     if 0 < i + j <= degree], axis=-1)


def measure(args):
    mj = json.load(open(os.path.join(args.dir, "mosaic.json")))
    if mj.get("rotate"):
        raise SystemExit("mosaic.json was made with --rotate; run mosaic.py without it first")
    full_w, full_h = Image.open(os.path.join(args.dir, mj["tiles"][0]["file"])).size
    tw, th = round(full_w / mj["scale"]), round(full_h / mj["scale"])
    origin = {t["file"]: (t["centre_px"][0] - tw / 2, t["centre_px"][1] - th / 2) for t in mj["tiles"]}
    index = {(t["row"], t["col"]): t["file"] for t in mj["tiles"]}

    def load(f):
        im = Image.open(os.path.join(args.dir, f)).convert("RGB").resize((tw, th), Image.BOX)
        im = im.filter(ImageFilter.GaussianBlur(3))           # forgive small misalignment
        return (np.asarray(im, np.float32) / 255) ** GAMMA

    imgs = {f: load(f) for f in origin}
    rows, rhs = [], []
    for (r, c), fi in index.items():
        for nb in ((r, c + 1), (r + 1, c)):
            fj = index.get(nb)
            if fj is None:
                continue
            (xi, yi), (xj, yj) = origin[fi], origin[fj]
            x1, y1 = max(xi, xj) + 20, max(yi, yj) + 20       # stay off the tile borders
            x2, y2 = min(xi, xj) + tw - 20, min(yi, yj) + th - 20
            if x2 - x1 < 50 or y2 - y1 < 50:
                continue
            mx, my = (v.ravel() for v in np.meshgrid(np.arange(x1, x2, 8), np.arange(y1, y2, 8)))
            pi = (np.round(mx - xi).astype(int), np.round(my - yi).astype(int))
            pj = (np.round(mx - xj).astype(int), np.round(my - yj).astype(int))
            a, b = imgs[fi][pi[1], pi[0]], imgs[fj][pj[1], pj[0]]
            # skip near-black pixels (JPEG noise dominates the ratio) and clipped ones
            ok = (a.min(1) > 0.03) & (b.min(1) > 0.03) & (a.max(1) < 0.9) & (b.max(1) < 0.9)
            if ok.sum() < 50:
                continue
            rows.append(basis(pi[0][ok], pi[1][ok], tw, th, args.degree)
                        - basis(pj[0][ok], pj[1][ok], tw, th, args.degree))
            rhs.append(np.log(a[ok]) - np.log(b[ok]))
    A, Y = np.concatenate(rows), np.concatenate(rhs)
    print(f"{len(rows)} overlaps, {len(A)} samples")

    coefs = []
    for ch in range(3):
        keep = np.ones(len(A), bool)
        for _ in range(4):
            coef, *_ = np.linalg.lstsq(A[keep], Y[keep, ch], rcond=None)
            res = Y[:, ch] - A @ coef
            sigma = 1.4826 * np.median(np.abs(res[keep]))
            keep = np.abs(res) < 3 * sigma
        coefs.append(coef.tolist())

    gx, gy = np.meshgrid(np.linspace(0, tw - 1, 61), np.linspace(0, th - 1, 41))
    g = np.exp(np.stack([basis(gx, gy, tw, th, args.degree) @ np.array(c) for c in coefs], -1)).mean(-1)
    g /= g[20, 30]
    print(f"brightness relative to the frame centre: left {g[20, 0]:.2f}  right {g[20, -1]:.2f}  "
          f"top {g[0, 30]:.2f}  bottom {g[-1, 30]:.2f}  corners {g[0, 0]:.2f} {g[0, -1]:.2f} "
          f"{g[-1, 0]:.2f} {g[-1, -1]:.2f}")
    out = os.path.join(args.dir, "vignette.json")
    json.dump({"degree": args.degree, "coef_rgb": coefs,
               "basis": "x^i * y^j for 0 < i+j <= degree; x, y in [-1, 1] from the frame centre"},
              open(out, "w"), indent=1)
    print("wrote", out)


def gain_map(vj, w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    B = basis(x, y, w, h, vj["degree"])
    gain = np.exp(np.stack([B @ np.array(c, np.float32) for c in vj["coef_rgb"]], -1))
    return gain / gain.mean(axis=(0, 1), keepdims=True)


def _init(gain, src, dst):
    global G, SRC, DST
    G, SRC, DST = gain, src, dst


def _fix(name):
    a = (np.asarray(Image.open(os.path.join(SRC, name)).convert("RGB"), np.float32) / 255) ** GAMMA
    out = np.clip(a / G, 0, 1) ** (1 / GAMMA) * 255
    Image.fromarray((out + 0.5).astype(np.uint8)).save(os.path.join(DST, name), quality=95)


def apply(args):
    vj = json.load(open(os.path.join(args.dir, "vignette.json")))
    man = json.load(open(os.path.join(args.dir, "tiles.json")))
    names = [t["file"] for t in man["tiles"] if os.path.exists(os.path.join(args.dir, t["file"]))]
    w, h = Image.open(os.path.join(args.dir, names[0])).size
    gain = gain_map(vj, w, h)
    os.makedirs(args.out, exist_ok=True)
    with Pool(args.jobs, initializer=_init, initargs=(gain, args.dir, args.out)) as pool:
        for n, _ in enumerate(pool.imap_unordered(_fix, names), 1):
            if n % 25 == 0 or n == len(names):
                print(f"{n}/{len(names)}", flush=True)
    man["tiles"] = [{k: v for k, v in t.items() if k != "stack"}
                    for t in man["tiles"] if t["file"] in names]
    man.pop("stack_dz", None)
    json.dump(man, open(os.path.join(args.out, "tiles.json"), "w"), indent=1)
    print(f"{len(names)} tiles -> {args.out}; gain {gain.min():.2f}..{gain.max():.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("dir")
    m.add_argument("--degree", type=int, default=2, help="polynomial degree (default 2)")
    a = sub.add_parser("apply")
    a.add_argument("dir")
    a.add_argument("out")
    a.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    {"measure": measure, "apply": apply}[args.cmd](args)


if __name__ == "__main__":
    main()
