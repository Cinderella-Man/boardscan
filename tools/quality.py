#!/usr/bin/env python3
"""Measure a scan's quality: sharpness where it ends up in the stitch, brightness steps at
seams, colour of neutral surfaces, noise. And compare two scans of the same board.

  quality.py sharp   SCAN_DIR            sharpness of every 0.5 mm block that the stitch uses
  quality.py compare SCAN_A SCAN_B       B against A, same board locations
  quality.py seams   SCAN_DIR            brightness mismatch between neighbouring photos
  quality.py colour  SCAN_DIR            white balance of white print and the bare bed
  quality.py noise   SCAN_DIR            noise in the smoothest parts of each photo

SCAN_DIR needs the merged photos, tiles.json and mosaic.json (from mosaic.py).

Sharpness is the mean squared Laplacian (4 x a pixel minus its four neighbours) of a block
divided by the block's variance, so brightness and contrast don't count. It depends on what
is in the block, so it only means something when the same place is compared: two scans of
the same board (compare), or one spot in several places of the frame (lens_test.py). Noise
and over-sharpening raise it too, so look at the pictures as well.

Which photo a block belongs to follows the stitchers: the one whose centre is nearest.
"""
import argparse, json, os, sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

BLOCK = 125                       # px at full size, 0.5 mm at 250 px/mm
GAMMA = 2.2


def load_scan(d):
    man = json.load(open(os.path.join(d, "tiles.json")))
    mj = json.load(open(os.path.join(d, "mosaic.json")))
    s = mj["scale"]
    tiles = [{"file": t["file"], "machine": t["machine_xy"],
              "centre": [c * s for c in t["centre_px"]]} for t in mj["tiles"]]
    w, h = Image.open(os.path.join(d, tiles[0]["file"])).size
    # full-size mosaic px <- machine mm, least squares over the refined tile centres
    A = np.array([[m[0], m[1], 1] for m in (t["machine"] for t in tiles)])
    P = np.array([t["centre"] for t in tiles])
    fit, *_ = np.linalg.lstsq(A, P, rcond=None)                # 3 x 2
    return man, tiles, (w, h), fit


def block_scores(args):
    path, w, h = args
    a = np.asarray(Image.open(path).convert("L"), np.float32)
    lap = np.zeros_like(a)
    lap[1:-1, 1:-1] = (4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1]
                       - a[1:-1, :-2] - a[1:-1, 2:]) ** 2
    by, bx = h // BLOCK, w // BLOCK
    crop = lambda x: x[:by * BLOCK, :bx * BLOCK].reshape(by, BLOCK, bx, BLOCK)
    e = crop(lap).mean((1, 3))
    blocks = crop(a)
    var = blocks.var((1, 3))
    mean = blocks.mean((1, 3))
    return e / (var + 1e-6) * 100, np.sqrt(var), mean


def cmd_sharp(args):
    d = args.dir
    man, tiles, (w, h), fit = load_scan(d)
    centres = np.array([t["centre"] for t in tiles])
    with Pool(args.jobs) as p:
        res = p.map(block_scores, [(os.path.join(d, t["file"]), w, h) for t in tiles])
    by, bx = h // BLOCK, w // BLOCK
    jj, ii = np.meshgrid(np.arange(bx), np.arange(by))
    rel_x = (jj + 0.5) * BLOCK - w / 2                          # px from the tile centre
    rel_y = (ii + 0.5) * BLOCK - h / 2
    radius = np.hypot(rel_x / (w / 2), rel_y / (h / 2)) / np.sqrt(2)   # 0 centre .. 1 corner
    pts, vals, rads, owned_frac = [], [], [], []
    for t, (score, std, mean) in zip(tiles, res):
        gx, gy = t["centre"][0] + rel_x, t["centre"][1] + rel_y   # mosaic px
        dist2 = (gx[..., None] - centres[:, 0]) ** 2 + (gy[..., None] - centres[:, 1]) ** 2
        own = dist2.argmin(-1) == tiles.index(t)
        detail = std > args.min_std
        sel = own & detail
        owned_frac.append(own.mean())
        pts.append(np.stack([gx[sel], gy[sel]], 1)); vals.append(score[sel]); rads.append(radius[sel])
    pts, vals, rads = np.concatenate(pts), np.concatenate(vals), np.concatenate(rads)
    # back to machine mm, so two scans can be lined up
    A2 = fit[:2]; b = fit[2]
    mm = (pts - b) @ np.linalg.inv(A2)
    np.savez(os.path.join(d, "quality_sharp.npz"), mm=mm, score=vals, radius=rads)
    q = np.percentile(vals, [10, 50, 90])
    print(f"{d}: {len(vals)} blocks with detail used in the stitch; each photo contributes "
          f"{np.mean(owned_frac):.0%} of its area")
    print(f"sharpness p10 {q[0]:.2f}, median {q[1]:.2f}, p90 {q[2]:.2f}")
    print("median sharpness by distance from the photo's centre (0 centre, 1 corner):")
    edges = np.linspace(0, 1, 6)
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = vals[(rads >= lo) & (rads < hi)]
        if len(s):
            print(f"  {lo:.1f}-{hi:.1f}: {np.median(s):6.2f}  ({len(s)} blocks)")


def cmd_compare(args):
    a = np.load(os.path.join(args.a, "quality_sharp.npz"))
    b = np.load(os.path.join(args.b, "quality_sharp.npz"))
    cell = args.cell
    def grid(z):
        k = np.floor(z["mm"] / cell).astype(int)
        keys = {}
        for (x, y), v in zip(map(tuple, k), z["score"]):
            keys.setdefault((x, y), []).append(v)
        return {k_: float(np.median(v)) for k_, v in keys.items()}
    ga, gb = grid(a), grid(b)
    common = sorted(set(ga) & set(gb))
    r = np.log2([gb[k] / ga[k] for k in common])
    q = np.percentile(r, [10, 25, 50, 75, 90])
    print(f"{len(common)} common {cell} mm cells; B / A sharpness: median {2 ** q[2]:.2f}x "
          f"(p25 {2 ** q[1]:.2f}x, p75 {2 ** q[3]:.2f}x; p10 {2 ** q[0]:.2f}x, p90 {2 ** q[4]:.2f}x)")
    print(f"cells where B is sharper: {np.mean(r > 0):.0%}; more than 1.5x sharper: "
          f"{np.mean(r > np.log2(1.5)):.0%}; more than 1.5x softer: {np.mean(r < -np.log2(1.5)):.0%}")
    for name, z in (("A", a), ("B", b)):
        lo = np.percentile(z["score"], 10)
        print(f"{name}: p10 sharpness {lo:.2f} (the softest tenth of the stitched image)")
    if args.map:
        xs = np.array([k[0] for k in common]); ys = np.array([k[1] for k in common])
        img = np.full((ys.max() - ys.min() + 1, xs.max() - xs.min() + 1, 3), 40, np.uint8)
        t = np.clip(r / 2, -1, 1)                                # +-2 stops -> full colour
        col = np.stack([np.where(t < 0, 255, 255 * (1 - t)), np.where(t > 0, 255, 255 * (1 + t)),
                        255 * (1 - np.abs(t))], 1).astype(np.uint8)
        img[ys - ys.min(), xs - xs.min()] = col
        Image.fromarray(img).resize((img.shape[1] * 4, img.shape[0] * 4), Image.NEAREST).save(args.map)
        print(f"map: green = B sharper, red = A sharper -> {args.map}")


def lstar(y):
    """CIE L* from linear luminance 0..1."""
    y = np.clip(y, 0, 1)
    return np.where(y > 0.008856, 116 * np.cbrt(y) - 16, 903.3 * y)


def cmd_seams(args):
    """Brightness mismatch of neighbouring photos over their overlap, in linear light."""
    d = args.dir
    mj = json.load(open(os.path.join(d, "mosaic.json")))
    s = mj["scale"]
    full_w, full_h = Image.open(os.path.join(d, mj["tiles"][0]["file"])).size
    tw, th = round(full_w / s), round(full_h / s)
    origin = {t["file"]: (t["centre_px"][0] - tw / 2, t["centre_px"][1] - th / 2) for t in mj["tiles"]}
    index = {(t["row"], t["col"]): t["file"] for t in mj["tiles"]}

    from scipy.ndimage import gaussian_filter

    def load(f):
        im = Image.open(os.path.join(d, f)).convert("L").resize((tw, th), Image.BOX)
        # blurred, so a few pixels of misplacement don't count as a brightness difference
        return gaussian_filter((np.asarray(im, np.float32) / 255) ** GAMMA, args.blur)
    imgs = {f: load(f) for f in origin}
    out, pairs = [], []
    for (r, c), fi in index.items():
        for nb in ((r, c + 1), (r + 1, c)):
            fj = index.get(nb)
            if fj is None:
                continue
            (xi, yi), (xj, yj) = origin[fi], origin[fj]
            x1, y1 = int(max(xi, xj)) + 10, int(max(yi, yj)) + 10
            x2, y2 = int(min(xi, xj) + tw) - 10, int(min(yi, yj) + th) - 10
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            # only a band around the middle of the overlap: that is where the stitch
            # switches from one photo to the other, so that is where a step would show
            if nb[1] != c:                                       # left-right neighbours
                m, half = (x1 + x2) / 2, max(8, (x2 - x1) * args.band / 2)
                x1, x2 = int(m - half), int(m + half)
            else:
                m, half = (y1 + y2) / 2, max(8, (y2 - y1) * args.band / 2)
                y1, y2 = int(m - half), int(m + half)
            a = imgs[fi][int(y1 - yi):int(y2 - yi), int(x1 - xi):int(x2 - xi)]
            b = imgs[fj][int(y1 - yj):int(y2 - yj), int(x1 - xj):int(x2 - xj)]
            h_, w_ = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
            a, b = a[:h_, :w_], b[:h_, :w_]
            ok = (a < 0.95) & (b < 0.95)
            if ok.sum() < 500:
                continue
            # CIE L*: a lightness difference of about 1 is just visible, 3 clearly
            out.append(float(np.median(lstar(a[ok]) - lstar(b[ok]))))
            pairs.append((abs(out[-1]), fi, fj, (x1, y1, x2, y2)))
    o = np.abs(np.array(out))
    if args.worst:
        pairs.sort(reverse=True)
        rows = []
        for m, fi, fj, (x1, y1, x2, y2) in pairs[:6]:
            ims = []
            for f in (fi, fj):
                ox, oy = origin[f]
                im = Image.open(os.path.join(d, f)).convert("RGB").resize((tw, th), Image.BOX)
                ims.append(im.crop((int(x1 - ox), int(y1 - oy), int(x2 - ox), int(y2 - oy))))
            w_, h_ = ims[0].size
            row = Image.new("RGB", (2 * w_ + 6, h_), "white")
            row.paste(ims[0], (0, 0)); row.paste(ims[1], (w_ + 6, 0))
            rows.append(row.resize((min(900, row.width), int(row.height * min(900, row.width) / row.width))))
            print(f"  {fi} / {fj}: delta L* {m:.1f}")
        sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height + 6 for r in rows)), "white")
        y = 0
        for r_ in rows:
            sheet.paste(r_, (0, y)); y += r_.height + 6
        sheet.save(args.worst)
    print(f"{d}: {len(o)} neighbouring pairs; lightness step at the seam (delta L*, 1 just "
          f"visible, 3 clear): median {np.median(o):.1f}, p90 {np.percentile(o, 90):.1f}, "
          f"max {o.max():.1f}; pairs above 2: {np.mean(o > 2):.0%}")


def cmd_colour(args):
    from skimage.color import rgb2lab
    d = args.dir
    man = json.load(open(os.path.join(d, "tiles.json")))
    ab = []
    for t in man["tiles"]:
        im = Image.open(os.path.join(d, t["file"])); im.draft("RGB", (1500, 1000))
        lab = rgb2lab(np.asarray(im.convert("RGB"), np.float32) / 255)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        sel = (L > 65) & (L < 97) & (np.hypot(a, b) < 12)          # white print, labels, bare bed
        if sel.sum() > 2000:
            ab.append((float(np.median(a[sel])), float(np.median(b[sel])), float(np.median(L[sel]))))
    ab = np.array(ab)
    print(f"{d}: {len(ab)} photos with white or grey surfaces")
    print(f"neutral surfaces: a* {np.median(ab[:, 0]):+.2f} (green-/red+), b* {np.median(ab[:, 1]):+.2f} "
          f"(blue-/yellow+), spread between photos a* {ab[:, 0].std():.2f}, b* {ab[:, 1].std():.2f}; "
          f"0 is neutral, about 2 is just visible")


def cmd_noise(args):
    d = args.dir
    man = json.load(open(os.path.join(d, "tiles.json")))
    sig = []
    for t in man["tiles"][::max(1, len(man["tiles"]) // 40)]:
        a = np.asarray(Image.open(os.path.join(d, t["file"])).convert("L"), np.float32)
        from scipy.ndimage import gaussian_filter
        hp = a - gaussian_filter(a, 1.5)
        B = 64
        by, bx = a.shape[0] // B, a.shape[1] // B
        v = a[:by * B, :bx * B].reshape(by, B, bx, B).std((1, 3))
        hb = hp[:by * B, :bx * B].reshape(by, B, bx, B).std((1, 3))
        flat = v <= np.percentile(v, 10)                            # the smoothest tenth
        sig.append(float(np.median(hb[flat])))
    print(f"{d}: noise (high-pass std in the smoothest tenth of each photo): median "
          f"{np.median(sig):.2f} grey levels over {len(sig)} photos")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sharp"); s.add_argument("dir")
    s.add_argument("--jobs", type=int, default=6)
    s.add_argument("--min-std", type=float, default=6.0, help="blocks flatter than this are skipped")
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    c.add_argument("--cell", type=float, default=1.0, help="mm (default 1)")
    c.add_argument("--map", help="write a red/green comparison map here")
    sm = sub.add_parser("seams"); sm.add_argument("dir")
    sm.add_argument("--band", type=float, default=0.2,
                    help="fraction of the overlap around its middle to compare (default 0.2)")
    sm.add_argument("--blur", type=float, default=6.0,
                    help="Gaussian blur in mosaic px before comparing (default 6)")
    sm.add_argument("--worst", help="save the worst pairs' overlap bands side by side here")
    for name in ("colour", "noise"):
        sub.add_parser(name).add_argument("dir")
    args = p.parse_args()
    {"sharp": cmd_sharp, "compare": cmd_compare, "seams": cmd_seams,
     "colour": cmd_colour, "noise": cmd_noise}[args.cmd](args)


if __name__ == "__main__":
    main()
