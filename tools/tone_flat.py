#!/usr/bin/env python3
"""Even out the brightness of a scan's photos, so the seams between them don't show.

  tone_flat.py fit   SCAN_DIR [--holdout]    writes SCAN_DIR/tone_flat.json; needs mosaic.json
  tone_flat.py apply SCAN_DIR OUT_DIR

Each photo is darker in places (lens vignetting, the lens shading the board under the lamp),
and vignette.py divides that out with one factor per spot of the frame. On JPEGs that leaves
steps at the seams, because the camera's tone curve is not a plain gamma: the same factor
under-corrects dark surfaces and over-corrects bright ones (on the sample card -6.5 and +5.2
CIE L* at the seams, with mid-tones right).

This fits a correction that depends on both the spot in the frame and the pixel's own value:

  corrected = raw + sum_k sum_m c[k, m] * phi_k(u, v) * psi_m(raw / 255)

per colour channel, in JPEG code values. phi is a 2-D polynomial of the frame position
without a constant term (the frame centre is the reference), psi = 1, L, L^2, ... of the
pixel's value. A board point seen by two photos must come out the same in both, which is
linear in c, so it is fitted by least squares over all overlaps, with outliers (misplacement,
glints, tall parts seen from two angles) dropped.

On the sample card the median lightness step at the seams went from 1.6 (vignette.py) to 0.37
CIE dL* (1 is just visible), and seams with a step above 2 from 46 % to 3 %, scored on the seam
lines with the fit made without them (--holdout). The colours shift slightly with it, so run
wb.py afterwards.
"""
import argparse, json, os
from multiprocessing import Pool
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

DEG, TONES = 3, 4                # spatial polynomial degree, number of tone terms


def phi(u, v):
    return np.stack([u ** i * v ** j for i in range(DEG + 1) for j in range(DEG + 1)
                     if 0 < i + j <= DEG], -1)


def psi(L):
    return np.stack([L ** m for m in range(TONES)], -1)


def design(u, v, L):
    p, q = phi(u, v), psi(L)
    return (p[..., :, None] * q[..., None, :]).reshape(*u.shape, -1)


def load_scan(d):
    mj = json.load(open(os.path.join(d, "mosaic.json")))
    s = mj["scale"]
    W, H = Image.open(os.path.join(d, mj["tiles"][0]["file"])).size
    tw, th = round(W / s), round(H / s)
    origin = {t["file"]: (t["centre_px"][0] - tw / 2, t["centre_px"][1] - th / 2) for t in mj["tiles"]}
    index = {(t["row"], t["col"]): t["file"] for t in mj["tiles"]}
    return tw, th, origin, index


def pairs(d, band_out):
    """Samples (u, v, value) for both photos of every overlap; band_out: skip (True) or
    keep only (False) the middle fifth of the overlap, where the seam is."""
    tw, th, origin, index = load_scan(d)
    imgs = {f: gaussian_filter(np.asarray(Image.open(os.path.join(d, f)).convert("RGB")
                                          .resize((tw, th), Image.BOX), np.float32), (2, 2, 0))
            for f in origin}
    out = []
    for (r, c), fi in index.items():
        for kind, nb in (("lr", (r, c + 1)), ("ud", (r + 1, c))):
            fj = index.get(nb)
            if fj is None:
                continue
            (xi, yi), (xj, yj) = origin[fi], origin[fj]
            x1, y1 = max(xi, xj) + 8, max(yi, yj) + 8
            x2, y2 = min(xi, xj) + tw - 8, min(yi, yj) + th - 8
            if x2 - x1 < 30 or y2 - y1 < 30:
                continue
            mx, my = np.meshgrid(np.arange(x1, x2, 4), np.arange(y1, y2, 4))
            if kind == "lr":
                mid, half = (x1 + x2) / 2, (x2 - x1) / 10
                inband = np.abs(mx - mid) < half
            else:
                mid, half = (y1 + y2) / 2, (y2 - y1) / 10
                inband = np.abs(my - mid) < half
            sel = ~inband if band_out is True else (inband if band_out is False else np.ones_like(inband))
            mx, my = mx[sel], my[sel]
            ia = (np.round(my - yi).astype(int), np.round(mx - xi).astype(int))
            ib = (np.round(my - yj).astype(int), np.round(mx - xj).astype(int))
            a, b = imgs[fi][ia], imgs[fj][ib]
            ua, va = (ia[1] - tw / 2) / (tw / 2), (ia[0] - th / 2) / (th / 2)
            ub, vb = (ib[1] - tw / 2) / (tw / 2), (ib[0] - th / 2) / (th / 2)
            ok = (a.max(1) < 250) & (b.max(1) < 250)
            out.append((kind, ua[ok], va[ok], a[ok], ub[ok], vb[ok], b[ok]))
    return out


def fit(d, holdout):
    data = pairs(d, band_out=True if holdout else None)
    coefs = []
    for ch in range(3):
        A = np.concatenate([design(ua, va, a[:, ch] / 255) - design(ub, vb, b[:, ch] / 255)
                            for _, ua, va, a, ub, vb, b in data])
        y = np.concatenate([b[:, ch] - a[:, ch] for _, ua, va, a, ub, vb, b in data])
        keep = np.ones(len(y), bool)
        for _ in range(4):
            c, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
            res = y - A @ c
            sig = 1.4826 * np.median(np.abs(res[keep]))
            keep = np.abs(res) < 3 * sig
        coefs.append(c.tolist())
        print(f"channel {'RGB'[ch]}: {len(y)} samples, kept {keep.mean():.0%}, residual {sig:.2f} code values")
    json.dump({"deg": DEG, "tones": TONES, "coef": coefs}, open(os.path.join(d, "tone_flat.json"), "w"))
    return coefs


def correct(img, coefs):
    h, w, _ = img.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = (u - w / 2) / (w / 2), (v - h / 2) / (h / 2)
    P = phi(u, v)                                           # h, w, K
    out = np.empty_like(img)
    for ch in range(3):
        c = np.array(coefs[ch], np.float32).reshape(P.shape[-1], TONES)
        Q = psi(img[..., ch] / 255)                         # h, w, M
        out[..., ch] = img[..., ch] + np.einsum("hwk,km,hwm->hw", P, c, Q)
    return np.clip(out, 0, 255)


def evaluate(d, coefs, label):
    """delta L* at the seam band, split by brightness, before (raw) and after."""
    def lstar(x):
        y = np.clip((x / 255) ** 2.2, 0, 1)
        return np.where(y > 0.008856, 116 * np.cbrt(y) - 16, 903.3 * y)
    data = pairs(d, band_out=False)
    res = {"dark": [], "mid": [], "bright": [], "all": []}
    for kind, ua, va, a, ub, vb, b in data:
        if coefs is not None:
            a = np.stack([a[:, ch] + (design(ua, va, a[:, ch] / 255) @ np.array(coefs[ch])) for ch in range(3)], 1)
            b = np.stack([b[:, ch] + (design(ub, vb, b[:, ch] / 255) @ np.array(coefs[ch])) for ch in range(3)], 1)
        ga, gb = a.mean(1), b.mean(1)
        La, Lb = lstar(ga), lstar(gb)
        Lm = (La + Lb) / 2
        if len(La) < 30:
            continue
        res["all"].append(abs(float(np.median(La - Lb))))
        for name, sel in (("dark", Lm < 35), ("mid", (Lm >= 35) & (Lm < 65)), ("bright", Lm >= 65)):
            if sel.sum() > 20:
                res[name].append(float(np.median(La[sel] - Lb[sel])))
    allv = np.array(res["all"])
    print(f"{label}: seam step |delta L*| median {np.median(allv):.2f}, p90 {np.percentile(allv, 90):.2f}, "
          f"above 2: {np.mean(allv > 2):.0%}; signed by tone: dark {np.median(res['dark']):+.2f}, "
          f"mid {np.median(res['mid']):+.2f}, bright {np.median(res['bright']):+.2f}")


def _apply_one(args):
    global DEG, TONES
    src, dst, coefs, DEG, TONES = args
    img = np.asarray(Image.open(src).convert("RGB"), np.float32)
    Image.fromarray((correct(img, coefs) + 0.5).astype(np.uint8)).save(dst, quality=95)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("dir")
    f.add_argument("--holdout", action="store_true",
                   help="fit without the seam lines and score on them (an honest check)")
    f.add_argument("--degree", type=int, default=3, help="polynomial degree over the frame (default 3)")
    f.add_argument("--tones", type=int, default=4, help="tone terms 1, L, L^2, ... (default 4)")
    a = sub.add_parser("apply"); a.add_argument("dir"); a.add_argument("out"); a.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    if args.cmd == "fit":
        global DEG, TONES
        DEG, TONES = args.degree, args.tones
        evaluate(args.dir, None, "before")
        coefs = fit(args.dir, args.holdout)
        evaluate(args.dir, coefs, "after (scored on the seam band" + (", fitted without it)" if args.holdout else ")"))
    else:
        tj = json.load(open(os.path.join(args.dir, "tone_flat.json")))
        DEG, TONES = tj["deg"], tj["tones"]
        coefs = tj["coef"]
        man = json.load(open(os.path.join(args.dir, "tiles.json")))
        os.makedirs(args.out, exist_ok=True)
        names = [t["file"] for t in man["tiles"] if os.path.exists(os.path.join(args.dir, t["file"]))]
        with Pool(args.jobs) as pool:
            pool.map(_apply_one, [(os.path.join(args.dir, n), os.path.join(args.out, n), coefs, DEG, TONES) for n in names])
        man["tiles"] = [{k: v for k, v in t.items() if k != "stack"} for t in man["tiles"] if t["file"] in names]
        json.dump(man, open(os.path.join(args.out, "tiles.json"), "w"), indent=1)
        if os.path.exists(os.path.join(args.dir, "mosaic.json")):
            import shutil
            shutil.copy(os.path.join(args.dir, "mosaic.json"), args.out)
        print(f"{len(names)} tiles -> {args.out}")


if __name__ == "__main__":
    main()
