#!/usr/bin/env python3
"""Fit, and take out, the warp that every photo of a scan shares (lens distortion, camera tilt).

  frame_warp.py fit OFS_DIR [OFS_DIR ...] --out warp.json [--degree 3]
  frame_warp.py apply SRC_DIR DST_DIR --warp warp.json [--jobs 12]

Every photo comes through the same lens at the same tilt, so every photo is bent the same way:
a feature at u (px from the frame's centre) shows at u, but belongs at u + d(u). Stitching
places photos by shifts only, so where two photos overlap their offset changes across the
overlap by d(u_j) - d(u_i), and the seams step by that much. On the sample card d reaches
8-11 px at the frame's corners (2-3 px within the middle half of the frame, which is what a
photo gives the stitch) and explains half of how much patch offsets vary inside an overlap
(2.4 to 1.2 px rms on the front, 1.9 to 1.0 on the back). Warped and placed with
grid_stitch.py, the seams' slope halved, but seam points 25 px or more apart didn't change
(those are tall parts) and the stitches look the same: see the README's notes. openflexure
placed warped photos a few px off the board, so use grid_stitch.py on them.

fit: measures every overlap in patches as grid_stitch.py does, keeps the pairs whose patches
agree on one shift (the board; anchors_of), and fits d as a polynomial of degree 2..--degree
in u (x and y apart) to the patch offsets, each pair's mean taken out: o_k - mean =
(d(u_j,k) - d(u_i,k)) - mean. Least squares weighted by the correlation peak, patches more than
3 robust sd off left out (tall parts), four rounds. A constant or linear part of d can't be
seen this way (it only shifts and scales the whole mosaic) and is left out: the warp keeps
the frame's centre and its average scale. With several scans it fits each, prints how well
each fit does on the others' patches (the honest measure: a fit can only take out what the
camera shares), and writes one fit over all of them.

apply: writes every JPEG of SRC_DIR to DST_DIR resampled so that u + d(u) lands at u (bicubic,
same frame size, JPEG quality 95), and copies its JSON files. Run it on the finished photos
before ofs_prep.py, or on an ofs_prep.py folder before stitching.
"""
import argparse, glob, json, os, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SCALE = 3000.0                     # px: polynomial in u / SCALE


def monomials(u, degree):
    x, y = u[:, 0] / SCALE, u[:, 1] / SCALE
    return np.stack([x ** (k - j) * y ** j for k in range(2, degree + 1) for j in range(k + 1)], 1)


def displacement(coef, degree, u):
    """d(u) in px for points u (N, 2) relative to the frame's centre, from fitted coefficients."""
    M = monomials(u, degree)
    m = M.shape[1]
    c = np.asarray(coef)
    return np.stack([M @ c[:m], M @ c[m:]], 1)


def pair_patches(scan, radius=12.0, min_peak=0.1):
    """Per anchor pair: patch positions relative to both frames' centres, offsets, weights."""
    from grid_stitch import anchors_of
    C = np.array([scan.tw / 2, scan.th / 2])
    out = []
    anch = anchors_of(scan.cands, scan.full_support)
    for e, (i, j) in enumerate(scan.pairs):
        if not anch[e] or not scan.meas[e]:
            continue
        R = np.array(scan.meas[e])
        inl = (np.linalg.norm(R[:, 2:4] - scan.cands[e][0]["off"], axis=1) < radius) & (R[:, 4] >= min_peak)
        if inl.sum() >= 10:
            q = R[inl, :2]
            out.append((q - (scan.P0[i] + C), q - (scan.P0[j] + C), R[inl, 2:4], R[inl, 4]))
    return out


def design(patches, degree):
    """Rows of the demeaned problem: A @ coef ~ b (x rows, then y rows, per pair)."""
    A, b, w = [], [], []
    for ui, uj, o, wt in patches:
        D = monomials(uj, degree) - monomials(ui, degree)
        D = D - D.mean(0)
        z = np.zeros_like(D)
        A += [np.hstack([D, z]), np.hstack([z, D])]
        b += [o[:, 0] - o[:, 0].mean(), o[:, 1] - o[:, 1].mean()]
        w += [wt, wt]
    return np.vstack(A), np.concatenate(b), np.concatenate(w)


def solve(A, b, w, rounds=4):
    keep = np.ones(len(b), bool)
    for _ in range(rounds):
        sw = np.sqrt(w[keep])
        coef = np.linalg.lstsq(A[keep] * sw[:, None], b[keep] * sw, rcond=None)[0]
        r = b - A @ coef
        keep = np.abs(r) < 3 * 1.4826 * np.median(np.abs(r[keep]))
    return coef, keep


def rms(A, b, keep, coef=None):
    r = b if coef is None else b - A @ coef
    return float(np.sqrt(np.mean(r[keep] ** 2)))


def frame_grid(tw, th, n=(25, 17)):
    return np.stack(np.meshgrid(np.linspace(-tw / 2, tw / 2, n[0]), np.linspace(-th / 2, th / 2, n[1])),
                    -1).reshape(-1, 2)


def linear_part(coef, degree, tw, th):
    """The best affine fit of d over the frame: (3, 2), to subtract when applying."""
    g = frame_grid(tw, th)
    L = np.hstack([g, np.ones((len(g), 1))])
    return np.linalg.lstsq(L, displacement(coef, degree, g), rcond=None)[0]


def warp_size(coef, degree, tw, th):
    g = frame_grid(tw, th)
    lin = linear_part(coef, degree, tw, th)
    d = displacement(coef, degree, g) - np.hstack([g, np.ones((len(g), 1))]) @ lin
    return np.hypot(*d.T)


def cmd_fit(args):
    from grid_stitch import Scan
    data, names, size = {}, [], None
    for d in args.dirs:
        scan = Scan(d, jobs=args.jobs, log=lambda *_: None)
        size = (scan.tw, scan.th)
        name = os.path.basename(os.path.normpath(d))
        while name in data:
            name += "'"
        names.append(name)
        data[name] = design(pair_patches(scan), args.degree)
        print(f"{name}: {len(data[name][1]) // 2} patch offsets from {len(scan.pairs)} pairs", flush=True)
    fits = {}
    for n in names:
        A, b, w = data[n]
        fits[n], keep = solve(A, b, w)
        f = warp_size(fits[n], args.degree, *size)
        print(f"{n}: offsets inside an overlap vary {rms(A, b, keep):.2f} px rms, {rms(A, b, keep, fits[n]):.2f} "
              f"after its own fit; warp median {np.median(f):.1f} px, max {f.max():.1f} px over the frame")
    if len(names) > 1:
        for n in names:
            A, b, w = data[n]
            _, keep = solve(A, b, w)
            print(f"  on {n}: " + ", ".join(f"fit from {m} {rms(A, b, keep, fits[m]):.2f}" for m in names if m != n))
    A = np.vstack([data[n][0] for n in names])
    b = np.concatenate([data[n][1] for n in names])
    w = np.concatenate([data[n][2] for n in names])
    coef, keep = solve(A, b, w)
    f = warp_size(coef, args.degree, *size)
    if len(names) > 1:
        print(f"all together: {rms(A, b, keep):.2f} -> {rms(A, b, keep, coef):.2f} px rms; warp median "
              f"{np.median(f):.1f} px, max {f.max():.1f} px")
    out = dict(degree=args.degree, scale=SCALE, frame=list(size), coef=coef.tolist(),
               linear=linear_part(coef, args.degree, *size).tolist(), fitted_on=names,
               per_scan={n: fits[n].tolist() for n in names}, max_px=round(float(f.max()), 2))
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"-> {args.out}")


_MAPS = None


def _init(warp, size, step=8):
    """The remap tables, d evaluated every `step` px (it is a smooth polynomial) and resized up:
    on full-size grids the polynomial alone took ~3 GB per worker."""
    global _MAPS
    tw, th = size
    cw, ch = tw // step, th // step
    # cell centres as cv2.resize sees them, so the resize interpolates exactly between them
    xs = (np.arange(cw) + 0.5) * tw / cw - 0.5
    ys = (np.arange(ch) + 0.5) * th / ch - 0.5
    X, Y = np.meshgrid(xs - tw / 2, ys - th / 2)
    v = np.stack([X.ravel(), Y.ravel()], 1)
    lin = np.array(warp["linear"])
    d = displacement(warp["coef"], warp["degree"], v) - np.hstack([v, np.ones((len(v), 1))]) @ lin
    dx = cv2.resize(d[:, 0].reshape(ch, cw).astype(np.float32), (tw, th), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(d[:, 1].reshape(ch, cw).astype(np.float32), (tw, th), interpolation=cv2.INTER_CUBIC)
    gx, gy = np.meshgrid(np.arange(tw, dtype=np.float32), np.arange(th, dtype=np.float32))
    # output pixel v shows the input at v - d(v), so that the feature at u lands at u + d(u)
    _MAPS = (gx - dx, gy - dy)


def _one(job):
    src, dst = job
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    out = cv2.remap(img, _MAPS[0], _MAPS[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    cv2.imwrite(dst, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return dst


def cmd_apply(args):
    warp = json.load(open(args.warp))
    os.makedirs(args.dst, exist_ok=True)
    jpgs = sorted(f for f in glob.glob(os.path.join(args.src, "*.jpg"))
                  if not os.path.basename(f).startswith("mosaic"))
    size = Image.open(jpgs[0]).size
    if list(size) != list(warp["frame"]):
        sys.exit(f"photos are {size}, the warp was fitted on {warp['frame']}")
    t0 = time.time()
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(warp, size)) as ex:
        n = len(list(ex.map(_one, [(f, os.path.join(args.dst, os.path.basename(f))) for f in jpgs])))
    for f in glob.glob(os.path.join(args.src, "*.json")):
        shutil.copy2(f, args.dst)
    print(f"{n} photos warped (up to {warp.get('max_px', '?')} px) -> {args.dst} in {time.time() - t0:.0f} s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("dirs", nargs="+", help="ofs_prep.py folders (image_<x_um>_<y_um>.jpg + csm.json)")
    f.add_argument("--out", required=True)
    f.add_argument("--degree", type=int, default=3, help="highest power of u (2-4; default 3)")
    f.add_argument("--jobs", type=int, default=12)
    a = sub.add_parser("apply")
    a.add_argument("src"); a.add_argument("dst")
    a.add_argument("--warp", required=True)
    a.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    (cmd_fit if args.cmd == "fit" else cmd_apply)(args)


if __name__ == "__main__":
    main()
