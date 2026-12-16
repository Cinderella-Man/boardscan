#!/usr/bin/env python3
"""Even out how sharp every photo of a scan is across its frame.

  field_eq.py measure OFS_DIR OUT.npz [--photos DIR] [--jobs 24]
  field_eq.py fit MEASURED.npz [MEASURED.npz ...] --out FIT.npz [--degree 4]
  field_eq.py apply SRC_DIR DST_DIR --fit FIT.npz [--gmax 2.5] [--jobs 12]

A lens is sharpest in the middle of its frame. On the sample card (EF-S 18-55 mm on extension
tubes, about 1:1, f/8) detail at the corners of the part of each photo that the stitch uses,
1,500 x 1,000 px from the centre, keeps only about 0.6 of its contrast at 0.2 cycles/px, and the
loss depends on direction: detail varying along the radius loses much more than detail varying
around it (astigmatism). Stitched, the scan goes sharp and soft again in a grid. The loss is
the lens's, not the board's, so it can be measured on the scan itself and taken out of every
photo before stitching.

measure: every 256 px block that two neighbouring photos share (OFS_DIR's placement) shows the
same board in two places of the frame. The ratio of the two views' power spectra (Hann window,
green, the noise floor at 0.47-0.62 cycles/px subtracted) says how much more detail one view
keeps than the other, per frequency (22 bins, 0.03-0.36 cycles/px) and orientation of the
frequency (0, 45, 90, 135 degrees). A power spectrum doesn't care about shifts, so placement
error and parallax on raised parts don't spoil it. --photos measures another set of photos with
the same names and frames (a corrected one, to check it). About 95,000 blocks on the sample card.

fit: the amplitude of detail relative to the frame's centre, log A(u, f, theta), as a 2D
polynomial (no constant) in the position u in the frame, for every frequency bin and
orientation; robust least squares on the pair differences, with one constant for overall tone.
On the sample card a fit from one side explains the other: the spread of the log amplitude
ratio at 0.22 cycles/px fell from 0.47 to 0.12 on the back with the front's fit (0.11 with its
own), and from 0.51 to 0.19 on the front with the back's (0.18).

apply: every photo is cut into 512 px tiles every 256 px (periodic Hann weights, which add up
to one; 64 px margin), each tile filtered in the Fourier domain and added back. The gain for
the tile's place in the frame is g = 1 / A, kept between 1 (never blurs) and --gmax, and tapered
to 1 below 0.012 cycles/px (tone; the seam blend handles it) and towards 0.45 cycles/px, where
f/15 effective stops passing detail. A plain 1 / A lifts the noise too, so flat surfaces got
grainier towards the frame's edges (30 % more at the cell corners): per tile, orientation and
frequency bin the gain is limited by how far the tile's power P stands above the noise power N,
h^2 = ((P - N) g^2 + N) / P with N at most P, so detail is lifted fully and noise isn't (the
output has what the frame's centre would have shown). N is the 1st percentile of tile power
near the centres of 56 photos: truly flat tiles are 1-2 % of them on a busy board, and the 5th
percentile was already texture. Same gain on R, G and B; JPEG values. --plain: g everywhere.
On the sample card, in the stitched scan, detail 1,400-1,800 px from its photo's centre went
from 0.77 to 1.00 of the centre's on the front and from 0.80 to 1.03 on the back; grain on the
flattest surfaces stayed within 5 %. About 7 s per photo per process.

Stitch as before and compose from the corrected photos with heightseams.py --photos, so that
every decision (photo choice, a big part's shift) is still made on the originals.
"""
import argparse, glob, json, os, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

try:
    import scipy.fft as _fft                                     # about 4x faster than numpy.fft here
except ImportError:
    import numpy.fft as _fft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SC = 3000.0                        # px: polynomial in u / SC
F_LO, F_HI, NB = 0.03, 0.36, 22    # frequency bins, cycles/px
FLOOR = (0.47, 0.62)               # only noise out here
F_TAPER_LO = (0.012, 0.037)
F_TOP = 0.45
B = 256                            # measuring block
T, STEP, PAD = 512, 256, 64        # correcting tile


# ---- measure ----

def _block_geometry():
    win = np.outer(np.hanning(B), np.hanning(B)).astype(np.float32)
    fy = np.fft.fftfreq(B)[:, None]
    fx = np.fft.rfftfreq(B)[None, :]
    f = np.hypot(fx, fy) + 0 * fy
    ang = np.degrees(np.arctan2(fy, fx + 0 * fy)) % 180.0       # 0 = horizontal frequency
    edges = np.linspace(F_LO, F_HI, NB + 1)
    rb = np.digitize(f, edges) - 1
    rb[(f < F_LO) | (f >= F_HI)] = -1
    sectors = [np.ones_like(f, bool)]
    for c in (0, 45, 90, 135):
        sectors.append(np.abs((ang - c + 90) % 180 - 90) <= 22.5)
    floor = (f >= FLOOR[0]) & (f < FLOOR[1])
    return win, rb, sectors, floor, 0.5 * (edges[1:] + edges[:-1])


_BG = {}


def _spectra(block, geo):
    """Binned power, all orientations then the four sectors (5, NB), and the noise floor."""
    win, rb, sectors, floor, _ = geo
    P = np.abs(np.fft.rfft2((block - block.mean()) * win)) ** 2
    out = np.zeros((len(sectors), NB))
    for s, m in enumerate(sectors):
        k = (rb >= 0) & m
        out[s] = np.bincount(rb[k], weights=P[k], minlength=NB) / np.maximum(np.bincount(rb[k], minlength=NB), 1)
    return out, float(np.median(P[floor]))


def _measure_pair(job):
    import cv2
    pa, pb, tla, tlb, tw, th = job
    geo = _BG.setdefault("geo", _block_geometry())
    A = cv2.imread(pa, cv2.IMREAD_COLOR)[..., 1].astype(np.float32)
    Bm = cv2.imread(pb, cv2.IMREAD_COLOR)[..., 1].astype(np.float32)
    m = 48
    x0, y0 = max(tla[0], tlb[0]) + m, max(tla[1], tlb[1]) + m
    x1, y1 = min(tla[0], tlb[0]) + tw - m, min(tla[1], tlb[1]) + th - m
    rows = []
    for y in range(y0, y1 - B + 1, B):
        for x in range(x0, x1 - B + 1, B):
            ax, ay, bx, by = x - tla[0], y - tla[1], x - tlb[0], y - tlb[1]
            ba, bb = A[ay:ay + B, ax:ax + B], Bm[by:by + B, bx:bx + B]
            Sa, fa = _spectra(ba, geo)
            Sb, fb = _spectra(bb, geo)
            tex = float(np.sqrt(min(Sa[0, 2:10].mean(), Sb[0, 2:10].mean())))
            rows.append((ax + B / 2 - tw / 2, ay + B / 2 - th / 2, bx + B / 2 - tw / 2, by + B / 2 - th / 2,
                         tex, fa, fb, float(ba.mean()), float(bb.mean()), *Sa.ravel(), *Sb.ravel()))
    return rows


def cmd_measure(args):
    from heightseams import Tiles
    t = Tiles(args.ofs)
    src = args.photos or args.ofs
    jobs, pairs = [], []
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            dx, dy = np.abs(t.TL[j] - t.TL[i])
            if max(0, t.tw - dx) * max(0, t.th - dy) >= 0.2 * t.tw * t.th:
                pairs.append((i, j))
                jobs.append((os.path.join(src, t.names[i]), os.path.join(src, t.names[j]), t.TL[i], t.TL[j], t.tw, t.th))
    t0 = time.time()
    with ProcessPoolExecutor(args.jobs) as ex:
        res = list(ex.map(_measure_pair, jobs, chunksize=2))
    pid = np.concatenate([[k] * len(r) for k, r in enumerate(res)])
    R = np.array([row for r in res for row in r], np.float64)
    np.savez_compressed(args.out, ua=R[:, 0:2], ub=R[:, 2:4], tex=R[:, 4], floor=R[:, 5:7], mean=R[:, 7:9],
                        Sa=R[:, 9:9 + 5 * NB].reshape(-1, 5, NB).astype(np.float32),
                        Sb=R[:, 9 + 5 * NB:9 + 10 * NB].reshape(-1, 5, NB).astype(np.float32),
                        fc=_block_geometry()[4], pair=pid, pairs=np.array(pairs), names=np.array(t.names),
                        frame=np.array([t.tw, t.th]))
    print(f"{len(pairs)} pairs, {len(R)} blocks -> {args.out} in {time.time() - t0:.0f} s")


# ---- fit ----

def mono(u, deg):
    x, y = u[:, 0] / SC, u[:, 1] / SC
    return np.stack([x ** (k - j) * y ** j for k in range(1, deg + 1) for j in range(k + 1)], 1)


def solve(D, y, rounds=4):
    keep = np.ones(len(y), bool)
    for _ in range(rounds):
        c = np.linalg.lstsq(D[keep], y[keep], rcond=None)[0]
        r = y - D @ c
        keep = np.abs(r - np.median(r[keep])) < 3 * 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
    return c, keep


def gains(fit, u, gmax=None):
    """1 / A at positions u (N, 2) relative to the frame's centre: (N, 4 orientations, NB)."""
    logA = np.einsum("nm,skm->nsk", mono(np.asarray(u, float), int(fit["degree"])), np.asarray(fit["coef"]))
    g = np.exp(-logA)
    return np.clip(g, 1.0, gmax) if gmax else g


def cmd_fit(args):
    Ds, Ys, Ms = [], [], []
    for path in args.measured:
        z = np.load(path)
        fl = z["floor"]
        Sa = z["Sa"].astype(float) - fl[:, 0, None, None]
        Sb = z["Sb"].astype(float) - fl[:, 1, None, None]
        ok = (Sa > 4 * fl[:, 0, None, None]) & (Sb > 4 * fl[:, 1, None, None])
        ok &= (z["tex"] > np.percentile(z["tex"], 30))[:, None, None]
        Ds.append(mono(z["ub"], args.degree) - mono(z["ua"], args.degree))
        Ys.append(0.5 * np.log(np.clip(Sb, 1e-3, None) / np.clip(Sa, 1e-3, None)))
        Ms.append(ok)
        fc = z["fc"]
    D, Y, M = np.vstack(Ds), np.concatenate(Ys), np.concatenate(Ms)
    coef = np.zeros((4, len(fc), D.shape[1]))
    for s in range(4):
        for k in range(len(fc)):
            m = M[:, s + 1, k]
            c, _ = solve(np.hstack([D[m], np.ones((m.sum(), 1))]), Y[m, s + 1, k])
            coef[s, k] = c[:-1]
    np.savez(args.out, coef=coef, fc=fc, degree=args.degree,
             fitted_on=np.array([os.path.basename(p) for p in args.measured]))
    g = gains(dict(coef=coef, fc=fc, degree=args.degree), np.array([[1500.0, 1000.0], [3000.0, 0.0], [0.0, 2000.0]]))
    print(f"-> {args.out}; gain at {fc[8]:.3f} cycles/px (0/45/90/135 degrees): cell corner {g[0, :, 8].round(2)}, "
          f"x edge {g[1, :, 8].round(2)}, y edge {g[2, :, 8].round(2)}")


# ---- apply ----

def geometry(fc, n):
    """Per frequency sample of an n x n tile's rfft2: how per-(orientation, bin) gains spread over
    the plane, the tapers, and which (orientation, bin) the sample's power counts towards."""
    nb = len(fc)
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    f = np.hypot(fx, fy)
    th = np.degrees(np.arctan2(fy + 0 * fx, fx + 0 * fy)) % 180.0
    pos = th / 45.0
    i0 = np.floor(pos).astype(int) % 4
    i1 = (i0 + 1) % 4
    w1 = (pos - np.floor(pos)).astype(np.float32)
    fcl = np.clip(f, fc[0], fc[-1])
    kb = np.clip(np.searchsorted(fc, fcl) - 1, 0, nb - 2)
    a = ((fcl - fc[kb]) / (fc[kb + 1] - fc[kb])).astype(np.float32)
    lo = np.clip((f - F_TAPER_LO[0]) / (F_TAPER_LO[1] - F_TAPER_LO[0]), 0, 1)
    hi = np.clip((F_TOP - f) / (F_TOP - fc[-1]), 0, 1)
    t = np.minimum(lo * lo * (3 - 2 * lo), hi * hi * (3 - 2 * hi)).astype(np.float32)
    edges = np.linspace(F_LO, F_HI, NB + 1)
    rb = np.digitize(f, edges) - 1
    ok = (f >= F_LO) & (f < F_HI)
    sec = np.round(th / 45.0).astype(int) % 4
    idx = np.where(ok, sec * nb + np.clip(rb, 0, nb - 1), -1).ravel()
    cnt = np.bincount(idx[idx >= 0], minlength=4 * nb).astype(np.float64)
    han = np.hanning(n).astype(np.float32)
    gi = np.stack([i0 * nb + kb, i0 * nb + kb + 1, i1 * nb + kb, i1 * nb + kb + 1])
    gw = np.stack([(1 - w1) * (1 - a), (1 - w1) * a, w1 * (1 - a), w1 * a]).astype(np.float32)
    return dict(gi=gi, gw=gw, t=t, idx=idx, cnt=np.maximum(cnt, 1), win=np.outer(han, han), nb=nb)


def plane(h, geo):
    """Gains h (4 orientations, nb bins) -> the (n, n // 2 + 1) filter."""
    hf = np.asarray(h, np.float32).ravel()
    gi, gw = geo["gi"], geo["gw"]
    G = hf[gi[0]] * gw[0] + hf[gi[1]] * gw[1] + hf[gi[2]] * gw[2] + hf[gi[3]] * gw[3]
    return 1 + (G - 1) * geo["t"]


def tile_power(g, geo):
    """Hann-windowed power of a grey tile, averaged per (orientation, bin): (4, nb)."""
    P = np.abs(_fft.rfft2((g - g.mean()) * geo["win"])) ** 2
    k = geo["idx"] >= 0
    s = np.bincount(geo["idx"][k], weights=P.ravel()[k], minlength=4 * geo["nb"])
    return (s / geo["cnt"]).reshape(4, geo["nb"])


_FIT = None


def _init(fitpath, gmax, noise, plain):
    global _FIT
    z = np.load(fitpath)
    fit = dict(coef=z["coef"], fc=z["fc"], degree=int(z["degree"]))
    _FIT = (fit, gmax, None if noise is None else np.asarray(noise), plain, geometry(fit["fc"], T + 2 * PAD), {})


def equalise(img):
    """img (H, W, 3) -> evened out, (H, W, 3) float32."""
    fit, gmax, N, plain, geo, cache = _FIT
    H, W = img.shape[:2]
    n = T + 2 * PAD
    P = np.pad(img, ((T + PAD, T + PAD), (T + PAD, T + PAD), (0, 0)), mode="reflect")
    out = np.zeros((H + 2 * T, W + 2 * T, 3), np.float32)
    han = np.hanning(T + 1)[:-1].astype(np.float32)             # periodic: adds up to 1 at step T / 2
    win = np.outer(han, han)[..., None]
    for ty in range(-STEP, H, STEP):
        for tx in range(-STEP, W, STEP):
            if (tx, ty) not in cache:
                cache[(tx, ty)] = gains(fit, np.array([(tx + T / 2 - W / 2, ty + T / 2 - H / 2)]), gmax)[0]
            g = cache[(tx, ty)]
            y0, x0 = ty + T, tx + T                              # the tile's corner in out; P is PAD further
            reg = P[y0:y0 + n, x0:x0 + n].astype(np.float32)
            if plain or N is None:
                h = g
            else:
                Pt = np.maximum(tile_power(reg[..., 1], geo), 1e-6)
                Ne = np.minimum(N, Pt)                           # below the floor it is all noise: gain 1
                h = np.clip(np.sqrt(((Pt - Ne) * g ** 2 + Ne) / Pt), 1.0, g)
            F = _fft.rfft2(reg, axes=(0, 1))
            y = _fft.irfft2(F * plane(h, geo)[..., None], s=(n, n), axes=(0, 1))[PAD:PAD + T, PAD:PAD + T]
            out[y0:y0 + T, x0:x0 + T] += y * win
    return out[T:T + H, T:T + W]


def noise_floor(jpgs, fitpath, k=56, r_max=1000.0, pct=1.0):
    """Noise power per bin: a low percentile of the power of tiles near the frames' centres of k
    photos (orientations averaged)."""
    import cv2
    n = T + 2 * PAD
    geo = geometry(np.load(fitpath)["fc"], n)
    rows = []
    for f in jpgs[:: max(1, len(jpgs) // k)][:k]:
        g = cv2.imread(f, cv2.IMREAD_COLOR)[..., 1].astype(np.float32)
        H, W = g.shape
        for y in range(0, H - n + 1, n // 2):
            for x in range(0, W - n + 1, n // 2):
                if np.hypot(x + n / 2 - W / 2, y + n / 2 - H / 2) < r_max:
                    rows.append(tile_power(g[y:y + n, x:x + n], geo).mean(0))
    return np.percentile(np.array(rows), pct, axis=0)


def _apply_one(job):
    import cv2
    src, dst = job
    out = equalise(cv2.imread(src, cv2.IMREAD_COLOR))           # 8-bit until each tile: half the memory
    cv2.imwrite(dst, np.clip(out + 0.5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return dst


def cmd_apply(args):
    os.makedirs(args.dst, exist_ok=True)
    jpgs = sorted(f for f in glob.glob(os.path.join(args.src, "*.jpg")) if not os.path.basename(f).startswith("mosaic"))
    noise = None if args.plain else noise_floor(jpgs, args.fit, k=args.noise_photos, pct=args.noise_pct)
    if noise is not None:
        json.dump(dict(noise=noise.tolist()), open(os.path.join(args.dst, "field_eq_noise.json"), "w"))
        print("noise floor per bin:", " ".join(f"{v:.3g}" for v in noise[::3]), flush=True)
    if args.only:
        jpgs = jpgs[:args.only]
    t0 = time.time()
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args.fit, args.gmax, noise, args.plain)) as ex:
        n = len(list(ex.map(_apply_one, [(f, os.path.join(args.dst, os.path.basename(f))) for f in jpgs])))
    for f in glob.glob(os.path.join(args.src, "*.json")):
        shutil.copy2(f, args.dst)
    cfg = os.path.join(args.src, "out", "OFMTileConfiguration.txt")
    if os.path.exists(cfg) and not os.path.exists(os.path.join(args.dst, "out")):
        os.makedirs(os.path.join(args.dst, "out"))
        shutil.copy2(cfg, os.path.join(args.dst, "out"))
    print(f"{n} photos evened out -> {args.dst} in {time.time() - t0:.0f} s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("ofs", help="openflexure folder: photos + out/OFMTileConfiguration.txt")
    m.add_argument("out")
    m.add_argument("--photos", help="measure these photos instead (same names and frames)")
    m.add_argument("--jobs", type=int, default=24)
    f = sub.add_parser("fit")
    f.add_argument("measured", nargs="+")
    f.add_argument("--out", required=True)
    f.add_argument("--degree", type=int, default=4)
    a = sub.add_parser("apply")
    a.add_argument("src"); a.add_argument("dst")
    a.add_argument("--fit", required=True)
    a.add_argument("--gmax", type=float, default=2.5)
    a.add_argument("--jobs", type=int, default=12, help="about 0.6 GB each")
    a.add_argument("--only", type=int, help="only the first N photos (trying out)")
    a.add_argument("--plain", action="store_true", help="the full gain everywhere, noise included")
    a.add_argument("--noise-pct", type=float, default=1.0, help="percentile of tile power taken as noise (default 1)")
    a.add_argument("--noise-photos", type=int, default=56, help="photos sampled for the noise floor (default 56)")
    args = p.parse_args()
    {"measure": cmd_measure, "fit": cmd_fit, "apply": cmd_apply}[args.cmd](args)


if __name__ == "__main__":
    main()
