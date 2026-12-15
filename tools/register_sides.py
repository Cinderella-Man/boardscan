#!/usr/bin/env python3
"""Outline both scanned sides of a board, and register the back onto the front.

  register_sides.py FRONT BACK FRONT_HOLES.json BACK_HOLES.json OUT.json
                    [--front-small F_1_8.jpg] [--back-small B_1_8.jpg] [--review DIR]

FRONT and BACK are the full-size squared scans (252.2 px per mm); the holes files come from
find_holes.py. The result maps "back side millimetres" (back picture px / 252.2) to
"board millimetres" (the front's), as a 2x3 matrix [[a, b, c], [d, e, f]]:
x_front = a x_back + b y_back + c, y_front = d x_back + e y_back + f. The back is
photographed from the other side, so the matrix mirrors x.

Outline. background.py's card_mask at 1/8 gives the board; an opening and a closing take
off dirt on the bed and fill small dents. Its contour, every 0.1 mm, is then moved to the
real edge at full size: along the normal, the colour distance to the bed (the median of the
profile's outer end) crosses half-way to the board's. Points with no clear board inside,
no smooth bed outside, a blurred edge or that stick out from their neighbours are dropped,
and the rest are simplified to a polygon (--eps-mm, 0.03 mm).

Registration. Round features on both sides (find_holes.py) are paired by mutual nearest
neighbours after a first guess (mirror, outline extents lined up), with a tolerance
tightening from 1.5 to 0.2 mm, and a mirrored similarity and an affine transform are fitted.
Holes found at the same registered place on both sides (within --tol-mm) are `seen: both`.
"""
import argparse, json, math, os, sys, time

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from background import card_mask  # noqa: E402
from find_holes import PX_PER_MM, Scan, lab_of  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------- outline
def smooth_card(card, f, open_mm=0.5, close_mm=0.6):
    """card_mask's board with dirt on the bed cut off and small dents filled: an opening
    removes things joined to the board by less than open_mm (a dark, out-of-focus speck on
    the bed was joined to the back's edge by a tuft of fibres), a closing fills dents narrower
    than close_mm (a connector's grey latch, which looks like bed, in a cut-out of the back's
    top edge). The edge is refined at full size afterwards, so the rounding this gives convex
    and concave corners doesn't matter."""
    def disk(mm):
        r = max(1, int(round(mm / 2 * PX_PER_MM / f)))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    card = cv2.morphologyEx(card, cv2.MORPH_OPEN, disk(open_mm))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(card, 8)
    card = (lab_ == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    return cv2.morphologyEx(card, cv2.MORPH_CLOSE, disk(close_mm))


def contour_points(card, f, step_mm=0.1):
    """Outer contour of the mask, resampled every step_mm, in full-size pixels, with unit
    normals pointing out of the board."""
    cs, _ = cv2.findContours(card, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    c = c * f + (f - 1) / 2                                # pixel centres at full size
    # smooth (the contour is a pixel staircase), then resample by arc length
    k = 5
    cc = np.vstack([c[-k:], c, c[:k]])
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    sm = np.stack([np.convolve(cc[:, i], ker, "valid") for i in range(2)], 1)
    seg = np.hypot(*np.diff(np.vstack([sm, sm[:1]]), axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    step = step_mm * PX_PER_MM
    t = np.arange(0, s[-1], step)
    closed = np.vstack([sm, sm[:1]])
    pts = np.stack([np.interp(t, s, closed[:, i]) for i in range(2)], 1)
    # tangent from neighbours 0.3 mm apart
    m = max(1, int(round(0.3 / step_mm)))
    tan = np.roll(pts, -m, 0) - np.roll(pts, m, 0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([tan[:, 1], -tan[:, 0]], 1)
    # cv2 gives the outer contour anticlockwise in image coordinates (y down) or clockwise;
    # point the normals away from the board's middle on average
    mid = pts.mean(0)
    if np.mean(np.sum((pts - mid) * nrm, 1)) < 0:
        nrm = -nrm
    return pts, nrm


def refine_edge(scan, pts, nrm, reach_mm=0.4, half_width_px=4, tile=2048):
    """Move each coarse edge point along its normal to where the bed begins, at full size.

    Along each normal, the colour distance (L*a*b*) to the bed is measured; the bed's colour
    is the median of the outer end of the profile, the board's the median of the inner end.
    The edge is the outermost place where the distance passes half-way between the two,
    found to a fraction of a pixel. Profiles are averaged over 2 * half_width_px + 1 lines
    along the edge. Points where the inner end is not clearly different from the bed, or
    the outer end doesn't look like bed (grey, smooth), come back as NaN.
    -> (refined points px, contrast, flags)"""
    reach = reach_mm * PX_PER_MM
    n = len(pts)
    out = np.full((n, 2), np.nan)
    contrast = np.zeros(n)
    width = np.full(n, np.nan)
    tex = np.full(n, np.nan)
    ts = np.arange(-reach, reach + 1)                      # along the normal, + = outward
    ws = np.arange(-half_width_px, half_width_px + 1)
    gx = (pts[:, 0] // tile).astype(int)
    gy = (pts[:, 1] // tile).astype(int)
    pad = int(reach) + 2 * half_width_px + 4
    for key in sorted(set(zip(gx, gy))):
        idx = np.flatnonzero((gx == key[0]) & (gy == key[1]))
        x0, y0 = key[0] * tile - pad, key[1] * tile - pad
        rgb = scan.crop(x0, y0, tile + 2 * pad, tile + 2 * pad)
        lab = lab_of(rgb)
        for i in idx:
            p, nv = pts[i], nrm[i]
            tv = np.array([-nv[1], nv[0]])
            X = p[0] - x0 + ts[None, :] * nv[0] + ws[:, None] * tv[0]
            Y = p[1] - y0 + ts[None, :] * nv[1] + ws[:, None] * tv[1]
            prof = cv2.remap(lab, X.astype(np.float32), Y.astype(np.float32),
                             cv2.INTER_LINEAR).mean(axis=0)      # (len(ts), 3)
            outer = prof[ts > reach * 0.6]
            inner = prof[ts < -reach * 0.4]
            bed = np.median(outer, axis=0)
            d = np.linalg.norm(prof - bed, axis=1)
            d_in = np.median(d[ts < -reach * 0.4])
            d_out_spread = np.percentile(np.linalg.norm(outer - bed, axis=1), 90)
            chroma_bed = math.hypot(bed[1], bed[2])
            contrast[i] = d_in
            if d_in < 15 or d_in < 3 * d_out_spread or bed[0] < 35 or chroma_bed > 18:
                continue
            half = d_in / 2
            # outermost crossing: walk in from the outside
            above = d > half
            j = len(ts) - 1
            while j > 0 and not above[j]:
                j -= 1
            if j <= 0 or j >= len(ts) - 1:
                continue
            frac = (d[j] - half) / (d[j] - d[j + 1] + 1e-9)
            t = ts[j] + frac
            # sharpness: how far apart the 25 % and 75 % levels are, walking in from the edge
            k75 = j
            while k75 > 0 and d[k75] < 0.75 * d_in:
                k75 -= 1
            k25 = j
            while k25 < len(ts) - 1 and d[k25] > 0.25 * d_in:
                k25 += 1
            width[i] = ts[k25] - ts[k75]
            # texture just outside the edge: the bed is out of focus and smooth; something
            # in focus there (a connector's latch, dirt on the board) is not bed
            o = (ts > t + 6) & (ts < t + 40)
            tex[i] = np.std(np.diff(prof[o, 0])) if o.sum() > 5 else 99
            out[i] = p + t * nv
    return out, contrast, width, tex


def clean_edge(pts, nrm, ref, width, tex, max_width_px=62, max_tex=1.8, win=7, max_dev_px=8):
    """Keep the refined edge points that are sharp, have smooth bed outside them, and agree
    with their neighbours along the edge (dust and fibres stick out). -> boolean mask."""
    t = np.sum((ref - pts) * nrm, 1)
    ok = np.isfinite(t) & (width < max_width_px) & (tex < max_tex)
    idx = np.flatnonzero(ok)
    tt = t[idx]
    n = len(tt)
    med = np.array([np.median(tt[np.arange(i - win // 2, i + win // 2 + 1) % n]) for i in range(n)])
    ok[idx[np.abs(tt - med) > max_dev_px]] = False
    return ok


def outline_side(scan, small, f, step_mm=0.1, eps_mm=0.02):
    """Board outline of one side at full size. -> dict with the dense refined edge points
    (px), the simplified polygon (px) and counts."""
    card = smooth_card(card_mask(small), f)
    pts, nrm = contour_points(card, f, step_mm)
    ref, contrast, width, tex = refine_edge(scan, pts, nrm)
    ok = clean_edge(pts, nrm, ref, width, tex)
    good = ref[ok]
    poly = cv2.approxPolyDP(good.astype(np.float32).reshape(-1, 1, 2), eps_mm * PX_PER_MM, True)
    return {"coarse": pts, "normals": nrm, "refined": ref, "ok": ok, "points": good,
            "polygon": poly[:, 0, :].astype(np.float64), "width": width, "tex": tex}


# ---------------------------------------------------------------- transform
def mirror_similarity(src, dst, w=None):
    """dst ~ s R (mirror x) src + t, weighted least squares (Umeyama). -> 2x3 matrix."""
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    S = src * [-1, 1]
    mu_s = (S * w[:, None]).sum(0) / w.sum()
    mu_d = (dst * w[:, None]).sum(0) / w.sum()
    A, B = S - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd((B * w[:, None]).T @ A)
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(sig) @ D) / ((A ** 2).sum(1) * w).sum()
    M = np.zeros((2, 3))
    M[:, :2] = s * R @ np.diag([-1, 1])
    M[:, 2] = mu_d - M[:, :2] @ (src * w[:, None]).sum(0) / w.sum()
    return M


def affine_fit(src, dst, w=None):
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    A = np.hstack([src, np.ones((len(src), 1))]) * np.sqrt(w)[:, None]
    X, *_ = np.linalg.lstsq(A, dst * np.sqrt(w)[:, None], rcond=None)
    return X.T


def apply(M, p):
    p = np.asarray(p, float)
    return p @ M[:, :2].T + M[:, 2]


def describe(M):
    """scale x, scale y, rotation (deg), shear (deg) of a 2x3 back->front matrix, taking the
    mirror out first."""
    L = M[:, :2] @ np.diag([-1, 1])
    sx, sy = np.hypot(*L[:, 0]), np.hypot(*L[:, 1])
    rot = math.degrees(math.atan2(L[1, 0], L[0, 0]))
    shear = math.degrees(math.asin(np.clip(L[:, 0] @ L[:, 1] / (sx * sy), -1, 1)))
    return sx, sy, rot, shear


def match(pf, pb, M, tol, kf=None, kb=None):
    """Mutual nearest neighbours between front points and mapped back points (mm) closer than
    tol (and of the same kind, if kinds are given). -> list of (i_front, j_back, distance)."""
    q = apply(M, pb)
    out = []
    if not len(pf) or not len(q):
        return out
    from scipy.spatial import cKDTree
    tf, tq = cKDTree(pf), cKDTree(q)
    d1, i1 = tq.query(pf)                 # for each front point, the nearest back point
    d2, j2 = tf.query(q)
    for j in range(len(q)):
        i = j2[j]
        if d2[j] < tol and i1[i] == j and (kf is None or kf[i] == kb[j]):
            out.append((i, j, d2[j]))
    return out


def fit_back_to_front(pf, pb, kf, kb, M0, tols=(1.5, 0.6, 0.3, 0.2)):
    """Match and fit, tightening the tolerance. -> (similarity, affine, pairs, log)."""
    M = M0
    log = []
    for tol in tols:
        pairs = match(pf, pb, M, tol, kf, kb)
        I = np.array([p[0] for p in pairs]); J = np.array([p[1] for p in pairs])
        M = mirror_similarity(pb[J], pf[I])
        r = np.hypot(*(apply(M, pb[J]) - pf[I]).T)
        log.append((tol, len(pairs), float(np.sqrt(np.mean(r ** 2)))))
    MA = affine_fit(pb[J], pf[I])
    return M, MA, pairs, log


# ---------------------------------------------------------------- pictures
def back_on_front(back, M, x0, y0, n, f=1):
    """The back, mirrored and mapped onto a square of the front: front pixels x0..x0+n,
    y0..y0+n at 1/f of full size. `back` is a Scan (f=1) or a 1/f copy (array)."""
    L = M[:, :2]
    t = M[:, 2] * PX_PER_MM / f
    Li = np.linalg.inv(L)
    corners = np.array([[x0, y0], [x0 + n, y0], [x0, y0 + n], [x0 + n, y0 + n]], float)
    cb = (corners - t) @ Li.T                       # back pixels (1/f) of the square's corners
    bx0, by0 = np.floor(cb.min(0)).astype(int) - 4
    bx1, by1 = np.ceil(cb.max(0)).astype(int) + 4
    if isinstance(back, np.ndarray):
        crop = np.zeros((by1 - by0, bx1 - bx0, 3), np.uint8)
        ys, xs = slice(max(0, by0), min(back.shape[0], by1)), slice(max(0, bx0), min(back.shape[1], bx1))
        crop[ys.start - by0:ys.stop - by0, xs.start - bx0:xs.stop - bx0] = back[ys, xs]
    else:
        crop = back.crop(bx0, by0, bx1 - bx0, by1 - by0)
    # front-square pixel (u, v) -> back-crop pixel
    A = np.zeros((2, 3))
    A[:, :2] = Li
    A[:, 2] = Li @ (np.array([x0, y0]) - t) - [bx0, by0]
    return cv2.warpAffine(crop, A, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def draw_overview(small, f, polygon_px, holes, path, width=2400):
    view = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    k = width / view.shape[1]
    view = cv2.resize(view, (width, round(view.shape[0] * k)), interpolation=cv2.INTER_AREA)
    s = k / f
    cv2.polylines(view, [np.round(polygon_px * s).astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
    col = {"mounting": (0, 0, 255), "th_pad": (0, 255, 255), "via": (255, 255, 0), "unknown": (255, 0, 255)}
    for h in holes:
        c = (int(h["x_mm"] * PX_PER_MM * s), int(h["y_mm"] * PX_PER_MM * s))
        r = max(2, int(h["outer_mm"] / 2 * PX_PER_MM * s))
        cv2.circle(view, c, r + 2, col[h["kind"]], 2 if h.get("seen") == "both" else 1, cv2.LINE_AA)
    cv2.imwrite(path, view, [cv2.IMWRITE_JPEG_QUALITY, 85])


def blend_spots(front, back, M, spots_mm, path, size_mm=3.0, tile=420):
    """For each spot (board mm): the front, the back mapped onto it, and the two blended,
    at full size (100 %), shrunk to `tile` px for the sheet."""
    rows = []
    n = int(size_mm * PX_PER_MM)
    for (x, y, name) in spots_mm:
        x0, y0 = int(x * PX_PER_MM - n / 2), int(y * PX_PER_MM - n / 2)
        a = front.crop(x0, y0, n, n)
        b = back_on_front(back, M, x0, y0, n)
        bl = (a.astype(np.float32) * 0.5 + b.astype(np.float32) * 0.5).astype(np.uint8)
        row = [cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), (tile, tile), interpolation=cv2.INTER_AREA)
               for im in (a, b, bl)]
        for im, lab in zip(row, ("front", "back mapped", "blend")):
            cv2.putText(im, f"{name} {lab}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        rows.append(np.hstack(row))
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("front", help="front scan, full size, squared (JPEG or tiled TIFF)")
    p.add_argument("back", help="back scan, full size, squared")
    p.add_argument("front_holes", help="find_holes.py output for the front")
    p.add_argument("back_holes", help="find_holes.py output for the back")
    p.add_argument("out", help="sides.json")
    p.add_argument("--front-small", help="1/8 copy of the front, if there is one")
    p.add_argument("--back-small", help="1/8 copy of the back")
    p.add_argument("--review", help="folder for the check pictures")
    p.add_argument("--eps-mm", type=float, default=0.03,
                   help="how far the outline polygon may leave the measured edge (0.03)")
    p.add_argument("--tol-mm", type=float, default=0.3,
                   help="a hole on one side and a mapped hole on the other closer than this are "
                        "the same hole (0.3)")
    args = p.parse_args()
    t0 = time.time()
    sides = {}
    for side, scan_path, small_path, holes_path in (
            ("front", args.front, args.front_small, args.front_holes),
            ("back", args.back, args.back_small, args.back_holes)):
        scan = Scan(scan_path)
        small = scan.reduced(8, small_path)
        o = outline_side(scan, small, 8, eps_mm=args.eps_mm)
        holes = json.load(open(holes_path))["holes"]
        sides[side] = dict(scan=scan, small=small, outline=o, holes=holes)
        print(f"{side}: outline {o['ok'].sum()} edge points, polygon {len(o['polygon'])} corners; "
              f"{len(holes)} holes; {time.time() - t0:.0f} s", flush=True)

    F, B = sides["front"], sides["back"]
    pf = np.array([[h["x_mm"], h["y_mm"]] for h in F["holes"]])
    pb = np.array([[h["x_mm"], h["y_mm"]] for h in B["holes"]])
    kf = [h["kind"] for h in F["holes"]]
    kb = [h["kind"] for h in B["holes"]]
    # start: mirror left-right, line up the outlines' extents
    of, ob = F["outline"]["points"] / PX_PER_MM, B["outline"]["points"] / PX_PER_MM
    M0 = np.array([[-1, 0, of[:, 0].min() + ob[:, 0].max()], [0, 1, of[:, 1].min() - ob[:, 1].min()]])
    MS, MA, pairs, log = fit_back_to_front(pf, pb, kf, kb, M0)
    I = np.array([p_[0] for p_ in pairs]); J = np.array([p_[1] for p_ in pairs])
    rs_ = np.hypot(*(apply(MS, pb[J]) - pf[I]).T)
    ra_ = np.hypot(*(apply(MA, pb[J]) - pf[I]).T)
    for tol, n, rms in log:
        print(f"  match within {tol} mm: {n} pairs, similarity rms {rms * 1000:.0f} µm")
    sx, sy, rot, sh = describe(MA)
    print(f"  affine: rms {np.sqrt(np.mean(ra_ ** 2)) * 1000:.0f} µm, scale x {sx:.5f} y {sy:.5f}, "
          f"turn {rot:+.4f}°, shear {sh:+.4f}°")
    M = MA

    # seen on both sides: any kind, mutual nearest within tol
    both = match(pf, pb, M, args.tol_mm)
    seen_f = {i: j for i, j, _ in both}
    seen_b = {j: i for i, j, _ in both}
    holes = []
    for i, h in enumerate(F["holes"]):
        h = dict(h, seen="both" if i in seen_f else "front", x_board_mm=h["x_mm"], y_board_mm=h["y_mm"])
        holes.append(h)
    qb = apply(M, pb)
    for j, h in enumerate(B["holes"]):
        h = dict(h, seen="both" if j in seen_b else "back",
                 x_board_mm=round(float(qb[j, 0]), 4), y_board_mm=round(float(qb[j, 1]), 4))
        if j in seen_b:
            h["pair_dist_mm"] = round(float(np.hypot(*(qb[j] - pf[seen_b[j]]))), 4)
        holes.append(h)
    sxs, sys_, rots, shs = describe(MS)
    out = {
        "side": "both", "image": {"front": os.path.basename(args.front), "back": os.path.basename(args.back)},
        "px_per_mm": PX_PER_MM,
        "back_to_front": {
            "matrix": np.round(M, 7).tolist(), "model": "affine",
            "rms_mm": round(float(np.sqrt(np.mean(ra_ ** 2))), 4), "max_mm": round(float(ra_.max()), 4),
            "points": int(len(pairs)),
            "scale_x": round(sx, 6), "scale_y": round(sy, 6), "turn_deg": round(rot, 5), "shear_deg": round(sh, 5),
            "similarity": {"matrix": np.round(MS, 7).tolist(), "rms_mm": round(float(np.sqrt(np.mean(rs_ ** 2))), 4),
                           "max_mm": round(float(rs_.max()), 4), "scale": round(sxs, 6), "turn_deg": round(rots, 5)},
            "pairs": [{"front": [round(float(pf[i, 0]), 4), round(float(pf[i, 1]), 4)],
                       "back": [round(float(pb[j, 0]), 4), round(float(pb[j, 1]), 4)], "kind": kf[i],
                       "res_affine_mm": round(float(a), 4), "res_similarity_mm": round(float(s), 4)}
                      for (i, j, _), a, s in zip(pairs, ra_, rs_)],
        },
        "outline_mm": {side: np.round(sides[side]["outline"]["polygon"] / PX_PER_MM, 4).tolist()
                       for side in ("front", "back")},
        "outline_back_on_board_mm": np.round(apply(M, B["outline"]["polygon"] / PX_PER_MM), 4).tolist(),
        "holes": holes,
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    nb = sum(h["seen"] == "both" for h in holes if h["side"] == "front")
    print(f"wrote {args.out}: {len(holes)} holes, {nb} seen on both sides; {time.time() - t0:.0f} s")

    if args.review:
        os.makedirs(args.review, exist_ok=True)
        for side in ("front", "back"):
            draw_overview(sides[side]["small"], 8, sides[side]["outline"]["polygon"],
                          [h for h in holes if h["side"] == side],
                          os.path.join(args.review, f"registration_{side}.jpg"))
        # the whole back mapped onto the front, blended, at 1/8
        sf = F["small"]
        bb = back_on_front(B["small"], M, 0, 0, max(sf.shape[:2]), f=8)[:sf.shape[0], :sf.shape[1]]
        bl = (sf.astype(np.float32) * 0.5 + bb.astype(np.float32) * 0.5).astype(np.uint8)
        w = 2400
        cv2.imwrite(os.path.join(args.review, "registration_blend_board.jpg"),
                    cv2.resize(cv2.cvtColor(bl, cv2.COLOR_RGB2BGR), (w, round(sf.shape[0] * w / sf.shape[1])),
                               interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
        spots = []
        for i, j, _ in pairs:
            spots.append((pf[i, 0], pf[i, 1], kf[i]))
        pick = sorted(spots, key=lambda s: (s[0] + 3 * s[1]))
        pick = [pick[k] for k in np.linspace(0, len(pick) - 1, min(6, len(pick))).astype(int)]
        blend_spots(F["scan"], B["scan"], M, pick, os.path.join(args.review, "registration_spots.jpg"))


if __name__ == "__main__":
    main()
