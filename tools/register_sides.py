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
    rim = np.full(n, np.nan)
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
        hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
        yellow = (np.hypot(lab[..., 1], lab[..., 2]) * ((hue > 55) & (hue < 110))).astype(np.float32)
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
            # the laminate: a board's cut edge shows a thin yellowish rim just inside it
            ti = np.arange(-45, 2)
            Xi = (p[0] - x0 + (t + ti) * nv[0]).astype(np.float32)
            Yi = (p[1] - y0 + (t + ti) * nv[1]).astype(np.float32)
            rim[i] = np.percentile(cv2.remap(yellow, Xi[None], Yi[None], cv2.INTER_LINEAR)[0], 90)
            out[i] = p + t * nv
    return out, contrast, width, tex, rim


def clean_edge(pts, nrm, ref, width, tex, rim, max_width_px=62, max_tex=1.8, min_rim=8.0,
               win=7, max_dev_px=8, max_island=15, min_gap=5):
    """Keep the refined edge points that are sharp, have smooth bed outside them, show the
    laminate's yellowish rim inside them (a dirt speck on the bed, a connector's housing or
    latch, a label's overhang don't), and agree with their neighbours along the edge (dust
    and fibres stick out). -> boolean mask."""
    t = np.sum((ref - pts) * nrm, 1)
    # the rim, also as a running median over about 1 mm, so a few lucky points on a
    # connector's dusty housing don't count
    from scipy.ndimage import median_filter
    rim_s = median_filter(np.nan_to_num(rim, nan=0.0), size=11, mode="wrap")
    ok = np.isfinite(t) & (width < max_width_px) & (tex < max_tex) & (rim >= min_rim) & \
        (rim_s >= min_rim)
    idx = np.flatnonzero(ok)
    tt = t[idx]
    n = len(tt)
    med = np.array([np.median(tt[np.arange(i - win // 2, i + win // 2 + 1) % n]) for i in range(n)])
    ok[idx[np.abs(tt - med) > max_dev_px]] = False
    # short islands of kept points between rejected stretches (a latch's dusty lower edge
    # in a connector's cut-out) are not the board's edge either
    n = len(ok)
    if ok.any() and not ok.all():
        start = np.flatnonzero(~ok)[0]
        o = np.roll(ok, -start)
        runs, k = [], 0
        while k < n:
            j = k
            while j < n and o[j] == o[k]:
                j += 1
            runs.append([o[k], k, j])
            k = j
        for r in range(len(runs)):
            val, a, b = runs[r]
            if val and b - a <= max_island and \
                    runs[r - 1][2] - runs[r - 1][1] >= min_gap and \
                    runs[(r + 1) % len(runs)][2] - runs[(r + 1) % len(runs)][1] >= min_gap:
                o[a:b] = False
        ok = np.roll(o, start)
    return ok


def outline_side(scan, small, f, step_mm=0.1, eps_mm=0.02):
    """Board outline of one side at full size. -> dict with the dense refined edge points
    (px), the simplified polygon (px) and counts."""
    card = smooth_card(card_mask(small), f)
    pts, nrm = contour_points(card, f, step_mm)
    ref, contrast, width, tex, rim = refine_edge(scan, pts, nrm)
    ok = clean_edge(pts, nrm, ref, width, tex, rim)
    good = ref[ok]
    poly = cv2.approxPolyDP(good.astype(np.float32).reshape(-1, 1, 2), eps_mm * PX_PER_MM, True)
    return {"coarse": pts, "normals": nrm, "refined": ref, "ok": ok, "points": good,
            "polygon": poly[:, 0, :].astype(np.float64), "width": width, "tex": tex}


# ---------------------------------------------------------------- PCIe fingers
def find_fingers(scan, edge_points, band_mm=0.8, up_mm=3.5):
    """Centres of the card-edge fingers along the bottom tab, in full-size px.

    The tab is the lowest part of the outline. In a band up_mm above its bottom edge, the
    fingers (gold, dark in these scans) and the bare laminate between them (light) make a
    square wave along x; the gaps are found between the half-way levels of a running
    maximum and minimum, and each finger's centre is half-way between the gaps on either
    side. -> (centres x px, band y px, pitch px from a straight line through the centres)"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
    ymax = edge_points[:, 1].max()
    tab = edge_points[edge_points[:, 1] > ymax - 0.3 * PX_PER_MM]
    x0, x1 = int(tab[:, 0].min()) - 20, int(tab[:, 0].max()) + 20
    yb = int(ymax - up_mm * PX_PER_MM)
    hb = int(band_mm / 2 * PX_PER_MM)
    strip = lab_of(scan.crop(x0, yb - hb, x1 - x0, 2 * hb))
    prof = gaussian_filter1d(strip[..., 0].mean(0), 2)
    chroma = gaussian_filter1d(np.hypot(strip[..., 1], strip[..., 2]).mean(0), 2)
    w = int(1.2 * PX_PER_MM)
    thr = (maximum_filter1d(prof, w) + minimum_filter1d(prof, w)) / 2
    above = prof > thr
    d = np.diff(above.astype(np.int8))
    ups, downs = np.flatnonzero(d == 1), np.flatnonzero(d == -1)

    def cross(j):                                  # sub-pixel crossing between j and j+1
        a, b = prof[j] - thr[j], prof[j + 1] - thr[j + 1]
        return j + a / (a - b + 1e-9)
    gaps = []
    for u in ups:
        later = downs[downs > u]
        if not len(later):
            break
        dn = later[0]
        wmm = (dn - u) / PX_PER_MM
        # a gap shows the yellow laminate; the bed in the key notch is grey
        if 0.15 <= wmm <= 0.6 and np.median(chroma[u:dn + 1]) > 15:
            gaps.append((cross(u), cross(dn)))
    centres = []
    for (a0, a1), (b0, b1) in zip(gaps[:-1], gaps[1:]):
        wf = (b0 - a1) / PX_PER_MM
        mid = slice(int(a1 + 0.25 * (b0 - a1)), int(b0 - 0.25 * (b0 - a1)) + 1)
        if 0.5 <= wf <= 0.9 and np.mean(prof[mid]) < np.mean(thr[mid]) - 5:
            centres.append(x0 + (a1 + b0) / 2)
    c = np.array(centres)
    k = np.round((c - c[0]) / PX_PER_MM)
    pitch = np.polyfit(k, c, 1)[0] if len(c) > 2 else float("nan")
    return c, float(yb), float(pitch)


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


# ---------------------------------------------------------------- local correction
class LocalField:
    """A smooth correction on top of the affine: board mm -> extra (dx, dy) mm, from the
    residuals of paired points, by Gaussian kernel regression (bandwidth h_mm) that fades
    to no correction where there are no pairs (prior weight w0). Stored on a grid
    (step_mm) and read back bilinearly, so it can be written to JSON."""

    def __init__(self, pts, res, bounds, h_mm=3.0, step_mm=0.5, w0=0.3):
        from scipy.spatial import cKDTree
        self.h, self.w0 = h_mm, w0
        x0, y0, x1, y1 = bounds
        self.x0, self.y0, self.step = x0, y0, step_mm
        gx = np.arange(x0, x1 + step_mm, step_mm)
        gy = np.arange(y0, y1 + step_mm, step_mm)
        G = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
        self.dx, self.dy = [f.reshape(len(gy), len(gx)) for f in self._regress(pts, res, G)]

    def _regress(self, pts, res, q):
        from scipy.spatial import cKDTree
        t = cKDTree(pts)
        out = np.zeros((len(q), 2))
        wsum = np.full(len(q), self.w0)
        for i, nb in enumerate(t.query_ball_point(q, 3 * self.h)):
            if not nb:
                continue
            d2 = ((pts[nb] - q[i]) ** 2).sum(1)
            w = np.exp(-d2 / (2 * self.h ** 2))
            out[i] = (w[:, None] * res[nb]).sum(0)
            wsum[i] += w.sum()
        out /= wsum[:, None]
        return out[:, 0], out[:, 1]

    def __call__(self, p):
        p = np.atleast_2d(p)
        u = (p[:, 0] - self.x0) / self.step
        v = (p[:, 1] - self.y0) / self.step
        out = np.zeros_like(p, dtype=float)
        for k, F in enumerate((self.dx, self.dy)):
            out[:, k] = cv2.remap(F.astype(np.float32), u.astype(np.float32)[None],
                                  v.astype(np.float32)[None], cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)[0]
        return out

    def to_json(self):
        return {"x0_mm": round(self.x0, 3), "y0_mm": round(self.y0, 3), "step_mm": self.step,
                "h_mm": self.h, "dx_mm": np.round(self.dx, 4).tolist(),
                "dy_mm": np.round(self.dy, 4).tolist()}


def loo_rms(pts, res, h_mm, w0=0.3):
    """Leave-one-out: each pair's residual predicted from all the others."""
    from scipy.spatial import cKDTree
    t = cKDTree(pts)
    err = []
    for i, nb in enumerate(t.query_ball_point(pts, 3 * h_mm)):
        nb = [j for j in nb if j != i]
        pred = np.zeros(2)
        if nb:
            d2 = ((pts[nb] - pts[i]) ** 2).sum(1)
            w = np.exp(-d2 / (2 * h_mm ** 2))
            pred = (w[:, None] * res[nb]).sum(0) / (w.sum() + w0)
        err.append(np.hypot(*(res[i] - pred)))
    err = np.array(err)
    return float(np.sqrt(np.mean(err ** 2))), err


# ---------------------------------------------------------------- guided search
def guided_search(F, B, pf, pb, kf, kb, to_board, from_board, tol_mm=0.3):
    """For every mounting hole and through-hole pad seen on one side only, measure the other
    side at the mapped place, as a copper ring, a solder joint or a hole, with the size from
    the first side. Accepted if the circle fits (rms within 8 % of the radius with half the
    rays agreeing, or within 3 % with a third of them, for a ring half under a connector),
    lies within 0.35 mm of the prediction and is 0.6 to 1.6 times the size. Added holes get
    found_as "guided". -> {side: count}"""
    import find_holes as fh
    from scipy.spatial import cKDTree
    added = {"front": 0, "back": 0}
    big = lambda k: k in ("mounting", "th_pad")
    qb = to_board(pb) if len(pb) else pb
    for src, dst, P_src, P_dst_board, k_src, mapper, dst_side in (
            (F, B, pf, qb, kf, from_board, "back"),
            (B, F, qb, pf, kb, lambda p: np.atleast_2d(p), "front")):
        tree = cKDTree(P_dst_board) if len(P_dst_board) else None
        for i, h in enumerate(src["holes"][:len(k_src)]):     # not the ones just added
            if not big(k_src[i]):
                continue
            if tree is not None and tree.query(P_src[i])[0] < tol_mm:
                continue                                   # already seen there
            x, y = mapper(P_src[i])[0] * PX_PER_MM
            r0 = (h.get("outer_mm") or h["d_mm"]) / 2 * PX_PER_MM
            best = None
            for kind in ("ring", "joint", "bed", "edge"):
                try:
                    res = fh.refine_round(dst["scan"], kind, x, y, r0)
                except Exception:
                    res = None
                if res is None:
                    continue
                # a ring half under a connector's body: fewer rays, but they must fit well
                fits = ((res["cover_out"] >= 0.5 and res["rms_out"] <= max(3.0, 0.08 * res["r_out"])) or
                        (res["cover_out"] >= 0.33 and res["rms_out"] <= max(3.0, 0.03 * res["r_out"])))
                ok = (fits and math.hypot(res["cx"] - x, res["cy"] - y) < 0.35 * PX_PER_MM and
                      0.6 * r0 < res["r_out"] < 1.6 * r0)
                if ok and (best is None or res["rms_out"] / res["r_out"] < best["rms_out"] / best["r_out"]):
                    best = res
            if best is None:
                continue
            if best["kind"] == "edge":
                best["kind"] = "ring"                      # an outline without a hole found
            d = fh.classify(best)
            if d["class"] == "via":
                d["class"] = "th_pad"
            j = fh.to_json(d, dst_side)
            j["found_as"] = "guided"
            dst["holes"].append(j)
            added[dst_side] += 1
    return added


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
        r = max(2, int((h["outer_mm"] or h["d_mm"] or 0.3) / 2 * PX_PER_MM * s))
        cv2.circle(view, c, r + 2, col[h["kind"]], 2 if h.get("seen") == "both" else 1, cv2.LINE_AA)
    cv2.imwrite(path, view, [cv2.IMWRITE_JPEG_QUALITY, 85])


def blend_spots(front, back, M, spots_mm, path, size_mm=3.0, tile=420, field=None):
    """For each spot (board mm): the front, the back mapped onto it, and the two blended,
    at full size (100 %), shrunk to `tile` px for the sheet."""
    rows = []
    n = int(size_mm * PX_PER_MM)
    for (x, y, name) in spots_mm:
        x0, y0 = int(x * PX_PER_MM - n / 2), int(y * PX_PER_MM - n / 2)
        a = front.crop(x0, y0, n, n)
        Ml = M.copy()
        if field is not None:          # the local correction is nearly constant over a spot
            Ml[:, 2] += field(np.array([[x, y]]))[0]
        b = back_on_front(back, Ml, x0, y0, n)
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
    p.add_argument("--no-guided", action="store_true",
                   help="don't look for one side's through-hole features on the other side")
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
    pf = np.array([[h["x_mm"], h["y_mm"]] for h in F["holes"]]).reshape(-1, 2)
    pb = np.array([[h["x_mm"], h["y_mm"]] for h in B["holes"]]).reshape(-1, 2)
    kf = np.array([h["kind"] for h in F["holes"]])
    kb = np.array([h["kind"] for h in B["holes"]])
    bigf, bigb = np.flatnonzero(kf != "via"), np.flatnonzero(kb != "via")
    viaf, viab = np.flatnonzero(kf == "via"), np.flatnonzero(kb == "via")

    # 1. the big round features: mirror, line up the outlines' extents, then match and fit
    of, ob = F["outline"]["points"] / PX_PER_MM, B["outline"]["points"] / PX_PER_MM
    M0 = np.array([[-1, 0, of[:, 0].min() + ob[:, 0].max()], [0, 1, of[:, 1].min() - ob[:, 1].min()]])
    MS, MA, pairs, log = fit_back_to_front(pf[bigf], pb[bigb], list(kf[bigf]), list(kb[bigb]), M0)
    I = bigf[[p_[0] for p_ in pairs]]; J = bigb[[p_[1] for p_ in pairs]]
    for tol, n, rms in log:
        print(f"  big holes within {tol} mm: {n} pairs, similarity rms {rms * 1000:.0f} µm")
    rs_ = np.hypot(*(apply(MS, pb[J]) - pf[I]).T)
    ra_ = np.hypot(*(apply(MA, pb[J]) - pf[I]).T)
    sx, sy, rot, sh = describe(MA)
    print(f"  big holes, {len(I)} pairs: similarity {np.sqrt(np.mean(rs_ ** 2)) * 1000:.0f} µm, affine "
          f"{np.sqrt(np.mean(ra_ ** 2)) * 1000:.0f} µm rms (scale x {sx:.5f} y {sy:.5f})")

    # 2. vias: through vias show on both sides; pair them with a tightening tolerance and a
    # local correction that follows the scans' stitching errors
    field = None
    VI = VJ = np.array([], int)
    bounds = (0.0, 0.0, max(of[:, 0].max(), 1.0) + 1, max(of[:, 1].max(), 1.0) + 1)
    if len(viaf) and len(viab):
        from scipy.spatial import cKDTree
        qv = apply(MA, pb[viab])
        for tol, h in ((0.3, 5.0), (0.15, 3.0), (0.08, 2.0)):
            q = qv + (field(qv) if field else 0)
            tf, tq = cKDTree(pf[viaf]), cKDTree(q)
            d1, j1 = tq.query(pf[viaf]); d2, i2 = tf.query(q)
            ii = np.flatnonzero((i2[j1] == np.arange(len(viaf))) & (d1 < tol))
            VI, VJ = viaf[ii], viab[j1[ii]]
            res = pf[VI] - qv[j1[ii]]
            field = LocalField(qv[j1[ii]], res, bounds, h_mm=h)
            print(f"  vias within {tol} mm: {len(ii)} pairs", flush=True)
    # 3. one affine from every pair (big holes and through vias), then the local field on top
    AI, AJ = np.concatenate([I, VI]).astype(int), np.concatenate([J, VJ]).astype(int)
    MA2 = affine_fit(pb[AJ], pf[AI]) if len(AI) >= 6 else MA
    MS2 = mirror_similarity(pb[AJ], pf[AI]) if len(AI) >= 6 else MS
    q_all = apply(MA2, pb[AJ])
    res_all = pf[AI] - q_all
    stats = {}
    big = np.arange(len(AI)) < len(I)
    for name, sel in (("big_holes", big), ("vias", ~big), ("all", np.ones(len(AI), bool))):
        if sel.sum():
            stats[name] = {"pairs": int(sel.sum()),
                           "affine_rms_mm": round(float(np.sqrt(np.mean((res_all[sel] ** 2).sum(1)))), 4),
                           "similarity_rms_mm": round(float(np.sqrt(np.mean(
                               ((pf[AI][sel] - apply(MS2, pb[AJ][sel])) ** 2).sum(1)))), 4)}
    h_final = 2.0
    field = LocalField(q_all, res_all, bounds, h_mm=h_final) if len(AI) >= 50 else None
    if field is not None:
        loo, err = loo_rms(q_all, res_all, h_final)
        fit = np.hypot(*(res_all - field(q_all)).T)
        stats["local"] = {"h_mm": h_final, "fit_rms_mm": round(float(np.sqrt(np.mean(fit ** 2))), 4),
                          "leave_one_out_rms_mm": round(loo, 4),
                          "leave_one_out_p90_mm": round(float(np.percentile(err, 90)), 4)}
        lb = err[big] if big.sum() else np.array([np.nan])
        stats["local"]["big_holes_leave_one_out_rms_mm"] = round(float(np.sqrt(np.mean(lb ** 2))), 4)
    for k_, v_ in stats.items():
        print(f"  {k_}: {v_}")
    M = MA2
    sx, sy, rot, sh = describe(M)

    def to_board(pts):
        q = apply(M, pts)
        return q + field(q) if field is not None else q

    def from_board(pts):
        Li = np.linalg.inv(M[:, :2])
        q = np.atleast_2d(pts).astype(float)
        b = (q - M[:, 2]) @ Li.T
        for _ in range(3):
            if field is not None:
                b = (q - field(apply(M, b)) - M[:, 2]) @ Li.T
        return b

    # 3b. a through-hole pin or mounting hole found on one side goes through: look for it at
    # the mapped place on the other side (rings in shade, pads hidden among others)
    if not args.no_guided:
        added = guided_search(F, B, pf, pb, kf, kb, to_board, from_board)
        for side, n_ in added.items():
            print(f"  guided search on the {side}: {n_} more round features", flush=True)
        pf = np.array([[h["x_mm"], h["y_mm"]] for h in F["holes"]]).reshape(-1, 2)
        pb = np.array([[h["x_mm"], h["y_mm"]] for h in B["holes"]]).reshape(-1, 2)
        kf = np.array([h["kind"] for h in F["holes"]])
        kb = np.array([h["kind"] for h in B["holes"]])

    # 4. seen on both sides: mutual nearest within tol (0.1 mm for vias), after the field
    qb = to_board(pb) if len(pb) else pb
    from scipy.spatial import cKDTree
    seen_f, seen_b = {}, {}
    if len(pf) and len(pb):
        tf, tq = cKDTree(pf), cKDTree(qb)
        d1, j1 = tq.query(pf); d2, i2 = tf.query(qb)
        for i in range(len(pf)):
            j = j1[i]
            tol = 0.1 if (kf[i] == "via" or kb[j] == "via") else args.tol_mm
            if i2[j] == i and d1[i] < tol:
                seen_f[i] = j; seen_b[j] = i
    holes = []
    for i, h in enumerate(F["holes"]):
        h = dict(h, seen="both" if i in seen_f else "front", x_board_mm=h["x_mm"], y_board_mm=h["y_mm"])
        if i in seen_f:
            h["pair_dist_mm"] = round(float(np.hypot(*(qb[seen_f[i]] - pf[i]))), 4)
        holes.append(h)
    for j, h in enumerate(B["holes"]):
        h = dict(h, seen="both" if j in seen_b else "back",
                 x_board_mm=round(float(qb[j, 0]), 4), y_board_mm=round(float(qb[j, 1]), 4))
        if j in seen_b:
            h["pair_dist_mm"] = round(float(np.hypot(*(qb[j] - pf[seen_b[j]]))), 4)
        holes.append(h)
    # 5. an independent check: the PCIe fingers (not used in the fit). On both sides they sit
    # 1.00 mm apart; their x positions after mapping should agree with the front's.
    fingers = {}
    try:
        fx_f, yb_f, pitch_f = find_fingers(F["scan"], F["outline"]["points"])
        fx_b, yb_b, pitch_b = find_fingers(B["scan"], B["outline"]["points"])
        pfg = np.c_[fx_f, np.full(len(fx_f), yb_f)] / PX_PER_MM
        qfg = to_board(np.c_[fx_b, np.full(len(fx_b), yb_b)] / PX_PER_MM)
        qaf = apply(M, np.c_[fx_b, np.full(len(fx_b), yb_b)] / PX_PER_MM)
        d = np.abs(pfg[:, 0][:, None] - qfg[:, 0][None])
        jj = d.argmin(1)
        ok = d[np.arange(len(jj)), jj] < 0.4
        dx_l = pfg[ok, 0] - qfg[jj[ok], 0]
        dx_a = pfg[ok, 0] - qaf[jj[ok], 0]
        fingers = {"front": int(len(fx_f)), "back": int(len(fx_b)), "pairs": int(ok.sum()),
                   "pitch_px_per_mm": {"front": round(pitch_f, 3), "back": round(pitch_b, 3)},
                   "x_rms_mm_affine": round(float(np.sqrt(np.mean(dx_a ** 2))), 4),
                   "x_rms_mm_local": round(float(np.sqrt(np.mean(dx_l ** 2))), 4),
                   "x_mean_mm_local": round(float(np.mean(dx_l)), 4)}
        print(f"  fingers (not used in the fit): {fingers}", flush=True)
    except Exception as e:                                   # no fingers on this board
        print(f"  fingers: not found ({e})")
    sxs, sys_, rots, shs = describe(MS2)
    ra_all = np.hypot(*res_all.T)
    out = {
        "side": "both", "image": {"front": os.path.basename(args.front), "back": os.path.basename(args.back)},
        "px_per_mm": PX_PER_MM,
        "back_to_front": {
            "matrix": np.round(M, 7).tolist(), "model": "affine",
            "rms_mm": round(float(np.sqrt(np.mean(ra_all ** 2))), 4), "max_mm": round(float(ra_all.max()), 4),
            "points": int(len(AI)),
            "scale_x": round(sx, 6), "scale_y": round(sy, 6), "turn_deg": round(rot, 5), "shear_deg": round(sh, 5),
            "similarity": {"matrix": np.round(MS2, 7).tolist(), "scale": round(sxs, 6), "turn_deg": round(rots, 5)},
            "stats": stats,
            "fingers_check": fingers,
            "local_correction": dict(field.to_json(), note="add (dx, dy) read at the affine-mapped point "
                                     "(bilinear on the grid) to get board mm") if field is not None else None,
            "big_hole_pairs": [{"front": [round(float(pf[i, 0]), 4), round(float(pf[i, 1]), 4)],
                                "back": [round(float(pb[j, 0]), 4), round(float(pb[j, 1]), 4)], "kind": str(kf[i]),
                                "res_affine_mm": round(float(np.hypot(*(pf[i] - apply(M, pb[j:j + 1])[0]))), 4)}
                               for i, j in zip(I, J)],
        },
        "outline_mm": {side: np.round(sides[side]["outline"]["polygon"] / PX_PER_MM, 4).tolist()
                       for side in ("front", "back")},
        "outline_back_on_board_mm": np.round(to_board(B["outline"]["polygon"] / PX_PER_MM), 4).tolist(),
        "holes": holes,
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    from collections import Counter
    cb = Counter((h["kind"], h["seen"]) for h in holes)
    print(f"wrote {args.out}: {len(holes)} holes; seen on both sides (front list): "
          f"{dict((k_[0], v_) for k_, v_ in cb.items() if k_[1] == 'both')}; {time.time() - t0:.0f} s")
    pairs = [(i, j, 0) for i, j in zip(I, J)]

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
        blend_spots(F["scan"], B["scan"], M, pick, os.path.join(args.review, "registration_spots.jpg"),
                    field=field)


if __name__ == "__main__":
    main()
