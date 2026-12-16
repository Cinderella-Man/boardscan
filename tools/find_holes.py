#!/usr/bin/env python3
"""Find the round holes, plated rings and through-hole solder joints on one scanned side.

  find_holes.py SCAN OUT.json --side front|back [--small SCAN_1_8.jpg] [--review SHEET.jpg]

SCAN is the full-size squared scan (square.py's output, 252.2 px per mm). Everything is
reported in that picture's pixels and in "side millimetres" (px / 252.2, from the top-left
corner, y down), so the two sides can be registered afterwards (register_sides.py).

How. Candidates come from a 1/8 copy: bare copper rings (orange; the convex hull of each
copper blob must be round, so rings broken by vias or half hidden under a screw count),
spots where the bed shows through the board, and solid, round, colourless blobs (solder
joints). Each candidate is then measured at full size: rays from its centre find where
the copper ends (outside of a ring), where it starts (the hole), or where a hole's or a
joint's colour ends, and a robust circle fit (reweighted on the residuals) gives the centre
and diameter. Duplicates (a ring whose hole was also found as bed) are merged.

Kinds: mounting (a hole of 2.5 mm or more, a ring of 4.5 mm or more, or an unplated hole of
1.2 mm or more), th_pad (through-hole pads and joints), via (under 0.9 mm with a hole),
unknown (bare copper dots without a hole: test points). d_mm is the hole where it shows,
else the outside of the ring or joint; `measured` says which.
"""
import math, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PX_PER_MM = 252.2                      # both scans, measured from the PCIe fingers' 1.00 mm pitch


class Scan:
    """Random crops of a full-size squared scan, by way of a tiled TIFF.

    A 1.6-gigapixel JPEG has to be decoded from the start for every crop. The first use
    turns it into a JPEG-compressed tiled TIFF next to `cache` (about 1.3 GB, two minutes),
    after which a 2048 x 2048 crop takes about 0.2 s."""

    def __init__(self, path, cache=None):
        import pyvips
        self.path = path
        if path.lower().endswith((".jpg", ".jpeg")):
            tif = cache or os.path.splitext(path)[0] + "_tiled.tif"
            if not os.path.exists(tif):
                print(f"making a tiled copy {tif} ...", flush=True)
                im = pyvips.Image.new_from_file(path, access="sequential")
                im.tiffsave(tif, tile=True, tile_width=512, tile_height=512,
                            compression="jpeg", Q=95, bigtiff=True)
            path = tif
        self.path_used = path
        self.im = pyvips.Image.new_from_file(path)
        self.W, self.H = self.im.width, self.im.height

    def reduced(self, f, path=None):
        """The whole side at 1/f (block average), RGB; read from `path` if given (a copy
        made earlier with the same factor), else made here (about 20 s at 1/8)."""
        if path:
            return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        return self.im.shrink(f, f).numpy()[..., :3]

    def crop(self, x, y, w, h):
        """RGB crop; parts outside the picture are black."""
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(self.W, int(x) + int(w)), min(self.H, int(y) + int(h))
        out = np.zeros((int(h), int(w), 3), np.uint8)
        if x1 > x0 and y1 > y0:
            out[y0 - int(y):y1 - int(y), x0 - int(x):x1 - int(x)] = \
                self.im.crop(x0, y0, x1 - x0, y1 - y0).numpy()[..., :3]
        return out


def lab_of(rgb):
    """CIE L*a*b* as float32: L 0..100, a and b about -128..127."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab


# ---------------------------------------------------------------- big round features at 1/8
def colour_classes(lab):
    """Copper (bare, orange), silver (solder, tinned pads; also silk and bed) masks."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))
    copper = (chroma > 25) & (hue > 25) & (hue < 75) & (L > 30) & (L < 80)
    silver = (L > 58) & (chroma < 14)
    return copper, silver


def _roundness(mask):
    """Filled area against the smallest enclosing circle's area, and that circle."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    (cx, cy), r = cv2.minEnclosingCircle(c)
    return cv2.contourArea(c) / (math.pi * r * r + 1e-9), cx, cy, r


def big_candidates(small, card, f, min_mm=0.7, max_mm=10.5):
    """Round features at least min_mm across, found in a 1/f copy of the side:
    - 'ring': bare copper rings (mounting holes, through-hole pads), with or without a hole
      showing inside;
    - 'bed': spots inside the board where the bed shows through (holes);
    - 'joint': round, colourless, bright blobs (solder joints of through-hole pins).
    -> list of (kind, cx, cy, r) in full-size pixels; r is the outer radius."""
    from background import bed_like
    lab = lab_of(small)
    copper, silver = colour_classes(lab)
    inside = cv2.erode(card, np.ones((5, 5), np.uint8)) > 0
    px_mm = PX_PER_MM / f
    rmin, rmax = min_mm / 2 * px_mm, max_mm / 2 * px_mm
    out = []

    def comps(mask, kind, min_round, fill=True):
        m = (mask & inside).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if max(w, h) < 2 * rmin or max(w, h) > 2 * rmax * 1.2:
                continue
            blob = (lab_[y:y + h, x:x + w] == i).astype(np.uint8)
            if fill:      # a ring's hull: also for rings broken by vias or half under a screw
                cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                hull = cv2.convexHull(np.vstack(cs))
                blob = np.zeros_like(blob)
                cv2.fillPoly(blob, [hull], 1)
            elif kind == "joint":  # a solder joint is solid (letters like O are rings)
                ff = np.pad(blob, 1)
                cv2.floodFill(ff, None, (0, 0), 2)
                filled = (ff[1:-1, 1:-1] != 2)
                if blob.sum() < 0.75 * filled.sum():
                    continue
                blob = filled.astype(np.uint8)
            rnd, cx, cy, r = _roundness(blob)
            if rnd < min_round or not (rmin <= r <= rmax):
                continue
            out.append((kind, (x + cx) * f + (f - 1) / 2, (y + cy) * f + (f - 1) / 2, r * f,
                        round(rnd, 2)))

    comps(copper, "ring", 0.6)
    # copper in shade (the J10 rings under the connector's body): duller, kept only if round
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(b, a))
    dim = (np.hypot(a, b) > 10) & (hue > 15) & (hue < 75) & (L > 18) & (L < 65) & ~copper
    n_before = len(out)
    comps(dim | copper, "ring", 0.75)
    # keep only the new rings that aren't already there
    new = out[n_before:]
    del out[n_before:]
    for c in new:
        if all(math.hypot(c[1] - o[1], c[2] - o[2]) > 0.5 * max(c[3], o[3]) for o in out):
            out.append(c)
    comps(bed_like(small) > 0, "bed", 0.7, fill=False)
    # smooth solder domes look like bed at 1/8 too; the texture test at full size
    # (refine_round) tells a dome from the bed seen through a hole
    comps(silver, "joint", 0.72, fill=False)
    return out


# ---------------------------------------------------------------- circle fits at full size
def fit_circle(x, y, iters=8):
    """Robust circle fit (algebraic, then reweighted on the residuals) -> (cx, cy, r, rms,
    inlier mask)."""
    w = np.ones(len(x))
    cx = cy = r = np.nan
    keep = np.ones(len(x), bool)
    for _ in range(iters):
        A = np.stack([x, y, np.ones_like(x)], 1) * w[:, None]
        bvec = -(x * x + y * y) * w
        sol, *_ = np.linalg.lstsq(A, bvec, rcond=None)
        cx, cy = -sol[0] / 2, -sol[1] / 2
        r = math.sqrt(max(cx * cx + cy * cy - sol[2], 1e-9))
        res = np.hypot(x - cx, y - cy) - r
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) * 1.4826 + 0.3
        keep = np.abs(res) < 3 * mad
        w = keep.astype(float)
    res = np.hypot(x - cx, y - cy) - r
    return cx, cy, r, float(np.sqrt(np.mean(res[keep] ** 2))), keep


def ray_edges(score, cx, cy, r_lo, r_hi, outward_last=True, n_rays=240, level=0.5):
    """Along n_rays rays from (cx, cy), the radius in [r_lo, r_hi] where `score` (high on the
    inside of the boundary) falls through `level`: the last such place going outward if
    outward_last, else the first place where it rises through `level` (an inner edge, with
    the score high outside). Sub-pixel. -> (x, y) arrays of the edge points found."""
    ang = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    rs = np.arange(r_lo, r_hi, 0.5)
    X = (cx + np.cos(ang)[:, None] * rs[None]).astype(np.float32)
    Y = (cy + np.sin(ang)[:, None] * rs[None]).astype(np.float32)
    S = cv2.remap(score.astype(np.float32), X, Y, cv2.INTER_LINEAR, borderValue=0)
    S = cv2.GaussianBlur(S, (0, 0), sigmaX=1.5, sigmaY=0.01)       # along the ray only
    xs, ys = [], []
    for k in range(n_rays):
        s = S[k]
        if outward_last:
            idx = np.flatnonzero((s[:-1] >= level) & (s[1:] < level))
            if not len(idx):
                continue
            j = idx[-1]
        else:
            idx = np.flatnonzero((s[:-1] < level) & (s[1:] >= level))
            if not len(idx):
                continue
            j = idx[0]
        t = (s[j] - level) / (s[j] - s[j + 1] + 1e-9)
        rr = rs[j] + t * 0.5
        xs.append(cx + math.cos(ang[k]) * rr)
        ys.append(cy + math.sin(ang[k]) * rr)
    return np.array(xs), np.array(ys)


def two_level_score(lab, cx, cy, r_in, r_out):
    """Score 0..1: where a pixel's colour lies between the median colour of the annulus
    just inside a boundary (-> 1) and just outside it (-> 0)."""
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - cx, yy - cy)
    a_in = lab[(rr > r_in[0]) & (rr < r_in[1])]
    a_out = lab[(rr > r_out[0]) & (rr < r_out[1])]
    if len(a_in) < 20 or len(a_out) < 20:
        return None, 0.0
    c_in, c_out = np.median(a_in, 0), np.median(a_out, 0)
    d = c_in - c_out
    nd = float(np.dot(d, d))
    if nd < 1e-6:
        return None, 0.0
    return np.clip(((lab - c_out) @ d) / nd, -1, 2), math.sqrt(nd)


def copper_score(lab):
    a, b = lab[..., 1], lab[..., 2]
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))
    return np.clip((chroma - 14) / 16, 0, 1) * ((hue > 20) & (hue < 80))


def refine_round(scan, kind, cx, cy, r0):
    """Measure one round feature at full size from a rough centre and outer radius (px).
    -> dict: cx, cy, r_out, r_in (the hole, if one shows), fit rms (px), coverage (share of
    rays that found the edge and agree with the circle)."""
    half = int(r0 * 1.6) + 20
    x0, y0 = int(cx) - half, int(cy) - half
    rgb = scan.crop(x0, y0, 2 * half, 2 * half)
    lab = lab_of(cv2.GaussianBlur(rgb, (0, 0), 1.2))
    lx, ly = cx - x0, cy - y0
    res = {"kind": kind}
    for it in range(2):
        if kind == "ring":       # outer edge of the copper: the last place it ends, going out
            xs, ys = ray_edges(copper_score(lab), lx, ly, 0.55 * r0, 1.35 * r0, outward_last=True)
        elif kind == "edge":     # any outline near r0: the colour just inside against just outside
            sc, contrast = two_level_score(lab, lx, ly, (0.75 * r0, 0.92 * r0), (1.1 * r0, 1.35 * r0))
            if sc is None or contrast < 8:
                return None
            res["contrast"] = round(contrast, 1)
            xs, ys = ray_edges(1 - sc, lx, ly, 0.6 * r0, 1.4 * r0, outward_last=False)
        else:                    # a hole or a joint: where its colour first ends, going out
            sc, contrast = two_level_score(lab, lx, ly, (0.3 * r0, 0.7 * r0), (1.15 * r0, 1.4 * r0))
            if sc is None:
                return None
            res["contrast"] = round(contrast, 1)
            xs, ys = ray_edges(1 - sc, lx, ly, 0.4 * r0, 1.35 * r0, outward_last=False)
        if len(xs) < 30:
            return None
        fx, fy, fr, rms, keep = fit_circle(xs, ys)
        if not (0.5 * r0 < fr < 1.5 * r0) or math.hypot(fx - lx, fy - ly) > 0.5 * r0:
            return None
        lx, ly, r0 = fx, fy, fr
    res.update(cx=lx + x0, cy=ly + y0, r_out=r0, rms_out=rms, cover_out=keep.sum() / 240)
    # texture inside: the bed seen through a hole is out of focus and smooth; a solder joint
    # (shiny, with the pin's tip in the middle) is not, though both are light and grey
    yy, xx = np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
    core = np.hypot(xx - lx, yy - ly) < 0.6 * r0
    Lc = lab[..., 0]
    res["inside_tex"] = float(np.std(Lc[core]))
    if kind == "bed" and res["inside_tex"] > 6:
        res["kind"] = kind = "joint"
    elif kind == "joint" and res["inside_tex"] < 4:
        res["kind"] = kind = "bed"
    if kind == "ring":
        # the hole: going outward from near the middle, where the copper starts
        xs, ys = ray_edges(copper_score(lab), lx, ly, 0.12 * r0, 0.97 * r0, outward_last=False)
        if len(xs) >= 30:
            hx, hy, hr, hrms, hkeep = fit_circle(xs, ys)
            if 0.15 * r0 < hr < 0.95 * r0 and math.hypot(hx - lx, hy - ly) < 0.2 * r0:
                res.update(hx=hx + x0, hy=hy + y0, r_in=hr, rms_in=hrms, cover_in=hkeep.sum() / 240)
                # what shows in the hole: the bed (light, grey) or something dark
                yy, xx = np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
                inner = lab[np.hypot(xx - hx, yy - hy) < 0.6 * hr]
                res["hole_L"] = float(np.median(inner[:, 0]))
    return res


def measure_big(scan, small, card, f):
    """Every round feature of 0.7 mm or more on one side, measured at full size, with
    duplicates (a ring found as copper and its hole found as bed) merged and the kinds
    sorted out. -> list of dicts in full-size pixels."""
    found = []
    for kind, x, y, r, rnd in big_candidates(small, card, f):
        res = refine_round(scan, kind, x, y, r)
        if res is None:
            continue
        # a circle that the edge doesn't follow: text, odd copper shapes
        # (joints sit on square pads and slump: a looser fit is still a joint)
        lim = 0.10 if res["kind"] == "joint" else 0.06
        if res["rms_out"] > max(3.0, lim * res["r_out"]) or res["cover_out"] < 0.6:
            continue
        if kind == "ring" and "r_in" in res and (res["rms_in"] > max(3.0, 0.08 * res["r_in"])
                                                 or res["cover_in"] < 0.5):
            for k in ("hx", "hy", "r_in", "rms_in", "cover_in", "hole_L"):
                res.pop(k, None)
        found.append(res)
    # merge: the same place found twice; rings first (they carry the outer size), then holes
    order = {"ring": 0, "bed": 1, "joint": 2}
    found.sort(key=lambda d: (order[d["kind"]], -d["r_out"]))
    merged = []
    for d in found:
        for m in merged:
            if math.hypot(d["cx"] - m["cx"], d["cy"] - m["cy"]) < 0.5 * max(m["r_out"], d["r_out"]):
                if d["kind"] == "bed" and "bed_r" not in m and d["r_out"] < m["r_out"]:
                    m["bed_r"] = d["r_out"]            # the bed shows through this ring's hole
                    m["bed_cx"], m["bed_cy"] = d["cx"], d["cy"]
                break
        else:
            merged.append(d)
    return [classify(d) for d in merged]


def classify(d):
    """kind: mounting | th_pad | via | unknown, and the diameter that was measured.
    d_mm is the hole where the hole shows (the bed through it, or a copper ring's inside),
    else the outside of the ring or the joint; `measured` says which."""
    mm = lambda r: 2 * r / PX_PER_MM
    outer = mm(d["r_out"])
    if d["kind"] == "bed":
        hole, measured = outer, "hole"
    elif "bed_r" in d:
        hole, measured = mm(d["bed_r"]), "hole"
    elif "r_in" in d:
        hole, measured = mm(d["r_in"]), "ring_inside"
    else:
        hole, measured = None, ("ring" if d["kind"] == "ring" else "joint")
    if (hole or 0) >= 2.5 or outer >= 4.5:
        kind = "mounting"
    elif d["kind"] == "bed" and hole >= 1.2:
        kind = "mounting"                              # unplated hole, no copper: mechanical
    elif d["kind"] == "ring" and hole is None and outer < 0.9:
        kind = "unknown"                               # bare copper dot: test point or via
    elif outer < 0.9 and hole is not None:
        kind = "via"
    else:
        kind = "th_pad"
    d["class"] = kind
    d["d_mm"] = round(hole if hole is not None else outer, 3)
    d["outer_mm"] = round(outer, 3)
    d["measured"] = measured
    return d


# ---------------------------------------------------------------- output
def to_json(d, side):
    """One feature as written to holes_<side>.json: side millimetres (px / PX_PER_MM, from
    the squared image's top-left corner), plus the full-size pixel centre."""
    cx, cy = d.get("bed_cx", d.get("hx", d["cx"])), d.get("bed_cy", d.get("hy", d["cy"]))
    out = {"side": side, "x_mm": round(cx / PX_PER_MM, 4), "y_mm": round(cy / PX_PER_MM, 4),
           "d_mm": d["d_mm"], "kind": d["class"], "measured": d["measured"],
           "outer_mm": d["outer_mm"], "x_px": round(cx, 1), "y_px": round(cy, 1),
           "ring_x_mm": round(d["cx"] / PX_PER_MM, 4), "ring_y_mm": round(d["cy"] / PX_PER_MM, 4),
           "fit_rms_px": round(d["rms_out"], 2), "found_as": d["kind"]}
    for k in ("score", "contrast"):
        if k in d:
            out[k] = round(float(d[k]), 3)
    return out


def review_sheet(scan, holes, path, cols=12, tile=160):
    """Every feature at full size with its fitted circles: green the outside (ring or
    joint), magenta a ring's hole, cyan the bed seen through a hole."""
    tiles = []
    for d in holes:
        R = d["r_out"] * 1.5 + 10
        c = cv2.cvtColor(scan.crop(int(d["cx"] - R), int(d["cy"] - R), int(2 * R), int(2 * R)),
                         cv2.COLOR_RGB2BGR)
        k = tile / c.shape[1]
        c = cv2.resize(c, (tile, tile), interpolation=cv2.INTER_AREA)

        def at(x, y):
            return int((x - d["cx"] + R) * k), int((y - d["cy"] + R) * k)
        cv2.circle(c, at(d["cx"], d["cy"]), int(d["r_out"] * k), (0, 255, 0), 1)
        if "r_in" in d:
            cv2.circle(c, at(d["hx"], d["hy"]), int(d["r_in"] * k), (255, 0, 255), 1)
        if "bed_r" in d:
            cv2.circle(c, at(d["bed_cx"], d["bed_cy"]), int(d["bed_r"] * k), (255, 255, 0), 1)
        cv2.putText(c, f"{d['class'][:5]} {d['d_mm']:.2f}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 255, 255), 1)
        cv2.putText(c, f"{d['cx'] / PX_PER_MM:.1f},{d['cy'] / PX_PER_MM:.1f}", (2, tile - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        tiles.append(c)
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


# ---------------------------------------------------------------- vias
VIA_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "via_cnn.onnx")
VIA_HALF = 24                    # patches are 48 x 48 at half size (0.38 mm)


def _ring_kernel(r0, r1):
    R = int(np.ceil(r1)) + 1
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    m = ((np.hypot(xx, yy) >= r0) & (np.hypot(xx, yy) <= r1)).astype(np.float32)
    return m / m.sum()


def _via_tile(args):
    """Candidates and their patches in one tile: local minima of the blurred L at half
    size that are darker than a ring around them (three sizes), and a 48 x 48 patch at
    half size around each."""
    path, tx, ty, T, x_lim, y_lim = args
    cv2.setNumThreads(1)
    scan = Scan(path)
    m = 64
    rgb = scan.crop(tx - m, ty - m, T + 2 * m, T + 2 * m)
    q = cv2.resize(rgb, ((T + 2 * m) // 2, (T + 2 * m) // 2), interpolation=cv2.INTER_AREA)
    L = lab_of(q)[..., 0]
    pts = []
    for sig, r0, r1 in ((2.0, 7, 12), (3.0, 10, 16), (4.0, 13, 20)):
        g = cv2.GaussianBlur(L, (0, 0), sig)
        c = cv2.filter2D(g, -1, _ring_kernel(r0, r1)) - g
        mn = cv2.erode(g, np.ones((2 * r0 + 1, 2 * r0 + 1), np.uint8))
        for yq, xq in np.argwhere((g == mn) & (c > 1.5)):
            fx, fy = tx - m + 2 * xq + 0.5, ty - m + 2 * yq + 0.5
            if tx <= fx < min(tx + T, x_lim) and ty <= fy < min(ty + T, y_lim):
                pts.append((fx, fy, float(c[yq, xq])))
    pts = np.array(pts).reshape(-1, 3)
    H = VIA_HALF
    patches = np.zeros((len(pts), 2 * H, 2 * H, 3), np.uint8)
    for k, (x, y, _) in enumerate(pts):
        qx, qy = (x - (tx - m)) / 2 - 0.25, (y - (ty - m)) / 2 - 0.25
        A = np.float32([[1, 0, qx - H + 0.5], [0, 1, qy - H + 0.5]])
        patches[k] = cv2.warpAffine(q, A, (2 * H, 2 * H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return pts, patches


def via_input(patches):
    """Network input: sqrt(L), a / 40, b / 40, as N x 3 x 48 x 48 float32."""
    n = len(patches)
    lab = cv2.cvtColor(patches.reshape(-1, patches.shape[2], 3), cv2.COLOR_RGB2LAB)
    lab = lab.reshape(patches.shape).astype(np.float32)
    return np.stack([np.sqrt(lab[..., 0] / 255), (lab[..., 1] - 128) / 40,
                     (lab[..., 2] - 128) / 40], 1).reshape(n, 3, *patches.shape[1:3])


def via_probability(patches, model=VIA_MODEL, batch=2048):
    """The small CNN's probability that a via's hole sits in the middle of each patch,
    averaged over four quarter turns."""
    net = cv2.dnn.readNetFromONNX(model)
    out = np.zeros(len(patches), np.float32)
    for i in range(0, len(patches), batch):
        x = via_input(patches[i:i + batch])
        acc = 0
        for k in range(4):
            net.setInput(np.ascontiguousarray(np.rot90(x, k, (2, 3))))
            acc = acc + 1 / (1 + np.exp(-net.forward().reshape(-1)))
        out[i:i + batch] = acc / 4
    return out


def _nms(pts, rad):
    from scipy.spatial import cKDTree
    order = np.argsort(-pts[:, 2])
    t = cKDTree(pts[order, :2])
    keep = np.ones(len(order), bool)
    for a in range(len(order)):
        if keep[a]:
            for b in t.query_ball_point(pts[order[a], :2], rad):
                if b > a:
                    keep[b] = False
    return np.sort(order[keep])


def _refine_vias(args):
    path, pts = args
    cv2.setNumThreads(1)
    scan = Scan(path)
    out = []
    for x, y in pts:
        n = 120
        x0, y0 = int(x) - n // 2, int(y) - n // 2
        lab = lab_of(cv2.GaussianBlur(scan.crop(x0, y0, n, n), (0, 0), 1.0))
        r = refine_via(lab, x - x0, y - y0)
        out.append((np.nan,) * 5 if r is None else (r[0] + x0, r[1] + y0, r[2], r[3], r[4]))
    return out


def _spawn():
    """Worker processes are started fresh: forking after libvips has started its threads
    in this process can hang the workers."""
    import multiprocessing
    return multiprocessing.get_context("spawn")


def find_vias(path, box, min_p=0.5, workers=8, tile=4096, model=VIA_MODEL):
    """All vias in box (x0, y0, x1, y1 full-size px) of the scan at `path`.
    -> array of (x px, y px, probability, hole radius px or NaN, fit rms px or NaN)."""
    from concurrent.futures import ProcessPoolExecutor
    x0, y0, x1, y1 = box
    jobs = [(path, tx, ty, tile, x1, y1) for ty in range(y0, y1, tile) for tx in range(x0, x1, tile)]
    pts, patches = [], []
    with ProcessPoolExecutor(workers, mp_context=_spawn()) as ex:
        for p_, q_ in ex.map(_via_tile, jobs):
            pts.append(p_); patches.append(q_)
    pts, patches = np.concatenate(pts), np.concatenate(patches)
    keep = _nms(pts, 0.2 * PX_PER_MM)                  # one candidate per 0.2 mm
    pts, patches = pts[keep], patches[keep]
    prob = via_probability(patches, model)
    sel = np.flatnonzero(prob >= min_p)
    chunks = [c for c in np.array_split(sel, max(1, workers * 4)) if len(c)]
    with ProcessPoolExecutor(workers, mp_context=_spawn()) as ex:
        R = np.array([r for rr in ex.map(_refine_vias, [(path, pts[c, :2]) for c in chunks])
                      for r in rr]).reshape(-1, 5)
    out = np.c_[pts[sel, :2], prob[sel], R[:, 2], R[:, 3]]
    ok = np.isfinite(R[:, 0])
    out[ok, :2] = R[ok, :2]
    # a candidate beside a via's hole can be pulled onto the same hole: keep one
    out = out[_nms(out[:, [0, 1, 2]], 0.08 * PX_PER_MM)]
    return out, len(pts)


def main():
    import argparse, json, time
    from register_sides import smooth_card
    from background import card_mask
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scan", help="full-size squared scan (JPEG, or a tiled TIFF made from it)")
    p.add_argument("out", help="holes JSON")
    p.add_argument("--side", choices=("front", "back"), required=True)
    p.add_argument("--small", help="a 1/8 copy of the scan, if there is one (saves 20 s)")
    p.add_argument("--review", help="contact sheet of the big features (JPEG)")
    p.add_argument("--no-vias", action="store_true", help="only the big round features")
    p.add_argument("--min-p", type=float, default=0.5, help="via probability to keep (0.5)")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    t0 = time.time()
    scan = Scan(args.scan)
    small = scan.reduced(8, args.small)
    card = smooth_card(card_mask(small), 8)
    big = measure_big(scan, small, card, 8)
    big.sort(key=lambda d: ({"mounting": 0, "th_pad": 1, "unknown": 2, "via": 3}[d["class"]], d["cy"]))
    holes = [to_json(d, args.side) for d in big]
    print(f"{args.side}: {len(holes)} big round features in {time.time() - t0:.0f} s", flush=True)
    if not args.no_vias:
        ys, xs = np.nonzero(card)
        box = (int(xs.min() * 8), int(ys.min() * 8), int(xs.max() * 8 + 8), int(ys.max() * 8 + 8))
        V, n_cand = find_vias(scan.path_used, box, min_p=args.min_p, workers=args.workers)
        inside = cv2.erode(card, np.ones((3, 3), np.uint8))
        keep = inside[np.clip((V[:, 1] / 8).astype(int), 0, card.shape[0] - 1),
                      np.clip((V[:, 0] / 8).astype(int), 0, card.shape[1] - 1)] > 0
        for d in big:          # not the dark middle of a big hole, nor a pin's tip in a joint
            r = d["r_out"] if (d["kind"] == "joint" or d["class"] == "via") else 0.5 * d["r_out"]
            keep &= np.hypot(V[:, 0] - d["cx"], V[:, 1] - d["cy"]) > r
        V = V[keep]
        print(f"{args.side}: {n_cand} via candidates, {len(V)} vias (p >= {args.min_p}) "
              f"in {time.time() - t0:.0f} s", flush=True)
        for x, y, prob, r, rms in V:
            holes.append({"side": args.side, "x_mm": round(x / PX_PER_MM, 4), "y_mm": round(y / PX_PER_MM, 4),
                          "d_mm": round(2 * r / PX_PER_MM, 3) if np.isfinite(r) else None,
                          "kind": "via", "measured": "hole" if np.isfinite(r) else "candidate",
                          "outer_mm": None, "x_px": round(float(x), 1), "y_px": round(float(y), 1),
                          "fit_rms_px": round(float(rms), 2) if np.isfinite(rms) else None,
                          "found_as": "cnn", "score": round(float(prob), 3)})
    from collections import Counter
    counts = Counter(h["kind"] for h in holes)
    print(f"{args.side}: {len(holes)} round features {dict(counts)} in {time.time() - t0:.0f} s")
    with open(args.out, "w") as fh:
        json.dump({"side": args.side, "image": os.path.basename(args.scan), "px_per_mm": PX_PER_MM,
                   "counts": dict(counts), "holes": holes}, fh, indent=1)
    if args.review:
        review_sheet(scan, big, args.review)



def refine_via(lab, x, y, r0=18.0):
    """Centre and radius of a via's hole (dark disc) in an L*a*b* crop, by a circle fit to
    where its darkness ends, going out along rays. (x, y) is a rough centre in the crop.
    -> (cx, cy, r, rms, cover) or None."""
    L = lab[..., 0]
    h, w = L.shape
    for it in range(2):
        yy, xx = np.mgrid[0:h, 0:w]
        rr = np.hypot(xx - x, yy - y)
        inner = L[rr < 0.6 * r0]
        ring = L[(rr > 1.2 * r0) & (rr < 1.8 * r0)]
        if len(inner) < 10 or len(ring) < 10:
            return None
        lo, hi = np.median(inner), np.percentile(ring, 75)
        if hi - lo < 2:
            return None
        sc = np.clip((L - hi) / (lo - hi), -1, 2)          # 1 in the hole, 0 on the rim
        xs, ys = ray_edges(sc, x, y, 0.3 * r0, 2.0 * r0, outward_last=False, n_rays=120)
        xs, ys = ray_edges(1 - sc, x, y, 0.3 * r0, 2.0 * r0, outward_last=False, n_rays=120)
        if len(xs) < 40:
            return None
        cx, cy, r, rms, keep = fit_circle(xs, ys)
        if not (0.4 * r0 < r < 2.2 * r0) or math.hypot(cx - x, cy - y) > 1.5 * r0:
            return None
        x, y, r0 = cx, cy, r
    return x, y, r0, rms, keep.sum() / 120


if __name__ == "__main__":
    main()
