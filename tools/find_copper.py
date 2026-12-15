#!/usr/bin/env python3
"""Find the copper on one outer layer of a scanned board and join it into partial nets.

  find_copper.py SCAN.jpg OUT_DIR --side front|back [--region X0,Y0,X1,Y1] [--workers 8]

SCAN.jpg is one side of the board, squared (square.py) and at full size (about 4 µm per pixel).
Everything is worked out at half size (about 8 µm per pixel), which still puts 12 or more
pixels across the narrowest trace. Coordinates in the output are full-size pixels of SCAN.jpg
and "side millimetres" (pixels / --px-mm, x right, y down, from the image's top-left corner).

What it finds, and how:
- Traces. Under black solder mask a trace isn't a different colour: it is a ridge of about
  0.03 mm in the mask, and both flanks of the ridge catch the light. A ridge filter at each
  routing angle (0, 45, 90, 135 degrees) brings the ridges out; non-maximum suppression keeps
  the centre line; hysteresis on the filter's own noise level (median + k * MAD over plain
  mask) keeps whole lines and drops grain. The centre lines are thinned, traced into chains,
  and straightened into segments, each with a width measured across the ridge.
- Pads and exposed metal. Bright, glossy, grey or copper-coloured blobs wider than a silkscreen
  stroke (silkscreen is matt white and thin).
- Vias. Small round dark spots (plugged or tented holes) and small bright rings, about 0.2 to
  0.5 mm across, on the mask.
- Connectivity. Traces, pads and vias are drawn into one raster with a small reach at each
  trace end, and every connected piece becomes a group: a partial net of this layer. A group
  ends where the copper goes under a part or into the board, so a real net is usually split
  into several groups.

Outputs in OUT_DIR, all named copper_<side>.*:
- copper_<side>.json: {"side", "image", "px_per_mm", "tracks": [{"x1_mm", "y1_mm", "x2_mm",
  "y2_mm", "width_mm", "group"}], "zones": [...], "ends": [{"x_mm", "y_mm", "kind": "pad|via|
  open", "group", ...}], "pads": [...], "vias": [...], "groups": [{"id", "tracks", "pads",
  "vias", "length_mm"}]}.
- copper_<side>_overlay.jpg: the tracks, pads and vias over the scan, one colour per group.

What it can't see: anything under parts, the inner layers, and copper pours whose edges don't
show through the mask.
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool

import cv2
import numpy as np

PX_MM_FULL = 252.2                      # full-size pixels per mm (PCIe fingers, 1.00 mm pitch)
ROUTING_DEG = (0, 45, 90, 135)          # boards are routed almost only at these angles
LO_MAD, HI_MAD = 5.0, 10.0              # ridge levels: median + this many spreads of plain mask
BUSY_MAX = 0.10                         # share of stray ridge pixels that marks texture, not mask
PAD_FUSE_MM = 0.08                      # gaps this small inside one pad are closed
NEAR_BRIGHT_MM = 0.14                   # no trace search this close to silkscreen, pads, parts
HUG_MM, HUG_SHARE = 0.25, 0.7           # a line this close beside a bright edge, most of its length, is an outline
END_REACH_MM = 0.2                      # a trace end reaches this far to a pad, via or another trace
TILE, MARGIN = 2048, 96                 # half-size tile and its overlap

IMG = None                              # the half-size scan, shared with worker processes


# ---------------------------------------------------------------- reading
def load_half(path):
    """The scan at half size (BGR). JPEG decoders halve while decoding, which is fast."""
    im = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)
    if im is None:
        raise SystemExit(f"can't read {path}")
    return im


def half_to_full(x, y):
    """Half-size pixel centre to full-size pixel coordinates."""
    return 2 * np.asarray(x, float) + 0.5, 2 * np.asarray(y, float) + 0.5


# ---------------------------------------------------------------- surface classes
def surface(bgr, px_mm):
    """Per pixel: lightness L (0-100), chroma, and where the plain solder mask is.

    Plain mask is dark and colourless around (a trace's ridge averages away). Anything as
    bright as silkscreen, pads or light parts is excluded with a small margin, since their
    edges are ridges too."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * (100 / 255)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    s = 0.3 * px_mm
    k = int(NEAR_BRIGHT_MM * px_mm) | 1
    # bright: silkscreen, pads, light parts. Dust specks and fibres are bright too, but much
    # smaller than a silkscreen stroke, so an opening drops them.
    o = max(3, int(0.05 * px_mm) | 1)
    bright = cv2.morphologyEx((L > 55).astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (o, o))) > 0
    near_bright = cv2.dilate(bright.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    mask = (cv2.GaussianBlur(L, (0, 0), s) < 35) & (cv2.GaussianBlur(chroma, (0, 0), s) < 15) & ~near_bright
    return L, chroma, mask, bright


# ---------------------------------------------------------------- ridges
def ridge_kernel(deg, s_across, s_along):
    """Bright thin line along `deg`: minus the second derivative of a Gaussian across it,
    times a long Gaussian along it, so grain and dust, which run any way, average out."""
    r = int(3 * s_along)
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    u, v = x * c + y * s, -x * s + y * c                    # along, across
    k = (1 - v ** 2 / s_across ** 2) * np.exp(-v ** 2 / (2 * s_across ** 2) - u ** 2 / (2 * s_along ** 2))
    return ((k - k.mean()) / np.abs(k).sum()).astype(np.float32)


def ridge_response(bgr, px_mm):
    """Ridge strength per routing angle (stack), on locally normalised lightness."""
    g = bgr.astype(np.float32).mean(axis=2)
    bg = 0.2 * px_mm
    d = g - cv2.GaussianBlur(g, (0, 0), bg)
    local = d / (np.sqrt(cv2.GaussianBlur(d * d, (0, 0), bg)) + 2.0)
    s_across, s_along = 0.016 * px_mm, 0.12 * px_mm
    return np.stack([cv2.filter2D(local, cv2.CV_32F, ridge_kernel(a, s_across, s_along))
                     for a in ROUTING_DEG])


def centre_lines(resp):
    """Pixels at least as strong as both neighbours across their own line, and the angle."""
    best, ang = resp.max(axis=0), resp.argmax(axis=0)
    # a line answers one angle far more than the others; a speck of dust answers all of them
    srt = np.sort(resp, axis=0)
    aniso = best - srt[-2]
    centre = np.zeros(best.shape, bool)
    for i, a in enumerate(ROUTING_DEG):
        dx, dy = round(-math.sin(math.radians(a))), round(math.cos(math.radians(a)))
        n1 = np.roll(best, (dy, dx), axis=(0, 1))
        n2 = np.roll(best, (-dy, -dx), axis=(0, 1))
        centre |= (ang == i) & (best >= n1) & (best >= n2)
    return best, ang, centre, aniso


def _tile_traces(args):
    """One tile: centre-line pixels (uint8: 0 none, 1 + angle index) for its core."""
    x0, y0, x1, y1, px_mm, lo, hi = args
    H, W = IMG.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0 - MARGIN), max(0, y0 - MARGIN), min(W, x1 + MARGIN), min(H, y1 + MARGIN)
    bgr = IMG[Y0:Y1, X0:X1]
    L, chroma, mask, bright = surface(bgr, px_mm)
    resp = ridge_response(bgr, px_mm)
    best, ang, centre, aniso = centre_lines(resp)
    del resp
    ok = centre & mask & (aniso > 0.25 * best)
    # texture (brushed metal, fibrous pads) makes ridges everywhere, in every direction; plain
    # mask with traces has them only on the traces. Share of weak ridge pixels, any angle,
    # in a 0.4 mm window, is the measure.
    k = int(0.4 * px_mm) | 1
    busy = cv2.blur(((best > lo) & centre).astype(np.float32), (k, k))
    lines_only = cv2.blur((ok & (best > hi)).astype(np.float32), (k, k))
    ok &= (busy - lines_only) < BUSY_MAX
    weak = (ok & (best > lo)).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[ok & (best > hi)])] = True
    keep[0] = False
    line = keep[lab]
    out = np.where(line, ang + 1, 0).astype(np.uint8)
    strength = np.where(line, np.clip(best * 100, 0, 255), 0).astype(np.uint8)
    sl = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0))
    return x0, y0, out[sl], strength[sl], mask[sl]


def noise_level(px_mm, samples=24, seed=1):
    """Median and MAD of the ridge filter's answer on centre pixels of plain mask, from a few
    tiles spread over the board: the yardstick for the line thresholds."""
    H, W = IMG.shape[:2]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(samples * 4):
        x, y = int(rng.integers(0, W - 512)), int(rng.integers(0, H - 512))
        bgr = IMG[y:y + 512, x:x + 512]
        L, chroma, mask, bright = surface(bgr, px_mm)
        if mask.mean() < 0.3:
            continue
        best, ang, centre, aniso = centre_lines(ridge_response(bgr, px_mm))
        m = mask & centre
        m[:48], m[-48:], m[:, :48], m[:, -48:] = False, False, False, False
        vals.append(best[m])
        if len(vals) >= samples:
            break
    v = np.concatenate(vals)
    med = float(np.median(v))
    return med, float(np.median(np.abs(v - med)))


def trace_raster(region, px_mm, lo, hi, workers):
    """Centre-line raster (half size) over `region` = (x0, y0, x1, y1) in half-size pixels."""
    x0, y0, x1, y1 = region
    jobs = [(x, y, min(x + TILE, x1), min(y + TILE, y1), px_mm, lo, hi)
            for y in range(y0, y1, TILE) for x in range(x0, x1, TILE)]
    line = np.zeros((y1 - y0, x1 - x0), np.uint8)
    strength = np.zeros_like(line)
    mask = np.zeros(line.shape, bool)
    with Pool(workers) as pool:
        for tx, ty, o, s, m in pool.imap_unordered(_tile_traces, jobs):
            sl = (slice(ty - y0, ty - y0 + o.shape[0]), slice(tx - x0, tx - x0 + o.shape[1]))
            line[sl], strength[sl], mask[sl] = o, s, m
    return line, strength, mask


# ---------------------------------------------------------------- centre lines to segments
def line_kernel(deg, n):
    """A straight line of n pixels at `deg`, as a structuring element."""
    n |= 1
    k = np.zeros((n, n), np.uint8)
    c = n // 2
    for j in range(-c, c + 1):
        k[int(round(c + j * math.sin(math.radians(deg)))), int(round(c + j * math.cos(math.radians(deg))))] = 1
    return k


def vectorise(line, px_mm, min_mm=0.25, gap_mm=0.15, tol_px=1.5):
    """Centre-line raster to straight segments [(x1, y1, x2, y2, angle_index)] in its pixels.

    Each routing angle is done on its own: gaps along the line are bridged, every connected
    run is one trace piece, and its pixels, sorted along the angle, are cut into straight
    pieces where they wander more than `tol_px` (Douglas-Peucker on the offsets)."""
    from scipy import ndimage
    segs = []
    reach = int(gap_mm * px_mm)
    for i, a in enumerate(ROUTING_DEG):
        m = cv2.morphologyEx((line == i + 1).astype(np.uint8), cv2.MORPH_CLOSE, line_kernel(a, reach))
        n, lab = cv2.connectedComponents(m, connectivity=8)
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        for j, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is None:
                continue
            ys, xs = np.nonzero(lab[sl] == j)
            if len(xs) < min_mm * px_mm * 0.7:
                continue
            xs = xs + sl[1].start
            ys = ys + sl[0].start
            t = xs * c + ys * s
            o = -xs * s + ys * c
            if t.max() - t.min() < min_mm * px_mm:
                continue
            # offsets in bins along the line, then simplified
            step = max(4, int(0.04 * px_mm))
            b = ((t - t.min()) // step).astype(int)
            cnt = np.bincount(b)
            osum = np.bincount(b, o)
            ok = cnt > 0
            tb = (np.nonzero(ok)[0] + 0.5) * step + t.min()
            ob = osum[ok] / cnt[ok]
            tb[0], tb[-1] = t.min(), t.max()
            pts = np.stack([tb, ob], 1).astype(np.float32).reshape(-1, 1, 2)
            simp = cv2.approxPolyDP(pts, tol_px, False)[:, 0, :]
            for (t1, o1), (t2, o2) in zip(simp[:-1], simp[1:]):
                if t2 - t1 < 3:
                    continue
                segs.append((t1 * c - o1 * s, t1 * s + o1 * c, t2 * c - o2 * s, t2 * s + o2 * c, i))
    return segs


def hugs_outline(bright, seg, px_mm, n=9):
    """True if the segment runs beside a bright edge (silkscreen outline, a pad's mask
    opening, a part's edge) on one side for most of its length: relief of the outline, not
    a trace."""
    x1, y1, x2, y2 = seg[:4]
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 1:
        return True
    nx, ny = -(y2 - y1) / L, (x2 - x1) / L
    H, W = bright.shape
    reach = np.arange(2, int(HUG_MM * px_mm) + 1)
    sides = np.zeros((2, n), bool)
    for k, f in enumerate(np.linspace(0.1, 0.9, n)):
        cx, cy = x1 + f * (x2 - x1), y1 + f * (y2 - y1)
        for j, sgn in enumerate((1, -1)):
            xs = np.clip(np.round(cx + sgn * reach * nx).astype(int), 0, W - 1)
            ys = np.clip(np.round(cy + sgn * reach * ny).astype(int), 0, H - 1)
            sides[j, k] = bright[ys, xs].any()
    return sides.mean(axis=1).max() >= HUG_SHARE


def ridge_width(gray, seg, px_mm, n=7, half=None):
    """Width of the bright band across a segment, full width at half its height above the
    darker side, as the median of a few profiles along it. Pixels of `gray`."""
    x1, y1, x2, y2 = seg[:4]
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 1:
        return None
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    nx, ny = -uy, ux
    half = half or int(0.12 * px_mm)
    off = np.arange(-half, half + 1, dtype=np.float32)
    ws = []
    for f in np.linspace(0.15, 0.85, n):
        cx, cy = x1 + f * (x2 - x1), y1 + f * (y2 - y1)
        mx = (cx + off * nx).reshape(1, -1).astype(np.float32)
        my = (cy + off * ny).reshape(1, -1).astype(np.float32)
        p = cv2.remap(gray, mx, my, cv2.INTER_LINEAR)[0]
        k = int(np.argmax(p[half - 4: half + 5])) + half - 4
        base = min(np.median(p[:half // 2]), np.median(p[-half // 2:]))
        top = p[k]
        if top - base < 4:
            continue
        lvl = base + 0.5 * (top - base)
        l = k
        while l > 0 and p[l - 1] >= lvl:
            l -= 1
        r = k
        while r < len(p) - 1 and p[r + 1] >= lvl:
            r += 1
        ws.append(r - l + 1)
    return float(np.median(ws)) / px_mm if ws else None


# ---------------------------------------------------------------- pads and vias
def metal_mask(bgr, px_mm):
    """Exposed metal: pads, leads, solder. Bright like silkscreen, but silkscreen is an even
    matt white, while solder and tin are glossy, with highlights brighter than any silkscreen
    and dark reflections beside them. Decided per bright blob: mostly even and not too bright
    means silkscreen."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * (100 / 255)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    m1 = cv2.blur(L, (3, 3))
    sd = np.sqrt(np.maximum(cv2.blur(L * L, (3, 3)) - m1 * m1, 0))
    even = (m1 > 50) & (sd < 2.0) & (chroma < 8)
    o = max(3, int(0.06 * px_mm) | 1)                   # drop specks, fibres, thin strokes
    bright = cv2.morphologyEx(((L > 42) & (chroma < 16)).astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (o, o)))
    n, lab_ = cv2.connectedComponents(bright, connectivity=8)
    if n < 2:
        return np.zeros(L.shape, bool)
    flat = lab_.ravel()
    cnt = np.bincount(flat, minlength=n).astype(np.float32) + 1e-6
    even_f = np.bincount(flat, even.ravel(), minlength=n) / cnt
    hi_f = np.bincount(flat, (L > 93).ravel(), minlength=n) / cnt
    metal = (hi_f > 0.03) | (even_f < 0.4)
    metal[0] = False
    # one pad is often seen in pieces (solder, flux and dust on it): close small gaps
    c = max(3, int(PAD_FUSE_MM * px_mm) | 1)
    return cv2.morphologyEx(metal[lab_].astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c, c))) > 0


def _tile_nodes(args):
    """One tile: metal raster and via candidates in its core."""
    x0, y0, x1, y1, px_mm = args
    H, W = IMG.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0 - MARGIN), max(0, y0 - MARGIN), min(W, x1 + MARGIN), min(H, y1 + MARGIN)
    bgr = IMG[Y0:Y1, X0:X1]
    metal = metal_mask(bgr, px_mm)
    vias = find_vias(bgr, px_mm, surface(bgr, px_mm)[2] & ~metal)
    vias = [(x + X0, y + Y0, r, k) for x, y, r, k in vias if x0 <= x + X0 < x1 and y0 <= y + Y0 < y1]
    return x0, y0, metal[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0], vias


def find_vias(bgr, px_mm, mask=None, d_mm=(0.13, 0.5)):
    """Vias on the mask: round holes 0.13-0.5 mm across. A tented or plugged via is a small
    dish in the mask, a dark disc with a thin rim that catches the light, often only on the
    lit side; on locally normalised lightness that rim is a circle the gradient Hough
    transform finds well. Candidates count only on plain mask, with the inside darker than
    the rim. Returns [(x, y, r_px, kind)]."""
    g = bgr.astype(np.float32).mean(axis=2)
    if mask is None:
        mask = surface(bgr, px_mm)[2]
    bg = 0.2 * px_mm
    d = g - cv2.GaussianBlur(g, (0, 0), bg)
    local = d / (np.sqrt(cv2.GaussianBlur(d * d, (0, 0), bg)) + 2.0)
    u8 = cv2.GaussianBlur(np.clip(local * 40 + 128, 0, 255).astype(np.uint8), (0, 0), 1.2)
    r0, r1 = d_mm[0] * px_mm / 2, d_mm[1] * px_mm / 2
    c = cv2.HoughCircles(u8, cv2.HOUGH_GRADIENT_ALT, dp=1.0, minDist=r0 * 1.5, param1=60,
                         param2=VIA_ROUND, minRadius=int(r0), maxRadius=int(r1))
    out = []
    if c is None:
        return out
    H, W = g.shape
    for x, y, r in c[0]:
        xi, yi = int(round(x)), int(round(y))
        R = int(r * 1.6) + 2
        if xi < R or yi < R or xi >= W - R or yi >= H - R or not mask[yi, xi]:
            continue
        win = local[yi - R:yi + R + 1, xi - R:xi + R + 1]
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        dd = np.hypot(xx - (x - xi), yy - (y - yi))
        inner = np.median(win[dd <= 0.6 * r])
        rim = np.percentile(win[np.abs(dd - r) <= 1.5], 75)
        if rim - inner < VIA_CONTRAST:
            continue
        out.append((xi, yi, float(r), 'dark'))
    return out


VIA_ROUND = 0.6                         # Hough "perfectness" of the via's rim (0-1)
VIA_RING_SD = 7.0                       # the mask around a via is smooth
VIA_CONTRAST = 1.0                      # rim minus inside, in local contrast units


def node_rasters(region, px_mm, workers):
    """Metal raster and vias over `region` (half-size pixels)."""
    x0, y0, x1, y1 = region
    jobs = [(x, y, min(x + TILE, x1), min(y + TILE, y1), px_mm)
            for y in range(y0, y1, TILE) for x in range(x0, x1, TILE)]
    metal = np.zeros((y1 - y0, x1 - x0), bool)
    vias = []
    with Pool(workers) as pool:
        for tx, ty, m, v in pool.imap_unordered(_tile_nodes, jobs):
            metal[ty - y0:ty - y0 + m.shape[0], tx - x0:tx - x0 + m.shape[1]] = m
            vias += v
    # a via found twice where tiles overlap is kept once
    vias.sort()
    keep = []
    for v in vias:
        if all(math.hypot(v[0] - k[0], v[1] - k[1]) > 4 for k in keep[-50:]):
            keep.append(v)
    return metal, keep


# ---------------------------------------------------------------- connectivity
def connect(shape, segs, widths, pads, vias, px_mm, reach_mm=END_REACH_MM, keep_out=None):
    """Draw everything into one raster and label it: every connected piece is a group.

    A trace's ends reach a little further than seen (`reach_mm`), since the last bit before a
    pad or a bend is lost in the margin around bright things and in the bend itself."""
    r = int(reach_mm * px_mm)
    R = np.zeros(shape, np.uint8)
    for (x1, y1, x2, y2, _), w in zip(segs, widths):
        L = math.hypot(x2 - x1, y2 - y1) or 1
        ux, uy = (x2 - x1) / L * r, (y2 - y1) / L * r
        t = max(2, int(round((w or 0.08) * px_mm * 0.6)))
        cv2.line(R, (int(round(x1 - ux)), int(round(y1 - uy))), (int(round(x2 + ux)), int(round(y2 + uy))), 1, t)
    R[pads > 0] = 1
    for x, y, rv, _ in vias:
        cv2.circle(R, (int(x), int(y)), int(rv + r), 1, -1)
    if keep_out is not None:
        pass
    n, lab = cv2.connectedComponents(R, connectivity=8)
    return n, lab


def pad_list(pad_lab, n):
    """Pads from the labelled metal raster: centre, size and angle of each blob."""
    from scipy import ndimage
    out = []
    for j, sl in enumerate(ndimage.find_objects(pad_lab), start=1):
        if sl is None:
            continue
        ys, xs = np.nonzero(pad_lab[sl] == j)
        if len(xs) < 50:
            continue
        pts = np.stack([xs + sl[1].start, ys + sl[0].start], 1).astype(np.float32)
        (cx, cy), (w, h), a = cv2.minAreaRect(pts)
        out.append(dict(id=j, x=float(cx), y=float(cy), w=float(w), h=float(h), angle=float(a), area=int(len(xs))))
    return out


def body_mask(parts_json, region, shape, px_mm_full=PX_MM_FULL, shrink_mm=0.15):
    """Part bodies (from find_parts.py's JSON) as a half-size raster over `region`: their
    tops are not solder mask, and markings on them look like traces and vias."""
    m = np.zeros(shape, np.uint8)
    parts = json.load(open(parts_json))['parts']
    for p in parts:
        w, h = p.get('w_mm') or 0, p.get('h_mm') or 0
        if w <= 2 * shrink_mm or h <= 2 * shrink_mm:
            continue
        c = ((p['x_mm'] * px_mm_full - 0.5) / 2 - region[0], (p['y_mm'] * px_mm_full - 0.5) / 2 - region[1])
        sz = ((w - 2 * shrink_mm) * px_mm_full / 2, (h - 2 * shrink_mm) * px_mm_full / 2)
        box = cv2.boxPoints((c, sz, p.get('angle_deg') or 0)).astype(np.int32)
        cv2.fillConvexPoly(m, box, 1)
    return m > 0


def group_colours(n, seed=7):
    rng = np.random.default_rng(seed)
    c = rng.integers(60, 256, (n, 3)).astype(np.uint8)
    c[0] = 0
    return c


# ---------------------------------------------------------------- main
def run(path, out_dir, side, region_full=None, workers=8, px_mm_full=PX_MM_FULL, tall=None, parts=None, log=print):
    """Everything for one side (or a region of it, in full-size pixels). Returns the result
    dict that is also written as copper_<side>.json."""
    global IMG
    t0 = time.time()
    IMG = load_half(path)
    H, W = IMG.shape[:2]
    px_mm = px_mm_full / 2
    log(f"{path}: {W} x {H} at half size, {time.time() - t0:.0f} s")
    if region_full:
        x0, y0, x1, y1 = (int(v) // 2 for v in region_full)
        region = (max(0, x0), max(0, y0), min(W, x1), min(H, y1))
    else:
        region = (0, 0, W, H)
    med, mad = noise_level(px_mm)
    lo, hi = med + LO_MAD * mad, med + HI_MAD * mad
    log(f"ridge noise: median {med:.4f}, MAD {mad:.4f}; levels {lo:.3f} / {hi:.3f}")
    line, strength, mask = trace_raster(region, px_mm, lo, hi, workers)
    keep_out = np.zeros(line.shape, bool)
    if tall is not None:                                 # tall parts' tops aren't mask
        keep_out |= tall[region[1]:region[3], region[0]:region[2]]
    if parts:
        keep_out |= body_mask(parts, region, line.shape, px_mm_full)
    line[keep_out] = 0
    mask &= ~keep_out
    log(f"centre lines: {int((line > 0).sum())} px, {time.time() - t0:.0f} s")
    segs = vectorise(line, px_mm)
    sub = IMG[region[1]:region[3], region[0]:region[2]]
    bright = surface(sub, px_mm)[3]
    n0 = len(segs)
    segs = [sg for sg in segs if not hugs_outline(bright, sg, px_mm)]
    log(f"segments beside outlines dropped: {n0 - len(segs)}")
    del bright
    gray = sub.astype(np.float32).mean(axis=2)
    widths = [ridge_width(gray, s, px_mm) for s in segs]
    log(f"segments: {len(segs)}, {time.time() - t0:.0f} s")
    metal, vias = node_rasters(region, px_mm, workers)
    vias = [(x - region[0], y - region[1], r, k) for x, y, r, k in vias]
    if tall is not None:
        metal &= ~tall[region[1]:region[3], region[0]:region[2]]
    vias = [v for v in vias if not keep_out[v[1], v[0]]]
    n_p, pad_lab = cv2.connectedComponents(metal.astype(np.uint8), connectivity=8)
    pads = pad_list(pad_lab, n_p)
    big = np.zeros(n_p, bool)
    big[[p['id'] for p in pads]] = True
    pad_raster = big[pad_lab]
    log(f"pads: {len(pads)}, vias: {len(vias)}, {time.time() - t0:.0f} s")
    n, lab = connect(line.shape, segs, widths, pad_raster, vias, px_mm)
    return dict(region=region, segs=segs, widths=widths, pads=pads, vias=vias, lab=lab, n=n,
                pad_lab=pad_lab, line=line, mask=mask, px_mm=px_mm, t0=t0)


def report(res, side, image, px_mm_full=PX_MM_FULL, min_lonely_mm=1.0):
    """The result as the shared JSON layout (full-size pixels to side millimetres)."""
    rx, ry = res['region'][:2]
    lab, segs, widths = res['lab'], res['segs'], res['widths']
    px_mm = res['px_mm']
    H, W = lab.shape

    def mm(x, y):
        return round(float(2 * (x + rx) + 0.5) / px_mm_full, 4), round(float(2 * (y + ry) + 0.5) / px_mm_full, 4)

    def label_at(x, y, r=2):
        xi, yi = int(round(x)), int(round(y))
        win = lab[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1]
        v = win[win > 0]
        return int(np.bincount(v).argmax()) if v.size else 0

    seg_group = [label_at((s[0] + s[2]) / 2, (s[1] + s[3]) / 2) for s in segs]
    pad_group = [label_at(p['x'], p['y'], 4) for p in res['pads']]
    via_group = [label_at(v[0], v[1]) for v in res['vias']]
    n = res['n']
    n_t = np.bincount(seg_group, minlength=n)
    n_p = np.bincount(pad_group, minlength=n) if pad_group else np.zeros(n, int)
    n_v = np.bincount(via_group, minlength=n) if via_group else np.zeros(n, int)
    seg_len = [math.hypot(s[2] - s[0], s[3] - s[1]) / px_mm for s in segs]
    length = np.bincount(seg_group, seg_len, minlength=n)
    lonely = (n_p == 0) & (n_v == 0) & (length < min_lonely_mm)     # grain, marking, dust
    # ends: a segment end that meets no other segment
    ids = np.zeros((H, W), np.float32)
    for i, (x1, y1, x2, y2, _) in enumerate(segs):
        cv2.line(ids, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), float(i + 1), 3)
    pad_r = res['pad_lab'] > 0
    reach = int(0.08 * px_mm)
    reach_node = int(END_REACH_MM * px_mm)
    via_xy = np.array([(v[0], v[1], v[2]) for v in res['vias']], np.float32).reshape(-1, 3)
    tracks, ends = [], []
    for i, ((x1, y1, x2, y2, a), w, g) in enumerate(zip(segs, widths, seg_group)):
        if lonely[g]:
            continue
        p1, p2 = mm(x1, y1), mm(x2, y2)
        tracks.append(dict(x1_mm=p1[0], y1_mm=p1[1], x2_mm=p2[0], y2_mm=p2[1],
                           width_mm=round(w, 3) if w else None, group=g))
        for (x, y), pm in (((x1, y1), p1), ((x2, y2), p2)):
            xi, yi = int(round(x)), int(round(y))
            win = ids[max(0, yi - reach):yi + reach + 1, max(0, xi - reach):xi + reach + 1]
            if np.any((win > 0) & (win != i + 1)):
                continue                                           # a bend or a junction
            kind = 'open'
            if pad_r[max(0, yi - reach_node):yi + reach_node + 1, max(0, xi - reach_node):xi + reach_node + 1].any():
                kind = 'pad'
            elif len(via_xy) and (np.hypot(via_xy[:, 0] - x, via_xy[:, 1] - y) < via_xy[:, 2] + reach_node).any():
                kind = 'via'
            ends.append(dict(x_mm=pm[0], y_mm=pm[1], kind=kind, group=g))
    pads = []
    for p, g in zip(res['pads'], pad_group):
        c = mm(p['x'], p['y'])
        pads.append(dict(x_mm=c[0], y_mm=c[1], w_mm=round(2 * p['w'] / px_mm_full, 3),
                         h_mm=round(2 * p['h'] / px_mm_full, 3), angle_deg=round(p['angle'], 1), group=g))
    vias = []
    for v, g in zip(res['vias'], via_group):
        c = mm(v[0], v[1])
        vias.append(dict(x_mm=c[0], y_mm=c[1], d_mm=round(4 * v[2] / px_mm_full, 3), kind=v[3], group=g))
    groups = []
    for g in range(1, n):
        if n_t[g] + n_p[g] + n_v[g] == 0 or lonely[g]:
            continue
        groups.append(dict(id=g, tracks=int(n_t[g]), pads=int(n_p[g]), vias=int(n_v[g]),
                           length_mm=round(float(length[g]), 2)))
    return dict(side=side, image=image, px_per_mm=px_mm_full,
                region_px=[2 * res['region'][0], 2 * res['region'][1], 2 * res['region'][2], 2 * res['region'][3]],
                tracks=tracks, zones=[], ends=ends, pads=pads, vias=vias, groups=groups,
                dropped_lonely_tracks=int(sum(1 for g in seg_group if lonely[g])))


def overlay(res, rep, out, max_w=6000, px_mm_full=PX_MM_FULL):
    """The region with the kept tracks, pads and vias, one colour per group."""
    rx0, ry0, rx1, ry1 = res['region']
    img = (IMG[ry0:ry1, rx0:rx1] * 0.7).astype(np.uint8)
    col = group_colours(res['n'])
    lab = res['lab']
    keep = np.zeros(res['n'], bool)
    keep[[g['id'] for g in rep['groups']]] = True
    m = (res['pad_lab'] > 0) & keep[lab]
    img[m] = (0.35 * img[m] + 0.65 * col[lab[m]]).astype(np.uint8)

    def px(x, y):
        return int(round((x * px_mm_full - 0.5) / 2 - rx0)), int(round((y * px_mm_full - 0.5) / 2 - ry0))

    for t in rep['tracks']:
        c = tuple(int(v) for v in col[t['group']])
        cv2.line(img, px(t['x1_mm'], t['y1_mm']), px(t['x2_mm'], t['y2_mm']), c, 3)
    for v in rep['vias']:
        cv2.circle(img, px(v['x_mm'], v['y_mm']), int(v['d_mm'] * px_mm_full / 4) + 1,
                   tuple(int(c) for c in col[v['group']]), 2)
    for e in rep['ends']:
        if e['kind'] == 'open':
            cv2.drawMarker(img, px(e['x_mm'], e['y_mm']), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 9, 1)
    s = min(1.0, max_w / img.shape[1])
    cv2.imwrite(out, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('scan')
    ap.add_argument('out_dir')
    ap.add_argument('--side', required=True, choices=['front', 'back'])
    ap.add_argument('--region', help='X0,Y0,X1,Y1 in full-size pixels (default: everything)')
    ap.add_argument('--px-mm', type=float, default=PX_MM_FULL)
    ap.add_argument('--tall', help='.npy bool mask of tall parts at half size, to skip their tops')
    ap.add_argument('--parts', help="find_parts.py's JSON for this side: skip part bodies")
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--tag', default='', help='suffix for the output names')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    region = tuple(int(v) for v in a.region.split(',')) if a.region else None
    tall = np.load(a.tall) if a.tall else None
    res = run(a.scan, a.out_dir, a.side, region, a.workers, a.px_mm, tall, a.parts)
    rep = report(res, a.side, os.path.basename(a.scan), a.px_mm)
    base = os.path.join(a.out_dir, f"copper_{a.side}{a.tag}")
    with open(base + '.json', 'w') as f:
        json.dump(rep, f)
    overlay(res, rep, base + '_overlay.jpg')
    sizes = sorted((g['tracks'] + g['pads'] + g['vias'] for g in rep['groups']), reverse=True)
    print(f"{len(rep['tracks'])} tracks ({sum(math.hypot(t['x2_mm'] - t['x1_mm'], t['y2_mm'] - t['y1_mm']) for t in rep['tracks']):.0f} mm), "
          f"{len(rep['pads'])} pads, {len(rep['vias'])} vias, {len(rep['groups'])} groups "
          f"(largest {sizes[:8]}), {rep['dropped_lonely_tracks']} lonely short tracks dropped, "
          f"{time.time() - res['t0']:.0f} s")


if __name__ == '__main__':
    main()
