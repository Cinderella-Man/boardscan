#!/usr/bin/env python3
"""Find the copper on one outer layer of a scanned board and join it into partial nets.

  find_copper.py SCAN.jpg OUT_DIR --side front|back [--region X0,Y0,X1,Y1] [--tall MASK.npy]
                 [--parts PARTS.json] [--outline SIDES.json] [--cache] [--dots]
                 [--confirmed MATCH.json] [--workers 8]
  find_copper.py match COPPER_FRONT.json COPPER_BACK.json SIDES.json OUT.json
  find_copper.py parts COPPER.json PARTS.json OUT.json [X0,Y0,X1,Y1 mm]

SCAN.jpg is one side of the board, squared (square.py) and at full size (about 4 µm per pixel).
Everything is worked out at half size (about 8 µm per pixel), which still puts 5-7 pixels across
a trace's crest. Coordinates in the output are "side millimetres": full-size pixels of SCAN.jpg
divided by --px-mm, x right, y down, from the image's top-left corner.

What it finds, and how (docs/copper.md has the numbers and the reasons):
- Traces. Under black solder mask a trace isn't a different colour: it is a ridge of about
  0.03 mm in the mask, and its crest catches the side light. A ridge filter at each routing angle
  (0, 45, 90, 135 degrees), non-maximum suppression and hysteresis on the filter's own noise level
  give centre lines, which are straightened into segments with the crest's width. A wider
  trace shows both edges: parallel pairs closer than 0.15 mm become one segment with the gap as
  width. Lines that hug outlines, cross other lines, bridge two traces or sit on a via's rim are
  not copper.
- Pads: bright blobs that are glossy (silkscreen is an even matt white), at least 0.15 mm wide.
- Vias: round rims on the mask (gradient Hough transform), darker inside than around. --dots
  also collects plain dark dots as candidates; they count as vias where the other side
  confirms them (`match`, then --confirmed).
- Groups: union-find over segments, pads and vias. Bends join two ends, T-joins are limited, a
  trace end reaches 0.2 mm into a pad or via, a trace that passes a via doesn't join it. A group
  ends where the copper goes under a part, under silkscreen at an angle, or into the board.
- `match`: vias seen at the same place on both sides (through the registration of the sides),
  and the dark-dot via candidates (--dots) that the other side confirms (read back with --confirmed).
- `parts`: per pin of find_parts.py's parts, the vias beside it and the other parts' pins that
  the same track group reaches.

Outputs in OUT_DIR, named copper_<side>.*: the JSON (tracks, zones (empty: pours don't show),
ends, pads, vias, pad_vias, groups, via_candidates) and an overlay picture with one colour per
group.

What it can't see: anything under parts, the inner layers, and copper pours.
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool

import cv2
import numpy as np

PX_MM_FULL = 252.2                      # full-size pixels per mm (PCIe fingers, 1.00 mm pitch)
ROUTING_DEG = (0, 45, 90, 135)          # boards are routed almost only at these angles
LO_MAD, HI_MAD = 5.0, 10.0              # ridge levels: median + this many spreads of plain mask
BUSY_MAX = 0.10                         # share of stray ridge pixels that marks texture, not mask
PAD_MIN_MM, PAD_MIN_AREA_MM2 = 0.15, 0.03  # smaller bright blobs are dust or glints
PAD_MAX_ASPECT = 7.0                    # thinner and longer than this: a silkscreen line
PAD_MIN_FILL = 0.6                      # share of its rectangle a pad fills (a round one 0.79)
PAD_MAX_MM = 8.0                        # longer ones are outlines or labels
PAD_FUSE_MM = 0.08                      # gaps this small inside one pad are closed
COPPER_CHROMA = 20                      # exposed copper is this colourful (mask is under 10)
MASK_L_MAX = 48                         # plain mask is darker than this (L 3-20 front, up to 40 back)
NEAR_BRIGHT_MM = 0.14                   # no trace search this close to silkscreen, pads, parts
HUG_MM, HUG_SHARE = 0.25, 0.7           # a line this close beside a bright edge, most of its length, is an outline
UNCROSS_MANY = 4                        # a line crossing this many others is an outline or a seam
CROSS_END_MM = 0.08                     # crossings closer than this to an end are joints, not crossings
FLANK_MM = 0.15                         # parallel ridges closer than this are one trace's two edges
JOIN_OFFSET_MM = 0.05                    # two pieces this far apart across their line can still be one trace
GAP_MM = 0.35                           # and for this long anywhere else (dust, a faint stretch)
CORNER_MM = 0.12                        # a bend's halves may stop this short of the corner
SILK_GAP_MM = 0.6                       # a trace may vanish under silkscreen for this long
TEE_MIN_MM = 0.5                        # shorter pieces don't make T-joins
EDGE_TEES = 3                           # a line this many traces end on is an edge: dropped
MAX_TEES = 2                            # a line this many trace ends land on takes no T-joins
HOLE_MIN_MM = 0.25                      # find_holes.py gives the drill; the via's ring is wider
CONFIRM_MM = 0.12                       # a dark dot is a via if the other side has one this close
THROUGH_MM = 0.25                       # a back via this close to a front via (registered) is the same hole
OUTLINE_MARGIN_MM = 0.3                 # tracks and vias this close to the board edge are dropped
BODY_SHRINK_MM = 0.15                   # part boxes are shrunk this much (they include the pads)
BODY_MAX_ASPECT = 10                    # longer, thinner 'parts' (the card edge) aren't bodies
PAD_VIA_MM = 0.3                        # vias this close to a pad are listed with it (pad_vias)
DISH_MM = 0.55                          # pieces tangent to a via within this are its dish's rim
RIM_MM = 0.3                            # short lines centred this close to a via are its rim
PASS_MIN_MM = 0.6                       # only lines this long can show that a via is false
END_ZONE_MM = 0.3                       # a track joins pads and vias under this much of its ends
JOIN_MM = 0.05                          # a trace end reaches this far to another trace (bends)
END_REACH_MM = 0.2                      # a trace end reaches this far to a pad, via or another trace
TILE, MARGIN = 2048, 96                 # half-size tile and its overlap

DEBUG_JOINS = None                      # a list here collects every join (why, a, b)
IMG = None                              # the half-size scan, shared with worker processes


# ---------------------------------------------------------------- reading
def load_half(path):
    """The scan at half size (BGR). JPEG decoders halve while decoding, which is fast."""
    im = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)
    if im is None:
        raise SystemExit(f"can't read {path}")
    return im


# ---------------------------------------------------------------- surface classes
def surface(bgr, px_mm):
    """Per pixel: lightness L (0-100), chroma, and where the plain solder mask is.

    Plain mask is dark and colourless around (a trace's ridge averages away). Anything as
    bright as silkscreen, pads or light parts, and exposed copper, is excluded with a small
    margin, since their edges are ridges too."""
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
    # exposed copper (drain tabs, the side strips of power MOSFETs, hole rings) is orange, not
    # bright, but its edges are steps just the same
    copper = cv2.morphologyEx(((chroma > COPPER_CHROMA) & (L > 20)).astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (o, o))) > 0
    near_bright = cv2.dilate((bright | copper).astype(np.uint8),
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    mask = (cv2.GaussianBlur(L, (0, 0), s) < MASK_L_MAX) & (cv2.GaussianBlur(chroma, (0, 0), s) < 15) & ~near_bright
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


def crossings(segs, end_px, cell=256, pairs_out=None):
    """How many other segments cross each segment's interior (both more than `end_px` from
    their ends). Copper on one layer can't cross itself, so a line that cuts across others is
    an outline, a seam or a part's edge, not a trace."""
    a = np.array([s[:4] for s in segs], np.float64).reshape(-1, 4)
    n = len(a)
    cnt = np.zeros(n, int)
    if n < 2:
        return cnt
    lo = np.floor(np.minimum(a[:, :2], a[:, 2:]) / cell).astype(int)
    hi = np.floor(np.maximum(a[:, :2], a[:, 2:]) / cell).astype(int)
    buckets = {}
    for i in range(n):
        for cx in range(lo[i, 0], hi[i, 0] + 1):
            for cy in range(lo[i, 1], hi[i, 1] + 1):
                buckets.setdefault((cx, cy), []).append(i)
    pairs = set()
    for members in buckets.values():
        m = len(members)
        for x in range(m):
            for y in range(x + 1, m):
                pairs.add((members[x], members[y]))
    if not pairs:
        return cnt
    pi = np.array(list(pairs))
    p, q = a[pi[:, 0]], a[pi[:, 1]]
    r = p[:, 2:] - p[:, :2]
    s_ = q[:, 2:] - q[:, :2]
    den = r[:, 0] * s_[:, 1] - r[:, 1] * s_[:, 0]
    ok = np.abs(den) > 1e-9
    qp = q[:, :2] - p[:, :2]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (qp[:, 0] * s_[:, 1] - qp[:, 1] * s_[:, 0]) / den
        u = (qp[:, 0] * r[:, 1] - qp[:, 1] * r[:, 0]) / den
    lr, ls = np.hypot(*r.T), np.hypot(*s_.T)
    hit = ok & (t * lr > end_px) & ((1 - t) * lr > end_px) & (u * ls > end_px) & ((1 - u) * ls > end_px)
    np.add.at(cnt, pi[hit, 0], 1)
    np.add.at(cnt, pi[hit, 1], 1)
    if pairs_out is not None:
        pairs_out.extend(map(tuple, pi[hit]))
    return cnt


def uncross(segs, end_px):  # -> indices of the segments kept
    """Drop lines that cross others: first those crossing UNCROSS_MANY or more (counted again
    after each round, since a false line's victims are then free), then, of every remaining
    crossing pair, the shorter line."""
    idx = list(range(len(segs)))
    while True:                                # outlines and seams cut across many lines
        c = crossings([segs[i] for i in idx], end_px)
        if not len(c) or c.max() < UNCROSS_MANY:
            break
        idx = [i for i, n in zip(idx, c) if n < UNCROSS_MANY]
    # the rest one crossing at a time, the shorter line goes: a fibre or a speck across a
    # long trace must not take the trace with it
    length = {i: math.hypot(segs[i][2] - segs[i][0], segs[i][3] - segs[i][1]) for i in idx}
    while True:
        pairs = []
        crossings([segs[i] for i in idx], end_px, pairs_out=pairs)
        if not pairs:
            break
        drop = set()
        for a, b in sorted(pairs, key=lambda ab: min(length[idx[ab[0]]], length[idx[ab[1]]])):
            i, j = idx[a], idx[b]
            if i in drop or j in drop:
                continue
            drop.add(i if length[i] < length[j] else j)
        idx = [i for i in idx if i not in drop]
    return idx


def join_across(segs, bright, px_mm, gap_mm=SILK_GAP_MM):
    """Pairs (i, j) of segments at the same angle and on the same line whose facing ends are
    at most `gap_mm` apart with silkscreen (or other bright print) in between: one trace that
    passes under a silkscreen line, which hides its relief."""
    by_angle = {}
    for i, sg in enumerate(segs):
        by_angle.setdefault(sg[4], []).append(i)
    H, W = bright.shape if bright is not None else (1 << 30, 1 << 30)
    pairs = []
    for a, idx in by_angle.items():
        c, s_ = math.cos(math.radians(ROUTING_DEG[a])), math.sin(math.radians(ROUTING_DEG[a]))
        A = np.array([segs[i][:4] for i in idx])
        t1, t2 = A[:, 0] * c + A[:, 1] * s_, A[:, 2] * c + A[:, 3] * s_
        o = (-A[:, 0] * s_ + A[:, 1] * c + -A[:, 2] * s_ + A[:, 3] * c) / 2
        lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
        order = np.argsort(o)
        for k, ii in enumerate(order):
            for jj in order[k + 1:]:
                if o[jj] - o[ii] > JOIN_OFFSET_MM * px_mm:
                    break
                for p_, q_ in ((ii, jj), (jj, ii)):
                    g = lo[q_] - hi[p_]
                    if 1 < g <= gap_mm * px_mm:
                        ts = np.linspace(hi[p_], lo[q_], 12)[1:-1]
                        oo = (o[ii] + o[jj]) / 2
                        xs = np.clip(np.round(ts * c - oo * s_).astype(int), 0, W - 1)
                        ys = np.clip(np.round(ts * s_ + oo * c).astype(int), 0, H - 1)
                        if bright is None or bright[ys, xs].mean() >= 0.3:
                            pairs.append((idx[p_], idx[q_]))
    return pairs


def merge_flanks(segs, widths, px_mm, max_mm=None):
    """A trace wider than about 0.07 mm shows both its edges as two parallel ridges, 0.06-0.13
    mm apart. Parallel pairs closer than FLANK_MM (well under the 0.21 mm pitch of a
    differential pair) that overlap along most of the shorter one become one segment down the
    middle, as long as both together, with the gap between the ridges (plus 0.02 mm) as its
    width. Returns new (segs, widths)."""
    from scipy.spatial import cKDTree
    max_px = (max_mm or FLANK_MM) * px_mm
    n = len(segs)
    if n < 2:
        return segs, widths
    A = np.array([sg[:4] for sg in segs], float)
    L = np.hypot(A[:, 2] - A[:, 0], A[:, 3] - A[:, 1])
    tree = cKDTree((A[:, :2] + A[:, 2:]) / 2)
    cand = []
    for i in range(n):
        a = segs[i][4]
        c, s_ = math.cos(math.radians(ROUTING_DEG[a])), math.sin(math.radians(ROUTING_DEG[a]))
        ti = sorted((A[i, 0] * c + A[i, 1] * s_, A[i, 2] * c + A[i, 3] * s_))
        oi = (-(A[i, 0] + A[i, 2]) * s_ + (A[i, 1] + A[i, 3]) * c) / 2
        for j in tree.query_ball_point((A[i, :2] + A[i, 2:]) / 2, L[i] / 2 + L.max() / 2 + max_px):
            if j <= i or segs[j][4] != a:
                continue
            tj = sorted((A[j, 0] * c + A[j, 1] * s_, A[j, 2] * c + A[j, 3] * s_))
            oj = (-(A[j, 0] + A[j, 2]) * s_ + (A[j, 1] + A[j, 3]) * c) / 2
            ov = min(ti[1], tj[1]) - max(ti[0], tj[0])
            if abs(oi - oj) <= max_px and ov >= 0.5 * min(L[i], L[j]):
                cand.append((abs(oi - oj), i, j, ti, tj, oi, oj, c, s_))
    used, out_s, out_w = set(), [], []
    for d, i, j, ti, tj, oi, oj, c, s_ in sorted(cand):
        if i in used or j in used:
            continue
        used |= {i, j}
        t0, t1, o = min(ti[0], tj[0]), max(ti[1], tj[1]), (oi + oj) / 2
        out_s.append((t0 * c - o * s_, t0 * s_ + o * c, t1 * c - o * s_, t1 * s_ + o * c, segs[i][4]))
        out_w.append(d / px_mm + 0.02)
    for i in range(n):
        if i not in used:
            out_s.append(segs[i])
            out_w.append(widths[i])
    return out_s, out_w


def corner_joins(segs, bright, px_mm):
    """Bends whose two halves stop short of the corner, and traces that turn under
    silkscreen: two free ends of segments at different angles whose lines meet just ahead of
    both ends (within CORNER_MM, or SILK_GAP_MM when the way to the corner is mostly under
    bright print). Only mutual best pairs. Returns the missing pieces as new segments, end ->
    corner -> end, and the pairs of segment indices to join (corners can be too tight for the
    bend rule, which wants exactly two ends in one spot)."""
    from scipy.spatial import cKDTree
    n = len(segs)
    if n < 2:
        return [], []
    A = np.array([sg[:4] for sg in segs], float)
    E = np.concatenate([A[:, :2], A[:, 2:]])
    owner = np.concatenate([np.arange(n), np.arange(n)])
    d = A[:, 2:] - A[:, :2]
    L = np.hypot(d[:, 0], d[:, 1]) + 1e-9
    u = d / L[:, None]
    out_dir = np.concatenate([-u, u])                        # pointing out of the segment
    tree = cKDTree(E)
    join_px = JOIN_MM * px_mm + 1.5
    free = np.array([len(tree.query_ball_point(E[k], join_px)) == 1 for k in range(2 * n)])
    H, W = bright.shape
    near, far = CORNER_MM * px_mm, SILK_GAP_MM * px_mm

    def under_print(p, q):
        ts = np.linspace(0, 1, 8)[1:-1]
        xs = np.clip(np.round(p[0] + (q[0] - p[0]) * ts).astype(int), 0, W - 1)
        ys = np.clip(np.round(p[1] + (q[1] - p[1]) * ts).astype(int), 0, H - 1)
        return bright[ys, xs].mean() >= 0.5

    cand = {}
    for i, j in tree.query_pairs(2 * far):
        if not (free[i] and free[j]) or owner[i] == owner[j] or segs[owner[i]][4] == segs[owner[j]][4]:
            continue
        a, b = out_dir[i], out_dir[j]
        den = a[0] * b[1] - a[1] * b[0]
        if abs(den) < 1e-6:
            continue
        w = E[j] - E[i]
        ti = (w[0] * b[1] - w[1] * b[0]) / den                # corner = E[i] + ti a = E[j] + tj b
        tj = (w[0] * a[1] - w[1] * a[0]) / den
        if ti < -near or tj < -near:
            continue                                          # the corner is well behind an end
        # (an end may overshoot the corner a little; then the piece goes back to it)
        X = E[i] + ti * a
        ok = (abs(ti) <= near and abs(tj) <= near) or (
            ti <= far and tj <= far and (ti <= near or under_print(E[i], X)) and (tj <= near or under_print(E[j], X)))
        if ok:
            cost = abs(ti) + abs(tj)
            for k, other in ((i, j), (j, i)):
                if k not in cand or cost < cand[k][0]:
                    cand[k] = (cost, other, X)
    new, joins = [], []
    for k, (cost, other, X) in cand.items():
        if k < other and other in cand and cand[other][1] == k:      # mutual best
            joins.append((int(owner[k]), int(owner[other])))
            for e in (k, other):
                if math.hypot(*(X - E[e])) > 1:
                    joins.append((int(owner[e]), n + len(new)))
                    new.append((E[e][0], E[e][1], X[0], X[1], segs[owner[e]][4]))
    return new, joins


def bridges(segs, px_mm, cell=256):
    """Segments whose both ends land on the body of other segments (T at both ends): a speck
    or fibre lying across two neighbouring traces, which would join them; and segments that
    several others end on. Real routing meets other copper end to end (bends) or at pads and
    vias, seldom T to T."""
    a = np.array([s[:4] for s in segs], np.float64).reshape(-1, 4)
    n = len(a)
    if n < 2:
        return []
    near, inner = (JOIN_MM + 0.03) * px_mm, CROSS_END_MM * px_mm
    buckets = {}
    lo = np.floor(np.minimum(a[:, :2], a[:, 2:]) / cell).astype(int) - 1
    hi = np.floor(np.maximum(a[:, :2], a[:, 2:]) / cell).astype(int) + 1
    for i in range(n):
        for cx in range(lo[i, 0], hi[i, 0] + 1):
            for cy in range(lo[i, 1], hi[i, 1] + 1):
                buckets.setdefault((cx, cy), []).append(i)
    d = a[:, 2:] - a[:, :2]
    L = np.hypot(d[:, 0], d[:, 1]) + 1e-9
    ang = np.array([s[4] for s in segs])
    tees = np.zeros(n, int)                     # ends of this segment that land on another's body
    received = np.zeros(n, int)                 # other segments' ends that land on this one's body
    for i in range(n):
        for e in (a[i, :2], a[i, 2:]):
            cand = np.array([j for j in buckets.get((int(e[0] // cell), int(e[1] // cell)), []) if j != i])
            if not len(cand):
                continue
            t = ((e - a[cand, :2]) * d[cand]).sum(1) / L[cand]          # along, in pixels
            off = np.abs((e[0] - a[cand, 0]) * d[cand, 1] - (e[1] - a[cand, 1]) * d[cand, 0]) / L[cand]
            on = cand[(off < near) & (t > inner) & (t < L[cand] - inner)]
            on = on[ang[on] != ang[i]]                 # beside a parallel line: its other flank
            if len(on):
                tees[i] += 1
                received[on] += 1
    # a line with several traces ending on it is the edge of something (a package, a pour,
    # a mosaic seam) that the traces run up to
    return list(np.nonzero((tees == 2) | (received >= EDGE_TEES))[0])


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
    L, chroma, mask, bright = surface(bgr, px_mm)
    copper = (chroma > 20) & (L > 20)                  # exposed copper: drain tabs, rings
    clear = cv2.distanceTransform((~(bright | metal | copper)).astype(np.uint8), cv2.DIST_L2, 5)
    vias = find_vias(bgr, px_mm, mask & ~metal, clear)
    vias = [(x + X0, y + Y0, r, k) for x, y, r, k in vias if x0 <= x + X0 < x1 and y0 <= y + Y0 < y1]
    return x0, y0, metal[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0], vias


def find_vias(bgr, px_mm, mask=None, clear=None, d_mm=(0.13, 0.5)):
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
        c = np.zeros((1, 0, 3), np.float32)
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
        out.append((xi, yi, float(r), 'rim'))
    if DOTS:                                       # dots only where no rim was found
        out += [d for d in dark_dots(g, px_mm, mask, clear)
                if not any(math.hypot(d[0] - o[0], d[1] - o[1]) < max(d[2], o[2]) for o in out)]
    return out


def dark_dots(g, px_mm, mask, clear=None, d_mm=(0.11, 0.26)):
    """Small vias that show as plain dark dots (the hole, plugged or tented, darker than the
    mask around it), which the Hough transform often misses: scale-normalised Laplacian of
    Gaussian peaks, kept where the inside is darker than the ring around it in every
    quarter. Returns [(x, y, r_px, 'dot')]."""
    best = rad = None
    for r in np.geomspace(d_mm[0] * px_mm / 2, d_mm[1] * px_mm / 2, 4):
        s = r / math.sqrt(2)
        lap = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), s), cv2.CV_32F, ksize=3) * s * s
        if best is None:
            best, rad = lap, np.full(g.shape, r, np.float32)
        else:
            m = lap > best
            best[m], rad[m] = lap[m], r
    peaks = (best == cv2.dilate(best, np.ones((9, 9), np.uint8))) & (best > DOT_LAP) & mask
    H, W = g.shape
    out = []
    for y, x in zip(*np.nonzero(peaks)):
        r = float(rad[y, x])
        R = int(2.0 * r) + 2
        if x < R or y < R or x >= W - R or y >= H - R:
            continue
        win = g[y - R:y + R + 1, x - R:x + R + 1]
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        d = np.hypot(xx, yy)
        inner = np.median(win[d <= 0.6 * r])
        ring = (d >= 1.3 * r) & (d <= 2.0 * r)
        ang = np.arctan2(yy, xx)[ring]
        vals = win[ring]
        q = [np.median(vals[(ang >= a0) & (ang < a0 + math.pi / 2)]) for a0 in (-math.pi, -math.pi / 2, 0, math.pi / 2)]
        ring_med = np.median(vals)
        # darker than the ring by a margin, and by a share of its level: the back's mask is
        # lighter and speckled, its specks are only a little darker than the mask; the ring
        # must be mask, not a pad or silkscreen next to a dark gap
        if (ring_med - inner < DOT_CONTRAST or inner > DOT_REL * ring_med or min(q) - inner < 2
                or np.percentile(vals, 90) > DOT_RING_MAX):
            continue
        if clear is not None and clear[y, x] < r + DOT_CLEAR_MM * px_mm:
            continue                       # vias keep clear of pads and print; dark gaps don't
        out.append((int(x), int(y), r, 'dot'))
    return out


DOTS = False                            # also look for vias as plain dark dots (--dots; see docs)
DOT_LAP = 10.0                           # scale-normalised Laplacian of a via's dark dot
DOT_CONTRAST = 4.0                      # its ring is this much lighter than its inside (grey levels)
DOT_REL = 0.6                           # and the inside at most this share of the ring's level
DOT_CLEAR_MM = 0.1                      # a dot this close to a pad or print is a gap, not a via
DOT_RING_MAX = 100                      # a ring brighter than this (90th pct) touches a pad or print
VIA_CLEAR_OF_PRINT = False              # reject vias with bright print within 1.3 r (also kills glossy rims)
VIA_RIM_MAX = 120                       # a rim this light all round is a loop of silkscreen, not a via
VIA_DISH = 1.0                          # mask around a via minus its inside, grey levels
VIA_ROUND = 0.6                         # Hough "perfectness" of the via's rim (0-1)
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
def connect(segs, pad_lab, pads, vias, px_mm, reach_mm=END_REACH_MM, join_mm=JOIN_MM, extra=()):
    """Join tracks, pads and vias into groups, as a graph (union-find), and say what each
    track end meets. Returns (group per segment, per pad, per via, end kind per segment end).

    - Two track ends closer than `join_mm` are a bend, if no third end is there too (three
      or more ends in one spot are a false line meeting several traces, not a junction).
    - A track end on another track's body is a T, unless that track has MAX_TEES or more of
      them (then it is an edge that traces run up to: a package, a seam).
    - A track joins the pads and vias under its last END_ZONE_MM at either end, and a free
      end reaches `reach_mm` along its own direction into a pad or a via (the last bit before
      a pad hides in the margin left around bright things). A track that only passes a via
      doesn't join it: on one layer that would be a short.
    - A via inside a pad joins it.
    End kinds: 'joint' (bend or T), 'pad', 'via' or 'open'."""
    from scipy.spatial import cKDTree
    ns, npd, nv = len(segs), len(pads), len(vias)
    parent = np.arange(ns + npd + nv)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y, why=''):
        if DEBUG_JOINS is not None:
            DEBUG_JOINS.append((why, x, y))
        x, y = find(x), find(y)
        if x != y:
            parent[x] = y

    kind = [['open', 'open'] for _ in range(ns)]
    for a, b in extra:                          # bends completed by corner_joins
        union(a, b, 'corner')
    if ns:
        A = np.array([sg[:4] for sg in segs], np.float64)
        E = np.concatenate([A[:, :2], A[:, 2:]])                  # end k: segment k % ns
        owner = np.concatenate([np.arange(ns), np.arange(ns)])
        side = np.concatenate([np.zeros(ns, int), np.ones(ns, int)])
        # bends: clusters of ends
        tree = cKDTree(E)
        ep = np.arange(2 * ns)

        def efind(x):
            while ep[x] != x:
                ep[x] = ep[ep[x]]
                x = ep[x]
            return x

        for i, j in tree.query_pairs(join_mm * px_mm + 1.5):
            if owner[i] != owner[j]:
                ri, rj = efind(i), efind(j)
                if ri != rj:
                    ep[ri] = rj
        roots = np.array([efind(i) for i in range(2 * ns)])
        size = np.bincount(roots, minlength=2 * ns)
        first = {}
        for k in range(2 * ns):
            if size[roots[k]] >= 2:
                kind[owner[k]][side[k]] = 'joint'
                if size[roots[k]] == 2:
                    if roots[k] in first:
                        union(owner[k], first[roots[k]], 'bend')
                    else:
                        first[roots[k]] = owner[k]
        # tees
        d = A[:, 2:] - A[:, :2]
        L = np.hypot(d[:, 0], d[:, 1]) + 1e-9
        stree = cKDTree((A[:, :2] + A[:, 2:]) / 2)
        near, inner = (join_mm + 0.03) * px_mm, CROSS_END_MM * px_mm
        tees = []
        for k in range(2 * ns):
            if size[roots[k]] >= 2:
                continue
            e, i = E[k], owner[k]
            cand = np.array([j for j in stree.query_ball_point(e, L.max() / 2 + near) if j != i])
            if not len(cand):
                continue
            t = ((e - A[cand, :2]) * d[cand]).sum(1) / L[cand]
            off = np.abs((e[0] - A[cand, 0]) * d[cand, 1] - (e[1] - A[cand, 1]) * d[cand, 0]) / L[cand]
            for j in cand[(off < near) & (t > inner) & (t < L[cand] - inner)]:
                # a T branch runs off at an angle and has some length; a sliver at the same
                # angle beside a trace is its other flank, a short piece is a speck
                if segs[j][4] != segs[i][4] and L[i] >= TEE_MIN_MM * px_mm:
                    tees.append((k, int(j)))
        received = np.bincount([j for _, j in tees], minlength=ns)
        for k, j in tees:
            if received[j] < MAX_TEES:
                union(owner[k], j, 'tee')
                kind[owner[k]][side[k]] = 'joint'
    # nodes: pads (by their blob) and vias, in one id raster
    H, W = pad_lab.shape
    lut = np.zeros(int(pad_lab.max()) + 1, np.int32)
    for k, p in enumerate(pads):
        lut[p['id']] = ns + k + 1
    node = lut[pad_lab]
    for k, (x, y, r, _) in enumerate(vias):
        ys, xs = np.ogrid[-int(r):int(r) + 1, -int(r):int(r) + 1]
        disk = xs * xs + ys * ys <= r * r
        y0, x0 = y - int(r), x - int(r)
        sl = (slice(max(0, y0), min(H, y0 + disk.shape[0])), slice(max(0, x0), min(W, x0 + disk.shape[1])))
        sub = node[sl]
        dk = disk[sl[0].start - y0:sl[0].stop - y0, sl[1].start - x0:sl[1].stop - x0]
        for other in np.unique(sub[dk & (sub > 0)]):
            union(ns + npd + k, int(other) - 1, 'via-in-pad')    # a via in a pad
        sub[dk] = ns + npd + k + 1
    r = int(round(reach_mm * px_mm))
    hits = []                                       # (segment, node element, end or None)
    for i, (x1, y1, x2, y2, _) in enumerate(segs):
        Lg = math.hypot(x2 - x1, y2 - y1) or 1
        ux, uy = (x2 - x1) / Lg, (y2 - y1) / Lg
        tail = END_ZONE_MM * px_mm                 # only near its ends: a trace passing a via
        ts = np.arange(0, Lg, 2.0)                 # or a pad doesn't join it, it would short
        ts = ts[(ts <= tail) | (ts >= Lg - tail)]
        xs = np.clip(np.round(x1 + ux * ts).astype(int), 0, W - 1)
        ys = np.clip(np.round(y1 + uy * ts).astype(int), 0, H - 1)
        for other in np.unique(node[ys, xs]):
            if other:
                hits.append((i, int(other) - 1, None))
        for e, (ex, ey, dx, dy) in enumerate(((x1, y1, -ux, -uy), (x2, y2, ux, uy))):
            ts = np.arange(0, r + 1)
            xs = np.clip(np.round(ex + dx * ts).astype(int), 0, W - 1)
            ys = np.clip(np.round(ey + dy * ts).astype(int), 0, H - 1)
            hit = node[ys, xs]
            if hit.any():
                hits.append((i, int(hit[np.argmax(hit > 0)]) - 1, e))
    # a via reached by two traces that run side by side (a pair) belongs to neither: a via
    # serves one trace, and the Hough transform likes the gap between two parallel ridges
    by_via = {}
    for i, o, e in hits:
        if o >= ns + npd:
            by_via.setdefault(o, set()).add(i)
    shunned = set()
    for o, ss in by_via.items():
        ss = list(ss)
        for a_ in range(len(ss)):
            for b_ in range(a_ + 1, len(ss)):
                p_, q_ = segs[ss[a_]], segs[ss[b_]]
                if p_[4] == q_[4]:
                    c_, s_ = math.cos(math.radians(ROUTING_DEG[p_[4]])), math.sin(math.radians(ROUTING_DEG[p_[4]]))
                    op = (-(p_[0] + p_[2]) * s_ + (p_[1] + p_[3]) * c_) / 2
                    oq = (-(q_[0] + q_[2]) * s_ + (q_[1] + q_[3]) * c_) / 2
                    if abs(op - oq) > 3:
                        shunned.add(o)
    for i, o, e in hits:
        if o in shunned:
            continue
        union(i, o, 'reach' if e is not None else 'over')
        if e is not None and kind[i][e] == 'open':
            kind[i][e] = 'pad' if o < ns + npd else 'via'
    roots = np.array([find(x) for x in range(ns + npd + nv)])
    _, gid = np.unique(roots, return_inverse=True)
    gid = gid + 1                                                 # groups from 1
    return gid[:ns], gid[ns:ns + npd], gid[ns + npd:], kind


def through_vias(segs, vias, shape, px_mm):
    """Vias that a trace runs straight through instead of ending at. A trace ends at its via,
    and on one layer a trace can't pass through someone else's via; between two traces of a
    bus the Hough transform sometimes takes the two ridges for a rim. Returns their indices."""
    ids = np.zeros(shape, np.int32)
    for i, (x1, y1, x2, y2, _) in enumerate(segs):
        cv2.line(ids, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), i + 1, 1)
    H, W = shape
    bad = []
    for k, (x, y, r, _) in enumerate(vias):
        R = int(r * 1.15)
        win = ids[max(0, y - R):y + R + 1, max(0, x - R):x + R + 1]
        for i in np.unique(win[win > 0]) - 1:
            x1, y1, x2, y2, _ = segs[i]
            if math.hypot(x2 - x1, y2 - y1) < max(4 * r, PASS_MIN_MM * px_mm):
                continue                             # the via's own rim seen as a short line
            if min(math.hypot(x - x1, y - y1), math.hypot(x - x2, y - y2)) > r + JOIN_MM * px_mm:
                bad.append(k)
                break
    return bad


def dish(gray, vias):
    """Indices of vias whose inside isn't darker than the mask around them: a tented via is a
    dish, and the Hough transform's other finds (between two traces, on a speck) aren't."""
    H, W = gray.shape
    bad = []
    for k, (x, y, r, _) in enumerate(vias):
        R = int(r * 1.8) + 2
        if x < R or y < R or x >= W - R or y >= H - R:
            continue
        win = gray[y - R:y + R + 1, x - R:x + R + 1]
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        d = np.hypot(xx, yy)
        if np.median(win[(d >= 1.3 * r) & (d <= 1.7 * r)]) - np.median(win[d <= 0.6 * r]) < VIA_DISH:
            bad.append(k)
        elif np.percentile(win[np.abs(d - r) <= 2], 25) > VIA_RIM_MAX:
            bad.append(k)                              # a loop of silkscreen (0, 6, 8, 9, O)
    return bad


def pad_list(pad_lab, n, px_mm):
    """Pads from the labelled metal raster: centre, size and angle of each blob. Blobs
    smaller than the smallest pad (an 0201's, about 0.25 x 0.3 mm) are dust or glints."""
    from scipy import ndimage
    out = []
    for j, sl in enumerate(ndimage.find_objects(pad_lab), start=1):
        if sl is None:
            continue
        ys, xs = np.nonzero(pad_lab[sl] == j)
        if len(xs) < PAD_MIN_AREA_MM2 * px_mm ** 2:
            continue
        pts = np.stack([xs + sl[1].start, ys + sl[0].start], 1).astype(np.float32)
        (cx, cy), (w, h), a = cv2.minAreaRect(pts)
        if min(w, h) < PAD_MIN_MM * px_mm or max(w, h) > PAD_MAX_MM * px_mm:
            continue
        if max(w, h) > PAD_MAX_ASPECT * min(w, h) and min(w, h) < 0.35 * px_mm:
            continue                                     # a silkscreen line
        if len(xs) < PAD_MIN_FILL * w * h:
            continue                                     # a letter: pads fill their outline
        out.append(dict(id=j, x=float(cx), y=float(cy), w=float(w), h=float(h), angle=float(a), area=int(len(xs))))
    return out


def body_mask(parts_json, region, shape, px_mm_full=PX_MM_FULL, shrink_mm=BODY_SHRINK_MM):
    """Part bodies (from find_parts.py's JSON) as a half-size raster over `region`: their
    tops are not solder mask, and markings on them look like traces and vias."""
    m = np.zeros(shape, np.uint8)
    parts = json.load(open(parts_json))['parts']
    for p in parts:
        w, h = p.get('w_mm') or 0, p.get('h_mm') or 0
        if w <= 2 * shrink_mm or h <= 2 * shrink_mm or max(w, h) > BODY_MAX_ASPECT * min(w, h):
            continue                                   # the card-edge connector is not a body
        if p.get('populated') is False:
            continue                                   # an empty footprint: its copper shows
        c = ((p['x_mm'] * px_mm_full - 0.5) / 2 - region[0], (p['y_mm'] * px_mm_full - 0.5) / 2 - region[1])
        # a BGA's balls are underneath, nothing at its edge to keep: grow it instead, so the
        # package's edge (relief, like everything else) goes too
        sh = -shrink_mm if 'BGA' in (p.get('package') or '').upper() else shrink_mm
        sz = ((w - 2 * sh) * px_mm_full / 2, (h - 2 * sh) * px_mm_full / 2)
        # w_mm, h_mm are the box along x and y as placed: angle_deg is the footprint's turn,
        # already in them (find_parts.py's convention)
        box = cv2.boxPoints((c, sz, 0)).astype(np.int32)
        cv2.fillConvexPoly(m, box, 1)
    return m > 0


def group_colours(n, seed=7):
    rng = np.random.default_rng(seed)
    c = rng.integers(60, 256, (n, 3)).astype(np.uint8)
    c[0] = 0
    return c


# ---------------------------------------------------------------- main
def detect(region, px_mm, tall=None, parts=None, px_mm_full=PX_MM_FULL, workers=8, log=print, t0=None):
    """Traces, pads and vias over `region` (half-size pixels of IMG)."""
    t0 = t0 or time.time()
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
    log(f"centre lines: {int((line > 0).sum())} px, {time.time() - t0:.0f} s")
    segs = vectorise(line, px_mm)
    del line, strength, mask
    sub = IMG[region[1]:region[3], region[0]:region[2]]
    bright = surface(sub, px_mm)[3]
    n0 = len(segs)
    segs = [sg for sg in segs if not hugs_outline(bright, sg, px_mm)]
    log(f"segments beside outlines dropped: {n0 - len(segs)}")
    del bright
    gray = sub.astype(np.float32).mean(axis=2)
    widths = [ridge_width(gray, sg, px_mm) for sg in segs]
    del gray
    log(f"segments: {len(segs)}, {time.time() - t0:.0f} s")
    metal, vias = node_rasters(region, px_mm, workers)
    vias = [(x - region[0], y - region[1], r, k) for x, y, r, k in vias]
    if tall is not None:
        metal &= ~tall[region[1]:region[3], region[0]:region[2]]
    vias = [v for v in vias if not keep_out[v[1], v[0]]]
    log(f"metal and vias: {len(vias)} vias, {time.time() - t0:.0f} s")
    return segs, widths, metal, vias


def run(path, out_dir, side, region_full=None, workers=8, px_mm_full=PX_MM_FULL, tall=None, parts=None,
        cache=None, outline_mm=None, extra_vias_mm=None, holes=None, log=print):
    """Everything for one side (or a region of it, in full-size pixels). Detection results
    are kept in `cache` (.npz) and reused when it exists, so grouping can be redone quickly."""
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
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        assert tuple(z['region']) == region, 'cache is for another region'
        segs = [tuple(v[:4]) + (int(v[4]),) for v in z['segs']]
        widths = [None if np.isnan(w) else float(w) for w in z['widths']]
        metal = np.unpackbits(z['metal'])[:(region[3] - region[1]) * (region[2] - region[0])].reshape(
            region[3] - region[1], region[2] - region[0]).astype(bool)
        vias = [(int(v[0]), int(v[1]), float(v[2]), 'dot' if len(v) > 3 and v[3] else 'rim') for v in z['vias']]
        log(f"reused {cache}: {len(segs)} segments, {len(vias)} vias")
    else:
        segs, widths, metal, vias = detect(region, px_mm, tall, parts, px_mm_full, workers, log, t0)
        if cache:
            np.savez_compressed(cache, region=np.array(region), segs=np.array(segs, np.float32).reshape(-1, 5),
                                widths=np.array([np.nan if w is None else w for w in widths], np.float32),
                                metal=np.packbits(metal),
                                vias=np.array([(v[0], v[1], v[2], 1.0 if v[3] == 'dot' else 0.0) for v in vias],
                                              np.float32).reshape(-1, 4))
    # plain dark dots are only candidates: they count as vias where the other side confirms
    # them (find_copper.py match writes those, --confirmed reads them back)
    dots = [v for v in vias if v[3] == 'dot']
    vias = [v for v in vias if v[3] != 'dot']
    res_dots = [((2 * (x + region[0]) + 0.5) / px_mm_full, (2 * (y + region[1]) + 0.5) / px_mm_full, 4 * r / px_mm_full)
                for x, y, r, _ in dots]
    if extra_vias_mm:
        added = 0
        for xm, ym, dm in extra_vias_mm:
            x, y = int(round((xm * px_mm_full - 0.5) / 2 - region[0])), int(round((ym * px_mm_full - 0.5) / 2 - region[1]))
            r = dm * px_mm_full / 4
            if 0 <= x < metal.shape[1] and 0 <= y < metal.shape[0] and \
                    not any(abs(x - v[0]) < r + v[2] and abs(y - v[1]) < r + v[2] for v in vias):
                vias.append((x, y, r, 'both sides'))
                added += 1
        log(f"vias confirmed from the other side added: {added}")
    if holes:                                   # find_holes.py's vias and plated pads, if given
        added = 0
        for h in holes:
            if h.get('kind') not in ('via', 'th_pad'):
                continue
            x = int(round((h['x_mm'] * px_mm_full - 0.5) / 2 - region[0]))
            y = int(round((h['y_mm'] * px_mm_full - 0.5) / 2 - region[1]))
            r = max(h.get('d_mm') or 0, HOLE_MIN_MM) * px_mm_full / 4
            if 0 <= x < metal.shape[1] and 0 <= y < metal.shape[0] and \
                    not any(abs(x - v[0]) < r + v[2] and abs(y - v[1]) < r + v[2] for v in vias):
                vias.append((x, y, r, 'hole'))
                added += 1
        log(f"vias from find_holes.py added: {added}")
    if outline_mm is not None:                  # nothing on or beyond the board's edge
        def to_mm(x, y):
            return (2 * (x + region[0]) + 0.5) / px_mm_full, (2 * (y + region[1]) + 0.5) / px_mm_full
        ok1 = inside_outline([to_mm(sg[0], sg[1]) for sg in segs], outline_mm)
        ok2 = inside_outline([to_mm(sg[2], sg[3]) for sg in segs], outline_mm)
        okv = inside_outline([to_mm(v[0], v[1]) for v in vias], outline_mm)
        log(f"outside or within {OUTLINE_MARGIN_MM} mm of the outline: {int((~(ok1 & ok2)).sum())} segments, "
            f"{int((~okv).sum())} vias")
        segs = [sg for sg, a, b in zip(segs, ok1, ok2) if a and b]
        widths = [w for w, a, b in zip(widths, ok1, ok2) if a and b]
        vias = [v for v, o in zip(vias, okv) if o]
    if parts:                                   # part tops: markings, dimples, edges
        body = body_mask(parts, region, metal.shape, px_mm_full)
        H_, W_ = body.shape
        inb = [body[min(H_ - 1, max(0, int(round((sg[1] + sg[3]) / 2)))), min(W_ - 1, max(0, int(round((sg[0] + sg[2]) / 2))))]
               for sg in segs]
        okv = [not body[min(H_ - 1, v[1]), min(W_ - 1, v[0])] for v in vias]
        log(f"on part bodies: {sum(inb)} segments, {len(vias) - sum(okv)} vias")
        segs = [sg for sg, b in zip(segs, inb) if not b]
        widths = [w for w, b in zip(widths, inb) if not b]
        vias = [v for v, o in zip(vias, okv) if o]
        del body
    keep = uncross(segs, CROSS_END_MM * px_mm)
    log(f"segments crossing others dropped: {len(segs) - len(keep)}")
    segs, widths = [segs[i] for i in keep], [widths[i] for i in keep]
    drop = set(bridges(segs, px_mm))
    segs, widths = [sg for i, sg in enumerate(segs) if i not in drop], [w for i, w in enumerate(widths) if i not in drop]
    log(f"segments bridging two others dropped: {len(drop)}")
    n0 = len(segs)
    segs, widths = merge_flanks(segs, widths, px_mm)
    log(f"flank pairs merged into one trace: {n0 - len(segs)}")
    bright = np.zeros(metal.shape, bool)
    for y in range(0, bright.shape[0], TILE):
        for x in range(0, bright.shape[1], TILE):
            h_, w_ = bright[y:y + TILE, x:x + TILE].shape
            bright[y:y + h_, x:x + w_] = surface(IMG[region[1] + y:region[1] + y + h_,
                                                     region[0] + x:region[0] + x + w_], px_mm)[3]
    pairs = join_across(segs, bright, px_mm)
    n_silk = len(pairs)
    pairs += [pq for pq in join_across(segs, None, px_mm, GAP_MM) if pq not in set(pairs)]
    for i, j in pairs:                          # the hidden piece, as a track of its own
        a, b = segs[i], segs[j]
        ends = min(((a[ka], a[ka + 1], b[kb], b[kb + 1]) for ka in (0, 2) for kb in (0, 2)),
                   key=lambda e: math.hypot(e[2] - e[0], e[3] - e[1]))
        segs.append(ends + (a[4],))
        wa, wb = widths[i], widths[j]
        widths.append(wa if wa is not None else wb)
    log(f"traces joined across silkscreen: {n_silk}, across other gaps: {len(pairs) - n_silk}")
    corners, corner_pairs = corner_joins(segs, bright, px_mm)
    segs += corners
    widths += [None] * len(corners)
    log(f"bends completed: {len(corner_pairs) - len(corners)}")
    bad = set(through_vias(segs, vias, metal.shape, px_mm))
    bad = {k for k in bad if vias[k][3] != 'hole'}   # find_holes.py's vias are trusted
    vias = [v for k, v in enumerate(vias) if k not in bad]
    log(f"vias with a trace running through or past them dropped: {len(bad)}")
    gray = IMG[region[1]:region[3], region[0]:region[2]].astype(np.float32).mean(axis=2)
    bad = set(dish(gray, vias))
    for k, (x, y, r, _) in enumerate(vias if VIA_CLEAR_OF_PRINT else []):  # print is kept clear of vias
        R = int(1.3 * r)
        yy, xx = np.ogrid[-R:R + 1, -R:R + 1]
        win = bright[max(0, y - R):y + R + 1, max(0, x - R):x + R + 1]
        disk = (xx * xx + yy * yy <= R * R)[max(0, R - y):, max(0, R - x):][:win.shape[0], :win.shape[1]]
        if (win & disk).any():
            bad.add(k)
    del gray, bright
    bad = {k for k in bad if vias[k][3] != 'hole'}
    vias = [v for k, v in enumerate(vias) if k not in bad]
    log(f"vias not darker inside dropped: {len(bad)}")
    if vias and segs:                           # the rim of a via is a short bright arc
        from scipy.spatial import cKDTree
        vt = cKDTree(np.array([v[:2] for v in vias], float))
        vr = np.array([v[2] for v in vias])
        keep = []
        for i, sg in enumerate(segs):
            mx, my = (sg[0] + sg[2]) / 2, (sg[1] + sg[3]) / 2
            d, k = vt.query((mx, my))
            # the dish around a big via can be 0.9 mm across while the hole is 0.2 mm
            near, short = max(1.6 * vr[k], RIM_MM * px_mm), max(3.2 * vr[k], 2 * RIM_MM * px_mm)
            L = math.hypot(sg[2] - sg[0], sg[3] - sg[1])
            if d < near and L < short:
                continue
            # the dish's own rim: a short piece running round the via, not towards it
            if d < DISH_MM * px_mm and L < 2 * DISH_MM * px_mm and d > 0:
                vx, vy = vias[k][0], vias[k][1]
                cos = abs((sg[2] - sg[0]) * (mx - vx) + (sg[3] - sg[1]) * (my - vy)) / (L * d + 1e-9)
                if cos < 0.5:
                    continue
            keep.append(i)
        log(f"via rims taken for tracks dropped: {len(segs) - len(keep)}")
        segs, widths = [segs[i] for i in keep], [widths[i] for i in keep]
        new_index = {old: k for k, old in enumerate(keep)}
        corner_pairs = [(new_index[a], new_index[b]) for a, b in corner_pairs if a in new_index and b in new_index]
    # silkscreen strokes that pass the glossy test (dirt makes them uneven) are thin: an
    # opening wider than a stroke and narrower than the smallest pad takes them out
    o = int(PAD_MIN_MM * px_mm) | 1
    metal = cv2.morphologyEx(metal.astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (o, o))) > 0
    n_p, pad_lab = cv2.connectedComponents(metal.astype(np.uint8), connectivity=8)
    pads = pad_list(pad_lab, n_p, px_mm)
    big = np.zeros(n_p, bool)
    big[[p['id'] for p in pads]] = True
    pad_raster = big[pad_lab]
    pad_lab[~pad_raster] = 0
    log(f"pads: {len(pads)}, vias: {len(vias)}, {time.time() - t0:.0f} s")
    seg_g, pad_g, via_g, kinds = connect(segs, pad_lab, pads, vias, px_mm, extra=corner_pairs)
    n = int(max([0] + list(seg_g) + list(pad_g) + list(via_g))) + 1
    return dict(region=region, segs=segs, widths=widths, pads=pads, vias=vias, n=n, seg_group=seg_g, dots=res_dots,
                pad_group=pad_g, via_group=via_g, end_kind=kinds, pad_lab=pad_lab, px_mm=px_mm, t0=t0)


def nearest_pad(pads, vias, max_mm=1.0):
    """Give each via its nearest pad (edge distance, 0 inside) if within `max_mm`:
    `near_pad` (pad id) and `near_pad_mm`. Rows of vias beside a MOSFET's or a choke's pad
    show which pads go down into the same pour."""
    if not pads:
        return
    P = np.array([(p['x_mm'], p['y_mm'], p['w_mm'], p['h_mm'], math.radians(p['angle_deg'])) for p in pads])
    from scipy.spatial import cKDTree
    tree = cKDTree(P[:, :2])
    reach = max_mm + P[:, 2:4].max() / 2
    for v in vias:
        best, bd = None, max_mm
        for k in tree.query_ball_point((v['x_mm'], v['y_mm']), reach):
            x, y, w, h, a = P[k]
            dx, dy = v['x_mm'] - x, v['y_mm'] - y
            u, t = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
            d = math.hypot(max(abs(u) - w / 2, 0), max(abs(t) - h / 2, 0))
            if d <= bd:
                best, bd = k, d
        v['near_pad'] = None if best is None else int(pads[best]['id'])
        v['near_pad_mm'] = None if best is None else round(bd, 3)


def pads_with_vias(pads, vias, near_mm=PAD_VIA_MM):
    """For each pad, the vias inside it or within `near_mm` of its edge: a pad stitched to a
    row of vias goes down into a pour or a plane, the best hint at which pads share one."""
    if not pads or not vias:
        return []
    V = np.array([(v['x_mm'], v['y_mm']) for v in vias])
    out = []
    for p in pads:
        a = math.radians(p['angle_deg'])
        dx, dy = V[:, 0] - p['x_mm'], V[:, 1] - p['y_mm']
        u, w = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
        d = np.hypot(np.maximum(np.abs(u) - p['w_mm'] / 2, 0), np.maximum(np.abs(w) - p['h_mm'] / 2, 0))
        k = np.nonzero(d <= near_mm)[0]
        if len(k):
            out.append(dict(pad=p['id'], x_mm=p['x_mm'], y_mm=p['y_mm'], count=int(len(k)),
                            vias=[int(i) for i in k], max_dist_mm=round(float(d[k].max()), 3)))
    return out


def inside_outline(points_mm, outline_mm, margin_mm=OUTLINE_MARGIN_MM):
    """True for points inside the board outline and at least `margin_mm` from it: the board's
    edge and the bed beyond it read as ridges and rings too."""
    poly = np.array(outline_mm, np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= margin_mm for x, y in points_mm], bool)


def report(res, side, image, px_mm_full=PX_MM_FULL, min_lonely_mm=1.0):
    """The result as the shared JSON layout (full-size pixels to side millimetres)."""
    rx, ry = res['region'][:2]
    segs, widths = res['segs'], res['widths']
    px_mm = res['px_mm']

    def mm(x, y):
        return round(float(2 * (x + rx) + 0.5) / px_mm_full, 4), round(float(2 * (y + ry) + 0.5) / px_mm_full, 4)

    seg_group, pad_group, via_group = list(res['seg_group']), list(res['pad_group']), list(res['via_group'])
    n = res['n']
    n_t = np.bincount(seg_group, minlength=n)
    n_p = np.bincount(pad_group, minlength=n) if pad_group else np.zeros(n, int)
    n_v = np.bincount(via_group, minlength=n) if via_group else np.zeros(n, int)
    seg_len = [math.hypot(s[2] - s[0], s[3] - s[1]) / px_mm for s in segs]
    length = np.bincount(seg_group, seg_len, minlength=n)
    lonely = (n_p == 0) & (n_v == 0) & (length < min_lonely_mm)     # grain, marking, dust
    tracks, ends = [], []
    for i, ((x1, y1, x2, y2, a), w, g) in enumerate(zip(segs, widths, seg_group)):
        if lonely[g]:
            continue
        p1, p2 = mm(x1, y1), mm(x2, y2)
        tracks.append(dict(x1_mm=p1[0], y1_mm=p1[1], x2_mm=p2[0], y2_mm=p2[1],
                           width_mm=round(w, 3) if w else None, group=int(g)))
        for e, pm in enumerate((p1, p2)):
            if res['end_kind'][i][e] != 'joint':
                ends.append(dict(x_mm=pm[0], y_mm=pm[1], kind=res['end_kind'][i][e], group=int(g)))
    pads = []
    for k, (p, g) in enumerate(zip(res['pads'], pad_group)):
        c = mm(p['x'], p['y'])
        pads.append(dict(id=k, x_mm=c[0], y_mm=c[1], w_mm=round(2 * p['w'] / px_mm_full, 3),
                         h_mm=round(2 * p['h'] / px_mm_full, 3), angle_deg=round(p['angle'], 1), group=int(g)))
    vias = []
    for k, (v, g) in enumerate(zip(res['vias'], via_group)):
        c = mm(v[0], v[1])
        vias.append(dict(id=k, x_mm=c[0], y_mm=c[1], d_mm=round(4 * v[2] / px_mm_full, 3), kind=v[3], group=int(g)))
    pad_vias = pads_with_vias(pads, vias)
    nearest_pad(pads, vias)
    groups = []
    for g in range(1, n):
        if n_t[g] + n_p[g] + n_v[g] == 0 or lonely[g]:
            continue
        groups.append(dict(id=g, tracks=int(n_t[g]), pads=int(n_p[g]), vias=int(n_v[g]),
                           length_mm=round(float(length[g]), 2)))
    return dict(side=side, image=image, px_per_mm=px_mm_full,
                region_px=[2 * res['region'][0], 2 * res['region'][1], 2 * res['region'][2], 2 * res['region'][3]],
                tracks=tracks, zones=[], ends=ends, pads=pads, vias=vias, pad_vias=pad_vias, groups=groups,
                via_candidates=[dict(x_mm=round(x, 4), y_mm=round(y, 4), d_mm=round(d, 3)) for x, y, d in res.get('dots', [])],
                dropped_lonely_tracks=int(sum(1 for g in seg_group if lonely[g])))


def overlay(res, rep, out, max_w=6000, px_mm_full=PX_MM_FULL):
    """The region with the kept tracks, pads and vias, one colour per group."""
    rx0, ry0, rx1, ry1 = res['region']
    img = (IMG[ry0:ry1, rx0:rx1] * 0.7).astype(np.uint8)
    col = group_colours(res['n'])
    keep = np.zeros(res['n'], bool)
    keep[[g['id'] for g in rep['groups']]] = True
    lut = np.zeros(int(res['pad_lab'].max()) + 1, np.int64)
    for p, g in zip(res['pads'], res['pad_group']):
        lut[p['id']] = g
    pg = lut[res['pad_lab']]
    m = (pg > 0) & keep[pg]
    img[m] = (0.35 * img[m] + 0.65 * col[pg[m]]).astype(np.uint8)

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


def match_vias(front, back, back_to_front, tol_mm=THROUGH_MM):
    """Vias seen on both sides: each back via moved onto the front with the two sides'
    registration (2 x 3 affine, back side mm -> front side mm), paired with the nearest front
    via within `tol_mm` (one to one). A via seen on both sides goes through the board."""
    M = np.array(back_to_front, float)
    F = np.array([(v['x_mm'], v['y_mm']) for v in front['vias']]).reshape(-1, 2)
    B = np.array([(v['x_mm'], v['y_mm']) for v in back['vias']]).reshape(-1, 2)
    if not len(F) or not len(B):
        return []
    Bf = B @ M[:, :2].T + M[:, 2]
    d = np.hypot(Bf[:, None, 0] - F[None, :, 0], Bf[:, None, 1] - F[None, :, 1])
    pairs, used = [], set()
    for k in np.argsort(d.min(axis=1)):
        j = int(np.argmin(np.where(np.isin(np.arange(len(F)), list(used)), np.inf, d[k])))
        if d[k, j] > tol_mm:
            continue
        used.add(j)
        pairs.append(dict(front=int(front['vias'][j]['id']), back=int(back['vias'][k]['id']),
                          x_board_mm=round(float((F[j, 0] + Bf[k, 0]) / 2), 4),
                          y_board_mm=round(float((F[j, 1] + Bf[k, 1]) / 2), 4),
                          dist_mm=round(float(d[k, j]), 3)))
    return pairs


def confirm_dots(front, back, back_to_front, tol_mm=CONFIRM_MM):
    """Dark-dot candidates (via_candidates) that have a via or another candidate at the same
    registered spot on the other side: a through via seen faintly. Returns
    {'front': [(x, y, d)], 'back': [...]} in each side's millimetres."""
    from scipy.spatial import cKDTree
    M = np.vstack([np.array(back_to_front, float), [0, 0, 1]])
    Minv = np.linalg.inv(M)

    def pts(rep, key):
        return np.array([(v['x_mm'], v['y_mm']) for v in rep.get(key, [])]).reshape(-1, 2)

    def move(P, A):
        return P @ A[:2, :2].T + A[:2, 2]

    out = {}
    for side, rep, other in (('front', front, back), ('back', back, front)):
        cand = rep.get('via_candidates', [])
        if not cand:
            out[side] = []
            continue
        targets = np.concatenate([pts(other, 'vias'), pts(other, 'via_candidates')])
        if not len(targets):
            out[side] = []
            continue
        # `other` points moved into this side's millimetres
        oth = move(targets, M) if side == 'front' else move(targets, Minv)
        d, _ = cKDTree(oth).query(pts(rep, 'via_candidates'))
        out[side] = [(c['x_mm'], c['y_mm'], c['d_mm']) for c, dd in zip(cand, d) if dd <= tol_mm]
    return out


def part_evidence(cu, parts, region_mm=None):
    """Copper evidence per pin of find_parts.py's parts: the vias within 0.3 / 0.6 / 1.0 mm of
    each pad's edge, and the other parts' pins that the same track group reaches (a track end
    within 0.25 mm of the pad, or a free end continued up to 0.6 mm along its direction, since
    the last bit before a pad often hides under silkscreen). Links between the pins of one
    part are left out: they are a line along the part's body."""
    from scipy.spatial import cKDTree
    import collections

    def rect_d(px, py, q):
        return math.hypot(max(abs(px - q['x']) - q['w'] / 2, 0), max(abs(py - q['y']) - q['h'] / 2, 0))

    bp = []
    for p in parts:
        name = p.get('designator') or p['id']
        for k, q in enumerate(p.get('pads') or []):
            bp.append(dict(part=name, pin=k + 1, x=q['x_mm'], y=q['y_mm'], w=q['w_mm'], h=q['h_mm']))
    if not bp:
        return []
    tree = cKDTree(np.array([(q['x'], q['y']) for q in bp]))
    free_ends = {(round(e['x_mm'], 4), round(e['y_mm'], 4)) for e in cu['ends']}
    reach = collections.defaultdict(set)
    for t in cu['tracks']:
        L = math.hypot(t['x2_mm'] - t['x1_mm'], t['y2_mm'] - t['y1_mm']) or 1e-9
        ux, uy = (t['x2_mm'] - t['x1_mm']) / L, (t['y2_mm'] - t['y1_mm']) / L
        for ex, ey, dx, dy in ((t['x1_mm'], t['y1_mm'], -ux, -uy), (t['x2_mm'], t['y2_mm'], ux, uy)):
            steps = np.arange(0, 0.6 + 1e-9, 0.05) if (round(ex, 4), round(ey, 4)) in free_ends else [0.0]
            for st in steps:
                px_, py_ = ex + dx * st, ey + dy * st
                hit = [i for i in tree.query_ball_point((px_, py_), 3.0)
                       if rect_d(px_, py_, bp[i]) <= (0.25 if st == 0 else 0.05)]
                for i in hit:
                    reach[i].add(t['group'])
                if hit:
                    break
    g2pins = collections.defaultdict(set)
    for i, gs in reach.items():
        for g in gs:
            g2pins[g].add(i)
    V = np.array([(v['x_mm'], v['y_mm']) for v in cu['vias']]).reshape(-1, 2)
    vt = cKDTree(V) if len(V) else None
    out = []
    for p in parts:
        name = p.get('designator') or p['id']
        if region_mm and not (region_mm[0] <= p['x_mm'] <= region_mm[2] and region_mm[1] <= p['y_mm'] <= region_mm[3]):
            continue
        pins = []
        for i, q in enumerate(bp):
            if q['part'] != name:
                continue
            counts, ids = [], []
            for lim in (0.3, 0.6, 1.0):
                near = [j for j in (vt.query_ball_point((q['x'], q['y']), max(q['w'], q['h']) / 2 + lim + 0.3) if vt else [])
                        if rect_d(V[j][0], V[j][1], q) <= lim]
                counts.append(len(near))
                if lim == 0.6:
                    ids = [int(cu['vias'][j]['id']) for j in near]
            links = sorted({f"{bp[k]['part']}.{bp[k]['pin']}" for g in reach.get(i, ()) for k in g2pins[g]
                            if bp[k]['part'] != name})
            pins.append(dict(pin=q['pin'], x_mm=q['x'], y_mm=q['y'], vias_0_3mm=counts[0], vias_0_6mm=counts[1],
                             vias_1mm=counts[2], via_ids=ids, tracks_to=links,
                             groups=sorted({int(g) for g in reach.get(i, ())})))
        out.append(dict(designator=name, package=p.get('package'), x_mm=p['x_mm'], y_mm=p['y_mm'], pins=pins))
    return sorted(out, key=lambda r: r['designator'])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'parts':
        # find_copper.py parts COPPER.json PARTS.json OUT.json [X0,Y0,X1,Y1 in mm]
        cu, parts = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))['parts']
        region = [float(v) for v in sys.argv[5].split(',')] if len(sys.argv) > 5 else None
        rep = part_evidence(cu, parts, region)
        json.dump(dict(region_mm=region, parts=rep), open(sys.argv[4], 'w'), indent=1)
        lines = ['Pins in find_parts.py\'s pad order. vias: within 0.3 / 0.6 / 1.0 mm of the pad edge. '
                 'tracks to: other parts\' pins reached by the same track group.', '']
        for r in rep:
            lines.append(f"## {r['designator']} ({r['package']})")
            lines += [f"- pin {q['pin']}: vias {q['vias_0_3mm']} / {q['vias_0_6mm']} / {q['vias_1mm']}; tracks to: "
                      f"{', '.join(q['tracks_to']) or '-'}" for q in r['pins']]
            lines.append('')
        open(os.path.splitext(sys.argv[4])[0] + '.md', 'w').write('\n'.join(lines))
        print(f"{len(rep)} parts, {sum(len(r['pins']) for r in rep)} pins, "
              f"{sum(1 for r in rep for q in r['pins'] if q['tracks_to'])} with a track to another part, "
              f"{sum(1 for r in rep for q in r['pins'] if q['vias_0_3mm'])} with vias within 0.3 mm")
        return
    if len(sys.argv) > 1 and sys.argv[1] == 'match':
        # find_copper.py match copper_front.json copper_back.json SIDES.json OUT.json
        front, back, sides = (json.load(open(f)) for f in sys.argv[2:5])
        pairs = match_vias(front, back, sides['back_to_front']['matrix'])
        confirmed = confirm_dots(front, back, sides['back_to_front']['matrix'])
        json.dump(dict(through_vias=pairs, tol_mm=THROUGH_MM, front_vias=len(front['vias']),
                       back_vias=len(back['vias']), confirmed=confirmed), open(sys.argv[5], 'w'))
        print(f"dark dots confirmed by the other side: {len(confirmed['front'])} front, {len(confirmed['back'])} back")
        print(f"{len(pairs)} vias seen on both sides (of {len(front['vias'])} front, {len(back['vias'])} back)")
        return
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('scan')
    ap.add_argument('out_dir')
    ap.add_argument('--side', required=True, choices=['front', 'back'])
    ap.add_argument('--region', help='X0,Y0,X1,Y1 in full-size pixels (default: everything)')
    ap.add_argument('--px-mm', type=float, default=PX_MM_FULL)
    ap.add_argument('--tall', help='.npy bool mask of tall parts at half size, to skip their tops')
    ap.add_argument('--parts', help="find_parts.py's JSON for this side: skip part bodies")
    ap.add_argument('--outline', help="register_sides.py's JSON: drop tracks and vias on or beyond the board's edge")
    ap.add_argument('--dots', action='store_true', help='also find dark dots as via candidates (via_candidates)')
    ap.add_argument('--confirmed', help="match's JSON: add the dark dots the other side confirms as vias")
    ap.add_argument('--holes', help="find_holes.py's JSON for this side: use its vias too")
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--tag', default='', help='suffix for the output names')
    ap.add_argument('--cache', action='store_true', help='keep (and reuse) the detections in OUT_DIR')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    global DOTS
    DOTS = a.dots
    region = tuple(int(v) for v in a.region.split(',')) if a.region else None
    tall = np.load(a.tall) if a.tall else None
    base = os.path.join(a.out_dir, f"copper_{a.side}{a.tag}")
    res = run(a.scan, a.out_dir, a.side, region, a.workers, a.px_mm, tall, a.parts,
              cache=base + '_cache.npz' if a.cache else None,
              outline_mm=json.load(open(a.outline))['outline_mm'][a.side] if a.outline else None,
              extra_vias_mm=json.load(open(a.confirmed))['confirmed'][a.side] if a.confirmed else None,
              holes=json.load(open(a.holes))['holes'] if a.holes else None)
    rep = report(res, a.side, os.path.basename(a.scan), a.px_mm)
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
