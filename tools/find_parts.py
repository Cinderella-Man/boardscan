#!/usr/bin/env python3
"""Find the parts on one scanned side of a board: where each one is, how big, which package,
which KiCad footprint and which printed designator.

  find_parts.py SIDE_IMAGE OUT.json [--side front|back] [--px-per-mm 252.2] [--ocr OCR.json]
                [--region x0,y0,x1,y1 (mm)] [--debug DEBUG.jpg]

Works on the squared, stitched scan of one side (square.py's output) at half size, which is
about 126 px per mm at the sample card's 252.2 px per mm: plenty for an 0402 part (1.0 x 0.5 mm,
126 x 63 px there), and four times less to read than full size.

How parts are found:
- **Solder.** Every soldered part ends in metal: the tinned end caps of a resistor or a
  capacitor, an IC's leads, the solder fillets around them. On black solder mask the solder is
  the bright, colourless thing in the picture. So is the silkscreen; it is told apart by its
  shape, long straight lines at most about 0.4 mm wide (two frames side by side merge into one
  line), and by the OCR's text boxes.
- **Two-terminal parts** (resistors, capacitors, inductors, diodes) are two solder blobs of the
  same size facing each other across a gap. Whether there is a part between them, or only the
  two pads of a footprint left empty, is decided from the gap: a part's end caps are as wide as
  its body and narrower along it than an empty pad, and the body bridges the gap edge to edge.
- **Bodies.** IC, MOSFET and choke bodies are matte dark grey, lighter than the glossy black
  mask, and rectangular; leads around them give the package.
- **Round capacitors** are bright brushed-aluminium discs.
- Heights, where known, help separate a part from the board around it.

Each part gets the package that its measured size matches best, a KiCad footprint chosen by
footprints.py from the measured body and pads, and the designator printed nearest to it.
"""
import argparse, json, math, os, sys

import cv2
import numpy as np

PX_PER_MM = 252.2

# ---------------------------------------------------------------- pixels


def lab_planes(rgb):
    """L* (0..255), and chroma, of an RGB picture, as float32."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32)
    chroma = np.hypot(lab[..., 1].astype(np.float32) - 128, lab[..., 2].astype(np.float32) - 128)
    return L, chroma


def _line_kernel(length, horizontal):
    return np.ones((1, length) if horizontal else (length, 1), np.uint8)


def silkscreen_lines(bright, px_mm, min_len_mm=1.0, max_width_mm=0.42, min_extent_mm=1.8):
    """The straight silkscreen lines among the bright pixels: runs along x or y at least
    `min_len_mm` long and at most `max_width_mm` wide, that belong to a line drawing at least
    `min_extent_mm` across (a frame, a long line). Pads longer than that are wider too (a
    connector finger or a MOSFET tab), and the end cap of a capacitor, a bright band up to
    1.6 mm long on an 1206, stands alone, so both stay."""
    out = np.zeros_like(bright)
    L = max(3, int(min_len_mm * px_mm))
    W = max(3, int(max_width_mm * px_mm))
    for horiz in (True, False):
        run = cv2.morphologyEx(bright, cv2.MORPH_OPEN, _line_kernel(L, horiz))
        thick = cv2.morphologyEx(run, cv2.MORPH_OPEN, _line_kernel(W, not horiz))
        out |= run & ~thick
    n, lab, st, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= min_extent_mm * px_mm
    out = keep[lab]
    return cv2.dilate(out, np.ones((5, 5), np.uint8))


def silk_bright(L, chroma, min_L=175):
    """Pixels white enough to be silkscreen (median L* about 230 on the sample card; the grey
    end caps of capacitors are about 160, so they don't count)."""
    Lb = cv2.blur(L, (3, 3))
    return ((Lb > min_L) & (chroma < 14)).astype(np.uint8)


def fill_small_holes(m, max_area):
    """Fill the holes in `m` smaller than `max_area` px: the dull, grey middle of a big
    solder joint. A silkscreen frame's inside is far bigger and stays open."""
    inv = (m == 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    small = np.zeros(n, bool)
    small[1:] = st[1:, cv2.CC_STAT_AREA] < max_area
    # a hole touching the picture's edge isn't known to be closed
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    small[edge] = False
    return m | small[lab].astype(np.uint8)


def metal_mask(rgb, px_mm, min_L=110, max_chroma=14, min_mm=0.16, L=None, chroma=None):
    """Solder and tinned metal: bright, colourless, not a silkscreen line, and at least
    `min_mm` across (thinner bright bits are silkscreen text, dust and fibres)."""
    if L is None:
        L, chroma = lab_planes(rgb)
    bright = ((L > min_L) & (chroma < max_chroma)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    bright = fill_small_holes(bright, (0.25 * px_mm) ** 2)
    lines = silkscreen_lines(silk_bright(L, chroma), px_mm)
    m = bright & ~lines
    # an end cap and its solder fillet can be split by a dark seam about 0.1 mm wide
    k = int(0.12 * px_mm) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) & ~lines
    r = int(min_mm * px_mm) | 1
    metal = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    # silkscreen for telling footprints apart: the long lines, shorter ones too, and every
    # bright thing too thin to be a pad (text, frame corners)
    r2 = int(0.24 * px_mm) | 1
    thin = bright & ~cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r2, r2)))
    silk = lines | silkscreen_lines(bright, px_mm, min_len_mm=0.5, min_extent_mm=1.2) | thin
    return metal, silk


# ---------------------------------------------------------------- solder blobs and pairs


def blobs(metal, px_mm, min_mm=0.2, max_mm=12.0):
    """Connected solder blobs: array of rows (x0, y0, x1, y1, area, cx, cy), in pixels."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(metal, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if max(w, h) < min_mm * px_mm or max(w, h) > max_mm * px_mm:
            continue
        out.append((x, y, x + w, y + h, a, cen[i][0], cen[i][1]))
    return np.array(out, np.float64).reshape(-1, 7), lab


def pairs(B, silk, px_mm, max_gap_mm=4.5, min_gap_mm=0.12):
    """Two blobs facing each other along x or y, alike in size, with no silkscreen line and
    no other blob between them: the two ends of a two-terminal part, or the two pads of an
    empty footprint. Each blob ends up in at most one pair, the closest one that is the
    closest for both. Returns rows (i, j, axis) with axis 0 = along x, 1 = along y."""
    cand = []
    nB = len(B)
    if nB < 2:
        return []
    for axis in (0, 1):
        lo, hi = (0, 2) if axis == 0 else (1, 3)        # along-axis extent columns
        clo, chi = (1, 3) if axis == 0 else (0, 2)      # across
        order = np.argsort(B[:, lo])
        for a_i, i in enumerate(order):
            bi = B[i]
            wi = bi[chi] - bi[clo]
            for j in order[a_i + 1:]:
                bj = B[j]
                gap = bj[lo] - bi[hi]
                if bj[lo] - bi[hi] > max_gap_mm * px_mm:
                    break
                if gap < min_gap_mm * px_mm:
                    continue
                wj = bj[chi] - bj[clo]
                if max(wi, wj) / max(min(wi, wj), 1) > 1.6:
                    continue
                ci, cj = (bi[clo] + bi[chi]) / 2, (bj[clo] + bj[chi]) / 2
                if abs(ci - cj) > 0.35 * min(wi, wj):
                    continue
                if max(bi[4], bj[4]) / max(min(bi[4], bj[4]), 1) > 2.5:
                    continue
                # the gap must be clear of silkscreen lines and of other blobs
                c0, c1 = int(max(bi[clo], bj[clo])), int(min(bi[chi], bj[chi]))
                m = int(0.07 * px_mm)       # a pad's bright rim reaches past its blob
                g0, g1 = int(bi[hi]) + m, int(bj[lo]) - m
                if c1 - c0 < 3:
                    continue
                band = silk[c0:c1, g0:g1] if axis == 0 else silk[g0:g1, c0:c1]
                if band.size and (band.mean(axis=0 if axis == 0 else 1) > 0.4).any():
                    continue
                cand.append((gap, i, j, axis))
    cand.sort()
    used = set()
    out = []
    for gap, i, j, axis in cand:
        if i in used or j in used:
            continue
        # nothing in between: no third blob overlapping the gap box
        lo, hi = (0, 2) if axis == 0 else (1, 3)
        clo, chi = (1, 3) if axis == 0 else (0, 2)
        g0, g1 = B[i, hi], B[j, lo]
        c0, c1 = max(B[i, clo], B[j, clo]), min(B[i, chi], B[j, chi])
        mid = ((B[:, lo] < g1) & (B[:, hi] > g0) & (B[:, clo] < c1) & (B[:, chi] > c0))
        mid[[i, j]] = False
        if mid.any():
            continue
        used.update((i, j))
        out.append((i, j, axis))
    return out


# ---------------------------------------------------------------- round capacitors


def ring_fit(silk, cx0, cy0, r_lo, r_hi, px_mm, reach_mm=2.0):
    """The circle of radius r_lo..r_hi best covered by silkscreen, centred within `reach_mm`
    of (cx0, cy0): (support, (x, y, r)) or None. Where a smaller circle inside scores nearly as
    well, the bigger one is taken."""
    reach = int(r_hi * 1.05 + (reach_mm + 0.2) * px_mm)
    X0, Y0 = int(cx0) - reach, int(cy0) - reach
    if X0 < 0 or Y0 < 0 or X0 + 2 * reach > silk.shape[1] or Y0 + 2 * reach > silk.shape[0]:
        return None
    sc = silk[Y0:Y0 + 2 * reach, X0:X0 + 2 * reach].astype(np.float32)
    win = np.zeros(sc.shape, np.float32)
    cv2.circle(win, (reach, reach), int(reach_mm * px_mm), 1, -1)
    found = []
    for rr in np.arange(r_lo, r_hi + 1e-6, 0.04 * px_mm):
        k = np.zeros((int(2 * rr) + 7,) * 2, np.float32)
        cv2.circle(k, (k.shape[1] // 2, k.shape[0] // 2), int(round(rr)), 1, max(1, int(0.12 * px_mm)))
        resp = cv2.filter2D(sc, -1, k / k.sum(), borderType=cv2.BORDER_CONSTANT) * win
        yy, xx = np.unravel_index(resp.argmax(), resp.shape)
        found.append((float(resp[yy, xx]), (float(X0 + xx), float(Y0 + yy), float(rr))))
    if not found:
        return None
    top = max(f[0] for f in found)
    return max((f for f in found if f[0] >= 0.9 * top), key=lambda f: f[1][2])


def round_caps(rgb, px_mm, min_d_mm=4.0, max_d_mm=13.0, seeds=(), min_support=0.6):
    """Radial (can) capacitors seen from above: a bright, brushed-aluminium disc inside a
    silkscreen ring. The disc finds them; the ring, being printed on the board, gives the
    footprint's centre (the top of a can 9 mm tall is shifted by parallax, up to about 0.5 mm
    on the sample card). The coloured stripe on the top marks the negative lead.
    Returns dicts with x, y (px), ring diameter d (mm), the can's diameter, and the angle from
    the centre toward the negative side (degrees, counter-clockwise as displayed)."""
    L, chroma = lab_planes(rgb)
    alu = ((L > 120) & (chroma < 30)).astype(np.uint8)
    # brushed tops are streaky and carry printing: close the streaks first
    r = int(0.5 * px_mm) | 1
    alu = cv2.morphologyEx(alu, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    r = int(1.5 * px_mm) | 1
    alu = cv2.morphologyEx(alu, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(alu, connectivity=8)
    silk = ((L > 150) & (chroma < 25)).astype(np.uint8)
    tops = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        d_eq = 2 * math.sqrt(a / math.pi) / px_mm
        if not (min_d_mm * 0.6 < d_eq < max_d_mm) or max(w, h) / max(min(w, h), 1) > 1.4:
            continue
        cnts, _ = cv2.findContours((lab[y:y + h, x:x + w] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        (ex, ey), er = cv2.minEnclosingCircle(cnts[0])
        if a / (math.pi * er * er) < 0.55 or 2 * er / px_mm < min_d_mm:   # round, allowing for the stripe
            continue
        tops.append((float(x + ex), float(y + ey), er, er * 1.0, er * 1.4))
    # seeds from elsewhere (the OCR read a value printed on a top): any size
    tops += [(float(sx), float(sy), None, min_d_mm / 2 * px_mm, max_d_mm / 2 * px_mm) for sx, sy in seeds]
    out = []
    for cx0, cy0, er, r_lo, r_hi in tops:
        if any(math.hypot(cx0 - o['top_x'], cy0 - o['top_y']) < 2.5 * px_mm for o in out):
            continue
        best = ring_fit(silk, cx0, cy0, r_lo, r_hi, px_mm)
        if best is None:
            continue
        if best[0] < min_support or 2 * best[1][2] / px_mm < min_d_mm + 1.0:
            continue
        cx, cy, rr = best[1]
        if er is None:                       # a seed: the top is about the ring's size
            er = rr * 0.92
        # the stripe that marks the negative lead: the part of the top that isn't aluminium,
        # in one solid piece (the printed value is thin and is opened away)
        m = np.zeros(L.shape, np.uint8)
        cv2.circle(m, (int(cx0), int(cy0)), int(er * 0.9), 1, -1)
        k = int(0.8 * px_mm) | 1
        stripe = cv2.morphologyEx((m & (alu == 0)).astype(np.uint8), cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        ys, xs = np.nonzero(stripe)
        neg = None
        if len(xs) > 0.08 * m.sum():
            neg = math.degrees(math.atan2(-(ys.mean() - cy0), xs.mean() - cx0)) % 360
        if any(math.hypot(cx - o['x'], cy - o['y']) < 2.5 * px_mm for o in out):
            continue
        out.append(dict(x=cx, y=cy, d_ring=2 * rr / px_mm, d_can=2 * er / px_mm, ring_support=best[0],
                        neg_angle=neg, top_x=cx0, top_y=cy0))
    # cans of one kind share one ring: a ring found much smaller than the usual one is the top's
    # own edge; look for the usual ring around it instead
    if len(out) >= 3:
        usual = float(np.median([o['d_ring'] for o in out]))
        for o in out:
            if o['d_ring'] < 0.92 * usual:
                again = ring_fit(silk, o['top_x'], o['top_y'], usual / 2 * 0.97 * px_mm, usual / 2 * 1.03 * px_mm, px_mm)
                if again and again[0] >= 0.75 * min_support:
                    o['x'], o['y'], o['d_ring'], o['ring_support'] = again[1][0], again[1][1], 2 * again[1][2] / px_mm, again[0]
    return out


# ---------------------------------------------------------------- repeated parts


def match_template(gray, tpl, thr, min_sep_px):
    """Every place where `tpl`, turned by 0/90/180/270 degrees, matches `gray`: rows
    (score, cx, cy, quarter_turns), best first, at least `min_sep_px` apart. np.rot90 turns
    counter-clockwise as displayed, so a part found with k turns sits at 90k degrees CCW from
    the example."""
    hits = []
    for k in range(4):
        tk = np.ascontiguousarray(np.rot90(tpl, k))
        r = cv2.matchTemplate(gray, tk, cv2.TM_CCOEFF_NORMED)
        th, tw = tk.shape
        mx = cv2.dilate(r, np.ones((int(min_sep_px),) * 2, np.uint8))
        ys, xs = np.nonzero((r >= mx) & (r > thr))
        hits += [(float(r[y, x]), x + tw / 2, y + th / 2, k) for y, x in zip(ys, xs)]
    hits.sort(reverse=True)
    keep = []
    for h in hits:
        if all(math.hypot(h[1] - q[1], h[2] - q[2]) > min_sep_px for q in keep):
            keep.append(h)
    return keep


def turn(dx, dy, k):
    """(dx, dy) turned k quarter turns counter-clockwise as displayed (y down)."""
    for _ in range(k % 4):
        dx, dy = dy, -dx
    return dx, dy


# Repeated parts of the sample card, each measured once on one example (side mm of the front
# scan, the example's own orientation): where to cut the template, how well a match must
# score, and the part's geometry relative to the template's centre. Pads are what can be
# seen: a PDFN's four pins and the visible strip of its drain tab; a choke's pads are under
# its body. `anchor` says what the centre was measured from.
SAMPLE_CARD_REPEATED = {
    "PDFN-8 5x6": dict(
        side="front", template=(43.8, 28.4, 7.5, 7.5), thr=0.42, sep_mm=4.0,
        centre=(0.45, 0.28), size=(4.9, 6.9), height=1.0,
        pads=[(-1.905, 3.06, 0.83, 0.78), (-0.635, 3.06, 0.83, 0.78), (0.635, 3.06, 0.83, 0.78),
              (1.905, 3.06, 0.83, 0.78), (0.0, -3.06, 4.9, 0.77)],
        pin1=(-1.905, 3.06), anchor="solder of the pins and the tab"),
    "choke 10x7": dict(
        side="front", template=(63.6, 25.9, 12.0, 9.0), thr=0.55, sep_mm=6.0,
        centre=(-0.5, 0.35), size=(10.0, 7.1), height=8.5, pads=[], pin1=None,
        anchor="the silkscreen outline's right and bottom edges; the top is 8.5 mm up and "
               "shifted by parallax"),
}


def repeated_parts(gray, px_mm, table, side, mm_of=lambda v: v):
    """Find every copy of each example in `table` (see SAMPLE_CARD_REPEATED) in `gray`, a
    picture of `side` at `px_mm`. Returns part dicts in side mm."""
    parts = []
    for pkg, ex in table.items():
        if ex["side"] != side:
            continue
        cx, cy, w, h = ex["template"]
        x0, y0 = int((cx - w / 2) * px_mm), int((cy - h / 2) * px_mm)
        tpl = gray[y0:y0 + int(h * px_mm), x0:x0 + int(w * px_mm)]
        tcx, tcy = (x0 + tpl.shape[1] / 2) / px_mm, (y0 + tpl.shape[0] / 2) / px_mm   # true centre
        dcx, dcy = cx + ex["centre"][0] - tcx, cy + ex["centre"][1] - tcy
        for score, mx, my, k in match_template(gray, tpl, ex["thr"], ex["sep_mm"] * px_mm):
            ox, oy = turn(dcx, dcy, k)
            px, py = mx / px_mm + ox, my / px_mm + oy
            w_, h_ = ex["size"] if k % 2 == 0 else ex["size"][::-1]
            pads = []
            for ddx, ddy, pw, ph in ex["pads"]:
                qx, qy = turn(ddx, ddy, k)
                pads.append(dict(x_mm=round(px + qx, 3), y_mm=round(py + qy, 3),
                                 w_mm=pw if k % 2 == 0 else ph, h_mm=ph if k % 2 == 0 else pw, shape="rect"))
            p1 = None
            if ex["pin1"]:
                qx, qy = turn(*ex["pin1"], k)
                p1 = [round(px + qx, 3), round(py + qy, 3)]
            parts.append(dict(x_mm=round(px, 3), y_mm=round(py, 3), w_mm=w_, h_mm=h_, angle_deg=90 * k,
                              package=pkg, height_mm=ex["height"], confidence=round(score, 3), pads=pads,
                              pin1=p1, how=f"template match ({score:.2f}) of one measured example"))
    return parts


# ---------------------------------------------------------------- two-terminal parts


def pair_candidates(B, lines, px_mm, max_gap_mm=3.5, min_gap_mm=0.1, max_blob_mm=4.0, max_area_ratio=3.0):
    """Every two blobs that could be the two ends of one part: facing each other along x or y,
    alike in size, with no silkscreen line across the gap and no other blob in it. Unlike
    pairs(), a blob may be in several candidates; a classifier picks among them."""
    out = []
    nB = len(B)
    big = np.maximum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]) > max_blob_mm * px_mm
    for axis in (0, 1):
        lo, hi = (0, 2) if axis == 0 else (1, 3)
        clo, chi = (1, 3) if axis == 0 else (0, 2)
        order = np.argsort(B[:, lo])
        for a_i, i in enumerate(order):
            if big[i]:
                continue
            bi = B[i]
            wi = bi[chi] - bi[clo]
            for j in order[a_i + 1:]:
                bj = B[j]
                gap = bj[lo] - bi[hi]
                if bj[lo] - bi[hi] > max_gap_mm * px_mm:
                    break
                if gap < min_gap_mm * px_mm or big[j]:
                    continue
                wj = bj[chi] - bj[clo]
                if max(wi, wj) / max(min(wi, wj), 1) > 1.7:
                    continue
                ci, cj = (bi[clo] + bi[chi]) / 2, (bj[clo] + bj[chi]) / 2
                if abs(ci - cj) > 0.4 * min(wi, wj):
                    continue
                if max(bi[4], bj[4]) / max(min(bi[4], bj[4]), 1) > max_area_ratio:
                    continue
                c0, c1 = int(max(bi[clo], bj[clo])), int(min(bi[chi], bj[chi]))
                m = int(0.07 * px_mm)
                g0, g1 = int(bi[hi]) + m, int(bj[lo]) - m
                if c1 - c0 < 3:
                    continue
                if g1 > g0:
                    band = lines[c0:c1, g0:g1] if axis == 0 else lines[g0:g1, c0:c1]
                    if band.size and (band.mean(axis=0 if axis == 0 else 1) > 0.4).any():
                        continue
                gl, gh = bi[hi], bj[lo]
                cl, ch = max(bi[clo], bj[clo]), min(bi[chi], bj[chi])
                mid = ((B[:, lo] < gh) & (B[:, hi] > gl) & (B[:, clo] < ch) & (B[:, chi] > cl))
                mid[[i, j]] = False
                if mid.any():
                    continue
                out.append((int(i), int(j), axis))
    return out


def pair_patch(rgb, B, i, j, axis, px_mm, size=(64, 32), margin_mm=0.25):
    """The pair's box plus a margin, turned so the pair lies along x, resized to `size`."""
    x0 = min(B[i, 0], B[j, 0]); y0 = min(B[i, 1], B[j, 1])
    x1 = max(B[i, 2], B[j, 2]); y1 = max(B[i, 3], B[j, 3])
    m = margin_mm * px_mm
    X0, Y0 = int(max(x0 - m, 0)), int(max(y0 - m, 0))
    X1, Y1 = int(min(x1 + m, rgb.shape[1])), int(min(y1 + m, rgb.shape[0]))
    p = rgb[Y0:Y1, X0:X1]
    if axis == 1:
        p = np.ascontiguousarray(np.rot90(p))
    return cv2.resize(p, size, interpolation=cv2.INTER_AREA)


def pair_features(rgb, L, chroma, metal, B, i, j, axis, px_mm):
    """Numbers that tell a fitted part from an empty footprint and from a wrong pairing:
    sizes, the gap, what fills the gap, and how the pair's box looks (HOG)."""
    from skimage.feature import hog
    lo, hi = (0, 2) if axis == 0 else (1, 3)
    clo, chi = (1, 3) if axis == 0 else (0, 2)
    bi, bj = B[i], B[j]
    along_i, along_j = (bi[hi] - bi[lo]) / px_mm, (bj[hi] - bj[lo]) / px_mm
    across_i, across_j = (bi[chi] - bi[clo]) / px_mm, (bj[chi] - bj[clo]) / px_mm
    gap = (bj[lo] - bi[hi]) / px_mm
    length = (bj[hi] - bi[lo]) / px_mm
    width = max(across_i, across_j)
    c0, c1 = int(max(bi[clo], bj[clo])), int(min(bi[chi], bj[chi]))
    g0, g1 = int(bi[hi]), int(bj[lo])
    sl = (slice(c0, c1), slice(g0, g1)) if axis == 0 else (slice(g0, g1), slice(c0, c1))
    gL, gC = L[sl], chroma[sl]
    # just outside the gap, across: board if it is a footprint, the body's edge if a part
    w = max(int(0.12 * px_mm), 2)
    if axis == 0:
        outs = [L[max(c0 - 2 * w, 0):max(c0 - w, 1), g0:g1], L[c1 + w:c1 + 2 * w, g0:g1]]
    else:
        outs = [L[g0:g1, max(c0 - 2 * w, 0):max(c0 - w, 1)], L[g0:g1, c1 + w:c1 + 2 * w]]
    outL = np.concatenate([o.ravel() for o in outs]) if any(o.size for o in outs) else np.array([0.0])
    fill_i = bi[4] / max((bi[2] - bi[0]) * (bi[3] - bi[1]), 1)
    fill_j = bj[4] / max((bj[2] - bj[0]) * (bj[3] - bj[1]), 1)
    f = [gap, length, width, along_i + along_j, abs(along_i - along_j), across_i / max(along_i, 1e-3),
         across_j / max(along_j, 1e-3), abs(across_i - across_j), fill_i, fill_j,
         gap / max(length, 1e-3), width / max(length, 1e-3)]
    if gL.size:
        f += [gL.mean(), gL.std(), np.percentile(gL, 10), np.percentile(gL, 90), gC.mean(),
              np.percentile(gC, 90), (gL > 110).mean()]
    else:
        f += [0] * 7
    f += [outL.mean(), outL.std(), (gL.mean() if gL.size else 0) - outL.mean()]
    p = pair_patch(rgb, B, i, j, axis, px_mm)
    pl = cv2.cvtColor(p, cv2.COLOR_RGB2LAB)
    f += list(hog(pl[..., 0], orientations=8, pixels_per_cell=(8, 8), cells_per_block=(1, 1), feature_vector=True))
    f += list(cv2.resize(pl[..., 0], (16, 8), interpolation=cv2.INTER_AREA).ravel() / 255.0)
    f += list(cv2.resize(pl[..., 2], (8, 4), interpolation=cv2.INTER_AREA).ravel() / 255.0)
    return np.array(f, np.float32)


def partish_mask(L, chroma, lines, px_mm):
    """Whatever stands out from the mask and isn't a silkscreen line: metal, ceramic bodies,
    coloured parts. A capacitor's beige body joins its two end caps into one rectangle."""
    m = (((L > 72) | ((chroma > 14) & (L > 55))) & (lines == 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    r = int(0.2 * px_mm) | 1
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))


def box_candidates(L, chroma, px_mm, max_len_mm=8.0):
    """Rectangles that may be one two-terminal part (or one empty two-pad footprint), from
    three sources: two solder blobs facing each other (a black resistor: two bright caps),
    one whole component (a capacitor: caps and beige body in one piece), and two components
    side by side (a capacitor whose dull caps split it). Rows (x0, y0, x1, y1, axis, source)
    in pixels; axis 0 = the part lies along x."""
    lines = silkscreen_lines(silk_bright(L, chroma), px_mm)
    metal, _ = metal_mask(None, px_mm, L=L, chroma=chroma)
    out = []
    B, _ = blobs(metal, px_mm)
    for i, j, a in pair_candidates(B, lines, px_mm):
        out.append((min(B[i, 0], B[j, 0]), min(B[i, 1], B[j, 1]), max(B[i, 2], B[j, 2]), max(B[i, 3], B[j, 3]), a, 0))
    P = partish_mask(L, chroma, lines, px_mm)
    B2, _ = blobs(P, px_mm, min_mm=0.5, max_mm=max_len_mm)
    for b in B2:
        w, h = (b[2] - b[0]) / px_mm, (b[3] - b[1]) / px_mm
        if 1.2 < max(w, h) / max(min(w, h), 1e-3) < 4.0 and b[4] > 0.6 * (b[2] - b[0]) * (b[3] - b[1]):
            out.append((b[0], b[1], b[2], b[3], 0 if w >= h else 1, 1))
    adj = pair_candidates(B2, lines, px_mm, max_gap_mm=0.4, min_gap_mm=-0.15, max_area_ratio=15.0)
    nxt = {}
    for i, j, a in adj:
        nxt.setdefault((i, a), []).append(j)
    for i, j, a in adj:
        for chain in [(i, j)] + [(i, j, k) for k in nxt.get((j, a), [])]:
            bb = B2[list(chain)]
            out.append((bb[:, 0].min(), bb[:, 1].min(), bb[:, 2].max(), bb[:, 3].max(), a, len(chain)))
    out = np.array(out, np.float64).reshape(-1, 6)
    # the same rectangle from two sources: keep one
    keep = []
    for k, r in enumerate(out):
        if all(abs(r[:4] - out[q, :4]).max() > 0.08 * px_mm or r[4] != out[q, 4] for q in keep):
            keep.append(k)
    return out[keep], metal


def box_features(rgb, L, chroma, metal, box, px_mm, size=(64, 32), margin_mm=0.2):
    """What a candidate rectangle looks like: its size, the colour and brightness of its
    middle and its ends, the solder at its ends, and the patch itself (HOG and a coarse
    copy), turned so the part lies along x."""
    from skimage.feature import hog
    x0, y0, x1, y1, axis = box[:5]
    X0, Y0, X1, Y1 = int(x0), int(y0), int(x1), int(y1)
    w, h = (X1 - X0) / px_mm, (Y1 - Y0) / px_mm
    ln, wd = (w, h) if axis == 0 else (h, w)
    sl = lambda a: a[Y0:Y1, X0:X1] if axis == 0 else np.rot90(a[Y0:Y1, X0:X1])
    Lb, Cb, Mb = sl(L), sl(chroma), sl(metal).astype(np.float32)
    n = Lb.shape[1]
    e, mid = slice(0, max(n // 4, 1)), slice(n // 3, max(2 * n // 3, n // 3 + 1))
    e2 = slice(n - max(n // 4, 1), n)
    f = [ln, wd, ln / max(wd, 1e-3), ln * wd]
    for part in (e, mid, e2):
        f += [Lb[:, part].mean(), Lb[:, part].std(), Cb[:, part].mean(), Mb[:, part].mean()]
    f += [Mb[:, e].mean() + Mb[:, e2].mean() - 2 * Mb[:, mid].mean(), Lb[:, mid].mean() - (Lb[:, e].mean() + Lb[:, e2].mean()) / 2]
    m = margin_mm * px_mm
    XA, YA = int(max(x0 - m, 0)), int(max(y0 - m, 0))
    XB, YB = int(min(x1 + m, rgb.shape[1])), int(min(y1 + m, rgb.shape[0]))
    ring = np.concatenate([L[YA:Y0, XA:XB].ravel(), L[Y1:YB, XA:XB].ravel(), L[Y0:Y1, XA:X0].ravel(), L[Y0:Y1, X1:XB].ravel()])
    f += [ring.mean() if ring.size else 0, ring.std() if ring.size else 0]
    p = rgb[YA:YB, XA:XB]
    if axis == 1:
        p = np.rot90(p)
    p = cv2.resize(np.ascontiguousarray(p), size, interpolation=cv2.INTER_AREA)
    pl = cv2.cvtColor(p, cv2.COLOR_RGB2LAB)
    f += list(hog(pl[..., 0], orientations=8, pixels_per_cell=(8, 8), cells_per_block=(1, 1), feature_vector=True))
    f += list(cv2.resize(pl[..., 0], (16, 8), interpolation=cv2.INTER_AREA).ravel() / 255.0)
    f += list(cv2.resize(pl[..., 2], (8, 4), interpolation=cv2.INTER_AREA).ravel() / 255.0)
    return np.array(f, np.float32)


def _tile_two_terminal(args):
    """One tile of two_terminal(): candidates, features and the classifier's verdicts."""
    path, x0, y0, x1, y1, px_mm, clf = args
    img = np.load(path, mmap_mode="r")
    rgb = np.ascontiguousarray(img[y0:y1, x0:x1])
    L, chroma = lab_planes(rgb)
    C, metal = box_candidates(L, chroma, px_mm)
    out = []
    if len(C) == 0:
        return out
    F = np.array([box_features(rgb, L, chroma, metal, b, px_mm) for b in C])
    pr = clf.predict_proba(F)
    for b, p in zip(C, pr):
        k = int(p.argmax())
        cls = str(clf.classes_[k])
        if cls == "X":
            continue
        bx = [float(b[0] + x0), float(b[1] + y0), float(b[2] + x0), float(b[3] + y0)]
        # boxes cut by the tile's edge are seen whole by the neighbouring tile
        m = 2
        if (b[0] < m and x0 > 0) or (b[1] < m and y0 > 0) or (b[2] > rgb.shape[1] - m) or (b[3] > rgb.shape[0] - m):
            continue
        # body colour in the middle third: a beige or brown body is a capacitor, black a resistor
        X0, Y0, X1, Y1 = [int(v) for v in b[:4]]
        if b[4] == 0:
            mid = (slice(Y0, Y1), slice(X0 + (X1 - X0) // 3, X1 - (X1 - X0) // 3))
        else:
            mid = (slice(Y0 + (Y1 - Y0) // 3, Y1 - (Y1 - Y0) // 3), slice(X0, X1))
        out.append(dict(box=bx, axis=int(b[4]), cls=cls, p=float(p[k]),
                        body_L=float(L[mid].mean()), body_chroma=float(chroma[mid].mean())))
    return out


def two_terminal(path, clf, px_mm, tile_px=2400, overlap_px=400, workers=8, region=None):
    """Every two-terminal part (and empty two-pad footprint) on a side: `path` is the side's
    picture as a .npy array (RGB), `clf` the trained classifier. Returns dicts with the box
    in pixels, axis, class P (part) or E (empty footprint) and the classifier's confidence,
    overlapping finds merged (the most confident one wins)."""
    from multiprocessing import Pool
    img = np.load(path, mmap_mode="r")
    H, W = img.shape[:2]
    X0, Y0, X1, Y1 = region or (0, 0, W, H)
    jobs = []
    for y in range(Y0, Y1, tile_px - overlap_px):
        for x in range(X0, X1, tile_px - overlap_px):
            jobs.append((path, x, y, min(x + tile_px, X1), min(y + tile_px, Y1), px_mm, clf))
    found = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_tile_two_terminal, jobs):
            found += r
    # most confident first; a part beats an empty footprint
    found.sort(key=lambda r: (r["cls"] != "P", -r["p"]))
    keep = []
    for r in found:
        a = r["box"]
        ok = True
        for q in keep:
            b = q["box"]
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if ix * iy > 0.25 * small:
                ok = False
                break
        if ok and r["p"] >= 0.5:
            keep.append(r)
    return keep


# ---------------------------------------------------------------- parts placed by hand

# Parts of the sample card found by eye on the gridded scan (one of a kind, so no template
# would pay off): package, centre in side mm, angle (CCW as displayed, the KiCad footprint's
# own sense) and how the orientation was read. Each is then fitted to the solder (fit()), so
# the hand position only has to be within about half a millimetre.
SAMPLE_CARD_SEEDS = {
    "front": [
        ("U505", "QFN-40 5x5 P0.4", 23.4, 16.95, 90, "pin 1 dot on the package, bottom left"),
        ("U506", "SOT-23-5", 35.6, 15.1, 270, "three leads up; pin 1 not marked"),
        ("Q130", "SOT-363", 39.6, 11.6, 0, "silkscreen triangle at pin 1, top left"),
        ("U14", "DFN-10 3x3", 44.4, 15.1, 0, "leads left and right; pin 1 not marked"),
        ("U852", "SOIC-8-EP", 54.97, 14.58, 180, "marking reads bottom to top, so pin 1 is bottom right"),
        ("L20", "inductor 7x7", 64.2, 14.25, 0, "two-terminal"),
        ("U853", "TO-252-3", 24.35, 42.65, 270, "leads up, tab down"),
        ("U8", "DFN-10 3x3", 32.28, 53.97, 90, "pin 1 dimple on the package, bottom left"),
        ("Q41", "SOT-23", 37.0, 55.9, 90, "one lead up, two down"),
        ("RS2", "2512", 54.0, 99.2, 0, "current-sense resistor R005"),
        ("U13", "PowerPAK 1212-8", 37.95, 68.4, 0, "four leads on the left; pin 1 not marked"),
    ],
    "back": [],
}


def local_metal(img, x_mm, y_mm, px_mm, r_mm=8.0):
    """The solder mask of a square around (x_mm, y_mm): (mask, x0_px, y0_px)."""
    H, W = img.shape[:2]
    x0, y0 = max(int((x_mm - r_mm) * px_mm), 0), max(int((y_mm - r_mm) * px_mm), 0)
    x1, y1 = min(int((x_mm + r_mm) * px_mm), W), min(int((y_mm + r_mm) * px_mm), H)
    rgb = np.ascontiguousarray(img[y0:y1, x0:x1])
    L, chroma = lab_planes(rgb)
    metal, _ = metal_mask(rgb, px_mm, L=L, chroma=chroma)
    return metal, x0, y0


def footprint_part(fp_id, x_mm, y_mm, angle, img=None, px_mm=None, reach_mm=0.6):
    """A part with a known footprint near (x_mm, y_mm): fitted to the solder when the picture
    is given, with the footprint's pads placed where they land. Returns (part dict, score)."""
    import footprints as F
    score = None
    if img is not None:
        metal, X0, Y0 = local_metal(img, x_mm, y_mm, px_mm)
        score, fx, fy = F.fit(metal, fp_id, x_mm * px_mm - X0, y_mm * px_mm - Y0, angle, px_mm, reach_mm)
        if score > 0.25:
            x_mm, y_mm = (fx + X0) / px_mm, (fy + Y0) / px_mm
    cx, cy = F.centre_of(fp_id)
    t = math.radians(angle)
    ox, oy = cx * math.cos(t) + cy * math.sin(t), -cx * math.sin(t) + cy * math.cos(t)
    P = F.placed_pads(fp_id, x_mm - ox, y_mm - oy, angle)
    xs = [p[1] - p[3] / 2 for p in P] + [p[1] + p[3] / 2 for p in P]
    ys = [p[2] - p[4] / 2 for p in P] + [p[2] + p[4] / 2 for p in P]
    pin1 = next(([round(p[1], 3), round(p[2], 3)] for p in P if p[0] == "1"), None)
    part = dict(x_mm=round(x_mm, 3), y_mm=round(y_mm, 3), w_mm=round(max(xs) - min(xs), 3),
                h_mm=round(max(ys) - min(ys), 3), angle_deg=angle % 360, footprint=fp_id,
                pads=[dict(x_mm=round(p[1], 3), y_mm=round(p[2], 3), w_mm=round(p[3], 3), h_mm=round(p[4], 3),
                           shape="rect", number=p[0]) for p in P],
                pin1=pin1)
    return part, score


# ---------------------------------------------------------------- putting a side together

KIND_OF_PREFIX = {"C": "C", "R": "R", "RS": "R", "L": "L", "LB": "L", "FB": "L", "FR": "R", "D": "D",
                  "F": "F", "Q": "Q", "MQ": "Q", "U": "U", "Y": "Y", "J": "J", "M": "M", "T": "T", "X": "Y"}


def prefix_of(designator):
    p = ""
    for ch in designator:
        if ch.isalpha():
            p += ch
        else:
            break
    return p


def chip_from_box(r, px_mm, populated=True):
    """A two-terminal find (two_terminal()) as a part: size code, kind (R or C, from the body's
    colour: beige, brown or white is a ceramic capacitor, black a resistor), footprint, and
    the two ends as its pads."""
    import footprints as F
    x0, y0, x1, y1 = [v / px_mm for v in r["box"]]
    length, width = (x1 - x0, y1 - y0) if r["axis"] == 0 else (y1 - y0, x1 - x0)
    if populated:
        code, err = F.chip_code(length, width)
        kind = "C" if (r["body_chroma"] > 9 or r["body_L"] > 95) else "R"
    else:
        # an empty footprint: the box spans the two pads, which reach about 0.4 to 0.7 mm
        # beyond a body's length
        code, err = F.chip_code(length - 0.35, width - 0.1, with_solder=False)
        kind = "R"
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    pl = 0.3 * length
    if r["axis"] == 0:
        pads = [(x0 + pl / 2, cy, pl, width), (x1 - pl / 2, cy, pl, width)]
    else:
        pads = [(cx, y0 + pl / 2, width, pl), (cx, y1 - pl / 2, width, pl)]
    return dict(x_mm=round(cx, 3), y_mm=round(cy, 3), w_mm=round(x1 - x0, 3), h_mm=round(y1 - y0, 3),
                angle_deg=0 if r["axis"] == 0 else 90, package=code, kind=kind,
                footprint=F.chip_footprint(code, kind), confidence=round(r["p"], 3),
                pads=[dict(x_mm=round(a, 3), y_mm=round(b, 3), w_mm=round(c, 3), h_mm=round(d, 3), shape="rect")
                      for a, b, c, d in pads],
                populated=populated, size_fit=round(err, 3),
                how="two-terminal classifier" + ("" if populated else " (empty footprint)"))


def inside(part, x, y, margin=0.0):
    return abs(x - part["x_mm"]) <= part["w_mm"] / 2 + margin and abs(y - part["y_mm"]) <= part["h_mm"] / 2 + margin


def edge_distance(part, x, y):
    """From (x, y) to the part's outline (0 inside); a round can's outline is its circle."""
    if part.get("package", "").startswith("CP radial"):
        return max(math.hypot(x - part["x_mm"], y - part["y_mm"]) - part["w_mm"] / 2, 0.0)
    dx = max(abs(x - part["x_mm"]) - part["w_mm"] / 2, 0.0)
    dy = max(abs(y - part["y_mm"]) - part["h_mm"] / 2, 0.0)
    return math.hypot(dx, dy)


def pair_designators(parts, labels, max_mm=3.0):
    """Give each printed label (dicts with text, x_mm, y_mm) to one part: among parts whose
    kind suits the label's prefix (C to capacitors, Q and MQ to transistors ...), by distance
    from the label's middle to the part's outline. Pairs are made closest first, so a label
    takes a part only if no other label is closer to it; a label whose own part wasn't found
    (an empty footprint the finder missed) is then left unpaired instead of claiming a
    neighbour. A label farther than `max_mm` (plus a little for big parts) from every suitable
    part stays unpaired."""
    cand = []
    for i, lb in enumerate(labels):
        kind = KIND_OF_PREFIX.get(prefix_of(lb["text"]))
        for j, p in enumerate(parts):
            pk = p.get("kind")
            ok = (kind == pk) or (kind in ("R", "C", "L", "D", "F") and pk in ("R", "C", "L", "D", "F") and p.get("how", "").startswith("two-terminal"))
            if not ok:
                continue
            d = edge_distance(p, lb["x_mm"], lb["y_mm"])
            if d > max_mm + 0.15 * max(p["w_mm"], p["h_mm"]):
                continue
            # a matching kind (C on a capacitor) is worth half a millimetre; an empty
            # footprint is a poorer home for a label than a part
            cand.append((d + (0.0 if kind == pk else 0.5) + (0.0 if p.get("populated", True) else 0.8), i, j))
    cand.sort()
    li, pj, pairs = set(), set(), []
    for c, i, j in cand:
        if i in li or j in pj:
            continue
        li.add(i)
        pj.add(j)
        pairs.append((i, j))
    return pairs, [i for i in range(len(labels)) if i not in li]