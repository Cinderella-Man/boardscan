#!/usr/bin/env python3
"""Find the parts on one scanned side of a board: where each one is, how big, which package,
which KiCad footprint and which printed designator.

  find_parts.py SCAN OUT.json --side front|back [--px-per-mm 252.2] [--work DIR]
                [--other-half OTHER_SIDE_half.npy] [--model-cache MODEL.pkl]
                [--sides sides.json] [--front-parts parts_front.json] [--workers 8]

SCAN is the squared, stitched scan of one side at full size (square.py's output). Everything is
done on it at half size (126 px per mm on the sample card: an 0402 part is 126 x 63 px), which is
read once and kept in DIR as <side>_half.npy, with the OCR's readings (<side>_ocr_*.json) and the
ids of earlier runs (ids_<side>.json), so a second run takes about a minute.

How parts are found (docs/parts.md has the numbers):
- Designators: RapidOCR at 1/2, 1/4 and 1/8 of full size, readings at one spot voting; light
  print on dark mask, 1.1 to 3 mm tall.
- Repeated big parts (power MOSFETs, chokes, GDDR5 memory, tantalums): template matching of one
  measured example of the sample card (SAMPLE_CARD_REPEATED, SAMPLE_CARD_TEMPLATES).
- Round capacitors: the aluminium top, then the silkscreen ring around it.
- One-of-a-kind parts: placed by eye (SAMPLE_CARD_SEEDS) and fitted to the solder.
- Small transistors and chip resistors: by the code printed on them (K72, 2R2 ...).
- Two-terminal chips and empty two-pad footprints: rectangles from solder blobs and whole
  components, scored by a classifier trained on hand labels (parts_labels.json, next to this
  file). The first run trains it (seconds; it needs both sides' half-size pictures, as the labels
  are on both: --other-half) and keeps it in --model-cache, outside git.
- The PCIe edge: the library footprint aligned on the gold fingers.

Solder vs silkscreen: both are bright and colourless; silkscreen is whiter and drawn in long thin
lines. Each part gets a footprint from footprints.py and the nearest label whose prefix suits it.
With --sides (the side registration: holes and the back-to-front transform), through-hole joints
are not taken for chips; --front-parts lets the back see the front's through-hole pads.
"""
import argparse, json, math, os, re, sys

import cv2
import numpy as np

PX_PER_MM = 252.2
SILK_MIN_LEN_MM = 1.0   # shortest straight silkscreen run taken for a line
EXTRA_CAP_SOURCE = os.environ.get('EXTRA_CAP_SOURCE', '1') == '1'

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
    lines = silkscreen_lines(silk_bright(L, chroma), px_mm, min_len_mm=SILK_MIN_LEN_MM)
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


GDDR5_ROWS = "ABCDEFGHJKLMNPRTUV"       # JEDEC ball rows, I O Q S W left out


def gddr5_balls(pitch=0.802):
    """The 170 balls of a GDDR5 FBGA (12 x 14 mm), as measured on the sample card's two
    empty memory footprints (M1, M2): 17 rows (A..V) by columns 1-5 and 10-14 at 0.8 mm
    (0.802 in the scan), ball A1 top left, rows down. Pads 0.4 mm."""
    out = []
    for r, row in enumerate(GDDR5_ROWS):
        for c in list(range(1, 6)) + list(range(10, 15)):
            out.append((f"{row}{c}", (c - 7.5) * pitch, (r - 8) * pitch, 0.4, 0.4))
    return out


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
    # M3, which sits turned 270 degrees from the ball map's own orientation (A1 top right)
    "GDDR5 BGA-170": dict(
        side="front", template=(158.87, 37.84, 15.4, 13.4), thr=0.5, sep_mm=10.0,
        centre=(0.0, 0.0), size=(14.2, 12.2), height=1.2,
        pads=[(*turn(x, y, 3), w, h) for _, x, y, w, h in gddr5_balls()],
        pad_names=[n for n, *_ in gddr5_balls()],
        pin1=turn(*gddr5_balls()[0][1:3], 3), anchor="the package outline; balls from M1/M2"),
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
            for n, (ddx, ddy, pw, ph) in enumerate(ex["pads"]):
                qx, qy = turn(ddx, ddy, k)
                pads.append(dict(x_mm=round(px + qx, 3), y_mm=round(py + qy, 3),
                                 w_mm=pw if k % 2 == 0 else ph, h_mm=ph if k % 2 == 0 else pw,
                                 shape="circle" if "pad_names" in ex else "rect"))
                if "pad_names" in ex:
                    pads[-1]["number"] = ex["pad_names"][n]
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
    lines = silkscreen_lines(silk_bright(L, chroma), px_mm, min_len_mm=SILK_MIN_LEN_MM)
    metal, _ = metal_mask(None, px_mm, L=L, chroma=chroma)
    out = []
    B, _ = blobs(metal, px_mm)
    for i, j, a in pair_candidates(B, lines, px_mm):
        out.append((min(B[i, 0], B[j, 0]), min(B[i, 1], B[j, 1]), max(B[i, 2], B[j, 2]), max(B[i, 3], B[j, 3]), a, 0))
    # where a tight silkscreen frame touches the end caps, the solder blobs above swallow
    # pieces of it: open the bright mask with a disk wider than a silkscreen line (0.24 mm),
    # which leaves end caps and pads and nothing of the frame
    if EXTRA_CAP_SOURCE:
        bright = ((L > 110) & (chroma < 14)).astype(np.uint8)
        r = int(0.24 * px_mm) | 1
        thick = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
        B3, _ = blobs(thick, px_mm, min_mm=0.25, max_mm=2.0)
        for i, j, a in pair_candidates(B3, lines, px_mm, max_gap_mm=1.6):
            out.append((min(B3[i, 0], B3[j, 0]), min(B3[i, 1], B3[j, 1]), max(B3[i, 2], B3[j, 2]), max(B3[i, 3], B3[j, 3]), a, 5))
    P = partish_mask(L, chroma, lines, px_mm)
    B2, _ = blobs(P, px_mm, min_mm=0.5, max_mm=max_len_mm)
    for b in B2:
        w, h = (b[2] - b[0]) / px_mm, (b[3] - b[1]) / px_mm
        if 1.2 < max(w, h) / max(min(w, h), 1e-3) < 4.0 and b[4] > 0.6 * (b[2] - b[0]) * (b[3] - b[1]):
            out.append((b[0], b[1], b[2], b[3], 0 if w >= h else 1, 1))
    # a row of identical chips side by side merges into one component: cut it into n
    for b in B2:
        w, h = (b[2] - b[0]) / px_mm, (b[3] - b[1]) / px_mm
        lo_, sh = max(w, h), min(w, h)
        if lo_ / max(sh, 1e-3) < 1.6 or not (0.9 <= sh <= 3.5):
            continue
        for n in range(2, 7):
            piece = lo_ / n
            if 0.45 <= piece / sh <= 0.8:
                for k in range(n):
                    if w >= h:
                        x0_ = b[0] + k * piece * px_mm
                        out.append((x0_, b[1], x0_ + piece * px_mm, b[3], 1, 4))
                    else:
                        y0_ = b[1] + k * piece * px_mm
                        out.append((b[0], y0_, b[2], y0_ + piece * px_mm, 0, 4))
    # end caps as whole components, a body apart (a dark brown body joins neither)
    if EXTRA_CAP_SOURCE:
        for i, j, a in pair_candidates(B2, lines, px_mm, max_gap_mm=2.5, min_gap_mm=0.3, max_blob_mm=2.0):
            out.append((min(B2[i, 0], B2[j, 0]), min(B2[i, 1], B2[j, 1]), max(B2[i, 2], B2[j, 2]), max(B2[i, 3], B2[j, 3]), a, 6))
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
        ("L20", "inductor 7x7", 64.1, 14.3, 0, "body 60.7-67.4 x 11.0-17.5 mm, leads at both sides"),
        ("C270", "0805", 69.45, 12.66, 90, "empty footprint, pads 1.77 mm apart"),
        ("C1255", "0805", 63.37, 71.97, 0, "empty footprint beside L24"),
        ("C1238", "0805", 63.37, 73.85, 0, "brown body between dull caps, 3.0 x 1.3 mm over its solder"),
        ("C1254", "0805", 63.37, 75.75, 0, "empty footprint beside L24"),
        ("R997", "0805", 63.82, 85.38, 0, "empty footprint"),
        ("R996", "0805", 63.82, 87.38, 0, "empty footprint"),
        ("Q526", "SOT-363", 68.65, 88.07, 90, "marking 1S, three leads above and three below at 0.65 mm; pin 1 not read"),
        ("U1", "SOIC-8", 25.31, 30.83, 90, "empty footprint; pin-1 dot by the bottom-left pad"),
        ("U4", "SOIC-8", 24.43, 52.3, 270, "empty footprint; pin-1 dot by the top-right pad"),
        (None, "0805", 64.26, 89.17, 0, "empty footprint (R994 or R995)"),
        (None, "0805", 64.26, 91.1, 0, "empty footprint (R994 or R995)"),
        ("U853", "TO-252-3", 24.35, 42.65, 270, "leads up, tab down"),
        ("U8", "DFN-10 3x3", 32.28, 53.97, 90, "pin 1 dimple on the package, bottom left"),
        ("Q41", "SOT-23", 37.0, 55.9, 90, "one lead up, two down"),
        ("RS2", "2512", 50.95, 98.6, 0, "current-sense resistor R005; body 47.6-54.3 mm"),
        ("R724", "1206", 37.99, 16.5, 90, "code 000, a 0 ohm link; label below, left of R725"),
        ("R725", "0805", 39.8, 16.45, 90, "empty footprint beside R724 (pads 1.85 mm apart: an 0805 land)"),
        (None, "1206", 140.15, 11.45, 0, "code 000, a 0 ohm link"),
        ("R543", "0805", 146.25, 17.43, 0, "empty footprint, label below"),
        ("U13", "DFN-8 3x3 P0.5", 38.03, 68.4, 0, "body 3.0 x 3.1 mm, four pins each side at 0.5 mm; pin 1 not marked"),
        ("U7", "DFN-8 3x3 P0.65", 85.45, 16.95, 0, "marking 7303; pin 1 not read"),
        ("D6", "SOT-23", 141.25, 16.75, 90, "one lead up, two down; marking L43"),
        ("Q10", "SOT-23", 165.2, 47.3, 180, "one lead left, two right"),
        ("Q12", "SOT-23", 165.1, 82.55, 180, "one lead left, two right"),
        ("Y1", "crystal 5032 on a 7050 land", 86.0, 35.3, 90, "27.000 MHz 5.0 x 3.2 mm crystal on four pads 2.8 x 5.6 mm apart (a 7050 land)"),
        ("RS3", "2512", 152.8, 19.8, 0, "current-sense resistor R005"),
        ("J12", "JST PH 1x04 vertical", 148.2, 12.6, 180, "fan header; pin 1 under the silkscreen triangle, right"),
        (None, "inductor 5x5", 90.4, 16.8, 0, "marking 1R0; pads under the body"),
        (None, "GPU BGA", 116.0, 56.9, 0, "NVIDIA GP106-090-A1; outline of the stiffener, balls not visible"),
    ],
    "back": [
        ("U3", "SOIC-8", 111.0, 29.5, 90, "IS25WQ040 flash; marking upright, so pin 1 bottom left"),
        ("U9", "DFN-10 3x3", 157.95, 37.85, 0, "uP1962S; pin 1 dot top left"),
        ("U27", "QFN-20 3x3 P0.4", 145.0, 93.74, 270, "uP1666Q; silkscreen triangle at pin 1, top right"),
        ("Q37", "DFN-8 3x3 P0.65", 165.5, 66.2, 90, "B3103; pin 1 dot bottom left"),
        ("Q38", "DFN-8 3x3 P0.65", 169.05, 64.4, 270, "B3103; pin 1 dot top right"),
        ("Q132", "SOT-23", 39.5, 45.7, 270, "two leads up, one down"),
        ("U19", "QFN-16 4x4 P0.65", 38.55, 58.15, 0, "INA3221; silkscreen triangle at pin 1, left"),
        ("Q515", "SOT-23", 38.35, 85.7, 270, "two leads up, one down"),
        (None, "SOT-23-6", 39.05, 88.75, 90, "marking 702E, upright, so pin 1 bottom left"),
        (None, "SOT-23", 41.85, 91.15, 270, "marking C8C4; two leads up, one down"),
        (None, "DFN-6 2x2 P0.65", 120.6, 15.1, 90, "marking N386, three pads seen on the right; pin 1 not read"),
        ("R618", "1206", 38.15, 92.1, 0, "code 101; label left of it"),
        ("Q568", "SOT-23", 144.16, 12.75, 90, "marking 1P, one lead up, two down"),
        ("Q11", "SOT-23", 92.6, 98.5, 90, "no marking seen, one lead up, two down"),
        ("C766", "0805", 109.35, 70.62, 90, "brown body, label above its frame"),
        ("C776", "0805", 111.62, 70.62, 90, "brown body, label above its frame"),
        (None, "1206", 103.15, 65.45, 90, "grey body between C773 and C783"),
    ],
}

# parts whose holes don't match any library footprint: pads measured on the scan (the holes'
# copper rings on the front, the joints on the back mapped through the side registration).
# J10 is a PCIe 6-pin (Mini-Fit Jr style) header, but its two rows are 4.3 mm apart, where
# KiCad 9's Mini-Fit Jr footprints have 5.5 mm. Pin 1 is the square pad, bottom right.
SAMPLE_CARD_MEASURED = {
    "front": [("J10", "PCIe 6-pin power header 2x03", (170.5, 16.15, 13.8, 20.3),
               [("1", 174.34, 24.72), ("2", 170.04, 24.79), ("3", 165.79, 24.78),
                ("4", 174.18, 20.40), ("5", 169.95, 20.42), ("6", 165.86, 20.49)], 2.8,
               "housing over the board edge, pins bent down into two rows of holes 4.2 mm "
               "apart in x and 4.3 mm in y"),
              ("C258", "2-pad land 8.7 x 2.8, empty", (73.35, 17.15, 8.7, 2.8),
               [("1", 70.22, 17.15), ("2", 76.47, 17.15)], (2.45, 2.8),
               "empty footprint: two 2.45 x 2.8 mm pads 6.25 mm apart, each with a hole")],
    "back": [],
}

# parts with no library footprint: outline only (mm)
PACKAGE_SIZE = {"GPU BGA": (39.9, 39.8), "inductor 5x5": (5.2, 5.2)}

# SOT codes printed on the sample card's small transistors and diodes (see marked_parts)
SAMPLE_CARD_SOT_CODES = r"(K72|^K7\d|^WM$|^1P$|^L?43\w?$|^138|^76\w?$)"


def local_metal(img, x_mm, y_mm, px_mm, r_mm=8.0):
    """The solder mask of a square around (x_mm, y_mm): (mask, x0_px, y0_px)."""
    H, W = img.shape[:2]
    x0, y0 = max(int((x_mm - r_mm) * px_mm), 0), max(int((y_mm - r_mm) * px_mm), 0)
    x1, y1 = min(int((x_mm + r_mm) * px_mm), W), min(int((y_mm + r_mm) * px_mm), H)
    rgb = np.ascontiguousarray(img[y0:y1, x0:x1])
    L, chroma = lab_planes(rgb)
    metal, _ = metal_mask(rgb, px_mm, L=L, chroma=chroma)
    return metal, x0, y0


def footprint_part(fp_id, x_mm, y_mm, angle, img=None, px_mm=None, reach_mm=0.6, metal=None):
    """A part with a known footprint near (x_mm, y_mm): fitted to the solder when the picture
    (or an already computed `metal` = (mask, x0_px, y0_px)) is given, with the footprint's
    pads placed where they land. Returns (part dict, score)."""
    import footprints as F
    score = None
    if img is not None or metal is not None:
        metal, X0, Y0 = metal if metal is not None else local_metal(img, x_mm, y_mm, px_mm)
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
    """A two-terminal find (two_terminal()) as a part: size code from the measured box
    (footprints.chip_code_measured), kind (R or C, from the body's colour: beige, brown or white
    is a ceramic capacitor, black a resistor), and the library footprint's own pads placed at
    the box's centre, along the part."""
    import footprints as F
    x0, y0, x1, y1 = [v / px_mm for v in r["box"]]
    length, width = (x1 - x0, y1 - y0) if r["axis"] == 0 else (y1 - y0, x1 - x0)
    code = F.chip_code_measured(length, width)
    kind = ("C" if (r["body_chroma"] > 9 or r["body_L"] > 95) else "R") if populated else "R"
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    fid = F.chip_footprint(code, kind)
    q, _ = footprint_part(fid, cx, cy, 0 if r["axis"] == 0 else 90)
    q.update(x_mm=round(cx, 3), y_mm=round(cy, 3), w_mm=round(x1 - x0, 3), h_mm=round(y1 - y0, 3),
             package=code, kind=kind, confidence=round(r["p"], 3), populated=populated,
             measured_mm=[round(length, 3), round(width, 3)], pin1=None,   # R and C have no pin 1
             how="two-terminal classifier" + ("" if populated else " (empty footprint)"))
    return q


def refine_chip(part, img, px_mm, reach_mm=0.4, gain=0.08):
    """Slide a two-terminal part's library pads over the solder within `reach_mm` and move it
    there if that covers clearly more of its pads with solder (by `gain`): the measured box
    can sit off along the part where a fillet is bigger at one end, or a neighbour's solder
    touches it. Returns the part (moved or not) and the fit score where it ends."""
    import footprints as F
    fid = part.get("footprint")
    if not fid or not part.get("pads"):
        return part, None
    lm = local_metal(img, part["x_mm"], part["y_mm"], px_mm, r_mm=3.0)
    _, here = footprint_part(fid, part["x_mm"], part["y_mm"], part["angle_deg"], px_mm=px_mm, reach_mm=0.0, metal=lm)
    q, best = footprint_part(fid, part["x_mm"], part["y_mm"], part["angle_deg"], px_mm=px_mm, reach_mm=reach_mm, metal=lm)
    if here is None or best is None or best < here + gain:
        return part, here
    # a real offset runs along the part (one fillet bigger than the other); a move across it
    # means the pads found a neighbour's solder
    dx, dy = q["x_mm"] - part["x_mm"], q["y_mm"] - part["y_mm"]
    across = abs(dy) if round(part["angle_deg"]) % 180 == 0 else abs(dx)
    if across > 0.12:
        return part, here
    out = dict(part)
    out.update(x_mm=q["x_mm"], y_mm=q["y_mm"], pads=q["pads"], moved_mm=[round(q["x_mm"] - part["x_mm"], 3), round(q["y_mm"] - part["y_mm"], 3)])
    return out, best


def empty_sot23(half, px_mm, parts, tile_px=2400, overlap_px=300):
    """Empty SOT-23 footprints: three bare pads in the SOT-23 triangle (the two pins of one
    side 1.9 mm apart, the lone pin 2.0 to 2.7 mm from them, on the sample card 2.4), the pads
    alike, pad-sized, with nothing else bright between them, and not under a fitted part. The
    pads come from the bright mask opened by a disk wider than a silkscreen line, so silkscreen
    digits can't pass for pads. The lone pin gives the turn; pins 1 and 2 can't be told apart."""
    from itertools import combinations
    from scipy.spatial import cKDTree
    import footprints as F
    fid = F.PACKAGES["SOT-23"]
    H, W = half.shape[:2]
    found = []
    for ty in range(0, H, tile_px - overlap_px):
        for tx in range(0, W, tile_px - overlap_px):
            rgb = np.ascontiguousarray(half[ty:ty + tile_px, tx:tx + tile_px])
            L, chroma = lab_planes(rgb)
            bright = ((L > 110) & (chroma < 14)).astype(np.uint8)
            r = int(0.24 * px_mm) | 1
            thick = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
            B, _ = blobs(thick, px_mm, min_mm=0.4, max_mm=1.3)
            if len(B) < 3:
                continue
            dims = np.stack([(B[:, 2] - B[:, 0]) / px_mm, (B[:, 3] - B[:, 1]) / px_mm], 1)
            ok = np.nonzero((dims.min(1) >= 0.35) & (dims.max(1) <= 1.3) &
                            (B[:, 4] > 0.6 * (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])))[0]
            if len(ok) < 3:
                continue
            cen = np.stack([B[:, 5], B[:, 6]], 1) / px_mm
            kd = cKDTree(cen[ok])
            seen = set()
            for i in ok:
                near = [ok[k] for k in kd.query_ball_point(cen[i], 3.0) if ok[k] != i]
                for j, k in combinations(near, 2):
                    tri = tuple(sorted((i, j, k)))
                    if tri in seen:
                        continue
                    seen.add(tri)
                    P = cen[list(tri)]
                    d = {(0, 1): np.hypot(*(P[0] - P[1])), (0, 2): np.hypot(*(P[0] - P[2])), (1, 2): np.hypot(*(P[1] - P[2]))}
                    (a_, b_), base = min(d.items(), key=lambda t: t[1])
                    lone = ({0, 1, 2} - {a_, b_}).pop()
                    sides = [d[tuple(sorted((a_, lone)))], d[tuple(sorted((b_, lone)))]]
                    v = P[lone] - (P[a_] + P[b_]) / 2
                    if abs(base - 1.95) > 0.2 or not (2.0 <= np.hypot(*v) <= 2.7) or abs(sides[0] - sides[1]) > 0.2:
                        continue
                    if min(abs(v[0]), abs(v[1])) > 0.25:            # along the board's axes only
                        continue
                    dd = dims[list(tri)]
                    if dd.max() / dd.min() > 2.2:
                        continue
                    x0, y0 = P.min(0)
                    x1, y1 = P.max(0)
                    if any(n not in tri and x0 < cen[n][0] < x1 and y0 < cen[n][1] < y1 for n in range(len(B))):
                        continue
                    centre = ((P[a_] + P[b_]) / 2 + P[lone]) / 2 + [tx / px_mm, ty / px_mm]
                    ang = int(round(math.degrees(math.atan2(-v[1], v[0])) / 90.0)) * 90 % 360
                    found.append((float(centre[0]), float(centre[1]), ang))
    out = []
    for x, y, a in found:
        if any(math.hypot(x - o["x_mm"], y - o["y_mm"]) < 1.0 for o in out):
            continue
        if any(inside(p, x, y, 0.2) for p in parts if p.get("populated", True)):
            continue
        q, _ = footprint_part(fid, x, y, a)
        q.update(package="SOT-23", kind="Q", populated=False, pin1=None, confidence=0.8,
                 how="empty footprint: three bare pads in the SOT-23 triangle; pins 1 and 2 not told apart")
        out.append(q)
    return out


def inside(part, x, y, margin=0.0):
    """(x, y) within the part's outline grown by `margin`; a round can's outline is a circle."""
    if part.get("package", "").startswith("CP radial"):
        return math.hypot(x - part["x_mm"], y - part["y_mm"]) <= part["w_mm"] / 2 + margin
    return abs(x - part["x_mm"]) <= part["w_mm"] / 2 + margin and abs(y - part["y_mm"]) <= part["h_mm"] / 2 + margin


def edge_distance(part, x, y):
    """From (x, y) to the part's outline (0 inside); a round can's outline is its circle."""
    if part.get("package", "").startswith("CP radial"):
        return max(math.hypot(x - part["x_mm"], y - part["y_mm"]) - part["w_mm"] / 2, 0.0)
    dx = max(abs(x - part["x_mm"]) - part["w_mm"] / 2, 0.0)
    dy = max(abs(y - part["y_mm"]) - part["h_mm"] / 2, 0.0)
    return math.hypot(dx, dy)


def label_distance(part, lb):
    """From a part's outline to a label: to the label's box where it has one (a long label
    beside a small part is far from it by its middle, near by its end), plus a quarter of the
    distance to its middle, so that of two parts at the label's two ends the one by the middle
    wins; without a box, to its middle."""
    dm = edge_distance(part, lb["x_mm"], lb["y_mm"])
    if not lb.get("box_mm"):
        return dm
    b = np.array(lb["box_mm"])
    x0, y0 = b.min(0)
    x1, y1 = b.max(0)
    if part.get("package", "").startswith("CP radial"):         # a round can: from its circle
        nx, ny = min(max(part["x_mm"], x0), x1), min(max(part["y_mm"], y0), y1)
        return max(math.hypot(nx - part["x_mm"], ny - part["y_mm"]) - part["w_mm"] / 2, 0.0) + 0.25 * dm
    dx = max(x0 - (part["x_mm"] + part["w_mm"] / 2), (part["x_mm"] - part["w_mm"] / 2) - x1, 0.0)
    dy = max(y0 - (part["y_mm"] + part["h_mm"] / 2), (part["y_mm"] - part["h_mm"] / 2) - y1, 0.0)
    return math.hypot(dx, dy) + 0.25 * dm


def pair_designators(parts, labels, max_mm=2.2):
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
            chipfam = ("R", "C", "L", "D", "F")
            semis = ("D", "Q", "U")      # a SOT-23 or a DFN may hold a diode, a transistor or an IC
            small_semi = p.get("package", "").startswith(("SOT", "DFN", "QFN-16", "QFN-20"))
            ok = (kind == pk) or (kind in chipfam and pk in chipfam and p.get("how", "").startswith("two-terminal")) \
                or (kind in semis and pk in semis and small_semi)
            if not ok:
                continue
            d = label_distance(p, lb)
            # a matching kind (C on a capacitor) is worth half a millimetre; an empty
            # footprint is a poorer home for a label than a part
            # a diode or inductor label on a chip with a ceramic-coloured body is unlikely
            # (R and C are told apart by body colour only, so mixing them costs little; a diode
            # or inductor label on a chip is unlikely, more so on a ceramic-coloured one). A
            # mismatch counts against the distance limit, so a far label of the wrong kind
            # stays unpaired rather than land on a neighbour (D5 on a capacitor 2.5 mm away)
            miss = (0.0 if kind == pk else 1.5 if (kind in ("D", "L") and pk == "C")
                    else 1.0 if (kind in ("D", "L") and pk == "R") else 0.3)
            if d + miss > max_mm + 0.15 * max(p["w_mm"], p["h_mm"]):
                continue
            cand.append((d + miss + (0.0 if p.get("populated", True) else 0.8), i, j))
    # big parts carry their labels farther out
    cand = [(c - (0.3 if parts[j]["w_mm"] * parts[j]["h_mm"] > 20 else 0.0), i, j) for c, i, j in cand]
    cand.sort()
    li, pj, pairs, used_text = set(), set(), [], set()
    while True:
        avail = [t for t in cand if t[1] not in li and t[2] not in pj]
        if not avail:
            break
        c0, _, j0 = avail[0]
        # labels about as close to this part as the closest one: the one with nowhere else
        # to go takes it
        rivals = [t for t in avail if t[2] == j0 and t[0] <= c0 + 0.15]
        def regret(t):
            other = [u[0] for u in avail if u[1] == t[1] and u[2] != j0]
            return (min(other) - t[0]) if other else 1e9
        c, i, j = max(rivals, key=lambda t: (regret(t), -t[0]))
        li.add(i)
        pj.add(j)
        if labels[i]["text"] in used_text:   # the same text read twice (a misread twin): the closer one has it
            continue
        used_text.add(labels[i]["text"])
        pairs.append((i, j))
    return pairs, [i for i in range(len(labels)) if i not in li]

# Small packages that come many times: one example each, placed by eye (package, side,
# x, y in side mm, angle, template width and height in mm, lowest match score). Every match
# is then fitted to the solder with the library footprint, so the example only has to be good
# enough to cut the template.
SAMPLE_CARD_TEMPLATES = [
    ("tantalum 7343", "back", 125.7, 39.15, 90, 6.0, 9.0, 0.40),
]


def templated_parts(img, gray8, px_mm, side, table=SAMPLE_CARD_TEMPLATES, scale=4):
    """Every copy of the examples in `table` on `side`: template matching on `gray8` (the
    side at 1/scale of `img`'s resolution), then each match fitted to the solder in `img`.
    Returns part dicts (side mm), confidence = the template score times the fit score."""
    import footprints as F
    px8 = px_mm / scale
    out = []
    for pkg, s, x, y, a, tw, th, thr in table:
        if s != side:
            continue
        fid = F.PACKAGES[pkg]
        ex, score = footprint_part(fid, x, y, a, img, px_mm)
        cx, cy = ex["x_mm"], ex["y_mm"]
        x0, y0 = int((cx - tw / 2) * px8), int((cy - th / 2) * px8)
        tpl = gray8[y0:y0 + int(th * px8), x0:x0 + int(tw * px8)]
        tcx, tcy = (x0 + tpl.shape[1] / 2) / px8, (y0 + tpl.shape[0] / 2) / px8
        for sc, mx, my, k in match_template(gray8, tpl, thr, 0.6 * min(tw, th) * px8):
            ox, oy = turn(cx - tcx, cy - tcy, k)
            q, fs = footprint_part(fid, mx / px8 + ox, my / px8 + oy, (a + 90 * k) % 360, img, px_mm, reach_mm=0.4)
            q.update(package=pkg, confidence=round(sc * max(fs or 0, 0), 3), template_score=round(sc, 3),
                     fit_score=round(fs, 3) if fs is not None else None,
                     how=f"template match ({sc:.2f}) of one example, fitted to the solder ({fs:.2f})")
            out.append(q)
    return out


MARKED_PACKAGES = ("SOT-23", "SOT-23-5", "SOT-23-6", "SOT-363")


RESISTOR_CODE = r"^(\d{3}|\d{2}R\d|\d?R\d{1,3}|R\d{3})$"     # 101, 2R2, 1R0, R005


def marked_parts(img, markings, px_mm, taken, packages=MARKED_PACKAGES, min_score=0.45, codes=None):
    """Small parts found by their marking: a code the OCR read is printed only on a fitted
    part. A resistor's value code (2R2, 101, R005) is tried as a chip resistor (0603 to 2512,
    lying either way); another code, if it is one of `codes` (a regex of the codes seen on the
    card's transistors), as each of `packages` at four angles. Each try is fitted to the
    solder within a millimetre; the best fit wins if it scores at least `min_score`. An empty
    footprint has no marking, so it can't be taken for a part this way (the solder alone can't
    tell the two apart: on this card a SOT-23's body is as black as the mask)."""
    import footprints as F
    out = []
    for m in markings:
        t = m["text"].strip()
        if set(t.upper()) <= set("0O.") and len(t) != 3 or len(t) > 8:
            continue
        transistor = bool(codes and re.search(codes, t, re.I))       # 138 is a SOT code here, not 13 ohm
        resistor = not transistor and re.match(RESISTOR_CODE, t.upper().replace("O", "0")) is not None
        if not resistor and not transistor:
            continue
        if any(inside(p, m["x_mm"], m["y_mm"], 0.3) for p in taken + out):
            continue
        if resistor:
            # the value is printed along the part; a bare number (101, 000) is a chip up to 1206
            sizes = ("0603", "0805", "1206") if t.isdigit() else ("0603", "0805", "1206", "2010", "2512")
            axes = (90,) if m.get("vertical") else (0,) if "vertical" in m else (0, 90)
            tries = [(F.chip_footprint(c, "R"), c, a) for c in sizes for a in axes]
        else:
            # the code runs along the body's long side, which is vertical at KiCad's angle 0
            # for SOT-23, SOT-23-5/6 and SOT-363 (the solder alone often prefers a wrong turn)
            angles = (0, 180) if m.get("vertical") else (90, 270) if "vertical" in m else (0, 90, 180, 270)
            tries = [(F.PACKAGES[p], p, a) for p in packages for a in angles]
        lm = local_metal(img, m["x_mm"], m["y_mm"], px_mm, r_mm=4.5)
        fits = []
        for n, (fid, pkg, a) in enumerate(tries):
            q, s = footprint_part(fid, m["x_mm"], m["y_mm"], a, px_mm=px_mm, reach_mm=1.0, metal=lm)
            # the marking is printed on the part: the fit has to cover it
            if s is not None and inside(q, m["x_mm"], m["y_mm"], -0.1):
                fits.append((s, n, (pkg, q)))
        if not fits:
            continue
        top = max(f[0] for f in fits)
        # a small chip fits inside a big one's solder: take the biggest that fits nearly as well
        best = max(fits, key=lambda f: (f[0] >= 0.9 * top, f[1] if resistor else f[0], f[0]))
        need = min_score + (0.1 if resistor and t.isdigit() else 0.0)   # a bare number may be a silk fragment
        if best[0] >= need:
            pkg, q = best[2]
            q.update(package=pkg, kind="R" if resistor else "Q" if pkg in ("SOT-23", "SOT-363") else "U",
                     marking=t, confidence=round(best[0], 3),
                     how=f"marking '{t}' read by OCR, fitted to the solder ({best[0]:.2f})"
                         + ("" if resistor else "; pin 1 not read"))
            out.append(q)
    return out


# ---------------------------------------------------------------- the classifier

LABELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parts_labels.json")


def label_features(labels, half_images, px_mm):
    """Features of the hand-labelled rectangles (parts_labels.json), each computed on the
    same crop of the side it was labelled on. half_images: side -> half-size RGB array."""
    X, y = [], []
    for R in labels["regions"]:
        img = half_images[R["side"]]
        x0, y0, x1, y1 = [int(v * px_mm) for v in R["region_mm"]]
        rgb = np.ascontiguousarray(img[y0:y1, x0:x1])
        L, chroma = lab_planes(rgb)
        metal, _ = metal_mask(rgb, px_mm, L=L, chroma=chroma)
        for lb in R["labels"]:
            b = [lb["box_mm"][0] * px_mm - x0, lb["box_mm"][1] * px_mm - y0,
                 lb["box_mm"][2] * px_mm - x0, lb["box_mm"][3] * px_mm - y0, lb["axis"]]
            X.append(box_features(rgb, L, chroma, metal, b, px_mm))
            y.append(lb["cls"])
    return np.array(X), np.array(y)


def train_classifier(half_images, px_mm, labels_path=LABELS, check=True):
    """Gradient boosting on the hand labels, deterministic (fixed seed). With `check`, prints
    5-fold cross-validated precision and recall per class first."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    labels = json.load(open(labels_path))
    X, y = label_features(labels, half_images, px_mm)
    make = lambda: HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=15,
                                                   class_weight="balanced", random_state=0)
    if check:
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        pred = cross_val_predict(make(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
        for c in sorted(set(y)):
            tp = ((pred == c) & (y == c)).sum()
            print(f"  class {c}: {int((y == c).sum())} labels, cross-validated precision "
                  f"{tp / max((pred == c).sum(), 1):.2f}, recall {tp / (y == c).sum():.2f}", flush=True)
    clf = make()
    clf.fit(X, y)
    return clf


def load_or_train(cache, half_images, px_mm, labels_path=LABELS):
    """The classifier from `cache` if it is newer than the labels, else trained and saved there.
    The cache is a pickle made by this program on this machine: keep it out of git."""
    import pickle
    if cache and os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(labels_path):
        return pickle.load(open(cache, "rb"))
    clf = train_classifier(half_images, px_mm, labels_path)
    if cache:
        with open(cache, "wb") as f:
            pickle.dump(clf, f)
    return clf


# ---------------------------------------------------------------- reading the silkscreen

PREFIXES = sorted("C R L Q U D J M Y T F FB FR RS PS TP SW CN LED X MQ LB".split(), key=len, reverse=True)
TOKEN = re.compile(r"(MQ|RS|FB|FR|LB|PS|TP|SW|CN|C|R|L|Q|U|D|J|M|Y|T|F|X)([0-9OIL]{1,4})(?![0-9])")


def designator(raw):
    """One OCR word -> a reference designator or None: a known prefix, then a number ('RSI1'
    -> 'RS11': O and I, L read as 0 and 1 in the number); a trailing letter is dropped."""
    t = raw.replace(" ", "")
    if not t.isascii() or not t.isalnum():
        return None
    t = t.upper()
    for p in PREFIXES:
        if t.startswith(p) and len(t) > len(p):
            rest = t[len(p):]
            if len(rest) > 1 and rest[-1].isalpha():
                rest = rest[:-1]
            if not any(c.isdigit() for c in rest):
                continue
            num = rest.translate(str.maketrans("OIL", "011"))
            if num.isdigit() and num[0] != "0" and len(num) <= 4:
                return p + num
    return None


def designators(raw):
    """All designators in one reading: 'Q568 Q569' and 'D514D513' hold two; a word of 0 and
    two or three digits is a Q read as 0 ('0545' -> 'Q545'). Returns [(designator, guessed)]."""
    out = []
    for w in raw.upper().replace("号", "").split():
        if re.fullmatch(r"0[1-9][0-9]{1,2}", w) and len(set(w[1:])) > 1:
            out.append(("Q" + w[1:], True))
            continue
        d = designator(w)
        if d:
            out.append((d, False))
            continue
        toks = [m.group(0) for m in TOKEN.finditer(w)]
        if len(toks) >= 2 and "".join(toks) == w:          # 'D514D513', not 'PG2Y37'
            out += [(d, False) for d in map(designator, toks) if d]
    return out


def _ocr_init():
    global _ENGINE
    import logging
    logging.disable(logging.WARNING)
    from rapidocr import RapidOCR
    _ENGINE = RapidOCR()


def _ocr_tile(args):
    t, x0, y0, f = args
    out = []
    tw = t.shape[1]
    for rot in (0, 1):
        r = _ENGINE(np.ascontiguousarray(np.rot90(t, rot)[:, :, ::-1]))
        for box, txt, sc in zip(r.boxes if r.boxes is not None else [], r.txts or [], r.scores or []):
            b = np.array(box, float)
            if rot:
                b = np.stack([tw - 1 - b[:, 1], b[:, 0]], axis=1)
            out.append(dict(t=txt, sc=round(float(sc), 3), box=((b + [x0, y0]) * f).round(1).tolist()))
    return out


def read_text(half, factor, tile=2000, overlap=300, workers=4):
    """Every reading RapidOCR makes on the side shrunk to 1/factor of full size (half = the
    half-size picture), each tile also turned 90 degrees. Boxes in full-size pixels."""
    from multiprocessing import Pool
    k = factor // 2
    H, W = half.shape[:2]
    jobs = []
    for y in range(0, max(H // k - overlap, 1), tile - overlap):
        for x in range(0, max(W // k - overlap, 1), tile - overlap):
            t = np.ascontiguousarray(half[y * k:(y + tile) * k, x * k:(x + tile) * k])
            if k > 1:
                t = cv2.resize(t, (t.shape[1] // k, t.shape[0] // k), interpolation=cv2.INTER_AREA)
            jobs.append((t, x, y, factor))
    out = []
    with Pool(workers, initializer=_ocr_init) as pool:
        for r in pool.imap_unordered(_ocr_tile, jobs):
            out += r
    return out


def labels_from_readings(readings_by_scale, half, px_full, min_score=0.6):
    """Designator labels from the readings of all scales: the same text at one spot from
    several scales votes; kept if it is silkscreen (light print on dark, the light part bright)
    and 1.1 to 3 mm tall (part markings are smaller, embossed markings bigger); the same
    label read twice nearby, or a fragment of a longer one, counted once."""
    hits = []
    for s, R in readings_by_scale.items():
        per = []
        for r in R:
            if r["sc"] < min_score:
                continue
            b = np.array(r["box"])
            w, h = np.ptp(b[:, 0]), np.ptp(b[:, 1])
            ds = designators(r["t"])
            for k, (d, guessed) in enumerate(ds):
                f = (k + 0.5) / len(ds)
                cx, cy = (b[:, 0].min() + f * w, b[:, 1].mean()) if w >= h else (b[:, 0].mean(), b[:, 1].min() + f * h)
                per.append((d, r["sc"] * (0.9 if guessed else 1), cx, cy, 90 if h > w else 0, min(w, h), b if len(ds) == 1 else None))
        per.sort(key=lambda t: (-min(len(t[0]), 4), -t[1]))
        kept = []
        for p in per:
            if all(math.hypot(p[2] - q[2], p[3] - q[3]) > 0.8 * px_full for q in kept):
                kept.append(p)
        hits += [(p, s) for p in kept]
    clusters = []
    for p, s in sorted(hits, key=lambda t: -t[0][1]):
        for c in clusters:
            if math.hypot(c["x"] - p[2], c["y"] - p[3]) < 0.8 * px_full:
                c["hits"].append((p, s))
                break
        else:
            clusters.append(dict(x=p[2], y=p[3], hits=[(p, s)]))
    out = []
    from collections import Counter
    for c in clusters:
        votes = Counter(p[0] for p, s in c["hits"])
        best = max(votes, key=lambda t: (votes[t], len(t), max(p[1] for p, s in c["hits"] if p[0] == t)))
        hs = [p for p, s in c["hits"] if p[0] == best]
        box = next((p[6] for p in hs if p[6] is not None), None)
        hpx = float(np.mean([p[5] for p in hs]))
        if box is None:
            cx, cy = float(np.mean([p[2] for p in hs])), float(np.mean([p[3] for p in hs]))
            box = np.array([[cx - hpx, cy - hpx / 2], [cx + hpx, cy + hpx / 2]])
        # silkscreen test, on the half-size picture
        b2 = box / 2
        x0, y0 = np.floor(b2.min(0)).astype(int)
        x1, y1 = np.ceil(b2.max(0)).astype(int)
        roi = cv2.cvtColor(np.ascontiguousarray(half[max(y0, 0):y1, max(x0, 0):x1]), cv2.COLOR_RGB2GRAY)
        if roi.size < 30:
            continue
        t, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        light = roi > t
        frac, lum = light.mean(), (roi[light].mean() if light.any() else 0)
        if not (frac < 0.5 and lum >= 80 and 1.1 <= hpx / px_full <= 3.0):
            continue
        out.append(dict(text=best, votes=votes[best], x_mm=float(np.mean([p[2] for p in hs])) / px_full,
                        y_mm=float(np.mean([p[3] for p in hs])) / px_full, box_mm=(box / px_full).round(3).tolist()))
    out.sort(key=lambda d: (-d["votes"], -len(d["text"])))
    keep = []
    for d in out:
        if not any((d["text"] == k["text"] and math.hypot(d["x_mm"] - k["x_mm"], d["y_mm"] - k["y_mm"]) < 4)
                   or (k["text"].startswith(d["text"]) and math.hypot(d["x_mm"] - k["x_mm"], d["y_mm"] - k["y_mm"]) < 1.6)
                   for k in keep):
            keep.append(d)
    return keep


def markings_from_readings(readings_by_scale, px_full):
    """Part markings: readings that are not designators, or look like one but are smaller
    than silkscreen (a K72 on a SOT-23), at most 1.6 mm tall; readings within 1.5 mm merged."""
    R = []
    for s, rs in readings_by_scale.items():
        for r in rs:
            if r["sc"] < 0.7:
                continue
            b = np.array(r["box"])
            w, h = np.ptp(b[:, 0]), np.ptp(b[:, 1])
            t = r["t"].strip().replace("号", "")
            hmm = min(w, h) / px_full
            if len(t) < 2 or (designators(t) and hmm >= 1.1) or hmm > 1.6:
                continue
            R.append((b[:, 0].mean() / px_full, b[:, 1].mean() / px_full, t, hmm, r["sc"], bool(h > w)))
    cl = []
    for x, y, t, hh, sc, vert in sorted(R, key=lambda r: (-len(r[2]), -r[4])):
        for c in cl:
            if math.hypot(c["x_mm"] - x, c["y_mm"] - y) < 1.5:
                c["texts"].append(t)
                break
        else:
            cl.append(dict(x_mm=round(x, 3), y_mm=round(y, 3), texts=[t], height_mm=round(hh, 2), vertical=vert))
    for c in cl:
        c["text"] = max(set(c["texts"]), key=lambda t: (c["texts"].count(t), len(t)))
        del c["texts"]
    return cl


# ---------------------------------------------------------------- one side, start to end

# labels that can't be read because they are half under their part (found by eye)
SAMPLE_CARD_HAND_LABELS = {"front": [("L24", 63.73, 80.81), ("L6", 63.195, 39.19)],
                           "back": [("Q534", 117.19, 12.68),       # between Q534 and Q535, printed above it
                                    ("Q569", 147.36, 12.75),       # beside Q568, one digit apart
                                    ("C737", 107.32, 69.6)]}       # printed above its frame

# the card's empty GDDR5 footprints, the ball map fitted to their bare balls (0.018 mm RMS)
SAMPLE_CARD_EMPTY_BGA = {"front": [("M2", 113.074, 20.304, 0), ("M1", 131.358, 20.298, 180)], "back": []}

KIND_OF_PACKAGE = {"GPU BGA": "U", "inductor 5x5": "L", "crystal 5032 4-pad": "Y", "crystal 5032 on a 7050 land": "Y",
                   "Mini-Fit Jr 2x03 horizontal": "J", "JST PH 1x04 vertical": "J"}


def pcie_edge(half, px_mm, fp_id="Connector_PCBEdge:BUS_PCIexpress_x16"):
    """The card-edge connector: the gold fingers along the bottom of the side (yellow, bright)
    found column by column, and the library footprint's F.Cu pads slid along x to match them.
    Returns (part, note) or (None, reason)."""
    import footprints as F
    H, W = half.shape[:2]
    y0 = int(H * 0.8)
    lab = cv2.cvtColor(np.ascontiguousarray(half[y0:]), cv2.COLOR_RGB2LAB).astype(np.float32)
    gold = (lab[..., 2] - 128 > 25) & (lab[..., 0] > 90)
    frac = gold.mean(1)                     # the fingers fill about 40 % of the width
    rows = np.nonzero(frac > 0.5 * frac.max())[0] if frac.max() > 0.15 else np.array([], int)
    if len(rows) < 3:
        return None, "no row of gold fingers"
    band = gold[rows.min():rows.max() + 1].mean(0) > 0.5
    xs, i = [], 0
    while i < len(band):
        if band[i]:
            j = i
            while j < len(band) and band[j]:
                j += 1
            if 0.3 < (j - i) / px_mm < 1.0:        # a finger, not the bare yellow board beside them
                xs.append((i + j) / 2 / px_mm)
            i = j
        else:
            i += 1
    xs = np.array(xs)
    if len(xs) < 20:
        return None, f"only {len(xs)} fingers"
    fx = np.array(sorted(p[1] for p in F.pads(fp_id) if p[0].startswith("B")))
    # the key: the widest gap between fingers. Align the long section after it (B12 on), which
    # carries most of the signals; the library's gap may differ from the card's (it does on
    # the sample card: 3.0 mm in KiCad 9, 4.0 mm on the card)
    g = int(np.argmax(np.diff(xs)))
    fg = int(np.argmax(np.diff(fx)))
    lx, lf = xs[g + 1:], fx[fg + 1:]
    n = min(len(lx), len(lf))
    off = float(np.median(lx[:n] - lf[:n]))
    res = np.abs(lx[:n] - (lf[:n] + off))
    short_off = float(np.median(xs[:g + 1][-min(g + 1, fg + 1):] - fx[:fg + 1][-min(g + 1, fg + 1):] - off))
    best = (float(np.median(res)), off)
    top = (y0 + rows.min()) / px_mm
    cx, cy = F.centre_of(fp_id)
    padh = max(p[4] for p in F.pads(fp_id))
    part, _ = footprint_part(fp_id, best[1] + cx, top + padh / 2 + cy, 0)
    gaps = np.diff(xs)
    note = (f"{len(xs)} gold fingers, pitch {np.median(gaps):.4f} mm; footprint aligned on the long "
            f"section after the key (median residual {best[0]:.3f} mm); the short section is "
            f"{short_off:+.2f} mm off the card's fingers (key gap {np.diff(xs)[g]:.2f} mm on the card, "
            f"{np.diff(fx)[fg]:.2f} in the footprint)")
    return part, note


def assemble(side, half, px_full, labels, markings, clf, holes=(), front_parts=(), back_to_front=None,
             registry=None, workers=8, half_path=None, cap_seeds=()):
    """All finders on one side, then the pairing of labels to parts. Returns (parts, unpaired)."""
    import footprints as F
    px = px_full / 2
    g8 = cv2.cvtColor(cv2.resize(np.ascontiguousarray(half[::2, ::2]), None, fx=0.5, fy=0.5,
                                 interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    rgb8 = cv2.resize(np.ascontiguousarray(half[::2, ::2]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    px8 = px_full / 8
    parts = []
    # 1. repeated parts
    for r in repeated_parts(g8, px8, SAMPLE_CARD_REPEATED, side):
        pkg = r["package"]
        fid = F.PACKAGES.get(pkg)
        r["kind"] = "Q" if pkg.startswith("PDFN") else "M" if pkg.startswith("GDDR5") else "L"
        r["footprint"] = fid
        r["marking"] = {"choke 10x7": "R22", "GDDR5 BGA-170": "SAMSUNG K4G80325FB-HC25"}.get(pkg)
        if fid and pkg.startswith("PDFN"):
            r["angle_deg"], _ = F.best_angle(fid, [(p["x_mm"], p["y_mm"], p["w_mm"], p["h_mm"]) for p in r["pads"]], r["pin1"])
        if pkg.startswith("GDDR5"):
            r["angle_deg"] = (270 + r["angle_deg"]) % 360
            r["footprint_generated"] = ("GDDR5 FBGA-170 12x14 mm, 0.8 mm (0.802 in the scan), 17 rows A-V x "
                                        "columns 1-5, 10-14, A1 top left at angle 0; measured on the empty M1/M2")
        parts.append(r)
    # 2. round capacitors (seeded also by values the OCR read on their tops)
    if side == "front":
        caps = round_caps(rgb8, px8, seeds=[(x * px8, y * px8) for x, y in cap_seeds])
        for c in caps:
            if c["neg_angle"] is None:
                sib = [o["neg_angle"] for o in caps if o is not c and o["neg_angle"] is not None
                       and abs(o["d_ring"] - c["d_ring"]) < 0.3 and abs(o["x"] - c["x"]) < 3 * px8]
                c["neg_angle"] = sorted(sib)[len(sib) // 2] if sib else 0
        for c in caps:
            x, y = c["x"] / px8, c["y"] / px8
            a = int(round(c["neg_angle"] / 90.0)) * 90 % 360
            fid = "Capacitor_THT:CP_Radial_D8.0mm_P3.50mm" if 7.6 < c["d_ring"] < 9.8 else None
            if fid:
                q, _ = footprint_part(fid, x, y, a)
            else:
                q = dict(x_mm=x, y_mm=y, angle_deg=a, pads=[], pin1=None, footprint=None)
            q.update(package=f"CP radial D{round(c['d_ring'] - 0.7)}", kind="C", height_mm=9.0,
                     confidence=round(c["ring_support"], 3), w_mm=round(c["d_ring"], 2), h_mm=round(c["d_ring"], 2),
                     how="aluminium top + silkscreen ring; polarity from the stripe on the top")
            parts.append(q)
    # 3. hand-placed parts, fitted to the solder
    for dsg, pkg, x, y, a, note in SAMPLE_CARD_SEEDS[side]:
        fid = F.PACKAGES.get(pkg) or (F.chip_footprint(pkg, prefix_of(dsg or "R")[0]) if pkg in F.CHIP else None)
        kind = KIND_OF_PACKAGE.get(pkg) or KIND_OF_PREFIX.get(prefix_of(dsg or ("R" if pkg in F.CHIP else "U")), "U")
        if fid:
            # chips and inductors are placed by eye to a tenth of a millimetre; a solder fit
            # would drag them toward a neighbour's pads
            q, score = footprint_part(fid, x, y, a, half, px,
                                      reach_mm=0.0 if pkg in F.CHIP or pkg.startswith(("inductor", "crystal")) else 0.6)
            if pkg == "SOT-23":          # most of the card's SOT-23 lands are wide, a few narrow
                q2, s2 = footprint_part("Package_TO_SOT_SMD:SOT-23", x, y, a, half, px)
                if s2 is not None and score is not None and s2 > score:
                    q, score = q2, s2
            how = f"placed by hand, fitted to the solder ({score:.2f}); {note}"
        else:
            w, h = PACKAGE_SIZE[pkg]
            q, score = dict(x_mm=x, y_mm=y, w_mm=w, h_mm=h, angle_deg=a, footprint=None, pads=[], pin1=None), None
            how = f"placed by hand (outline only, no library footprint); {note}"
        q.update(package=pkg, kind=kind, confidence=round(score, 3) if score is not None else None,
                 designator_hint=dsg, how=how)
        if note.startswith("empty"):
            q["populated"] = False
        if pkg in F.CHIP:
            q["pin1"] = None
        parts.append(q)
    for dsg, pkg, (bx, by, bw, bh), pins, pd, note in SAMPLE_CARD_MEASURED[side]:
        empty = note.startswith("empty")
        if isinstance(pd, tuple):                     # rectangular pads w x h
            pads = [dict(x_mm=x, y_mm=y, w_mm=pd[0], h_mm=pd[1], shape="rect", number=n) for n, x, y in pins]
            gen = f"{len(pins)} rectangular pads {pd[0]} x {pd[1]} mm as measured"
        else:
            pads = [dict(x_mm=x, y_mm=y, w_mm=pd, h_mm=pd, shape="circle", number=n) for n, x, y in pins]
            gen = f"{len(pins)} round THT pads {pd} mm at the measured holes"
        parts.append(dict(x_mm=bx, y_mm=by, w_mm=bw, h_mm=bh, angle_deg=0, package=pkg, kind=prefix_of(dsg),
                          footprint=None, footprint_generated=gen, pads=pads, populated=not empty,
                          pin1=None if empty else [pins[0][1], pins[0][2]], confidence=0.9, designator_hint=dsg,
                          how=f"measured on the scan; {note}"))
    # 4. small packages by template (tantalums)
    for q in templated_parts(half, g8, px, side):
        if not any(inside(b, q["x_mm"], q["y_mm"]) for b in parts):
            q["kind"] = "C" if q["package"].startswith("tantalum") else "U"
            parts.append(q)
    # 5. the edge connector and the empty BGA footprints
    if side == "front":
        q, note = pcie_edge(half, px)
        if q:
            q.update(package="PCIe x16 edge", kind="J", confidence=0.95, designator_hint=None, how=note)
            parts.append(q)
    for dsg, x, y, a in SAMPLE_CARD_EMPTY_BGA[side]:
        pads = []
        for n, bx, by, bw, bh in gddr5_balls():
            qx, qy = turn(bx, by, a // 90)
            pads.append(dict(x_mm=round(x + qx, 3), y_mm=round(y + qy, 3), w_mm=0.4, h_mm=0.4, shape="circle", number=n))
        parts.append(dict(x_mm=x, y_mm=y, w_mm=12.2, h_mm=14.2, angle_deg=a, package="GDDR5 BGA-170", kind="M",
                          footprint=None, footprint_generated="GDDR5 FBGA-170 12x14 mm, 0.8 mm, 17 rows A-V x columns "
                          "1-5, 10-14, A1 top left at angle 0; measured on this footprint", pads=pads,
                          pin1=[pads[0]["x_mm"], pads[0]["y_mm"]], populated=False, confidence=0.95,
                          designator_hint=dsg, how="empty footprint: the ball pads fitted to the GDDR5 ball map"))
    big = list(parts)
    # 6. two-terminal parts and empty two-pad footprints
    textboxes = [np.array(l["box_mm"]) for l in labels]
    chips = []
    for r in two_terminal(half_path, clf, px, workers=workers):
        q = chip_from_box(r, px, populated=(r["cls"] == "P"))
        L_, W_ = q["measured_mm"]
        if W_ < 0.35 or L_ / W_ > 5.0:          # a strip of solder or silkscreen, not a chip
            continue
        # inside a big part (its body hides the board), or on a small one's pads
        if any(inside(b, q["x_mm"], q["y_mm"], 0.3 if b["w_mm"] * b["h_mm"] > 20 else -0.05) for b in big):
            continue
        if q["populated"]:
            q, _ = refine_chip(q, half, px)
        if any(tb[:, 0].min() - 0.1 < q["x_mm"] < tb[:, 0].max() + 0.1 and
               tb[:, 1].min() - 0.1 < q["y_mm"] < tb[:, 1].max() + 0.1 for tb in textboxes):
            continue
        chips.append(q)
    # 7. small parts by their marking
    parts += marked_parts(half, markings, px, parts + [c for c in chips if c["populated"]], codes=SAMPLE_CARD_SOT_CODES)
    # 7b. empty SOT-23 footprints; an empty two-pad entry on two of their pads is dropped
    sots = empty_sot23(half, px, parts + [c for c in chips if c["populated"]])
    chips = [c for c in chips if c["populated"] or not any(inside(s, c["x_mm"], c["y_mm"], 0.1) for s in sots)]
    parts += sots
    parts += chips
    # 8. through-hole joints are round solder, not chips
    H = [(hx, hy, hr) for hx, hy, hr in holes]
    if side == "back" and back_to_front is not None:
        Ainv = np.linalg.inv(np.vstack([np.array(back_to_front), [0, 0, 1]]))[:2]
        for q in front_parts:
            if "THT" in (q.get("footprint") or "") or q["package"].startswith(("Mini-Fit", "JST")):
                for pd in q["pads"]:
                    bx, by = Ainv @ [pd["x_mm"], pd["y_mm"], 1]
                    H.append((bx, by, max(pd["w_mm"], pd["h_mm"]) / 2 + 0.3))
    parts = [p for p in parts if not (p.get("how", "").startswith("two-terminal") and
                                      any(math.hypot(p["x_mm"] - hx, p["y_mm"] - hy) < hr + 0.2 for hx, hy, hr in H))]
    # 9. ids that stay the same from one run to the next
    import footprints as F_
    reg = registry if registry is not None else []
    used = set()
    nxt = max([int(r["id"][1:]) for r in reg] + [0]) + 1
    for p in parts:
        best = None
        for r in reg:
            if r["id"] in used or not (r["package"] == p["package"] or (r["package"] in F_.CHIP and p["package"] in F_.CHIP)):
                continue
            d = math.hypot(r["x"] - p["x_mm"], r["y"] - p["y_mm"])
            if d < 0.6 and (best is None or d < best[0]):
                best = (d, r["id"])
        if best:
            p["id"] = best[1]
        else:
            p["id"] = f"{side[0]}{nxt:04d}"
            nxt += 1
            reg.append(dict(id=p["id"], x=p["x_mm"], y=p["y_mm"], package=p["package"]))
        used.add(p["id"])
        p["designator"], p["designator_source"] = None, None
    # 10. labels to parts
    for dsg, x, y in SAMPLE_CARD_HAND_LABELS[side]:
        for p in parts:
            if inside(p, x, y):
                p["designator"], p["designator_source"] = dsg, "hand (the label is half under the part)"
    # designators read by eye on the hand-placed parts win over the OCR; the OCR's reading of
    # the same label (D6 read as D5, Q37 as Q371) is then dropped
    for p in parts:
        h = p.get("designator_hint")
        if h and p["designator"] is None:
            p["designator"], p["designator_source"] = h, "hand (read on the scan)"
    hand = [p for p in parts if p["designator_source"] and p["designator_source"].startswith("hand")]
    # text inside a fitted part's outline is its marking (an L43 on a SOT-23), not a label
    bodies = [p for p in parts if p.get("populated", True) and not p.get("how", "").startswith("two-terminal")
              and not p["package"].startswith(("CP radial", "PCIe"))]
    labels = [l for l in labels if not any(inside(p, l["x_mm"], l["y_mm"], -0.2) for p in bodies)]
    def one_edit(a, b):
        """a and b differ by at most one character (changed, added or dropped)."""
        if abs(len(a) - len(b)) > 1:
            return False
        if len(a) == len(b):
            return sum(x != y for x, y in zip(a, b)) <= 1
        if len(a) > len(b):
            a, b = b, a
        return any(b[:i] + b[i + 1:] == a for i in range(len(b)))
    free = [l for l in labels if not any(p["designator"] == l["text"] for p in parts)
            and not any(one_edit(l["text"], p["designator"]) and edge_distance(p, l["x_mm"], l["y_mm"]) < 2.5
                        for p in hand)]
    todo = [p for p in parts if p["designator"] is None]
    pairs, unpaired = pair_designators(todo, free)
    for i, j in pairs:
        todo[j]["designator"] = free[i]["text"]
        todo[j]["designator_source"] = f"OCR ({free[i]['votes']} of 3 scales)"
        todo[j]["label_mm"] = [round(free[i]["x_mm"], 3), round(free[i]["y_mm"], 3)]
        k = KIND_OF_PREFIX.get(prefix_of(free[i]["text"]))
        if todo[j].get("how", "").startswith("two-terminal") and k in ("R", "C", "L") and k != todo[j]["kind"]:
            todo[j]["kind"] = k
            todo[j]["footprint"] = F.chip_footprint(todo[j]["package"], k)
    for p in parts:
        p.pop("designator_hint", None)
    return parts, [free[i] for i in unpaired]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scan", help="the squared, stitched scan of one side (full size)")
    ap.add_argument("out", help="parts JSON to write")
    ap.add_argument("--side", choices=("front", "back"), required=True)
    ap.add_argument("--px-per-mm", type=float, default=PX_PER_MM)
    ap.add_argument("--work", help="folder for the caches (half-size picture, OCR, ids); default next to OUT")
    ap.add_argument("--model-cache", help="trained classifier (a pickle this program writes; keep it out of git); "
                    "default: parts_model.pkl in --work")
    ap.add_argument("--other-half", help="the other side's half-size .npy, needed only to train the classifier "
                    "(the labels are on both sides)")
    ap.add_argument("--sides", help="session A's sides.json: holes (through-hole joints aren't chips) and back_to_front")
    ap.add_argument("--front-parts", help="the front's parts JSON (its through-hole pads, seen from the back)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--debug", help="overlay picture to write")
    a = ap.parse_args()
    work = a.work or os.path.dirname(os.path.abspath(a.out))
    os.makedirs(work, exist_ok=True)
    pxf = a.px_per_mm
    # half-size picture, once
    half_path = os.path.join(work, f"{a.side}_half.npy")
    if not os.path.exists(half_path):
        print("reading the scan at half size ...", flush=True)
        img = cv2.imread(a.scan, cv2.IMREAD_REDUCED_COLOR_2)
        np.save(half_path, np.ascontiguousarray(img[:, :, ::-1]))
        del img
    half = np.load(half_path, mmap_mode="r")
    # OCR at three scales, once
    readings = {}
    for f in (2, 4, 8):
        p = os.path.join(work, f"{a.side}_ocr_{f}.json")
        if not os.path.exists(p):
            print(f"reading the silkscreen at 1/{f} ...", flush=True)
            json.dump(read_text(half, f), open(p, "w"))
        readings[f] = json.load(open(p))
    labels = labels_from_readings(readings, half, pxf)
    markings = markings_from_readings(readings, pxf)
    print(f"{len(labels)} labels, {len(markings)} markings", flush=True)
    # the classifier
    halves = {a.side: half}
    if a.other_half:
        halves["back" if a.side == "front" else "front"] = np.load(a.other_half, mmap_mode="r")
    cache = a.model_cache or os.path.join(work, "parts_model.pkl")
    if not os.path.exists(cache) and len(halves) < 2:
        ap.error("no trained classifier yet: give --other-half (the other side's half-size .npy) to train one")
    clf = load_or_train(cache, halves, pxf / 2)
    holes, b2f, front_parts = [], None, []
    if a.sides:
        S = json.load(open(a.sides))
        holes = [(h["x_mm"], h["y_mm"], max(h.get("outer_mm") or h["d_mm"], h["d_mm"]) / 2)
                 for h in S["holes"] if h["side"] == a.side and h["kind"] != "mounting"]
        b2f = S["back_to_front"]["matrix"]
    if a.front_parts:
        front_parts = json.load(open(a.front_parts))["parts"]
    reg_path = os.path.join(work, f"ids_{a.side}.json")
    reg = json.load(open(reg_path)) if os.path.exists(reg_path) else []
    # values printed big on can tops (1200, 16V, RL728) seed the search for round capacitors
    cap_seeds = [(np.mean([p[0] for p in r["box"]]) / pxf, np.mean([p[1] for p in r["box"]]) / pxf)
                 for rs in readings.values() for r in rs
                 if r["sc"] > 0.8 and re.fullmatch(r"\d{2,4}|\d+(\.\d)?V|R[LS]\d{3}", r["t"])]
    parts, unpaired = assemble(a.side, half, pxf, labels, markings, clf, holes, front_parts, b2f, reg,
                               a.workers, half_path, cap_seeds)
    json.dump(reg, open(reg_path, "w"))
    out = dict(side=a.side, image=os.path.basename(a.scan), px_per_mm=pxf, parts=parts,
               unpaired_labels=[dict(text=l["text"], x_mm=round(l["x_mm"], 3), y_mm=round(l["y_mm"], 3)) for l in unpaired])
    tmp = a.out + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, a.out)
    pop = [p for p in parts if p.get("populated", True)]
    print(f"{len(parts)} entries: {len(pop)} fitted parts, {len(parts) - len(pop)} empty footprints; "
          f"{sum(1 for p in parts if p['designator'])} named, {len(unpaired)} labels unpaired", flush=True)


if __name__ == "__main__":
    main()
