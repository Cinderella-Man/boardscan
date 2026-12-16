#!/usr/bin/env python3
"""Compose openflexure's stitch again with seams that keep tall parts whole.

  heightseams.py OFS_DIR OUT_JPG [--map MAP_DIR [--tall 2.5]] [--overlaps [--min-height 0.8] [--heights NPY]]
                 [--grow 0.5] [--big auto|plain|moved] [--blend MM] [--plan PLAN.jpg] [--save NPZ] [--dry]

openflexure places the photos well, but cuts between them wherever the nearest photo centre
changes, also across the top of a capacitor 8 mm tall, where neighbouring photos don't agree.
They don't agree because stacking (stack.py, focus-stack) lines every shot of a stack up with
the lowest one, which enlarges what is high up around the photo's centre, about 1 % per mm of
height: an 8.5 mm choke sits about 0.65 mm apart in two photos 7.6 mm apart.

This keeps openflexure's positions (OFS_DIR/out/OFMTileConfiguration.txt, full-size pixels)
and its photos (OFS_DIR/image_<x_um>_<y_um>.jpg), and decides again which photo each pixel
comes from: the nearest centre, except that every tall part comes whole from the one photo
that holds all of it and is nearest its middle. The seams then run on flat board around it.
Tall parts come from the height map (--map, grid_shoot.py map: over --tall mm above the board)
and/or from the photos themselves (--overlaps: where neighbouring photos see a spot apart).

A part bigger than half a photo may fit in none (with 50 % overlap a photo is sure to hold
only parts up to about half its size). For those, see register_big: a part with one flat top
is cut where two photos agree once one is moved to match, a part that isn't keeps the plain
seams.
"""
import argparse, json, math, os, re, sys, time

import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stackplan import find_peaks, block_xy  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
Q = 4                                     # the photo choice is made at 1/Q of full size


class Tiles:
    """openflexure's photos and where it put them, in full-size px of the stitch."""

    def __init__(self, ofs_dir, rounding="round"):
        self.dir = ofs_dir
        self.src = ofs_dir                  # where the composite takes its pixels from (--photos)
        cfg = open(os.path.join(ofs_dir, "out", "OFMTileConfiguration.txt")).read()
        pos = {m.group(1): (float(m.group(2)), float(m.group(3)))
               for m in re.finditer(r"^(image_\S+\.jpg); ; \(([-\d.e]+), ([-\d.e]+)\)", cfg, re.M)}
        self.names = sorted(pos)
        P = np.array([pos[n] for n in self.names])
        P -= P.min(axis=0)
        self.TL = (np.round if rounding == "round" else np.floor)(P).astype(int)
        self.tw, self.th = Image.open(os.path.join(ofs_dir, self.names[0])).size
        self.W = int(self.TL[:, 0].max()) + self.tw
        self.H = int(self.TL[:, 1].max()) + self.th
        self.centre = P + [self.tw / 2, self.th / 2]
        # machine mm (from the file names) -> picture px, an affine fit over the photo centres
        stage = np.array([[int(v) / 1000 for v in re.findall(r"-?\d+", n)] for n in self.names])
        A = np.hstack([stage, np.ones((len(self.names), 1))])
        self.coef = np.linalg.lstsq(A, self.centre, rcond=None)[0]
        self.fit_err = float(np.abs(A @ self.coef - self.centre).max())
        self.px_mm = float(np.hypot(*self.coef[0]))

    def __len__(self):
        return len(self.names)

    def to_px(self, x_mm, y_mm):
        return np.array([x_mm, y_mm, 1.0]) @ self.coef

    def frame_q(self, i, margin=0):
        """Photo i's frame at 1/Q size, shrunk by margin: x0, y0, x1, y1 (end exclusive)."""
        x0, y0 = self.TL[i]
        return (x0 // Q + margin, y0 // Q + margin,
                (x0 + self.tw) // Q - margin, (y0 + self.th) // Q - margin)


def tall_mask(map_dir, tiles, tall_mm, grow_mm):
    """1 where the height map saw something --tall above the board, at 1/Q size."""
    man = json.load(open(os.path.join(map_dir, "map.json")))
    offsets = np.array(man["offsets"], float)
    M_inv = np.linalg.inv(np.array(man["px_per_mm"]))
    board = json.load(open(os.path.join(map_dir, "plan.json")))["board_dz"]
    frame = (960, 640)
    scale = man["image_size"][0] / frame[0]
    hq, wq = math.ceil(tiles.H / Q), math.ceil(tiles.W / Q)
    tall = np.zeros((hq, wq), np.uint8)
    half = tiles.px_mm / Q / 2                                  # a ~1 mm map block
    n_blocks = 0
    for p in man["positions"]:
        S = np.load(os.path.join(map_dir, "scores", p["name"] + ".npy"))
        for r, q, h, k in find_peaks(S, offsets, 1.6, 0.35, 2.5):
            if not (1 <= r < man["blocks"][0] - 1 and 1 <= q < man["blocks"][1] - 1):
                continue                                        # the frame's edge blocks are soft
            if h - board < tall_mm:
                continue
            x, y = block_xy((p["x"], p["y"]), r, q, man["blocks"], frame, M_inv, scale)
            u, v = tiles.to_px(x, y) / Q
            cv2.rectangle(tall, (int(u - half), int(v - half)), (int(u + half), int(v + half)), 1, -1)
            n_blocks += 1
    tall = cv2.morphologyEx(tall, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return tall, n_blocks


PER_MM = 0.010   # stacked photos enlarge what is h mm above the board by about PER_MM * h (measured)


def overlap_heights(tiles, small, max_mm=5.0, win=21, min_ncc=0.6, min_gain=0.15, min_std=4.0):
    """Height above the board (mm, 1/Q size) judged from how far neighbouring photos see
    things apart; 0 where it can't tell.

    Stacking enlarges what is h mm above the board by PER_MM * h around each photo's centre,
    so photo j sees a spot of photo i moved by -PER_MM * h * (centre j - centre i). For every
    two side-by-side or one-above-the-other photos, try every height from 0 to max_mm (one
    1/Q px of shift at a time) over their whole overlap, and keep, per pixel, the height where
    the two agree best (normalised correlation over win x win px). A pixel counts only where
    that agreement is good (min_ncc), clearly better than at height 0 (min_gain), and there is
    texture to judge by (min_std grey levels). Things below the board (the bed at the edges)
    would need a negative height and don't count. Needs no height map: the photos are enough."""
    hq, wq = math.ceil(tiles.H / Q), math.ceil(tiles.W / Q)
    heights = np.zeros((hq, wq), np.float32)
    C = tiles.centre
    box = (win, win)

    def mean(img):
        return cv2.blur(img, box, borderType=cv2.BORDER_REFLECT)

    n_pairs = 0
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            dc = C[j] - C[i]
            side = abs(dc[0]) < 0.7 * tiles.tw and abs(dc[1]) < 0.15 * tiles.th
            above = abs(dc[1]) < 0.7 * tiles.th and abs(dc[0]) < 0.15 * tiles.tw
            if not (side or above):
                continue
            si, sj = small[i], small[j]
            oxi, oyi = tiles.TL[i][0] // Q, tiles.TL[i][1] // Q
            oxj, oyj = tiles.TL[j][0] // Q, tiles.TL[j][1] // Q
            x0, y0 = max(oxi, oxj), max(oyi, oyj)
            x1 = min(oxi + si.shape[1], oxj + sj.shape[1])
            y1 = min(oyi + si.shape[0], oyj + sj.shape[0])
            if x1 - x0 < 2 * win or y1 - y0 < 2 * win:
                continue
            n_pairs += 1
            A = si[y0 - oyi: y1 - oyi, x0 - oxi: x1 - oxi]
            mA = mean(A)
            sA = np.sqrt(np.maximum(mean(A * A) - mA * mA, 0))
            base = float(np.hypot(*dc))
            u = dc / base
            mm_per_step = Q / (base * PER_MM)
            best = np.full(A.shape, -2.0, np.float32)
            best_k = np.zeros(A.shape, np.float32)
            ncc0 = None
            for k in range(int(max_mm / mm_per_step) + 1):
                sx, sy = int(round(-k * u[0])), int(round(-k * u[1]))
                # photo j over the overlap, moved by (sx, sy); outside photo j counts as no match
                B = np.zeros(A.shape, np.float32)
                valid = np.zeros(A.shape, bool)
                by0, bx0 = y0 - oyj + sy, x0 - oxj + sx
                r0, c0 = max(0, -by0), max(0, -bx0)
                r1 = min(A.shape[0], sj.shape[0] - by0)
                c1 = min(A.shape[1], sj.shape[1] - bx0)
                if r1 <= r0 or c1 <= c0:
                    break
                B[r0:r1, c0:c1] = sj[by0 + r0: by0 + r1, bx0 + c0: bx0 + c1]
                valid[r0:r1, c0:c1] = True
                mB = mean(B)
                sB = np.sqrt(np.maximum(mean(B * B) - mB * mB, 0))
                ncc = (mean(A * B) - mA * mB) / (sA * sB + 1e-3)
                ncc[~valid] = -2
                if k == 0:
                    ncc0 = ncc
                better = ncc > best
                best[better] = ncc[better]
                best_k[better] = k
            ok = (best >= min_ncc) & (best - ncc0 >= min_gain) & (sA >= min_std)
            h = np.where(ok, best_k * mm_per_step, 0)
            win_h = heights[y0:y1, x0:x1]
            np.maximum(win_h, h, out=win_h)
    print(f"overlaps: {n_pairs} photo pairs compared, {int((heights > 0).sum())} px (1/{Q}) above the board")
    return heights


def tall_from_heights(heights, tiles, min_mm=0.8, fill_mm=0.3):
    """1 where the overlaps saw min_mm or more above the board, gaps up to fill_mm closed."""
    tall = (heights >= min_mm).astype(np.uint8)
    k = 2 * int(fill_mm * tiles.px_mm / Q / 2) + 1
    tall = cv2.morphologyEx(tall, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # lone pixels: noise
    tall = cv2.morphologyEx(tall, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    return tall


def grow(mask, tiles, grow_mm):
    g = int(grow_mm * tiles.px_mm / Q) | 1
    return cv2.dilate(mask, np.ones((2 * g + 1, 2 * g + 1), np.uint8))


def nearest(tiles):
    """Index of the photo whose centre is nearest, for every pixel at 1/Q size."""
    hq, wq = math.ceil(tiles.H / Q), math.ceil(tiles.W / Q)
    label = np.full((hq, wq), -1, np.int16)
    best = np.full((hq, wq), np.inf, np.float32)
    for i in range(len(tiles)):
        x0, y0, x1, y1 = tiles.frame_q(i)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = (xx * Q - tiles.centre[i, 0]) ** 2 + (yy * Q - tiles.centre[i, 1]) ** 2
        win = (slice(y0, y1), slice(x0, x1))
        better = d < best[win]
        best[win][better] = d[better]
        label[win][better] = i
    return label


def holder(tiles, box, margin, middle):
    """The photo that holds all of box (x, y, w, h at 1/Q size) and is nearest its middle."""
    x, y, w, h = box
    fits = [i for i in range(len(tiles))
            if tiles.frame_q(i, margin)[0] <= x and x + w <= tiles.frame_q(i, margin)[2]
            and tiles.frame_q(i, margin)[1] <= y and y + h <= tiles.frame_q(i, margin)[3]]
    if not fits:
        return None
    cx, cy = np.asarray(middle) * Q
    return min(fits, key=lambda i: (tiles.centre[i, 0] - cx) ** 2 + (tiles.centre[i, 1] - cy) ** 2)


def keep_whole(label, tall, tiles, grow_mm, margin_mm=0.3):
    """Give every tall part to the one photo that holds all of it, nearest its middle.

    Parts closer than 2 * grow_mm merge when grown. When such a group doesn't fit in any
    photo, its parts are placed one by one, so the seam runs on the board between them."""
    margin = int(margin_mm * tiles.px_mm / Q)
    pad = int(grow_mm * tiles.px_mm / Q) + 2
    grown = grow(tall, tiles, grow_mm)
    n, lab, st, cen = cv2.connectedComponentsWithStats(grown, connectivity=8)
    parts = []

    def size_mm(w, h):
        return [round(w * Q / tiles.px_mm, 1), round(h * Q / tiles.px_mm, 1)]

    for c in range(1, n):
        x, y, w, h, area = (int(v) for v in st[c])
        i = holder(tiles, (x, y, w, h), margin, cen[c])
        if i is not None:
            label[y: y + h, x: x + w][lab[y: y + h, x: x + w] == c] = i
            parts.append(dict(bbox_q=[x, y, w, h], size_mm=size_mm(w, h), tile=i))
            continue
        # a group too big for one photo: its parts one by one
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, label.shape[1]), min(y + h + pad, label.shape[0])
        group = lab[y0:y1, x0:x1] == c
        raw = tall[y0:y1, x0:x1] & group
        m, plab, pst, pcen = cv2.connectedComponentsWithStats(raw, connectivity=8)
        for k in sorted(range(1, m), key=lambda k: -pst[k][4]):
            piece = grow((plab == k).astype(np.uint8), tiles, grow_mm).astype(bool) & group
            ys, xs = np.nonzero(piece)
            box = (x0 + xs.min(), y0 + ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
            i = holder(tiles, box, margin, (x0 + pcen[k][0], y0 + pcen[k][1]))
            if i is not None:
                label[y0:y1, x0:x1][piece] = i
            parts.append(dict(bbox_q=[int(v) for v in box], size_mm=size_mm(*box[2:]), tile=i,
                              split_from=size_mm(w, h), mask=None if i is not None else
                              (piece, plab == k, (x0, y0))))
            continue
    return parts


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


def shift_between(a_img, b_img, ta, tb, box):
    """Where photo b sees what photo a sees in box (x, y, w, h, full-size canvas px):
    the content at canvas p in a is at canvas p + d in b. Returns d (dx, dy) and the peak."""
    x, y, w, h = box
    th, tw = a_img.shape[:2]
    x0, y0 = max(x, ta[0], tb[0]), max(y, ta[1], tb[1])
    x1, y1 = min(x + w, ta[0] + tw, tb[0] + tw), min(y + h, ta[1] + th, tb[1] + th)
    x, y, w, h = x0, y0, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
    if w < 64 or h < 64:
        return np.zeros(2), 0.0
    a = a_img[y - ta[1]: y - ta[1] + h, x - ta[0]: x - ta[0] + w]
    b = b_img[y - tb[1]: y - tb[1] + h, x - tb[0]: x - tb[0] + w]
    (dx, dy), r = cv2.phaseCorrelate(gray(a), gray(b), cv2.createHanningWindow((w, h), cv2.CV_32F))
    return np.array([dx, dy]), r


class Small:
    """Photos at 1/Q size, grey, loaded when first needed."""

    def __init__(self, tiles):
        self.tiles, self.cache = tiles, {}

    def __getitem__(self, i):
        if i not in self.cache:
            im = Image.open(os.path.join(self.tiles.dir, self.tiles.names[i])).convert("L").reduce(Q)
            self.cache[i] = np.asarray(im, np.float32)
        return self.cache[i]


def seam_cost(sid, sources, origin, tiles, small, where, miss=60.0):
    """How much the photos disagree along the seams in a window of the photo choice.
    sid: index into sources [(photo, shift px)] for every 1/Q pixel of the window, -1 = none.
    For every pair of neighbouring pixels from different sources, both inside `where`, both
    sources are compared at both pixels (the usual seam cost); a source that doesn't reach
    counts as `miss`."""
    hh, ww = sid.shape
    ox, oy = origin
    looks = []
    for i, d in sources:
        y = ((np.arange(oy, oy + hh) * Q - tiles.TL[i][1] + d[1]) / Q).round().astype(int)
        x = ((np.arange(ox, ox + ww) * Q - tiles.TL[i][0] + d[0]) / Q).round().astype(int)
        s = small[i]
        oky, okx = (y >= 0) & (y < s.shape[0]), (x >= 0) & (x < s.shape[1])
        v = s[np.ix_(y.clip(0, s.shape[0] - 1), x.clip(0, s.shape[1] - 1))].copy()
        v[~(oky[:, None] & okx[None, :])] = np.nan
        looks.append(v)
    looks = np.stack(looks)
    total = 0.0
    for a_sl, b_sl in (((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                       ((slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
        sa, sb = sid[a_sl], sid[b_sl]
        cut = (sa != sb) & (sa >= 0) & (sb >= 0) & where[a_sl] & where[b_sl]
        if not cut.any():
            continue
        ka, kb = sa[cut], sb[cut]
        for here in (a_sl, b_sl):
            L = looks[:, here[0], here[1]][:, cut]
            diff = np.abs(L[ka, np.arange(len(ka))] - L[kb, np.arange(len(kb))])
            total += float(np.nan_to_num(diff, nan=miss).sum())
    return total


def best_cut(a, b, d, m, origin, tiles, small, margin):
    """Split the part m (1/Q, top-left at origin) between photo a and photo b moved by d,
    along the path where the two agree best, crossing the part from side to side.
    Returns (the pixels of m from b, the pixels of m from a)."""
    mx, my = origin
    hh, ww = m.shape
    ys, xs = np.arange(my, my + hh), np.arange(mx, mx + ww)

    def view(i, dd):
        s = small[i]
        y = np.round((ys * Q - tiles.TL[i][1] + dd[1]) / Q).astype(int)
        x = np.round((xs * Q - tiles.TL[i][0] + dd[0]) / Q).astype(int)
        oky = (y >= margin) & (y < s.shape[0] - margin)
        okx = (x >= margin) & (x < s.shape[1] - margin)
        v = s[np.ix_(y.clip(0, s.shape[0] - 1), x.clip(0, s.shape[1] - 1))]
        return v, oky[:, None] & okx[None, :]

    A, ok_a = view(a, (0, 0))
    B, ok_b = view(b, d)
    cost = cv2.blur(np.abs(A - B), (5, 5)) + 1.0
    cost[~(ok_a & ok_b)] = 1e6
    step = tiles.centre[b] - tiles.centre[a]
    across = abs(step[1]) >= abs(step[0])          # b above or below a: the cut runs left to right
    if not across:
        cost = cost.T
    n, length = cost.shape
    acc = cost[:, 0].copy()
    back = np.zeros(cost.shape, np.int8)
    for j in range(1, length):
        up = np.r_[np.inf, acc[:-1]]
        down = np.r_[acc[1:], np.inf]
        options = np.stack([up, acc, down])
        k = options.argmin(axis=0)
        acc = options[k, np.arange(n)] + cost[:, j]
        back[:, j] = k - 1
    path = np.empty(length, int)
    path[-1] = int(acc.argmin())
    for j in range(length - 1, 0, -1):
        path[j - 1] = path[j] + back[path[j], j]
    side = np.arange(n)[:, None] < path[None, :]   # before the cut
    if not across:
        side = side.T
    b_first = (step[1] if across else step[0]) < 0
    on_b = side if b_first else ~side
    return m & on_b & ok_b, m & ~on_b & ok_a


def register_big(label, parts, tiles, big="auto", small=None, margin_mm=0.3, min_peak=0.15, max_shift_mm=2.0,
                 ring_mm=1.0, hair_mm=0.25):
    """Parts too big for any one photo. Tall things sit at a different place in each photo
    (stacking aligns every shot to the board, which enlarges what is high up around the
    photo's centre), so a plain seam across one breaks it. Try: take as much of the part as
    one photo holds, and the rest from its neighbours moved by how far they see the part's
    top from where that photo does, measured where both see it. That fits a part with a flat
    top (a choke); it doesn't fit one with legs sloping down to the board (a connector). So
    keep it only when every neighbour matches with one clear shift and the seams across the
    part disagree less than the plain nearest-centre seams.
    Returns the moved pieces: (photo, 1/Q mask, its top-left at 1/Q, shift in full-size px)."""
    margin = int(margin_mm * tiles.px_mm / Q)
    ring = int(ring_mm * tiles.px_mm / Q)
    small = small or Small(tiles)
    moved = []
    for pt in parts:
        if pt["tile"] is not None or pt.get("mask") is None:
            continue
        m, body, (mx, my) = pt["mask"]
        hh, ww = m.shape
        before = label[my: my + hh, mx: mx + ww].copy()
        ys, xs = np.mgrid[my: my + hh, mx: mx + ww]

        def inside(i, mg):
            fx0, fy0, fx1, fy1 = tiles.frame_q(i, mg)
            return (xs >= fx0) & (xs < fx1) & (ys >= fy0) & (ys < fy1)

        cover = {i: (m & inside(i, margin)).sum() for i in range(len(tiles))}
        a = max(cover, key=cover.get)
        main_part = m & inside(a, margin)
        label[my: my + hh, mx: mx + ww][main_part] = a
        rest = m & ~main_part
        pt["tile"], pt["main_share"] = a, round(float(main_part.sum() / m.sum()), 2)
        pt["moved"] = []
        mine = []
        a_img = None
        for b in np.unique(label[my: my + hh, mx: mx + ww][rest]):
            b = int(b)
            if b < 0 or b == a:
                continue
            both = m & inside(a, 0) & inside(b, 0)
            if both.sum() < (256 // Q) ** 2:
                continue
            by, bx = np.nonzero(both)
            cx, cy = (bx.min() + bx.max()) // 2 + mx, (by.min() + by.max()) // 2 + my
            bw = min((bx.max() - bx.min() + 1), 2048 // Q) * Q
            bh = min((by.max() - by.min() + 1), 2048 // Q) * Q
            box = (cx * Q - bw // 2, cy * Q - bh // 2, bw, bh)
            if a_img is None:
                a_img = np.asarray(Image.open(os.path.join(tiles.dir, tiles.names[a])).convert("RGB"))
            b_img = np.asarray(Image.open(os.path.join(tiles.dir, tiles.names[b])).convert("RGB"))
            d, r = shift_between(a_img, b_img, tiles.TL[a], tiles.TL[b], box)
            ok = r >= min_peak and np.hypot(*d) <= max_shift_mm * tiles.px_mm
            pt["moved"].append(dict(tile=b, shift_px=[round(float(v), 1) for v in d], peak=round(float(r), 2),
                                    used=bool(ok)))
            if ok:
                piece = rest & (label[my: my + hh, mx: mx + ww] == b)
                mine.append((b, piece, (mx, my), d))

        if mine:
            # One neighbour, the one that gives most, moved, and the cut between it and the main
            # photo laid where the two agree best: across the flat top, where the shift fits
            # exactly, rather than along the main photo's edge, wherever that falls.
            # Only the part itself (and a hair around it) moves: the board around it is where it
            # belongs in every photo, labels and all.
            b, _, _, d = max(mine, key=lambda t: t[1].sum())
            to_b, to_a = best_cut(a, b, d, m, (mx, my), tiles, small, margin)
            to_b &= grow(body.astype(np.uint8), tiles, hair_mm).astype(bool)
            win = label[my: my + hh, mx: mx + ww]
            win[:] = before
            win[to_a] = a
            win[to_b] = b
            mine = [(b, to_b, (mx, my), d)]
            pt["cut_with"] = b

        # which disagrees less along its seams: plain, or the neighbours moved?
        wy0, wx0 = max(my - ring, 0), max(mx - ring, 0)
        wy1, wx1 = min(my + hh + ring, label.shape[0]), min(mx + ww + ring, label.shape[1])
        inner = (slice(my - wy0, my - wy0 + hh), slice(mx - wx0, mx - wx0 + ww))
        win_moved = label[wy0:wy1, wx0:wx1].astype(int)
        win_plain = win_moved.copy()
        win_plain[inner] = before
        ids = sorted(set(np.unique(win_moved)) | set(np.unique(win_plain)) - {-1})
        sources = [(i, np.zeros(2)) for i in ids]
        sid_plain = np.full(win_plain.shape, -1, int)
        sid_moved = np.full(win_moved.shape, -1, int)
        for k, i in enumerate(ids):
            sid_plain[win_plain == i] = k
            sid_moved[win_moved == i] = k
        for b, piece, _, d in mine:
            sources.append((b, d))
            sid_moved[inner][piece] = len(sources) - 1
        # only the seams on the part itself count: the board around it is flat, and a seam
        # there shows little even where neighbouring photos are a few px apart
        on_part = np.zeros(sid_plain.shape, bool)
        on_part[inner] = body
        cost_plain = seam_cost(sid_plain, sources, (wx0, wy0), tiles, small, on_part)
        cost_moved = seam_cost(sid_moved, sources, (wx0, wy0), tiles, small, on_part)
        pt["seam_cost"] = dict(plain=round(cost_plain / 1e3, 1), moved=round(cost_moved / 1e3, 1))
        # a part whose every neighbour sees its top one clear shift away is one rigid top
        # (a choke). One whose pieces don't all match (a connector, its legs sloping down to
        # the board) gets the plain seams, which run where the photos happen to agree.
        rigid = bool(pt["moved"]) and all(mv["used"] for mv in pt["moved"])
        if big == "moved" or (big == "auto" and rigid and cost_moved < cost_plain):
            moved.extend(mine)
            pt["kept"] = "moved"
        else:
            label[my: my + hh, mx: mx + ww] = before
            pt["kept"] = "plain"
    for pt in parts:
        pt.pop("mask", None)
    return moved


def tone_field(tiles, label, blend_mm, clamp=12.0, low_sigma=4.0, flat_clamp=48.0):
    """How much to brighten or darken each spot (RGB, 1/Q size) so that brightness and colour
    run smoothly across the seams, while the detail still comes from one photo.

    Even after tone_flat.py, two neighbouring photos can differ by a few grey levels at the
    same spot (shiny parts, the lamp's angle, the out-of-focus bed), and a hard seam shows that
    as a step: rectangles on the GPU's die and on the bed. Feathering the seams would hide the
    step but doubles every edge where the photos disagree, around raised parts. So this blends
    only the low frequencies (two-band blending): each photo is blurred (low_sigma px at 1/Q),
    the blurred photos are weighted by their share of the photo choice, itself blurred blend_mm
    wide, and the field is that blend minus each spot's own photo blurred. Added to the hard
    composite it leaves the detail of the chosen photo on the blended brightness. Where the
    photos disagree in place (parallax), the blurred difference is an edge, not a brightness
    change, so the field is clamped to +-clamp grey levels near texture, and to +-flat_clamp
    on flat surfaces (the bed, a die), where there is no edge to leak and two photos can differ
    by 30-40 grey levels. -> (field, hard composite), both (H/Q, W/Q, 3) float32."""
    hq, wq = label.shape
    r = max(1, int(blend_mm * tiles.px_mm / Q))
    num = np.zeros((hq, wq, 3), np.float32)
    den = np.zeros((hq, wq), np.float32)
    hard = np.zeros((hq, wq, 3), np.float32)
    own_low = np.zeros((hq, wq, 3), np.float32)
    for i, name in enumerate(tiles.names):
        x0, y0, x1, y1 = tiles.frame_q(i)
        im = Image.open(os.path.join(tiles.src, name))
        im.draft("RGB", (tiles.tw // Q, tiles.th // Q))
        sm = np.asarray(im.convert("RGB"), np.float32)
        h, w = min(y1 - y0, sm.shape[0], hq - y0), min(x1 - x0, sm.shape[1], wq - x0)
        mine = label[y0:y0 + h, x0:x0 + w] == i
        if not mine.any():
            continue
        # the photo's weight reaches r past its share of the photo choice, also past its own
        # frame at the canvas edges, so work in a window r wider than the frame, with the
        # blurred photo carried on beyond its frame by repeating its edge: a weight that stopped
        # at the frame's border made the field jump in a band there
        wx0, wy0 = max(x0 - r, 0), max(y0 - r, 0)
        wx1, wy1 = min(x0 + w + r, wq), min(y0 + h + r, hq)
        low = cv2.GaussianBlur(sm[:h, :w], (0, 0), low_sigma)
        low = cv2.copyMakeBorder(low, y0 - wy0, wy1 - (y0 + h), x0 - wx0, wx1 - (x0 + w), cv2.BORDER_REPLICATE)
        win_mine = np.zeros((wy1 - wy0, wx1 - wx0), np.float32)
        win_mine[y0 - wy0: y0 - wy0 + h, x0 - wx0: x0 - wx0 + w] = mine
        wgt = cv2.blur(win_mine, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_CONSTANT)
        num[wy0:wy1, wx0:wx1] += wgt[..., None] * low
        den[wy0:wy1, wx0:wx1] += wgt
        hard[y0:y0 + h, x0:x0 + w][mine] = sm[:h, :w][mine]
        own_low[wy0:wy1, wx0:wx1][win_mine > 0] = low[win_mine > 0]
    field = num / np.maximum(den, 1e-6)[..., None] - own_low
    field[(den < 1e-6) | (label < 0)] = 0                     # nothing outside the stitched area
    del num, own_low
    g = hard.mean(axis=2)
    m = cv2.blur(g, (9, 9))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - m * m, 0))
    sd = cv2.dilate(sd, np.ones((9, 9), np.uint8))            # an edge nearby counts as not flat
    limit = clamp + (flat_clamp - clamp) * np.clip((6.0 - sd) / 4.0, 0, 1)
    np.clip(field, -limit[..., None], limit[..., None], out=field)
    return field, hard


def apply_tone(canvas, field, rows=512):
    """Add the 1/Q tone field to the full-size canvas, a strip at a time."""
    H, W = canvas.shape[:2]
    for y in range(0, H, rows):
        y1 = min(y + rows, H)
        f = np.repeat(np.repeat(field[y // Q: (y1 - 1) // Q + 1], Q, axis=0), Q, axis=1)
        f = f[y - (y // Q) * Q: y - (y // Q) * Q + (y1 - y), :W]
        canvas[y:y1] = np.clip(canvas[y:y1].astype(np.float32) + f, 0, 255).astype(np.uint8)


def paste_moved(canvas, tiles, moved, feather_mm=0.3):
    """Put the moved pieces in: canvas p <- photo b at p + shift, blended into what is around
    over feather_mm outside the piece, so its edge on the board is soft instead of a step."""
    f = max(1, int(feather_mm * tiles.px_mm / Q))
    hq, wq = math.ceil(tiles.H / Q), math.ceil(tiles.W / Q)
    for b, piece, (mx, my), d in moved:
        inside = np.pad(piece, f).astype(np.uint8)
        dist = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)
        w = np.clip(1 - dist / f, 0, 1).astype(np.float32)
        ox, oy = mx - f, my - f
        x0q, y0q = max(ox, 0), max(oy, 0)
        x1q, y1q = min(ox + w.shape[1], wq), min(oy + w.shape[0], hq)
        w = w[y0q - oy: y1q - oy, x0q - ox: x1q - ox]
        rows = np.arange(y0q * Q, min(y1q * Q, tiles.H))
        cols = np.arange(x0q * Q, min(x1q * Q, tiles.W))
        W = w[np.ix_(rows // Q - y0q, cols // Q - x0q)]
        sy = rows - tiles.TL[b][1] + int(round(d[1]))
        sx = cols - tiles.TL[b][0] + int(round(d[0]))
        okr, okc = (sy >= 0) & (sy < tiles.th), (sx >= 0) & (sx < tiles.tw)
        W[~(okr[:, None] & okc[None, :])] = 0
        img = np.asarray(Image.open(os.path.join(tiles.src, tiles.names[b])).convert("RGB"))
        src = img[np.ix_(np.clip(sy, 0, tiles.th - 1), np.clip(sx, 0, tiles.tw - 1))]
        win = canvas[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]
        some = W > 0
        Wk = W[some][:, None]
        win[some] = np.round(Wk * src[some] + (1 - Wk) * win[some]).astype(np.uint8)


def draw_plan(label, tall, path, shrink=4):
    rng = np.random.default_rng(1)
    colours = rng.integers(60, 255, (int(label.max()) + 2, 3)).astype(np.uint8)
    vis = colours[label.astype(int)]
    vis[cv2.dilate(tall, np.ones((3, 3), np.uint8)) - tall > 0] = 255
    h, w = label.shape
    Image.fromarray(vis).resize((w // shrink, h // shrink), Image.NEAREST).save(path, quality=85)


def compose(tiles, label, t0):
    canvas = np.zeros((tiles.H, tiles.W, 3), np.uint8)
    for i, name in enumerate(tiles.names):
        x0, y0 = tiles.TL[i]
        rows = (y0 + np.arange(tiles.th)) // Q
        cols = (x0 + np.arange(tiles.tw)) // Q
        mine = label[np.ix_(rows, cols)] == i
        if mine.any():
            img = np.asarray(Image.open(os.path.join(tiles.src, name)).convert("RGB"))
            win = canvas[y0: y0 + tiles.th, x0: x0 + tiles.tw]
            win[mine] = img[mine]
        if (i + 1) % 32 == 0:
            print(f"  {i + 1}/{len(tiles)} photos placed, {time.time() - t0:.0f} s", flush=True)
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ofs_dir"); p.add_argument("out")
    p.add_argument("--map", help="height map folder (grid_shoot.py map) to find tall parts in")
    p.add_argument("--overlaps", action="store_true",
                   help="find tall parts by how far neighbouring photos see them apart (no map needed)")
    p.add_argument("--tall", type=float, default=2.5, help="with --map: mm above the board that counts as tall")
    p.add_argument("--min-height", type=float, default=0.8,
                   help="with --overlaps: mm above the board, judged from the overlaps, that counts as tall")
    p.add_argument("--heights", help="with --overlaps: keep the heights judged from the overlaps in this "
                                     ".npy (1/4 size, mm), and reuse them when it exists")
    p.add_argument("--grow", type=float, default=0.5, help="mm added around each tall part")
    p.add_argument("--rounding", choices=["round", "floor"], default="round")
    p.add_argument("--plan", help="write a picture of the photo choice (1/16 size)")
    p.add_argument("--save", help="write the photo choice and the tall mask (1/Q size) to this .npz")
    p.add_argument("--dry", action="store_true", help="decide only, don't compose")
    p.add_argument("--photos", help="take the composite's pixels from this folder (same file names, same frames, "
                   "e.g. photos sharpened afterwards); every decision is still made on OFS_DIR's photos")
    p.add_argument("--blend", type=float, default=0.0, metavar="MM",
                   help="blend brightness and colour (not detail) across every seam, MM mm each side (0: off)")
    p.add_argument("--big", choices=["auto", "plain", "moved"], default="auto",
                   help="parts too big for one photo: plain seams, the neighbours moved to match, "
                        "or whichever cuts across the part less (auto)")
    args = p.parse_args()
    t0 = time.time()

    tiles = Tiles(args.ofs_dir, args.rounding)
    if args.photos:
        tiles.src = args.photos
    print(f"{len(tiles)} photos, canvas {tiles.W} x {tiles.H}, {tiles.px_mm:.1f} px/mm, "
          f"worst photo {tiles.fit_err:.0f} px off the machine grid")
    if not (args.map or args.overlaps):
        p.error("say where tall parts come from: --map DIR, --overlaps, or both")
    small = Small(tiles)
    tall = np.zeros((math.ceil(tiles.H / Q), math.ceil(tiles.W / Q)), np.uint8)
    if args.map:
        from_map, n_blocks = tall_mask(args.map, tiles, args.tall, args.grow)
        print(f"height map: {n_blocks} blocks over {args.tall} mm")
        tall |= from_map
    if args.overlaps:
        if args.heights and os.path.exists(args.heights):
            heights = np.load(args.heights)
        else:
            heights = overlap_heights(tiles, small)
            if args.heights:
                np.save(args.heights, heights.astype(np.float16))
        tall |= tall_from_heights(heights, tiles, args.min_height)
    label = nearest(tiles)
    parts = keep_whole(label, tall, tiles, args.grow)
    whole = sum(pt["tile"] is not None for pt in parts)
    split = len({tuple(pt["split_from"]) for pt in parts if "split_from" in pt})
    print(f"{len(parts)} tall parts ({split} groups split up): {whole} taken whole from one photo")
    moved = register_big(label, parts, tiles, args.big, small)
    for pt in parts:
        if "moved" in pt:
            x, y, w, h = pt["bbox_q"]
            print(f"  too big for one photo: {pt['size_mm'][0]} x {pt['size_mm'][1]} mm at px {x * Q},{y * Q}: "
                  f"{pt['main_share']:.0%} from one photo, the rest "
                  + (", ".join(f"moved {m['shift_px'][0]:+.0f},{m['shift_px'][1]:+.0f} px (peak {m['peak']:.2f}"
                               + ("" if m["used"] else ", not used") + ")" for m in pt["moved"]) or "as it is")
                  + f"; seams disagree {pt['seam_cost']['plain']} plain vs {pt['seam_cost']['moved']} moved"
                  + f" -> {pt['kept']}")
    if args.plan:
        draw_plan(label, grow(tall, tiles, args.grow), args.plan)
    if args.save:
        np.savez_compressed(args.save, label=label, tall=tall, Q=Q, parts=json.dumps(parts))
    if not args.dry:
        canvas = compose(tiles, label, t0)
        paste_moved(canvas, tiles, moved)
        if args.blend > 0:
            field, _ = tone_field(tiles, label, args.blend)
            apply_tone(canvas, field)
            del field
            print(f"brightness and colour blended across the seams, {args.blend} mm each side", flush=True)
        Image.fromarray(canvas).save(args.out, quality=95)
        print(f"{tiles.W} x {tiles.H} -> {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
