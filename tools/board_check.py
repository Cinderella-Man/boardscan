#!/usr/bin/env python3
"""Check a KiCad board made from scans (board2kicad.py) against the scans themselves.

  board_check.py BOARD.kicad_pcb SIDES.json FRONT_SCAN BACK_SCAN OUT_DIR
                 [--origin 30,30] [--workers 8] [--worst 40]

Every footprint's pads are drawn back into the scan of the side they are on (the front: board
mm minus the sheet origin; the back: through the inverse of register_sides.py's transform and
local correction) and the picture under them is looked at, at half size (8 µm per pixel):

- pads: how much of each pad lands on exposed metal (tinned or soldered pads and terminals,
  bare copper, gold) rather than bare solder mask, silkscreen or a part's body. A part's score
  is the mean over its pads. A pad with almost no metal under it is a suspect.
- placement: the same score for the whole footprint shifted by up to ±0.35 mm; if a shift fits
  clearly better, the part is reported as shifted, with that shift.
- polarity, where it can be checked: a radial electrolytic's sleeve stripe marks the negative
  lead, so pad 1 (+) must be on the other side; a tantalum's printed [+] end is pad 1.
- tracks: the ridge a trace makes under the mask, sampled along each track against the mask
  beside it.

Writes OUT_DIR/board_check.json (scores per part and track, overall numbers, the suspects) and
OUT_DIR/board_check_worst.jpg (the worst parts with their pad outlines drawn).

Needs KiCad's Python module (pcbnew, KiCad 9), OpenCV, NumPy, SciPy and pyvips.
"""
import argparse, json, math, os, sys, time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from find_holes import PX_PER_MM, Scan, lab_of  # noqa: E402

Q = 2                                   # work at 1/2 of full size
QPX = PX_PER_MM / Q                     # px per mm at that size


# ---------------------------------------------------------------- board mm <-> scan px
class SideMap:
    """Board mm (KiCad sheet mm minus the origin) to a side's full-size scan pixels. The
    front's side mm are the board's; the back goes through the inverse of the affine and the
    local correction in sides.json."""

    def __init__(self, sides, origin):
        b = sides["back_to_front"]
        self.M = np.array(b["matrix"], float)
        self.Li = np.linalg.inv(self.M[:, :2])
        lc = b.get("local_correction")
        self.lc = None
        if lc:
            self.lc = (lc["x0_mm"], lc["y0_mm"], lc["step_mm"],
                       np.array(lc["dx_mm"], np.float32), np.array(lc["dy_mm"], np.float32))
        self.origin = np.array(origin, float)

    def _corr(self, q):
        if self.lc is None:
            return np.zeros_like(q)
        x0, y0, st, DX, DY = self.lc
        u = ((q[:, 0] - x0) / st).astype(np.float32)[None]
        v = ((q[:, 1] - y0) / st).astype(np.float32)[None]
        return np.stack([cv2.remap(G, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
                         for G in (DX, DY)], 1)

    def to_px(self, side, sheet_mm):
        """KiCad sheet mm (N x 2) -> full-size px of `side`'s scan."""
        q = np.atleast_2d(sheet_mm).astype(float) - self.origin
        if side == "front":
            return q * PX_PER_MM
        b = (q - self.M[:, 2]) @ self.Li.T
        for _ in range(3):
            b = (q - self._corr(b @ self.M[:, :2].T + self.M[:, 2]) - self.M[:, 2]) @ self.Li.T
        return b * PX_PER_MM


# ---------------------------------------------------------------- what's in the picture
def classes(rgb):
    """Per-pixel classes at half size: 1 metal (bright and colourless: solder, tinned pads and
    terminals; or bare copper or gold), 2 bare solder mask (dark), 3 flat bright white (most of
    it silkscreen; a smooth tinned terminal can look the same), 0 anything else (part bodies,
    ceramic, labels). -> (class map uint8, "good" map float: metal or flat white)."""
    lab = lab_of(rgb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))
    mu = cv2.blur(L, (9, 9))
    sd = np.sqrt(np.maximum(cv2.blur(L * L, (9, 9)) - mu * mu, 0))
    copper = (chroma >= 25) & (hue > 20) & (hue < 75) & (L > 25) & (L < 85)
    gold = (chroma >= 25) & (hue >= 75) & (hue < 100) & (L > 25)
    white = (L >= 80) & (chroma < 10) & (sd < 2.5)
    # shiny metal mirrors its dark surroundings, so it can be dark too, but it is streaky
    # and full of highlights; the mask is smooth
    silver = (chroma < 15) & ((L >= 45) | (sd >= 6)) & ~white
    mask = (L < 35) & (chroma < 22) & (sd < 6)
    cls = np.zeros(L.shape, np.uint8)
    cls[mask] = 2
    cls[white] = 3
    cls[silver | copper | gold] = 1
    return cls, ((cls == 1) | (cls == 3)).astype(np.float32)


def pad_polygons(fp, layer):
    import pcbnew
    out = []
    for p in fp.Pads():
        if not p.IsOnLayer(layer):
            continue
        try:
            sh = p.GetEffectivePolygon(layer, pcbnew.ERROR_INSIDE)
            o = sh.Outline(0)
            poly = np.array([[o.CPoint(i).x / 1e6, o.CPoint(i).y / 1e6] for i in range(o.PointCount())])
        except Exception:
            continue
        if len(poly) >= 3:
            out.append((p.GetNumber(), poly, p.GetAttribute()))
    return out


# ---------------------------------------------------------------- one part
def check_part(scan, smap, side, pads, max_shift_mm=0.6):
    """pads: [(number, polygon in sheet mm, attribute)]. -> dict of scores, or None."""
    if not pads:
        return None
    polys = [smap.to_px(side, poly) / Q for _, poly, _ in pads]        # half-size px
    allp = np.vstack(polys)
    m = int(math.ceil(max_shift_mm * QPX)) + 4
    x0, y0 = np.floor(allp.min(0)).astype(int) - m
    x1, y1 = np.ceil(allp.max(0)).astype(int) + m
    w, h = x1 - x0, y1 - y0
    if w * h > 2500 * 2500:                                             # huge (the PCIe edge)
        return None
    rgb = scan.crop(x0 * Q, y0 * Q, w * Q, h * Q)
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    cls, good = classes(rgb)
    masks, fr = [], []
    union = np.zeros((h, w), np.uint8)
    for poly in polys:
        mk = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mk, [np.round((poly - [x0, y0]) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        area = mk.sum()
        if area < 4:
            masks.append(None); fr.append(None)
            continue
        masks.append(mk)
        union |= mk
        # the pad's core, 60 % of its size around its centre: a part's terminal covers it
        c = poly.mean(0)
        ck = np.zeros((h, w), np.uint8)
        cv2.fillPoly(ck, [np.round((c + 0.6 * (poly - c) - [x0, y0]) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        if ck.sum() < 2:
            ck = mk
        fr.append((np.bincount(cls[mk > 0], minlength=4) / area,
                   np.bincount(cls[ck > 0], minlength=4) / ck.sum()))
    n = sum(1 for f in fr if f is not None)
    if n == 0:
        return None
    score0 = float(np.mean([f[1][1] + f[1][3] for f in fr if f is not None]))
    # where does the footprint fit best? Contrast template: bright metal inside the pads,
    # minus bright in a ring 0.08-0.2 mm around them (silkscreen lines are bright on both,
    # so sliding onto them gains nothing), searched within ±max_shift_mm
    r0, r1 = int(round(0.08 * QPX)), int(round(0.2 * QPX))
    ring = cv2.dilate(union, np.ones((2 * r1 + 1,) * 2, np.uint8)) & \
        ~cv2.dilate(union, np.ones((2 * r0 + 1,) * 2, np.uint8)) & 1
    T = np.zeros((h, w), np.float32)
    for mk in masks:
        if mk is not None:
            T += mk.astype(np.float32) / (mk.sum() * n)
    if ring.sum():
        T -= ring.astype(np.float32) / ring.sum()
    T = T[m:h - m, m:w - m]
    R = cv2.matchTemplate(good, T, cv2.TM_CCORR)
    c0 = float(R[m, m])
    yy, xx = np.unravel_index(np.argmax(R), R.shape)
    best = float(R[yy, xx])
    dx, dy = (xx - m) / QPX, (yy - m) / QPX
    edge = xx in (0, R.shape[1] - 1) or yy in (0, R.shape[0] - 1)
    # two pads: is the measured part shorter or longer than the footprint?
    scale = None
    if n == 2 and len(polys) == 2:
        c = [p.mean(0) for p in polys]
        mid = (c[0] + c[1]) / 2
        best_k, best_v = 1.0, None
        for k in np.arange(0.6, 1.45, 0.05):
            acc = 0.0
            for poly in polys:
                q = mid + (poly - mid) * [1, 1]          # keep the pad's size, move its centre
                q = q - poly.mean(0) + mid + (poly.mean(0) - mid) * k
                mk = np.zeros((h, w), np.uint8)
                cv2.fillPoly(mk, [np.round((q - [x0, y0]) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
                acc += float((good * mk).sum() / max(1, mk.sum())) / 2
            if best_v is None or acc > best_v + 1e-6:
                best_k, best_v = float(k), acc
        scale = {"pitch_factor": round(best_k, 2), "score": round(best_v, 3)}
    return {"score": round(score0, 3), "contrast": round(c0, 3), "best_contrast": round(best, 3),
            "shift_side_mm": [round(dx, 3), round(dy, 3)], "shift_at_limit": bool(edge),
            "pitch": scale,
            "pads": [{"pad": num, "metal": round(float(f[1][1]), 3), "mask": round(float(f[1][2]), 3),
                      "white": round(float(f[1][3]), 3), "other": round(float(f[1][0]), 3),
                      "whole_pad_metal": round(float(f[0][1]), 3), "whole_pad_mask": round(float(f[0][2]), 3)}
                     for (num, _, _), f in zip(pads, fr) if f is not None],
            "_crop": (x0, y0, w, h), "_polys": polys}


# ---------------------------------------------------------------- polarity
def along_pads(scan, p1, p2, out=(160, 96)):
    """The part cut out along its pads' axis, pad 1 on the left, as normalised grey."""
    mid, L = (p1 + p2) / 2, np.linalg.norm(p2 - p1)
    u = (p2 - p1) / L
    w, h = out
    sx, sy = 1.25 * L / w, 0.75 * L / h                        # full px per output px
    n = int(1.6 * L)
    x0, y0 = int(mid[0] - n / 2), int(mid[1] - n / 2)
    g = cv2.cvtColor(scan.crop(x0, y0, n, n), cv2.COLOR_RGB2GRAY).astype(np.float32)
    # output (i, j) -> crop px: mid + (j - w/2) sx u + (i - h/2) sy u_perp
    A = np.array([[u[0] * sx, -u[1] * sy, 0], [u[1] * sx, u[0] * sy, 0]], np.float32)
    A[:, 2] = mid - [x0, y0] - A[:, 0] * w / 2 - A[:, 1] * h / 2
    im = cv2.warpAffine(g, A, (w, h), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    return (im - im.mean()) / (im.std() + 1e-6)


def same_way_round(crops):
    """For parts of one kind cut out pad 1 left: does each look more like the others as it
    is, or turned half round? -> list of (as_is, turned) correlations."""
    out = []
    for i, c in enumerate(crops):
        others = np.median([d for j, d in enumerate(crops) if j != i], axis=0)
        out.append((float((c * others).mean()), float((np.rot90(c, 2) * others).mean())))
    return out


def stripe_side(scan, centre, p1, p2, diam_px):
    """A radial electrolytic's sleeve stripe marks the negative lead. Seen from above it is
    a sector of the top whose colour differs from the rest. -> (angle between the stripe and
    the direction to pad 2, degrees; the stripe's colour contrast)"""
    n = int(2.4 * diam_px / 2)
    x0, y0 = int(centre[0] - n / 2), int(centre[1] - n / 2)
    small = cv2.resize(scan.crop(x0, y0, n, n), (300, 300), interpolation=cv2.INTER_AREA)
    k = 300 / n
    lab = lab_of(cv2.GaussianBlur(small, (0, 0), 2))
    yy, xx = np.mgrid[0:300, 0:300]
    rr = np.hypot(xx - 150, yy - 150) / (diam_px / 2 * k)
    th = np.arctan2(yy - 150, xx - 150)
    ann = (rr > 0.55) & (rr < 0.92)
    bins = ((th + np.pi) / (2 * np.pi) * 72).astype(int) % 72
    prof = np.array([np.median(lab[ann & (bins == i)], 0) for i in range(72)])
    d = np.linalg.norm(prof - np.median(prof, 0), axis=1)
    hot = (d > max(8, np.percentile(d, 70))) * d
    a = (np.arange(72) + 0.5) / 72 * 2 * np.pi - np.pi
    ang = math.atan2(np.sum(np.sin(a) * hot), np.sum(np.cos(a) * hot))
    to2 = p2 - centre
    diff = abs((math.degrees(ang - math.atan2(to2[1], to2[0])) + 180) % 360 - 180)
    return diff, float(d.max())


def check_polarity(board, smap, scans):
    """Radial electrolytics (top view, front) and moulded tantalums ("[+]" print)."""
    import pcbnew
    out, tant = [], []
    for f in board.GetFootprints():
        lib = str(f.GetFPID().GetUniStringLibId())
        kind = "radial" if ("CP_Radial" in lib or "CP_Elec" in lib) else \
            ("tantalum" if "Tantalum" in lib else None)
        if kind is None:
            continue
        side = "back" if f.GetLayer() == pcbnew.B_Cu else "front"
        pads = {p.GetNumber(): np.array([p.GetPosition().x / 1e6, p.GetPosition().y / 1e6]) for p in f.Pads()}
        if "1" not in pads or "2" not in pads:
            continue
        p1, p2 = smap.to_px(side, pads["1"])[0], smap.to_px(side, pads["2"])[0]
        row = {"ref": f.GetReference(), "footprint": lib, "side": side, "kind": kind}
        if kind == "radial":
            bb = f.GetBoundingBox(False, False)
            diam = min(bb.GetWidth(), bb.GetHeight()) / 1e6 * PX_PER_MM
            diff, con = stripe_side(scans[side], (p1 + p2) / 2, p1, p2, diam)
            row.update(stripe_vs_pad2_deg=round(diff, 1), stripe_contrast=round(con, 1),
                       ok=bool(diff < 90), sure=bool(con > 15 and (diff < 60 or diff > 120)))
        else:
            tant.append((row, along_pads(scans[side], p1, p2)))
        out.append(row)
    # moulded tantalums: their print ("[+]" at the anode) is the same on every one, so a part
    # whose footprint is the wrong way round looks like the others only when turned half round
    if len(tant) >= 3:
        for (row, _), (same, turned) in zip(tant, same_way_round([c for _, c in tant])):
            row.update(like_others=round(same, 3), like_others_turned=round(turned, 3),
                       ok=bool(same >= turned), sure=bool(abs(same - turned) > 0.1))
    else:
        for row, _ in tant:
            row.update(ok=True, sure=False)
    return out


# ---------------------------------------------------------------- pin 1
def check_pin1(board, smap, parts_paths, tol_frac=0.25):
    """find_parts.py records where pin 1 is for the parts whose orientation it read (a
    package's dot or dimple, a silkscreen triangle, the marking's reading direction; for ICs
    read by eye). The board's pad 1 of the same part (the nearest footprint of that side) must
    land there: within tol_frac of the part's longer side, at least 0.3 mm."""
    import pcbnew
    from scipy.spatial import cKDTree
    fps = {"front": [], "back": []}
    for f in board.GetFootprints():
        side = "back" if f.GetLayer() == pcbnew.B_Cu else "front"
        c = smap.to_px(side, [f.GetPosition().x / 1e6, f.GetPosition().y / 1e6])[0] / PX_PER_MM
        fps[side].append((c, f))
    out = []
    for side, path in zip(("front", "back"), parts_paths):
        if not fps[side]:
            continue
        tree = cKDTree(np.array([c for c, _ in fps[side]]))
        for q in json.load(open(path))["parts"]:
            if not q.get("pin1") or len(q.get("pads") or []) < 3:
                continue
            # the footprint with the part's designator, else the one nearest its pin 1 among
            # those near its centre
            byref = [j for j, (_, f) in enumerate(fps[side]) if q.get("designator") and
                     f.GetReference() == q["designator"]]
            near = byref or tree.query_ball_point([q["x_mm"], q["y_mm"]], 1.5)
            if not near:
                continue
            best = None
            for j in near:
                f = fps[side][j][1]
                p1 = [pd for pd in f.Pads() if pd.GetNumber() == "1"]
                if not p1:
                    continue
                pos = smap.to_px(side, [p1[0].GetPosition().x / 1e6, p1[0].GetPosition().y / 1e6])[0] / PX_PER_MM
                d = float(np.hypot(*(pos - np.array(q["pin1"]))))
                if best is None or d < best[0]:
                    best = (d, f.GetReference(), pos)
            if best is None:
                continue
            tol = max(0.3, tol_frac * max(q["w_mm"], q["h_mm"]))
            out.append({"ref": best[1], "designator": q.get("designator"), "package": q.get("package"),
                        "side": side, "pad1_to_pin1_mm": round(best[0], 3), "tolerance_mm": round(tol, 2),
                        "ok": bool(best[0] <= tol)})
    return out


# ---------------------------------------------------------------- tracks
def _track_tile(args):
    """Ridge contrast of the track pieces in one tile: |L on the track's middle half - L just
    beside it (w/2 + 0.04 to w/2 + 0.1 mm)|, median over points every 0.05 mm; the same for
    the piece moved 0.35 mm sideways, as a control."""
    path, tx, ty, T, pieces = args
    cv2.setNumThreads(1)
    scan = Scan(path)
    m = 160
    rgb = scan.crop(tx - m, ty - m, T + 2 * m, T + 2 * m)
    q = cv2.resize(rgb, ((T + 2 * m) // Q, (T + 2 * m) // Q), interpolation=cv2.INTER_AREA)
    L = cv2.GaussianBlur(lab_of(q)[..., 0], (0, 0), 0.8)
    out = []
    for (i, a, b, w) in pieces:                       # full-size px; w px
        a = (np.array(a) - [tx - m, ty - m]) / Q
        b = (np.array(b) - [tx - m, ty - m]) / Q
        wq = w / Q
        d = b - a
        ln = np.hypot(*d)
        if ln < 1:
            continue
        u = d / ln
        nv = np.array([-u[1], u[0]])
        t = np.arange(0, ln, 0.05 * QPX)[:, None]
        base = a + t * u
        res = []
        offs = [0.0, 0.35 * QPX, -0.35 * QPX] + list(np.arange(-0.15, 0.1501, 0.0125) * QPX)
        for off in offs:
            c = base + off * nv
            inner = [c + k * nv for k in np.linspace(-wq / 4, wq / 4, 3)]
            outer = [c + s_ * (wq / 2 + k * QPX) * nv for s_ in (-1, 1) for k in (0.04, 0.07, 0.1)]

            def at(pts):
                pts = np.array(pts, np.float32)
                return cv2.remap(L, pts[..., 0], pts[..., 1], cv2.INTER_LINEAR).mean(0)
            res.append(float(np.median(np.abs(at(inner) - at(outer)))))
        sweep = np.array(res[3:])
        k = int(np.argmax(sweep))
        best_off = float(offs[3 + k] / QPX)                 # mm, along nv (left of a->b)
        out.append((i, ln * Q / PX_PER_MM, res[0], (res[1] + res[2]) / 2, best_off, float(sweep[k]),
                    nv.tolist()))
    return out


def check_tracks(board, smap, scans, workers=8, T=4096):
    import pcbnew
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    tracks = [t for t in board.GetTracks() if type(t).__name__ == "PCB_TRACK"]
    jobs = {}
    info = []
    for i, t in enumerate(tracks):
        side = "back" if t.GetLayer() == pcbnew.B_Cu else "front"
        a = smap.to_px(side, [t.GetStart().x / 1e6, t.GetStart().y / 1e6])[0]
        b = smap.to_px(side, [t.GetEnd().x / 1e6, t.GetEnd().y / 1e6])[0]
        w = t.GetWidth() / 1e6 * PX_PER_MM
        info.append((side, t.GetLength() / 1e6, t.GetWidth() / 1e6))
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / (1.0 * PX_PER_MM))))      # pieces of <= 1 mm
        for k in range(n):
            pa, pb = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
            mid = (pa + pb) / 2
            key = (side, int(mid[0] // T), int(mid[1] // T))
            jobs.setdefault(key, []).append((i, pa.tolist(), pb.tolist(), w))
    args = [(scans[side], kx * T, ky * T, T, pcs) for (side, kx, ky), pcs in jobs.items()]
    acc = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for res in ex.map(_track_tile, args):
            for i, ln, r, c, bo, br, nv in res:
                acc.setdefault(i, []).append((ln, r, c, bo, br, nv[0], nv[1]))
    rows = []
    for i, (side, length, width) in enumerate(info):
        v = np.array(acc.get(i, []))
        if not len(v):
            continue
        wsum = v[:, 0].sum()
        r, c = float((v[:, 0] * v[:, 1]).sum() / wsum), float((v[:, 0] * v[:, 2]).sum() / wsum)
        bo, br = float((v[:, 0] * v[:, 3]).sum() / wsum), float((v[:, 0] * v[:, 4]).sum() / wsum)
        nvec = v[0, 5:7]
        rows.append({"track": i, "side": side, "length_mm": round(length, 3), "width_mm": round(width, 3),
                     "ridge": round(r, 2), "control": round(c, 2),
                     "best_offset_mm": round(bo, 4), "best_ridge": round(br, 2),
                     "normal_px": [round(float(nvec[0]), 3), round(float(nvec[1]), 3)]})
    return rows


# ---------------------------------------------------------------- the whole board
def collect_parts(board_path):
    """Footprints with their pad polygons on the side where they can be seen: SMD parts on
    their own side; parts with only through-hole pads on the other side (from the top their
    pads are under the body, from below the joints show)."""
    import pcbnew
    b = pcbnew.LoadBoard(board_path)
    parts = []
    for f in b.GetFootprints():
        lib = str(f.GetFPID().GetUniStringLibId())
        if lib.startswith("boardscan:Hole") or lib.startswith("boardscan:Via"):
            continue
        pads = list(f.Pads())
        if not pads:
            continue
        on_back = f.GetLayer() == pcbnew.B_Cu
        attrs = [p.GetAttribute() for p in pads]
        tht = all(a in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH) for a in attrs) and \
            pcbnew.PAD_ATTRIB_PTH in attrs
        side = ("front" if on_back else "back") if tht else ("back" if on_back else "front")
        layer = pcbnew.B_Cu if side == "back" else pcbnew.F_Cu
        polys = [q for q in pad_polygons(f, layer) if q[2] != pcbnew.PAD_ATTRIB_NPTH]  # not pegs
        parts.append({"ref": f.GetReference(), "value": f.GetValue(), "footprint": lib,
                      "part_side": "back" if on_back else "front", "checked_on": side,
                      "tht": tht, "dnp": bool(f.IsDNP()),
                      "angle_deg": round(f.GetOrientationDegrees(), 2),
                      "pads": [(num, poly, attr) for num, poly, attr in polys]})
    return b, parts


_W = {}


def _work(args):
    """Worker: check a batch of parts (scans opened once per process)."""
    sides_path, origin, scans, batch = args
    cv2.setNumThreads(1)
    if "smap" not in _W:
        _W["smap"] = SideMap(json.load(open(sides_path)), origin)
        _W["scans"] = {k: Scan(v) for k, v in scans.items()}
    out = []
    for p in batch:
        r = check_part(_W["scans"][p["checked_on"]], _W["smap"], p["checked_on"], p["pads"])
        if r is not None:
            r.pop("_polys", None)
        out.append(r)
    return out


def summarise(part, r, M):
    """Flags for one checked part."""
    flags = []
    pads = r["pads"]
    on_mask = [q["pad"] for q in pads if q["mask"] >= 0.5]
    on_body = [q["pad"] for q in pads if q["other"] >= 0.7]
    on_white = [q["pad"] for q in pads if q["white"] >= 0.6 and q["metal"] < 0.2]
    if on_mask:
        flags.append("pads_on_mask")
    if on_white:
        flags.append("pads_on_white")
    gain = r["best_contrast"] - r["contrast"]
    shift = np.array(r["shift_side_mm"], float)
    if gain > 0.15 and not r["shift_at_limit"] and np.hypot(*shift) >= 0.08:
        flags.append("shifted")
    pitch = r.get("pitch")
    if pitch and abs(pitch["pitch_factor"] - 1) >= 0.2 and pitch["score"] - r["score"] > 0.1:
        flags.append("package_size")
    # the shift in board mm: the back's side mm turn and mirror through the matrix
    sb = shift if part["checked_on"] == "front" else M[:, :2] @ shift
    return flags, [round(float(v), 3) for v in sb], on_mask, on_body, on_white, round(gain, 3)


def contact_sheet(parts, results, scans_paths, smap, path, n=40, tile=240, cols=8):
    scans = {k: Scan(v) for k, v in scans_paths.items()}
    tiles = []
    for p, r in zip(parts, results):
        x0, y0, w, h = r["_crop"]
        rgb = scans[p["checked_on"]].crop(x0 * Q, y0 * Q, w * Q, h * Q)
        im = cv2.cvtColor(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        k = tile / max(w, h)
        im = cv2.resize(im, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        sh = np.array(r["shift_side_mm"]) * QPX
        for num, poly, _ in p["pads"]:
            q = smap.to_px(p["checked_on"], poly) / Q - [x0, y0]
            cv2.polylines(im, [np.round(q * k).astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
            if "shifted" in r.get("flags", []):
                cv2.polylines(im, [np.round((q + sh) * k).astype(np.int32)], True, (255, 0, 255), 1, cv2.LINE_AA)
        im = cv2.copyMakeBorder(im, 0, tile - im.shape[0], 0, tile - im.shape[1], cv2.BORDER_CONSTANT)
        cv2.putText(im, f"{p['ref']} {r['score']:.2f}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        cv2.putText(im, f"{p['checked_on'][0]} {','.join(f[:6] for f in r.get('flags', []))}", (3, tile - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def track_sheet(board, smap, scans_paths, rows, path, tile=240, cols=8):
    """The suspect tracks (green) on their scan, contrast stretched."""
    if not rows:
        return
    tracks = [t for t in board.GetTracks() if type(t).__name__ == "PCB_TRACK"]
    scans = {k: Scan(v) for k, v in scans_paths.items()}
    tiles = []
    for r in rows:
        t, side = tracks[r["track"]], r["side"]
        a = smap.to_px(side, [t.GetStart().x / 1e6, t.GetStart().y / 1e6])[0]
        c = smap.to_px(side, [t.GetEnd().x / 1e6, t.GetEnd().y / 1e6])[0]
        mid = (a + c) / 2
        n = int(max(np.hypot(*(c - a)) * 1.3, 1.2 * PX_PER_MM))
        x0, y0 = int(mid[0] - n / 2), int(mid[1] - n / 2)
        im = cv2.cvtColor(cv2.resize(scans[side].crop(x0, y0, n, n), (tile, tile), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_RGB2BGR).astype(np.float32)
        im = (np.clip(im / max(1, np.percentile(im, 99)), 0, 1) ** 0.6 * 255).astype(np.uint8)
        k = tile / n
        cv2.line(im, (int((a[0] - x0) * k), int((a[1] - y0) * k)), (int((c[0] - x0) * k), int((c[1] - y0) * k)),
                 (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(im, f"{side[0]} #{r['track']} {r['ridge']:.1f}/{r['control']:.1f}", (3, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("board"); p.add_argument("sides"); p.add_argument("front"); p.add_argument("back")
    p.add_argument("out_dir")
    p.add_argument("--origin", default="30,30", help="board2kicad's sheet origin in mm (30,30)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--worst", type=int, default=40)
    p.add_argument("--parts", nargs=2, metavar=("FRONT", "BACK"),
                   help="find_parts.py's parts files: pad 1 against where it read pin 1")
    args = p.parse_args()
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    origin = tuple(float(v) for v in args.origin.split(","))
    sides = json.load(open(args.sides))
    smap = SideMap(sides, origin)
    M = np.array(sides["back_to_front"]["matrix"], float)
    board, parts = collect_parts(args.board)
    print(f"{len(parts)} footprints with pads; {time.time() - t0:.0f} s", flush=True)
    scans = {"front": Scan(args.front).path_used, "back": Scan(args.back).path_used}
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    batches = [parts[i::args.workers * 4] for i in range(args.workers * 4)]
    results = [None] * len(parts)
    index = {id(p): i for i, p in enumerate(parts)}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for batch, res in zip(batches, ex.map(_work, [(args.sides, origin, scans, b) for b in batches])):
            for prt, r in zip(batch, res):
                results[index[id(prt)]] = r
    print(f"checked; {time.time() - t0:.0f} s", flush=True)
    rows = []
    for prt, r in zip(parts, results):
        row = {k: prt[k] for k in ("ref", "value", "footprint", "part_side", "checked_on", "tht", "dnp", "angle_deg")}
        row["n_pads"] = len(prt["pads"])
        if r is None:
            row["checked"] = False
            rows.append(row)
            continue
        flags, shift_board, on_mask, on_body, on_white, gain = summarise(prt, r, M)
        r["flags"] = flags
        row.update(checked=True, score=r["score"], contrast=r["contrast"], shift_gain=gain,
                   shift_board_mm=shift_board if "shifted" in flags else None,
                   best_shift_board_mm=shift_board,
                   pitch=r.get("pitch"), flags=flags, pads_on_mask=on_mask, pads_on_body=on_body,
                   pads_on_white=on_white, pads=r["pads"])
        rows.append(row)
    # each part against others of its footprint family (pads under a QFN's body are never
    # bright, a resistor's always are)
    from collections import defaultdict
    fam = defaultdict(list)
    for row in rows:
        if row.get("checked"):
            fam[row["footprint"].split(":")[0]].append(row["score"])
    med = {k: float(np.median(v)) for k, v in fam.items()}
    for row in rows:
        if row.get("checked"):
            row["family_median"] = round(med[row["footprint"].split(":")[0]], 3)
    checked = [r for r in rows if r.get("checked")]
    scores = np.array([r["score"] for r in checked])
    worst = sorted(range(len(parts)), key=lambda i: (rows[i].get("score", 9) - rows[i].get("family_median", 0))
                   if rows[i].get("checked") else 9)[:args.worst]
    summary = {
        "board": os.path.basename(args.board), "checked": len(checked), "not_checked": len(rows) - len(checked),
        "score_median": round(float(np.median(scores)), 3),
        "score_quartiles": [round(float(v), 3) for v in np.percentile(scores, [25, 75])],
        "family_medians": {k: round(v, 3) for k, v in sorted(med.items())},
        "suspects": {f: [r["ref"] for r in checked if f in r["flags"]]
                     for f in ("pads_on_mask", "shifted", "package_size", "pads_on_white")},
        "worst": [rows[i]["ref"] for i in worst],
    }
    pol = check_polarity(board, smap, {k: Scan(v) for k, v in scans.items()})
    summary["polarity"] = {"checked": len(pol), "ok": sum(r["ok"] for r in pol),
                           "mismatch": [r["ref"] for r in pol if not r["ok"]],
                           "unsure": [r["ref"] for r in pol if not r["sure"]]}
    print(f"polarity: {summary['polarity']}", flush=True)
    pin1 = check_pin1(board, smap, args.parts) if args.parts else []
    if pin1:
        summary["pin1"] = {"checked": len(pin1), "ok": sum(r["ok"] for r in pin1),
                           "mismatch": [r["ref"] for r in pin1 if not r["ok"]],
                           "pad1_to_pin1_median_mm": round(float(np.median([r["pad1_to_pin1_mm"] for r in pin1])), 3)}
        print(f"pin 1: {summary['pin1']}", flush=True)
    trk = check_tracks(board, smap, scans, workers=args.workers)
    for t in trk:
        t["no_ridge"] = bool(t["ridge"] < 4 and t["ridge"] < 1.5 * t["control"])
    ridge = np.array([t["ridge"] for t in trk])
    control = np.array([t["control"] for t in trk])
    bad = [t for t in trk if t["no_ridge"]]
    summary["tracks"] = {
        "checked": len(trk), "ridge_median": round(float(np.median(ridge)), 2),
        "control_median": round(float(np.median(control)), 2),
        "no_ridge": len(bad), "no_ridge_length_mm": round(sum(t["length_mm"] for t in bad), 1),
        "no_ridge_by_side": {sd: sum(1 for t in bad if t["side"] == sd) for sd in ("front", "back")},
        "best_offset_median_mm": round(float(np.median([abs(t["best_offset_mm"]) for t in trk])), 4),
        "no_ridge_best_offset_median_mm": round(float(np.median([abs(t["best_offset_mm"]) for t in bad])), 4)
        if bad else None}
    print(f"tracks: {summary['tracks']}", flush=True)
    track_sheet(board, smap, scans, sorted(bad, key=lambda t: -t["length_mm"])[:32],
                os.path.join(args.out_dir, "board_check_tracks.jpg"))
    with open(os.path.join(args.out_dir, "board_check.json"), "w") as fh:
        json.dump({"summary": summary, "parts": rows, "polarity": pol, "pin1": pin1, "tracks": trk}, fh,
                  indent=1)
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in summary["suspects"].items()}))
    contact_sheet([parts[i] for i in worst], [results[i] for i in worst], scans, smap,
                  os.path.join(args.out_dir, "board_check_worst.jpg"))
    print(f"wrote {args.out_dir}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
