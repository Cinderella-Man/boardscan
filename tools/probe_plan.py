#!/usr/bin/env python3
"""Plan the probing of a scanned board: what a probe on the CNC can touch, where, and in what
order, to turn the partial nets traced from the scans into measured ones.

  probe_plan.py BOARD.kicad_pcb SIDES.json BOARD_CHECK.json OUT_DIR
                [--front-small F_1_8.jpg --back-small B_1_8.jpg] [--origin 30,30]
                [--seconds-per-touch 3] [--seconds-per-look 2]

The scans show only the outer copper: on the sample card that joins about 50 groups of pads,
because ground and power pours are under the mask and traces vanish under parts and into vias.
Real nets have to be measured. This lists every place a spring-loaded probe can touch on each
side, with the partial net it is already in (from BOARD), and works out how many touches two
ways of measuring need.

Touchable:
- pads whose middle is bare metal in the scan (board_check.py's per-pad numbers, 35 % or
  more), on fitted parts (terminals, legs, solder fillets) and on empty footprints (tinned
  pads);
- through-hole pins, from the solder side;
- the bare copper test dots and the copper rings of plated holes (find_holes.py);
- vias whose hole shows on that side (find_holes.py found an open, not tented, hole there):
  a fine needle tip goes into the hole's mouth and touches the barrel.
Not touchable: pads under parts (BGA balls, the exposed pad of a QFN or DFN, chokes'
terminals, the bottoms of cans) and tented vias.

Reach: a probe on the Z axis comes down next to the parts. With find_parts.py's boxes (and
heights where measured, typical ones by package otherwise) and the back's overlap heights, each
point gets the tallest thing under the probe's holder and under its barrel, a safe travel
height, and whether a straight-down touch is possible (holder size, probe length, barrel and
margin are parameters). Points the probe can't reach don't count as touchable.

Fiducials: holes that show in both scans and are easy to measure with the camera, to map
each side's scan millimetres to machine XY when the card is back on the bed.

Writes OUT_DIR/probe_points.json (the points, per side), OUT_DIR/probe_plan.json (fiducials,
counts, the two plans, the order of work) and OUT_DIR/probe_points_{front,back}.jpg.
"""
import argparse, json, math, os, sys
from collections import Counter, defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from find_holes import PX_PER_MM  # noqa: E402

UNDER_PARTS = ("BGA", "choke", "inductor", "Inductor_SMD")     # footprint names whose pads hide


def board_mm(p, origin):
    return [round(p.x / 1e6 - origin[0], 4), round(p.y / 1e6 - origin[1], 4)]


def collect_points(board_path, sides, check, origin, min_metal=0.35):
    import pcbnew
    board = pcbnew.LoadBoard(board_path)
    checked = {r["ref"]: r for r in check["parts"] if r.get("checked")}
    pts = []

    # -- footprint pads
    for f in board.GetFootprints():
        ref = f.GetReference()
        lib = str(f.GetFPID().GetUniStringLibId())
        if lib.startswith("boardscan:Hole"):
            continue                                            # holes come from sides.json below
        dnp = bool(f.IsDNP())
        part_side = "back" if f.GetLayer() == pcbnew.B_Cu else "front"
        r = checked.get(ref)
        metal = {p_["pad"]: p_["metal"] + p_["white"] for p_ in r["pads"]} if r else {}
        fingers = lib.startswith("Connector_PCBEdge")
        hidden = any(k in lib for k in UNDER_PARTS) and not dnp
        pads = list(f.Pads())
        areas = [p.GetSize().x * p.GetSize().y / 1e12 for p in pads]
        big_centre = max(areas) if len(pads) >= 5 else None
        for p, area in zip(pads, areas):
            attr = p.GetAttribute()
            if attr == pcbnew.PAD_ATTRIB_NPTH:
                continue
            tht = attr == pcbnew.PAD_ATTRIB_PTH
            side = ("back" if part_side == "front" else "front") if tht else part_side
            if fingers:
                side = "back" if p.IsOnLayer(pcbnew.B_Cu) and not p.IsOnLayer(pcbnew.F_Cu) else "front"
            num = p.GetNumber()
            m = metal.get(num)
            kind = "finger" if fingers else ("joint" if tht else ("empty_pad" if dnp else "pad"))
            reason = None
            if hidden:
                reason = "under the part"
            elif big_centre is not None and area == big_centre and area > 1.0 and not tht and not dnp \
                    and lib.split(":")[0] in ("Package_DFN_QFN", "Package_SO", "Package_TO_SOT_SMD"):
                reason = "exposed pad under the body"
            elif not fingers and m is not None and m < min_metal:
                reason = f"no bare metal seen ({m:.2f})"
            sz = min(p.GetSize().x, p.GetSize().y) / 1e6
            pts.append({"side": side, "kind": kind, "ref": ref, "pad": num, "footprint": lib,
                        "net": p.GetNetname() or None, "board_mm": board_mm(p.GetPosition(), origin),
                        "target_mm": round(sz, 3), "touchable": reason is None, "why_not": reason,
                        "metal": m})

    # -- vias: the board's, open on a side if find_holes.py saw their hole there
    holes = sides["holes"]
    seen = {"front": [], "back": []}
    for h in holes:
        if h["kind"] == "via":
            seen[h["side"]].append((h["x_board_mm"], h["y_board_mm"], h.get("d_mm") or 0.17))
    from scipy.spatial import cKDTree
    trees = {s: cKDTree(np.array([v[:2] for v in seen[s]])) if seen[s] else None for s in seen}
    for i, v in enumerate(t for t in board.GetTracks() if type(t).__name__ == "PCB_VIA"):
        pos = board_mm(v.GetPosition(), origin)
        for side in ("front", "back"):
            tr = trees[side]
            if tr is None:
                continue
            d, j = tr.query(pos)
            if d < 0.1:
                pts.append({"side": side, "kind": "via", "ref": f"via{i}", "pad": None, "footprint": None,
                            "net": v.GetNetname() or None, "board_mm": pos,
                            "target_mm": round(float(seen[side][j][2]), 3), "touchable": True,
                            "why_not": None, "needle": True})

    # -- test dots and plated holes' rings (find_holes.py), with the net of the nearest pad or
    # via of the board within 0.3 mm
    anchors = [(q["board_mm"], q["net"]) for q in pts if q["net"]]
    at = cKDTree(np.array([a[0] for a in anchors])) if anchors else None
    for h in holes:
        if h["kind"] not in ("unknown", "mounting", "th_pad"):
            continue
        if h["kind"] == "th_pad" and h.get("found_as") not in ("ring",):
            continue                                            # joints are the parts' pads above
        pos = [h["x_board_mm"], h["y_board_mm"]]
        net = None
        if at is not None:
            d, j = at.query(pos)
            if d < 0.3:
                net = anchors[j][1]
        kind = "test_dot" if h["kind"] == "unknown" else ("mounting_ring" if h["kind"] == "mounting" else "ring")
        pts.append({"side": h["side"], "kind": kind, "ref": None, "pad": None, "footprint": None, "net": net,
                    "board_mm": [round(pos[0], 4), round(pos[1], 4)],
                    "target_mm": round((h.get("outer_mm") or h["d_mm"]) - (h["d_mm"] if kind != "test_dot" else 0), 3),
                    "touchable": True, "why_not": None})
    return board, pts


def net_key(p):
    """The partial net a point is in: its board net, or a net of its own."""
    if p["net"]:
        return p["net"]
    return f"solo:{p['ref']}.{p['pad']}" if p["ref"] and p["pad"] is not None else f"solo:{p['ref'] or p['kind']}@{p['board_mm']}"


def fiducials(sides, n=6):
    """Holes seen on both sides that are best for the camera: big, round, bright (the bed
    shows through) and spread over the board. Corner holes first, then the farthest from
    those already picked."""
    cand = []
    hs = [h for h in sides["holes"] if h["kind"] == "mounting" and h["seen"] == "both"]
    fr = [h for h in hs if h["side"] == "front"]
    bk = [h for h in hs if h["side"] == "back"]
    for f in fr:
        d = [math.hypot(b["x_board_mm"] - f["x_board_mm"], b["y_board_mm"] - f["y_board_mm"]) for b in bk]
        if not d or min(d) > 0.3:
            continue
        b = bk[int(np.argmin(d))]
        bright = f["measured"] == "hole" and b["measured"] == "hole"
        cand.append({"board_mm": [f["x_board_mm"], f["y_board_mm"]],
                     "front_side_mm": [f["x_mm"], f["y_mm"]], "back_side_mm": [b["x_mm"], b["y_mm"]],
                     "d_mm": f["d_mm"], "through_bed": bright})
    if not cand:
        return []
    P = np.array([c["board_mm"] for c in cand])
    lo, hi = P.min(0), P.max(0)
    corners = [lo, [hi[0], lo[1]], [lo[0], hi[1]], hi]
    pick = []
    for c in corners:
        i = int(np.argmin([np.hypot(*(p - c)) - (2 if cand[j]["through_bed"] else 0) for j, p in enumerate(P)]))
        if i not in pick:
            pick.append(i)
    while len(pick) < min(n, len(cand)):
        d = np.min(np.hypot(*(P[:, None] - P[pick][None]).transpose(2, 0, 1)), axis=1)
        d[pick] = -1
        pick.append(int(np.argmax(d)))
    return [cand[i] for i in pick]


def draw(small, f, pts, fid, side, M, path, width=2400):
    """Points on the side's 1/f scan: back points go through the inverse of the affine."""
    view = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    k = width / view.shape[1]
    view = cv2.resize(view, (width, round(view.shape[0] * k)), interpolation=cv2.INTER_AREA)
    view = (view * 0.55).astype(np.uint8)
    s = k / f * PX_PER_MM
    Li = np.linalg.inv(M[:, :2])

    def to_side(b):
        b = np.array(b, float)
        return b if side == "front" else Li @ (b - M[:, 2])
    col = {"pad": (0, 255, 0), "empty_pad": (255, 255, 0), "joint": (0, 255, 255), "via": (255, 120, 0),
           "test_dot": (255, 0, 255), "finger": (0, 160, 255), "ring": (0, 200, 255), "mounting_ring": (0, 0, 255)}
    for p in pts:
        if p["side"] != side:
            continue
        x, y = to_side(p["board_mm"]) * s
        if p.get("reachable") is False:                      # the probe can't get there
            cv2.drawMarker(view, (int(x), int(y)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 7, 1)
            continue
        if not p["touchable"]:
            continue
        r = 1 if p["kind"] == "via" else 2
        cv2.circle(view, (int(x), int(y)), r, col[p["kind"]], -1)
    for i, c in enumerate(fid):
        x, y = np.array(c[f"{side}_side_mm"]) * s
        cv2.drawMarker(view, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 40, 2)
        cv2.putText(view, f"F{i + 1}", (int(x) + 12, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    y0 = 30
    for kname, c in col.items():
        cv2.circle(view, (20, y0), 6, c, -1)
        cv2.putText(view, kname, (34, y0 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 1)
        y0 += 24
    cv2.imwrite(path, view, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------- heights and reach
# heights of parts with none measured, by find_parts.py's package name (mm, typical datasheet)
DEFAULT_HEIGHT = [("Mini-Fit", 9.5), ("CP radial", 9.0), ("choke", 8.5), ("JST PH", 6.0),
                  ("inductor 7x7", 3.5), ("inductor 5x5", 3.0), ("tantalum", 3.1), ("TO-252", 2.4),
                  ("GPU BGA", 2.5), ("BGA", 1.2), ("SOIC", 1.75), ("crystal", 1.2), ("1210", 1.3),
                  ("1206", 1.2), ("0805", 1.0), ("0603", 0.8), ("0402", 0.5), ("2512", 0.7),
                  ("SOT", 1.1), ("PDFN", 1.1), ("PowerPAK", 1.1), ("QFN", 0.9), ("DFN", 0.9),
                  ("PCIe", 0.0)]


def part_height(p):
    if p.get("height_mm"):
        return float(p["height_mm"]), "measured"
    pk = p.get("package") or ""
    for key, h in DEFAULT_HEIGHT:
        if key in pk:
            return h, "default"
    return 1.5, "default"


class Heights:
    """Height of whatever stands on the board, in board mm, on a grid (res mm): part boxes
    (find_parts.py) with their measured or typical heights, and on the back also the heights
    judged from the photo overlaps."""

    def __init__(self, size_mm, res=0.1):
        self.res = res
        self.H = np.zeros((int(size_mm[1] / res) + 1, int(size_mm[0] / res) + 1), np.float32)

    def add_box(self, corners_board, h):
        q = np.round(np.asarray(corners_board) / self.res * 4).astype(np.int32)
        tmp = np.zeros_like(self.H)
        cv2.fillPoly(tmp, [q], float(h), cv2.LINE_8, 2)
        np.maximum(self.H, tmp, out=self.H)

    def add_map(self, to_board_inv, heights, q, angle_deg, size_unsq, size_sq, clean=7):
        """heights: a map at 1/q of the unsquared scan; to_board_inv maps board mm to side mm."""
        h, w = self.H.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) * self.res
        pts = np.stack([xx.ravel(), yy.ravel()], 1)
        side = to_board_inv(pts) * PX_PER_MM                       # squared px
        t = math.radians(angle_deg)
        W, Hh = size_unsq
        W2, H2 = size_sq
        dx, dy = side[:, 0] - W2 / 2, side[:, 1] - H2 / 2
        ux = W / 2 + math.cos(t) * dx - math.sin(t) * dy           # back to the unsquared scan
        uy = Hh / 2 + math.sin(t) * dx + math.cos(t) * dy
        mx = (ux / q).reshape(h, w).astype(np.float32)
        my = (uy / q).reshape(h, w).astype(np.float32)
        # the overlap heights carry thin specks along high-contrast edges: an opening keeps
        # only things at least `clean` px across (screws, tantalums, joints survive)
        hm = heights.astype(np.float32)
        if clean > 1:
            hm = cv2.morphologyEx(hm, cv2.MORPH_OPEN, np.ones((clean, clean), np.uint8))
        m = cv2.remap(hm, mx, my, cv2.INTER_NEAREST, borderValue=0)
        np.maximum(self.H, m, out=self.H)

    def max_within(self, radius_mm):
        r = max(1, int(round(radius_mm / self.res)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.dilate(self.H, k)

    def at(self, grid, xy):
        i = np.clip(np.round(np.asarray(xy)[:, 1] / self.res).astype(int), 0, grid.shape[0] - 1)
        j = np.clip(np.round(np.asarray(xy)[:, 0] / self.res).astype(int), 0, grid.shape[1] - 1)
        return grid[i, j]


def box_corners(p):
    c = np.array([p["x_mm"], p["y_mm"]])
    w, h = p["w_mm"] / 2, p["h_mm"] / 2
    a = math.radians(p.get("angle_deg") or 0)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return c + np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) @ R.T


def reach(pts, heights, holder_d, probe_len, barrel_d, barrel_h, margin):
    """Per point: the tallest thing under the holder (radius holder_d/2 + margin) and under the
    barrel (radius barrel_d/2 + 0.2 mm); the safe travel height of the tip there (that + the
    margin); and whether a straight-down touch is possible: the holder's underside (probe_len
    above the board at touch) must clear the first by the margin, and nothing under the
    barrel may be taller than barrel_h."""
    out = {}
    for side in ("front", "back"):
        Hs = heights[side]
        g_hold = Hs.max_within(holder_d / 2 + margin)
        g_bar = Hs.max_within(barrel_d / 2 + 0.2)
        idx = [i for i, p in enumerate(pts) if p["side"] == side and p["touchable"]]
        if not idx:
            continue
        xy = np.array([pts[i]["board_mm"] for i in idx])
        zh, zb = Hs.at(g_hold, xy), Hs.at(g_bar, xy)
        for i, a, b in zip(idx, zh, zb):
            ok = (a <= probe_len - margin) and (b <= barrel_h)
            out[i] = (float(a), float(b), round(float(a) + margin, 2), bool(ok))
    return out


def choose_touches(pts):
    """One point per partial net: the biggest target, pads before rings before vias, the
    front before the back on a tie. -> {net: point}"""
    rank = {"pad": 0, "empty_pad": 0, "joint": 0, "test_dot": 1, "ring": 1, "mounting_ring": 2, "via": 3,
            "finger": 4}
    best = {}
    for p in pts:
        if not p["touchable"]:
            continue
        k = net_key(p)
        key = (rank[p["kind"]], -p["target_mm"], p["side"] != "front")
        if k not in best or key < best[k][0]:
            best[k] = (key, p)
    return {k: v[1] for k, v in best.items()}


def region_of(p, regions):
    """The first region (a list of boxes x0, y0, x1, y1 in board mm) the point is in."""
    x, y = p["board_mm"]
    for name, boxes in regions.items():
        if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes):
            return name
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("board"); p.add_argument("sides"); p.add_argument("check"); p.add_argument("out_dir")
    p.add_argument("--front-small"); p.add_argument("--back-small")
    p.add_argument("--origin", default="30,30")
    p.add_argument("--parts", nargs=2, metavar=("FRONT", "BACK"),
                   help="find_parts.py's parts_front.json and parts_back.json (boxes, heights)")
    p.add_argument("--heights-back", help="heights judged from the back's photo overlaps (mm, a "
                   "map at 1/4 of the unsquared back scan); with --back-square ANGLE W H W2 H2")
    p.add_argument("--back-square", nargs=5, type=float, metavar=("ANGLE", "W", "H", "W2", "H2"),
                   default=(1.204, 52329, 30543, 52961, 31637),
                   help="square.py's turn of the back: angle, unsquared and squared size")
    p.add_argument("--holder-diameter", type=float, default=8.0, help="probe holder, mm (8)")
    p.add_argument("--probe-length", type=float, default=10.0,
                   help="probe length below the holder at touch, mm (10)")
    p.add_argument("--barrel-diameter", type=float, default=1.0, help="probe barrel, mm (1.0)")
    p.add_argument("--barrel-height", type=float, default=1.5,
                   help="tallest thing allowed under the barrel next to the target, mm (1.5)")
    p.add_argument("--margin", type=float, default=1.0, help="clearance, mm (1.0)")
    p.add_argument("--seconds-per-touch", type=float, default=3.0)
    p.add_argument("--seconds-per-look", type=float, default=2.0,
                   help="camera look-and-correct before touching a small target (a via's hole)")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    origin = tuple(float(v) for v in args.origin.split(","))
    sides = json.load(open(args.sides))
    check = json.load(open(args.check))
    board, pts = collect_points(args.board, sides, check, origin)
    M = np.array(sides["back_to_front"]["matrix"], float)
    T, L = args.seconds_per_touch, args.seconds_per_look
    reach_table, heights = None, None
    if args.parts:
        size = np.array([q["board_mm"] for q in pts]).max(0) + 10
        heights = {"front": Heights(size), "back": Heights(size)}
        Li = np.linalg.inv(M[:, :2])
        sources = Counter()
        for side, path in zip(("front", "back"), args.parts):
            for q in json.load(open(path))["parts"]:
                if not all(k in q for k in ("x_mm", "y_mm", "w_mm", "h_mm")):
                    continue
                h, how = part_height(q)
                sources[(side, how)] += 1
                c = box_corners(q)
                heights[side].add_box(c if side == "front" else c @ M[:, :2].T + M[:, 2], h)
        if args.heights_back:
            a, W, H_, W2, H2 = args.back_square
            heights["back"].add_map(lambda b: (b - M[:, 2]) @ Li.T, np.load(args.heights_back), 4,
                                    a, (W, H_), (W2, H2))
        r = reach(pts, heights, args.holder_diameter, args.probe_length, args.barrel_diameter,
                  args.barrel_height, args.margin)
        for i, (zh, zb, safe, ok) in r.items():
            pts[i].update(tallest_under_holder_mm=round(zh, 2), tallest_under_barrel_mm=round(zb, 2),
                          safe_travel_mm=safe, reachable=ok)
        reach_table = []
        for hd in (6.0, 8.0, 12.0):
            for pl in (6.0, 8.0, 10.0, 12.0, 15.0):
                rr = reach(pts, heights, hd, pl, args.barrel_diameter, args.barrel_height, args.margin)
                blocked = [i for i, v in rr.items() if not v[3]]
                ok_nets = {net_key(pts[i]) for i, v in rr.items() if v[3]}
                lost = {net_key(pts[i]) for i in blocked} - ok_nets
                reach_table.append({"holder_diameter_mm": hd, "probe_length_mm": pl,
                                    "points_blocked": len(blocked),
                                    "by_side": {sd: sum(1 for i in blocked if pts[i]["side"] == sd)
                                                for sd in ("front", "back")},
                                    "partial_nets_lost": len(lost)})
        print("heights from:", dict(sources), flush=True)
        # from here on, a point is touchable only if the probe can reach it
        for q in pts:
            if q["touchable"] and q.get("reachable") is False:
                q["touchable"] = False
                q["why_not"] = (f"probe can't reach (tallest {q['tallest_under_holder_mm']} mm under "
                                f"the holder, {q['tallest_under_barrel_mm']} mm under the barrel)")
    touch = [q for q in pts if q["touchable"]]
    counts = {s: dict(Counter(q["kind"] for q in touch if q["side"] == s)) for s in ("front", "back")}
    not_touchable = dict(Counter(q["why_not"].split(" (")[0] for q in pts if not q["touchable"]))
    nets_all = {net_key(q) for q in pts}
    chosen = choose_touches(pts)
    fid = fiducials(sides)

    # (a) socket + multiplexer: the 164 finger contacts and clips on the rails are fixed leads;
    # every other partial net is touched once and measured against all of them at once
    finger_nets = {net_key(q) for q in pts if q["kind"] == "finger"}
    rail_nets = {n for n in nets_all if n and any(k in n for k in ("GND", "+12V", "VCORE", "FBVDDQ"))}
    fixed = finger_nets | rail_nets
    plan_a = [q for k, q in chosen.items() if k not in fixed]
    looks_a = sum(1 for q in plan_a if q["kind"] == "via")
    per_side_a = {s: sum(1 for q in plan_a if q["side"] == s) for s in ("front", "back")}
    time_a = len(plan_a) * T + looks_a * L
    # (b) pad to pad with one probe and one clip: put the clip on an unlabelled partial net,
    # touch every other unlabelled one, merge what connects, repeat. With K partial nets and
    # nothing merging that is K (K - 1) / 2 touches; each merge saves a sweep.
    K = len(plan_a) + len([k for k in chosen if k in fixed])
    plan_b_worst = K * (K - 1) // 2

    # (a') the same for the parts only: one touch per partial net that has a pad, a joint or a
    # test dot (what a netlist of the parts needs), vias left out
    plan_a_parts = [q for k, q in choose_touches([q for q in pts if q["kind"] != "via"]).items() if k not in fixed]
    # order of work: regions on the sample card (board mm)
    regions = {     # non-overlapping, so a touch is counted once
        "power stage (VRM: controller, drivers, MOSFETs, chokes, bulk caps)":
            [(35, 0, 82, 100), (0, 0, 35, 50)],
        "PCIe lanes (fingers, AC-coupling caps, vias up to the GPU)": [(45, 100, 140, 120)],
        "display connectors (left edge)": [(0, 50, 35, 120)],
    }
    order = []
    for name in regions:
        sel = [q for q in plan_a if region_of(q, regions) == name]
        nets_in = {net_key(q) for q in pts if q["touchable"] and region_of(q, regions) == name}
        sel_p = [q for q in plan_a_parts if region_of(q, regions) == name]
        order.append({"region": name, "boxes_board_mm": regions[name], "partial_nets": len(nets_in),
                      "parts_only_touches": len(sel_p), "parts_only_hours": round(len(sel_p) * T / 3600, 2),
                      "touches": len(sel), "via_touches": sum(1 for q in sel if q["kind"] == "via"),
                      "hours": round((len(sel) * T + sum(1 for q in sel if q["kind"] == "via") * L) / 3600, 2),
                      "pad_to_pad_worst_touches": len(nets_in) * (len(nets_in) - 1) // 2})
    plan = {
        "origin_mm": origin,
        "points": {"total": len(pts), "touchable": len(touch), "by_side_kind": counts,
                   "not_touchable": not_touchable},
        "partial_nets": {"in_board": len(nets_all), "with_a_touchable_point": len(chosen),
                         "named_in_board": len({n for n in nets_all if not n.startswith('solo:')}),
                         "fixed_leads": {"finger_contacts": sum(1 for q in pts if q["kind"] == "finger"),
                                         "rail_nets": sorted(rail_nets)}},
        "fiducials": fid,
        "fiducial_accuracy": {
            "camera_centre_mm": 0.005,
            "scan_vs_affine_rms_mm": round(sides["back_to_front"]["rms_mm"] / math.sqrt(2), 3),
            "scan_seam_steps_mm": [0.05, 0.15],
            "with_look_and_correct_mm": 0.02,
            "note": "An affine from the fiducials maps scan mm to machine XY to about the scan's own "
                    "distortion (one scan against the other is 0.09 mm RMS after an affine, so each is "
                    "about 0.06 mm), worst about 0.15 mm at photo seams. Enough for pads of 0.4 mm and "
                    "up; for vias' holes (0.17-0.25 mm) look first: image the spot with the camera, match "
                    "it to the scan, correct, then touch (about the CNC's repeatability, 0.02 mm)."},
        "plan_a_socket_and_mux": {
            "fixed_leads": "164 PCIe finger contacts through a socket and multiplexer, plus clips on "
                           "12 V (J10), GND and the regulator outputs",
            "touches": len(plan_a), "by_side": per_side_a, "with_look_first": looks_a,
            "hours": round(time_a / 3600, 2),
            "leaves_out": "nets that reach neither a finger nor a clipped rail (gate drives, feedback "
                          "and sense nets, signals that end in the GPU's or memories' balls); they show "
                          "open on every channel and need pad-to-pad, now only among themselves"},
        "plan_a_parts_only": {
            "touches": len(plan_a_parts),
            "by_side": {sd: sum(1 for q in plan_a_parts if q["side"] == sd) for sd in ("front", "back")},
            "hours": round(len(plan_a_parts) * T / 3600, 2),
            "leaves_out": "the vias: the inner layers' share of each net, and nets that only meet in "
                          "vias between parts on opposite sides are seen only through a finger or rail"},
        "plan_b_pad_to_pad": {
            "partial_nets": K, "touches_worst": plan_b_worst,
            "hours_worst": round(plan_b_worst * T / 3600, 1),
            "leaves_out": "nothing in principle, but at this scale it only works region by region, "
                          "after plan (a) has labelled everything that reaches a finger or a rail"},
        "order_of_work": order,
        "probe": {"holder_diameter_mm": args.holder_diameter, "probe_length_mm": args.probe_length,
                  "barrel_diameter_mm": args.barrel_diameter, "barrel_height_mm": args.barrel_height,
                  "margin_mm": args.margin, "reach_table": reach_table,
                  "safe_travel_mm_overall": round(float(max(h.H.max() for h in heights.values())) +
                                                  args.margin, 2) if heights else None},
        "seconds_per_touch": T, "seconds_per_look": L,
    }
    with open(os.path.join(args.out_dir, "probe_points.json"), "w") as fh:
        json.dump({"origin_mm": origin, "points": pts}, fh)
    with open(os.path.join(args.out_dir, "probe_plan.json"), "w") as fh:
        json.dump(plan, fh, indent=1)
    print(json.dumps({k: plan[k] for k in ("points", "partial_nets")}, indent=1))
    print(json.dumps({k: plan[k] for k in ("plan_a_socket_and_mux", "plan_a_parts_only", "probe")}, indent=1))
    for side, path in (("front", args.front_small), ("back", args.back_small)):
        if path:
            small = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            draw(small, 8, pts, fid, side, M, os.path.join(args.out_dir, f"probe_points_{side}.jpg"))


if __name__ == "__main__":
    main()
