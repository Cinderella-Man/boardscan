#!/usr/bin/env python3
"""Put both sides of a scanned board into one KiCad board: the outline, holes and vias, every
part as a footprint, the copper seen on both outer layers joined into nets, and both scans as
reference images.

  board2kicad.py OUT.kicad_pcb --sides sides.json
                 [--parts parts_front.json parts_back.json]
                 [--copper copper_front.json copper_back.json]
                 [--images FRONT.jpg BACK.jpg --image-px-per-mm 31.5] [--image-um 50]
                 [--links links.json ...] [--report report.json]

The inputs are what `register_sides.py`/`find_holes.py`, `find_parts.py` and `find_copper.py`
write (see their docs). Everything in them is in each side's own millimetres: pixels of that
side's squared scan divided by its px per mm, x right, y down, as photographed. `sides.json`
says how the back maps onto the front, and the front's millimetres are the board's.

Parts become footprints from KiCad's own library (`footprint: "Lib:Name"`), turned and, on the
back, mirrored so that their pads land on the pads that were measured; a part with no library
footprint gets one built from its measured pads. Copper tracks go on F.Cu and B.Cu. Then
everything that touches is joined: tracks to tracks, tracks to pads, and vias to both layers.
Each connected group becomes a net, named after its first pad. The real board has inner layers
the scans don't show, so a net here is only the part of a real net that the outer layers carry.

Needs KiCad's Python module (`pcbnew`, KiCad 9) and its footprint library
(`/usr/share/kicad/footprints`, or set KICAD_FOOTPRINTS). Pillow and numpy for the images.
"""
import argparse, base64, io, json, math, os, re, sys, uuid
from collections import defaultdict

import numpy as np
from PIL import Image

import pcbnew

Image.MAX_IMAGE_PIXELS = None
MM = 1_000_000                         # KiCad's internal unit is the nanometre
ORIGIN_MM = (30.0, 30.0)               # where board mm (0, 0) goes on the sheet
KICAD_DEFAULT_PPI = 300                # KiCad's size for an image with no resolution metadata
FP_DIR = os.environ.get("KICAD_FOOTPRINTS", "/usr/share/kicad/footprints")


# ---------------------------------------------------------------- geometry
class Affine:
    """2 x 3 matrix [[a, b, c], [d, e, f]]: (x, y) -> (a x + b y + c, d x + e y + f), plus an
    optional local correction on a grid of the result (register_sides.py's local_correction:
    x0_mm, y0_mm, step_mm, dx_mm and dy_mm rows by y), read bilinearly and added."""

    def __init__(self, m, correction=None):
        self.m = np.array(m, float).reshape(2, 3)
        self.corr = None
        if correction:
            self.corr = (float(correction["x0_mm"]), float(correction["y0_mm"]), float(correction["step_mm"]),
                         np.array(correction["dx_mm"], float), np.array(correction["dy_mm"], float))

    def __call__(self, x, y):
        a, b, c, d, e, f = self.m.ravel()
        u, v = a * x + b * y + c, d * x + e * y + f
        if self.corr is not None:
            x0, y0, st, DX, DY = self.corr
            gx = min(max((u - x0) / st, 0), DX.shape[1] - 1.001)
            gy = min(max((v - y0) / st, 0), DX.shape[0] - 1.001)
            i, j = int(gy), int(gx)
            fy, fx = gy - i, gx - j
            def bil(G):
                return (G[i, j] * (1 - fx) * (1 - fy) + G[i, j + 1] * fx * (1 - fy)
                        + G[i + 1, j] * (1 - fx) * fy + G[i + 1, j + 1] * fx * fy)
            u, v = u + bil(DX), v + bil(DY)
        return u, v

    def inverse(self):
        """The affine part's inverse (the local correction, a fraction of a millimetre, is left
        out: it is only used to warp the reference image)."""
        A = np.vstack([self.m, [0, 0, 1]])
        return Affine(np.linalg.inv(A)[:2])

    def angle_deg(self):
        """Rotation of the x axis, counter-clockwise as displayed (y down)."""
        a, d = self.m[0, 0], self.m[1, 0]
        return -math.degrees(math.atan2(d, a))

    def mirrors(self):
        return np.linalg.det(self.m[:, :2]) < 0


IDENTITY = Affine([[1, 0, 0], [0, 1, 0]])


def vec(x_mm, y_mm):
    return pcbnew.VECTOR2I(int(round((x_mm + ORIGIN_MM[0]) * MM)), int(round((y_mm + ORIGIN_MM[1]) * MM)))


def mm_of(v):
    return v.x / MM - ORIGIN_MM[0], v.y / MM - ORIGIN_MM[1]


def point_segment(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


# ---------------------------------------------------------------- footprints
_lib_cache = {}


def library_footprint(ref):
    """'Lib:Name' -> a FOOTPRINT from KiCad's library, or None."""
    if ref not in _lib_cache:
        fp = None
        if ref and ":" in ref:
            lib, name = ref.split(":", 1)
            path = os.path.join(FP_DIR, lib + ".pretty")
            if os.path.exists(os.path.join(path, name + ".kicad_mod")):
                fp = pcbnew.FootprintLoad(path, name)
        _lib_cache[ref] = fp
    return _lib_cache[ref]


def generic_footprint(part, side, to_board):
    """A footprint built from the measured pads (and body), centred on the part, already in
    board mm (so it is never flipped; on the back its pads are simply on the B layers)."""
    fp = pcbnew.FOOTPRINT(None)
    fp.SetFPIDAsString(f"boardscan:{part.get('package') or 'unknown'}")
    cx, cy = to_board(part["x_mm"], part["y_mm"])
    layers = ((pcbnew.F_Cu, pcbnew.F_Mask, pcbnew.F_Paste) if side == "front"
              else (pcbnew.B_Cu, pcbnew.B_Mask, pcbnew.B_Paste))
    turn = to_board.angle_deg()
    # through-hole when a pad has a drill, or the part says its pads are THT
    tht_part = "THT" in (part.get("footprint_generated") or "") or part.get("tht") is True
    for k, p in enumerate(part.get("pads") or [], 1):
        pad = pcbnew.PAD(fp)
        pad.SetNumber(str(p.get("number") or k))
        tht = bool(p.get("drill_mm")) or tht_part
        pad.SetAttribute(pcbnew.PAD_ATTRIB_PTH if tht else pcbnew.PAD_ATTRIB_SMD)
        pad.SetShape(pcbnew.PAD_SHAPE_CIRCLE if p.get("shape") == "circle" else pcbnew.PAD_SHAPE_RECTANGLE)
        pw, ph = max(p.get("w_mm") or 0.3, 0.05), max(p.get("h_mm") or 0.3, 0.05)
        if abs(round(turn / 90)) % 2 == 1:
            pw, ph = ph, pw
        pad.SetSize(pcbnew.VECTOR2I(int(pw * MM), int(ph * MM)))
        if tht:
            drill = float(p.get("drill_mm") or max(0.3, 0.5 * min(pw, ph)))
            pad.SetDrillSize(pcbnew.VECTOR2I(int(drill * MM), int(drill * MM)))
            pad.SetLayerSet(pad.PTHMask())
        else:
            lset = pcbnew.LSET()
            for layer in layers:
                lset.AddLayer(layer)
            pad.SetLayerSet(lset)
        px, py = to_board(p["x_mm"], p["y_mm"])
        pad.SetPosition(pcbnew.VECTOR2I(int((px - cx) * MM), int((py - cy) * MM)))
        fp.Add(pad)
    w, h = part.get("w_mm") or 1.0, part.get("h_mm") or 1.0
    body = pcbnew.PCB_SHAPE(fp)
    body.SetShape(pcbnew.SHAPE_T_RECT)
    body.SetStart(pcbnew.VECTOR2I(int(-w / 2 * MM), int(-h / 2 * MM)))
    body.SetEnd(pcbnew.VECTOR2I(int(w / 2 * MM), int(h / 2 * MM)))
    body.SetLayer(pcbnew.F_Fab if side == "front" else pcbnew.B_Fab)
    body.SetWidth(int(0.1 * MM))
    fp.Add(body)
    if side == "back":
        fp.SetLayer(pcbnew.B_Cu)
    return fp


def choke_pads(part):
    """Two terminals for a moulded choke whose pads are hidden under its body: one at each end
    of the long side, in side mm (an approximation: the real pads are out of sight)."""
    w, h = part["w_mm"], part["h_mm"]
    a = math.radians(part.get("angle_deg") or 0)
    long_w = w >= h
    L, S = (w, h) if long_w else (h, w)
    off = L / 2 - 1.3
    ux, uy = (math.cos(a), -math.sin(a)) if long_w else (math.sin(a), math.cos(a))
    pads = []
    for sgn in (-1, 1):
        pads.append({"x_mm": part["x_mm"] + sgn * off * ux, "y_mm": part["y_mm"] + sgn * off * uy,
                     "w_mm": 2.4 if long_w else S * 0.8, "h_mm": S * 0.8 if long_w else 2.4})
    return pads


def turned(points, angle, flip):
    """Where KiCad puts a footprint's pads (local mm) when flipped and/or turned: flipping
    negates y, then orientation a turns counter-clockwise as displayed (y down)."""
    t = math.radians(angle)
    c, s = math.cos(t), math.sin(t)
    out = []
    for x, y in points:
        if flip:
            y = -y
        out.append((x * c + y * s, -x * s + y * c))
    return out


def chamfer(got, want):
    d1 = np.mean([min(math.hypot(gx - wx, gy - wy) for gx, gy in got) for wx, wy in want])
    d2 = np.mean([min(math.hypot(gx - wx, gy - wy) for wx, wy in want) for gx, gy in got])
    return (d1 + d2) / 2


def place(board, template, part, side, to_board, generic):
    """Add a copy of `template` for `part`, turned (and on the back mirrored) so that its pads
    land on the measured ones; returns (footprint, how far its pads are off in mm, or nan)."""
    x, y = to_board(part["x_mm"], part["y_mm"])
    fp = pcbnew.FOOTPRINT(template)
    board.Add(fp)
    if generic:
        fp.SetPosition(vec(x, y))
        return fp, 0.0
    want = [to_board(p["x_mm"], p["y_mm"]) for p in (part.get("pads") or [])]
    flip = side == "back"
    base = part.get("angle_deg") or 0.0
    if side == "back":
        base = (-base if to_board.mirrors() else base) + to_board.angle_deg()
    local = [(p.GetPosition().x / MM, p.GetPosition().y / MM) for p in template.Pads()]
    # The footprint's origin isn't always its middle (a radial capacitor's is pad 1), so place
    # it by the middle of its pads' bounding box, then nudge it once onto the measured pads.
    if local:
        lx, ly = zip(*local)
        anchor = ((min(lx) + max(lx)) / 2, (min(ly) + max(ly)) / 2)
    else:
        anchor = (0.0, 0.0)

    pin1 = to_board(*part["pin1"]) if part.get("pin1") else None
    one = [k for k, p in enumerate(template.Pads()) if p.GetNumber() == "1"]

    def layout(angle):
        (ax, ay), = turned([anchor], angle, flip)
        ox, oy = x - ax, y - ay
        got = [(ox + px, oy + py) for px, py in turned(local, angle, flip)]
        if want and got:
            # one step of ICP: move by the mean offset from each measured pad to its nearest pad
            d = [min(((wx - gx, wy - gy) for gx, gy in got), key=lambda v: v[0] ** 2 + v[1] ** 2)
                 for wx, wy in want]
            mx, my = np.mean([v[0] for v in d]), np.mean([v[1] for v in d])
            if math.hypot(mx, my) < 1.0:
                ox, oy = ox + mx, oy + my
                got = [(gx + mx, gy + my) for gx, gy in got]
            cost = chamfer(got, want)
            # Many packages look nearly the same turned half way round (a MOSFET's pads, a
            # chip's rows): where pin 1 was seen, pad 1 must land on it; otherwise prefer the
            # measured angle a little.
            if pin1 and one:
                gx, gy = got[one[0]]
                cost += 0.5 * math.hypot(gx - pin1[0], gy - pin1[1])
            else:
                cost += 0.002 * (abs((angle - base + 180) % 360 - 180) / 90)
            return cost, angle, ox, oy
        return float("nan"), angle, ox, oy

    if want and local:
        cost, angle, ox, oy = min(layout(base + k) for k in (0, 90, 180, 270))
    else:
        cost, angle, ox, oy = layout(base)
    fp.SetPosition(vec(ox, oy))
    if flip:
        fp.Flip(fp.GetPosition(), pcbnew.FLIP_DIRECTION_LEFT_RIGHT)
    fp.SetOrientationDegrees(angle)
    return fp, cost


# ---------------------------------------------------------------- nets
class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def join_nets(board, tracks, vias, pads, links=(), tol=0.02):
    """Join what touches into nets. tracks: [(item, layer, x1, y1, x2, y2, w)], vias:
    [(item, x, y, r)], pads: [(item, layers, x0, y0, x1, y1, ref, number)], in board mm.
    links: [(name, [(ref, pad number), ...])], connections known some other way (inferred
    from the circuit, or measured with a meter); their pads are joined too, and a net that
    takes in a link is named after it."""
    uf = UnionFind()
    by_pin = {}
    for k, (_, _, _, _, _, _, ref, num) in enumerate(pads):
        if (ref, str(num)) in by_pin and num:
            uf.union(("p", by_pin[(ref, str(num))]), ("p", k))   # pads sharing a number are one pin
        by_pin.setdefault((ref, str(num)), k)
    link_name = {}
    missing = []
    for name, pins in links:
        ks = [by_pin.get((ref, str(num))) for ref, num in pins]
        missing += [f"{ref}.{num}" for (ref, num), k in zip(pins, ks) if k is None]
        ks = [k for k in ks if k is not None]
        for k in ks[1:]:
            uf.union(("p", ks[0]), ("p", k))
        for k in ks:
            link_name[("p", k)] = name
    cell = 1.0
    grid = defaultdict(list)                   # (layer, i, j) -> items

    def cells(x0, y0, x1, y1):
        for i in range(int(math.floor(x0 / cell)), int(math.floor(x1 / cell)) + 1):
            for j in range(int(math.floor(y0 / cell)), int(math.floor(y1 / cell)) + 1):
                yield i, j

    for k, (it, layer, x1, y1, x2, y2, w) in enumerate(tracks):
        for i, j in cells(min(x1, x2) - w, min(y1, y2) - w, max(x1, x2) + w, max(y1, y2) + w):
            grid[(layer, i, j)].append(("t", k))
    for k, (it, layers, x0, y0, x1, y1, ref, num) in enumerate(pads):
        for layer in layers:
            for i, j in cells(x0, y0, x1, y1):
                grid[(layer, i, j)].append(("p", k))
    for k, (it, x, y, r) in enumerate(vias):
        for layer in ("F.Cu", "B.Cu"):
            for i, j in cells(x - r, y - r, x + r, y + r):
                grid[(layer, i, j)].append(("v", k))

    def touches(a, b, layer):
        ka, kb = a[1], b[1]
        if a[0] == "t" and b[0] == "t":
            _, _, x1, y1, x2, y2, w1 = tracks[ka]
            _, _, u1, v1, u2, v2, w2 = tracks[kb]
            lim = (w1 + w2) / 2 + tol
            return min(point_segment(x1, y1, u1, v1, u2, v2), point_segment(x2, y2, u1, v1, u2, v2),
                       point_segment(u1, v1, x1, y1, x2, y2), point_segment(u2, v2, x1, y1, x2, y2)) <= lim
        if a[0] == b[0] and a[0] in "pv":
            return False                       # pads and vias join only through copper
        if b[0] == "t":
            a, b = b, a
        if a[0] == "t":
            _, _, x1, y1, x2, y2, w = tracks[a[1]]
            if b[0] == "p":
                # the pad's real shape, not its bounding box: a round BGA ball's box reaches its
                # neighbours' gaps, and chains whole ball fields together
                pad = pads[b[1]][0]
                reach = int((w / 2 + tol) * MM)
                return any(pad.HitTest(vec(x, y), reach) for x, y in ((x1, y1), (x2, y2)))
            _, vx, vy, r = vias[b[1]]
            return point_segment(vx, vy, x1, y1, x2, y2) <= r + w / 2 + tol
        # via and pad: only a via in the pad (a dog-bone via next to a ball joins it through its
        # short trace, if that was seen)
        v, p = (a, b) if a[0] == "v" else (b, a)
        _, vx, vy, r = vias[v[1]]
        return pads[p[1]][0].HitTest(vec(vx, vy), 0)

    # A track that runs from one pad of a part to another pad of the same part almost never is
    # copper: it is the part's body edge, or a line seen under it. Such tracks join nothing.
    def owner_of(pad):
        fp = pad.GetParentFootprint()       # copies of one library footprint share a UUID: use ref + place
        return (fp.GetReference(), fp.GetPosition().x, fp.GetPosition().y) if fp else None
    owner = {k: owner_of(pads[k][0]) for k in range(len(pads))}
    bridges = set()
    for k, (it, layer, x1, y1, x2, y2, w) in enumerate(tracks):
        ends = []
        for x, y in ((x1, y1), (x2, y2)):
            hit = set()
            for kind, n in grid.get((layer, int(math.floor(x / cell)), int(math.floor(y / cell))), ()):
                if kind == "p" and pads[n][0].HitTest(vec(x, y), int((w / 2 + tol) * MM)):
                    hit.add((owner[n], pads[n][7]))
            ends.append(hit)
        if any(fa == fb and na != na2 and fa for fa, na in ends[0] for fb, na2 in ends[1]):
            bridges.add(k)
    for (layer, i, j), items in grid.items():
        for n, a in enumerate(items):
            if a[0] == "t" and a[1] in bridges:
                continue
            for b in items[n + 1:]:
                if b[0] == "t" and b[1] in bridges:
                    continue
                if a != b and uf.find(a) != uf.find(b) and touches(a, b, layer):
                    uf.union(a, b)
    join_nets.bridges = len(bridges)

    groups = defaultdict(list)
    for kind, n in ([("t", k) for k in range(len(tracks))] + [("v", k) for k in range(len(vias))]
                    + [("p", k) for k in range(len(pads))]):
        groups[uf.find((kind, n))].append((kind, n))
    nets, sizes = [], []
    for members in groups.values():
        ps = [pads[n] for kind, n in members if kind == "p"]
        if len(members) < 2 or (not ps and len(members) < 2):
            continue
        named = sorted({link_name[m] for m in members if m in link_name})
        if named:
            name = " / ".join(named)
        elif ps:
            ref, num = sorted((p[6], p[7]) for p in ps)[0]
            name = f"Net-({ref}-Pad{num})"
        else:
            name = f"Copper-{len(nets) + 1}"
        net = pcbnew.NETINFO_ITEM(board, name)
        board.Add(net)
        for kind, n in members:
            item = {"t": tracks, "v": vias, "p": pads}[kind][n][0]
            item.SetNet(net)
        nets.append(name)
        sizes.append((len(ps), len(members)))
    return nets, sizes, missing


# ---------------------------------------------------------------- images
def image_block(png, cx, cy, um_per_px, layer):
    b64 = base64.b64encode(png).decode()
    lines = "\n".join("      " + b64[i: i + 76] for i in range(0, len(b64), 76))
    scale = (um_per_px / 1000) / (25.4 / KICAD_DEFAULT_PPI)
    return (f'  (image (at {cx + ORIGIN_MM[0]:.4f} {cy + ORIGIN_MM[1]:.4f}) (scale {scale:.6f}) '
            f'(layer "{layer}") (uuid "{uuid.uuid4()}")\n    (data\n{lines}\n    )\n  )')


def scan_png(path, px_per_mm, to_board, box_mm, um):
    """The scan at `path` resampled onto the board's millimetres (box_mm = x0, y0, x1, y1) at
    `um` µm per pixel, through `to_board` (side mm -> board mm). Returns PNG bytes."""
    x0, y0, x1, y1 = box_mm
    s = um / 1000
    W, H = int((x1 - x0) / s), int((y1 - y0) / s)
    inv = to_board.inverse().m                          # board mm -> side mm
    # output pixel (u, v) -> board mm (x0 + s u, y0 + s v) -> side mm -> image px (* px_per_mm)
    a, b, c = inv[0]
    d, e, f = inv[1]
    k = px_per_mm
    coeffs = (k * a * s, k * b * s, k * (a * x0 + b * y0 + c),
              k * d * s, k * e * s, k * (d * x0 + e * y0 + f))
    im = Image.open(path).convert("RGB")
    out = im.transform((W, H), Image.AFFINE, coeffs, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    buf = io.BytesIO()
    out.save(buf, "PNG", optimize=True)
    return buf.getvalue(), (x0 + x1) / 2, (y0 + y1) / 2


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--sides", required=True, help="from register_sides.py: outline, holes, back -> front")
    p.add_argument("--parts", nargs="*", default=[], help="parts_*.json from find_parts.py")
    p.add_argument("--copper", nargs="*", default=[], help="copper_*.json from find_copper.py")
    p.add_argument("--images", nargs=2, metavar=("FRONT", "BACK"), help="the squared scans (any size)")
    p.add_argument("--image-px-per-mm", type=float, nargs="+",
                   help="px per mm of the --images (one value, or front and back)")
    p.add_argument("--image-um", type=float, default=50, help="resolution of the embedded scans")
    p.add_argument("--links", nargs="*", default=[],
                   help='JSON files of connections known another way: [{"name", "pins": [["L4", "1"], ...], '
                        '"why"}]; give inferred ones a name that says so, e.g. "VCORE (inferred)"')
    p.add_argument("--no-copper-vias", action="store_true",
                   help="don't add the vias find_copper.py found (they are added by default, as through vias)")
    p.add_argument("--report", help="write a JSON summary here")
    args = p.parse_args()

    sides = json.load(open(args.sides))
    b2f = sides["back_to_front"]
    to_board = {"front": IDENTITY, "back": Affine(b2f["matrix"], b2f.get("local_correction"))}
    board = pcbnew.BOARD()
    board.SetCopperLayerCount(2)
    board.SetLayerName(pcbnew.User_1, "Scan.Front")
    board.SetLayerName(pcbnew.User_2, "Scan.Back")
    report = {"parts": {}, "holes": {}, "tracks": {}, "unmatched_footprints": []}

    # outline
    outline = sides["outline_mm"]["front"]
    for (xa, ya), (xb, yb) in zip(outline, outline[1:] + outline[:1]):
        seg = pcbnew.PCB_SHAPE(board)
        seg.SetShape(pcbnew.SHAPE_T_SEGMENT)
        seg.SetStart(vec(xa, ya))
        seg.SetEnd(vec(xb, yb))
        seg.SetLayer(pcbnew.Edge_Cuts)
        seg.SetWidth(int(0.1 * MM))
        board.Add(seg)

    # parts
    pads, placed = [], 0
    report_counts = defaultdict(int)
    id_to_ref = {}
    offsets = []
    for path in args.parts:
        pj = json.load(open(path))
        side = pj["side"]
        tb = to_board[side]
        n_lib = n_gen = 0
        for k, part in enumerate(pj["parts"]):
            template = library_footprint(part.get("footprint"))
            generic = template is None
            if generic and not part.get("pads") and part.get("kind") == "L" and part.get("w_mm"):
                part = dict(part, pads=choke_pads(part), approximate=True)
            if generic:
                if not part.get("pads"):
                    continue
                if part.get("footprint"):
                    report["unmatched_footprints"].append(part["footprint"])
                template = generic_footprint(part, side, tb)
            fp, cost = place(board, template, part, side, tb, generic)
            if not generic:
                fp.SetFPIDAsString(part["footprint"])     # keep the library's name with it
                # The scan's outline is the board's: a footprint's own board-edge lines (the PCIe
                # edge connector has them) go to a drawing layer, or the outline won't close.
                for item in list(fp.GraphicalItems()):
                    if item.GetLayer() == pcbnew.Edge_Cuts:
                        item.SetLayer(pcbnew.Dwgs_User)
            # a part whose label wasn't read is named by its kind and "_u" (unread), e.g. C_u12
            ref = part.get("designator") or f"{part.get('kind') or 'X'}_u{k + 1}{'' if side == 'front' else 'b'}"
            if part.get("id"):
                id_to_ref[part["id"]] = ref
            fp.SetReference(ref)
            fp.SetValue(part.get("marking") or part.get("package") or "?")
            if part.get("populated") is False:
                fp.SetValue("DNP " + (part.get("package") or ""))
                fp.SetDNP(True)
                fp.SetExcludedFromBOM(True)
            report_counts["dnp" if part.get("populated") is False else "fitted"] += 1
            if part.get("approximate"):
                report_counts["approximate_pads"] += 1
            n_gen += generic
            n_lib += not generic
            if cost == cost:
                offsets.append(cost)
            for pad in fp.Pads():
                bb = pad.GetBoundingBox()
                x0, y0 = mm_of(pcbnew.VECTOR2I(bb.GetLeft(), bb.GetTop()))
                x1, y1 = mm_of(pcbnew.VECTOR2I(bb.GetRight(), bb.GetBottom()))
                layers = [n for n, l in (("F.Cu", pcbnew.F_Cu), ("B.Cu", pcbnew.B_Cu)) if pad.IsOnLayer(l)]
                pads.append((pad, layers, x0, y0, x1, y1, ref, pad.GetNumber()))
            placed += 1
        report["parts"][side] = {"library": n_lib, "generic": n_gen}

    # holes and vias
    vias = []
    counts = defaultdict(int)
    for h in sides.get("holes", []):
        x, y = (h["x_board_mm"], h["y_board_mm"]) if "x_board_mm" in h else to_board[h["side"]](h["x_mm"], h["y_mm"])
        d = float(h.get("d_mm") or 0.3)
        kind = h.get("kind", "unknown")
        counts[kind] += 1
        if kind == "via" or (kind == "unknown" and d < 0.8):
            v = pcbnew.PCB_VIA(board)
            v.SetPosition(vec(x, y))
            size = max(d, 0.45)
            v.SetWidth(int(size * MM))
            v.SetDrill(int(max(0.2, size * 0.55) * MM))
            v.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu)
            board.Add(v)
            vias.append((v, x, y, size / 2))
        else:
            # a plated hole of its own (mounting holes, pins no part claimed)
            if any(px0 <= x <= px1 and py0 <= y <= py1 for _, _, px0, py0, px1, py1, _, _ in pads):
                continue
            fp = pcbnew.FOOTPRINT(board)
            fp.SetFPIDAsString(f"boardscan:Hole_{d:.2f}mm")
            pad = pcbnew.PAD(fp)
            pad.SetAttribute(pcbnew.PAD_ATTRIB_PTH)
            pad.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
            ring = d + (1.2 if kind == "mounting" else 0.5)
            pad.SetSize(pcbnew.VECTOR2I(int(ring * MM), int(ring * MM)))
            pad.SetDrillSize(pcbnew.VECTOR2I(int(d * MM), int(d * MM)))
            pad.SetLayerSet(pad.PTHMask())
            pad.SetNumber("1")
            fp.Add(pad)
            fp.SetPosition(vec(x, y))
            fp.SetReference(f"H{counts[kind]}" if kind == "mounting" else f"TH{counts[kind]}")
            board.Add(fp)
            bb = pad.GetBoundingBox()
            x0, y0 = mm_of(pcbnew.VECTOR2I(bb.GetLeft(), bb.GetTop()))
            x1, y1 = mm_of(pcbnew.VECTOR2I(bb.GetRight(), bb.GetBottom()))
            pads.append((pad, ["F.Cu", "B.Cu"], x0, y0, x1, y1, fp.GetReference(), "1"))
    report["holes"] = dict(counts)

    # vias find_copper.py found on either side (all taken as through vias: a two-layer model
    # can't tell where an inner-layer route goes), skipping any within 0.15 mm of one we have
    if not args.no_copper_vias:
        have = {(round(x / 0.15), round(y / 0.15)) for _, x, y, _ in vias}
        added = 0
        for path in args.copper:
            cj = json.load(open(path))
            tb = to_board[cj["side"]]
            for v in cj.get("vias", []):
                x, y = tb(v["x_mm"], v["y_mm"])
                key = (round(x / 0.15), round(y / 0.15))
                if any((key[0] + i, key[1] + j) in have for i in (-1, 0, 1) for j in (-1, 0, 1)):
                    continue
                have.add(key)
                d = float(v.get("d_mm") or 0.4)
                via = pcbnew.PCB_VIA(board)
                via.SetPosition(vec(x, y))
                size = max(d, 0.35)
                via.SetWidth(int(size * MM))
                via.SetDrill(int(max(0.15, size * 0.5) * MM))
                via.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu)
                board.Add(via)
                vias.append((via, x, y, size / 2))
                added += 1
        report["copper_vias_added"] = added

    # copper
    tracks = []
    for path in args.copper:
        cj = json.load(open(path))
        side = cj["side"]
        tb = to_board[side]
        layer_name, layer = ("F.Cu", pcbnew.F_Cu) if side == "front" else ("B.Cu", pcbnew.B_Cu)
        n = 0
        for t in cj.get("tracks", []):
            x1, y1 = tb(t["x1_mm"], t["y1_mm"])
            x2, y2 = tb(t["x2_mm"], t["y2_mm"])
            w = float(t.get("width_mm") or 0.1)
            tr = pcbnew.PCB_TRACK(board)
            tr.SetStart(vec(x1, y1))
            tr.SetEnd(vec(x2, y2))
            tr.SetWidth(int(w * MM))
            tr.SetLayer(layer)
            board.Add(tr)
            tracks.append((tr, layer_name, x1, y1, x2, y2, w))
            n += 1
        report["tracks"][side] = n

    links = []
    for path in args.links:
        for item in json.load(open(path)):
            # a pin is [designator, pad], or ["@part id", pad] for a part with no readable name
            pins = [(id_to_ref.get(ref[1:], ref) if ref.startswith("@") else ref, str(num))
                    for ref, num in item["pins"]]
            links.append((item["name"], pins))
    nets, sizes, missing = join_nets(board, tracks, vias, pads, links)
    report["links"] = {"given": len(links), "pins_not_found": missing}
    report["tracks_across_one_part_ignored"] = getattr(join_nets, "bridges", 0)
    with_pads = [s for s in sizes if s[0] >= 2]
    report["nets"] = {"total": len(nets), "joining_two_or_more_pads": len(with_pads),
                      "largest_pad_counts": sorted((s[0] for s in sizes), reverse=True)[:10]}
    report["pad_offset_mm"] = {"median": float(np.median(offsets)) if offsets else None,
                               "p90": float(np.percentile(offsets, 90)) if offsets else None}
    report["placed"] = placed
    # Joins that are almost always wrong: a two-pad part shorted by its own net, a transistor
    # whose gate shares a net with another of its pins. Look at these first.
    suspicious = []
    for fp in board.GetFootprints():
        by_num = {}
        for pad in fp.Pads():
            if pad.GetNetname():
                by_num.setdefault(pad.GetNumber(), pad.GetNetname())
        ref = fp.GetReference()
        nets_ = list(by_num.values())
        if len(by_num) == 2 and len(set(nets_)) == 1 and not fp.IsDNP():
            suspicious.append(f"{ref}: both pads on {nets_[0]}")
        elif re.match(r"M?Q", ref) and "4" in by_num and list(by_num.values()).count(by_num["4"]) > 1:
            suspicious.append(f"{ref}: gate (pad 4) on {by_num['4']} with another pin")
    report["suspicious"] = suspicious
    report["part_counts"] = dict(report_counts)
    board.BuildConnectivity()
    pcbnew.SaveBoard(args.out, board)

    # the scans, as reference images on their own layers (not plotted)
    if args.images:
        ppm = args.image_px_per_mm or [252.2]
        ppm = ppm * 2 if len(ppm) == 1 else ppm
        xs = [x for x, _ in outline]
        ys = [y for _, y in outline]
        box = (min(xs) - 3, min(ys) - 3, max(xs) + 3, max(ys) + 3)
        blocks = []
        for (side, path), k, layer in zip((("front", args.images[0]), ("back", args.images[1])), ppm,
                                          ("User.1", "User.2")):
            png, cx, cy = scan_png(path, k, to_board[side], box, args.image_um)
            blocks.append(image_block(png, cx, cy, args.image_um, layer))
        text = open(args.out).read().rstrip()
        assert text.endswith(")")
        open(args.out, "w").write(text[:-1] + "\n" + "\n".join(blocks) + "\n)\n")

    if args.report:
        json.dump(report, open(args.report, "w"), indent=1)
    print(json.dumps(report, indent=1))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
