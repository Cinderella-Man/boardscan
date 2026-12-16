#!/usr/bin/env python3
"""A first schematic from a KiCad board: every footprint as a symbol, placed where it sits on
the board, and every connected pin labelled with its net.

  board2sch.py BOARD.kicad_pcb OUT.kicad_sch [--region X0 Y0 X1 Y1] [--scale 4] [--paper A0]

KiCad can't draw a schematic from a board, and a board traced from photos has no schematic to
start from. This writes the plainest correct one: KiCad joins pins that carry the same net label,
so the schematic has the board's connectivity without a single wire. The symbols sit in the
same arrangement as on the board (scaled up, nudged apart where they would overlap), so the
board picture helps to read it. Tidying it into a readable diagram is still work by hand;
`--region` (board mm, as in `board2kicad.py`) cuts out one section, such as a power stage.

The symbols are drawn here, so no symbol library is needed: resistors, capacitors, inductors,
diodes and ferrite beads by their designator's letter, anything else as a box with the pins
that have a net (BGAs have hundreds of balls, nearly all of them out of sight).
Needs KiCad's Python module (pcbnew, KiCad 9) to read the board.
"""
import argparse, math, re, uuid
from collections import defaultdict

import pcbnew

MM = 1_000_000
ORIGIN_MM = (30.0, 30.0)               # board2kicad.py's offset of board mm on the sheet
GRID = 1.27                            # KiCad's connection grid in schematics
PAPERS = {"A4": (297, 210), "A3": (420, 297), "A2": (594, 420), "A1": (841, 594), "A0": (1189, 841)}
FONT = "(effects (font (size 1.27 1.27)))"
HIDE = "(effects (font (size 1.27 1.27)) (hide yes))"


def uid():
    return str(uuid.uuid4())


def q(s):
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def snap(v):
    return round(v / GRID) * GRID


# ---------------------------------------------------------------- symbols
def two_pin_symbol(name, kind):
    """A vertical two-pin symbol (pin 1 on top) in the style of KiCad's Device library."""
    if kind == "R":
        body = ('(rectangle (start -1.016 -2.54) (end 1.016 2.54) '
                '(stroke (width 0.254) (type default)) (fill (type none)))')
    elif kind == "C":
        body = ('(polyline (pts (xy -2.032 -0.762) (xy 2.032 -0.762)) (stroke (width 0.508) (type default)) (fill (type none)))\n'
                '      (polyline (pts (xy -2.032 0.762) (xy 2.032 0.762)) (stroke (width 0.508) (type default)) (fill (type none)))\n'
                '      (polyline (pts (xy 0 2.54) (xy 0 0.762)) (stroke (width 0) (type default)) (fill (type none)))\n'
                '      (polyline (pts (xy 0 -2.54) (xy 0 -0.762)) (stroke (width 0) (type default)) (fill (type none)))')
    elif kind == "L":
        body = "\n      ".join(
            f'(arc (start 0 {y + 1.27:.3f}) (mid 0.635 {y + 0.635:.3f}) (end 0 {y:.3f}) '
            '(stroke (width 0) (type default)) (fill (type none)))' for y in (1.27, 0, -1.27, -2.54))
    elif kind == "D":
        body = ('(polyline (pts (xy -1.27 1.27) (xy 1.27 1.27) (xy 0 -1.27) (xy -1.27 1.27)) '
                '(stroke (width 0.254) (type default)) (fill (type none)))\n'
                '      (polyline (pts (xy -1.27 -1.27) (xy 1.27 -1.27)) (stroke (width 0.254) (type default)) (fill (type none)))')
    else:                                                     # ferrite bead and anything else
        body = ('(rectangle (start -1.27 -2.032) (end 1.27 2.032) '
                '(stroke (width 0.254) (type default)) (fill (type outline)))')
    pins = []
    for num, y, ang in (("1", 3.81, 270), ("2", -3.81, 90)):
        pins.append(f'(pin passive line (at 0 {y} {ang}) (length 1.27) (name "~" {FONT}) (number {q(num)} {FONT}))')
    pin_lines = "\n      ".join(pins)
    return (f'(symbol {q("boardscan:" + name)} (pin_names (offset 0) (hide yes)) (exclude_from_sim no) (in_bom yes) (on_board yes)\n'
            f'    (property "Reference" {q(kind)} (at 2.54 0 90) {FONT})\n'
            f'    (property "Value" {q(name)} (at -2.54 0 90) {FONT})\n'
            f'    (property "Footprint" "" (at 0 0 0) {HIDE})\n'
            f'    (property "Datasheet" "" (at 0 0 0) {HIDE})\n'
            f'    (symbol {q(name + "_0_1")}\n      {body}\n    )\n'
            f'    (symbol {q(name + "_1_1")}\n      {pin_lines}\n    )\n  )'), \
        {"1": (0, 3.81), "2": (0, -3.81)}, (2.6, 4.0)


def box_symbol(name, numbers):
    """A box with the given pins, half on the left and half on the right, 2.54 mm apart."""
    n = len(numbers)
    left = numbers[: (n + 1) // 2]
    right = numbers[(n + 1) // 2:]
    rows = max(len(left), len(right), 1)
    h = rows * 2.54 + 2.54
    w = 10.16
    top = snap(h / 2)
    pins, where = [], {}
    for k, num in enumerate(left):
        y = top - 2.54 * (k + 1)
        pins.append(f'(pin passive line (at {-w / 2 - 2.54:.3f} {y:.3f} 0) (length 2.54) (name {q(num)} {FONT}) (number {q(num)} {FONT}))')
        where[num] = (-w / 2 - 2.54, y)
    for k, num in enumerate(right):
        y = top - 2.54 * (k + 1)
        pins.append(f'(pin passive line (at {w / 2 + 2.54:.3f} {y:.3f} 180) (length 2.54) (name {q(num)} {FONT}) (number {q(num)} {FONT}))')
        where[num] = (w / 2 + 2.54, y)
    pin_lines = "\n      ".join(pins)
    sym = (f'(symbol {q("boardscan:" + name)} (exclude_from_sim no) (in_bom yes) (on_board yes)\n'
           f'    (property "Reference" "U" (at 0 {top + 1.27:.3f} 0) {FONT})\n'
           f'    (property "Value" {q(name)} (at 0 {top - h - 1.27:.3f} 0) {FONT})\n'
           f'    (property "Footprint" "" (at 0 0 0) {HIDE})\n'
           f'    (property "Datasheet" "" (at 0 0 0) {HIDE})\n'
           f'    (symbol {q(name + "_0_1")}\n'
           f'      (rectangle (start {-w / 2:.3f} {top:.3f}) (end {w / 2:.3f} {top - h:.3f}) '
           f'(stroke (width 0.254) (type default)) (fill (type background)))\n    )\n'
           f'    (symbol {q(name + "_1_1")}\n      {pin_lines}\n    )\n  )')
    return sym, where, (w / 2 + 3, h / 2 + 1.5)


TWO_PIN_KIND = {"R": "R", "RS": "R", "C": "C", "L": "L", "D": "D", "FB": "F", "FR": "F", "F": "F"}


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("board"); p.add_argument("out")
    p.add_argument("--region", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="only footprints inside this box, in board mm")
    p.add_argument("--scale", type=float, default=None, help="sheet mm per board mm (default: fit)")
    p.add_argument("--paper", default="A0", choices=sorted(PAPERS))
    p.add_argument("--all-pins", action="store_true", help="also draw pins with no net on boxes")
    p.add_argument("--dnp", action="store_true", help="also draw empty footprints (DNP) and plain holes")
    p.add_argument("--side", choices=["front", "back", "both"], default="both",
                   help="only the parts on this side of the board")
    p.add_argument("--all-labels", action="store_true",
                   help="also label nets that reach only one pin on the sheet (a trace that goes out of sight)")
    args = p.parse_args()

    board = pcbnew.LoadBoard(args.board)
    fps = []
    for fp in board.GetFootprints():
        if not args.dnp and (fp.IsDNP() or fp.GetFPIDAsString().startswith("boardscan:Hole")):
            continue
        if args.side != "both" and (fp.GetLayer() == pcbnew.B_Cu) != (args.side == "back"):
            continue
        x, y = fp.GetPosition().x / MM - ORIGIN_MM[0], fp.GetPosition().y / MM - ORIGIN_MM[1]
        if args.region and not (args.region[0] <= x <= args.region[2] and args.region[1] <= y <= args.region[3]):
            continue
        pads = defaultdict(set)
        for pad in fp.Pads():
            pads[pad.GetNumber() or "?"].add(pad.GetNetname())
        fps.append((fp, x, y, {n: sorted(s)[0] for n, s in pads.items()}))
    if not fps:
        raise SystemExit("no footprints in the region")

    # a net that reaches only one pin on this sheet says nothing here: no label, unless asked
    reach = defaultdict(int)
    for _, _, _, pads in fps:
        for net in pads.values():                    # pins, not parts: a net can join two pins of one part
            if net:
                reach[net] += 1
    for k, (fp, x, y, pads) in enumerate(fps):
        fps[k] = (fp, x, y, {n: (v if (not v or args.all_labels or reach[v] >= 2 or "(inferred)" in v) else None)
                             for n, v in pads.items()})
    xs = [x for _, x, _, _ in fps]
    ys = [y for _, _, y, _ in fps]
    bx0, by0, bx1, by1 = min(xs), min(ys), max(xs), max(ys)
    pw, ph = PAPERS[args.paper]
    k = args.scale or min((pw - 80) / max(bx1 - bx0, 1), (ph - 80) / max(by1 - by0, 1))

    lib, instances, labels, noconn = {}, [], [], []
    occupied = []                                   # placed boxes (x0, y0, x1, y1), sheet mm

    def free(cx, cy, hw, hh):
        return all(cx + hw < a or cx - hw > c or cy + hh < b or cy - hh > d for a, b, c, d in occupied)

    for fp, x, y, pads in sorted(fps, key=lambda t: (-len(t[3]), t[1], t[2])):
        ref = fp.GetReference()
        prefix = re.match(r"[A-Z]+", ref)
        prefix = prefix.group(0) if prefix else ""
        lib_name = fp.GetFPIDAsString().split(":")[0]
        for libp, letter in (("Capacitor", "C"), ("Resistor", "R"), ("Inductor", "L"), ("Diode", "D"), ("LED", "D")):
            if lib_name.startswith(libp) and prefix not in TWO_PIN_KIND:
                prefix = letter
        nets = {n: v for n, v in pads.items()}
        if len(pads) == 2 and prefix in TWO_PIN_KIND and set(pads) == {"1", "2"}:
            kind = TWO_PIN_KIND[prefix]
            name = {"R": "R", "C": "C", "L": "L", "D": "D", "F": "FerriteBead"}[kind]
            if name not in lib:
                lib[name] = two_pin_symbol(name, kind)
            sym_name = name
        else:
            numbers = sorted((n for n, v in pads.items() if v is None or v or args.all_pins),
                             key=lambda s: (len(s), s)) or sorted(pads)[:1]
            sym_name = f"Box_{ref}"
            lib[sym_name] = box_symbol(sym_name, numbers)
        _, where, (hw, hh) = lib[sym_name]
        # place it where it sits on the board, nudged to the nearest free spot
        cx, cy = 40 + (x - bx0) * k, 40 + (y - by0) * k
        best = None
        for r in range(0, 400, 3):
            for a in range(0, 360, 30 if r else 360):
                tx = snap(cx + r * math.cos(math.radians(a)))
                ty = snap(cy + r * math.sin(math.radians(a)))
                if free(tx, ty, hw, hh):
                    best = (tx, ty)
                    break
            if best:
                break
        tx, ty = best or (snap(cx), snap(cy))
        occupied.append((tx - hw, ty - hh, tx + hw, ty + hh))
        pin_uuids = "\n    ".join(f"(pin {q(n)} (uuid {q(uid())}))" for n in where)
        value = fp.GetValue()
        instances.append(
            f'  (symbol (lib_id {q("boardscan:" + sym_name)}) (at {tx:.3f} {ty:.3f} 0) (unit 1)\n'
            f'    (exclude_from_sim no) (in_bom yes) (on_board yes) (dnp no) (uuid {q(uid())})\n'
            f'    (property "Reference" {q(ref)} (at {tx + hw + 0.5:.3f} {ty - 1.27:.3f} 0) (effects (font (size 1.27 1.27)) (justify left)))\n'
            f'    (property "Value" {q(value)} (at {tx + hw + 0.5:.3f} {ty + 1.27:.3f} 0) (effects (font (size 1.0 1.0)) (justify left)))\n'
            f'    (property "Footprint" {q(fp.GetFPIDAsString())} (at {tx:.3f} {ty:.3f} 0) {HIDE})\n'
            f'    (property "Datasheet" "" (at {tx:.3f} {ty:.3f} 0) {HIDE})\n'
            f'    {pin_uuids}\n'
            f'    (instances (project "boardscan" (path "/{SHEET}" (reference {q(ref)}) (unit 1))))\n  )')
        for num, (px, py) in where.items():
            sx, sy = tx + px, ty - py                  # symbol y is up, the sheet's is down
            net = nets.get(num, "")
            if net is None:
                continue                               # copper that leaves the sheet: neither label nor flag
            if net:
                right = px > 0 or (px == 0 and py < 0)
                labels.append(f'  (label {q(net)} (at {sx:.3f} {sy:.3f} {0 if right else 180}) '
                              f'(effects (font (size 1.0 1.0)) (justify {"left" if right else "right"} bottom)) (uuid {q(uid())}))')
            else:
                noconn.append(f'  (no_connect (at {sx:.3f} {sy:.3f}) (uuid {q(uid())}))')

    out = ["(kicad_sch", "  (version 20231120)", '  (generator "boardscan")', '  (generator_version "9.0")',
           f"  (uuid {q(SHEET)})", f"  (paper {q(args.paper)})",
           '  (title_block (title "Traced from photos") (comment 1 "Generated by boardscan board2sch.py from a board '
           'traced from scans; outer-layer connectivity only"))',
           "  (lib_symbols"]
    out += ["  " + v[0] for v in lib.values()]
    out.append("  )")
    out += instances + labels + noconn
    out.append('  (sheet_instances (path "/" (page "1")))')
    out.append(")")
    with open(args.out, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"{len(instances)} symbols, {len(labels)} net labels, {len(noconn)} unconnected pins -> {args.out}")


SHEET = str(uuid.uuid4())

if __name__ == "__main__":
    main()
