#!/usr/bin/env python3
"""KiCad footprints for the parts find_parts.py measures: which library footprint fits a
measured part, in which orientation, and where exactly, judged against the solder in the scan.

  footprints.py LIB:NAME            print a footprint's pads, as this module sees them
  footprints.py --package 0603 R    print the footprint chosen for a package

Footprints come from the KiCad library installed with KiCad (KICAD_FOOTPRINTS, default
/usr/share/kicad/footprints), read with KiCad's own pcbnew module, so a footprint here is
exactly what KiCad will place.

Conventions, the same as find_parts.py's output: millimetres, x right, y down, as the side's
image is displayed; an angle turns counter-clockwise as displayed (KiCad's own sense), and 0
is the footprint as drawn in the library. A back-side scan is treated as a top view of the
back: the footprint is not mirrored here (the board builder mirrors it when it puts the part
on B.Cu).

How a package becomes a footprint:
- two-terminal chip parts (0402 ... 2512) by measured length and width, R, C or L by what the
  part looks like or by its designator's prefix (Resistor_SMD, Capacitor_SMD, Inductor_SMD);
- the packages of the sample card by name (PACKAGES below): each was checked by placing it
  over the scan and counting how much of its copper lands on solder (fit());
- anything else: None, and the board builder makes a generic footprint from the measured pads.
"""
import math, os, sys
from functools import lru_cache

import numpy as np

LIB = os.environ.get("KICAD_FOOTPRINTS", "/usr/share/kicad/footprints")

# chip sizes, body length x width in mm (EIA codes)
CHIP = {"0402": (1.0, 0.5), "0603": (1.6, 0.8), "0805": (2.0, 1.25), "1206": (3.2, 1.6),
        "1210": (3.2, 2.5), "2010": (5.0, 2.5), "2512": (6.3, 3.2)}
CHIP_METRIC = {"0402": "1005", "0603": "1608", "0805": "2012", "1206": "3216", "1210": "3225",
               "2010": "5025", "2512": "6332"}

# named packages of the sample card -> KiCad footprint (None: no library footprint; the board
# builder makes one from the measured pads). Checked with fit() against the scan.
PACKAGES = {
    "PDFN-8 5x6": "Package_SO:PowerPAK_SO-8_Single",
    "CP D8 P3.5": "Capacitor_THT:CP_Radial_D8.0mm_P3.50mm",
    "choke 10x7": None,
    "QFN-40 5x5 P0.4": "Package_DFN_QFN:QFN-40-1EP_5x5mm_P0.4mm_EP3.6x3.6mm",
    # the sample card's SOT-23 land has its two rows 2.4 mm apart, as KiCad's SOT-23W (plain
    # SOT-23: 1.9 mm); on 18 of 20 fitted SOT-23s its pads cover more solder (0.67 vs 0.53)
    "SOT-23": "Package_TO_SOT_SMD:SOT-23W",
    "SOT-23-5": "Package_TO_SOT_SMD:SOT-23-5",
    "SOT-23-6": "Package_TO_SOT_SMD:SOT-23-6",
    "SOT-363": "Package_TO_SOT_SMD:SOT-363_SC-70-6",
    "SOT-223": "Package_TO_SOT_SMD:SOT-223-3_TabPin2",
    "TO-252-2": "Package_TO_SOT_SMD:TO-252-2",
    "SOIC-8": "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
    "SOIC-8-EP": "Package_SO:SOIC-8-1EP_3.9x4.9mm_P1.27mm_EP2.29x3mm",
    "TSSOP-8": "Package_SO:TSSOP-8_4.4x3mm_P0.65mm",
    "DFN-8 3x3": "Package_DFN_QFN:DFN-8-1EP_3x3mm_P0.65mm_EP1.55x2.4mm",
    "QFN-20 3x3": "Package_DFN_QFN:QFN-20-1EP_3x3mm_P0.4mm_EP1.65x1.65mm",
    "QFN-16 3x3": "Package_DFN_QFN:QFN-16-1EP_3x3mm_P0.5mm_EP1.75x1.75mm",
    "tantalum 7343": "Capacitor_Tantalum_SMD:CP_EIA-7343-31_Kemet-D",
    "crystal 3225": "Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm",
    "crystal 5032": "Crystal:Crystal_SMD_5032-4Pin_5.0x3.2mm",
    "TO-252-3": "Package_TO_SOT_SMD:TO-252-3_TabPin2",
    "DFN-10 3x3": "Package_DFN_QFN:DFN-10-1EP_3x3mm_P0.5mm_EP1.55x2.48mm",
    "DFN-6 2x2 P0.65": "Package_DFN_QFN:DFN-6-1EP_2x2mm_P0.65mm_EP1x1.6mm",
    "DFN-8 3x3 P0.5": "Package_DFN_QFN:DFN-8-1EP_3x3mm_P0.5mm_EP1.65x2.38mm",
    "DFN-8 3x3 P0.65": "Package_DFN_QFN:DFN-8-1EP_3x3mm_P0.65mm_EP1.55x2.4mm",
    "QFN-16 4x4 P0.65": "Package_DFN_QFN:QFN-16-1EP_4x4mm_P0.65mm_EP2.15x2.15mm",
    "QFN-20 3x3 P0.4": "Package_DFN_QFN:QFN-20-1EP_3x3mm_P0.4mm_EP1.65x1.65mm",
    "Mini-Fit Jr 2x03 horizontal": "Connector_Molex:Molex_Mini-Fit_Jr_5569-06A1_2x03_P4.20mm_Horizontal",
    "JST PH 1x04 vertical": "Connector_JST:JST_PH_B4B-PH-K_1x04_P2.00mm_Vertical",
    "crystal 5032 4-pad": "Crystal:Crystal_SMD_5032-4Pin_5.0x3.2mm",
    "crystal 5032 on a 7050 land": "Crystal:Crystal_SMD_7050-4Pin_7.0x5.0mm",
    "inductor 5x5": None,
    "PowerPAK 1212-8": "Package_SO:Vishay_PowerPAK_1212-8_Single",
    "inductor 7x7": "Inductor_SMD:L_7.3x7.3_H3.5",
    "SOD-123": "Diode_SMD:D_SOD-123",
    "SOD-323": "Diode_SMD:D_SOD-323",
    "SMA": "Diode_SMD:D_SMA",
    "BGA-170 GDDR5": None,
    "GPU BGA": None,
    "PCIe x16 edge": "Connector_PCBEdge:BUS_PCIexpress_x16",
}


def exists(fp_id):
    lib, name = fp_id.split(":")
    return os.path.exists(os.path.join(LIB, lib + ".pretty", name + ".kicad_mod"))


def chip_footprint(code, kind):
    """'0603', 'R' -> 'Resistor_SMD:R_0603_1608Metric'. Where the library has no footprint of
    that kind in that size (KiCad 9 has no C_2010), the resistor one: the land is the same."""
    lib, pre = {"R": ("Resistor_SMD", "R"), "C": ("Capacitor_SMD", "C"), "L": ("Inductor_SMD", "L"),
                "D": ("Diode_SMD", "D"), "F": ("Fuse", "Fuse")}.get(kind, ("Resistor_SMD", "R"))
    fp = f"{lib}:{pre}_{code}_{CHIP_METRIC[code]}Metric"
    return fp if exists(fp) else f"Resistor_SMD:R_{code}_{CHIP_METRIC[code]}Metric"


def chip_code(length_mm, width_mm, with_solder=True):
    """The chip size whose body fits a measured part best. Measured over the solder the part
    looks about 0.25 mm longer than its body (the fillets), and about as wide."""
    if with_solder:
        length_mm -= 0.25
    best, err = None, 1e9
    for code, (l, w) in CHIP.items():
        e = abs(math.log(max(length_mm, 0.1) / l)) + 0.7 * abs(math.log(max(width_mm, 0.1) / w))
        if e < err:
            best, err = code, e
    return best, err


def chip_code_measured(length_mm, width_mm):
    """The chip size of a part measured on the scan: its box over the end caps and the solder
    at its ends, or over the two pads of an empty footprint. The solder makes a part look
    longer than its body by a few tenths of a millimetre, more for bigger parts, so the
    thresholds come from where the measurements cluster on the sample card (checked by eye on
    a millimetre grid): about 1.25 x 0.55 mm is an 0402 (1.0 x 0.5), 2.5 x 0.95 an 0603
    (1.6 x 0.8), 2.5 x 1.4 an 0805 (2.0 x 1.25), 3.3 x 1.8 a 1206 (3.2 x 1.6). Empty
    footprints measure about the same as fitted parts of their size."""
    L, W = length_mm, width_mm
    if L < 1.9:
        return "0402"
    if L < 2.95:
        return "0603" if W < 1.2 else "0805"
    if W < 2.2:
        return "1206"
    if W < 2.9:
        return "1210" if L < 4.0 else "2010"
    return "2512"


@lru_cache(maxsize=None)
def pads(fp_id):
    """The copper pads of a library footprint: [(number, x, y, w, h, shape)] in mm, the
    footprint as drawn (angle 0). Paste-only and unnumbered sub-pads are left out, so an
    exposed pad drawn as many pieces counts once (its numbered pad)."""
    import pcbnew
    lib, name = fp_id.split(":")
    fp = pcbnew.FootprintLoad(os.path.join(LIB, lib + ".pretty"), name)
    if fp is None:
        raise KeyError(fp_id)
    out = []
    for p in fp.Pads():
        if not p.GetNumber() or not (p.IsOnLayer(pcbnew.F_Cu) or p.IsOnLayer(pcbnew.B_Cu)):
            continue
        a = round(p.GetOrientationDegrees()) % 180
        w, h = pcbnew.ToMM(p.GetSize().x), pcbnew.ToMM(p.GetSize().y)
        if a == 90:
            w, h = h, w
        shape = {0: "circle", 1: "rect", 2: "oval", 3: "trapezoid", 4: "roundrect"}.get(p.GetShape(), "rect")
        out.append((p.GetNumber(), pcbnew.ToMM(p.GetPosition().x), pcbnew.ToMM(p.GetPosition().y), w, h, shape))
    return tuple(out)


def placed_pads(fp_id, x, y, angle_deg):
    """A footprint's pads at (x, y) turned by angle_deg (CCW as displayed): [(num, x, y, w, h)]."""
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    out = []
    for num, px, py, w, h, shape in pads(fp_id):
        qx, qy = px * c + py * s, -px * s + py * c
        if round(angle_deg) % 180 == 90:
            w, h = h, w
        out.append((num, x + qx, y + qy, w, h))
    return out


def centre_of(fp_id):
    """The middle of a footprint's pads (a THT capacitor's origin is pad 1, not its middle)."""
    P = pads(fp_id)
    xs = [p[1] - p[3] / 2 for p in P] + [p[1] + p[3] / 2 for p in P]
    ys = [p[2] - p[4] / 2 for p in P] + [p[2] + p[4] / 2 for p in P]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def render(fp_id, angle_deg, px_mm, shrink=0.85):
    """A footprint's pads as a mask (uint8), centred on the pads' middle; pads drawn at
    `shrink` of their size, since solder covers the middle of a pad more surely than its edge."""
    import cv2
    P = placed_pads(fp_id, 0, 0, angle_deg)
    cx, cy = centre_of(fp_id)
    t = math.radians(angle_deg)
    ccx, ccy = cx * math.cos(t) + cy * math.sin(t), -cx * math.sin(t) + cy * math.cos(t)
    ext = max(max(abs(p[1] - ccx) + p[3] / 2, abs(p[2] - ccy) + p[4] / 2) for p in P)
    R = int(math.ceil(ext * px_mm)) + 2
    m = np.zeros((2 * R + 1, 2 * R + 1), np.uint8)
    for num, px, py, w, h in P:
        x0 = R + (px - ccx - shrink * w / 2) * px_mm
        y0 = R + (py - ccy - shrink * h / 2) * px_mm
        cv2.rectangle(m, (int(round(x0)), int(round(y0))),
                      (int(round(x0 + shrink * w * px_mm)), int(round(y0 + shrink * h * px_mm))), 1, -1)
    return m, (ccx, ccy)


def fit(metal, fp_id, x_px, y_px, angle_deg, px_mm, reach_mm=0.6):
    """Slide a footprint's pads over the solder mask `metal` near (x_px, y_px) and find where
    most of its copper lands on solder. Returns (score, x_px, y_px) for the footprint's pad
    middle: score is the share of pad area on solder (1.0: every pad soldered), less the share
    of the surroundings that is solder too (so a footprint can't win by sitting on a big
    blob)."""
    import cv2
    m, _ = render(fp_id, angle_deg, px_mm)
    R = m.shape[0] // 2
    reach = int(reach_mm * px_mm)
    X0, Y0 = int(x_px) - R - reach, int(y_px) - R - reach
    if X0 < 0 or Y0 < 0 or X0 + m.shape[1] + 2 * reach > metal.shape[1] or Y0 + m.shape[0] + 2 * reach > metal.shape[0]:
        return 0.0, x_px, y_px
    win = metal[Y0:Y0 + m.shape[0] + 2 * reach, X0:X0 + m.shape[1] + 2 * reach].astype(np.float32)
    k = m.astype(np.float32)
    on = cv2.matchTemplate(win, k, cv2.TM_CCORR) / k.sum()
    # the ring just outside the pads should not be solder
    grown = cv2.dilate(m, np.ones((int(0.25 * px_mm) | 1,) * 2, np.uint8)).astype(np.float32) - k
    off = cv2.matchTemplate(win, grown, cv2.TM_CCORR) / max(grown.sum(), 1)
    score = on - 0.5 * off
    yy, xx = np.unravel_index(score.argmax(), score.shape)
    return float(score[yy, xx]), X0 + xx + R, Y0 + yy + R


def best_angle(fp_id, pads_mm, pin1=None, angles=(0, 90, 180, 270)):
    """The angle at which the footprint's pads best cover measured pads [(x, y, w, h)] (mm,
    absolute): each measured pad's middle should fall on a footprint pad. With pin1 given,
    a tie is broken by putting pad 1 there. Returns (angle, share of measured pads covered)."""
    if not pads_mm:
        return None, 0.0
    cx = np.mean([p[0] for p in pads_mm])
    cy = np.mean([p[1] for p in pads_mm])
    best = (None, -1.0, 1e9)
    for a in angles:
        fcx, fcy = centre_of(fp_id)
        t = math.radians(a)
        ox, oy = fcx * math.cos(t) + fcy * math.sin(t), -fcx * math.sin(t) + fcy * math.cos(t)
        P = placed_pads(fp_id, cx - ox, cy - oy, a)
        hit = 0
        for mx, my, mw, mh in pads_mm:
            if any(abs(mx - px) <= pw / 2 + 0.15 and abs(my - py) <= ph / 2 + 0.15 for _, px, py, pw, ph in P):
                hit += 1
        share = hit / len(pads_mm)
        d1 = 0.0
        if pin1 is not None:
            p1 = [p for p in P if p[0] == "1"]
            d1 = math.hypot(p1[0][1] - pin1[0], p1[0][2] - pin1[1]) if p1 else 0.0
        if share > best[1] + 1e-6 or (abs(share - best[1]) < 1e-6 and d1 < best[2]):
            best = (a, share, d1)
    return best[0], best[1]


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--package":
        code, kind = sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "R")
        print(chip_footprint(code, kind) if code in CHIP else PACKAGES.get(code))
        return
    for p in pads(sys.argv[1]):
        print(p)


if __name__ == "__main__":
    main()
