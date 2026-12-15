#!/usr/bin/env python3
"""Turn the stitched scan of one side of a board into a KiCad board file to work on.

  scan2kicad.py MOSAIC_JPG OUT.kicad_pcb [--side front|back] [--um-per-px 4.011 | --fingers]
                [--underlay-um 40] [--ocr] [--review REVIEW_JPG]

What goes into the board:
- the board outline on Edge.Cuts, where the board ends and the bare bed begins;
- round holes (mounting holes) as circles on Edge.Cuts;
- the scan itself at true size, as a reference image (KiCad 7 and later) on a layer of its
  own called Scan (User.1), mirrored for the back side, so it can be traced over;
- with --ocr, every reference designator (C162, L4, Q564 ...) that RapidOCR can read in the
  silkscreen, as text on F.Fab (B.Fab for the back), where it is printed.
A JSON file next to the board keeps everything found, in board millimetres.

The board file is written directly as s-expressions, so KiCad isn't needed to run this. It
is a first step toward tracing a board, not a schematic: a scan shows only the two outer
layers, and the connections inside a multilayer board can't be photographed.

Scale. The mosaic's micrometres per pixel come from --um-per-px (the calibration's value is
the default), or with --fingers from the PCIe card-edge fingers, which are exactly 1.00 mm
apart. Either way the result is printed, so the two can be compared.

Squareness. Run square.py on the mosaic first: the outline, the board size and the
underlay all assume the board's edges run along the picture's axes, and this warns if not.

Sides. A back-side scan is a photograph of the underside, so it is mirrored left to right to
put every feature where it is when the board is seen from the top, as KiCad shows it. Front
and back come out as separate boards for now; putting both into one needs the two scans
registered to each other first.
"""
import argparse, base64, io, json, math, os, sys, uuid

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from background import bed_like, board_angle, card_mask, load_reduced  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
CALIB_UM_PER_PX = 1000 / 249.333      # calibration of the sample setup: 249.33 px per mm
ORIGIN_MM = (30.0, 30.0)              # where the board's top-left corner goes on the sheet
KICAD_DEFAULT_PPI = 300               # KiCad's size for an image without resolution metadata


# ---------------------------------------------------------------- scale from the fingers
def finger_pitch_px(rgb, nominal_px):
    """Pitch of the PCIe card-edge fingers in pixels of `rgb`, from the strongest period near
    1 mm (`nominal_px`) along the long gold band. None if no horizontal band is found."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a, b = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    gold = ((b > 22) & (L > 35) & (a > -15) & (a < 35)).astype(np.uint8)
    k = max(3, int(nominal_px * 0.6) | 1)
    band = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(band, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if w > 40 * nominal_px and w > 4 * h and (best is None or w > st[best][2]):
            best = i
    if best is None:
        return None
    x, y, w, h, _ = st[best]
    rows = L[y + h // 4: y + 3 * h // 4, x: x + w]
    prof = rows.mean(axis=0)
    prof = prof - cv2.blur(prof[None], (int(nominal_px * 3) | 1, 1))[0]
    prof = prof * np.hanning(len(prof))
    n_fft = 1 << int(math.ceil(math.log2(len(prof) * 8)))
    spec = np.abs(np.fft.rfft(prof, n_fft))
    freqs = np.fft.rfftfreq(n_fft)                         # cycles per pixel
    sel = (freqs > 1 / (nominal_px * 1.25)) & (freqs < 1 / (nominal_px * 0.8))
    i = np.flatnonzero(sel)[np.argmax(spec[sel])]
    a_, b_, c_ = spec[i - 1], spec[i], spec[i + 1]           # parabola through the peak
    shift = 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) if (a_ - 2 * b_ + c_) else 0.0
    f = freqs[i] + shift * (freqs[1] - freqs[0])
    return 1 / f, (x, y, w, h)


# ---------------------------------------------------------------- outline and holes
def outline_and_holes(small, mm_per_px):
    """Board outline (list of (x, y) px) and round holes ((cx, cy, r) px) in `small`."""
    card = card_mask(small)
    cs, _ = cv2.findContours(card, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    outline = cv2.approxPolyDP(c, 0.12 / mm_per_px, True)[:, 0, :].astype(float)

    # Holes show the bed through the board: bed-like spots inside the card that are round.
    inside = cv2.erode(card, np.ones((5, 5), np.uint8))
    spots = (bed_like(small) & inside).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(spots, 8)
    holes = []
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        r = math.sqrt(area / math.pi)
        if not (0.6 / mm_per_px <= r <= 3.5 / mm_per_px):  # 1.2 to 7 mm across
            continue
        cs_, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_NONE)
        per = cv2.arcLength(cs_[0], True)
        if per and 4 * math.pi * area / per ** 2 > 0.75:   # round, not a label or a slot
            (cx, cy), rr = cv2.minEnclosingCircle(cs_[0])
            holes.append((cx, cy, (r + rr) / 2))
    return outline, holes, card


# ---------------------------------------------------------------- reference designators
# Designator prefixes, longest first so "RS10" isn't taken as R + "S10".
PREFIXES = sorted("C R L Q U D J M Y T F FB FR RS PS TP SW CN LED X P S K B".split(),
                  key=len, reverse=True)


def designator(raw):
    """An OCR reading -> a reference designator, or None. A known prefix, then a number:
    'RSI1' -> 'RS11' (in the number only O->0 and I, L->1, and only if it already has a real
    digit), a trailing letter is dropped ('RS8L' -> 'RS8': it is usually a neighbouring
    outline), and a number may not start with 0. Wider swaps (S->5, B->8, G->6) turned
    printed words into false designators on the sample card, so they are left out."""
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


def silkscreen(gray, box, min_light=160):
    """True if the text in `box` is silkscreen: light print on dark mask, and bright. Part
    markings are dark on light, or a dimmer grey laser marking on a black package."""
    x0, y0 = np.floor(box.min(axis=0)).astype(int)
    x1, y1 = np.ceil(box.max(axis=0)).astype(int)
    roi = gray[max(y0, 0): y1, max(x0, 0): x1]
    if roi.size < 30:
        return False
    t, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    light = roi > t
    return light.mean() < 0.5 and roi[light].mean() >= min_light


def find_designators(rgb, px_mm, tile=2000, overlap=300, min_score=0.6):
    """Reference designators in the silkscreen: [(text, score, cx, cy, angle_deg, height_px)]
    in pixels of `rgb`, read with RapidOCR (PaddleOCR's PP-OCR detector and recogniser).
    Each tile is read as it is and turned 90 degrees, so labels printed across are read
    upright too; RapidOCR itself turns upside-down text. On the back of the sample card this
    read 132 designators, 110 of them right (Tesseract: 82, 59 right)."""
    import logging
    logging.disable(logging.WARNING)                     # RapidOCR logs every model load
    from rapidocr import RapidOCR
    engine = RapidOCR()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    hits = []
    for y0 in range(0, max(H - overlap, 1), tile - overlap):
        for x0 in range(0, max(W - overlap, 1), tile - overlap):
            t = rgb[y0: y0 + tile, x0: x0 + tile]
            tw = t.shape[1]
            for rot in (0, 1):
                r = engine(np.ascontiguousarray(np.rot90(t, rot)[:, :, ::-1]))   # BGR
                for box, txt, score in zip(r.boxes if r.boxes is not None else [],
                                           r.txts or [], r.scores or []):
                    b = np.array(box, float)
                    if rot:                              # back into the unturned tile
                        b = np.stack([tw - 1 - b[:, 1], b[:, 0]], axis=1)
                    b += [x0, y0]
                    d = designator(txt)
                    if d and score >= min_score and silkscreen(gray, b):
                        w, h = np.ptp(b[:, 0]), np.ptp(b[:, 1])
                        hits.append((d, float(score) * 100, float(b[:, 0].mean()),
                                     float(b[:, 1].mean()), 90 if h > w else 0, min(w, h)))
    # Overlapping tiles and the two turns read the same print twice: keep one reading per
    # spot, a full one over a fragment ("C3121" over "C3"), then the most confident.
    hits.sort(key=lambda t: (-min(len(t[0]), 4), -t[1]))
    kept = []
    for h in hits:
        if all(math.hypot(h[2] - k[2], h[3] - k[3]) > 0.8 * px_mm for k in kept):
            kept.append(h)
    return kept


# ---------------------------------------------------------------- KiCad file
LAYERS = """  (layers
    (0 "F.Cu" signal) (31 "B.Cu" signal)
    (32 "B.Adhes" user "B.Adhesive") (33 "F.Adhes" user "F.Adhesive")
    (34 "B.Paste" user) (35 "F.Paste" user)
    (36 "B.SilkS" user "B.Silkscreen") (37 "F.SilkS" user "F.Silkscreen")
    (38 "B.Mask" user) (39 "F.Mask" user)
    (40 "Dwgs.User" user "User.Drawings") (41 "Cmts.User" user "User.Comments")
    (42 "Eco1.User" user "User.Eco1") (43 "Eco2.User" user "User.Eco2")
    (44 "Edge.Cuts" user) (45 "Margin" user)
    (46 "B.CrtYd" user "B.Courtyard") (47 "F.CrtYd" user "F.Courtyard")
    (48 "B.Fab" user) (49 "F.Fab" user)
    (50 "User.1" user "Scan")
  )"""


def uid():
    return str(uuid.uuid4())


def write_board(path, outline, holes, texts, image, side):
    """outline [(x, y)], holes [(cx, cy, r)], texts [(text, x, y, angle, size)] in board mm;
    image (png_bytes, cx, cy, scale) or None."""
    fab = "F.Fab" if side == "front" else "B.Fab"
    mirror = "" if side == "front" else " (justify mirror)"
    out = ['(kicad_pcb (version 20240108) (generator "boardscan")',
           "  (general (thickness 1.6))", '  (paper "A4")', LAYERS,
           "  (setup (pad_to_mask_clearance 0))", '  (net 0 "")']
    if image:
        png, cx, cy, scale = image
        b64 = base64.b64encode(png).decode()
        lines = "\n".join("      " + b64[i: i + 76] for i in range(0, len(b64), 76))
        # The scan gets a layer of its own ("Scan"), so it can be shown, hidden or faded
        # without hiding the designators.
        out.append(f'  (image (at {cx:.4f} {cy:.4f}) (scale {scale:.6f}) (layer "User.1") '
                   f'(uuid "{uid()}")\n    (data\n{lines}\n    )\n  )')
    pts = " ".join(f"(xy {x:.4f} {y:.4f})" for x, y in outline)
    out.append(f'  (gr_poly (pts {pts}) (stroke (width 0.1) (type solid)) (fill none) '
               f'(layer "Edge.Cuts") (uuid "{uid()}"))')
    for cx, cy, r in holes:
        out.append(f'  (gr_circle (center {cx:.4f} {cy:.4f}) (end {cx + r:.4f} {cy:.4f}) '
                   f'(stroke (width 0.05) (type solid)) (fill none) (layer "Edge.Cuts") '
                   f'(uuid "{uid()}"))')
    for text, x, y, ang, size in texts:
        out.append(f'  (gr_text "{text}" (at {x:.4f} {y:.4f} {ang:g}) (layer "{fab}") '
                   f'(uuid "{uid()}") (effects (font (size {size:.2f} {size:.2f}) '
                   f'(thickness {size * 0.15:.3f})){mirror}))')
    out.append(")")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mosaic")
    p.add_argument("out")
    p.add_argument("--side", choices=["front", "back"], default="front")
    p.add_argument("--um-per-px", type=float, default=CALIB_UM_PER_PX,
                   help=f"scale of the full-size mosaic (default {CALIB_UM_PER_PX:.3f}, the calibration)")
    p.add_argument("--fingers", action="store_true",
                   help="measure the scale from the PCIe fingers' 1.00 mm pitch instead")
    p.add_argument("--size-mm", type=float, nargs=2, metavar=("W", "H"),
                   help="the board's real width and height (e.g. from grid_shoot.py find, or "
                        "111.15 mm for a full-height PCIe card): scales each axis to fit")
    p.add_argument("--underlay-um", type=float, default=40,
                   help="resolution of the embedded scan, µm per pixel (default 40; 0 = none)")
    p.add_argument("--ocr", action="store_true",
                   help="read reference designators (needs: pip install rapidocr onnxruntime)")
    p.add_argument("--review", help="write a picture of what was found")
    args = p.parse_args()

    # Work at about 32 µm/px for the outline and 16 µm/px for reading text, whatever the
    # mosaic's own scale (a full-size openflexure stitch, or mosaic.py's at --scale 4).
    um = args.um_per_px
    small, f8 = load_reduced(args.mosaic, max(1, round(32 / um)))
    fp = finger_pitch_px(small, 1000 / (um * f8))
    if fp:
        um_fingers = 1000 / (fp[0] * f8)
        print(f"PCIe fingers: pitch {fp[0] * f8:.1f} px of the mosaic -> {um_fingers:.4f} µm/px "
              f"({um_fingers / args.um_per_px - 1:+.2%} against --um-per-px)")
        if args.fingers:
            um = um_fingers
    elif args.fingers:
        sys.exit("--fingers: no PCIe finger band found; give --um-per-px instead.")
    mm_small = um * f8 / 1000                               # mm per pixel of `small`

    outline, holes, card = outline_and_holes(small, mm_small)
    H, W = card.shape
    tilt = board_angle(small)
    if abs(tilt) > 0.2:
        print(f"WARNING: the board is tilted {tilt:+.2f} degrees. Run square.py on the mosaic "
              "first, or the outline and the board size come out skewed.")
    xs, ys = outline[:, 0], outline[:, 1]
    x_lo, x_hi, y_lo, y_hi = xs.min(), xs.max(), ys.min(), ys.max()
    back = args.side == "back"
    print(f"board {(x_hi - x_lo) * mm_small:.1f} x {(y_hi - y_lo) * mm_small:.1f} mm at "
          f"{um:.4f} µm/px, outline {len(outline)} corners, {len(holes)} round holes")
    # mm per pixel of `small`, per axis. A stitched mosaic can be stretched differently along
    # its two axes, so a known board size can set each one.
    mm_x = mm_y = mm_small
    if args.size_mm:
        mm_x = args.size_mm[0] / (x_hi - x_lo)
        mm_y = args.size_mm[1] / (y_hi - y_lo)
        print(f"fitted to {args.size_mm[0]:g} x {args.size_mm[1]:g} mm: the mosaic's scale is "
              f"{mm_x / f8 * 1000:.4f} µm/px across and {mm_y / f8 * 1000:.4f} µm/px down "
              f"({mm_y / mm_x - 1:+.2%} stretch down against across)")
    mm_mean = (mm_x + mm_y) / 2

    def to_mm(x, y):                                        # pixels of `small`
        bx = (x_hi - x) if back else (x - x_lo)             # the back is mirrored
        return ORIGIN_MM[0] + bx * mm_x, ORIGIN_MM[1] + (y - y_lo) * mm_y

    outline_mm = [to_mm(x, y) for x, y in outline]
    if back:
        outline_mm.reverse()
    holes_mm = [(*to_mm(cx, cy), r * mm_mean) for cx, cy, r in holes]
    w_mm, h_mm = (x_hi - x_lo) * mm_x, (y_hi - y_lo) * mm_y

    texts, words = [], []
    if args.ocr:
        mid, f4 = load_reduced(args.mosaic, max(1, round(16 / um)))   # about 16 µm per pixel
        k = f8 / f4                                         # `mid` pixels per `small` pixel
        found = find_designators(mid, k / mm_mean)
        for text, conf, x, y, ang, hpx in found:
            sx, sy = x / k, y / k                           # in `small` pixels
            if not (0 <= sy < H and 0 <= sx < W and card[int(sy), int(sx)]):
                continue                                    # keep only what lies on the board
            mx, my = to_mm(sx, sy)
            a = (-ang) % 360 if back else ang                # mirrored text turns the other way
            size = max(0.4, min(2.0, hpx / k * mm_mean * 0.9))
            texts.append((text, mx, my, a, size))
            words.append({"text": text, "conf": conf, "x_mm": round(mx, 3), "y_mm": round(my, 3),
                          "angle": a, "mosaic_px": [round(x * f4), round(y * f4)],
                          "_small": [sx, sy]})
        print(f"{len(texts)} reference designators read")

    image = None
    if args.underlay_um:
        pad = 2.0 / mm_small
        x0, x1 = int(max(0, x_lo - pad)), int(min(W, x_hi + pad))
        y0, y1 = int(max(0, y_lo - pad)), int(min(H, y_hi + pad))
        crop = small[y0:y1, x0:x1]
        res = args.underlay_um / 1000                       # mm per underlay pixel, both axes
        under = cv2.resize(crop, (round(crop.shape[1] * mm_x / res), round(crop.shape[0] * mm_y / res)),
                           interpolation=cv2.INTER_AREA)
        if back:
            under = under[:, ::-1]
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(under)).save(buf, "PNG", optimize=True)
        # KiCad places an image by its centre and sizes it at 300 PPI unless told otherwise
        cx, cy = to_mm((x0 + x1) / 2, (y0 + y1) / 2)
        scale = (args.underlay_um / 1000) / (25.4 / KICAD_DEFAULT_PPI)
        image = (buf.getvalue(), cx, cy, scale)
        print(f"underlay {under.shape[1]} x {under.shape[0]} px at {args.underlay_um:g} µm, "
              f"{len(image[0]) / 1e6:.1f} MB")

    write_board(args.out, outline_mm, holes_mm, texts, image, args.side)
    review_pts = [w.pop("_small") for w in words]           # for the review picture only
    json.dump({"mosaic": os.path.abspath(args.mosaic), "side": args.side, "um_per_px": um,
               "tilt_deg": round(tilt, 3),
               "um_per_px_fingers": round(um_fingers, 4) if fp else None,
               "board_mm": [round(w_mm, 3), round(h_mm, 3)],
               "outline_mm": [[round(x, 3), round(y, 3)] for x, y in outline_mm],
               "holes_mm": [[round(x, 3), round(y, 3), round(2 * r, 3)] for x, y, r in holes_mm],
               "designators": words}, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)
    print(f"-> {args.out}")

    if args.review:
        rv = small.copy()
        cv2.polylines(rv, [outline.astype(np.int32)], True, (0, 255, 0), 3)
        for cx, cy, r in holes:
            cv2.circle(rv, (int(cx), int(cy)), int(r), (0, 255, 255), 3)
        for w, (x, y) in zip(words, review_pts):
            cv2.putText(rv, w["text"], (int(x) - 20, int(y) + 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 0, 255), 2, cv2.LINE_AA)
        Image.fromarray(rv).save(args.review, quality=88)


if __name__ == "__main__":
    main()
