#!/usr/bin/env python3
"""Stitch a grid_shoot.py run into one picture, placing tiles by machine position.

  mosaic.py DIR [--scale 4] [--rotate 180] [--overview 3000] [--out DIR/mosaic.jpg]

Each tile starts where the calibration (px_per_mm in tiles.json) says the machine put it.
Each overlap with a neighbour is then matched (phase correlation) and the positions are
solved by weighted least squares. In overlaps each pixel comes from the tile it lies deepest
inside, i.e. the photo that saw it most head-on, with a narrow soft seam. Averaging instead
would show tall parts twice, because neighbouring photos see them at different angles.

--scale N shrinks every tile by N. Memory grows with 1/N^2: at --scale 4 a 130-tile,
24 MP scan needs about 3 GB. --overview also writes a smaller copy labelled with each
tile's grid cell.
"""
import argparse, json, os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def feather(h, w):
    """Weight 1 in the middle of a tile, falling to ~0 at its edges."""
    y = np.minimum(np.arange(h), np.arange(h)[::-1]) + 1.0
    x = np.minimum(np.arange(w), np.arange(w)[::-1]) + 1.0
    return np.minimum.outer(y / y.max(), x / x.max()).astype(np.float32)


def edge_distance(h, w):
    """Pixels from each point of a tile to the tile's nearest edge."""
    y = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float32)
    x = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float32)
    return np.minimum.outer(y, x)


def phase_shift(a, b):
    """(dx, dy, quality): b shows a's content moved by (dx, dy) pixels."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    A = np.fft.fft2((a - a.mean()) * win)
    B = np.fft.fft2((b - b.mean()) * win)
    R = np.conj(A) * B
    r = np.fft.ifft2(R / (np.abs(R) + 1e-9)).real
    py, px = np.unravel_index(np.argmax(r), r.shape)
    if py > r.shape[0] // 2: py -= r.shape[0]
    if px > r.shape[1] // 2: px -= r.shape[1]
    return float(px), float(py), float(r.max() / (r.std() + 1e-9))


def refine(tiles, origins, grays, tw, th, min_quality=8.0, anchor=0.01):
    """Correct tile origins by matching each tile's overlap with its grid neighbours,
    then a weighted least-squares fit (machine positions as a weak anchor)."""
    n = len(tiles)
    index = {(t["row"], t["col"]): i for i, t in enumerate(tiles)}
    rows, rhs, wts, used, skipped = [], [], [], 0, 0
    for (r, c), i in index.items():
        for nb in ((r, c + 1), (r + 1, c)):
            j = index.get(nb)
            if j is None:
                continue
            oi, oj = origins[i], origins[j]
            x1, y1 = max(oi[0], oj[0]), max(oi[1], oj[1])
            x2, y2 = min(oi[0], oj[0]) + tw, min(oi[1], oj[1]) + th
            if x2 - x1 < 64 or y2 - y1 < 64:
                continue
            ai = (int(round(x1 - oi[0])), int(round(y1 - oi[1])))
            aj = (int(round(x1 - oj[0])), int(round(y1 - oj[1])))
            w, h = int(x2 - x1), int(y2 - y1)
            A = grays[i][ai[1]:ai[1] + h, ai[0]:ai[0] + w]
            B = grays[j][aj[1]:aj[1] + h, aj[0]:aj[0] + w]
            if A.shape != B.shape or min(A.shape) < 64:
                continue
            sx, sy, q = phase_shift(A, B)
            if q < min_quality or abs(sx) > w / 3 or abs(sy) > h / 3:
                skipped += 1
                continue
            used += 1
            d = (oj[0] - oi[0] - sx, oj[1] - oi[1] - sy)      # measured origin_j - origin_i
            row = np.zeros(n); row[j], row[i] = 1, -1
            rows.append(row); rhs.append(d); wts.append(min(q, 50) / 50)
    for i in range(n):                                    # weak pull toward machine positions
        row = np.zeros(n); row[i] = 1
        rows.append(row); rhs.append(origins[i]); wts.append(anchor)
    Aw = np.array(rows) * np.sqrt(wts)[:, None]
    bw = np.array(rhs) * np.sqrt(wts)[:, None]
    sol = np.linalg.lstsq(Aw, bw, rcond=None)[0]
    moved = np.linalg.norm(sol - np.array(origins), axis=1)
    print(f"refine: {used} overlaps matched, {skipped} too featureless/uncertain; "
          f"tiles moved by median {np.median(moved):.1f} px, max {moved.max():.1f} px")
    return [tuple(p) for p in sol]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir")
    p.add_argument("--scale", type=float, default=6)
    p.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    p.add_argument("--out")
    p.add_argument("--overview", type=int, metavar="WIDTH",
                   help="also write a WIDTH-px-wide copy labelled with each tile's grid cell")
    p.add_argument("--blend", choices=["seam", "average"], default="seam",
                   help="seam (default): each pixel from the most head-on photo; "
                        "average: soft average of overlaps (ghosts on tall parts)")
    p.add_argument("--seam-px", type=float, default=6.0,
                   help="softness of the seam between photos, in output pixels")
    p.add_argument("--no-refine", action="store_true",
                   help="place tiles by machine position only, no overlap matching")
    args = p.parse_args()

    man = json.load(open(os.path.join(args.dir, "tiles.json")))
    M = np.array(man["px_per_mm"])                     # image shift (px) per mm of travel
    x0, y0 = man["start"][:2]
    tiles = [t for t in man["tiles"] if os.path.exists(os.path.join(args.dir, t["file"]))]
    full_w, full_h = Image.open(os.path.join(args.dir, tiles[0]["file"])).size
    tw, th = round(full_w / args.scale), round(full_h / args.scale)

    # A board point at pixel p in the first tile sits at p + M@d after moving d mm,
    # so a tile taken at offset d starts at -M@d in first-tile pixel coordinates.
    origins = [tuple(-(M @ np.array([t["x"] - x0, t["y"] - y0])) / args.scale) for t in tiles]
    images = [np.asarray(Image.open(os.path.join(args.dir, t["file"])).convert("RGB").resize(
        (tw, th), Image.LANCZOS)) for t in tiles]
    if not args.no_refine:
        grays = [im.astype(np.float32).mean(axis=2) for im in images]
        origins = refine(tiles, origins, grays, tw, th)
    ox = [o[0] for o in origins]; oy = [o[1] for o in origins]
    left, top = min(ox), min(oy)
    W = int(np.ceil(max(ox) - left)) + tw + 1
    H = int(np.ceil(max(oy) - top)) + th + 1
    print(f"{len(tiles)} tiles -> {W} x {H} px at 1/{args.scale:g} "
          f"({M[0][0] / args.scale:.1f} px/mm)")

    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
    places = [(int(round(o[0] - left)), int(round(o[1] - top))) for o in origins]
    if args.blend == "average":
        wt = feather(th, tw)
        weights = lambda r, c: wt
    else:
        # Seam blending: each pixel comes from the tile it is deepest inside (furthest
        # from that tile's edges), i.e. the photo that saw it most head-on. Averaging
        # instead would show tall parts twice, because neighbours see them at an angle.
        D = edge_distance(th, tw)
        best = np.zeros((H, W), np.float32)
        for c, r in places:
            np.maximum(best[r:r + th, c:c + tw], D, out=best[r:r + th, c:c + tw])
        weights = lambda r, c: np.exp((D - best[r:r + th, c:c + tw]) / args.seam_px)
    for im, (c, r) in zip(images, places):
        wt = weights(r, c)
        acc[r:r + th, c:c + tw] += im.astype(np.float32) * wt[..., None]
        wsum[r:r + th, c:c + tw] += wt
    out = (acc / np.maximum(wsum, 1e-6)[..., None]).clip(0, 255).astype(np.uint8)
    out[wsum == 0] = 0
    img = Image.fromarray(out)
    centres = [(o[0] - left + tw / 2, o[1] - top + th / 2) for o in origins]
    if args.rotate:
        img = img.rotate(args.rotate, expand=True)          # counter-clockwise
        centres = [rotate_point(c, args.rotate, W, H) for c in centres]
    dest = args.out or os.path.join(args.dir, "mosaic.jpg")
    img.save(dest, quality=92)
    print("wrote", dest, img.size)
    json.dump({"scale": args.scale, "rotate": args.rotate, "size": img.size,
               "tiles": [{"file": t["file"], "row": t["row"], "col": t["col"],
                          "machine_xy": [t["x"], t["y"]], "centre_px": [round(c[0]), round(c[1])]}
                         for t, c in zip(tiles, centres)]},
              open(os.path.splitext(dest)[0] + ".json", "w"), indent=1)
    if args.overview:
        write_overview(img, tiles, centres, args.overview, os.path.splitext(dest)[0] + "_overview.jpg")


def rotate_point(p, angle, W, H):
    """Where pixel p of a W x H image lands after Image.rotate(angle, expand=True)."""
    x, y = p
    return {90: (y, W - x), 180: (W - x, H - y), 270: (H - y, x)}[angle]


def write_overview(img, tiles, centres, width, dest):
    """Smaller copy with each tile's grid label (r03c07 = file r03_c07.jpg) at its centre."""
    from PIL import ImageDraw, ImageFont
    k = width / img.width
    ov = img.resize((width, round(img.height * k)), Image.LANCZOS)
    d = ImageDraw.Draw(ov)
    try:
        font = ImageFont.load_default(size=max(12, width // 110))
    except TypeError:
        font = ImageFont.load_default()
    for t, (cx, cy) in zip(tiles, centres):
        label = f"r{t['row']:02d}c{t['col']:02d}"
        x, y = cx * k, cy * k
        box = d.textbbox((x, y), label, font=font, anchor="mm")
        d.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill=(0, 0, 0))
        d.text((x, y), label, font=font, fill=(255, 210, 0), anchor="mm")
    ov.save(dest, quality=90)
    print("wrote", dest, ov.size)


if __name__ == "__main__":
    main()
