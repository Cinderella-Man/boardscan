#!/usr/bin/env python3
"""Measure how far the camera is from looking straight down, and which way to tilt it.

  level.py                       live, at the current position: about a minute
  level.py --scan SCAN_DIR       from a focus-stacked scan already on disk

If the camera is tilted, the plane that is in focus is tilted against the board, so one side
of every photo is in focus at a different height than the other. At 1:1 a tilt of 1 degree
shifts focus by about 0.4 mm across the frame, which is as much as f/8 keeps sharp.

Live mode first sweeps Z in live view to find where the board is sharpest, and makes two
2 mm moves to see which way X and Y run in the image. Then it takes 10 photos 0.4 mm apart
around the sharpest height. For every 0.8 mm patch of the frame, the photo in
which that patch is sharpest gives its focus height. A plane through those heights is tilted
as much as the camera is. Tall parts don't fit the plane and are dropped. Directions are
reported along the machine axes, so "towards X-" means the way the camera moves when you
jog X-. The camera is left at the height where the board is in focus.

Z goes at most --below mm (default 2) under the height it starts at. Start over a busy part
of the board, roughly in focus. Tilting the camera changes the calibration, so run
grid_shoot.py calibrate once the camera is level.

--scan does the same for every position of a stacked scan, and also reports how the board
height changes across the scan (bed tilt, board warp).
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool

import numpy as np
from PIL import Image

QUARTER = 4        # sharpness is measured at quarter resolution
BLOCK = 50         # in 50 px blocks there, 200 px at full size (0.8 mm at 1:1)


def laplace_energy(a):
    lap = 4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return np.pad(lap ** 2, 1)


def sharpness_blocks(path):
    """Mean squared Laplacian per block of a photo: high where the photo is in focus."""
    im = Image.open(path)
    w, h = im.width // QUARTER, im.height // QUARTER
    im.draft("L", (w, h))
    a = np.asarray(im.convert("L").resize((w, h)), np.float32)
    e = laplace_energy(a)
    by, bx = h // BLOCK, w // BLOCK
    return e[:by * BLOCK, :bx * BLOCK].reshape(by, BLOCK, bx, BLOCK).mean((1, 3))


def peak(values, positions):
    """Position of the maximum, refined by a parabola through it and its neighbours."""
    k = int(np.argmax(values))
    if 0 < k < len(values) - 1:
        y0, y1, y2 = values[k - 1], values[k], values[k + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den else 0.0
        return float(np.interp(k + off, np.arange(len(positions)), positions)), k
    return float(positions[k]), k


def fit_tile(job):
    """Plane dz = a + gx*X + gy*Y through the patches' focus heights, X/Y in mm from the
    frame centre along the machine axes. gx, gy = tan(tilt). None if too few patches."""
    folder, tile, M = job
    shots = tile["stack"]
    dz = np.array([s["dz"] for s in shots])
    f = np.stack([sharpness_blocks(os.path.join(folder, s["file"])) for s in shots])
    nz, by, bx = f.shape
    k = f.argmax(0)
    ok = (k > 0) & (k < nz - 1) & (f.max(0) > 1.5 * f.min(0)) & (f.max(0) > 20)
    best = np.full(k.shape, np.nan)
    for i, j in zip(*np.nonzero(ok)):
        best[i, j], _ = peak(f[:, i, j], dz)
    sel = ~np.isnan(best)
    if sel.sum() < 40:
        return None
    # patch centres in full-size pixels from the frame centre -> machine mm
    w, h = Image.open(os.path.join(folder, shots[0]["file"])).size
    ii, jj = np.nonzero(sel)
    px = ((jj + 0.5) * BLOCK * w / (w // QUARTER) - w / 2,
          (ii + 0.5) * BLOCK * h / (h // QUARTER) - h / 2)
    # M maps a camera move (mm) to how far the image content shifts (px). A board point
    # at offset d from the frame centre sits where the content of a camera move d lands
    # with the opposite sign: px = -M d.
    mm = -np.linalg.solve(np.array(M), np.array(px))
    A = np.stack([np.ones(sel.sum()), mm[0], mm[1]], 1)
    z = best[sel]
    keep = np.ones(len(z), bool)
    for _ in range(5):                                       # drop tall parts and outliers
        c, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        r = z - A @ c
        s = 1.4826 * np.median(np.abs(r[keep])) + 1e-3
        keep = np.abs(r) < 2.5 * s
    return {"file": tile["file"], "x": tile["x"], "y": tile["y"], "a": float(c[0]),
            "gx": float(c[1]), "gy": float(c[2]), "patches": int(keep.sum()),
            "scatter_mm": float(np.std(r[keep]))}


def report_tilt(gx, gy, fov, step):
    deg = lambda g: math.degrees(math.atan(g))
    spread = abs(gx) * fov[0] + abs(gy) * fov[1]
    print(f"camera tilt: {deg(gx):+.2f} deg along X, {deg(gy):+.2f} deg along Y")
    print(f"focus differs by {spread:.2f} mm between opposite corners of the "
          f"{fov[0]:.1f} x {fov[1]:.1f} mm frame")
    if spread <= step:
        print(f"level enough: less than one {step:g} mm stack step. The measurement itself "
              "is good to about 0.3 deg.")
        return
    print("to level it, tilt the front of the lens (the part nearest the board):")
    for axis, g in (("X", gx), ("Y", gy)):
        if abs(deg(g)) >= 0.3:
            print(f"  towards {axis}{'+' if g > 0 else '-'} by {abs(deg(g)):.1f} deg, "
                  f"{abs(g) * 100:.1f} mm for every 100 mm between the ball head's pivot "
                  "and the front of the lens")
    print("then run this again. A nudge along one axis usually disturbs the other a little.")


def cmd_scan(args):
    man = json.load(open(os.path.join(args.scan, "tiles.json")))
    tiles = [t for t in man["tiles"] if t.get("stack")]
    if not tiles:
        sys.exit("no focus stacks in this scan (shoot it with --stack)")
    M = man["px_per_mm"]
    size = Image.open(os.path.join(args.scan, tiles[0]["stack"][0]["file"])).size
    with Pool(args.jobs) as p:
        res = [r for r in p.map(fit_tile, [(args.scan, t, M) for t in tiles]) if r]
    if not res:
        sys.exit("no position had enough detail in focus to fit a plane")
    json.dump(res, open(os.path.join(args.scan, "level.json"), "w"), indent=1)
    gx = np.median([r["gx"] for r in res])
    gy = np.median([r["gy"] for r in res])
    print(f"{len(res)} of {len(tiles)} positions measured, median "
          f"{np.median([r['patches'] for r in res]):.0f} patches each, plane scatter "
          f"{np.median([r['scatter_mm'] for r in res]):.2f} mm")
    report_tilt(gx, gy, fov_mm(M, size), args.step)
    if len(res) < 3:
        return
    # board height under the frame centre across the scan: a plane over machine X/Y + warp
    X = np.array([r["x"] for r in res]); Y = np.array([r["y"] for r in res])
    a = np.array([r["a"] for r in res])
    G = np.stack([np.ones_like(X), X, Y], 1)
    c, *_ = np.linalg.lstsq(G, a, rcond=None)
    warp = a - G @ c
    print(f"board height across the scan: {c[1] * 100:+.2f} mm per 100 mm of X, "
          f"{c[2] * 100:+.2f} mm per 100 mm of Y; warp beyond that {warp.std():.2f} mm RMS, "
          f"{np.abs(warp).max():.2f} mm max")
    print(f"the board is in focus {a.min():+.2f} to {a.max():+.2f} mm above the scan's "
          "focus height")


def live_axes(g, cam, x, y, d=2.0):
    """mm -> live-view pixel matrix (like calib.json's), from a d mm move along X and Y."""
    import grid_shoot as gs
    def frame():
        a = np.asarray(gs.live_frame(cam).convert("L"), np.float32)
        a -= a.mean()
        return a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    ref, cols = frame(), []
    for dx, dy in ((d, 0), (0, d)):
        g.move_xy(x + dx, y + dy)
        time.sleep(0.5)
        sx, sy, quality = gs.shift(ref, frame())
        if quality < 10:
            g.move_xy(x, y)
            raise SystemExit("couldn't follow the image during the test moves. Move over a "
                             "busier part of the board and run this again.")
        cols.append((sx / d, sy / d))
    g.move_xy(x, y)
    return [[cols[0][0], cols[1][0]], [cols[0][1], cols[1][1]]], ref.shape[1]


def cmd_live(args):
    import grid_shoot as gs
    g = gs.Grbl(args.port)
    x, y, z0 = g.ready()
    lowest = z0 - args.below
    os.makedirs(os.path.join(args.out, "stack"), exist_ok=True)
    cam = gs.Camera()
    try:
        if cam.get("autoexposuremode") != "Manual":
            sys.exit("Set the camera's mode dial to M.")
        cam.set(iso="100", aperture=args.aperture, shutterspeed=args.shutter)
        cam.live_view(True)
        zs = np.arange(lowest, z0 + args.above + 1e-9, 0.5)
        scores = []
        for z in zs:
            g.move(z=float(z))
            time.sleep(0.4)
            a = np.asarray(gs.live_frame(cam).convert("L"), np.float32)
            scores.append(float(laplace_energy(a).mean()))
        focus, k = peak(scores, zs)
        if k == 0 or k == len(zs) - 1:
            g.move(z=z0)
            sys.exit(f"the board was sharpest at the {'bottom' if k == 0 else 'top'} of the "
                     f"sweep (Z {zs[0]:.2f} .. {zs[-1]:.2f}). Jog Z until the board is "
                     "roughly in focus and run this again.")
        print(f"live view: board sharpest at Z {focus:.2f}", flush=True)
        g.move(z=focus)
        time.sleep(0.4)
        M_live, live_width = live_axes(g, cam, x, y)
        n = args.shots
        base = max(lowest, round(focus - args.step * (n - 1) / 2, 2))
        shots = []
        for i in range(n):
            d = round(args.step * i, 2)
            g.move(z=base + d)
            time.sleep(1.0 if i == 0 else 0.6)
            name = f"stack/level_z{d:.2f}.jpg"
            cam.capture(os.path.join(args.out, name))
            shots.append({"file": name, "dz": d})
    finally:
        cam.close()
    size = Image.open(os.path.join(args.out, shots[0]["file"])).size
    M = (np.array(M_live) * size[0] / live_width).tolist()     # live-view px -> photo px
    tile = {"file": "level.jpg", "row": 0, "col": 0, "x": x, "y": y, "stack": shots}
    json.dump({"start": [x, y, base], "px_per_mm": M, "tiles": [tile]},
              open(os.path.join(args.out, "tiles.json"), "w"), indent=1)
    r = fit_tile((args.out, tile, M))
    if r is None:
        g.move(z=base)
        sys.exit("not enough detail in focus to fit a plane. Move over a busier part of the "
                 "board and run this again.")
    print(f"{r['patches']} patches, plane scatter {r['scatter_mm']:.2f} mm")
    report_tilt(r["gx"], r["gy"], fov_mm(M, size), args.step)
    g.move(z=base + r["a"])
    print(f"board in focus at Z {base + r['a']:.2f}; the camera is left there")


def fov_mm(M, size):
    """Field of view along machine X and Y (same as grid_shoot.fov_mm)."""
    out = []
    for axis in (0, 1):
        vx, vy = abs(M[0][axis]), abs(M[1][axis])
        out.append(min(s / v for s, v in ((size[0], vx), (size[1], vy)) if v > 1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scan", help="measure from this stacked scan instead of shooting")
    p.add_argument("--port", default=os.environ.get("BOARDSCAN_PORT", "/dev/ttyUSB0"))
    p.add_argument("--out", default="scans/level", help="where live mode keeps its photos")
    p.add_argument("--aperture", default="8")
    p.add_argument("--shutter", default="0.3", help="gphoto2 shutterspeed value")
    p.add_argument("--shots", type=int, default=10)
    p.add_argument("--step", type=float, default=0.4, help="mm between shots (default 0.4)")
    p.add_argument("--below", type=float, default=2.0,
                   help="mm Z may go under the starting height (default 2)")
    p.add_argument("--above", type=float, default=3.0,
                   help="mm the live-view sweep goes above the starting height (default 3)")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    cmd_scan(args) if args.scan else cmd_live(args)


if __name__ == "__main__":
    main()
