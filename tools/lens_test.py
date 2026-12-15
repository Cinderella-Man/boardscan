#!/usr/bin/env python3
"""How sharp is a lens in the corners of the frame compared with its centre?

  lens_test.py LABEL [--at X Y]           shoot: about 5 minutes
  lens_test.py --analyse DIR              re-run the numbers on a finished test
  lens_test.py --report DIR [DIR ...]     several tests side by side

Start with the camera over a flat, finely detailed bit of board (solder mask grain, small
print, no tall parts), with the board in focus. level.py leaves the camera like that.

The script then moves the camera so that this same spot of the board lands in nine places in
the frame: the centre, the middle of each edge and each corner. At each place it takes photos
at 7 heights 0.3 mm apart around the starting height and keeps the sharpest, so a lens whose
corners focus a little higher or lower is still measured at its best. Because it is the same
spot every time, the board's content cancels out: the numbers describe the lens.

Sharpness is the mean squared Laplacian (4 x a pixel minus its four neighbours) over a
600 px patch, divided by the patch's variance so brightness and contrast don't count. It is
reported relative to the centre. The centre's own score can be compared between lenses only
at about the same magnification (px/mm, also printed) and on the same spot.

Z goes at most --below mm (default 1) under the starting height. Directions are measured
with two 2 mm live-view moves, as in level.py, so no calib.json is needed. Results go to
OUT/LABEL: the photos, result.json and sheet.jpg (the nine sharpest patches at 100 %).
"""
import argparse, json, os, sys, time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PATCH, MARGIN, SEARCH = 600, 150, 100        # px at full size
PLACES = [("top-left", -1, -1), ("top", 0, -1), ("top-right", 1, -1),
          ("left", -1, 0), ("centre", 0, 0), ("right", 1, 0),
          ("bottom-left", -1, 1), ("bottom", 0, 1), ("bottom-right", 1, 1)]


def score(a):
    lap = 4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return float((lap ** 2).mean() / (a.var() + 1e-6) * 100)


def gray(path):
    return np.asarray(Image.open(path).convert("L"), np.float32)


def locate(ref, window):
    """Top-left of `ref` inside `window`, by phase correlation."""
    pad = np.zeros_like(window)
    pad[:ref.shape[0], :ref.shape[1]] = ref - ref.mean()
    R = np.conj(np.fft.fft2(pad)) * np.fft.fft2(window - window.mean())
    r = np.fft.ifft2(R / (np.abs(R) + 1e-9)).real
    y, x = np.unravel_index(np.argmax(r), r.shape)
    return int(x), int(y), float(r.max() / (r.std() + 1e-9))


def offsets_px(w, h):
    ax, ay = w / 2 - PATCH / 2 - MARGIN, h / 2 - PATCH / 2 - MARGIN
    return {name: (sx * ax, sy * ay) for name, sx, sy in PLACES}


# ---------------------------------------------------------------- shooting
def shoot(args):
    import grid_shoot as gs
    from level import live_axes
    g = gs.Grbl(args.port)
    if args.at:
        g.move_xy(*args.at)
    sx, sy, z0 = g.ready()
    n, step = args.steps, args.step
    dzs = [round(step * (i - (n - 1) / 2), 3) for i in range(n)]
    if -dzs[0] > args.below + 1e-9:
        sys.exit(f"the lowest shot would be {-dzs[0]} mm under the start; raise --below or "
                 "lower --steps/--step")
    out = os.path.join(args.out, args.label)
    os.makedirs(out, exist_ok=True)
    cam = gs.Camera()
    meta = {"label": args.label, "start": [sx, sy, z0], "aperture": args.aperture,
            "shutter": args.shutter, "when": time.strftime("%Y-%m-%d %H:%M"), "places": []}
    try:
        if cam.get("autoexposuremode") != "Manual":
            sys.exit("Set the camera's mode dial to M.")
        cam.set(iso="100", aperture=args.aperture, shutterspeed=args.shutter)
        cam.live_view(True)
        M_live, live_w = live_axes(g, cam, sx, sy)
        M = None
        order = ["centre"] + [p for p, _, _ in PLACES if p != "centre"]
        for name in order:
            if M is None:                              # centre first: no move needed
                cx, cy = sx, sy
            else:
                px = np.array(offsets_px(*size)[name])
                cx, cy = (np.array([sx, sy]) + np.linalg.solve(M, px)).tolist()
                g.move(z=z0)
                g.move_xy(cx, cy)
            shots = []
            for i, dz in enumerate(dzs):
                g.move(z=z0 + dz)
                time.sleep(1.0 if i == 0 else 0.6)
                f = f"{name}_z{dz:+.2f}.jpg"
                cam.capture(os.path.join(out, f))
                shots.append({"file": f, "dz": dz})
            if M is None:
                size = Image.open(os.path.join(out, shots[0]["file"])).size
                M = np.array(M_live) * size[0] / live_w   # live-view px -> photo px
                meta["px_per_mm"] = M.tolist()
            meta["places"].append({"name": name, "camera": [cx, cy], "shots": shots})
            print(f"{name}: {len(shots)} shots at X{cx:.2f} Y{cy:.2f}", flush=True)
    finally:
        cam.close()
        g.move(z=z0)
        g.move_xy(sx, sy)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    analyse(out)


# ---------------------------------------------------------------- numbers
def analyse(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    places = {p["name"]: p for p in meta["places"]}
    first = os.path.join(d, places["centre"]["shots"][0]["file"])
    w, h = Image.open(first).size
    offs = offsets_px(w, h)

    def middle(p):
        s = p["shots"]
        return gray(os.path.join(d, s[len(s) // 2]["file"]))

    c = middle(places["centre"])
    x0, y0 = int(w / 2 - PATCH / 2), int(h / 2 - PATCH / 2)
    ref = c[y0:y0 + PATCH, x0:x0 + PATCH]
    if ref.std() < 8:
        print("warning: little detail at the centre; pick a busier, flat spot", flush=True)
    res = {}
    for name, p in places.items():
        ex, ey = w / 2 + offs[name][0], h / 2 + offs[name][1]
        wx, wy = int(ex - PATCH / 2 - SEARCH), int(ey - PATCH / 2 - SEARCH)
        win = middle(p)[wy:wy + PATCH + 2 * SEARCH, wx:wx + PATCH + 2 * SEARCH]
        dx, dy, q = locate(ref, win)
        bx, by = wx + dx, wy + dy
        scores = []
        for s in p["shots"]:
            a = gray(os.path.join(d, s["file"]))[by:by + PATCH, bx:bx + PATCH]
            scores.append(score(a))
        k = int(np.argmax(scores))
        dzs = [s["dz"] for s in p["shots"]]
        best_dz = dzs[k]
        if 0 < k < len(scores) - 1:                     # parabola through the peak
            y_0, y_1, y_2 = scores[k - 1:k + 2]
            den = y_0 - 2 * y_1 + y_2
            if den:
                best_dz = dzs[k] + 0.5 * (y_0 - y_2) / den * (dzs[k + 1] - dzs[k])
        res[name] = {"score": scores[k], "best_dz": round(float(best_dz), 2),
                     "file": p["shots"][k]["file"], "box": [bx, by], "match": round(q, 1),
                     "at_end_of_range": k in (0, len(scores) - 1)}
    centre = res["centre"]["score"]
    for r in res.values():
        r["relative"] = round(r["score"] / centre, 2)
    M = np.array(meta.get("px_per_mm", [[0, 0], [0, 0]]))
    ppm = (np.hypot(*M[:, 0]) + np.hypot(*M[:, 1])) / 2 if M.any() else 0
    edges = [res[n]["relative"] for n in ("top", "bottom", "left", "right")]
    corners = [res[n]["relative"] for n in ("top-left", "top-right", "bottom-left", "bottom-right")]
    summary = {"label": meta["label"], "px_per_mm": round(float(ppm), 1),
               "centre_score": round(centre, 2), "edges_mean": round(float(np.mean(edges)), 2),
               "corners_mean": round(float(np.mean(corners)), 2),
               "worst": min(res, key=lambda n: res[n]["relative"])}
    json.dump({"summary": summary, "places": res}, open(os.path.join(d, "result.json"), "w"),
              indent=1)

    print(f"{meta['label']}: {ppm:.0f} px/mm, centre score {centre:.2f}")
    print("sharpness relative to the centre (best height, mm from the start):")
    for row in (PLACES[0:3], PLACES[3:6], PLACES[6:9]):
        print("  " + "   ".join(f"{n:>12s} {res[n]['relative']:4.2f} ({res[n]['best_dz']:+.2f})"
                               for n, _, _ in row))
    print(f"edges {summary['edges_mean']:.2f}, corners {summary['corners_mean']:.2f} of the "
          f"centre; worst: {summary['worst']}")
    ends = [n for n, r in res.items() if r["at_end_of_range"]]
    if ends:
        print("note: sharpest at the top or bottom of the height range for "
              + ", ".join(ends) + "; their best may lie outside it (more --steps)")
    weak = [n for n, r in res.items() if r["match"] < 8]
    if weak:
        print("warning: weak match for " + ", ".join(weak) + "; check sheet.jpg")
    sheet(d, res, meta["label"])


def sheet(d, res, label):
    show = 400                                     # central 400 px of each patch, 100 %
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    out = Image.new("RGB", (3 * show + 20, 3 * (show + 30) + 40), "white")
    dr = ImageDraw.Draw(out)
    dr.text((6, 6), f"{label}: same spot of the board, sharpest height, 100 %", font=font,
            fill="black")
    for i, (name, _, _) in enumerate(PLACES):
        r = res[name]
        bx, by = r["box"]
        m = (PATCH - show) // 2
        crop = Image.open(os.path.join(d, r["file"])).convert("RGB").crop(
            (bx + m, by + m, bx + m + show, by + m + show))
        x, y = (i % 3) * (show + 10), 40 + (i // 3) * (show + 30)
        dr.text((x + 4, y + 2), f"{name} {r['relative']:.2f}", font=font, fill="black")
        out.paste(crop, (x, y + 28))
    out.save(os.path.join(d, "sheet.jpg"), quality=90)


def report(dirs):
    print(f"{'lens':28s} {'px/mm':>6s} {'centre':>7s} {'edges':>6s} {'corners':>8s}  worst")
    for d in dirs:
        s = json.load(open(os.path.join(d, "result.json")))["summary"]
        print(f"{s['label']:28s} {s['px_per_mm']:6.0f} {s['centre_score']:7.2f} "
              f"{s['edges_mean']:6.2f} {s['corners_mean']:8.2f}  {s['worst']}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("label", nargs="?", help="name for this test, e.g. 18-55_f8")
    p.add_argument("--analyse", metavar="DIR", help="only re-run the numbers on DIR")
    p.add_argument("--report", nargs="+", metavar="DIR", help="compare finished tests")
    p.add_argument("--at", type=float, nargs=2, metavar=("X", "Y"),
                   help="move here first (at the current height)")
    p.add_argument("--out", default="scans/lens_test")
    p.add_argument("--port", default=os.environ.get("BOARDSCAN_PORT", "/dev/ttyUSB0"))
    p.add_argument("--aperture", default="8")
    p.add_argument("--shutter", default="0.3", help="gphoto2 shutterspeed value")
    p.add_argument("--steps", type=int, default=7, help="heights per place (default 7)")
    p.add_argument("--step", type=float, default=0.3, help="mm between heights (default 0.3)")
    p.add_argument("--below", type=float, default=1.0,
                   help="mm Z may go under the starting height (default 1)")
    args = p.parse_args()
    if args.report:
        report(args.report)
    elif args.analyse:
        analyse(args.analyse)
    elif args.label:
        shoot(args)
    else:
        p.error("give a LABEL to shoot, or --analyse / --report")


if __name__ == "__main__":
    main()
