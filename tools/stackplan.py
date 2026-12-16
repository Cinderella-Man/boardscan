#!/usr/bin/env python3
"""Plan a focus stack for every photo of a scan, from a height map (grid_shoot.py map).

  stackplan.py MAP_DIR --start X Y --dx DX --dy DY [--overlap 0.5] [--lens-gap MM]
               [--calib calib.json] [--step 0.4] [--margin 0.6] [--out MAP_DIR/plan.json]

A board with tall parts needs stacks that climb 10 mm or more, but most of it is flat. The
map records, for every ~1 mm block of each live-view sweep, how sharp it is at each height.
This finds the heights where each block is sharp, places the blocks on the bed, and gives each
photo of the scan grid only the stack heights its own part of the stitch needs: from the
lowest to the highest step within --margin of a height where something is sharp. Its own
part is the area nearer its centre than any other photo's, plus --edge mm, because the
stitchers take each spot from the photo whose centre is nearest. A flat stretch of board gets
a few shots, and only photos whose own part holds a tall part climb all the way up it.

The stack stays continuous on purpose. Shooting only around the board and around a part's top
(--fill 0) was tried on a 10 mm connector: flat surfaces came out the same, but the pins and
solder beside it, which slope through the skipped heights, merged blotchy.

Shooting the plan moves the camera sideways right beside tall parts, so the rig must make it
physically impossible for Z to reach the board (README step 0). With --lens-gap (measured,
from the front of the lens to the plane in focus) it also checks in software: the gap must
clear the tallest part found by 2 mm, or the plan isn't marked safe and
`grid_shoot.py shoot --stack-plan` refuses it.

Writes the plan, and for checking, MAP_DIR/overview.jpg (an all-in-focus composite of the
sweeps, oriented like the scan) and MAP_DIR/heights.jpg (the same, coloured by height).
"""
import argparse, json, os, sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_shoot import fov_mm, grid  # noqa: E402

SEC_PER_SHOT, SEC_PER_TILE = 3.6, 3.5     # measured on the sample card: 2,240 shots, 224 tiles
CLEARANCE = 2.0                          # mm the lens must stay above the tallest part


def find_peaks(S, offsets, ratio, rel, floor=0.0):
    """S: (heights, rows, cols) sharpness. Every local maximum over height that stands out
    (ratio x the block's median, rel x its own maximum, and at least `floor`)
    -> rows of (row, col, height, k). The floor matters on blank areas such as bed the
    lamp burns out to white: there the median is almost zero, so noise makes huge ratios."""
    K = S.shape[0]
    inf = np.full((1,) + S.shape[1:], -np.inf, S.dtype)
    pad = np.concatenate([inf, S, inf])
    med = np.median(S, axis=0) + 1e-6
    top = S.max(axis=0)
    step = offsets[1] - offsets[0]
    out = []
    for k in range(K):
        c = S[k]
        m = (c >= pad[k]) & (c > pad[k + 2]) & (c >= ratio * med) & (c >= rel * top) & (c >= floor)
        # At either end of the sweep a maximum may just be a slow drift (a defocused edge
        # shrinking as the camera rises). Count it only if it's most of the block's best and
        # still clearly rising toward the end.
        if K >= 3 and k == K - 1:
            m &= (c >= 0.6 * top) & (S[K - 2] > S[K - 3])
        elif K >= 3 and k == 0:
            m &= (c >= 0.6 * top) & (S[1] > S[2])
        for r, q in zip(*np.nonzero(m)):
            h = offsets[k]
            if 0 < k < K - 1:                      # parabola through the three heights
                a, b, d = S[k - 1, r, q], S[k, r, q], S[k + 1, r, q]
                den = a - 2 * b + d
                if den < 0:
                    h += step * float(np.clip(0.5 * (a - d) / den, -0.5, 0.5))
            out.append((r, q, h, k))
    return out


def block_xy(c, r, q, blocks, frame, M_inv, scale):
    """Machine XY of block (r, q) of a live-view frame taken with the camera at c.
    A feature at image offset p (full-size px from the centre) is at c - M^-1 p."""
    W, H = frame
    p = np.array([((q + 0.5) * W / blocks[1] - W / 2) * scale,
                  ((r + 0.5) * H / blocks[0] - H / 2) * scale])
    return np.asarray(c) - M_inv @ p


def _poly(u, v, deg):
    cols = [np.ones_like(u), u, v] + ([u * u, u * v, v * v] if deg >= 2 else [])
    return np.stack(cols, 1)


def board_surface(map_dir, near_dz, deg=2, ratio=1.6, rel=0.35, floor=2.5, border=1):
    """The board's focus height (dz) over the card as a smooth surface. A board rarely lies
    level under the camera (the sample card's front rose 1 mm across 99 mm), and lining every
    stack up with one height then makes the photos larger where the board is higher, about
    1 % per mm (see stack.py). Every map block's lowest sharp height (as for board_dz) is
    placed on the bed, and a polynomial of degree `deg` in machine X, Y is fitted to them:
    blocks more than 1.5 mm from near_dz left out, then those more than 2.5 robust sd off the
    fit (parts, bed, misses), five times over. -> dict for board_at()."""
    man = json.load(open(os.path.join(map_dir, "map.json")))
    offsets = np.array(man["offsets"], float)
    blocks = man["blocks"]
    M_inv = np.linalg.inv(np.array(man["px_per_mm"]))
    frame = Image.open(os.path.join(map_dir, "frames", man["positions"][0]["name"],
                                    f"dz{offsets[0]:05.2f}.jpg")).size
    scale = man["image_size"][0] / frame[0]
    pts = []
    for pos in man["positions"]:
        S = np.load(os.path.join(map_dir, "scores", pos["name"] + ".npy"))
        low = {}
        for r, q, h, k in find_peaks(S, offsets, ratio, rel, floor):
            if border <= r < blocks[0] - border and border <= q < blocks[1] - border:
                low[(r, q)] = min(h, low.get((r, q), np.inf))
        for (r, q), h in low.items():
            pts.append((*block_xy((pos["x"], pos["y"]), r, q, blocks, frame, M_inv, scale), h))
    P = np.array(pts)
    centre = P[:, :2].mean(0)
    u, v = (P[:, 0] - centre[0]) / 100, (P[:, 1] - centre[1]) / 100      # 100 mm units
    near = np.abs(P[:, 2] - near_dz) < 1.5
    k = near
    for _ in range(5):
        c = np.linalg.lstsq(_poly(u[k], v[k], deg), P[k, 2], rcond=None)[0]
        res = P[:, 2] - _poly(u, v, deg) @ c
        sd = 1.4826 * float(np.median(np.abs(res[k])))
        k = near & (np.abs(res) < 2.5 * sd)
    return dict(deg=deg, centre=centre.round(3).tolist(), coef=c.tolist(), sd_mm=round(sd, 3),
                blocks=int(k.sum()))


def board_at(surface, x, y):
    """The board's focus height (dz) at machine X, Y, from board_surface()."""
    u = (np.atleast_1d(np.asarray(x, float)) - surface["centre"][0]) / 100
    v = (np.atleast_1d(np.asarray(y, float)) - surface["centre"][1]) / 100
    return _poly(u, v, surface["deg"]) @ np.array(surface["coef"])


def colour(t):
    """0..1 -> RGB, blue (low) through cyan, green, yellow to red (high)."""
    stops = np.array([[40, 60, 200], [0, 190, 230], [40, 200, 60], [250, 220, 0], [230, 30, 30]], float)
    t = np.clip(np.nan_to_num(t), 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    f = (t - i)[..., None]
    return (stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)


def render(args, man, positions, scores, peaks_by_pos, board, frame):
    """overview.jpg (all-in-focus composite) and heights.jpg, at half live-view resolution,
    oriented like the camera image. Each canvas pixel comes from the sweep whose centre is
    nearest, like the stitch."""
    M = np.array(man["px_per_mm"])
    scale = man["image_size"][0] / frame[0]
    W, H = frame[0] // 2, frame[1] // 2
    by, bx = man["blocks"]
    span = man["offsets"][-1] - board
    corners = np.array([-(M @ np.array([p["x"], p["y"]])) / scale / 2 for p in positions])
    lo = corners.min(axis=0) - [W / 2, H / 2]
    cw, ch = (np.ceil(corners.max(axis=0) - lo + [W / 2, H / 2])).astype(int) + 1
    img = np.zeros((ch, cw, 3), np.uint8)
    hue = np.zeros((ch, cw, 3), np.uint8)
    dist = np.full((ch, cw), np.inf, np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    d_frame = np.maximum(np.abs(xx - W / 2) / W, np.abs(yy - H / 2) / H).astype(np.float32)
    for p, S, pk in zip(positions, scores, peaks_by_pos):
        best = S.argmax(axis=0)
        frames = [np.asarray(Image.open(os.path.join(args.map_dir, "frames", p["name"],
                                                     f"dz{o:05.2f}.jpg")).reduce(2))
                  for o in man["offsets"]]
        fused = np.zeros((H, W, 3), np.uint8)
        hb, wb = H / by, W / bx
        for r in range(by):
            for q in range(bx):
                ys, xs = slice(round(r * hb), round((r + 1) * hb)), slice(round(q * wb), round((q + 1) * wb))
                fused[ys, xs] = frames[best[r, q]][ys, xs]
        tall = np.full((by, bx), np.nan)
        for r, q, h, _ in pk:
            tall[r, q] = h if np.isnan(tall[r, q]) else max(tall[r, q], h)
        col = colour((tall - board) / span)
        col[np.isnan(tall)] = 128
        col = np.asarray(Image.fromarray(col).resize((W, H), Image.NEAREST))
        ox, oy = (np.round(-(M @ np.array([p["x"], p["y"]])) / scale / 2 - [W / 2, H / 2] - lo)).astype(int)
        win = (slice(oy, oy + H), slice(ox, ox + W))
        nearer = d_frame < dist[win]
        dist[win][nearer] = d_frame[nearer]
        img[win][nearer] = fused[nearer]
        hue[win][nearer] = col[nearer]
    Image.fromarray(img).save(os.path.join(args.map_dir, "overview.jpg"), quality=90)
    mix = (img.astype(np.float32) * 0.45 + hue.astype(np.float32) * 0.55).astype(np.uint8)
    out = Image.fromarray(mix)
    bar_w, bar_h = min(600, cw - 40), 26
    leg = Image.new("RGB", (cw, bar_h + 56), (255, 255, 255))
    leg.paste(Image.fromarray(np.repeat(colour(np.linspace(0, 1, bar_w))[None], bar_h, 0)), (20, 6))
    dr = ImageDraw.Draw(leg)
    for mm in range(0, int(span) + 1, 2):
        x = 20 + mm / span * (bar_w - 1)
        dr.line([(x, bar_h + 6), (x, bar_h + 12)], fill=(0, 0, 0))
        dr.text((x - 4, bar_h + 14), f"{mm}", fill=(0, 0, 0))
    dr.text((20, bar_h + 32), "mm above the board (grey: nothing sharp)", fill=(0, 0, 0))
    full = Image.new("RGB", (cw, ch + leg.height), (255, 255, 255))
    full.paste(out, (0, 0))
    full.paste(leg, (0, ch))
    full.save(os.path.join(args.map_dir, "heights.jpg"), quality=90)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("map_dir")
    p.add_argument("--start", type=float, nargs=2, metavar=("X", "Y"), required=True,
                   help="corner of the scan grid, as for grid_shoot.py shoot")
    p.add_argument("--dx", type=float, required=True)
    p.add_argument("--dy", type=float, required=True)
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--lens-gap", type=float,
                   help="optional check: mm from the front of the lens to the plane in focus "
                        "(measured)")
    p.add_argument("--calib", default=os.environ.get("BOARDSCAN_CALIB", "calib.json"))
    p.add_argument("--step", type=float, default=0.4, help="mm between stack heights")
    p.add_argument("--margin", type=float, default=0.6,
                   help="shoot every step within this many mm of a sharp height")
    p.add_argument("--edge", type=float, default=1.0,
                   help="mm added around each photo's own part of the stitch")
    p.add_argument("--min-blocks", type=int, default=2,
                   help="blocks that must agree on a height before it gets shots")
    p.add_argument("--share", type=float, default=0.01,
                   help="...and at least this share of the photo's sharp blocks (default 1 %%)")
    p.add_argument("--fill", type=int, default=1000,
                   help="fill gaps of up to this many steps (default: all, one continuous stack "
                        "per photo; with gaps, sloped things between the bands, such as pins "
                        "and solder fillets beside a tall part, merge blotchy)")
    p.add_argument("--ratio", type=float, default=1.6, help="peak / median sharpness to count")
    p.add_argument("--rel", type=float, default=0.35, help="peak / the block's best to count")
    p.add_argument("--floor", type=float, default=2.5,
                   help="lowest sharpness a peak can have (live-view mean |Laplacian|; on the "
                        "sample card 95 %% of board peaks scored over 3.9, burnt-out bed under 1.7)")
    p.add_argument("--border", type=int, default=1,
                   help="rings of blocks to ignore at the edge of each frame (default 1)")
    p.add_argument("--no-images", action="store_true", help="skip overview.jpg and heights.jpg")
    p.add_argument("--out", help="default MAP_DIR/plan.json")
    args = p.parse_args()

    man = json.load(open(os.path.join(args.map_dir, "map.json")))
    positions = man["positions"]
    offsets = np.array(man["offsets"], float)
    blocks = man["blocks"]
    M = np.array(man["px_per_mm"])
    M_inv = np.linalg.inv(M)
    frame = Image.open(os.path.join(args.map_dir, "frames", positions[0]["name"],
                                    f"dz{offsets[0]:05.2f}.jpg")).size
    scale = man["image_size"][0] / frame[0]
    K = len(offsets)

    # 1. Peaks: where each block is sharp, placed on the bed.
    scores, peaks_by_pos, rows = [], [], []          # rows: x, y, h, position, k
    for i, pos in enumerate(positions):
        S = np.load(os.path.join(args.map_dir, "scores", pos["name"] + ".npy"))
        pk = find_peaks(S, offsets, args.ratio, args.rel, args.floor)
        # The outermost blocks are unreliable: as the camera climbs, the defocused picture
        # shrinks and things from outside the frame slide in, which fakes peaks. The
        # neighbouring sweeps overlap them anyway.
        b = args.border
        pk = [t for t in pk if b <= t[0] < blocks[0] - b and b <= t[1] < blocks[1] - b]
        scores.append(S)
        peaks_by_pos.append(pk)
        for r, q, h, k in pk:
            x, y = block_xy((pos["x"], pos["y"]), r, q, blocks, frame, M_inv, scale)
            rows.append((x, y, h, i, k))
    P = np.array(rows)
    X, Y, Hh, Pi, Pk = P[:, 0], P[:, 1], P[:, 2], P[:, 3].astype(int), P[:, 4].astype(int)
    print(f"{len(positions)} sweeps, {len(P)} sharp blocks")

    # The board: each sweep's lowest sharp height per block, median over the card.
    lowest = {}
    for i, pk in enumerate(peaks_by_pos):
        for r, q, h, k in pk:
            lowest[(i, r, q)] = min(h, lowest.get((i, r, q), np.inf))
    board = float(np.median(list(lowest.values())))
    at_bottom = int(np.sum(Pk == 0))
    if at_bottom > 0.02 * len(P):
        print(f"WARNING: {at_bottom} blocks are sharpest in the lowest frame, so the board may "
              "dip below --z0 there. Map again with --z0 lower.")

    # 2. The tallest part: highest height that at least --min-blocks blocks agree on.
    hs = np.sort(Hh)
    tallest = next((float(h) for j, h in enumerate(hs[::-1])
                    if np.sum((hs >= h - 0.5) & (hs <= h)) >= args.min_blocks), float(hs[-1]))
    j = int(np.argmin(np.abs(Hh - tallest)))
    print(f"board sharp at about +{board:.1f} mm above z0 (Z{man['z0'] + board:.2f}); tallest part "
          f"+{tallest:.1f} mm, {tallest - board:.1f} mm above the board, near X{X[j]:.1f} Y{Y[j]:.1f}")
    reach_top = int(np.sum(Pk == K - 1))
    safe, why = True, []
    if reach_top >= args.min_blocks:
        print(f"WARNING: {reach_top} blocks are still getting sharper at the top of the sweep. "
              "Something may stand taller than the map reached, and its top would be missing "
              "from the stacks: map again with a larger --top.")
        if args.lens_gap is not None:
            safe = False
            why.append("a part may stand taller than the map reached, beyond what the check covers")
    if args.lens_gap is not None and args.lens_gap < tallest + CLEARANCE:
        safe = False
        why.append(f"--lens-gap {args.lens_gap:g} mm doesn't clear a part {tallest:.1f} mm above z0 "
                   f"by {CLEARANCE:g} mm")

    # 3. Where two sweeps overlap they should agree about where the tall parts are. If the
    #    blocks were placed wrongly on the bed, they wouldn't.
    mfx, mfy = fov_mm(M.tolist(), man["image_size"])
    tall_by = [set() for _ in positions]
    for x, y, h, i in zip(X, Y, Hh, Pi):
        if h - board > 3:
            tall_by[i].add((int(np.floor(x)), int(np.floor(y))))
    pairs = agree = 0
    for i, cells in enumerate(tall_by):
        for cx, cy in cells:
            for j, pos in enumerate(positions):
                if j == i or abs(cx + 0.5 - pos["x"]) > mfx / 2 - 1 or abs(cy + 0.5 - pos["y"]) > mfy / 2 - 1:
                    continue
                pairs += 1
                agree += any((cx + a, cy + b) in tall_by[j] for a in (-1, 0, 1) for b in (-1, 0, 1))
    if pairs:
        print(f"overlapping sweeps agree on {agree / pairs:.0%} of the tall spots they share "
              f"({pairs} checks)")

    # 4. The scan grid and each photo's own part of the stitch.
    calib = json.load(open(args.calib))
    Mc = calib["px_per_mm"]
    fx, fy = fov_mm(Mc, calib.get("image_size", [6000, 4000]))
    nx, ny, tiles = grid(args.start[0], args.start[1], args.dx, args.dy,
                         fx * (1 - args.overlap), fy * (1 - args.overlap))
    xs = sorted({t[2] for t in tiles})
    ys = sorted({t[3] for t in tiles})

    def own(v, vals, half):
        i = vals.index(v)
        lo = (v + vals[i - 1]) / 2 if i > 0 else v - half
        hi = (v + vals[i + 1]) / 2 if i + 1 < len(vals) else v + half
        return max(lo - args.edge, v - half), min(hi + args.edge, v + half)

    steps = np.round(np.arange(0, offsets[-1] + 1e-9, args.step), 3)
    fallback = [float(s) for s in steps if abs(s - board) <= args.margin + args.step / 2]
    plan_tiles, counts, empty = {}, np.zeros((ny, nx), int), 0
    for row, col, x, y in tiles:
        (x1, x2), (y1, y2) = own(x, xs, fx / 2), own(y, ys, fy / 2)
        h = Hh[(X >= x1) & (X <= x2) & (Y >= y1) & (Y <= y2)]
        enough = max(args.min_blocks, args.share * len(h))
        need = np.array([np.sum(np.abs(h - s) <= args.margin) >= enough for s in steps])
        idx = np.nonzero(need)[0]
        for a, b in zip(idx[:-1], idx[1:]):           # close small gaps between bands
            if 1 < b - a <= args.fill + 1:
                need[a:b] = True
        offs = [float(s) for s in steps[need]]
        if not offs:
            offs, empty = fallback, empty + 1
        plan_tiles[f"r{row:02d}_c{col:02d}"] = offs
        counts[row, col] = len(offs)

    total = int(counts.sum())
    est = (len(tiles) * SEC_PER_TILE + total * SEC_PER_SHOT) / 60
    # the alternative: one stack, the same at every photo, from the lowest to the highest step
    # any photo needs
    lo_all = min(v[0] for v in plan_tiles.values())
    hi_all = max(v[-1] for v in plan_tiles.values())
    full = len(tiles) * (int(round((hi_all - lo_all) / args.step)) + 1)
    print(f"\nshots per photo ({ny} rows x {nx} columns of the {args.overlap:.0%}-overlap grid):")
    for r in range(ny):
        print("  " + " ".join(f"{c:2d}" for c in counts[r]))
    print(f"\n{total} shots for {len(tiles)} photos ({total / len(tiles):.1f} on average, "
          f"{counts.min()}-{counts.max()}), about {est / 60:.1f} h to shoot. One stack tall "
          f"enough for every photo would be {full} shots, about "
          f"{(len(tiles) * SEC_PER_TILE + full * SEC_PER_SHOT) / 3600:.1f} h.")
    if empty:
        print(f"{empty} photos had nothing sharp in their part and get the board's heights")

    surface = board_surface(args.map_dir, board, ratio=args.ratio, rel=args.rel, floor=args.floor,
                            border=args.border)
    at_tiles = board_at(surface, [t[2] for t in tiles], [t[3] for t in tiles])
    print(f"board surface: {at_tiles.min():.2f} to {at_tiles.max():.2f} mm across the photos "
          f"(blocks scatter {surface['sd_mm']:.2f} mm around it)")
    out = args.out or os.path.join(args.map_dir, "plan.json")
    json.dump({"map": os.path.abspath(args.map_dir), "z0": man["z0"], "step": args.step,
               "margin": args.margin, "board_dz": round(board, 3), "board_surface": surface,
               "tallest_dz": round(tallest, 3),
               "top_dz": max(max(v) for v in plan_tiles.values()), "lens_gap": args.lens_gap,
               "safe": safe, "grid": {"start": list(args.start), "dx": args.dx, "dy": args.dy,
                                      "overlap": args.overlap},
               "shots": total, "estimated_min": round(est), "tiles": plan_tiles},
              open(out, "w"), indent=1)
    print(f"plan -> {out}")
    if args.lens_gap is None:
        print("no --lens-gap check: relying on the rig being unable to reach the board "
              "(README step 0)")
    elif safe:
        print(f"--lens-gap check passed: the lens clears the tallest part by "
              f"{args.lens_gap - tallest:.1f} mm")
    else:
        print("--lens-gap check FAILED, shoot will refuse this plan: " + "; ".join(why))
    if not args.no_images:
        render(args, man, positions, scores, peaks_by_pos, board, frame)
        print(f"overview.jpg and heights.jpg -> {args.map_dir}")


if __name__ == "__main__":
    main()
