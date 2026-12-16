#!/usr/bin/env python3
"""Place the photos of a grid scan from their overlaps, with the stage's grid as a prior.

  grid_stitch.py SRC DST [--bend 6] [--prior 50] [--robust 6] [--folds 5] [--jobs 12]

SRC is an openflexure-stitching input folder as ofs_prep.py writes it (image_<x_um>_<y_um>.jpg
and csm.json). DST gets links to the same photos and DST/out/OFMTileConfiguration.txt in
openflexure's format (top-left corners, full-size px), so heightseams.py and seam_audit.py
read DST exactly as they read an openflexure run. DST/out/grid_stitch.json keeps every
measurement, the fitted grid and the cross-check.

Why: openflexure-stitching places each photo from its overlaps alone, and where an overlap
has little to go on (corner and edge photos that show mostly bed) nothing holds the photo near
where the stage put it. Here the stage's grid is the fallback. On the sample card this fits the
overlaps better than openflexure but did not give fewer badly broken seams on the front (see the
README's notes: those are mostly ~1 mm parts, which no placement can make meet).

1. Guess: every photo where the stage put it, through csm.json.
2. Measure: for every two photos that overlap (side by side, one above the other, and
   diagonally: with 50 % overlap each photo has 8 neighbours), cut the overlap into --patch
   squares at 1/--scale size and phase-correlate each with the other photo at the guessed
   place. Squares on the board agree on one shift. Squares on tall parts don't: stacking
   enlarges whatever stands above the board by about 1 % per mm around each photo's centre,
   so a 1 mm part sits ~30 px apart in two photos 12 mm apart. Nor do squares on the
   out-of-focus bed, which lies below the board. The shifts are clustered, and each cluster is
   a candidate for the pair's offset, weighted by the summed correlation peaks of its squares.
3. Solve every photo's position by least squares from three kinds of terms (x and y apart):
   - pairs: each pair's chosen candidate ties its two photos, weight 1/(1 px)^2 at full support
     (--full-support), less below;
   - bending: on the stage's row/column grid, every second difference of the positions
     (P[r, c-1] - 2 P[r, c] + P[r, c+1], the same down a column, and the cross term) should be
     0, give or take --bend px. Any affine map of the stage costs nothing, a smooth bend little,
     one photo jumping off the line through its neighbours a lot. A photo with weak overlaps
     ends up where its neighbours and the grid put it;
   - grid: every photo near one affine map of its stage mm, give or take --prior px (weak:
     the photos of a scan drift tens of px from any one affine map, smoothly).
   Both stage terms carry one more unknown, an x/y offset of every other row: a serpentine
   scan's X drive comes back a little short (backlash, ~5 px on the sample card).
   Then repeat: per pair, pick the candidate that fits the current positions best, give pairs
   that still disagree less weight (Cauchy, shrinking down to --robust px), and solve again.
   Pairs whose patches agree on one shift and nothing else (anchors) keep it at full weight:
   left to the Cauchy loss, a misfit that can't be spread (see below) was put into a few
   strong overlaps instead, tens of px each.
4. Check (--folds K): leave each K-th of the pairs out, solve, and see how well the positions
   predict the left-out pairs' measured offsets, on pairs with one clear match. The same
   measure is given for openflexure's positions (SRC/out/OFMTileConfiguration.txt, if there)
   and for the bare stage grid.

Only translations: photos whose scales differ can't all meet exactly. On the sample card's
front merged with one board height for every stack (stack.py --reference board), the board
lies about 1 mm higher at one end and the photos come out ~0.7 % larger at one end than at the
other; their offsets then disagree by ~5 px (median) however they are placed.
"""
import argparse, json, math, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2
from PIL import Image

NAME = re.compile(r"^image_(-?\d+)_(-?\d+)\.jpg$")
OFM_LINE = re.compile(r"^(image_\S+\.jpg); ; \(([-\d.e]+), ([-\d.e]+)\)", re.M)


def load_small(path, scale):
    """The photo in grey at 1/scale size (JPEG DCT scaling where it can)."""
    im = Image.open(path)
    w, h = im.size
    im.draft("L", (w // scale, h // scale))
    im = im.convert("L")
    if im.size != (w // scale, h // scale):
        im = im.resize((w // scale, h // scale), Image.BOX)
    return np.asarray(im, np.float32)


def stage_guess(stage_mm, csm):
    """Top-left corners (x, y), full-size px, from stage mm through openflexure's CSM.
    ofs_prep.py: csm = -1000 * swap @ inv(M).T, and a photo sits at -M @ stage_mm."""
    swap = np.array([[0, 1], [1, 0]])
    M = np.linalg.inv(-(np.asarray(csm, float).T @ swap) / 1000)
    return -(stage_mm @ M.T), M


def read_ofm(path):
    cfg = open(path).read()
    return {m.group(1): (float(m.group(2)), float(m.group(3))) for m in OFM_LINE.finditer(cfg)}


def write_ofm(path, names, P):
    with open(path, "w") as f:
        f.write("# Define the number of dimensions used\ndim = 2\n\n# Define the image coordinates\n")
        for n, (x, y) in zip(names, P):
            f.write(f"{n}; ; ({x:.3f}, {y:.3f}) \n")


def spread(a, b, step):
    """Evenly spaced integer starts from a to b (inclusive), about step apart."""
    if b < a:
        return []
    k = int((b - a) // step) + 1
    return [int(round(a + (b - a) * t / max(k - 1, 1))) for t in range(k)]


def measure_pair(i, j, small, O, S, patch, step, hann, min_std):
    """Phase-correlate patches of the overlap of photos i and j at their guessed places.
    Returns rows (x_centre, y_centre, off_x, off_y, peak), the offset being P_j - P_i in full-size px."""
    h, w = small[i].shape
    x0, x1 = max(O[i][0], O[j][0]), min(O[i][0], O[j][0]) + w
    y0, y1 = max(O[i][1], O[j][1]), min(O[i][1], O[j][1]) + h
    m = 4
    rows = []
    for y in spread(y0 + m, y1 - m - patch, step):
        for x in spread(x0 + m, x1 - m - patch, step):
            a = small[i][y - O[i][1]: y - O[i][1] + patch, x - O[i][0]: x - O[i][0] + patch]
            b = small[j][y - O[j][1]: y - O[j][1] + patch, x - O[j][0]: x - O[j][0] + patch]
            if a.std() < min_std or b.std() < min_std:
                continue
            # content at canvas q in a is at q + d in b, so P_j - P_i = S * (O_j - O_i - d).
            # Window applied here: OpenCV 4.10's phaseCorrelate(a, b, window) multiplies a and b
            # by the window in place, and these are views into the photos.
            (dx, dy), r = cv2.phaseCorrelate(a * hann, b * hann)
            rows.append((S * (x + patch / 2), S * (y + patch / 2),
                         S * (O[j][0] - O[i][0] - dx), S * (O[j][1] - O[i][1] - dy), r))
    return rows


def candidates(rows, min_peak, radius, max_cand=3):
    """Cluster the patches' offsets; each cluster (heaviest first) is a candidate pair offset."""
    if not rows:
        return []
    R = np.array(rows)
    off, w = R[:, 2:4], np.where(R[:, 4] >= min_peak, R[:, 4], 0.0)
    left = w > 0
    out = []
    while left.any() and len(out) < max_cand:
        idx = np.nonzero(left)[0]
        D = np.linalg.norm(off[idx][:, None] - off[idx][None], axis=2)
        score = (w[idx][None] * np.exp(-D ** 2 / (2 * (radius / 2) ** 2))).sum(1)
        c = off[idx[np.argmax(score)]]
        for _ in range(2):
            inl = idx[np.linalg.norm(off[idx] - c, axis=1) < radius]
            c = (off[inl] * w[inl, None]).sum(0) / w[inl].sum()
        sd = math.sqrt(float((w[inl] * ((off[inl] - c) ** 2).sum(1)).sum() / w[inl].sum()))
        out.append(dict(off=c.tolist(), support=float(w[inl].sum()), n=int(len(inl)), sd=round(sd, 2)))
        left[inl] = False
    return out


class Scan:
    """The photos of SRC, their stage grid and the measured pair candidates."""

    def __init__(self, src, scale=4, patch=128, step=96, min_overlap=0.15, min_peak=0.08,
                 min_std=3.0, cluster=8.0, full_support=5.0, jobs=12, log=print):
        t0 = time.time()
        self.src = src
        self.names = names = sorted(f for f in os.listdir(src) if NAME.match(f))
        if not names:
            sys.exit(f"no image_<x_um>_<y_um>.jpg in {src}")
        self.stage = np.array([[int(v) / 1000 for v in NAME.match(f).groups()] for f in names])
        self.csm = json.load(open(os.path.join(src, "csm.json")))
        self.P0, M = stage_guess(self.stage, self.csm)
        self.tw, self.th = Image.open(os.path.join(src, names[0])).size
        self.n = n = len(names)
        self.full_support = full_support
        cx = np.unique(np.round(self.stage[:, 0], 2))
        ry = np.unique(np.round(self.stage[:, 1], 2))
        self.col = np.searchsorted(cx, np.round(self.stage[:, 0], 2))
        self.row = np.searchsorted(ry, np.round(self.stage[:, 1], 2))
        log(f"{n} photos {self.tw} x {self.th}, stage grid {len(cx)} x {len(ry)}, "
            f"guess {np.hypot(*M[0]):.1f} px/mm")

        with ThreadPoolExecutor(jobs) as ex:
            small = list(ex.map(lambda f: load_small(os.path.join(src, f), scale), names))
        P0, tw, th = self.P0, self.tw, self.th
        O = np.round(P0 / scale).astype(int)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)
                 if abs(P0[j, 0] - P0[i, 0]) < tw * (1 - min_overlap)
                 and abs(P0[j, 1] - P0[i, 1]) < th * (1 - min_overlap)]
        hann = cv2.createHanningWindow((patch, patch), cv2.CV_32F)
        with ThreadPoolExecutor(jobs) as ex:
            self.meas = list(ex.map(lambda ij: measure_pair(ij[0], ij[1], small, O, scale, patch, step,
                                                            hann, min_std), pairs))
        self.cands = [candidates(r, min_peak, cluster) for r in self.meas]
        for e, (i, j) in enumerate(pairs):          # no usable patch: one weightless candidate
            if not self.cands[e]:
                self.cands[e] = [dict(off=(P0[j] - P0[i]).tolist(), support=0.0, n=0, sd=0.0)]
        self.pairs = np.array(pairs)
        self.direct = np.array([abs(P0[j, 0] - P0[i, 0]) < 0.25 * tw or abs(P0[j, 1] - P0[i, 1]) < 0.25 * th
                                for i, j in pairs])
        top = np.array([c[0]["support"] for c in self.cands])
        second = np.array([c[1]["support"] if len(c) > 1 else 0.0 for c in self.cands])
        self.clear = (top >= full_support / 2) & (top >= 3 * second)    # one clear match
        self.best_off = np.array([c[0]["off"] for c in self.cands])
        log(f"{len(pairs)} overlapping pairs ({self.direct.sum()} side by side or one above the other), "
            f"{sum(len(r) for r in self.meas)} patches, in {time.time() - t0:.0f} s; best candidate's "
            f"support median {np.median(top):.1f}; {self.clear.sum()} pairs with one clear match")

    def residuals(self, P, which=None):
        """|predicted - measured| for every pair's clearest candidate."""
        pa = self.pairs if which is None else self.pairs[which]
        bo = self.best_off if which is None else self.best_off[which]
        return np.linalg.norm(P[pa[:, 1]] - P[pa[:, 0]] - bo, axis=1)


class Problem:
    """The stage terms of the least-squares problem (see the module doc, step 3): unknowns are the
    n positions, then the affine grid (3, with --prior), then the odd rows' offset (1)."""

    def __init__(self, scan, prior_px, bend_px):
        n = self.n = scan.n
        at = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(scan.row, scan.col))}
        odd = (scan.row % 2).astype(float)
        terms = []
        for (r, c), i in at.items():
            for nb in (((r, c - 1), (r, c + 1)), ((r - 1, c), (r + 1, c))):
                if all(q in at for q in nb):
                    terms.append([(at[nb[0]], 1.0), (i, -2.0), (at[nb[1]], 1.0)])
            q = [(r, c + 1), (r + 1, c), (r + 1, c + 1)]
            if all(x in at for x in q):
                terms.append([(i, 1.0), (at[q[0]], -1.0), (at[q[1]], -1.0), (at[q[2]], 1.0)])
        self.n_terms = len(terms)
        self.k = 3 if prior_px > 0 else 0
        self.cols = n + self.k + 1
        blocks = []
        if bend_px > 0:
            B = np.zeros((len(terms), self.cols))
            for t, term in enumerate(terms):
                for i, v in term:
                    B[t, i] = v / bend_px
                    B[t, -1] -= v * odd[i] / bend_px        # second differences of P - odd * offset
            blocks.append(B)
        if prior_px > 0:
            A = np.zeros((n, self.cols))
            A[np.arange(n), np.arange(n)] = 1.0 / prior_px
            A[:, n:n + 3] = -np.stack([scan.stage[:, 0], scan.stage[:, 1], np.ones(n)], 1) / prior_px
            A[:, -1] = -odd / prior_px
            blocks.append(A)
        gauge = np.zeros((2, self.cols))
        gauge[0, :n] = 1.0 / n                               # keep the mean position
        gauge[1, -1] = 1e-3                                  # the odd-row offset is 0 unless something says otherwise
        blocks.append(gauge)
        self.fixed = np.vstack(blocks)

    def solve(self, pairs, offs, w, P_ref):
        """pairs (m, 2), offs (m, 2) = P_j - P_i measured, w (m,) weights in 1/px^2.
        Returns P (n, 2) and the odd rows' offset (2,)."""
        n, m = self.n, len(pairs)
        Ap = np.zeros((m, self.cols))
        sw = np.sqrt(w)
        Ap[np.arange(m), pairs[:, 1]] = sw
        Ap[np.arange(m), pairs[:, 0]] -= sw
        A = np.vstack([Ap, self.fixed])
        X = np.zeros((len(A), 2))
        X[:m] = sw[:, None] * offs
        X[-2] = P_ref.mean(0)
        N = A.T @ A                                          # normal equations: n + 5 unknowns
        try:
            sol = np.linalg.solve(N, A.T @ X)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(A, X, rcond=None)[0]
        return sol[:n], sol[-1]


def anchors_of(cands, full_support):
    """Pairs whose patches agree on one shift and nothing else: support >= 2 * full and no other
    candidate with a third of it. On the sample card these were always the board."""
    return np.array([c[0]["support"] >= 2 * full_support and (len(c) < 2 or c[1]["support"] < c[0]["support"] / 3)
                     for c in cands])


def irls(prob, pairs, cands, P_start, full_support, robust, tau=10.0, iters=30):
    """Choose a candidate per pair and solve, giving disagreeing pairs less weight; the Cauchy
    scale shrinks from 32 px down to `robust` so that early far-off guesses don't lock in.
    Anchor pairs (anchors_of) keep their one candidate and full weight: photos whose scales
    differ can't meet every neighbour exactly, and a redescending loss would rather tear a few
    strong overlaps apart by tens of px than spread that over all of them."""
    m = len(pairs)
    P = P_start.copy()
    sup = [np.array([c["support"] for c in cs]) for cs in cands]
    cof = [np.array([c["off"] for c in cs]) for cs in cands]
    anchor = anchors_of(cands, full_support)
    choice = np.zeros(m, int)
    rw = np.ones(m)
    schedule = [max(c, robust) for c in (32, 16, 8)] + [robust] * (iters - 3)
    odd = np.zeros(2)
    for it, c_rob in enumerate(schedule):
        offs = np.array([cof[e][choice[e]] for e in range(m)])
        base = np.array([min(sup[e][choice[e]] / full_support, 1.0) for e in range(m)])
        P_new, odd = prob.solve(pairs, offs, base * rw, P)
        moved = float(np.abs(P_new - P).max())
        P = P_new
        pred = P[pairs[:, 1]] - P[pairs[:, 0]]
        new_choice = np.array([0 if anchor[e] else
                               int(np.argmax(sup[e] * np.exp(-np.sum((cof[e] - pred[e]) ** 2, 1) / (2 * tau ** 2))))
                               for e in range(m)])
        offs = np.array([cof[e][new_choice[e]] for e in range(m)])
        res = np.linalg.norm(pred - offs, axis=1)
        rw = np.where(anchor, 1.0, 1.0 / (1.0 + (res / c_rob) ** 2))
        done = it >= 4 and moved < 0.01 and (new_choice == choice).all()
        choice = new_choice
        if done:
            break
    return P, odd, choice, rw


def crossval(scan, prob, robust, folds=5, seed=0):
    """Leave each fold of pairs out, solve, and return |predicted - measured| for every pair
    (its clearest candidate) from the solve that didn't see it."""
    fold = np.random.default_rng(seed).permutation(len(scan.pairs)) % folds
    r_out = np.full(len(scan.pairs), np.nan)
    for f in range(folds):
        keep = fold != f
        Pf, _, _, _ = irls(prob, scan.pairs[keep], [scan.cands[e] for e in np.nonzero(keep)[0]], scan.P0,
                           scan.full_support, robust)
        r_out[~keep] = scan.residuals(Pf, ~keep)
    return r_out


def grid_residual(P, centre_off, stage_mm):
    """Distance of every photo's centre from an affine fit of the centres to the stage mm."""
    C = P + centre_off
    A = np.hstack([stage_mm, np.ones((len(C), 1))])
    coef = np.linalg.lstsq(A, C, rcond=None)[0]
    return np.linalg.norm(A @ coef - C, axis=1), coef


def summary(a):
    a = np.asarray(a)
    if not len(a):
        return dict(n=0)
    return dict(n=int(len(a)), median=round(float(np.median(a)), 2), p90=round(float(np.percentile(a, 90)), 2),
                max=round(float(a.max()), 2), over5=int((a > 5).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--scale", type=int, default=4, help="correlate at 1/SCALE size (default 4)")
    p.add_argument("--patch", type=int, default=128, help="patch side, px at 1/SCALE (default 128)")
    p.add_argument("--step", type=int, default=96, help="patch spacing, px at 1/SCALE (default 96)")
    p.add_argument("--min-overlap", type=float, default=0.15,
                   help="pair photos that overlap by at least this share of their width and height")
    p.add_argument("--min-peak", type=float, default=0.08, help="patches with a weaker phase-correlation peak don't count")
    p.add_argument("--min-std", type=float, default=3.0, help="patches flatter than this (grey levels) are skipped")
    p.add_argument("--cluster", type=float, default=8.0, help="patches within this many px agree (full size)")
    p.add_argument("--full-support", type=float, default=5.0,
                   help="summed peaks at which a pair counts fully (weight 1/(1 px)^2)")
    p.add_argument("--bend", type=float, default=6.0,
                   help="px: how far a photo may sit off the line through its grid neighbours (0: off)")
    p.add_argument("--prior", type=float, default=50.0,
                   help="px: how far a photo may sit off one affine map of the stage (0: off)")
    p.add_argument("--robust", type=float, default=6.0, help="px: Cauchy scale for pairs that disagree")
    p.add_argument("--folds", type=int, default=5, help="k-fold cross-check over the pairs (0: skip)")
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    t0 = time.time()

    def log(s):
        print(s, flush=True)

    scan = Scan(args.src, args.scale, args.patch, args.step, args.min_overlap, args.min_peak, args.min_std,
                args.cluster, args.full_support, args.jobs, log)
    names, stage, n, pa, cands = scan.names, scan.stage, scan.n, scan.pairs, scan.cands
    prob = Problem(scan, args.prior, args.bend)
    P, odd, choice, rw = irls(prob, pa, cands, scan.P0, args.full_support, args.robust)
    centre_off = np.array([scan.tw / 2, scan.th / 2])
    gres, coef = grid_residual(P, centre_off, stage)
    chosen = np.array([cands[e][choice[e]]["off"] for e in range(len(pa))])
    pres = np.linalg.norm(P[pa[:, 1]] - P[pa[:, 0]] - chosen, axis=1)
    px_mm = float(np.hypot(*coef[:2, 0]))
    log(f"solved: {px_mm:.1f} px/mm, odd rows {odd[0]:+.1f}, {odd[1]:+.1f} px; {int((choice > 0).sum())} pairs "
        f"took another candidate than their heaviest, {int((rw < 0.5).sum())} disagree by more than "
        f"{args.robust:g} px (weight < 0.5)")
    log(f"off the stage grid (affine fit of centres): median {np.median(gres):.1f} px, "
        f"90th {np.percentile(gres, 90):.1f}, max {gres.max():.1f}")

    clear, direct = scan.clear, scan.direct
    check = {}

    def held(r):
        return dict(all=summary(r[clear]), direct=summary(r[clear & direct]))

    if args.folds > 1:
        check["held_out"] = held(crossval(scan, prob, args.robust, args.folds))
    check["in_sample"] = held(scan.residuals(P))
    check["stage_grid"] = held(scan.residuals(np.hstack([stage, np.ones((n, 1))]) @ coef - centre_off))
    ofm = os.path.join(args.src, "out", "OFMTileConfiguration.txt")
    if os.path.exists(ofm):
        pos = read_ofm(ofm)
        if all(nm in pos for nm in names):
            Po = np.array([pos[nm] for nm in names])
            check["openflexure"] = held(scan.residuals(Po))
            check["openflexure_grid_residual"] = summary(grid_residual(Po, centre_off, stage)[0])
    for k in ("held_out", "in_sample", "openflexure", "stage_grid"):
        if k in check:
            a, d = check[k]["all"], check[k]["direct"]
            log(f"  {k:12s} {a['n']} clear pairs: |predicted - measured| median {a['median']} px, "
                f"90th {a['p90']}, > 5 px: {a['over5']}; of them direct neighbours: median {d['median']}, "
                f"90th {d['p90']}, > 5 px: {d['over5']}")

    os.makedirs(os.path.join(args.dst, "out"), exist_ok=True)
    for f in names:
        link = os.path.join(args.dst, f)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.abspath(os.path.join(args.src, f)), link)
    json.dump(scan.csm, open(os.path.join(args.dst, "csm.json"), "w"))
    write_ofm(os.path.join(args.dst, "out", "OFMTileConfiguration.txt"), names, P)
    json.dump(dict(
        args=vars(args), px_per_mm=round(px_mm, 3), grid_coef=coef.round(4).tolist(),
        odd_rows_px=odd.round(2).tolist(), grid_residual=summary(gres), check=check,
        tiles=[dict(name=nm, x=round(float(P[k, 0]), 2), y=round(float(P[k, 1]), 2),
                    off_grid=round(float(gres[k]), 2)) for k, nm in enumerate(names)],
        pairs=[dict(a=names[i], b=names[j], direct=bool(direct[e]), clear=bool(clear[e]),
                    patches=len(scan.meas[e]), candidates=cands[e], chosen=int(choice[e]),
                    weight=round(float(rw[e]), 3), residual=round(float(pres[e]), 2))
               for e, (i, j) in enumerate(pa)]),
        open(os.path.join(args.dst, "out", "grid_stitch.json"), "w"))
    log(f"{n} photos -> {os.path.join(args.dst, 'out', 'OFMTileConfiguration.txt')} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
