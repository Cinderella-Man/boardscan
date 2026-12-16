#!/usr/bin/env python3
"""Label vias by eye and (re)train the small CNN that find_holes.py uses to find them.

  via_train.py sheet SCAN --side front|back OUT [--n 100] [--p-min 0.05 --p-max 0.5] [--seed 1]
  via_train.py add LABELS.json OUT.json --pos 0,3,17 [--skip 5,9]
  via_train.py train LABELS.json --front FRONT_SCAN --back BACK_SCAN [--out tools/via_cnn.onnx] [--cv]

  To rebuild the shipped model from the published scans:
  via_train.py train tools/via_labels.json --front front_square.jpg --back back_square.jpg --cv

Vias on a scanned board are small (a hole of about 0.17 mm), dark, low in contrast and lit
from one side, and there are thousands of them. Hand-made rules and templates did badly
(see docs/registration.md); a small network trained on a thousand labelled patches does well.
This is the loop that made tools/via_cnn.onnx:

1. `sheet` finds the via candidates of one side (find_holes.py's dark-spot finder), picks n
   of them, and writes OUT.jpg, a numbered contact sheet of 48 x 48 patches at half size
   (0.38 mm, contrast stretched, a green tick on each side of the middle), and OUT.json, the
   candidates' places. With a model and --p-min/--p-max it picks candidates the current model
   is unsure about, which is where new labels help most.
2. Look at the sheet and note which patches have a via's hole in the middle (within about a
   quarter of the hole); `add` appends them to LABELS.json (the rest count as not a via;
   --skip leaves out the unsure ones).
3. `train` cuts the patches from the scans again, trains the network (PyTorch, CPU, a minute
   or two), prints five-fold cross-validated precision and recall with --cv, and writes the
   ONNX file that find_holes.py runs with OpenCV's dnn module (PyTorch is only needed here).

tools/via_labels.json holds the 1,060 labels behind the shipped model (places in side mm on the
sample card's squared scans, 244 of them vias): three rounds, each labelling what the previous
model got wrong or wasn't sure about. Training is seeded and deterministic.
"""
import argparse, json, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import find_holes as fh  # noqa: E402

H = fh.VIA_HALF


def patches_at(scan, pts):
    """48 x 48 half-size patches centred on full-size points, cut the way find_vias does."""
    out = np.zeros((len(pts), 2 * H, 2 * H, 3), np.uint8)
    n = 4 * H + 16
    for k, (x, y) in enumerate(pts):
        x0 = (int(x) - n // 2) // 2 * 2
        y0 = (int(y) - n // 2) // 2 * 2
        q = cv2.resize(scan.crop(x0, y0, n, n), (n // 2, n // 2), interpolation=cv2.INTER_AREA)
        qx, qy = (x - x0) / 2 - 0.25, (y - y0) / 2 - 0.25
        A = np.float32([[1, 0, qx - H + 0.5], [0, 1, qy - H + 0.5]])
        out[k] = cv2.warpAffine(q, A, (2 * H, 2 * H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return out


def sheet_image(patches, cols=10, up=2):
    tiles = []
    for k, p in enumerate(patches):
        f = p.astype(np.float32)
        lo, hi = np.percentile(f, 1), np.percentile(f, 99.5)
        f = np.clip((f - lo) / max(1, hi - lo), 0, 1) ** 0.6 * 255
        im = cv2.resize(cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_RGB2BGR), None, fx=up, fy=up,
                        interpolation=cv2.INTER_NEAREST)
        c = im.shape[0] // 2
        cv2.line(im, (c - 10, c), (c - 4, c), (0, 255, 0), 1)
        cv2.line(im, (c + 4, c), (c + 10, c), (0, 255, 0), 1)
        cv2.putText(im, str(k), (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])


def cmd_sheet(a):
    from background import card_mask
    from register_sides import smooth_card
    scan = fh.Scan(a.scan)
    card = smooth_card(card_mask(scan.reduced(8, a.small)), 8)
    ys, xs = np.nonzero(card)
    box = (int(xs.min() * 8), int(ys.min() * 8), int(xs.max() * 8 + 8), int(ys.max() * 8 + 8))
    from concurrent.futures import ProcessPoolExecutor
    T = 4096
    jobs = [(scan.path_used, tx, ty, T, box[2], box[3]) for ty in range(box[1], box[3], T)
            for tx in range(box[0], box[2], T)]
    pts, pat = [], []
    with ProcessPoolExecutor(a.workers, mp_context=fh._spawn()) as ex:
        for p_, q_ in ex.map(fh._via_tile, jobs):
            pts.append(p_); pat.append(q_)
    pts, pat = np.concatenate(pts), np.concatenate(pat)
    keep = fh._nms(pts, 0.2 * fh.PX_PER_MM)
    pts, pat = pts[keep], pat[keep]
    rng = np.random.default_rng(a.seed)
    pool = np.arange(len(pts))
    if os.path.exists(a.model) and (a.p_min > 0 or a.p_max < 1):
        p = fh.via_probability(pat, a.model)
        pool = np.flatnonzero((p >= a.p_min) & (p <= a.p_max))
    idx = rng.choice(pool, min(a.n, len(pool)), replace=False)
    cv2.imwrite(a.out + ".jpg", sheet_image(pat[idx]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(a.out + ".json", "w") as f:
        json.dump({"side": a.side, "points_mm": np.round(pts[idx, :2] / fh.PX_PER_MM, 4).tolist()}, f)
    print(f"{len(pts)} candidates, {len(pool)} to pick from; wrote {a.out}.jpg and {a.out}.json")


def cmd_add(a):
    sheet = json.load(open(a.sheet))
    labels = json.load(open(a.labels)) if os.path.exists(a.labels) else \
        {"px_per_mm": fh.PX_PER_MM, "columns": ["side", "x_mm", "y_mm", "via", "sheet"], "labels": []}
    name = os.path.splitext(os.path.basename(a.sheet))[0]
    pos = {int(v) for v in a.pos.split(",") if v != ""}
    skip = {int(v) for v in a.skip.split(",") if v != ""}
    n = 0
    for k, (x, y) in enumerate(sheet["points_mm"]):
        if k not in skip:
            labels["labels"].append([sheet["side"], x, y, 1 if k in pos else 0, name]); n += 1
    json.dump(labels, open(a.labels, "w"), separators=(",", ":"))
    print(f"added {n} labels ({len(pos)} vias); {len(labels['labels'])} in {a.labels}")


def make_net():
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.f = nn.Sequential(block(3, 16), block(16, 16), nn.MaxPool2d(2), block(16, 32), block(32, 32),
                                nn.MaxPool2d(2), block(32, 64), nn.MaxPool2d(2), block(64, 64), nn.MaxPool2d(2))
            s.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 9, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(s, x):
            return s.h(s.f(x)).squeeze(1)
    return Net()


def fit(X, y, epochs=50, seed=0):
    """Train with every quarter turn and mirror of the patches, 1 px shifts and a gain.
    Seeds are fixed and PyTorch runs deterministically on 8 threads, so the same labels and
    scans give the same network (bit for bit on the same machine and PyTorch version)."""
    import torch
    import torch.nn as nn
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(8)
    torch.manual_seed(seed); np.random.seed(seed)
    net = make_net()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - y.sum()) / max(1, y.sum())))
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 64):
            b = perm[i:i + 64]
            x = torch.rot90(Xt[b], int(np.random.randint(4)), (2, 3))
            if np.random.rand() < 0.5:
                x = torch.flip(x, (3,))
            x = torch.roll(x, tuple(int(v) for v in np.random.randint(-1, 2, 2)), (2, 3))
            g = torch.empty(x.shape[0], 1, 1, 1).uniform_(0.85, 1.15)
            x = torch.cat([x[:, :1] * g, x[:, 1:]], 1)
            opt.zero_grad()
            lossf(net(x), yt[b]).backward()
            opt.step()
    return net


def predict(net, X):
    import torch
    net.eval()
    with torch.no_grad():
        xb = torch.tensor(X)
        return (sum(torch.sigmoid(net(torch.rot90(xb, k, (2, 3)))) for k in range(4)) / 4).numpy()


def cmd_train(a):
    import torch
    L = json.load(open(a.labels))["labels"]
    scans = {"front": fh.Scan(a.front), "back": fh.Scan(a.back)}
    X, y = [], []
    for side in ("front", "back"):
        rows = [r for r in L if r[0] == side]
        if rows:
            pts = [(r[1] * fh.PX_PER_MM, r[2] * fh.PX_PER_MM) for r in rows]
            X.append(fh.via_input(patches_at(scans[side], pts)))
            y += [r[3] for r in rows]
    X, y = np.concatenate(X), np.array(y)
    print(f"{len(y)} labelled patches, {int(y.sum())} vias")
    if a.cv:
        fold = np.random.default_rng(0).integers(0, 5, len(y))
        pr = np.zeros(len(y))
        for f in range(5):
            pr[fold == f] = predict(fit(X[fold != f], y[fold != f]), X[fold == f])
        for t in (0.3, 0.5, 0.7, 0.9):
            tp = int(((pr > t) & (y == 1)).sum()); fp = int(((pr > t) & (y == 0)).sum())
            fn = int(((pr <= t) & (y == 1)).sum())
            print(f"  5-fold CV, p > {t}: precision {tp / max(1, tp + fp):.2f}, recall {tp / max(1, tp + fn):.2f}")
    net = fit(X, y)
    net.eval()
    torch.onnx.export(net, torch.zeros(1, 3, 2 * H, 2 * H), a.out, input_names=["x"],
                      output_names=["logit"], dynamic_axes={"x": {0: "n"}, "logit": {0: "n"}},
                      opset_version=13, dynamo=False)
    print(f"wrote {a.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("scan"); s.add_argument("out")
    s.add_argument("--side", choices=("front", "back"), required=True)
    s.add_argument("--small"); s.add_argument("--n", type=int, default=100)
    s.add_argument("--p-min", type=float, default=0.0); s.add_argument("--p-max", type=float, default=1.0)
    s.add_argument("--model", default=fh.VIA_MODEL); s.add_argument("--seed", type=int, default=1)
    s.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("add")
    s.add_argument("labels"); s.add_argument("sheet")
    s.add_argument("--pos", default=""); s.add_argument("--skip", default="")
    s = sub.add_parser("train")
    s.add_argument("labels"); s.add_argument("--front", required=True); s.add_argument("--back", required=True)
    s.add_argument("--out", default=fh.VIA_MODEL); s.add_argument("--cv", action="store_true")
    a = p.parse_args()
    {"sheet": cmd_sheet, "add": cmd_add, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
