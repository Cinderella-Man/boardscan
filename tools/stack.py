#!/usr/bin/env python3
"""Merge focus-stack shots (grid_shoot.py shoot --stack) into one sharp photo per tile.

  stack.py DIR [--jobs 6] [--only r07_c05,...] [--keep-tif] [--merger focus-stack|enfuse]

Two mergers. Both align the shots to the first one, correcting the small change in
magnification between Z heights, so the result keeps the first shot's geometry and the grid
calibration and mosaic.py still apply.

  focus-stack (the default when it is on the PATH; https://github.com/PetteriAimonen/focus-stack)
     merges in the wavelet domain and keeps fine detail best. On the sample card it came out
     sharper than enfuse in 99 % of 1 mm cells (median 1.21x), with no halos at tall
     parts, and took 12 s a stack instead of 45-50 s.
  enfuse: align_image_stack (from Hugin), then enfuse keeps, pixel by pixel, the shot with
     the most local contrast.

The result is DIR/rRR_cCC.jpg, the name a plain shoot would give, so mosaic.py picks it up.
"""
import argparse, json, os, shutil, subprocess, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image

# The usual enfuse settings for focus stacks: ignore exposure and saturation, weight only local
# contrast, and take each pixel from one shot (--hard-mask) instead of averaging (no halos).
ENFUSE = ["enfuse", "--exposure-weight=0", "--saturation-weight=0", "--contrast-weight=1",
          "--hard-mask", "--contrast-window-size=9", "--gray-projector=l-star"]


def merge(d, tile, keep_tif, merger, threads):
    out = os.path.join(d, tile["file"])
    shots = [os.path.join(d, s["file"]) for s in tile["stack"]]   # lowest Z first
    tmp = tempfile.mkdtemp(prefix="stack_", dir=d)
    fused = os.path.join(tmp, "fused.tif")
    t0 = time.time()
    try:
        if merger == "focus-stack":
            # --reference=0: align to the first shot, like align_image_stack does, and
            # --align-keep-size: keep the full frame instead of cropping alignment borders.
            subprocess.run(["focus-stack", "--reference=0", "--align-keep-size",
                            f"--threads={threads}", f"--output={fused}", *shots],
                           check=True, capture_output=True, text=True)
        else:
            subprocess.run(["align_image_stack", "-m", "--use-given-order",
                            "-a", os.path.join(tmp, "a_"), *shots],
                           check=True, capture_output=True, text=True)
            aligned = sorted(os.path.join(tmp, f) for f in os.listdir(tmp)
                             if f.startswith("a_") and f.endswith(".tif"))
            subprocess.run(ENFUSE + [f"--output={fused}", *aligned],
                           check=True, capture_output=True, text=True)
        Image.open(fused).convert("RGB").save(out, quality=95)
        if keep_tif:
            shutil.copy(fused, out[:-4] + ".tif")
        return (f"{tile['file']}: {len(shots)} shots merged in {time.time() - t0:.0f} s"
                + (f" ({threads} threads)" if merger == "focus-stack" else ""))
    except subprocess.CalledProcessError as e:
        return f"{tile['file']}: FAILED ({e.cmd[0]}): {(e.stderr or '').strip()[-300:]}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# focus-stack's peak memory per pixel of one shot. Measured at about 12 (6.9-7.4 GB for
# 26 shots of 24 MP: each aligned shot is kept as 32-bit float RGB); 13 leaves some margin.
BYTES_PER_PIXEL_SHOT = 13


class Scheduler:
    """Decides when a merge starts and how many threads it gets.

    A merge starts only when its stack fits in what the running merges leave of 80 % of the
    free memory, so with per-tile stacks (--stack-plan) a 35-shot stack runs with at most one
    or two others while the small ones merge side by side. A stack bigger than the whole
    budget waits until nothing else runs. Threads are handed out when a merge starts, from the
    merges running at that moment: one merging alone gets every core, six together about a
    sixth each. Splitting the cores by --jobs in advance left most of them idle while the big
    stacks ran two or three at a time."""

    def __init__(self, per_shot):
        self.cpus = os.cpu_count() or 4
        try:
            avail = next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo")
                         if l.startswith("MemAvailable:"))
            self.total = 0.8 * avail if per_shot else None
        except (OSError, StopIteration):
            self.total = None                              # unknown: don't limit
        self.per_shot, self.used, self.running = per_shot, 0, 0
        self.cv = threading.Condition()

    def run(self, shots, fn, *a):
        need = min(self.per_shot * shots, self.total) if self.total else 0
        with self.cv:
            if self.total:
                self.cv.wait_for(lambda: self.used + need <= self.total)
            self.used += need
            self.running += 1
            threads = max(2, self.cpus // self.running)
        try:
            return fn(*a, threads)
        finally:
            with self.cv:
                self.used -= need
                self.running -= 1
                self.cv.notify_all()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir")
    p.add_argument("--jobs", type=int, default=6,
                   help="most tiles merged at once (memory may allow fewer; default 6)")
    p.add_argument("--only", help="comma-separated tiles, e.g. r07_c05")
    p.add_argument("--keep-tif", action="store_true", help="also keep the fused TIFF")
    p.add_argument("--merger", choices=["focus-stack", "enfuse"],
                   default="focus-stack" if shutil.which("focus-stack") else "enfuse")
    args = p.parse_args()

    man = json.load(open(os.path.join(args.dir, "tiles.json")))
    tiles = [t for t in man["tiles"] if t.get("stack")]
    if args.only:
        wanted = {n.strip().removesuffix(".jpg") for n in args.only.split(",")}
        tiles = [t for t in tiles if t["file"][:-4] in wanted]
    per_shot = 0
    if args.merger == "focus-stack" and tiles:
        w, h = Image.open(os.path.join(args.dir, tiles[0]["stack"][0]["file"])).size
        per_shot = BYTES_PER_PIXEL_SHOT * w * h
    sched = Scheduler(per_shot)
    tiles.sort(key=lambda t: -len(t["stack"]))         # the big stacks first, the small ones fill in
    limit = f", memory budget {sched.total / 1e9:.0f} GB" if sched.total else ""
    print(f"merging {len(tiles)} stacks with {args.merger}, up to {args.jobs} at a time on "
          f"{sched.cpus} cores{limit}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(sched.run, len(t["stack"]), merge, args.dir, t, args.keep_tif,
                               args.merger) for t in tiles]
        for n, f in enumerate(as_completed(futures), 1):
            print(f"[{n}/{len(tiles)}] {f.result()}", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
