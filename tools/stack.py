#!/usr/bin/env python3
"""Merge focus-stack shots (grid_shoot.py shoot --stack) into one sharp photo per tile.

  stack.py DIR [--jobs 4] [--only r07_c05,...] [--keep-tif]

Needs align_image_stack (from Hugin) and enfuse on the PATH. For each tile:
  1. align_image_stack aligns the shots to the first one and corrects the small change in
     magnification between Z heights (-m). The result keeps the first shot's geometry, so
     the grid calibration and mosaic.py still apply.
  2. enfuse keeps, pixel by pixel, the shot with the most local contrast (the sharpest).
The result is DIR/rRR_cCC.jpg, the name a plain shoot would give, so mosaic.py picks it up.
"""
import argparse, json, os, shutil, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image

# The usual enfuse settings for focus stacks: ignore exposure and saturation, weight only local
# contrast, and take each pixel from one shot (--hard-mask) instead of averaging (no halos).
ENFUSE = ["enfuse", "--exposure-weight=0", "--saturation-weight=0", "--contrast-weight=1",
          "--hard-mask", "--contrast-window-size=9", "--gray-projector=l-star"]


def merge(d, tile, keep_tif):
    out = os.path.join(d, tile["file"])
    shots = [os.path.join(d, s["file"]) for s in tile["stack"]]
    tmp = tempfile.mkdtemp(prefix="stack_", dir=d)
    t0 = time.time()
    try:
        subprocess.run(["align_image_stack", "-m", "--use-given-order",
                        "-a", os.path.join(tmp, "a_"), *shots],
                       check=True, capture_output=True, text=True)
        aligned = sorted(os.path.join(tmp, f) for f in os.listdir(tmp) if f.endswith(".tif"))
        fused = os.path.join(tmp, "fused.tif")
        subprocess.run(ENFUSE + [f"--output={fused}", *aligned],
                       check=True, capture_output=True, text=True)
        Image.open(fused).convert("RGB").save(out, quality=95)
        if keep_tif:
            shutil.copy(fused, out[:-4] + ".tif")
        return f"{tile['file']}: {len(shots)} shots merged in {time.time() - t0:.0f} s"
    except subprocess.CalledProcessError as e:
        return f"{tile['file']}: FAILED ({e.cmd[0]}): {(e.stderr or '').strip()[-300:]}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir")
    p.add_argument("--jobs", type=int, default=4, help="tiles merged in parallel")
    p.add_argument("--only", help="comma-separated tiles, e.g. r07_c05")
    p.add_argument("--keep-tif", action="store_true", help="also keep the fused TIFF")
    args = p.parse_args()

    man = json.load(open(os.path.join(args.dir, "tiles.json")))
    tiles = [t for t in man["tiles"] if t.get("stack")]
    if args.only:
        wanted = {n.strip().removesuffix(".jpg") for n in args.only.split(",")}
        tiles = [t for t in tiles if t["file"][:-4] in wanted]
    print(f"merging {len(tiles)} stacks with {args.jobs} jobs", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(args.jobs) as pool:
        for n, f in enumerate(as_completed(pool.submit(merge, args.dir, t, args.keep_tif)
                                           for t in tiles), 1):
            print(f"[{n}/{len(tiles)}] {f.result()}", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
