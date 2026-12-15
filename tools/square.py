#!/usr/bin/env python3
"""Turn a stitched mosaic so the board sits square, its long edges horizontal.

  square.py MOSAIC_JPG OUT_JPG [--angle DEG] [--quality 95]

The camera sits slightly turned against the machine, and a board rarely lies exactly square
on the bed, so a stitched board comes out a degree or so off (1.2 degrees on the sample
card). This measures the tilt from the board's top edge, turns the whole mosaic once, and
measures the result again. Run it right after stitching, so every later step (scan2kicad.py,
the viewer, comparisons between scans) works on a square board.

The turn resamples the full-size picture once, bicubic, and fills the new corners black
(outside the scan). Memory is about twice the mosaic's RGB size (about 10 GB for 1.6
gigapixels).
"""
import argparse, os, sys, time

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from background import board_angle, load_reduced  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
CHECK_WIDTH = 6500                 # measure the tilt on a copy about this wide (~32 µm/px)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mosaic")
    p.add_argument("out")
    p.add_argument("--angle", type=float,
                   help="turn by this many degrees anticlockwise instead of measuring")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality (default 95)")
    args = p.parse_args()

    factor = max(1, round(Image.open(args.mosaic).width / CHECK_WIDTH))
    if args.angle is None:
        angle = board_angle(load_reduced(args.mosaic, factor)[0])
        print(f"board tilted {angle:+.3f} degrees", flush=True)
    else:
        angle = args.angle
    t0 = time.time()
    im = Image.open(args.mosaic).convert("RGB")
    out = im.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(0, 0, 0))
    del im
    out.save(args.out, quality=args.quality)
    print(f"turned {angle:+.3f} degrees in {time.time() - t0:.0f} s: {out.width} x {out.height} "
          f"-> {args.out}", flush=True)
    left = board_angle(load_reduced(args.out, factor)[0])
    print(f"board now tilted {left:+.3f} degrees")
    if abs(left) > 0.1:
        print("WARNING: still more than 0.1 degrees off; check the outline with "
              "scan2kicad.py --review")


if __name__ == "__main__":
    main()
