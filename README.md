# boardscan

Scan a circuit board at about 4 µm per pixel with a hobby CNC machine and a DSLR.

The CNC carries the camera over the board in a grid. At each position it takes a few photos
at different heights. Those are merged into one sharp photo, and all positions are stitched
into a single image you can zoom into.

![The back of a graphics card, stitched from 130 positions](docs/board.jpg)

The back of a graphics card, 202 × 95 mm: 130 positions, 4 heights each, stitched into
13,917 × 6,949 px at quarter scale. The full-resolution image, 55,632 × 27,984 px
(461 MB), is in [boardscan-images](https://github.com/Cinderella-Man/boardscan-images).

![The same capacitor from one focus height and from a 4-height focus stack](docs/focus_stack.jpg)

At this magnification only about 0.5 mm of depth is sharp, so parts 1–2 mm tall need focus
stacking.

## What you need

- A GRBL-controlled CNC with a way to mount a camera on the Z axis. This was built on a
  Genmitsu 3030-PROVer MAX. Its firmware reports itself as "Grbl 1.1f / Grbl for ARM32".
  [hardware/](hardware/) has an OpenSCAD plate that bolts to its Z slider and takes a
  1/4"-20 tripod screw. A small ball head between the plate and the camera lets you level
  the camera (step 2).
- A camera that [gphoto2](http://www.gphoto.org/proj/libgphoto2/support.php) can trigger
  and read live view from. Tested with a Canon EOS 200D. The scripts use Canon EOS config
  names (`viewfinder`, `imageformat`, `shutterspeed`, ...), so other brands need small changes.
- Macro optics around 1:1. Here: EF-S 18-55 mm at 55 mm with extension tubes. Tubes with
  electrical contacts let the camera still set the aperture.
- Steady, diffuse light from the side, on its own stand, not touching the machine.
- Linux. Everything runs on the computer the camera and the CNC are plugged into.

```bash
sudo apt install gphoto2 python3-gphoto2 python3-serial python3-numpy python3-pil \
                 hugin-tools enfuse
```

Recommended for merging the focus stacks: [focus-stack](https://github.com/PetteriAimonen/focus-stack)
(MIT). It isn't in Ubuntu's archive, so build it (OpenCV's development files are about
260 MB to download):

```bash
sudo apt install libopencv-dev build-essential
git clone https://github.com/PetteriAimonen/focus-stack && cd focus-stack
make && sudo make install
```

`stack.py` uses it when it is on the PATH, and Hugin's `align_image_stack` with `enfuse`
otherwise.

Optional, for full-resolution output: [openflexure-stitching](https://gitlab.com/openflexure/openflexure-stitching)
in a virtualenv. On Ubuntu 26.04 it also needed `python3-venv` and `libvips42t64` from apt.

## Workflow

Run everything from the repo folder. `calib.json` and `scans/` are written there, and git
ignores both. `--port` (or `BOARDSCAN_PORT`) selects the serial port, `/dev/ttyUSB0` by
default. Only one program can own the port, so disconnect your G-code sender (CNCjs etc.)
first.

**1. Set up the camera.** Mode dial on M, lens on MF, stabiliser off, auto power-off
disabled, Wi-Fi off (on Canon bodies, USB control can be blocked while Wi-Fi is on).
Autofocus can't lock through extension tubes, and the camera won't fire while it's trying.
Then jog Z until the board is in focus.

**2. Level the camera. Don't skip this.** Do it before the first scan, and again whenever
the camera has moved on its mount. If the sensor isn't parallel to the board, the plane in
focus is tilted against it. At 1:1, each degree of tilt puts the two sides of a photo
0.4 mm apart in focus, which is all that f/8 keeps sharp. Focus stacking hides some of it
at the cost of extra heights, and the slight keystone it causes shows at the seams. Set by
eye, the camera here was 2.3° off.

First get close by hand. Loosen the ball head and lower the camera until the front rim of
the lens sits flat on bare bed (the rim is square to the sensor). Tighten the ball head
there. Lower it by hand, not with Z: the Z axis can crush a lens without noticing. Then jog
up over a busy part of the board until it is roughly in focus, and measure what's left:

```bash
tools/level.py
```

In about a minute it finds focus with a live-view sweep, makes two 2 mm test moves to see
which way X and Y run in the image, and takes 10 photos 0.4 mm apart. In each 0.8 mm patch,
the photo where that patch is sharpest gives its focus height. A plane through those
heights is tilted as much as the camera. It prints which way to tip the front of the lens
and by how much. Nudge it, run `level.py` again, and repeat until it says "level enough":
focus then differs by less than one 0.4 mm stack step across the frame. The directions are
machine directions: X+ is the way the camera moves when you jog X+. Describing them by
features of the board went wrong here once, because the board had been turned round while
the camera was being levelled.

`tools/level.py --scan scans/card` does the same for every position of a stacked scan, and
also reports how the board's height changes across the bed.

**3. Calibrate.** Do this after levelling, because any movement of the camera changes it.
Two 3 mm test moves with a photo each give the mm-to-pixel mapping:

```bash
tools/grid_shoot.py calibrate
```

**4. Find the board.** Put the camera anywhere over the board and run `find`. It walks out
in +X, −X, +Y and −Y, a bit under half a frame at a time, until live view shows bare bed at
the far side of the frame. Before an edge counts, it steps past it and checks that nothing
beyond it is in focus. A white label or a thick printed logo has textured board behind it,
so it gets rejected and the walk goes on. Then it prints a grid that covers the board, with
2 mm to spare on every side. On the sample card it took under 2 minutes, and the edges
agreed with measurements from the photos to within 0.3 mm:

```bash
tools/grid_shoot.py find                            # prints --start/--dx/--dy, saves find.json
tools/grid_shoot.py plan  --start X Y --dx DX --dy DY   # photo count and time, no motion
tools/grid_shoot.py trace --start X Y --dx DX --dy DY   # drive the outline slowly, no photos
```

`find` assumes a bare metal bed: it looks for regions that are bright, grey and smooth.
Solder mask is dark and slightly tinted, gold and copper are saturated, and print and parts
are full of edges. The bed is also out of focus, because it lies below the board. A silver
region only counts as bed if it touches the frame border on the side being walked towards,
so labels, holes and white print inside the board are ignored. Next to an edge that stands
off the bed, the bed can lie in the board's shadow, too dark to pass as silver. So the edge
is placed where in-focus detail stops, if that comes before the silver starts. On the
sample card this mattered at the PCIe fingers, whose gold blurs into the shadow below them.
Their tips had been cut off in earlier scans. It measures the outline
along the four walk lines only, so a part sticking out elsewhere (a connector, say) needs a
manual check or a larger `--margin`. On a different bed (wood, a spoilboard) the
thresholds in `bed_mask()` will need adjusting. `edge --at X Y --dir x+` still finds a
single edge by stepping from the bed towards the board.

Watch the trace with a hand on the E-stop. It checks that the lens clears every part and
that the machine reaches both ends.

**5. Shoot.** `--stack` takes one photo per Z offset, in mm *above* the focus height. Z only
ever moves up from there, and comes back down before each XY move.

```bash
tools/grid_shoot.py shoot --dx -197 --dy 92 --out scans/card --shutter 1.3 --aperture 16 \
    --stack 1,1.75,2.5,3.25
```

Ctrl-C sends a feed hold. `--resume` skips positions already on disk, and `--only r07_c05,...`
shoots just those. To choose the stack heights, first shoot one position with tall parts at
`--stack 0,0.5,1,...,5`, and look at which heights the board and the tallest parts are sharp.

**6. Merge and stitch.**

```bash
tools/stack.py scans/card --jobs 3                   # one sharp photo per position
tools/mosaic.py scans/card --scale 4 --overview 3000 # mosaic.jpg + labelled overview
```

To even out the brightness across each photo (see Notes), measure the falloff from the
first mosaic's overlaps, apply it, and stitch again:

```bash
tools/vignette.py measure scans/card
tools/vignette.py apply scans/card scans/card-flat
tools/mosaic.py scans/card-flat --scale 4 --overview 3000
```

For full resolution, use openflexure-stitching. With its virtualenv active, `ofs_prep.py`
converts the scan and prints the command to run:

```bash
python tools/ofs_prep.py scans/card scans/card-ofs
```

Its `--stitch_dzi` output opens in [tools/viewer.html](tools/viewer.html) (OpenSeadragon)
from any HTTP server.

`tools/snap.sh` takes a single photo and prints a sharpness score, which helps when focusing.
Set `BOARDSCAN_HOST` to run it from another computer over ssh.

## Notes

These are things that were not obvious, found while scanning the first board.

**This machine's firmware sends `ok` before a move has finished**, even for a `G4` dwell,
which stock GRBL uses as a sync point. `grid_shoot.py` polls `?` until the controller reports Idle *at
the target position*. CNCjs does not lock the serial port, so the script checks `/proc` for
other programs using it. The CH340 adapter occasionally reports data ready and then
returns nothing. pyserial raises an exception for that, and the script retries.

**Live-view frames lag after a pause.** After the camera has been idle, the first two
frames it hands out still show the old position. With small steps this goes unnoticed,
because neighbouring frames look alike. With half-frame steps, every measurement landed one
position behind. `live_frame()` now drops five frames and keeps the sixth. Live view also
renders colour differently from the photos: the bare bed came out at 5–10% saturation
in live view against 2–6% in photos, so tune `bed_mask()` on live-view frames, not photos.

**Vibration was not a problem.** Live view keeps the mirror up, and the machine stands
still during the exposure. A 1/6 s and a 1.3 s exposure were equally sharp. Waiting 1.5 s
after each move was enough.

**Focus was the problem.** The first full scan was focused 1.75 mm below the board, and it looked fine
until viewed at 100%. A sweep in 0.5 mm steps showed the board sharpest at +1.5 to +2 mm
and the tallest capacitors at +3 mm. At about 1:1, f/16 acts like f/32 and diffraction
softens everything a little. With focus stacking, there's no reason to stop down that far.
At one position, a 6-height stack at f/8 scored 2.2× sharper on the flat board and 2.6× on
a capacitor top than the same stack at f/16, and 100% crops agree. f/8 keeps only about
0.5 mm sharp per shot, so it needs steps of 0.4 mm or less.

**The camera was 2.3° off level, and it mattered.** Measured from a stacked scan with
`level.py --scan`, focus differed by 0.63 mm between the top and bottom of every photo. In
the lowest frames the bottom edge fell below the lowest stack height and came out soft.
Resting the lens rim on a flat box got it to 1.6°. Three nudges, one of them the wrong
way, brought one spot's reading to 0.75° and 0.34°. Over every position of the next scan,
though, it read 1.3° and 0.7°, so a single spot is not enough to go by. That is 0.75 mm
corner to corner, which one extra stack height covers.

**Machine positions alone are not good enough for stitching.** Tiles placed by stage
position were off by about 2 mm on average and up to 4 mm, because two 3 mm calibration
moves don't measure scale and rotation precisely. Matching every overlap and solving for all positions together fixes
it. openflexure-stitching, fitted over the whole 200 mm scan, measured a camera rotation of
−1.2° where the short calibration gave +0.6°.

**Tall parts show at the seams.** Neighbouring photos see tall parts from different angles,
so averaging overlaps shows them twice. `mosaic.py` takes each pixel from the photo that
saw it most head-on, with a 6 px soft seam. openflexure-stitching uses hard seams, which
can cut lettering on tall parts in half.

**Each photo is darker in the middle and at the bottom than at the edges.** With the light
coming from one side and the lens a few centimetres above the board, the lens shades the
board under it. Together with ordinary vignetting, this showed up as a brightness step at
every row of photos. Averaging all tiles to estimate the falloff failed, because the
board's own pattern dominated the average. Comparing the same board spot in two
overlapping photos works, because the content cancels. `vignette.py` fits that falloff
(here: edges 1.2–1.6× brighter than the centre) and divides it out, which removes most of
the steps. Some remain, because the lamp stays put while the camera moves, so part of the
shading changes from one position to the next.

**focus-stack merges sharper than enfuse, and faster.** Merged from the same shots, the
sample card came out sharper in 99 % of its 1 mm cells, by a median 1.21x (1.7x in the best
tenth), and the softest tenth of the stitched image 1.8x sharper. Noise stayed the same, and
there are no halos where tall parts meet the board. It took 12 s a stack against 45-50 s for
`align_image_stack` plus `enfuse`. It needs about 5 GB of memory per 24 MP stack of 9-10
shots, so `stack.py` lowers `--jobs` to what fits in free memory.

**Colour fringes did not go away with a lateral-colour correction.** Hugin's `tca_correct`
measured red 0.04% smaller and blue 0.07% larger than green, consistently across tiles.
Applying that with `fulla` did not reduce the colour along edges; applying it inverted made
things much worse. The fringes come mostly from slightly out-of-focus edges in the stack and
from JPEG storing colour at half resolution. Shooting RAW might help.

**openflexure-stitching** does the same alignment as `mosaic.py`, but better engineered. It
rejects bad matches automatically, re-estimates the calibration, and writes gigapixel
output (JPEG, pyramidal OME-TIFF, DZI) in about two minutes for 130 tiles. Two workarounds
were needed for version 0.3.1, and both are described in `ofs_prep.py`. Its OME-TIFF stores
R, G and B as separate pages.

## Not done yet

- Comparing the merged result with Zerene Stacker or Helicon Focus, both commercial.
- A `sweep` command that picks the focus height and stack offsets automatically.
- `find` measures the outline along four lines through the start point; it could also
  trace the outline and skip grid positions that would show only bed.
- Approaching every position from the same direction, to cancel backlash.
- Shooting RAW in the grid (it saves JPEG only), and a RAW development step.
- Using openflexure's positions with `mosaic.py`'s soft seams at full resolution.
- Homing and soft limits. On this machine the limit switches stopped a trace twice.

## License

MIT, see [LICENSE](LICENSE).
