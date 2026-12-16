# boardscan

Scan a circuit board at about 4 µm per pixel with a hobby CNC machine and a DSLR.

The CNC carries the camera over the board in a grid. At each position it takes a few photos
at different heights. Those are merged into one sharp photo, and all positions are stitched
into a single image you can zoom into.

![The back of a graphics card, stitched from 224 positions](docs/board.jpg)

The back of a graphics card, 200 × 111 mm: 224 positions, 10 heights each, evened out,
cleaned of dust specks and stitched (the bare bed around it is replaced by plain grey here).

![The front of the same card, with parts up to 9.5 mm tall](docs/board_front.jpg)

The front of the same card, where parts stand up to 9.5 mm tall: a quick height map first
decided how many heights each position needed (step 5b), and every tall part comes whole from
one photo (step 6).
**[Zoom into both sides in your browser](https://cinderella-man.github.io/boardscan-images/)**,
from the whole card down to single pixels. The full-resolution images (the front 52,841 ×
31,447 px, the back 52,961 × 31,637 px) and 100% crops are in
[boardscan-images](https://github.com/Cinderella-Man/boardscan-images). More notes, research and
the logs of the work are in [docs/](docs/README.md).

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

The finishing tools (`tone_flat.py`, `wb.py`, `clean.py`, `defringe.py`, `sharpen.py`,
`field_eq.py`, `heightseams.py`, `background.py`) and the measuring tools (`quality.py`, `lens_test.py`,
`seam_audit.py`) also need:

```bash
sudo apt install python3-scipy python3-skimage python3-opencv
```

Optional, for full-resolution output: [openflexure-stitching](https://gitlab.com/openflexure/openflexure-stitching)
in a virtualenv. On Ubuntu 26.04 it also needed `python3-venv` and `libvips42t64` from apt.

## Workflow

Run everything from the repo folder. `calib.json` and `scans/` are written there, and git
ignores both. `--port` (or `BOARDSCAN_PORT`) selects the serial port, `/dev/ttyUSB0` by
default. Only one program can own the port, so disconnect your G-code sender (CNCjs etc.)
first.

**0. Before anything else: make it physically impossible to drive the lens into the board.**
**Mount the camera, lens and tubes so that even at the lowest point the Z axis can reach, the
front of the lens stays above the board and every tall part on it.** Don't leave this to
software. The scripts never go below the heights you give them, but a wrong number, a typo
in a Z value, a jog in your G-code sender or a firmware quirk can still drive Z down. At 1:1
the lens works only a few centimetres above the board, and Z will crush it without noticing.

To check, take the board out and jog Z slowly down over bare bed, as far as it goes. If the
lens gets close to the bed on the way, stop: it is already mounted too low. Otherwise
measure from the front of the lens to the bed at the bottom. That gap must be more than the
board's thickness plus its tallest part (capacitors, connectors, headers, the I/O bracket)
plus a few mm. If it isn't, mount the camera higher, or fit a stop block that keeps the Z
carriage from going lower. Then check that Z still comes down far enough for the board to be
sharp. That only works if the lens's working distance (from its front to the plane in focus)
is larger than the tallest part. If it isn't, no setup makes the scan safe: use a lens with
more working distance, or fewer extension tubes.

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
tools/grid_shoot.py shoot --start X Y --dx DX --dy DY --overlap 0.5 --out scans/card \
    --shutter 0.3 --aperture 8 --stack 0,0.4,0.8,1.2,1.6,2,2.4,2.8,3.2,3.6
```

f/8 with 0.4 mm steps is the sharpest setting found (see Notes). The 50 % overlap is there
because the kit lens on tubes is much softer towards the corners: with it, the stitch uses
only the sharper central half of each photo. With a lens that is sharp to the corners, the
default 30 % is enough and the scan takes half as long.

Ctrl-C sends a feed hold. `--resume` skips positions already on disk, and `--only r07_c05,...`
shoots just those. To choose the stack heights, first shoot one position with tall parts at
`--stack 0,0.5,1,...,5`, and look at which heights the board and the tallest parts are sharp.

**5b. Boards with tall parts.** A fixed stack climbs as high as the tallest part at every
position: one 10 mm connector means 30 heights everywhere instead of 10. Instead, map the
board first, then give each position only the heights it needs:

```bash
tools/grid_shoot.py map --start X Y --dx DX --dy DY --out scans/card-map --z0 Z
tools/stackplan.py scans/card-map --start X Y --dx DX --dy DY --overlap 0.5
tools/grid_shoot.py shoot --start X Y --dx DX --dy DY --overlap 0.5 --out scans/card \
    --shutter 0.3 --aperture 8 --stack-plan scans/card-map/plan.json
```

- `map` sweeps Z through 16 mm (`--top`) in 1 mm steps at every position of a
  30 %-overlap grid, in live view, and records how sharp each block of about 1 mm is at each
  height. That takes about 20 s a position. `--z0` is the bottom of the sweep: about 1.5 mm
  below where the board is sharp.
- `stackplan.py` places those blocks on the bed. It gives each photo the 0.4 mm steps from
  the lowest to the highest height that is sharp in its own part of the stitch: the area
  nearer its centre than any other photo's, plus 1 mm. Flat board gets a handful of shots;
  only photos with a tall part in their own part climb all the way. It prints the shots per
  photo and the time, and writes `overview.jpg` and `heights.jpg` (coloured by height) next
  to the map. It also fits the board's own focus height over the card (a smooth surface
  through every block's lowest sharp height; the sample card's front rose 1 mm from one end to
  the other) and keeps it in the plan, so that `stack.py` can line each photo's stack up with
  the shot focused on the board right there.
- **This relies on step 0.** In `map`, and in `shoot` with a plan, the camera moves
  sideways at whatever height the last stack ended on, and goes back down to z0 at the next
  position, right beside the tall parts. `--lens-gap` (from the front of the lens to the
  plane in focus, measured while the board is sharp) adds a software check on top: `map`
  then refuses a gap smaller than `--top` + 2 mm, and `stackplan.py` marks the plan unsafe,
  which `shoot` refuses, unless the gap clears the tallest part found by 2 mm. It can't see
  a part taller than the map reaches, which is why step 0 comes first.
- Each photo's stack is continuous. Shooting only around the board and around a connector's
  top (`stackplan.py --fill 0`) left flat surfaces as sharp as the full climb, but the pins
  and solder beside the connector, which slope through the skipped heights, merged blotchy.

**6. Merge, even out, clean, stitch.** Every step writes a new folder, so any of them can be
skipped or compared with the one before:

```bash
tools/stack.py scans/card                              # one sharp photo per position
tools/mosaic.py scans/card --scale 4                   # where every photo goes (mosaic.json)
tools/tone_flat.py fit scans/card                      # brightness model, from the overlaps
tools/tone_flat.py apply scans/card scans/card-1
tools/wb.py scans/card-1 scans/card-2                  # white balance from white print and bed
tools/clean.py scans/card-2 scans/card-3 --review scans/card-review   # dust specks
tools/defringe.py scans/card-3 scans/card-4            # colour fringes along white print
tools/sharpen.py scans/card-4 scans/card-5             # optional: light deconvolution
tools/mosaic.py scans/card-5 --scale 4 --overview 3000 # mosaic.jpg + labelled overview
tools/square.py scans/card-5/mosaic.jpg card-square.jpg # turn the board square
tools/background.py card-square.jpg card.jpg           # overview on a plain background
```

- `square.py` turns the mosaic so the board's long edges run horizontally. The camera sits
  slightly turned against the machine and a board rarely lies square on the bed, so it comes
  out a degree or so off (1.2 degrees on the sample card). It measures the tilt from the
  board's top edge, turns the whole mosaic once (bicubic), and measures again (-0.007 degrees
  left on the sample card). Do it before anything that measures the board; the same works on
  openflexure's full-size output, at about twice the mosaic's RGB size in memory.

- `tone_flat.py` evens out the brightness of the photos so the seams don't show. It fits,
  from the overlaps, a correction that depends on both the place in the frame and the pixel's
  own value, because on JPEGs the same darkening needs a different correction for dark and
  bright surfaces (see Notes). `vignette.py` is the older, simpler version with one factor per
  place in the frame; it is still fine for linear (RAW) images.
- `clean.py` only removes small, roughly round bright specks on the solder mask. Look at a few
  of its `--review` images (removed specks in red, untouched areas dimmed) before trusting it
  on a new board.
- `sharpen.py` is light on purpose; stronger settings bring up JPEG's block noise.

For full resolution, use openflexure-stitching. With its virtualenv active, `ofs_prep.py`
converts the scan and prints the command to run:

```bash
python tools/ofs_prep.py scans/card scans/card-ofs
```

Its `--stitch_dzi` output opens in [tools/viewer.html](tools/viewer.html) (OpenSeadragon)
from any HTTP server.

`grid_stitch.py` places the photos instead of openflexure, with the stage's grid as a prior:
phase correlation in patches of every overlap, then one least-squares solve in which every
photo is also pulled towards the line through its neighbours on the stage's grid, so a photo
whose overlaps show little (bed) falls back to where the grid puts it. It writes openflexure's
`out/OFMTileConfiguration.txt` with links to the same photos, so the next steps run on its
folder unchanged:

```bash
tools/grid_stitch.py scans/card-ofs scans/card-grid
tools/heightseams.py scans/card-grid scans/card-grid/out/card-seams.jpg --map scans/card-map
```

On the sample card it ties openflexure on the back and fits the front's overlaps better, but
gives no fewer badly broken seams on the front (see Notes), so the published pictures still use
openflexure's placement.

`frame_warp.py` measures the bend that every photo shares (lens distortion, the camera's slight
tilt) from a scan's overlaps and resamples the photos to take it out. Place warped photos with
`grid_stitch.py` (openflexure put them a few px off the board):

```bash
tools/frame_warp.py fit scans/card-ofs --out scans/card-warp.json
tools/frame_warp.py apply scans/card-ofs scans/card-ofs-warped --warp scans/card-warp.json
tools/grid_stitch.py scans/card-ofs-warped scans/card-grid
```

A lens is sharpest in the middle of its frame, so a stitched scan goes sharp and soft again in
a grid. `field_eq.py` measures how much detail each place in the frame loses, from the scan's
own overlaps (the same board seen at two places in two frames), and takes it out of every
photo: a gain per frequency and orientation that grows towards the frame's edges, applied only
where a frequency stands above the noise, so flat surfaces don't get grainier. Stitch as before
and compose from the corrected photos with `heightseams.py --photos`:

```bash
tools/field_eq.py measure scans/card-ofs scans/card-field-measured.npz
tools/field_eq.py fit scans/card-field-measured.npz --out scans/card-field.npz
tools/field_eq.py apply scans/card-ofs scans/card-ofs-eq --fit scans/card-field.npz
tools/heightseams.py scans/card-ofs scans/card-ofs/out/card-seams.jpg --map scans/card-map --photos scans/card-ofs-eq
```

On the sample card, detail at the corners of the part of each photo the stitch uses kept only
about 0.6 of the centre's contrast at 0.2 cycles/px, and much less along the radius than around
it (astigmatism). A fit from one side corrected the other as well as its own. In the stitched
scan, detail 1,400-1,800 px from its photo's centre went from 0.77 to 1.00 of the centre's on the
front and from 0.80 to 1.03 on the back, with grain on the flattest surfaces within 5 %. The
loss is the lens's, so a fit can be reused for other scans with the same lens, aperture and
magnification. About 7 s per photo per process, 0.6 GB each.

openflexure takes each pixel from the nearest photo, and on a board with tall parts that cuts
some of them (see Notes: neighbouring photos see a tall part up to 0.65 mm apart).
`heightseams.py` keeps openflexure's positions and chooses each pixel's photo again: every tall
part comes whole from one photo, and the seams run on the board around it.

```bash
tools/heightseams.py scans/card-ofs scans/card-ofs/out/card-seams.jpg --map scans/card-map
tools/heightseams.py scans/card-ofs scans/card-ofs/out/card-seams.jpg --overlaps
tools/seam_audit.py scans/card-ofs scans/audit       # how far apart photos are along the seams
```

- `--map` takes the parts more than `--tall` mm (2.5) above the board from the height map of
  step 5b. On the sample card's front, 165 of 169 such parts came whole from one photo. On a
  board crowded with ~1 mm parts (memory, MOSFETs, SOT-23s) use `--tall 1.0`: on the sample
  card's front it took 224 of 232 parts whole and cut the seam points 25 px or more apart from
  596 to 474 (50 px or more: 43 to 30), and side by side it removed visible steps without
  softening anything (see Notes).
- `--overlaps` needs no map. For every two neighbouring photos it tries each height from 0 to
  5 mm and keeps, per pixel, the one where the overlap agrees best; parts `--min-height` mm
  (0.8) and up count. On the sample card's back it found the screws, capacitors and pin stubs,
  and seam points 25 px or more apart went from 197 to 45 (the rest are on the bed and
  stickers; re-audited with the fixed `seam_audit.py` below, 10 are left). On its front the flat board itself disagreed by up to about 20 px between
  neighbouring photos and the whole board read as tall, so the front used the map.
- With 50 % overlap a photo is sure to hold only parts up to about half its size. A bigger part
  with one flat top (a choke) is cut where the two photos agree, with the second one moved to
  line the top up; one that isn't flat (a connector, its legs sloping to the board) keeps
  ordinary seams. `--plan` draws the choice, `--save` keeps it for `seam_audit.py --labels`.
- `--photos DIR` takes the pixels from another folder with the same photos processed further
  (`field_eq.py apply`), while every decision (the photo choice, a big part's shift) is still
  made on the originals. Composed straight from sharpened photos, the cut through the sample
  card's choke L6 moved and ran through its printed label.
- `--blend MM` evens out brightness and colour across the seams. Two neighbouring photos can
  differ by a few grey levels at the same spot (shiny parts, the out-of-focus bed), and a hard
  seam shows that as a step. Each photo's low frequencies are blended over MM mm on each side of
  every seam, while the detail still comes from one photo, so nothing doubles where the photos
  disagree. On the sample card, 0.5 mm took the median brightness step across seams on flat
  surfaces from 3.3 to 1.4 grey levels on the front and from 3.2 to 1.4 on the back (two points
  the same distance apart elsewhere differ by 1.0), and the bed's photo-sized patches fade into
  shading. It moves nothing, so `seam_audit.py`'s numbers don't change. At the canvas's left
  and right edges, where the turned board leaves strips narrower than the blend, a faint band
  can remain on the bed.
- `seam_audit.py` phase-correlates the two photos at points every 0.4 mm along every seam and
  maps the offsets: a few px is registration noise, tens of px is a part cut in two. Audits
  made before 16 December 2026 are off: OpenCV 4.10's `phaseCorrelate(a, b, window)`
  multiplies `a` and `b` by the window in place, and the audit passed views into its cached
  photos, so later points were measured on photos already darkened around earlier ones (the
  back's points 25 px or more apart: 45 then, 10 now). The window is applied to copies now.

The stitch comes out as tilted as the board was, so square it too, into a new file, and make
the zoomable tiles from that (openflexure's own tiles are JPEG quality 75; quality 90 shows
visibly less blocking in the dark solder mask):

```bash
tools/square.py scans/card-ofs/out/card-seams.jpg scans/card-ofs/out/card-square.jpg
python -c "import pyvips; pyvips.Image.new_from_file('scans/card-ofs/out/card-square.jpg', \
  access='sequential').dzsave('scans/card-ofs/out/square_q90', tile_size=254, overlap=1, \
  suffix='.jpg[Q=90]')"
```

**Measuring.** `tools/quality.py` puts numbers on a scan. `sharp` measures every 0.5 mm block
that ends up in the stitch, `compare` two scans of the same board on the same board locations,
`seams` the lightness steps where the stitch switches photos (CIE ΔL*, about 1 is just
visible), `colour` the white balance of the white print and the bed, `noise` the noise in the
smoothest areas. `tools/lens_test.py` compares lenses: it moves one flat spot of the board into
the centre, the edges and the corners of the frame and reports how sharp each is relative to
the centre, with a 100 % contact sheet.

`tools/snap.sh` takes a single photo and prints a sharpness score, which helps when focusing.
Set `BOARDSCAN_HOST` to run it from another computer over ssh.

**7. Into KiCad.** `scan2kicad.py` turns the mosaic of one side into a KiCad board file to
work on (KiCad 7 or later; it writes the file itself, so KiCad isn't needed to run it):

```bash
tools/scan2kicad.py card-square.jpg card.kicad_pcb --um-per-px 16.04 --fingers --ocr \
    --review card-check.jpg
tools/scan2kicad.py back-square.jpg back.kicad_pcb --side back --um-per-px 16.04 --fingers --ocr
```

Give it a squared mosaic (`square.py`); it warns if the board is tilted.

It puts in the board outline on Edge.Cuts (where the board ends and the bed begins), round
holes as circles on Edge.Cuts, the scan itself at true size as a reference image to trace
over (on a layer of its own, Scan, so it can be hidden or faded with the Appearance panel's
Images opacity), and with `--ocr` every reference designator it can read in the silkscreen,
as text on F.Fab or B.Fab where it is printed. A back-side scan is mirrored and goes on the B
layers, so it sits where KiCad shows the underside. Everything found is also written to a
JSON file next to the board. `--ocr` needs RapidOCR, best in a virtualenv of its own (about
400 MB installed, CPU only; it has OpenCV, NumPy and Pillow, so `scan2kicad.py` runs in it):

```bash
python3 -m venv venv-ocr && venv-ocr/bin/pip install rapidocr onnxruntime
venv-ocr/bin/python tools/scan2kicad.py card-square.jpg card.kicad_pcb --fingers --ocr --traces
```

- **Scale.** `--um-per-px` is the mosaic's scale (4 x the tile scale for `mosaic.py`'s
  `--scale 4`). `--fingers` measures it instead from the PCIe card-edge fingers, which are
  exactly 1.00 mm apart; it is printed either way. `--size-mm` fits each axis to a known board
  size, for example from `grid_shoot.py find`. Prefer the fingers. On the squared back of
  the sample card the two agree (fitted to the machine's 200.16 x 111.41 mm, the mosaic is
  15.862 µm/px across and 15.858 down; the fingers say 15.863), but on the front a power
  connector stands about 1 mm past the edge, so the outline is bigger than the machine's
  edge-to-edge size and fitting to it skews the scale by about 1 %. Both sides' fingers agree
  to 0.04 %. (Measured on the tilted mosaic the card looked 2.8 % too tall: a 1.2 degree
  tilt adds about 4 mm to a 200 mm board's height.) The fingers are looked for on the board
  only, as the gold band with the clearest 1 mm period, and a result more than 5 % from
  `--um-per-px` is reported and ignored: on the white-balanced front the widest gold band
  had been a yellowish strip of bed, which gave 0.88 mm.
- **Which mosaic.** Board geometry differs between mosaics of the same photos, because each
  stitch solves the photo positions again. On the sample card's front, at the fingers' scale,
  `mosaic.py` on the merged (raw) photos came out 201.1 mm wide, openflexure's full-size
  stitch 202.7 and `mosaic.py` on the finished photos 205.0, against 200.15 measured by the
  machine. So build the KiCad board from the squared mosaic of the merged photos, and keep
  the finished one for looking at.
- **Reading designators.** RapidOCR runs PaddleOCR's PP-OCR models: a text detector finds
  each label as a whole line, a recogniser reads it, and a small classifier turns upside-down
  text. Each 2000 px tile is read as it is and turned 90 degrees, for labels printed across.
  Then a reading only counts as a designator if it is bright light print on dark mask (which
  drops part markings such as "K72" on a transistor, or an inductor's "R22") and has a known
  prefix and a number. In the number only O->0 and I, L->1 are swapped, only when it already
  has a real digit; a trailing letter is dropped (usually a neighbouring outline, "RS8L"), and
  a number can't start with 0. Wider swaps (S->5, B->8, G->6) turned printed words into false
  designators, so they are left out.
- **How well it reads**, checked label by label against the back of the sample card: 119
  designators read, 110 right (92 %). Tesseract, which this used before, read 82 with 59
  right (72 %): it split labels at the wide gaps between silkscreen letters ("C19" for C197),
  read texture as text ("C4" on traces), and confused RS10 with R510. RapidOCR's remaining
  errors are mostly labels cut short ("C319" for C3197) and the odd wrong digit ("C2227" for
  C3227), so treat the designators as a draft to check.
- **Traces** (`--traces`). Under black solder mask a trace isn't a different colour; it is a
  bump of about 0.03 mm in the mask, and its top catches the side lamp as a narrow bright
  band. A ridge filter for each routing angle (0, 45, 90, 135 degrees), long along the line
  so grain and dust average out, brings the bands out; the strongest pixel across each band
  is its centre line, small gaps are bridged along the line, and anything near silkscreen,
  pads or parts is left out. On a bundle of the sample card's front it drew almost every
  trace, at 16 µm/px better than at 8 (223 against 129 mm of a patch), and nothing on dust,
  fibres or silkscreen. They go in as unconnected tracks (no nets), 0.1 mm wide: traces seen
  in the scan, not checked wiring. Light from four sides (photometric stereo) would show them
  much more cleanly than one side lamp.
- **What it isn't.** It is a first step toward tracing a board, not a schematic. A scan shows
  the two outer layers only, and nothing under parts; inner layers, buried vias and
  connections under BGAs can't be photographed.

**7b. Both sides, parts and nets.** `scan2kicad.py` handles one side at a time.
`board2kicad.py` puts both sides into one board: the outline and holes, the back mirrored onto
the front, every part as a footprint from KiCad's library, the copper of both outer layers with
the vias, and nets joined from whatever touches. `board2sch.py` then makes a first schematic,
each part as a symbol and each connected pin labelled with its net. Their inputs come from
`register_sides.py`/`find_holes.py`, `find_parts.py` and `find_copper.py`. How it all fits, how
to run it and how far it got on the sample card is in [docs/kicad.md](docs/kicad.md). In short:
the parts and their footprints come out well, while the nets stay small pieces, because copper
pours don't show through black solder mask and traces vanish under parts and into vias. The
sample card's board and schematics are in
[boardscan-images](https://github.com/Cinderella-Man/boardscan-images/tree/main/kicad).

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

**Tall parts show at the seams.** Neighbouring photos see tall parts in different places, so
averaging overlaps shows them twice and a hard seam cuts them. `mosaic.py` takes each pixel from
the photo that saw it most head-on, with a 6 px soft seam; openflexure-stitching uses hard
seams. The main cause is the merging, not the viewing angle: `stack.py` lines every shot of a
stack up with one reference shot, and that enlarges whatever is above the reference's focus
height by about 1 % per mm, around the middle of each photo. Measured on the sample card: an
8.5 mm choke sat 165 px (0.65 mm) apart in two photos 7.6 mm apart, and 260 px apart in two
photos 12 mm apart; 2 mm capacitors 40 to 60 px. Merging without that alignment
(`focus-stack --no-transform`) puts tall parts where they belong, but the camera shifts
sideways a little at every Z step and the merge smears badly, so `heightseams.py` (step 6)
takes each tall part whole from one photo instead.

**The reference shot sets each photo's scale.** `stack.py` used to line every stack up with its
lowest shot. With a stack plan (step 5b) the lowest shot sits at a different height in every
tile (0 to 2.8 mm below the board on the sample card's front), so each merged photo had a
different scale: fitted from the seams, the tiles' scales spread over 1.95 % (standard deviation
0.48 %), following the first shot's height at about 0.7 % per mm (correlation 0.84). That is up
to 30 px of mismatch at the edge of an overlap, and it was most of why the front's seams were
worse than the back's (top 10 % of seam points 18 px apart, against 6). Resizing the finished
photos afterwards only half worked, because the stitcher then placed them less consistently.
Lining each stack up with the shot focused on the board instead (now the default, `--reference
board`) cut the slope of the offset along the four worst seams by 60-95 %. It also gives every
photo the board's own scale, so the camera calibration holds for the merged photos too (lined
up with a shot below the board, they had come out about 1 % larger than calibrated). Merging
the whole front again this way cut the scale mismatch along its seams by two thirds (slope rms
0.0037 to 0.0012, audited with the fixed `seam_audit.py`), but the seams overall got no better
(points 25 px or more apart: 666 against 596; 50 px or more: 95 against 43), and the published
front is still the first merge (recomposed with `heightseams.py --tall 1.0` as front v2, see
below). The photos sat further off the stage's grid too (median 17.8 px
against 10.9, up to 74 px), and that turned out to be the photos, not openflexure: placed with
the grid as a prior (`grid_stitch.py`) they sit just as far off. The board lies about 1 mm
higher at one end of the card (fitted to the height map), and with one reference height for
every stack the photos come out about 1 % larger where the board is higher, nearer the lens: the
X step is 15 px shorter than average in the top rows and 12 px longer in the bottom ones. The first merge
(each stack lined up with its own first shot, which the plan set per photo) shows no such drift,
nor does the back.

So `--reference board` now takes, in every photo, the shot nearest the board's height *there*,
from the plan's board surface (fitted from the map for older plans; `--reference board-global`
keeps the one height). Merged that way (front v3), the drift is gone (the X step within 4 px from
row to row, no trend), and the photos sit 5.5 to 5.8 px (median) off the stage's grid, closer than any
scan before (10.9 for the first merge, 17.8 for v2). The shots are 0.4 mm apart, so a photo's
reference can still sit up to 0.2 mm off the board, and its scale follows that at 0.85 % per
mm (fitted from the overlaps, correlation 0.83). `stack.py --board-scale 0.0085` enlarges each
merge by that much and takes it out: seam slope rms 0.0021 without, 0.0015 with (first merge
0.0037). The seams, though, are still not better where it counts: points 25 px or more apart
714 against the first merge's 596, 50 px or more 59 against 43 (`grid_stitch.py`'s placement;
openflexure's 804 and 89), while the bulk is better (median 4.1 px against 5.1, 10 px or more
1769 against 2168). Again almost all of the far-apart points are parts about 1.2 mm tall (next
paragraph), and at ten seam spots drawn at random the two stitches look the same. So the
published front is still the first merge (as front v2, with `--tall 1.0`); v3 is the one with the
right geometry (one scale, every photo where the stage put it).

**Placing the photos with the stage's grid as a prior** (`grid_stitch.py`) fits the overlaps
better than openflexure: predicting each pair of photos' measured offset from the solved
positions, median 2.4 px against 4.4 on the published front's photos, and 4.0 px held out
(left out of the solve, five folds). The X drive's backlash shows as an offset of every other
row of the serpentine scan, about 6 px (24 µm). On the back the seams come out the same as with
openflexure (median 2.9 px, points 25 px or more apart 13 against 10). On the front they don't
get better where it counts. Almost all seam points 25 px or more apart are parts about 1.2 mm
tall cut by a seam: the offset runs along the line between the two photos' centres, as
stacking's enlargement predicts, by about 1 % of that distance per mm of height. Placing the
board exactly leaves those parts their full 30 px, where openflexure's placement settles a few
px towards them (seam points 3 to 8 px apart the other way along that line: 1532 against 910),
so it shows fewer of them. With `heightseams.py --tall 1.0` instead of 2.5, so that the seams go
around ~1 mm parts too, the published front's points 25 px or more apart drop from 596 to 474
and those 50 px or more from 43 to 30. At eight of the published front's worst seam points
drawn at random, three lost a visible step and the rest look the same or show a raised part
whole from one viewpoint instead of two halves; the 42 mm GPU, too big for one photo, keeps
plain seams. That is the published front v2 (boardscan-images, release graphics-card-front-v2).
With `--blend 0.5` on top, it and back v3 became v4, both sides in one version (release
graphics-card-v4), and with every photo's off-axis softness taken out (`field_eq.py`), v5
(release graphics-card-v5).

**Seams are sharpest where they are.** Moving each seam, within a few mm, to where the two
photos agree best (dynamic programming over their difference) cut the front's far-apart seam
points further, to 378 with a 3 mm band, but side by side the moved strips were visibly softer.
The same spot seen farther from one photo's centre than from the other's has less fine detail:
about 20 % less when 4 mm farther, about 40 % less at 8 to 12 mm (median over 13,000 blocks of
overlapping photos). Cutting halfway between photo centres takes every spot from the photo that sees it
most nearly head-on, which is also its sharpest view, so seams are better left there; with
a band of 1 mm or less the routing gained nothing. It also gained nothing on front v3 or on the
back, and isn't in the tools.

**Every photo is bent the same way, a little.** Inside an overlap the offset between two photos
isn't constant: it varies by 1.9 px rms on the back and 2.4 on the front, and one warp shared by
every frame (`frame_warp.py`, a polynomial of degree 2 and 3 in the position in the frame)
explains half of that. It reaches 8 to 11 px at the frame's corners, but only 2 to 3 px within
the middle half of the frame, which is all a photo gives the stitch. Fitted on one side of the
card it does two thirds as well on the other (the back's spread: 1.95 px rms, 0.95 with its own
fit, 1.04 with the front's), so it is mostly the camera. Warped and placed with
`grid_stitch.py`, the seams' slope about halves (back 0.0011 to 0.0006, front v3 0.0016 to
0.0007) and seam points off across the line between the photos' centres drop by about a
fifth. Points 25 px or more apart don't change (back 13 to 18 against 10, front v3 689 against
714: tall parts again), and side by side at ten random seam spots on each side the stitches look
the same, so the published pictures don't use it.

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
`align_image_stack` plus `enfuse`. It keeps every aligned shot as 32-bit floats, about 12
bytes per pixel per shot (7 GB for 26 shots of 24 MP), so `stack.py` starts a merge only when
its stack fits in what the running merges leave of the free memory, and gives it a share of
the cores from the merges running at that moment. A 35-shot stack then gets most of the
machine to itself, while the small stacks of per-photo plans (step 5b) merge side by side.
Splitting the cores by `--jobs` in advance had left most of them idle while the big stacks
ran two or three at a time.

**The kit lens is 4-5x softer in the corners than in the centre.** Measured with the same
spot of the board moved from the centre of the frame to a corner, at f/5.6, f/8 and f/11 alike
(f/11 also loses about 40 % in the centre to diffraction). With 30 % overlap the stitch still
used each photo out to 35 % of the frame from its centre. With 50 % only to 25 %, and the
softest tenth of the stitched image became 37 % sharper.

**The steps between photos came from the camera's tone curve.** `vignette.py` halved them, but
almost half the seams still showed. Split by brightness, it under-corrected dark surfaces
(-6.5 L*) and over-corrected bright ones (+5.2), with mid-tones right: on JPEGs no single factor
per place in the frame can be right for both. `tone_flat.py` fits a correction that also
depends on the pixel's value. Fitted without the seam lines and scored on them, the median step
went from 1.6 to 0.37 ΔL* and stepped seams (above 2) from 46 % to 3 %.

**Dust can be removed safely if the rules are strict.** The first versions also removed the
lamp's reflection inside tented vias, the rims around via dimples, mask-opening edges and the
edge of a copper pad. What works: only specks at most 0.12 mm across, roughly round, not
strongly coloured, at least 10 px inside the solder mask and away from vias. A speck on the
board shows up again in the neighbouring photo; 79 % of 56,209 detected specks did, so they are
dust and not noise. Fibres need a different approach and are left alone.

**Colour fringes did not go away with a lateral-colour correction.** Hugin's `tca_correct`
measured red 0.04% smaller and blue 0.07% larger than green, consistently across tiles.
Applying that with `fulla` did not reduce the colour along edges; applying it inverted made
things much worse. The fringes come mostly from slightly out-of-focus edges in the stack and
from JPEG storing colour at half resolution. Shooting RAW might help. Focus-stacking each colour
channel separately did not help either. `defringe.py` desaturates the two fringe colours
(purple-blue and yellow-olive) in a narrow band at strong edges where the surroundings are
neutral, which keeps copper and gold untouched; the colour along neutral edges dropped from 5.8
to 1.0 (CIELAB chroma).

**Sharpening has a hard limit here.** At f/15 effective, diffraction removes all detail above
0.44 cycles/px. Richardson-Lucy deconvolution with the Airy pattern made fine detail 1.44x
sharper (median over the card) at 1.6x the noise; clamping each pixel to its neighbourhood's
original range stops the dark halos it otherwise leaves along white print.

**openflexure-stitching** does the same alignment as `mosaic.py`, but better engineered. It
rejects bad matches automatically, re-estimates the calibration, and writes gigapixel
output (JPEG, pyramidal OME-TIFF, DZI) in about two minutes for 130 tiles. Two workarounds
were needed for version 0.3.1, and both are described in `ofs_prep.py`. Its OME-TIFF stores
R, G and B as separate pages.

## Not done yet

- Removing fibres and grit larger than 0.12 mm, and only removing dust confirmed in two photos.
- Light that moves with the camera, or a flat-field photo of a white card at every grid
  position, to fix the brightness at the source.
- A slanted-edge (razor blade) sharpness measurement on the CNC, in lp/mm.
- Comparing the merged result with Zerene Stacker or Helicon Focus, both commercial.
- Picking `--z0` for `map` automatically (it is still read off a quick sweep by hand).
- The real nets. Copper pours don't show through black mask, so the traced board has only
  pieces of nets. A spring-loaded probe on the CNC could find every net that reaches an exposed
  pad; `probe_plan.py` plans it ([docs/probing.md](docs/probing.md)).
- `find` measures the outline along four lines through the start point; it could also
  trace the outline and skip grid positions that would show only bed.
- Approaching every position from the same direction, to cancel backlash.
- Shooting RAW in the grid (it saves JPEG only), and a RAW development step.
- Using openflexure's positions with `mosaic.py`'s soft seams at full resolution.
- Lining up a stack's shots by a shift only (no scaling), so that tall parts land where they
  belong in every photo.
- What is left of the front's far-apart seam points (~470) is parts of about 1 mm cut where
  they are too dense to keep whole one by one. Moving seams round them made the moved strips
  softer, because photos were softer away from their centres; with `field_eq.py` they no longer
  are, so seam routing is worth trying again. A finer height map (the map's blocks are 1 mm)
  could separate them.
- Homing and soft limits. On this machine the limit switches stopped a trace twice.

## License

MIT, see [LICENSE](LICENSE).
