# Overnight 2026-12-14/15: making the board scans better

Work done overnight on two scans of the back of the graphics card: board4 (30 % overlap, shot
in the evening) and board5 (50 % overlap, finished 23:57). Everything here was measured, not
guessed; the numbers come from the tools described in "How quality is measured now". A
selection of the pictures is shown below.

## In short

- **The biggest win is the brightness fix.** The leftover steps between photos came from the
  camera's JPEG tone curve, not from the lamp. A tone-aware flat field fitted from the overlaps
  takes the median step at the seams from 1.4-1.6 to 0.4-0.6 ΔL* (below what the eye sees),
  and the visibly stepped seams from 36-46 % to 3 %.
- **50 % overlap works:** the soft photo edges no longer reach the stitch; the softest tenth of
  the image is 37 % sharper than with 30 %, and the capacitor that was soft in board4 is crisp.
- **focus-stack replaced enfuse** (committed): sharper almost everywhere, 4x faster.
- **Dust specks are removed automatically**, about 20,000 per photo, conservatively: vias,
  their reflections, pads, print and edges are left alone, and 79 % of the specks are found
  again in the neighbouring photo, so they really are on the board. Fibres are not removed yet.
- **Colour:** white balance from the board's own white and grey surfaces (now neutral to within
  0.3 a*/b*), and the purple/yellow fringes along white print are suppressed.
- **Light sharpening** at the end: 1.44x sharper detail, no halos, 1.6x the noise.
- **New measuring tools**, so improvements are numbers, not impressions: `quality.py` for scans,
  `lens_test.py` for lenses.
- **The full-resolution result** with everything applied is set up side by side with board5
  as processed before tonight, in the zoomable viewer (see "Where everything is").

## How quality is measured now

Before tonight we only had "look at it" and a sharpness score on one spot. Now there are two
tools (in `tools/`, not committed at the time):

- **`quality.py`** measures a finished scan:
  - `sharp`: sharpness of every 0.5 mm block **that actually ends up in the stitched image**
    (each block taken from the photo whose centre is nearest, as the stitchers do), plus how
    it falls off with distance from the photo's centre;
  - `compare A B`: the same board locations in two scans of the same card, so the board's
    content cancels out (median ratio, how many cells got better or worse, a red/green map);
  - `seams`: the lightness step where the stitch switches from one photo to the next, as
    CIE ΔL* (about 1 is just visible, 3 clearly), measured on a band around the seam line;
  - `colour`: the colour of surfaces that should be neutral (white print, labels, the bare
    bed) as CIELAB a*/b*, and how much it varies between photos;
  - `noise`: high-pass noise in the smoothest tenth of each photo.
- **`lens_test.py`** compares lenses: it moves the same flat spot of the board into the
  centre, the edges and the corners of the frame, shoots each at 7 heights and reports
  sharpness relative to the centre, plus a 100 % contact sheet. Tested offline on tonight's
  shots (it reproduced the 4.5x corner softness); its first live run is the 18-55 baseline.

Sharpness here is the squared Laplacian divided by the block's variance. It is only
meaningful for the same content (that is why `compare` and `lens_test` exist), and noise or
over-sharpening raise it too, so every result below was also checked by eye at 100-200 %.

The research note on measuring quality, dust removal, deconvolution and seamless mosaics is
in [research/image-quality.md](../research/image-quality.md).

## Results

### 1. 50 % overlap: the soft photo edges are no longer used

The lens is 4-5x softer near the corners of the frame than in the centre (measured
yesterday evening, same spot moved around the frame). With 30 % overlap the stitch still
used each photo out to 35 % of the frame from its centre; with 50 % only to 25 %.

| Same board locations, both merged with focus-stack | board4 (30 %) | board5 (50 %) |
|---|---|---|
| Area of each photo used in the stitch | 51 % | 28 % |
| Sharpness in the softest tenth of the stitch | 3.13 | **4.30 (+37 %)** |
| Sharpness of the outermost part used (0.4-0.6 from the centre) | 19 (centre 35) | **31 (centre 39)** |

Over the whole card board5 is sharper in 64 % of the 1 mm cells (median 1.14x). Where board4
used its photo centres the two are about equal; part of the remaining difference is the lamp
having moved and the lens cleaning shifting focus between the two scans.

![The same capacitor top from board4 and board5](../img/log_2026-12-15_overlap_effect.jpg)

### 2. focus-stack instead of enfuse (committed)

Merged from the same board4 shots: sharper in 99 % of 1 mm cells, median 1.21x, the softest
tenth 1.8x sharper; noise unchanged (1.71 against 1.72 grey levels); no halos at tall parts;
12 s a stack instead of 45-50 s. `stack.py` uses it when installed (commit `9a49595`).

### 3. Brightness steps at the seams: a tone-aware flat field

The existing vignetting fix halved the steps between photos, but left almost half the seams
visibly stepped. Splitting the steps by brightness showed why: it under-corrected dark
surfaces (-6.5 ΔL*) and over-corrected bright ones (+5.2), with mid-tones right. The camera's
JPEG tone curve isn't the gamma 2.2 the fix assumed, so no single brightness factor per spot
can be right for both.

`tone_flat.py` fits a correction that depends on both the position in the frame and the
pixel's own value (in JPEG code values, per colour channel), from the overlaps, by least
squares. Tested honestly on board4 (fitted without the seam lines, scored on them):

| Seam step, ΔL* (1 just visible, 3 clear) | median | worst 10 % | seams above 2 |
|---|---|---|---|
| board4 raw | 3.8 | 11.1 | 66 % |
| board4, current vignetting fix | 1.6 | 6.3 | 46 % |
| **board4, tone-aware** (fitted without the seam lines) | **0.37** | **1.03** | **3 %** |
| board5 raw | 3.8 | 7.9 | 74 % |
| board5, current vignetting fix | 1.4 | 3.3 | 36 % |
| **board5, tone-aware** | **0.6** | **1.2** | **3 %** |

![Brightness steps, contrast-stretched to make them visible (the right one also has the dust removed)](../img/log_2026-12-15_seams_stretched.jpg)

### 4. White balance from the board's own neutral surfaces

`wb.py` takes the white print, labels and bare bed as the reference and sets one gain per
colour for the whole scan (board5: R 0.939, B 1.033). The tone-aware step had pushed colours
slightly yellow; this brings them back:

| Neutral surfaces, CIELAB (0 = neutral, about 2 just visible) | a* | b* |
|---|---|---|
| board5, current vignetting fix | +0.59 | 0.00 |
| after the tone-aware flat field | +1.21 | +2.32 |
| **after white balance** | **-0.20** | **+0.26** |

### 5. Dust: specks removed, nothing else

`clean.py` removes small (at most 0.12 mm), roughly round, not strongly coloured bright
specks, and only where the solder mask (or a dark part's top) is: at least 10 px from its
edges and away from tented vias, whose lamp reflections are protected. On board5 it removed
4.5 million specks, about 20,000 per photo, 6.8 % of the pixels. Each photo also gets a
review image with the removed specks in red.

How do we know they are dust and not something real? The board's dust is on the board, so a
speck found in one photo should be found again at the same board spot in the overlapping
neighbour, while noise or texture mistaken for dust would not repeat. On 14 random pairs of
board4, **79 % of 56,209 specks were found again**; most of the misses are in the soft edge
strip of left-right pairs, where a speck falls below the threshold in one of the two photos.

Left in place on purpose: fibres, grit larger than 0.12 mm, and dust on pads, print, metal
and the bed.

![Dust: before, what was removed, after (board5, 100 % crops, shown smaller here)](../img/log_2026-12-15_dust_review.jpg)

### 6. Colour fringes along white print

Purple-blue on one side of an edge, yellow-olive on the other: from JPEG's half-resolution
colour plus the camera's own sharpening (they are there near the frame centre too, so it isn't
lateral chromatic aberration). `defringe.py` desaturates only those two hue ranges, only in a
4 px band at strong edges, and only where the surroundings are neutral, so copper, gold and
coloured parts keep their colour. On a test photo the median colour along neutral edges went
from 5.8 to 1.0 (CIELAB chroma).

### 7. Sharpening, last, and only lightly

At 1:1 and f/8 the lens works like f/15 and diffraction spreads each point over about 5.6 px,
in a known pattern. `sharpen.py` undoes part of that with Richardson-Lucy deconvolution (10
iterations, in linear light, per photo before stitching), then clamps every pixel to the range
of its 3x3 neighbourhood in the original so no halos appear. Across board5: sharper in 97 % of
1 mm cells, median 1.44x, at 1.6x the noise in flat areas. The research note's limit applies:
it can restore contrast up to about 0.3 cycles/px, not detail diffraction has removed.

Stronger settings bring up JPEG's block noise, and without the clamp a thin dark line
appeared along white print (fixed in the second pass, below).

![Fringes and sharpening at 200 %](../img/log_2026-12-15_fringe_sharpen.jpg)

### 8. Two fixes found by looking at the results at 200 %, and a second pass

- **Filled dust spots were slightly dark blobs** (-2.4 L* against the mask around them):
  the fill came from a morphological opening, which leans to the darker grain. Now the spots
  are filled from their surroundings (Telea inpainting) plus the mask's own fine grain,
  borrowed from nearby and clipped to +-6 grey levels so nothing bright is carried in, and
  each spot is widened by 3 px to also take the dark ring that sharpening leaves around bright
  points.
- **Sharpening left a thin dark halo along white print:** now clamped, as above. Sharpness
  on the test crop: 6.4 before, 11.8 unclamped, 10.4 clamped.

Board5 was run through dust, defringe, sharpening and stitching again with both fixes
(02:21-03:33); the first pass is kept next to it (`_v1` folders).

![The same stages on three spots of board5 (100 % crops, shown smaller here)](../img/log_2026-12-15_stages.jpg)

### 9. Finishing touches

- **The zoomable viewer's tiles were JPEG quality 75**, made by openflexure, while the full
  stitched image is about 95. Regenerated at quality 90 with libvips (15 s, 664 MB instead of
  387 MB): less blocking in the dark mask at full zoom.
  ![Viewer tile at quality 75 and 90](../img/log_2026-12-15_viewer_quality.jpg)
- **`viewer.html` can now compare two scans:** `viewer.html?dzi=A.dzi&compare=B.dzi` shows them
  side by side, meant to zoom and pan together. Both images load; I couldn't confirm the
  zoom-sync, because the browser test stalled (see "Where everything is").
- **`background.py` makes a presentation overview** with the bed replaced by plain light grey
  (the bed is out of focus and shows the photo grid as bands). The mask is found at 1/16
  scale, so it's for overviews, not the full-resolution image.
  ![The card on a plain background](../board.jpg)

## Where everything is

- **Full resolution, zoomable**, in `viewer.html` on the computer the camera and the CNC are
  plugged into (not published):
  - before tonight's processing and after, side by side;
  - tonight's final alone;
  - the first pass (dark dust fills, unclamped sharpening).
- **Every stage of board5**, on the same computer: `b5_tone` (flat field),
  `b5_wb`, `b5_clean` (+ `b5_clean_review` with removed specks in red), `b5_defr`, `b5_sharp`,
  `ofs_b5`; the first pass with `_v1`. Scratch scripts and test sheets are there too.
- **Code**, in this repo: committed and pushed, `stack.py` with focus-stack (`9a49595`).
  Not committed at the time: `tools/quality.py`, `lens_test.py`, `tone_flat.py`, `wb.py`,
  `clean.py`, `defringe.py`, `sharpen.py`, `background.py`, the comparison mode in
  `viewer.html`, and a README draft describing all of them (new step 6, "Measuring", notes,
  "Not done yet").
- **Installed on that computer:** python3-opencv, python3-skimage and python3-scipy, and
  focus-stack in `/usr/local/bin`. The old viewer is kept there as `viewer_before_compare.html`.
- **Pictures** for this report: a selection is in `docs/img/` (`log_2026-12-15_*.jpg`).
  Research note: [research/image-quality.md](../research/image-quality.md).

**One thing went wrong in the night:** a browser test of the comparison viewer at about 02:30
blocked for several hours, so the second pass, finished at 03:33, only got its final checks
at 07:35. Nothing was lost, but I didn't measure the second pass's sharpening across the card;
the sharpening numbers above are from the first pass (the clamp gives up a little of it:
10.4 against 11.8 on the test crop). Noise after the second pass's sharpening: 2.27 grey
levels (first pass 2.38).

## What didn't work

- **Focus-stacking each colour channel separately** (an idea from the research, against the
  colour fringes): the fringes stayed and the result was softer (sharpness 1.79 against 3.24).
- **Stronger sharpening** (unsharp mask 2 px, or 30 Richardson-Lucy iterations): it brings up
  JPEG's 8x8 block noise in the dark mask and halos at the print. Only the light version is
  used.
- **The first dust detectors** removed real things: the lamp's reflection inside tented vias,
  the bright rims around via dimples, the edge of a copper pad and the edges of mask
  openings. The working version only touches small (<= 0.12 mm), roughly round, not strongly
  coloured specks well inside the solder mask.
- **Fibres:** a first fibre rule found nothing in the test crops. The blue lint fibres are
  darker than the mask, and white fibres come out in pieces. Parked; see next steps.

## What would make the biggest difference next

Roughly in order of payoff. The first three need hands-on work or a purchase; software alone
can't do them.

1. **A lens that is sharp to the corners at 1:1.** The kit lens on tubes is 4-5x softer in the
   corners than in the centre at every aperture. 50 % overlap hides most of it, at twice the
   shooting time. The lens test today (`lens_test.py`, 18-55 baseline first, then the 17-85)
   decides whether one is already at hand; if not, an EF-S 60 mm Macro, or an enlarger lens on
   a helicoid as the cheap DIY route.
2. **RAW instead of JPEG.** The colour fringes, the 8x8 block noise that limits sharpening,
   and the tone-curve problem behind the seam steps all come from in-camera JPEG processing.
   RAW, developed linearly, removes them at the source; `defringe.py` and `tone_flat.py` are
   workarounds. Costs: about 25 MB a shot, slower download per shot, a development step.
3. **Light that moves with the camera** (a ring or two diffused LEDs on the head), or one
   flat-field photo of a white card at every grid position. Either removes the brightness
   changes at the source; the research note ranks this first. Polarisers (film on the light,
   a circular polariser on the lens) would remove the glare on solder and gold.
4. **Check the camera's lens-correction settings** (Menu, Lens aberration correction): the
   EXIF suggests peripheral illumination and chromatic aberration correction may be on. They
   are calibrated for the bare lens, not for the lens on tubes. Also set Picture Style to
   Neutral with sharpness 0 until RAW: sharpening is better done once, at the end.
5. **Fibres and larger grit.** Two attempts tonight failed (see above). Doing it properly
   needs a few dozen hand-marked examples and a dedicated detector; blowing the board with a
   rocket blower right before scanning is the cheap alternative.
6. **Only remove dust confirmed in two photos.** With 50 % overlap every spot is in at least
   two photos; 79 % of the detected specks were found again in the neighbour, so requiring
   that would make the cleaning even safer, at the cost of missing some specks.
7. **f/5.6 with 0.2 mm steps** (the research's suggestion): the diffraction limit rises from
   0.44 to 0.63 cycles/px. My test showed f/5.6 equal in the centre and better on flat board in
   the corners; worth a proper test with `lens_test.py` once the lens is settled.
8. **A slanted-edge (razor blade) sharpness measurement on the CNC**, for numbers in lp/mm
   that can be compared with anything (MTF50P via MTF Mapper).

## Decisions left open that morning

- **Commit the new tools?** `quality.py`, `lens_test.py`, `tone_flat.py`, `wb.py`,
  `clean.py`, `defringe.py`, `sharpen.py` are in `tools/`, uncommitted at the time. If yes,
  I'd fold `tone_flat.py` into `vignette.py` (as its new model) and describe the new order of
  steps in the README first.
- **Which steps should be default?** My suggestion: tone flat field, white balance and
  defringe always; dust removal on by default with its review images; sharpening optional.
- **The lens:** test first, buy only if the 17-85 doesn't beat the 18-55 in the corners.
