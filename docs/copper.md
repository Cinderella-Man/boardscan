# Copper on the outer layers: traces, pads and vias from the scans

`tools/find_copper.py` finds the copper that can be seen on one side of a scanned board and joins
it into connected groups, the partial nets of that outer layer. It runs on the squared,
full-size scan of one side (`square.py` output, about 4 µm per pixel) and writes a JSON file
and an overlay picture.

```
find_copper.py scans/card/front_square.jpg out/ --side front --tall front_tall_half.npy \
               --outline sides.json --cache
find_copper.py scans/card/back_square.jpg out/ --side back --region 19000,24000,38000,29500
find_copper.py match out/copper_front.json out/copper_back.json sides.json out/copper_vias_both.json
find_copper.py parts out/copper_front.json parts_front.json out/parts_copper_front.json
```

The full run on this card was: both sides with `--tall --outline --parts --dots --cache`, then
`match`, then both sides again from the cache with `--confirmed out/copper_vias_both.json`,
then `match` once more.

Options:
- `--region X0,Y0,X1,Y1` (full-size pixels) limits the work to a part of the board.
- `--tall` is a boolean mask of tall parts at half size; their tops are not solder mask.
- `--parts` takes `find_parts.py`'s JSON and skips part bodies. Its boxes are taken as placed
  (`w_mm` along x, `h_mm` along y), shrunk 0.15 mm because they include the pads; BGA packages,
  whose balls are underneath, are grown 0.15 mm instead. Empty footprints and the card edge are
  not masked.
- `--outline` takes `register_sides.py`'s JSON and drops tracks and vias on or beyond the board's
  edge (within 0.3 mm of the outline), where the edge and the bed read as ridges too.
- `--cache` keeps the detections, so the grouping can be redone in under a minute.
- `--dots` also collects plain dark dots as via candidates, and `--confirmed` adds the ones
  that the other side confirms (see Vias).
- `match` pairs the vias of the two sides through the registration (see Vias on both sides) and
  confirms dark-dot candidates.
- `--holes` takes `find_holes.py`'s JSON for the side and adds its vias and plated pads.
  `find_holes.py` finds vias better than this tool (a small CNN; on its check crops, precision
  about 1.0 and recall 0.91-0.95), so use it when it is there. Its vias skip this tool's via
  tests.
- `parts` lists, for every pin of `find_parts.py`'s parts, the vias beside it and the other
  parts' pins that the same track group reaches.

A whole side takes about 4-6 minutes on 10 cores, most of it in finding vias.

## What copper looks like under black solder mask

The board has black solder mask and is lit by one diffuse lamp from the side. A trace is not a
different colour from the board around it: it is a ridge in the mask, about 0.03 mm high, and
the crest of the ridge catches the light. At full size a typical signal trace is a bright band
10-14 pixels wide (40-55 µm). It often has a soft ramp on the lamp's side and a sharp drop on the
other. Differential pairs (display outputs, PCIe) show as pairs of such bands 0.21-0.22 mm apart.

![a PCIe pair and its AC-coupling capacitors on the back, at full size](img/copper_relief.jpg)

What else is there:
- **Vias** are small dishes in the mask, 0.2-0.4 mm across: a dark hole with a thin rim that
  catches the light, often only on the lit side. Some sit in a wider dish, up to 0.9 mm.
- **Pads and leads** are exposed metal: glossy, with highlights brighter than anything else and
  dark reflections beside them.
- **Silkscreen** is about as bright as solder, but it is an even, matt white and its strokes
  are thin. Dirty silkscreen is uneven, though, which matters (see Pads).
- **Copper pours** (planes) are flat under the mask, just like bare board. In the power stage,
  where pours matter most, their boundaries run under the MOSFETs and chokes or are too faint to
  find. No difference in tone or colour was found between mask over copper and mask over bare
  board (measured on several areas on both sides). So **pours are not found**.
- **Part bodies** (MOSFETs, ICs, memory) are black plastic, as dark and as colourless as the
  mask. Their markings look like short traces, and pin-1 dimples and the loops of letters look
  like vias.
- The mask's lightness differs between the sides: L 3-20 on the front, up to 40 on the back.
  The back's mask is also speckled.

## How it works

Everything is done at half size (about 8 µm per pixel, 126 px per mm), which still puts 5-7
pixels across a trace's bright band. A side is decoded at half size straight from the JPEG and
worked on in tiles of 2048 pixels with 96 pixels of overlap.

**Plain mask.** It is dark (L < 48 after a 0.3 mm blur) and colourless (chroma < 15), and not
right next to anything bright (L > 55, after a 0.05 mm opening so that dust specks don't count)
or to exposed copper (chroma > 20: drain tabs, the side strips of power MOSFETs, hole rings).

**Traces.**
1. A ridge filter for each routing angle (0, 45, 90 and 135 degrees): minus the second derivative
   of a Gaussian across the line (sigma 0.016 mm), times a long Gaussian along it (sigma
   0.12 mm). It runs on lightness normalised by its local contrast.
2. The centre of a band is where the answer is at least as strong as both neighbours across it.
   A line answers one angle far more than the others, while a speck of dust answers all of them
   alike, so the best angle must beat the second best by a quarter.
3. Hysteresis keeps whole lines. The levels are the filter's median plus 5 and 10 MADs, taken on
   centre pixels of plain mask sampled over the board (front: median 0.058, MAD 0.032).
4. Each angle is vectorised on its own. Gaps up to 0.15 mm along the line are bridged, and each
   connected run is one piece of trace. Its offsets across the line, averaged every 0.04 mm, are
   cut into straight segments (Douglas-Peucker, 1.5 px). Pieces shorter than 0.25 mm are dropped.
5. **Width** is the full width at half height of the bright band across the segment, the median
   of 7 profiles. This is the width of the crest, not of the copper (see Limits).

**What is not a trace.** Each of these rules came from a false merge found on the first whole-side
run:
- *Beside an outline.* A line within 0.25 mm of a bright edge on one side, over 70 % of its
  length, is the relief of a silkscreen outline or of the mask opening around a pad.
- *Crossings.* Copper on one layer can't cross itself. A line that crosses 4 or more others is an
  outline, a seam or a part's edge, and goes first (recounted each round). Of every other
  crossing pair, the shorter line goes, so that a fibre lying across a long trace doesn't take
  the trace with it.
- *Bridges and edges.* A piece whose both ends land on the bodies of other lines, at another
  angle, is a fibre lying across two traces. (A parallel line beside it doesn't count: that is
  the other edge of the same trace, see below.) A line that 3 or more others end on is the edge
  of something (the GPU substrate, a seam) that the traces run up to.
- *Via rims.* A short line (under 0.6 mm or 3.2 via radii) centred within 0.3 mm of a via is the
  via's own rim. A line under 1.1 mm within 0.55 mm of a via that runs round it rather than
  towards it is the rim of the dish that a large via sits in.
- *Lonely pieces.* A group with no pad and no via and less than 1 mm of track in total is grain,
  a marking or a speck.

**Two edges, one trace.** A trace wider than about 0.07 mm shows both of its edges as ridges.
Nearest parallel neighbours on the front fall into two groups: 0.06-0.13 mm apart (the two edges
of one trace, for two trace widths) and 0.21 mm apart (the pitch of a differential pair), with
almost nothing at 0.14-0.19 mm. So parallel pairs closer than 0.15 mm that overlap along most of
the shorter one become one segment down the middle, as long as both together, with the gap
between the ridges plus 0.02 mm as its width. 1139 pairs on the front, 479 on the back.

**Joins across gaps.** Two pieces at the same angle, on the same line, with facing ends up to
0.6 mm apart and silkscreen in the gap, are one trace that passes under the silkscreen. They are
joined, and so are such pieces up to 0.35 mm apart with any gap (dust, a faint stretch).

**Bends.** The two halves of a 45° bend often stop short of the corner, or one overshoots it.
Two free ends at different angles whose lines meet within 0.12 mm of both (0.6 mm when the way
to the corner is under silkscreen) get the missing corner pieces, if each is the other's best
match. They are joined directly, since a tight corner puts three ends in one spot.

**Pads.** A pad is a bright blob (L > 42, chroma < 16), at least 0.15 mm wide (after an opening
of that size) and 0.03 mm² in area. It is at most 8 mm long, not a thin line (aspect over 7 and
narrower than 0.35 mm), and it fills at least 60 % of its rectangle (a round pad fills 79 %;
bold silkscreen letters, which survive the opening, fill less). A blob is silkscreen when 40 % or
more of it is even (spread over 3 x 3 px below 2) and less than 3 % of it is a highlight
(L > 93). Pieces of one pad are fused
with a 0.08 mm closing. The size rules matter: at first, dirty silkscreen outlines up to 40 mm
long passed the gloss test. Every trace that ended at the silkscreen then reached one of these
"pads", and whole buses became one net.

**Vias.**
1. The gradient Hough transform for circles (OpenCV `HOUGH_GRADIENT_ALT`, roundness 0.6, radius
   0.065-0.25 mm) runs on locally normalised lightness. A circle is kept only on plain mask and
   only where the rim is brighter than the inside.
2. A via is dropped when:
   - its inside isn't darker than the mask around it;
   - its rim is light all round (the loop of a silkscreen 0, 6, 8 or 9);
   - a line at least 0.6 mm long runs through it or past it (within 1.15 radii) without ending
     there. Between two traces of a bus, the transform likes to take the two ridges for a rim.
3. Small vias often show only as dark dots, with no rim. `--dots` collects them as candidates:
   - peaks of a scale-normalised Laplacian of Gaussian (radius 0.055-0.13 mm);
   - the inside at least 4 grey levels darker than the ring around it, at most 0.6 of its
     level, and darker in every quarter;
   - at least 0.1 mm clear of anything bright, exposed copper included;
   - only where no rim was found.

   On their own they are too often wrong: dark spots inside pads, on drain tabs, along MOSFET
   bodies. But most small vias go through the board, and the registration of the two sides is
   good to 0.09 mm. So a candidate counts as a via only when the other side has a via or a
   candidate within 0.12 mm (`match`, then `--confirmed`):
   - this adds 54 vias on the front and 36 on the back;
   - shifting one side by off-grid amounts confirms 6-14 by chance (median 10) out of the
     front's 60, so about 5 in 6 are real.

**Groups** are made with union-find over segments, pads and vias:
- *Bends.* Two segment ends within 0.05 mm are joined, but only if no third end is there. Three
  or more ends in one spot are a false line meeting several traces. Anything longer than
  0.05 mm reaches the next trace of a bus at 0.2 mm pitch.
- *T-joins.* An end on another segment's body joins it, but only if that segment has no other
  such end, the angles differ, and the joining piece is at least 0.5 mm long.
- *Pads and vias.* A segment joins the pads and vias under its last 0.3 mm. A free end also
  reaches 0.2 mm along its own direction into a pad or a via, because the last bit before a pad
  hides in the margin left around bright things. A trace that only passes a via doesn't join it
  (on one layer that would be a short). A via reached by two parallel traces running side by
  side joins neither.

## Output

`copper_<side>.json`, coordinates in side millimetres (full-size pixels / 252.2, x right, y down,
from the image's top-left corner):

| key | contents |
|---|---|
| `tracks` | `x1_mm, y1_mm, x2_mm, y2_mm, width_mm, group`: straight segments |
| `zones` | empty: pours are not found (see above) |
| `ends` | `x_mm, y_mm, kind, group`: track ends that meet no other track. `kind` is `pad` or `via` when one is reached, else `open` (under a part, at a missed piece, or into a via that wasn't found) |
| `pads` | `id, x_mm, y_mm, w_mm, h_mm, angle_deg, group`: exposed metal (minimum-area rectangle) |
| `vias` | `id, x_mm, y_mm, d_mm, kind, group, near_pad, near_pad_mm`. `kind` is `rim` (found here), `both sides` (a dark dot confirmed by the other side) or `hole` (from `find_holes.py`). `near_pad` is the nearest pad whose edge is within 1 mm |
| `pad_vias` | `pad, x_mm, y_mm, count, vias, max_dist_mm`: the vias in or within 0.3 mm of each pad. A pad stitched to a row of vias goes down into a pour or a plane, the best hint at which pads share one |
| `groups` | `id, tracks, pads, vias, length_mm` |
| `via_candidates` | `x_mm, y_mm, d_mm`: dark dots not (yet) confirmed as vias (with `--dots`) |
| `region_px` | the part of the image that was searched |

`copper_<side>_overlay.jpg` draws every kept group in its own colour over the scan.
`copper_vias_both.json` (from `match`) lists the vias seen on both sides in `through_vias`
(`front`, `back` via ids, `x_board_mm`, `y_board_mm`, `dist_mm`), and in `confirmed` the dark dots
of each side that the other side confirms (`[x_mm, y_mm, d_mm]`, side millimetres).

## Results

The board is a GP106 graphics card, 200 x 111 mm.

From the final run (v5): `--tall`, `--outline`, `--parts` (`find_parts.py`'s parts as of that
run: 532 on the front, 757 on the back), `--dots` and `--confirmed`. An earlier run rotated the
part boxes by their `angle_deg` as well, which masked the 200 or so parts at 90° crosswise; it
left about 0.8 m of false track on the GPU's substrate, along the gold fingers and on package
edges, which this run doesn't have.



| | front (component side) | back |
|---|---|---|
| tracks | 5750 segments, 7.8 m | 5102 segments, 5.0 m |
| pads | 2853 | 2536 |
| vias (of them confirmed dark dots) | 2042 (52) | 3671 (38) |
| groups | 6137, largest 25 items | 7034, largest 41 items |
| groups with 2 or more pads and vias | 227 | 270 |
| track ends: at a pad / at a via / open | 270 / 120 / 3480 | 286 / 295 / 2831 |
| pads with vias within 0.3 mm | 531 | 424 |
| width p10 / p50 / p90 | 0.024 / 0.048 / 0.131 mm | 0.024 / 0.040 / 0.071 mm |
| unconfirmed dark-dot candidates | 2166 | 689 |

Segments include the short pieces that complete bends and that bridge silkscreen.

The back's height map
is speckled, so its tall-part mask is heights over 1.0 mm, opened at 0.5 mm; with heights over
0.4 mm a quarter of the flat PCIe area was masked and its traces lost.

![front: every group in its own colour](img/copper_front.jpg)

![back](img/copper_back.jpg)

### Hand-checked crops

Twelve crops of 4-4.4 x 2.8-3.2 mm were checked by eye against the scan, spread over both sides:
nine with signal traces (or none), and three with wide copper (below). In each, every trace run
was counted: *found* if at least 70 % of its visible length is covered, *partly* if 20-70 %,
*missed* below that. A wide trace counts once, whichever of its edges were found. *False* counts
segments that lie on no trace.

| crop | where | traces | found | partly | missed | false |
|---|---|---|---|---|---|---|
| F1 | front, 8 PCIe lanes leaving the GPU with 45° bends, plus a bus beside them | 11 | 9 | 1 | 1 | 0 |
| F2 | front, power stage: a trace from the 0402 pair beside MQ1 to L4 | 1 | 1 | 0 | 0 | 0 |
| F3 | front, memory fan-out right of the GPU (traces about 0.1 mm wide, both edges visible) | 7 | 7 | 0 | 0 | 0 |
| F4 | front, an array of 0402s with silkscreen boxes, left edge | 2 | 0 | 0 | 2 | 0 |
| F6 | front, two PCIe pairs near the fingers | 4 | 4 | 0 | 0 | 0 |
| B1 | back, PCIe lanes above the AC-coupling caps | 5 | 4 | 1 | 0 | 1 (a fibre) |
| B2 | back, a pair from the AC caps down to the fingers | 2 | 0 | 2 | 0 | 1 (a pour's edge) |
| B3 | back, a via field (no traces) | 0 | - | - | - | 0 |
| B4 | back, plain mask (no traces) | 0 | - | - | - | 0 |
| **total, signal traces** | | **32** | **25 (78 %)** | **4 (13 %)** | **3 (9 %)** | **2, among 94 segments** |

Wide copper is a different story. Three more crops have power traces 0.2-0.6 mm wide and pour
edges (F5 front, beside an IC in the top left; B5 and B6 back, the VRM side). There each edge is a
single ridge, the tool draws it as a thin track, and a wide trace is at best two thin tracks on
its edges:
- F5: 5 wide traces; 1 partly found (one edge), 4 missed.
- B5 and B6: 7 edges of wide copper; 5 come out as thin tracks.

What is lost:
- short stretches next to the AC caps (B2, where the traces run between silkscreen boxes);
- the middle of a lane where a fibre lies across it (B1);
- a faint trace at the edge of a bus (F1);
- everything in areas packed with pads and silkscreen (F4). There, nothing is far enough from
  bright print to be searched.

These counts are the same for the final run: every crop has the same tracks and vias.

An earlier count of the first six crops found only 58 %. The checking script drew only segments
with an end inside the crop, so long segments passing through were missed by the counter, not
by the tool.

![check crops: scan on the left, found tracks and vias on the right (F1, F3, B1, B2)](img/copper_checks.jpg)

Vias, in the same crops plus two via fields:

| crop | vias seen | found | false |
|---|---|---|---|
| front, two via rows under the MOSFETs beside L4 | 20 | 9 | 1 |
| F4 (0402 array) | 4 | 0 | 0 |
| F5 (beside an IC) | 3 | 2 | 0 |
| back, via field above the PCIe caps | 34 | 27 | 2 |
| B3 | 4 | 3 | 0 |
| B1 | 2 | 1 | 0 |
| F2 | 1 | 0 | 0 |
| F1 | 0 | 0 | 1 (on a silkscreen line) |
| **total** | **68** | **42 (62 %)** | **4 (9 % of found)** |

Small vias of 0.2 mm on the front, with only a faint rim, are the ones most often missed. In the
back's via field the large vias sit in dishes 0.8 mm across. Before the dish rule, the dishes'
rims gave four short curved false tracks there.

### Long traces end to end

- **PCIe lanes on the front**, from the GPU's edge to the PCIe fingers, about 35 mm each.
  - From the GPU edge to the first silkscreen line (about 11 mm, two 45° bends), each lane is one
    group: 8 lanes gave 7 groups. The two traces of one pair are joined where they end at the
    GPU package's edge.
  - Beyond that, a lane splits into a new group wherever it crosses silkscreen at an angle, or
    bends under it: the vertical line beside the GPU, and the curve around the mounting hole.
    Only straight crossings are joined.
- **The power-stage trace from the 0402 pair beside MQ1 to choke L4**: one group of two segments,
  7.1 mm. It isn't joined to the 0402's pad, because the trace vanishes under the silkscreen box
  more than 0.2 mm before the pad.
- **PCIe lanes on the back (B1):** the four found lanes are one group each across the crop,
  including their 45° bends.

### Vias on both sides

Back vias are moved onto the front with the two sides' affine registration (0.088 mm RMS). To
estimate chance matches, the back vias were shifted by off-grid amounts (0.33-1.37 mm, in random
directions). Via fields sit on a grid of about 0.7 mm, so shifts of whole grid steps line them up
again and overstate chance.

| match within | pairs | shifted controls: median (range) |
|---|---|---|
| 0.10 mm | 605 | 7 (2-29) |
| 0.15 mm | 712 | 21 (6-141) |
| 0.25 mm | 752 | 67 (32-237) |

This leaves out the confirmed dark dots, which match by construction. So about 690 vias found
here are seen on both sides, and the pairs within 0.1 mm are almost all real (median distance
0.068 mm, 90 % within 0.13 mm). `match` pairs one to one within 0.25 mm, confirmed dots
included: 822 pairs, out of 2042 front and 3671 back vias.

With `--holes`, `find_holes.py` adds 460 vias on the front (2468 in all) and 874 on the back
(4534). The rest of its vias are within a via's radius of one found here.

### Per part

`parts` with `find_parts.py`'s parts gives, per pin, the vias beside it and the other parts' pins
reached by the same track group:
- front: 532 parts, 2778 pins; 47 pins have a track to another part's pin, and 603 have vias
  within 0.3 mm;
- back: 757 parts, 1598 pins; 43 and 251.

With `find_holes.py`'s vias as well (`--holes`), 649 front pins and 332 back pins have vias
within 0.3 mm.

In the power stage the MOSFETs' drain tabs have 1-3 vias within 0.3 mm (5-7 within 1 mm). Their
other pins have almost none: the via rows sit 0.4-1.2 mm away, and only about half of those
small vias are found.

## Limits

- **Pours are missing**, and with them most of the power stage's connections. Switch nodes,
  the core supply, 12 V and ground run as pours between the MOSFETs, chokes and capacitors. The
  best evidence of which pads share a pour is `pad_vias`: the rows of vias beside a pad.
- **Nothing under parts.** A trace that goes under a part ends there (an `open` end).
- **Part tops.** Without part bodies (`--parts`), markings on MOSFETs and ICs give short tracks
  and false vias. Tall parts are skipped with `--tall`.
- **Partial nets.** A trace is split wherever it is lost for more than 0.35 mm, or turns under
  silkscreen with the corner more than 0.6 mm inside the print (the PCIe lanes at the vertical
  silkscreen line beside the GPU). Most track ends are `open`.
- **Dense print.** Nothing within about 0.07 mm of bright print or pads is searched, so arrays of
  small parts with silkscreen boxes come out empty.
- **Wide traces** (power traces of 0.3 mm and more) show as their two edges, too far apart to be
  merged, so they come out as two parallel thin tracks.
- **Width.** For a trace whose two edges show, it is their distance plus 0.02 mm (0.08-0.15 mm).
  For narrower traces it is the width of the crest (about 0.04 mm), not of the copper, which is
  probably 0.07-0.1 mm.
- **Fibres.** Dust fibres lying on the mask are bright ridges too. Most are dropped as crossing
  or lonely, but long straight ones come out as tracks.
- **Seams.** The mosaic's seams near tall parts are small steps in brightness. A straight seam
  can give a short false line, which the crossing rule usually removes.
