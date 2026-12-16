# From traced copper to measured nets: a probing plan

The scans show only the outer copper. On the sample card, `board2kicad.py` can join only
about 50 groups of pads from it: ground and power pours don't show through the black mask, and
traces vanish under parts and into vias. Real nets have to be measured with a spring-loaded
probe on the CNC that touches one point at a time.

`tools/probe_plan.py` makes that concrete for a scanned board. It lists every place the probe
can touch on each side, with the partial net the point is already in. It picks fiducials for
putting the card back on the bed, and counts the touches for two ways of measuring. No
hardware is involved; this is the plan and its data.

**In brief, on the sample card:**
- **10,058 points** can be touched (pads, empty footprints, joints, test dots, rings and open
  vias), covering **7,265 partial nets**.
- With a PCIe socket, a multiplexer on the 164 fingers and clips on the rails, every partial
  net is touched once: **7,108 touches, about 8.5 hours**, or **2,569 touches (2.1 h)** for
  the parts alone. Pad-to-pad alone would take millions.
- With an 8 mm holder and 10 mm of probe, 699 points are out of reach next to tall parts.
- Four corner holes serve as fiducials, to about 0.06 mm. Look at a via with the camera before
  touching it.
- Order of work: the power stage first (1,732 touches, ~2 h), then the PCIe lanes (323), then
  the display connectors (515).

```bash
python3 tools/probe_plan.py card.kicad_pcb sides.json check/board_check.json probe/ \
        --front-small front_1_8.jpg --back-small back_1_8.jpg \
        --parts parts_front.json parts_back.json --heights-back heights_back.npy \
        [--holder-diameter 8 --probe-length 10 --barrel-diameter 1 --barrel-height 1.5 --margin 1] \
        [--seconds-per-touch 3 --seconds-per-look 2]
```

Inputs:
- the board from `board2kicad.py`;
- `sides.json` from `register_sides.py`, for the vias' open holes, test dots and fiducials;
- `board_check.json` from `board_check.py`, for which pads show bare metal;
- optionally, `find_parts.py`'s parts (boxes, and heights where measured) and the back's heights
  judged from the photo overlaps, for where the probe can reach.

Outputs:
- `probe_points.json`: every point, touchable or not and why, with side, board mm, part and
  pad, partial net and target size;
- `probe_plan.json`: fiducials, counts, the plans and the order of work;
- `probe_points_{front,back}.jpg`: pictures.

## What the probe can touch

A point is touchable when the scan shows bare metal there, from the side the probe comes
from:
- the pads of fitted parts (terminals, legs, solder fillets): the pad's middle must be 35 % or
  more bare metal in `board_check.py`;
- the tinned pads of empty footprints;
- through-hole pins, from the solder side;
- the bare copper test dots;
- the copper rings of plated holes;
- vias whose hole shows on that side. `find_holes.py` found an open hole there, not a tented
  one. Their holes are 0.17–0.25 mm, so a fine needle tip sits in the hole's mouth and
  touches the barrel.

Not touchable: BGA balls, chokes' terminals, the exposed pads of QFN and DFN parts, the
bottoms of cans, and pads whose middle shows no bare metal.

Bare metal on its own isn't enough: the probe also has to get there (next section). With the
default probe, the touchable points are:

| side | pads | empty pads | joints | vias | test dots | rings | mounting rings | fingers |
|---|---|---|---|---|---|---|---|---|
| front | 618 | 793 | — | 2,595 | 8 | 11 | 18 | 82 |
| back | 974 | 239 | 24 | 4,612 | 3 | 1 | 7 | 73 |

10,058 of 11,977 points are touchable. Of the rest:
- 1,094 are under a part, mostly the six fitted memory BGAs;
- 699 are out of the probe's reach;
- 35 are exposed pads under a body;
- 91 show no bare metal.

The two empty memory footprints (M1, M2) give 340 tinned BGA lands on the front.

## Where the probe can reach

The camera never comes near the board, but a probe on the Z axis does. It touches the board,
and its holder and barrel come down next to the parts. The front has 9.5 mm (the power
connector J10), 9 mm (the radial capacitors) and 8.5 mm (the chokes).

**Heights.** For each side, a map of how tall things stand, in board mm on a 0.1 mm grid:
- Every part's box from `find_parts.py`, at its measured height. On the front these come from
  the camera's height map: 36 tall parts, 8.5–9 mm. Other parts get a typical height for
  their package: 0.5 mm for 0402 up to 9.5 mm for the Mini-Fit connector.
- On the back, also the heights judged from the photo overlaps (screws, tantalums, solder
  domes). An opening first removes the thin specks that estimate leaves along high-contrast
  edges.

**The probe**, all parameters:
- a cylindrical holder (`--holder-diameter`, 8 mm);
- the probe sticking out below it at touch (`--probe-length`, 10 mm);
- a barrel (`--barrel-diameter`, 1 mm) whose tip can reach past things up to
  `--barrel-height` (1.5 mm) right beside the target;
- a clearance `--margin` (1 mm).

For each point:
- `tallest_under_holder_mm`: the tallest thing within the holder's radius plus the margin;
- `safe_travel_mm` = that plus the margin. This is the height the tip must keep while moving
  in over this point. The median is 4.2 mm, 90 % are under 6 mm, and the worst is 10 mm.
  For moves across the board, 10.5 mm clears everything;
- `tallest_under_barrel_mm`, the same within the barrel's radius + 0.2 mm;
- `reachable`: the holder's underside (probe length above the board) clears the tallest thing
  under it by the margin, **and** nothing under the barrel is taller than the barrel height.

With the defaults, 699 points can't be reached: 162 on the front, 537 on the back. On the
front they sit next to the tall capacitors, along the GPU package's edge, and on the legs of
an SOIC (its 1.75 mm body is under the barrel). On the back they are mostly the copper rings
under the GPU's screw heads, and pads and vias right next to tantalums, solder domes and the
dense capacitors under the GPU, where the overlap heights are noisiest.

Probe and holder sizes (points blocked, and partial nets that lose their last touchable point):

| holder | probe 6 mm | 8 mm | 10 mm | 12 mm | 15 mm |
|---|---|---|---|---|---|
| 6 mm | 944 / 507 | 928 / 499 | 693 / 364 | 676 / 361 | 676 / 361 |
| 8 mm | 1,023 / 556 | 1,001 / 544 | 699 / 368 | 676 / 361 | 676 / 361 |
| 12 mm | 1,261 / 674 | 1,217 / 654 | 711 / 376 | 676 / 361 | 676 / 361 |

From 10 mm of probe below the holder, the holder no longer matters. The 676 left are the
barrel rule: these points need a thinner barrel or an angled approach.

![Touchable points, front (component side)](img/probing_points_front.jpg)

![Touchable points, back (solder side, as photographed)](img/probing_points_back.jpg)

**Partial nets.** The board has 8,759 partial nets. Each is a group of points already joined
by traced copper, or a single pad or via: only 752 have a name. 7,265 of them have at least
one point the probe can touch. A net needs to be touched only once: every point of a partial net is
already known to be connected. So one point is picked per partial net: pads before rings,
rings before vias, the biggest target, and the front on a tie.

## Putting the card back on the bed: fiducials

The four corner mounting holes (3.2–3.3 mm, the bed shows through them, so they are bright
round targets) plus two of the GPU's ring holes, all seen in both scans:

| | board mm | front scan mm | back scan mm | hole |
|---|---|---|---|---|
| F1 | 9.25, 11.60 | 9.25, 11.60 | 200.21, 12.11 | 3.32, bright |
| F2 | 194.79, 16.58 | 194.79, 16.58 | 14.76, 17.12 | 3.31, bright |
| F3 | 11.60, 110.15 | 11.60, 110.15 | 198.11, 110.67 | 3.25, bright |
| F4 | 194.70, 94.91 | 194.70, 94.91 | 14.72, 95.86 | 3.26, bright |
| F5 | 102.14, 13.71 | 102.14, 13.71 | 107.48, 14.27 | 3.18, ring |
| F6 | 86.84, 98.74 | 86.84, 98.74 | 122.91, 99.40 | 5.59, ring |

Measure their centres with the camera on the CNC (a few µm each, using the same ray-and-circle
fit as `find_holes.py`). Then fit an affine from that side's **own** scan mm to machine XY. Don't
go through board mm for the back: a side's own scan carries only its own errors.

How accurate it will be:
- One scan against the other leaves 0.09 mm RMS after an affine, so each scan against the
  real board is about 0.06 mm RMS, with steps of up to 0.15 mm at photo seams.
- That is enough for pads of 0.4 mm and more.
- For vias' holes, look first: image the spot with the camera, match it to the scan, correct
  the offset, then touch. That gets down to the machine's repeatability, about 0.02 mm. It
  costs about 2 s per point.

## Two ways to measure

**(a) Socket, multiplexer and rail clips.** The card sits in a PCIe socket on a breakout. Each
of its 164 finger contacts goes through a multiplexer to the meter. Clips go on 12 V (J10),
GND and the regulator outputs (the board already has VCORE and FBVDDQ as inferred nets). The
moving probe touches one point of each partial net. At each touch the meter scans all ~170
fixed leads (well under a second electronically), so one touch tells which finger or rail
that net reaches.

- All partial nets, vias included: **7,108 touches** (3,001 front, 4,107 back). 4,539 of them
  are vias with a look first, so 3 s per touch + 2 s per look comes to **8.5 hours**.
- Parts only (pads, joints, test dots; no vias): **2,569 touches, 2.1 hours**. That is what a
  netlist of the parts needs.
- What it leaves out: nets that reach neither a finger nor a clipped rail, such as gate
  drives, feedback and sense nets, and signals that end in the GPU's or the memories' balls.
  They read open on every channel. They then need pad-to-pad, but only among themselves.

**(b) Pad to pad.** One probe and one clip. Clip one unlabelled partial net, touch every other
one, merge what connects, repeat. With 7,265 reachable partial nets and nothing merging, the
worst case is 26 million touches (21,989 hours). Each merge saves a sweep, but at board scale this only
works region by region, after (a) has labelled everything that reaches a finger or a rail.
In principle it leaves nothing out.

For a meter on a populated board:
- measure low resistance with a low test voltage (under 0.3 V) so ESD diodes and MOSFET body
  diodes don't conduct;
- read capacitors as open at DC;
- let the rails charge before reading: 12 V and the core rail each have thousands of µF to
  ground, so for a moment they read as shorts to GND.

## Order of work

1. **The power stage**: controller, drivers, MOSFETs, chokes and bulk capacitors, front left,
   board x 35–82 mm plus the top left corner. This turns the inferred +12V, GND, VCORE and
   switch-node nets into measured ones. 1,737 partial nets; **1,732 touches (915 vias), about
   2 hours**, or 817 touches (0.7 h) for the parts only.
2. **The PCIe lanes**: the fingers, their AC-coupling capacitors, and the vias toward the GPU,
   board y 100–120 mm. The fingers are fixed leads, so each capacitor pad and via touched
   names its lane. 477 partial nets; **323 touches, 0.4 h** (81 for the parts only).
3. **The display connectors**: the left edge, board x 0–35, y 50–120 mm. 516 partial nets;
   **515 touches, 0.6 h** (198 for the parts only). Most of these end in the GPU's balls, so
   expect many to read open in (a) and to be joined pad-to-pad within this region.

## Limits and next steps

- The heights are coarse:
  - On the front, only 36 parts have measured heights; the rest use typical heights for
    their package.
  - The back's overlap heights are noisy in dense areas.
  - Keep the margin, and check the first touches in each region by eye.
- Moves between points need the tallest thing along the path, not only at the two ends; the
  simplest safe rule is to travel at 10.5 mm.
- "Touchable" is judged from the scan. A pad with a thin layer of flux, or a via that was
  plugged after plating, may still not make contact. The meter will show those as opens.
- The vias are counted as found by `find_holes.py`: about 0.95 precision and 0.9 recall
  (`docs/registration.md`). A missed via is only a missed shortcut into an inner layer. The
  parts' pads carry the netlist.
