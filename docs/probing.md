# From traced copper to measured nets: a probing plan

The scans show only the outer copper. On the sample card, `board2kicad.py` can join only
about 50 groups of pads from it: ground and power pours don't show through the black mask, and
traces vanish under parts and into vias. Real nets have to be measured with a spring-loaded
probe on the CNC that touches one point at a time.

`tools/probe_plan.py` makes that concrete for a scanned board. It lists every place the probe
can touch on each side, with the partial net the point is already in. It picks fiducials for
putting the card back on the bed, and counts the touches for two ways of measuring. No
hardware is involved; this is the plan and its data.

```bash
python3 tools/probe_plan.py card.kicad_pcb sides.json check/board_check.json probe/ \
        --front-small front_1_8.jpg --back-small back_1_8.jpg [--seconds-per-touch 3]
```

Inputs:
- the board from `board2kicad.py`;
- `sides.json` from `register_sides.py`, for the vias' open holes, test dots and fiducials;
- `board_check.json` from `board_check.py`, for which pads show bare metal.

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

| side | pads | empty pads | joints | vias | test dots | rings | mounting rings | fingers |
|---|---|---|---|---|---|---|---|---|
| front | 657 | 800 | — | 2,709 | 8 | 13 | 18 | 82 |
| back | 1,152 | 278 | 29 | 4,903 | 3 | 4 | 19 | 82 |

10,757 of 11,977 points are touchable. Of the rest, 1,094 are under a part (mostly the six
fitted memory BGAs), 35 are exposed pads under a body, and 91 show no bare metal. The two
empty memory footprints (M1, M2) give 340 tinned BGA lands on the front.

![Touchable points, front (component side)](img/probing_points_front.jpg)

![Touchable points, back (solder side, as photographed)](img/probing_points_back.jpg)

**Partial nets.** The board has 8,759 partial nets. Each is a group of points already joined
by traced copper, or a single pad or via: only 752 have a name. 7,633 of them have at least
one touchable point. A net needs to be touched only once: every point of a partial net is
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

- All partial nets, vias included: **7,467 touches** (3,030 front, 4,437 back). 4,639 of them
  are vias with a look first, so 3 s per touch + 2 s per look comes to **8.8 hours**.
- Parts only (pads, joints, test dots; no vias): **2,828 touches, 2.4 hours**. That is what a
  netlist of the parts needs.
- What it leaves out: nets that reach neither a finger nor a clipped rail, such as gate
  drives, feedback and sense nets, and signals that end in the GPU's or the memories' balls.
  They read open on every channel. They then need pad-to-pad, but only among themselves.

**(b) Pad to pad.** One probe and one clip. Clip one unlabelled partial net, touch every other
one, merge what connects, repeat. With 7,633 partial nets and nothing merging, the worst case
is 29 million touches (24,000 hours). Each merge saves a sweep, but at board scale this only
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
   switch-node nets into measured ones. 1,817 partial nets; **1,812 touches (930 vias), about
   2 hours**, or 882 touches (0.7 h) for the parts only.
2. **The PCIe lanes**: the fingers, their AC-coupling capacitors, and the vias toward the GPU,
   board y 100–120 mm. The fingers are fixed leads, so each capacitor pad and via touched
   names its lane. 493 partial nets; **330 touches, 0.4 h** (87 for the parts only).
3. **The display connectors**: the left edge, board x 0–35, y 50–120 mm. 537 partial nets;
   **535 touches, 0.6 h** (214 for the parts only). Most of these end in the GPU's balls, so
   expect many to read open in (a) and to be joined pad-to-pad within this region.

## Limits and next steps

- The probe must not hit tall parts. The front has the 9.5 mm power connector, 9 mm
  capacitors and 8.5 mm chokes. Before running, every point should get a safe approach height
  from the scans' height maps (front map, back heights from the photo overlaps), and points
  within a probe body's width of a tall part should be dropped or approached at an angle. Not
  done yet.
- "Touchable" is judged from the scan. A pad with a thin layer of flux, or a via that was
  plugged after plating, may still not make contact. The meter will show those as opens.
- The vias are counted as found by `find_holes.py`: about 0.95 precision and 0.9 recall
  (`docs/registration.md`). A missed via is only a missed shortcut into an inner layer. The
  parts' pads carry the netlist.
