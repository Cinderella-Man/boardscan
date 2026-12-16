# Both sides of a board: outline, holes, vias and registration

A board is scanned one side at a time, and the back is photographed from the other side, so
the two scans are mirror images in two separate pixel grids. To trace a board, both sides
have to end up in one coordinate system, "board millimetres". Two tools do that:

- `tools/find_holes.py` finds the round features on one scanned side: mounting holes,
  through-hole pads and their solder joints, bare copper test points, and vias.
- `tools/register_sides.py` outlines both sides and maps the back onto the front: one affine
  transform, then a smooth local correction that follows the scans' own stitching errors.
  A hole found at the same place on both sides goes through the board. For vias this is the
  only view of the inner layers that a camera gets.

**In brief, on the sample card:**
- The back lands on the front to **88 µm RMS** with one affine transform (1,237 paired holes
  and vias), and to **50 µm** with the local correction. That is leave-one-out, checked
  independently on the PCIe fingers (47 µm).
- Found:
  - **front**: 18 mounting holes, 41 through-hole pads, 1,636 vias;
  - **back**: 19 mounting holes, 47 through-hole pads, 3,794 vias.
- **1,210 through vias** are seen at the same place on both sides; under 1 % of them are
  matches by chance.
- Vias on hand-checked crops: precision 0.98 / 1.00 (front / back), recall 0.95 / 0.90. On
  random samples of all detections: 87–94 % / 97–98 % real.
- The outline follows the edge to 5–10 µm within a photo; the scans' own seams add 50–150 µm.

![The back, mirrored and mapped onto the front, blended 50/50](img/registration_board.jpg)

The back mapped onto the front and blended half and half: the outlines, the GPU's screw
holes, the power connector's pins and the PCIe fingers land on each other.

All numbers are from the sample graphics card (200 × 111 mm). Both sides were scanned at
252.2 px per mm (about 4 µm per pixel) and squared with `square.py`.

```bash
python3 tools/find_holes.py scans/card/front_square.jpg holes_front.json --side front --review holes_front.jpg
python3 tools/find_holes.py scans/card/back_square.jpg holes_back.json --side back --review holes_back.jpg
python3 tools/register_sides.py scans/card/front_square.jpg scans/card/back_square.jpg \
        holes_front.json holes_back.json sides.json --review review/
```

A 1.6-gigapixel JPEG has to be decoded from the start for every crop. So the first run
turns each scan into a JPEG-compressed tiled TIFF next to it (about 1.3 GB). After that, a
2048 × 2048 crop takes 0.2 s. `find_holes.py` takes about 2.5 minutes per side with 10
worker processes, and `register_sides.py` takes under a minute. They need OpenCV (with its
`dnn` module), NumPy, SciPy and pyvips.

## Coordinates and the output

Everything is in the squared full-size picture of its side: pixels, and "side mm" = px /
252.2, measured from the picture's top-left corner with y pointing down. Board mm are the
front's side mm. The back-to-front map is

    x_board = a·x_back + b·y_back + c,   y_board = d·x_back + e·y_back + f     (matrix [[a,b,c],[d,e,f]])

plus `local_correction`: a grid of (dx, dy) in mm, every 0.5 mm. It is read bilinearly at the
affine-mapped point and added to it. `sides.json` holds the matrix with its fit statistics,
the correction grid, both outlines (and the back's outline in board mm), and every hole. Each
hole has `side`, `x_mm`, `y_mm`, `d_mm`, `kind` (mounting, th_pad, via or unknown), `seen`
(both, front or back), and `x_board_mm`, `y_board_mm` with the correction already applied.
`find_holes.py` writes the same holes per side, with the full-size pixel centres and the
fit's residual.

## Outline

`background.py`'s `card_mask`, at 1/8 of full size, gives the board. An opening and a closing
remove a few specks, and the contour is sampled every 0.1 mm. Then each point is moved to the
real edge at full size. Along the edge's normal (±0.4 mm, averaged over 9 lines), the colour
distance to the bed is measured, taking the bed's colour from the outer end of the profile.
The edge is the outermost place where that distance is half-way to the board's.

Points are dropped:
- when there's no clear board inside, or no smooth grey bed outside;
- when the edge is blurred (a dark, out-of-focus speck of dirt lying on the bed and touching
  the edge);
- when they stick out more than 8 px from their neighbours' running median (dust, fibres);
- when they lack the laminate rim. A cut board edge shows a thin yellowish rim just inside
  it, and on this card every real edge point has a rim chroma of 20 or more. A connector's
  housing doesn't, nor a latch or a label overhanging the edge; their chroma is under 8.
  This check also runs as a running median over 1.1 mm, and short islands of points that
  pass it are dropped too.

The surviving points (6,005 front, 6,386 back) are simplified to a polygon that stays within
0.03 mm of them: 589 corners on the front, 477 on the back.

![The outline at full size: the PCIe retention tab and the power connector's cut-out](img/registration_outline.jpg)

Left: the bare-laminate retention tab next to the fingers, part of the board. Right: the power
connector sits in a cut-out in the top edge. From the back you can see the laminate edges at
both sides of the cut-out (about 4.4 mm wide), but the connector hides how deep it goes, so
the outline runs straight across.

How precise it is: along the long straight edges, a line fitted to the points leaves 18–60
µm RMS. Within one photo the points scatter by only 5–10 µm. The rest is the scan itself. On
the front's right edge it makes a sawtooth with the photos' 7.5 mm pitch, and the front's
left edge has a 0.15 mm step at a seam.

## Round features (find_holes.py)

Candidates come from the 1/8 copy:
- bare copper rings: the convex hull of each copper blob has to be round, so rings broken
  by vias or half covered by a screw still count. Copper in shade (duller, redder) gets a
  second, stricter pass;
- places where the bed shows through the board;
- solid, round, colourless blobs (solder joints).

Each candidate is then measured at full size with rays from its centre. The rays find where
the copper ends (the ring's outside), where it starts (its hole), or where a hole's or a
joint's colour ends. A robust circle fit, reweighted on the residuals, gives the centre and
the diameter. A smooth solder dome and the bed seen through a hole look alike at 1/8 (both
light and grey). At full size the spread of L* inside tells them apart: 0.5–5.4 for the bed,
7 or more for a joint.

Kinds:
- **mounting**: a hole of 2.5 mm or more, a ring of 4.5 mm or more, or an unplated hole of
  1.2 mm or more;
- **th_pad**: through-hole pads and joints;
- **via**: a ring under 0.9 mm with a hole;
- **unknown**: a bare 0.76 mm copper dot without a hole (a test point).

`d_mm` is the hole where it shows (the bed through it, or a copper ring's inside), otherwise
the outside of the ring or joint. `measured` says which.

| | mounting | th_pad | unknown (test points) |
|---|---|---|---|
| front | 18 (4 corner holes, 3.2–3.3 mm; 3 unplated 1.5 mm holes by the bracket; 11 copper rings, 5.6 mm with 3.1–3.2 mm holes) | 41 | 8 |
| back | 19 (the 6 screw rings are 8–9.5 mm, measured outside) | 47 | 3 |

**Guided search** (in `register_sides.py`, after the registration). A mounting hole or a
through-hole pad found on one side only goes through the board, so the other side is measured
at the mapped place, with the first side's size. It is tried as a copper ring, a joint, a hole,
and as any outline near that size (the colour just inside against just outside). The fit is
accepted if:
- the circle fits within 8 % of the radius with half the rays agreeing, or within 3 % with a
  third of them (a ring half under a connector's body);
- it lies within 0.35 mm of the prediction;
- it is 0.6 to 1.6 times the size.

This found 4 more on each side (`found_as: guided`). On the front, 4 of the power connector's 6
rings now show (shaded, half under the pins), and about 15 of the display connector's 24 pins.

Hand-checked on three crops of 45–60 × 70 mm (every detection drawn at full size, counted by
eye):
- front, power-connector corner: 10 right, 0 false, 2 missed. Of the J10 rings, which are in
  shade and half under the connector's pins, 4 of 6 are found with the guided search and none
  without it; the 2 missed are the square pin-1 pad and a ring fully under a pin;
- front, display-connector side: about 26 right, 0 false, about 9 missed (connector pins on
  square pads). Its 12 plated oval slots are not round, so they aren't looked for;
- back, power connector: 10 right, 1 false (a via of a mounting ring's via circle reported as
  a pad), 7 missed (a dome, the square pin-1 pad, the connector's two plastic pegs, and 4
  fan-connector joints on white silkscreen).

So precision is high and recall is about three quarters for through-hole pins. The fan
connector's pins can't be seen from the front at all: they are inside its white housing. The
mounting holes are all found.

## Vias

Vias are small (a hole of about 0.17 mm in a mask-covered ring of 0.3–0.5 mm), dark, low in
contrast, lit from one side, and there are thousands of them. Hand-made rules either fired on
every gap between silkscreen and pads or missed half the vias. A template from a few vias
found only its own style. A rotation-symmetric template matched clutter, because normalised
correlation discards contrast. What works:

1. **Candidates** at half size: local minima of the blurred L* that are darker than a ring
   around them, at three sizes, one per 0.2 mm. That gives 183,000 on the front and 229,000
   on the back.
2. **A small CNN** (four convolution blocks, 440 KB, `tools/via_cnn.onnx`, run with OpenCV's
   dnn module) looks at a 48 × 48 patch at half size (0.38 mm) around each candidate. The
   input is √L*, a*, b*, and the answer is averaged over four quarter turns. It was trained on
   1,414 patches labelled by eye on contact sheets (444 vias), in five rounds. Each round
   labelled what the previous model got wrong or wasn't sure about. In the last two rounds
   that meant random samples of its detections across the board, because the model had
   learnt to accept vias next to silkscreen and began to accept silkscreen edges too.
   Five-fold cross-validation gives precision 0.94 and recall 0.96 at p = 0.5.
3. **The hole is measured** at full size: rays from the centre, and a circle fitted to where
   the hole's darkness ends. Median hole diameter: 0.19 mm front, 0.17 mm back.

![Vias found on the front (left) and the back (right); green: seen on both sides](img/registration_vias.jpg)

Result: **1,636 vias on the front, 3,794 on the back.** They were checked in two ways.

First, 8 hand-checked crops of 8 × 6 to 12 × 9 mm. A via counts as missed if a hole with a
rim, or a clear dark hole in the silkscreen, has no circle:

| side | crops | found | false | missed | precision | recall |
|---|---|---|---|---|---|---|
| front | 5 (chip edge, passives, a via field between solder balls, a via grid, the GPU ring) | 57 | 1 | 3 | 0.98 | 0.95 |
| back | 3 (under the GPU, passives, a via row by the silkscreen) | 70 | 0 | 8 | 1.00 | 0.90 |

Second, because the crops are mostly plain mask, 100 detections per side picked at random
from the whole board and looked at one by one. These samples were drawn fresh after the last
training round. On the back, 97–98 are vias (2 are silkscreen edges, 1 is unsure). On the
front, 87–94 are vias: 6 are clearly not (a silkscreen arc, a fibre, mask texture on the
GPU's teal substrate, an edge), and 7 are unsure, mostly dark spots at the edge of
silkscreen.

The misses are small holes with no visible rim, vias with debris or a fibre on them, and vias
touching silkscreen. The front shows fewer vias than the back because many of them sit under
parts (the GPU, the memory chips).

`tools/via_train.py` makes the contact sheets, collects the labels and retrains the network.
`tools/via_labels.json` holds the 1,414 labels: the places in side mm and via or not. Training
is seeded and runs PyTorch deterministically, so `via_train.py train tools/via_labels.json
--front ... --back ...` rebuilds `tools/via_cnn.onnx` byte for byte (on the same PyTorch
version). PyTorch is only needed for training.

## Back to front

1. **First guess**: mirror x, and line up the outlines' extents.
2. **The big round features** are paired by mutual nearest neighbours of the same kind, with
   a tolerance that tightens from 1.5 to 0.2 mm. The 29 pairs (mounting holes, the T1
   footprint's rings, the bracket-side holes, the display connector's joints) give a
   mirrored similarity at 99 µm RMS and an affine at 91 µm.
3. **Vias** are paired the same way, with a local correction (below) refitted at each
   tolerance (0.3, 0.15, 0.08 mm): 1,208 pairs.
4. **One affine** is fitted on all 1,237 pairs: **88.0 µm RMS** (max 0.31 mm). A similarity
   gives 97.4 µm. The two sides' scales differ: the affine's scale is 0.99959 in x and
   0.99811 in y. So the back comes out 0.04 % larger than the front in x and 0.19 % in y,
   which is 0.2 mm over the card's height. The turn is −0.065° and the shear 0.005°.
5. **Local correction**: the residuals of all pairs, smoothed with a Gaussian kernel (2 mm)
   that fades to no correction where there are no pairs. It fits the pairs to **32 µm RMS**.
   Leave-one-out, where each pair is predicted from all the others, gives **50 µm RMS** (90 %
   within 73 µm). That is the honest number for a point that wasn't used.
6. **Seen on both sides**: mutual nearest neighbours after the correction, within 0.1 mm for
   vias and 0.3 mm otherwise. That gives **1,210 through vias**, 17 mounting holes and about
   20 through-hole pads. Most of the front's other vias are hidden on the back by parts or
   labels, and the other way round.

An independent check: the PCIe fingers were not used in any of the fits. On both sides they
sit 1.00 mm apart, A side opposite B side. After mapping, the x positions of 76 finger pairs
agree to 72 µm RMS with the affine alone and to 47 µm with the local correction. That
matches the leave-one-out number. What's left is mostly a 41 µm offset, since few vias are
paired that close to the bottom edge. (`fingers_check` in sides.json.)

How many of the through vias are chance? As a control, the mapped back vias were shifted by
fixed offsets and paired again with the same rule. Off-grid shifts (0.5 mm diagonally, 0.37 /
−0.23 mm, 1.3 / 0.9 mm and a few mm) give 0 to 10 pairs instead of 1,210, so under 1 % come
from chance. A shift of exactly 0.7 mm along x or y gives 84–146. That is the via grids' own
pitch, so a shifted grid lands on its neighbours. It isn't chance, and it doesn't matter while
the registration error (0.05 mm) is far below the pitch. With a looser 0.25 mm rule, off-grid
shifts give 12–71 and grid shifts 262–360 out of 1,244, which is why 0.1 mm is used.

![Residuals of the through vias, affine alone and with the local correction](img/registration_residuals.jpg)

Left: the affine alone leaves errors of up to 0.3 mm that change direction from region to
region. Right: with the local correction, what's left is mostly noise.

![Three spots at 100 %: the front, the back mapped onto it, and both blended](img/registration_spots.jpg)

Three spots at 100 % (a mounting hole, the rings of the T1 footprint, and through vias between
the solder balls of a BGA footprint): the front, the back mapped onto it with the local
correction, and both blended.

### Why not better than about 0.05 mm

The scans themselves aren't that exact. Each front photo came out at a slightly different
scale: `stack.py` lined every focus stack up with its first shot, and with the stack plan
that first shot was taken 0–2.8 mm below the board, depending on the tile. Fitted from the
seams, the front tiles' scales spread over 1.95 % (sd 0.48 %), and the back's over 1.1 %.
`stack.py` now lines stacks up with the board-height shot, so future scans won't have this.

For tonight's images, the photo seams carry steps of 0.05–0.15 mm (visible on the outline),
and a smooth correction can't follow a step. So the floor is about 0.05 mm with the local
correction, and about 0.09 mm with one affine transform. The PCIe fingers show the same thing.
Their pitch is exactly 1.00 mm, but they measure 252.61–252.68 px per mm on the front and
253.04–253.12 on the back, not the nominal 252.2. And fitting the fingers' x positions
together with the holes pulls the holes 20 µm further off. Each part of the scan has its own
scale.

## Limits

- Through-hole pins under tall parts can't be seen from the front. Connector pins on square
  pads, plated oval slots, and pins on white silkscreen are missed or skipped.
- Vias under parts aren't seen from that side, and tented vias without a visible hole are
  missed. "seen: front" or "seen: back" doesn't prove that a via is blind.
- The power connector's cut-out depth is unknown.
- The CNN was trained on this card (black solder mask, this lighting). Another board needs a
  new labelling round: contact sheets of candidates, labels by eye, then retrain.
