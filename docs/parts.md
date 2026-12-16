# Parts: from the scans to footprints with designators

`tools/find_parts.py` finds the parts on one scanned side of a board, measures them, picks a
KiCad footprint for each with `tools/footprints.py` and gives it the reference designator printed
next to it. The output is one JSON file per side, in that side's own millimetres: pixels of the
squared full-size scan divided by the scale (252.2 px per mm on the sample card, from the PCIe
fingers), x right, y down. The back is not mirrored here: a back-side scan is treated as a top
view of the back, and whoever builds the board mirrors the footprint when it goes on B.Cu.

Status: first full version, made in one night on the sample card (an NVIDIA P106-090 mining
card). Numbers below are from that card.

![Front, GPU power stage: MOSFETs, chokes, capacitors and the controller as footprints, chips in
green, empty footprints in yellow, pads in blue, pin 1 in red](img/parts_power_stage.jpg)

## What it finds, and how

| What | How | On the sample card |
|---|---|---|
| Designators | RapidOCR at 1/2, 1/4 and 1/8 of full size, each tile also turned 90 degrees; readings at one spot vote. Light print on dark mask, 1.1 to 3 mm tall (part markings are smaller, the chokes' embossed "R22" bigger); text inside a fitted part's outline is its marking. Designators read by eye on hand-placed parts win over the OCR. | front 121, back 154 labels; ~95 % read right (hand-checked front sheet) |
| Repeated big parts (power MOSFETs, chokes, GDDR5 memory, tantalums) | Template matching of one measured example at four rotations; the example's geometry (pads, pin 1) carried to every match | 15 PDFN-8 MOSFETs, 5 chokes, 6 GDDR5, 5 tantalums |
| Round capacitors | The bright aluminium top (or a value the OCR read on it) as a seed, then the silkscreen ring around it: printed on the board, so it gives the footprint's centre, while the top of a 9 mm can is shifted up to 1.4 mm by parallax. The stripe on the top is the negative lead. | 10 of 10 |
| One-of-a-kind ICs and connectors | Placed by eye on a gridded crop (package, rough centre, angle read from the pin-1 mark), then fitted to the solder: the footprint's pads are slid over the solder mask until most of their copper lands on solder | 21 front, 10 back |
| Small transistors and chip resistors with a printed code | A code the OCR read (K72, 1P, 2R2, 101) sits only on a fitted part: each is tried as the packages that code can be on, fitted to the solder. The code runs along a SOT's long side, which gives its turn (the solder alone often picks a wrong one) | 21 |
| Two-terminal chips (0402 to 2512) and empty two-pad footprints | Rectangle candidates from pairs of solder blobs and from whole bright or coloured components (rows of identical chips cut apart); a gradient-boosting classifier trained on 1472 hand-labelled rectangles says part, empty footprint or nothing | front 231, back 460 fitted |
| PCIe edge | The library footprint fitted to the gold fingers found in the scan | 81 fingers, pitch 1.0025 mm |
| BGA balls | Measured on the card's two empty GDDR5 footprints (bare balls): 17 rows x 10 columns, 0.8 mm; the footprint is generated from that ball map | fitted to 0.018 mm |

The GPU itself is an outline only: its balls are hidden under the package.

**Solder vs silkscreen.** Both are bright and colourless. Silkscreen lines are told apart by
shape (straight runs at least 1 mm long and at most 0.42 mm wide that belong to a drawing at
least 1.8 mm across) and by being whiter (L* about 230 against 160 for a capacitor's end caps).
Before that second rule, the end caps of 1206 capacitors were taken for silkscreen and cut the
parts in two.

**Fitted or empty?** On this card a resistor's black body is as dark as the solder mask, and so
is a SOT-23's. Two pads with mask between them can be an empty footprint or a part; the
classifier learns the difference from the shape of the solder (a part's end caps are as wide as
its body and short along it, and the body bridges the gap edge to edge). For transistors that
didn't work well enough, so they are taken only where a marking was read.

**Labels to parts.** Each label goes to the part whose outline is nearest and whose kind suits
the label's prefix (C to capacitors, MQ and Q to transistors, ...), closest pairs first; where
two labels are about as close to one part, the one with no other part nearby takes it. Labels
half hidden under a part (the chokes' L6, L24) are given by hand. Ids stay the same from one run
to the next, so a netlist made from one version still points at the right parts.

## Checked how

**Held-out crops.** Six 12 x 12 mm crops picked at random, three per side, none overlapping a
region the classifier was trained on, every fitted chip marked by hand on a millimetre grid:
30 fitted chips, 23 found (recall 77 %), 2 false finds (precision 92 %). Two of the six are
full of empty footprints (nothing fitted): one false find there. The first version of the
classifier, trained on fewer and easier regions, found 63 % at 83 % on the same crops. What
is missed: black 0402 resistors next to each other, chips squeezed between others, and some
tinned empty pads are still taken for parts.

**Placement.** A second session checked every placed footprint against the scan (how much of
each pad lands on solder). That found chips measured a size too big (the solder at their ends
makes them look longer): sizes now come from where the measurements cluster (an 0402 measures
about 1.25 x 0.55 mm over its solder, an 0603 2.5 x 0.95, an 0805 2.5 x 1.4, a 1206 3.3 x 1.8),
each chip takes its library footprint's pads, and a small refit along the part (never across
it) moves it where its pads cover clearly more solder. Pin 1 of all 62 parts that have one
landed on the right pad (median 0.007 mm).

**Designators.** About 95 % of the OCR's labels read right on a hand-checked front sheet.
Labels whose own footprint was found pair right; a label next to an empty transistor
footprint (not listed, see below) stays unpaired rather than land on a neighbour.

Counts on the sample card: front 290 fitted parts (231 0402 to 2512 chips) and 219 empty
footprints; back 497 fitted (460 chips) and 211 empty.

![Back: rows of 1206 capacitors cut apart, a tantalum-free corner, the uP1962S, B3103 MOSFETs and
the empty transistor footprints on the right (not listed: no marking, no body)](img/parts_back.jpg)

## Limits

- Multi-pin footprints left empty (SOT, SO-8, connectors) are not listed: only two-pad empty
  footprints and the empty BGA footprints are.
- Pin 1 is read from a mark where there is one; where there isn't (several DFNs, SOT-23-5), the
  angle is the footprint's default and pin 1 may be wrong. Each such part says so in `how`.
- A code-marked resistor is sometimes fitted as a smaller chip at one end of the real one.
- J10 (the PCIe 6-pin power header) has its two rows of holes 4.3 mm apart; every Mini-Fit Jr
  2x03 footprint in KiCad 9 has 5.5 mm. Its pads are given as measured, with no library
  footprint.
- Empty transistor footprints: finding them from their labels was tried (fit a SOT-23 to the
  bare pads nearest the label, or look for three pads in the SOT-23 triangle) and dropped:
  silkscreen digits and neighbours' pads passed as pads.
- Two-terminal parts get R or C from their body colour (beige, brown, white: capacitor; black:
  resistor) unless a label says otherwise; inductors and diodes in chip packages come out as R
  or C.
- KiCad 9's `BUS_PCIexpress_x16` doesn't fit this card's edge exactly: the gap at the key is
  4.0 mm on the card and 3.0 mm in the footprint. The footprint is aligned on the long section
  (B12-B82, which carries most signals; median residual 0.026 mm), so its short section (B1-B11)
  sits 1.06 mm off the card's fingers.

## How to run

```
python3 tools/find_parts.py front_square.jpg parts_front.json --side front --work cache \
        --other-half cache/back_half.npy --sides sides.json
python3 tools/find_parts.py back_square.jpg parts_back.json --side back --work cache \
        --sides sides.json --front-parts parts_front.json
```

Needs OpenCV, NumPy, SciPy, scikit-image, scikit-learn, RapidOCR (with onnxruntime) and KiCad's
`pcbnew` module and footprint library (`KICAD_FOOTPRINTS` if not in `/usr/share/kicad/footprints`).

- The scans are the published full-size images of boardscan-images (`graphics-card-front`,
  `graphics-card-back-v3`), squared with `square.py`. Read once at half size (about 1.3 GB as an
  array per side, kept in `--work`).
- OCR at three scales: about 4 minutes per side on 4 cores, kept in `--work`.
- The classifier is trained from `tools/parts_labels.json` (1472 hand-labelled rectangles on both
  sides of the sample card, with the side, the rectangle in side mm and the class) the first time
  it is needed: about 7 s, deterministic (fixed seed). Training crops the labelled regions out of
  both sides, so the first run needs the other side's half-size array too (`--other-half`; it is
  written by the other side's run, or by any run on that side). The trained model is a pickle
  kept in `--model-cache` (default `--work/parts_model.pkl`): it is made on your machine and
  never committed. Cross-validated on the labels: fitted part precision 0.98, recall 0.92;
  on crops it never saw, 92 % and 77 % (see above).
- After that a side takes about a minute (10 cores).
- `ids_<side>.json` in `--work` keeps part ids stable between runs.

The card-specific data (the examples to match, the hand-placed parts, the transistor codes, the
labels hidden under parts) are tables in `find_parts.py` named `SAMPLE_CARD_*`. Another card
needs its own; the rest is general.

## Output format

```
{"side": "front", "image": "...", "px_per_mm": 252.2,
 "parts": [{"id": "f0001", "x_mm", "y_mm", "w_mm", "h_mm", "angle_deg", "package",
            "footprint": "Lib:Name" or null, "designator" or null, "marking" or null,
            "height_mm" or null, "confidence", "pads": [{"x_mm", "y_mm", "w_mm", "h_mm", "shape",
            "number"?}], "pin1": [x, y] or null, "populated": true/false, "how": "..."}],
 "unpaired_labels": [{"text", "x_mm", "y_mm"}]}
```

`angle_deg` turns counter-clockwise as displayed, 0 = the footprint as drawn in the library.
`pads` are in side mm, absolute. `footprint_generated` describes a generated footprint (GDDR5).
