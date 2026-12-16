# Parts: from the scans to footprints with designators

`tools/find_parts.py` finds the parts on one scanned side of a board, measures them, picks a
KiCad footprint for each with `tools/footprints.py` and gives it the reference designator printed
next to it. The output is one JSON file per side, in that side's own millimetres: pixels of the
squared full-size scan divided by the scale (252.2 px per mm on the sample card, from the PCIe
fingers), x right, y down. The back is not mirrored here: a back-side scan is treated as a top
view of the back, and whoever builds the board mirrors the footprint when it goes on B.Cu.

Made in one night on the sample card (an NVIDIA P106-090 mining card); numbers are from that
card. **Headline:** front 327 fitted parts and 237 empty footprints, back 564 fitted and 246
empty; every fitted part has a KiCad footprint (from the library, or generated for the GDDR5
memory and the power header; the GPU and the chokes are outlines). On six random crops never
used in training, 90 % of the fitted chips are found and 90 % of what is found is right; all
62 parts with a pin-1 mark have pin 1 on the right pad; the OCR reads 90-95 % of the printed
designators right, and 219 parts carry one. The GPU power stage (15 MOSFETs, 5 chokes, 10
cans, the uP9511S controller and the parts around them) was checked part by part by eye.

![Front, GPU power stage: MOSFETs, chokes, capacitors and the controller as footprints, chips in
green, empty footprints in yellow, pads in blue, pin 1 in red](img/parts_power_stage.jpg)

## What it finds, and how

| What | How | On the sample card |
|---|---|---|
| Designators | RapidOCR at 1/2, 1/4 and 1/8 of full size, each tile also turned 90 degrees; readings at one spot vote. Light print on dark mask, 1.1 to 3 mm tall (part markings are smaller, the chokes' embossed "R22" bigger); text inside a fitted part's outline is its marking. Designators read by eye on hand-placed parts win over the OCR. | front 121, back 154 labels; 95 % (front) and 90 % (back) read right, every label checked by eye |
| Repeated big parts (power MOSFETs, chokes, GDDR5 memory, tantalums) | Template matching of one measured example at four rotations; the example's geometry (pads, pin 1) carried to every match | 15 PDFN-8 MOSFETs, 5 chokes, 6 GDDR5, 5 tantalums |
| Round capacitors | The bright aluminium top (or a value the OCR read on it) as a seed, then the silkscreen ring around it: printed on the board, so it gives the footprint's centre, while the top of a 9 mm can is shifted up to 1.4 mm by parallax. The stripe on the top is the negative lead. | 10 of 10 |
| One-of-a-kind ICs, connectors and missed parts | Placed by eye on a gridded crop (package, centre, angle read from the pin-1 mark); ICs are then fitted to the solder (pads slid over the solder mask until most of their copper lands on solder), chips, inductors and crystals keep the measured centre | 37 front, 12 back |
| Small transistors and chip resistors with a printed code | A code the OCR read (K72, 1P, 2R2, 101) sits only on a fitted part: each is tried as the packages that code can be on, fitted to the solder. The code runs along a SOT's long side, which gives its turn (the solder alone often picks a wrong one) | 21 |
| Empty SOT-23 footprints | Three bare pads in the SOT-23 triangle, found on the bright mask opened by a disk wider than a silkscreen line (so digits can't pass for pads), nothing else between them | 8 front, 27 back |
| Two-terminal chips (0402 to 2512) and empty two-pad footprints | Rectangle candidates from pairs of solder blobs, from whole bright or coloured components (rows of identical chips cut apart) and from end caps alone (for chips in tight silkscreen frames or with dark bodies); a gradient-boosting classifier trained on 1472 hand-labelled rectangles says part, empty footprint or nothing | front 267, back 536 fitted chips |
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
didn't work well enough, so they are taken only where a marking was read; three bare pads in
the SOT-23 pattern are an empty SOT-23 footprint. The card's SOT-23 land has its rows 2.4 mm
apart, as KiCad's `SOT-23W` (plain `SOT-23`: 1.9 mm): its pads cover more solder on 18 of 20
fitted SOT-23s, so it is used.

**Labels to parts.** Each label goes to the part whose outline is nearest and whose kind suits
the label's prefix (C to capacitors, MQ and Q to transistors, ...), closest pairs first; where
two labels are about as close to one part, the one with no other part nearby takes it. Labels
half hidden under a part (the chokes' L6, L24) are given by hand. Ids stay the same from one run
to the next, so a netlist made from one version still points at the right parts.

## Checked how

**Held-out crops.** Six 12 x 12 mm crops picked at random, three per side, none overlapping a
region the classifier was trained on, every fitted chip marked by hand on a millimetre grid:
30 fitted chips, 27 found (recall 90 %), 3 false finds (precision 90 %). Two of the six are
full of empty footprints (nothing fitted): one false find there. On the same crops the first
classifier (fewer, easier labels) found 63 % at 83 %, and before the two end-cap candidate
sources 77 % at 92 %: most misses had had no candidate rectangle at all, because a tight
silkscreen frame merged with the end caps, or a dark capacitor body joined neither cap. Still missed: some black 0402 resistors side by side; still taken
for parts: some pairs of tinned empty pads. A further labelling round aimed at those made the
held-out numbers worse (80 % at 83 %) and was dropped.

**Placement.** A second session checked every placed footprint against the scan (how much of
each pad lands on solder). That found chips measured a size too big (the solder at their ends
makes them look longer): sizes now come from where the measurements cluster (an 0402 measures
about 1.25 x 0.55 mm over its solder, an 0603 2.5 x 0.95, an 0805 2.5 x 1.4, a 1206 3.3 x 1.8),
each chip takes its library footprint's pads, and a small refit along the part (never across
it) moves it where its pads cover clearly more solder. Pin 1 of all 62 parts that have one
landed on the right pad (median 0.007 mm).

**Designators.** Every label the OCR kept was checked by eye: front 95 % right, back 138 of
154 (90 %; wrong: phantoms in vias and in other printing, fragments such as C9 from C902,
misreads such as Q371 for Q37). The number of scales that read a label doesn't separate right
from wrong (wrong ones: 7 read once, 5 twice, 1 three times; right ones: 9, 25, 103), so a
label's `designator_source` says how many scales read it. Labels pair with parts closest first;
a label whose own footprint wasn't found stays unpaired rather than land on a neighbour, and a
text read twice goes to the closer part only.

Counts on the sample card: front 327 fitted parts (267 chips from 0402 to 2512) and 237 empty
footprints, 103 named, 22 labels unpaired; back 564 fitted (536 chips) and 246 empty, 116
named, 35 labels unpaired. Most unpaired labels belong to footprints at the board's edges or in
clusters whose pads aren't seen (under the bracket, empty multi-pin footprints).

**Power stage, part by part.** The front from x 12 to 92 mm was looked over tile by tile against
the overlay. That found and fixed: U13 (a 3 x 3 mm DFN-8 at 0.5 mm, first taken for a PowerPAK),
Y1 (a 5032 crystal on a 7050 land: the 7050 footprint is used), L20 (0.4 mm off, dragged by a
solder fit: parts placed by eye now keep their measured centre), C1238 and Q526 (missed), the
empty lands C258, C270, C1254, C1255, R996, R997, U1 and U4 (SO-8), and two labels on the wrong
neighbour.

![Back, right edge: empty SOT-23 footprints (magenta, unpopulated) named from their labels, the
B3103 MOSFETs, fitted chips in green, empty two-pad footprints in yellow](img/parts_back.jpg)

## Limits

- Empty footprints with more pins than a SOT-23 (SO-8, SOT-23-5/6, connectors) are not listed.
- Pin 1 is read from a mark where there is one; where there isn't (several DFNs, SOT-23-5), the
  angle is the footprint's default and pin 1 may be wrong. Each such part says so in `how`.
- A code-marked resistor is sometimes fitted as a smaller chip at one end of the real one.
- J10 (the PCIe 6-pin power header) has its two rows of holes 4.3 mm apart; every Mini-Fit Jr
  2x03 footprint in KiCad 9 has 5.5 mm. Its pads are given as measured, with no library
  footprint.
- Empty SOT-23 footprints are found only where their three pads stand alone (35 of them); the
  first attempts, seeded from the labels and using the library's narrow SOT-23 pattern, let
  silkscreen digits and neighbours' pads pass as pads.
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
  on crops it never saw, 90 % and 90 % (see above).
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
