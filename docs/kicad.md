# From the scans to KiCad

What `tools/board2kicad.py` and `tools/board2sch.py` make of a scanned board, how to run them,
and how far it got on the sample graphics card. The pieces they combine come from three tools
with docs of their own: [registration.md](registration.md) (outline, holes and vias, and how the
back maps onto the front), [parts.md](parts.md) (parts, footprints and designators) and
[copper.md](copper.md) (the copper seen on the two outer layers).

![KiCad's 3D view of the board traced from the scans of the sample card's front: the outline,
holes, every part as a library footprint with its designator, the copper and the PCIe edge
(no 3D models of the parts)](img/kicad_front.jpg)

## What comes out

**A KiCad board** (`board2kicad.py`) with:

- the outline (Edge.Cuts) and the holes: mounting holes and plated holes as footprints, small
  ones as vias;
- every part as a footprint from KiCad's own library, named after its printed designator,
  turned and, on the back, mirrored so that its pads land on the pads seen in the scan. Empty
  footprints, pads with nothing fitted, are placed too and marked DNP, because copper still
  runs to them;
- the copper traces seen on both outer layers as tracks, and the vias;
- nets: everything that touches is joined (tracks to tracks, tracks to pads by the pad's real
  shape, a via to a pad only when it sits in it, vias to both layers), and each connected group
  becomes a net named after its first pad. A track that runs from one pad of a part to another
  pad of the same part joins nothing: it is the part's edge or a line seen under it;
- both scans as reference images on their own layers (`Scan.Front`, `Scan.Back`, the back
  mirrored into place), so you can check anything against the photo and trace more by hand.

**A schematic** (`board2sch.py`): every footprint as a symbol, placed where it sits on the board,
and every connected pin labelled with its net. KiCad joins pins with the same label, so the
schematic has the board's connectivity without a single wire. It is a starting point to tidy by
hand, not a readable diagram. `--region` cuts out one section and `--side` one side. A net that
reaches only one pin on the sheet (a trace that goes out of sight) gets no label, unless
`--all-labels`; empty footprints and plain holes are left out unless `--dnp`. On the sample
card the whole-card schematic (895 symbols) gives, through KiCad's own netlist export, exactly
the board's 25 nets that join two or more fitted pins (16 seen, 9 inferred).

## Running it

```bash
tools/board2kicad.py card.kicad_pcb --sides sides.json \
    --parts parts_front.json parts_back.json --copper copper_front.json copper_back.json \
    --images front_q8.jpg back_q8.jpg --image-px-per-mm 31.525 --report card.json
tools/board2sch.py card.kicad_pcb card.kicad_sch                         # the whole board
tools/board2sch.py card.kicad_pcb power.kicad_sch --region 15 8 85 95 --paper A2
```

- Needs KiCad 9's Python module (`pcbnew`) and its footprint library (`/usr/share/kicad/footprints`,
  or set `KICAD_FOOTPRINTS`). The schematic's symbols are drawn by the tool, so no symbol
  library is needed.
- `--images` are the squared scans at any size; give their px per mm (252.2 at full size on the
  sample card, so 31.525 for an eighth). They are embedded at `--image-um` (default 50 µm per
  pixel); at that size the board file is about 47 MB.
- `--links` adds connections known another way: a JSON list of named nets with their pins, for
  example measured with a meter, or inferred from the circuit. See below.

## How the footprints are placed

- The library footprint is placed by the middle of its pads, not by its origin (a radial
  capacitor's origin is its pad 1), then nudged once onto the measured pads.
- Of the four quarter turns from the measured angle, the one whose pads land closest to the
  measured pads wins. Many packages look nearly the same turned half way round (a MOSFET, a
  chip's rows of pins), so where pin 1 was seen, pad 1 must land on it.
- On the back the footprint is flipped first. KiCad's `Flip` with `FLIP_DIRECTION_LEFT_RIGHT`
  negates the footprint's local y, and its orientation then turns counter-clockwise as shown.
  The tool works out where the pads will land with the same arithmetic, picks the best turn, and
  only then puts the one footprint on the board. (`Flip` crashes on a footprint that isn't on a
  board yet.)
- A part with no library footprint gets one built from its measured pads. A moulded choke,
  whose pads are hidden under it, gets two terminals at the ends of its long side, marked as
  approximate.

On the sample card, 1,379 parts were placed this way on the two sides (895 fitted, 484 empty
footprints). Checked against the scans with [board_check.py](board_check.md), the pads land on
metal with a median score of 0.958 (quartiles 0.90 and 0.99), all 15 polarised capacitors are
the right way round, and all 62 parts with a visible pin 1 have pad 1 on it.

## What the copper can and can't tell

On this card the solder mask is black, and a trace under it shows only as a faint ridge. The
copper tool finds those, the pads and the vias, but:

- **Copper pours don't show at all.** Under black mask there is no tone or colour difference
  between mask over copper and mask over bare laminate. The planes that carry power (12 V,
  ground, the GPU core supply, each phase's switch node) are invisible.
- **Traces end where they go out of sight**: under a part, or into a via towards an inner layer.
  Of the front's 3,870 free trace ends, 3,480 end at neither a pad nor a via.

So the nets the outer layers give are small pieces. With both sides' parts, copper (10,852 track
segments, 7.8 m on the front and 5.0 m on the back) and vias (5,430 from the registration and
1,473 more that only the copper tool saw), 29 nets join two or more pads, and only 16 of them
join two fitted pins. (With the 9 inferred power nets below, that makes 38 and 25.)

Joining has to be strict, or it makes up connections. Testing against a pad's bounding box
instead of its shape let the vias between a memory chip's balls chain 62 balls into one "net";
tracks running under a part joined its two pads. The report (`--report`) lists the joins that
are almost always wrong, to look at first: a two-pad part with both pads on one net, and a
transistor whose gate shares a net with another pin. On the sample card three are left, all
small two-pad resistors. Real connectivity needs either probing, with a meter or a
spring-loaded probe on the CNC (see [probing.md](probing.md) and
[research/pcb-reverse-engineering.md](research/pcb-reverse-engineering.md)), or the inner
layers.

## Inferred connections (`--links`)

Where the circuit makes the connection plain, it can go in by hand, clearly labelled. On the
sample card's GPU power stage, each choke has one MDU1513 MOSFET above it and two MDU1511s below
it: the usual buck phase, one high-side and two paralleled low-side transistors. So:

| net | pins |
|---|---|
| `+12V (inferred)` | the high-side drains, and the four 330 µF 16 V capacitors' + (input capacitors) |
| `GND (inferred)` | the low-side sources, and every large capacitor's − |
| `SW_<choke> (inferred)`, one per phase | the high-side source, the low-side drains, and the choke's end towards them |
| `VCORE (inferred)` | the four GPU chokes' other ends and the five 1200 µF 2.5 V capacitors beside them |
| `FBVDDQ (inferred)` | the fifth choke (run by a separate single-phase controller) and its capacitor; most likely the memory rail |

```json
[{"name": "SW_L4 (inferred)", "why": "one MDU1513 above the choke, two MDU1511 below: a buck phase",
  "pins": [["MQ1", "1"], ["MQ1", "2"], ["MQ1", "3"], ["MQ2", "5"], ["MQ3", "5"], ["L4", "1"]]}]
```

A pin is `[designator, pad]`, or `["@<part id>", pad]` for a part whose label couldn't be read.
The schematic of that section then reads as five phase rows (MOSFETs, choke, capacitor), with
the inferred nets named as such. KiCad's own netlist of the schematic
(`kicad-cli sch export netlist`) joins exactly the pins given.

![The power stage's first schematic, from board2sch.py: each phase's MOSFETs, choke and
output capacitor, with the inferred nets (+12V, GND, SW, VCORE, FBVDDQ) and the measured ones as
labels](img/kicad_power_schematic.jpg)

The back of the same board, seen from below:

![KiCad's 3D view of the traced back](img/kicad_back.jpg)

One thing to watch: KiCad's PCIe edge connector footprint brings board-edge lines of its own;
`board2kicad.py` moves every footprint's Edge.Cuts lines to Dwgs.User, because the outline
measured in the scan is the board's and the two together don't make a closed shape.
