# The night of 2026-12-15/16: from the scans to KiCad

The goal: take the two finished scans of the sample graphics card (front and back, about
4 µm per pixel) as far as possible towards a KiCad design with every part and every connection.
One night of software work, with no camera or CNC involved. Three pieces ran in parallel, each
with its own tool and doc, and one more put them together:

| piece | tools | doc |
|---|---|---|
| the outline, the holes and vias, and how the back maps onto the front | `register_sides.py`, `find_holes.py`, `via_train.py` | [registration.md](../registration.md) |
| every part as a footprint with its printed designator | `find_parts.py`, `footprints.py` | [parts.md](../parts.md) |
| the copper on the two outer layers | `find_copper.py` | [copper.md](../copper.md) |
| one KiCad board and a first schematic | `board2kicad.py`, `board2sch.py` | [kicad.md](../kicad.md) |
| the board checked against the scans; a plan for probing | `board_check.py`, `probe_plan.py` | [board_check.md](../board_check.md), [probing.md](../probing.md) |

![KiCad's 3D view of the board traced from the scans of the front](../img/kicad_front.jpg)

## What came out

- **The two sides, registered.** Outline to a few hundredths of a millimetre. The back maps onto
  the front with an affine fit to 88 µm rms, and to 50 µm with a local correction (checked
  independently on the PCIe fingers: 47 µm).
- **Holes and vias.** On the front, 18 mounting holes, 41 through-hole pins and 1,636 vias; on
  the back 19, 47 and 3,794. 1,210 vias are seen at the same place on both sides, so they go
  through the board, with under 1 % by chance. The via finder is a small network trained on
  1,414 hand-labelled patches, rebuilt byte for byte from those labels.
- **Parts.** About 830 fitted parts and 370 empty footprints, each with a footprint from
  KiCad's library. The memory chips get a ball map measured on the card's two empty memory
  footprints. On hand-checked crops, 86 % of the small parts are found, with 97 % of what is
  found right.
- **Copper.** About 14 m of traces on the two sides: 81 % found whole on hand-checked crops,
  15 % in part. Plus pads and vias, joined into small groups.
- **One KiCad board** with all of it, both scans as reference images, and a first schematic.
  Checked against the scans:
  - pads land on metal (median score 0.92), with no board-wide offset;
  - all 15 polarised capacitors are the right way round;
  - all 62 parts with a visible pin 1 have pad 1 on it;
  - the tracks sit on their traces (6 µm).

## What was learnt

**Copper pours don't show through black solder mask.** No tone or colour difference was
measurable between mask over copper and mask over bare laminate. The planes that carry power
are invisible, and a trace that goes under a part or into a via is lost. So the outer layers give
only small pieces of nets: about 50 nets join two or more pads. The power stage's main
connections went in by hand, inferred from the circuit and labelled as inferred. Its schematic
then reads as five phase rows. See [kicad.md](../kicad.md).

**Joining has to be strict, or it invents connections.** Testing a via against a pad's
bounding box instead of its shape chained 62 balls of a memory chip into one "net". A line seen
under a part joined its two pads. Pads are now tested by their real shape. A track that runs from
one pad of a part to another pad of the same part joins nothing. The board's report lists the
joins that are almost always wrong (a shorted two-pad part, a gate on another pin's net), to
look at first.

**Each merged photo had its own scale.** `stack.py` lined every focus stack up with its first
shot. With the per-photo stack plan the first shot sat 0 to 2.8 mm below the board depending on
the photo, and each photo came out magnified differently: the front's photos spread over 1.95 %
in scale. That made the front's seams worse than the back's and set a floor of about 0.05 mm
on everything measured across photos. Lining each stack up with the shot focused on the board
fixed the worst seams by 60–95 %. It is now `stack.py`'s default. Resizing the finished
photos instead only half worked, because the stitcher then placed them less consistently.

**A shifted control must avoid the grid.** Counting vias that match across the two sides by
chance (shift one side, count again), a shift of 0.7 mm gave far too many chance matches. The
via fields sit on a grid of about that pitch. Shifts off the grid give the real chance rate.

**Measure precision on fresh samples.** The via network's first rounds looked good on the crops
it was tuned on, but a fresh random sample of what it found on the front was only 79 % vias. It
had learnt "next to silkscreen". Labelling random samples of its own output fixed that.

## What it would take to get the real nets

Probing. A spring-loaded probe on the CNC, with fixed leads into a PCIe socket and clips on the
power rails, can find every net that reaches an exposed pad. [probing.md](../probing.md) works
it out for this card:
- **Points:** 10,058 touchable.
- **Fiducials:** four corner holes, for putting the card back on the bed.
- **Heights:** a safe travel height for each point.
- **Time:** about 2.1 hours for the parts' pads (8.5 hours with the vias). The power stage alone
  takes 0.7 to 2 hours.

The nets that run between the GPU and its memory, ball to ball on inner layers, stay out of reach
short of X-ray or taking the board apart layer by layer.
