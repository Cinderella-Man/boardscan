# Parts: from the scans to footprints with designators

Work in progress (night of 2026-12-15/16). `tools/find_parts.py` finds the parts on one scanned
side of a board, measures them, picks a KiCad footprint with `tools/footprints.py` and gives each
the reference designator printed next to it. The output is one JSON file per side, in that side's
pixels turned into millimetres (x right, y down, 252.2 px per mm on the sample card).

## Method, in short

- **Designators.** RapidOCR reads the silkscreen at three scales (1/2, 1/4 and 1/8 of the full
  size), each tile also turned by 90 degrees; readings at the same spot vote. A reading counts as
  a designator when it is light print on the dark mask and 1.1 to 3 mm tall (part markings are
  smaller, embossed choke markings bigger).
- **Repeated parts** (the power MOSFETs, the chokes) are found by template matching one measured
  example at four rotations.
- **Round capacitors**: the bright aluminium top, then the silkscreen ring around it, which is
  printed on the board and so gives the footprint's centre (the top of a 9 mm can is shifted by
  parallax by up to 1.4 mm). The stripe on the top marks the negative lead.
- **One-of-a-kind ICs** are placed by eye on a gridded crop and then fitted to the solder:
  the footprint's pads are slid over the solder mask until most of their copper lands on solder.
- **Two-terminal parts** (resistors, capacitors) and empty two-pad footprints: rectangles from
  pairs of solder blobs and from whole bright or coloured components, scored by a classifier
  trained on hand-labelled examples.
- **Pairing**: each label goes to the part whose outline is nearest and whose kind suits its
  prefix (C to capacitors, MQ and Q to transistors ...), closest pairs first.

Numbers, limits and how to run will follow with the whole-board version.
