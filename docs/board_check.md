# Checking the KiCad board against the scans

`board2kicad.py` puts everything the scan tools found into one KiCad board. `tools/board_check.py`
draws that board back onto the scans and looks at what lies under each pad. It answers a
practical question: does every footprint sit on its part, at the right size?

```bash
python3 tools/board_check.py card.kicad_pcb sides.json scans/card/front_square.jpg \
        scans/card/back_square.jpg check/ [--origin 30,30] [--workers 8]
```

It writes `check/board_check.json` (a score per part and per pad, the flags, overall numbers,
the suspect lists) and `check/board_check_worst.jpg` (the 40 worst parts, pad outlines drawn).
The whole board takes about 15 s with 8 worker processes. It needs KiCad's `pcbnew` (KiCad 9)
and OpenCV, NumPy, SciPy and pyvips in the same Python. One way to get them: a venv made with
`--system-site-packages` from the Python that has `pcbnew`.

## Method

**From the board to the scans.** The board's sheet mm, minus `board2kicad.py`'s origin
(30, 30), are board mm, which are the front's side mm. Back pads go through the inverse of
`register_sides.py`'s affine and local correction (iterated, since the correction is read at
the mapped point) into the back scan. Each pad's outline comes from KiCad itself
(`GetEffectivePolygon`). SMD parts are checked on their own side. Through-hole parts are
checked on the other side: from above, their pads are hidden under the body, but from below
the solder joints show.

**What lies under a pad.** At half size (8 µm per pixel), every pixel is one of:
- **metal**: colourless and bright (solder, tinned terminals), or streaky and full of
  highlights, or bare copper, or gold. Shiny terminals mirror the dark surroundings, so they
  are often as dark as the mask; their texture is what tells them apart;
- **mask**: dark and smooth;
- **flat white**: mostly silkscreen, though a smooth tinned terminal can look the same;
- **other**: part bodies, ceramic, labels.

A pad's score is the share of its *core* that is metal or flat white. The core is the middle
60 % of the pad, which a part's terminal covers when the footprint sits right; the pads of a
library footprint are larger than the terminals, so their rims often lie on mask. A part's
score is the mean over its pads.

**Placement.** The footprint is slid over the picture within ±0.6 mm, with a contrast
template: bright inside the pads, minus bright in a ring 0.08–0.2 mm around them. Silkscreen
lines are bright on both, so sliding onto them gains nothing. A part counts as **shifted**
when the best place gains 0.15 or more in contrast, lies 0.08 mm or more away, and isn't at
the edge of the search. For two-pad parts the pad pitch is also scaled from 0.6 to 1.4. When
another pitch fits better by 0.1 or more, and differs by 20 % or more, the part is flagged
**package_size**.

**Flags per part**:
- `pads_on_mask`: a pad whose core is half or more bare mask;
- `shifted` (with the suggested shift in board mm);
- `package_size` (with the better pitch factor).

## Results on the sample card (first pass)

1,189 footprints checked (502 on the front, 687 on the back; 11 through-hole parts checked
from below; 367 marked DNP). The median score is 0.92 (quartiles 0.85 and 0.97). Medians per
footprint family:

| family | median | note |
|---|---|---|
| Resistor_SMD | 0.95 | |
| Capacitor_SMD | 0.90 | |
| Package_TO_SOT_SMD | 0.86 | |
| Capacitor_THT | 1.00 | joints, seen from below |
| Package_DFN_QFN | 0.60 | the exposed pad lies under the body |
| Package_SO | 0.43 | narrow dark legs: see the limits |
| Inductor_SMD, chokes | 0.36 | the terminals lie under the body |
| Capacitor_Tantalum_SMD | 0.45 | |

Suspects: 42 parts with `pads_on_mask` (37 front, 5 back), 42 `shifted` (12 front, 30 back),
43 `package_size` (9 front, 34 back). Most of the `package_size` flags are 0603 resistor
footprints that fit far better at 0.6–0.7 × the pitch, so the parts are probably 0402.

![The 40 parts that fit worst, pad outlines in green; magenta: the suggested shift](img/board_check_worst.jpg)

Is there a systematic placement error? Each part's best shift was measured whether or not it
is flagged. Among the parts where a shift helps at all (gain over 0.05), the median shift is
(−0.08, +0.10) mm on the front and (+0.08, −0.09) mm on the back. Along the pad axis of the
two-pad parts it is −0.06 mm on the front and +0.02 mm on the back, with about 0.17 mm of
scatter. So there's nothing board-wide to fix, only single parts.

## Limits

- Narrow gull-wing legs (SO, MSOP) and DFN pins are thin, dark and partly hidden. Their pad
  cores are often scored as mask, so `pads_on_mask` on those packages is mostly a false alarm.
- A smooth tinned terminal and silkscreen look alike, so "flat white" counts as good. A pad
  that lands on silkscreen isn't caught.
- The shift search can't tell two identical neighbours apart. Shifts that would land a
  footprint on the next part are rejected only because they don't improve the contrast.
