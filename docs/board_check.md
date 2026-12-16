# Checking the KiCad board against the scans

`board2kicad.py` puts everything the scan tools found into one KiCad board. `tools/board_check.py`
draws that board back onto the scans and looks at what lies under each pad. It answers a
practical question: does every footprint sit on its part, at the right size?

**In brief, on the sample card** (the night's final board, 1,379 footprints: 895 fitted, 484
empty):
- The median pad score is **0.958** (quartiles 0.90 and 0.99; the share of each pad's middle on
  bare metal).
- There is **no board-wide placement error**. 23 parts look shifted, 14 fit another pad pitch
  better, and 40 have a pad on mask (most of them chokes, MOSFETs and ICs whose terminals lie
  under the body; see the limits).
- Polarity is right on all **15 of 15** checked parts, and pad 1 lands on the read pin 1 on
  all **62 of 62** (median 7 µm away).
- The tracks sit on their traces: of 10,851 tracks, the median ridge contrast is 12.6 against
  2.6 for the same tracks moved aside, and the median best sideways offset is **13 µm**. 1,359
  (1.9 m) show no ridge under them.
- The worst error found on the first board was **J10**'s footprint: rows 5.5 mm apart on a
  connector whose rows are 4.2 mm apart. It now gets pads built from the measured joints, and
  scores 0.985.

```bash
python3 tools/board_check.py card.kicad_pcb sides.json scans/card/front_square.jpg \
        scans/card/back_square.jpg check/ [--origin 30,30] [--workers 8]
```

It writes:
- `check/board_check.json`: a score per part and per pad, the flags, polarity, per-track ridge
  numbers, overall numbers and the suspect lists;
- `check/board_check_worst.jpg`: the 40 worst parts, pad outlines drawn;
- `check/board_check_tracks.jpg`: the longest suspect tracks.

The whole board takes about 30 s with 8 worker processes. It needs KiCad's `pcbnew` (KiCad 9)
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

**Polarity.** Two checks, done where they can be:
- Radial electrolytics, seen from above: the sleeve's stripe marks the negative lead and shows
  as a sector of the top in another colour (red on the polymer caps, black on the others). The
  direction of that sector from the can's centre must point to pad 2 (−).
- Moulded tantalums print "[+]" at the anode. Reading the print reliably was harder than
  comparing parts: every tantalum of one kind carries the same print, so each one is cut out
  along its pad axis (pad 1 on the left) and correlated with the median of the others. A
  footprint the wrong way round correlates better when turned half round.

- Pin 1: `find_parts.py` records where pin 1 is for the parts whose orientation it read: a
  package's dot or dimple, a silkscreen triangle, or the marking's reading direction (for the
  ICs, read by eye). With `--parts`, the board's pad 1 of the same part (matched by designator,
  else the nearest footprint) must land there, within a quarter of the part's longer side and
  at least 0.3 mm. This catches turns and mirrors lost on the way into the board, the back's
  in particular. An independent reader of the package marks was tried and didn't work: on
  these packages the dimples are faint, and text and logo circles look more like a mark than
  they do.

**Tracks.** Each track is cut into pieces of at most 1 mm and sampled every 0.05 mm. At each
point, the lightness of the track's middle half is compared with the mask just beside it
(w/2 + 0.04 to 0.1 mm): a trace under the mask is a ridge, so the difference is large. The same
is measured with the track moved 0.35 mm sideways, as a control, and with small offsets of up
to ±0.15 mm, to find where the ridge is strongest. A track is flagged **no_ridge** when its
contrast is under 4 (L*) and under 1.5 × the control.

## Results on the sample card

The details below are from the first full board, before the parts tool's last passes and with
the earlier copper. Per family on the final board: resistors 0.97, ceramic capacitors 0.93,
SOT and PDFN transistors 0.99, through-hole capacitors 1.00, QFN/DFN 0.50, SOIC 0.46, chokes
0.39, tantalums 0.45.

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

**Pin 1**: 62 parts checked (19 SOT-23, 15 PDFN MOSFETs, 8 memory BGAs, the QFN, DFN and SOIC
ICs, both connectors, the crystal). The median distance from pad 1 to the read pin 1 is
0.007 mm, and all 62 are within tolerance.

The largest is **J10** at 2.1 mm, and looking at it shows a real problem with its footprint.
Seen from below, the six joints form a 4.2 × 4.2 mm grid, in rows at back y 21.1 and 25.3 mm.
The footprint (Molex 5569 *horizontal*) has its columns right (35.35, 39.56, 43.76 mm), but
its rows are 5.5 mm apart: pad 1's row is 2.2 mm off and pads 4–6 sit 3.5 mm off, on the
connector's plastic pegs. A 4.2 mm row pitch fits a vertical Mini-Fit Jr (5566) footprint.

**Polarity**: all 10 radial electrolytics have their stripe within 4–55° of pad 2's
direction (stripe contrast 24–50). All 5 tantalums match the others as placed (correlation
0.22–0.53) and not turned half round (−0.12 to 0.02). On all 5, the "[+]" was also checked by
eye to be at pad 1. No polarity mismatch.

**Tracks**: of 8,354 tracks (12.9 m), the median ridge contrast is 17 L* against 2.8 for the
shifted control, and the median best sideways offset is 6 µm: the tracks sit on their traces.
847 tracks (1.9 m) are flagged `no_ridge` (530 front, 317 back). Two kinds show up on their
contact sheet (`board_check_tracks.jpg`):
- tracks in the dense memory buses that lie beside a trace or in the gap. Their best offset is
  56 µm (median), but in no common direction: the mean offset is under 0.011 mm in x and y;
- tracks traced along dirt, fibres, a part's body or a silkscreen edge.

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
- The track contrast is unreliable in tight buses: the sideways control lands on the next
  trace, and a trace shows as two bright edges rather than one ridge.
- The shift search can't tell two identical neighbours apart. Shifts that would land a
  footprint on the next part are rejected only because they don't improve the contrast.
